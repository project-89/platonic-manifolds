"""Build end-to-end static spectral (dK/dt=0) control + wording-blind generic atlas and seal M2D-L17 bundle.

Run under uv with pinned RDKit + NumPy + SciPy:
  uv run --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 \
    --with rdkit==2025.9.1 \
    python -B experiments/molecular_2d_wording_blind/prepare.py \
      <l16_bundle_dir> <out_dir>
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_composition_cancellation.build_topo_manifold import (
    DIM,
    K_NN,
    compute_similarity_block,
    extract_topo_features,
    solve_unit_sphere_quadratic,
)
from experiments.molecular_2d_prefix_ablation.prepare import build_texts_payload

TIER = "PRELIMINARY / EXPLORATORY"

# 8 generic held-out chemical prose clauses (ZERO 2-gram or 3-gram overlap with a1..b4 or example)
GENERIC_ATLAS_CLAUSES = [
    " In this aromatic compound, both functional units rest on",
    " Around this benzene core, paired branches connect to",
    " Along this cyclic frame, each halogen atom joins at",
    " Within this parent skeleton, paired moieties sit upon",
    " Measuring along a carbon cycle, substituted sites span",
    " Looking at this aromatic perimeter, paired atoms link via",
    " Inside this halogenated benzene, paired residues reside at",
    " Over this planar framework, both side elements lie on",
]

FORBIDDEN_ATLAS_WORDS = re.compile(
    r"\b(ortho|meta|para|1,2|1,3|1,4|adjacent|opposite|neighboring|neighbor|flank|between|separated|equal|single|one|two|three|no|occupy|follows|attach|spans|corners|arc|arcs|shortest|path|bearing|share|bond|bonds|divide|unsubstituted|direct|directly)\b",
    re.IGNORECASE,
)


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    code_dirty = bool(
        subprocess.check_output(
            [
                "git",
                "-C",
                str(ROOT),
                "status",
                "--porcelain",
                "--untracked-files=no",
                "experiments",
                "zero_nn",
                "results",
            ],
            text=True,
        ).strip()
    )
    exp_dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "experiments/molecular_2d_wording_blind"],
            text=True,
        ).strip()
    )
    return commit, (code_dirty or exp_dirty)


def verify_generic_clauses_disjoint(clauses: list[str], prompts: dict) -> None:
    """Enforce zero forbidden words and zero 2-gram/3-gram overlap against all M2D-L9 test prompts."""
    def _words(s: str) -> list[str]:
        return re.findall(r"[a-z]+", s.lower())

    def _ngrams(ws: list[str], n: int) -> set[tuple[str, ...]]:
        return {tuple(ws[i : i + n]) for i in range(max(0, len(ws) - n + 1))}

    test_sents = [s for lst in prompts.values() for s in lst]
    test_2g = set().union(*(_ngrams(_words(s), 2) for s in test_sents))
    test_3g = set().union(*(_ngrams(_words(s), 3) for s in test_sents))

    for i, c in enumerate(clauses):
        m = FORBIDDEN_ATLAS_WORDS.search(c)
        if m:
            raise ValueError(f"Forbidden word {m.group(0)!r} in generic clause {i}: {c!r}")
        ws = _words(c)
        ov2 = _ngrams(ws, 2) & test_2g
        ov3 = _ngrams(ws, 3) & test_3g
        if ov2 or ov3:
            raise ValueError(f"Lexical overlap in generic clause {i}: 2g={ov2}, 3g={ov3}")


def insert_queries_pure_static(sim_qa: np.ndarray, Z_anchor: np.ndarray, k_nn: int = K_NN) -> np.ndarray:
    """Pure static (dK/dt = 0, CLR_STEPS = 0) spherical inductive insertion onto static spectral anchors."""
    n_q = sim_qa.shape[0]
    n_a, dim = Z_anchor.shape
    C_a = (Z_anchor.T @ Z_anchor) / float(n_a)
    evals, evecs = eigh(C_a)
    lam_scaled = evals * (0.25 / max(float(evals.mean()), 1e-12))

    Z_out = np.empty((n_q, dim), dtype=np.float64)
    for qi in range(n_q):
        row = sim_qa[qi]
        top_idx = np.argpartition(row, -k_nn)[-k_nn:]
        w0 = np.maximum(row[top_idx].astype(np.float64), 1e-6)
        w0_norm = w0 / w0.sum()
        b0 = w0_norm @ Z_anchor[top_idx]
        Z_out[qi] = solve_unit_sphere_quadratic(b0, lam_scaled, evecs)
    return Z_out


def build_end_to_end_static_topology(
    mol_l16: dict[str, np.ndarray], fresh_pairs: list[dict]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Build true end-to-end static (dK/dt = 0) spectral anchors Z0 + zero-CLR L8/L16 queries."""
    l8_refs = json.loads((ROOT / "results/molecular_2d_positions/panel/references.json").read_bytes())
    l8_pairs = json.loads((ROOT / "results/molecular_2d_positions/panel/pairs.json").read_bytes())

    ref_smiles = [r["smiles"] for r in l8_refs]
    l8p_smiles = [s for p in l8_pairs for s in p["smiles"]]
    l16_smiles = [s for p in fresh_pairs for s in p["smiles"]]

    print("  [M2D-L17 prepare] extracting 2D topological features for L8 refs, L8 pairs, L16 fresh...", flush=True)
    ap_ref, ph_ref, mo_ref = extract_topo_features(ref_smiles)
    ap_l8p, ph_l8p, mo_l8p = extract_topo_features(l8p_smiles)
    ap_l16, ph_l16, mo_l16 = extract_topo_features(l16_smiles)

    # Fit standardization strictly on L8 4,095 anchors (exact build_topo_manifold.py formula)
    ph_mu, ph_sd = ph_ref.mean(axis=0), np.maximum(ph_ref.std(axis=0), 1e-12)
    mo_mu, mo_sd = mo_ref.mean(axis=0), np.maximum(mo_ref.std(axis=0), 1e-12)
    ph_ref_s = (ph_ref - ph_mu) / ph_sd
    ph_l8p_s = (ph_l8p - ph_mu) / ph_sd
    ph_l16_s = (ph_l16 - ph_mu) / ph_sd
    mo_ref_s = (mo_ref - mo_mu) / mo_sd
    mo_l8p_s = (mo_l8p - mo_mu) / mo_sd
    mo_l16_s = (mo_l16 - mo_mu) / mo_sd
    scale_ph = float(2.0 * ph_ref_s.shape[1])
    scale_mo = float(2.0 * mo_ref_s.shape[1])

    # Build exact L8 normalized coupling matrix K_norm
    print("  [M2D-L17 prepare] computing L8 K_norm & pure spectral (dK/dt=0) Z0 anchors...", flush=True)
    S_aa = compute_similarity_block(ap_ref, ph_ref_s, mo_ref_s, ap_ref, ph_ref_s, mo_ref_s, scale_ph, scale_mo)
    np.fill_diagonal(S_aa, -np.inf)
    n_a = S_aa.shape[0]
    W_aa = np.zeros((n_a, n_a), dtype=np.float64)
    for i in range(n_a):
        top = np.argpartition(S_aa[i], -K_NN)[-K_NN:]
        W_aa[i, top] = np.maximum(S_aa[i, top], 1e-6)
    W_aa = np.maximum(W_aa, W_aa.T)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(W_aa.sum(axis=1), 1e-12))
    K_norm = (W_aa * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]

    # Pure spectral top-256 eigenvectors (dK/dt = 0, ZERO Coherence Capital L-BFGS settling)
    _, evecs = eigh(K_norm, subset_by_index=[max(0, n_a - DIM), n_a - 1])
    Z0 = evecs[:, ::-1].copy()
    Z0 /= np.maximum(np.linalg.norm(Z0, axis=1, keepdims=True), 1e-12)

    # Compute exact Coherence Capital on Z0 vs settled Z_live from sealed M2D-L16
    def _cap_stats(Z: np.ndarray) -> dict:
        U = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        I_phi = float(np.sum(U * (K_norm @ U)) / n_a)
        G = U.T @ U
        pr = float((n_a * n_a) / max(float(np.sum(G * G)), 1e-12))
        return {"I_phi": I_phi, "pr": pr, "capital": float(I_phi * np.sqrt(pr))}

    cap_static_e2e = _cap_stats(Z0)
    cap_live = _cap_stats(mol_l16["ref_topo_live"].astype(np.float64))
    if cap_live["capital"] <= cap_static_e2e["capital"]:
        raise RuntimeError(f"Expected living settled anchors to have higher capital than Z0: {cap_live} vs {cap_static_e2e}")

    # Pure static (dK/dt = 0) inductive insertion of L8 pairs and L16_FRESH onto static Z0
    S_l8p = compute_similarity_block(ap_l8p, ph_l8p_s, mo_l8p_s, ap_ref, ph_ref_s, mo_ref_s, scale_ph, scale_mo)
    S_l16 = compute_similarity_block(ap_l16, ph_l16_s, mo_l16_s, ap_ref, ph_ref_s, mo_ref_s, scale_ph, scale_mo)
    l8p_e2e = insert_queries_pure_static(S_l8p, Z0)
    q16_e2e = insert_queries_pure_static(S_l16, Z0)

    # Verify non-trivial geometric separation between static Z0 and settled Z_live
    # (compare Gram matrices since Z0/Z_live can differ up to orthogonal gauge)
    G_live = mol_l16["ref_topo_live"].astype(np.float64) @ mol_l16["ref_topo_live"].astype(np.float64).T
    G_e2e = Z0 @ Z0.T
    gram_rel_diff = float(np.linalg.norm(G_live - G_e2e) / max(float(np.linalg.norm(G_live)), 1e-12))
    if gram_rel_diff < 0.05:
        raise RuntimeError(f"Static Z0 and living Z_anchor are unexpectedly close: gram_rel_diff={gram_rel_diff}")

    diag = {
        "static_e2e_anchor_stats": cap_static_e2e,
        "live_anchor_stats": cap_live,
        "anchor_gram_rel_diff": gram_rel_diff,
    }
    print(f"  [M2D-L17 prepare] end-to-end static Z0 verified: {diag}", flush=True)
    return Z0.astype(np.float32), l8p_e2e.astype(np.float32), q16_e2e.astype(np.float32), diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("l16_bundle_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    commit, dirty = git_head()
    if dirty and not args.allow_dirty:
        raise SystemExit(
            "ERROR: tracked code or experiments/molecular_2d_wording_blind has uncommitted changes. "
            "Commit first or pass --allow-dirty."
        )

    src_dir = args.l16_bundle_dir.resolve()
    src_manifest = json.loads((src_dir / "manifest.json").read_bytes())
    for name, expected in src_manifest.items():
        if digest(src_dir / name) != expected:
            raise ValueError(f"Source M2D-L16 bundle integrity failure on {name}")
    src_lock = json.loads((src_dir / "lock.json").read_bytes())
    src_mol_path = src_dir / "molecular_l16.npz"
    src_mol_sha = digest(src_mol_path)
    if src_mol_sha != src_lock["molecular_l16_sha256"]:
        raise ValueError("Source molecular_l16.npz SHA mismatch vs lock.json")

    mol_l16 = dict(np.load(src_mol_path))
    fresh_pairs = json.loads((src_dir / "fresh_pairs.json").read_bytes())

    l9_prompts_path = ROOT / "experiments/molecular_2d_wording/prompts.json"
    l9_prompts = json.loads(l9_prompts_path.read_bytes())
    verify_generic_clauses_disjoint(GENERIC_ATLAS_CLAUSES, l9_prompts)
    texts_payload = build_texts_payload(l9_prompts)
    texts_payload["generic_atlas_clauses"] = list(GENERIC_ATLAS_CLAUSES)

    ref_e2e, l8p_e2e, q16_e2e, e2e_diag = build_end_to_end_static_topology(mol_l16, fresh_pairs)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    mol_out = {
        "ref_topo_live": mol_l16["ref_topo_live"],
        "ref_topo_fixed": mol_l16["ref_topo_fixed"],
        "ref_topo_static_e2e": ref_e2e,
        "ref_desc": mol_l16["ref_desc"],
        "l8p_topo_live": mol_l16["l8p_topo_live"],
        "l8p_topo_fixed": mol_l16["l8p_topo_fixed"],
        "l8p_topo_static_e2e": l8p_e2e,
        "l8p_desc": mol_l16["l8p_desc"],
        "l8p_group": mol_l16["l8p_group"],
        "q16_topo_live": mol_l16["q16_topo_live"],
        "q16_topo_fixed": mol_l16["q16_topo_fixed"],
        "q16_topo_static_e2e": q16_e2e,
        "q16_desc": mol_l16["q16_desc"],
        "l16_group": mol_l16["l16_group"],
        "l16_elem": mol_l16["l16_elem"],
        "l16_cell": mol_l16["l16_cell"],
    }
    for k, v in mol_out.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in molecular_l17.npz[{k}]")
    np.savez_compressed(out_dir / "molecular_l17.npz", **mol_out)

    with (out_dir / "texts.json").open("x") as f:
        json.dump(texts_payload, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    lock = {
        "tier": TIER,
        "experiment": "M2D-L17",
        "commit": commit,
        "dirty": dirty,
        "protocol_sha256": digest(HERE / "PROTOCOL.md"),
        "source_l16_manifest_sha256": digest(src_dir / "manifest.json"),
        "source_l16_molecular_sha256": src_mol_sha,
        "source_l16_fresh_pairs_sha256": digest(src_dir / "fresh_pairs.json"),
        "l9_prompts_sha256": digest(l9_prompts_path),
        "molecular_l17_sha256": digest(out_dir / "molecular_l17.npz"),
        "texts_sha256": digest(out_dir / "texts.json"),
        "n_generic_atlas_clauses": len(GENERIC_ATLAS_CLAUSES),
        "static_e2e_diagnostics": e2e_diag,
        "n_refs": int(src_lock["n_refs"]),
        "n_l8_pairs": int(src_lock["n_l8_pairs"]),
        "n_l16_pairs": int(src_lock["n_l16_pairs"]),
        "models": src_lock["models"],
    }
    with (out_dir / "lock.json").open("x") as f:
        json.dump(lock, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    manifest = {p.name: digest(p) for p in sorted(out_dir.iterdir()) if p.is_file()}
    with (out_dir / "manifest.json").open("x") as f:
        json.dump(manifest, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    print(
        f"\n[M2D-L17 prepare] SEALED bundle at {out_dir}\n"
        f"  commit={commit[:10]} dirty={dirty}\n"
        f"  generic_atlas_clauses={len(GENERIC_ATLAS_CLAUSES)} (0 2-gram / 0 3-gram overlap)\n"
        f"  molecular_l17_sha256={lock['molecular_l17_sha256'][:16]}...",
        flush=True,
    )


if __name__ == "__main__":
    main()
