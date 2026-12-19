"""Build the brand-new scaffold-disjoint L16_FRESH panel and seal the M2D-L16 bundle.

Run under uv with pinned RDKit + PyArrow + NumPy + SciPy:
  uv run --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 \
    --with rdkit==2025.9.1 --with pyarrow==19.0.1 \
    python -B experiments/molecular_2d_cross_generalization/prepare.py \
      <pubchem_shards_dir> <l15_bundle_dir> <woven_archive_dir> <out_dir>
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_prefix_ablation.prepare import build_texts_payload

TIER = "PRELIMINARY / EXPLORATORY"
GROUPS = ("2-3", "2-4", "3-4")
ELEMS = ("Br", "Cl", "F")
CELLS = tuple(product(GROUPS, ELEMS))
PER_CELL = 100  # Exact match to M2D-L9 (900 fresh pairs, 1,800 molecules)

OLMO2_MODEL_SPEC = {
    "repo": "allenai/OLMo-2-1124-7B",
    "revision": "7df9a82518afdecae4e8c026b27adccc8c1f0032",
    "layers": 32,
    "hidden": 4096,
    "weight_bytes": 29194510544,
    "files": {
        "config.json": "f1e210de0ba704c579768c154bf57e36e170868ffecb060a6e0d3f2e6b0b9710",
        "merges.txt": "b6fe424e334903f7fb84d3a106d9730455f4744b9fe3c21ee136d97a00e72502",
        "model-00001-of-00006.safetensors": "880c0d9bd7311ca020584a7304504918dfcf17bfa35b464b1ab8dc01a06138d3",
        "model-00002-of-00006.safetensors": "de0b6a357d03676c4986588aaf4dc96afc3f44a0498514961d2b2cfa1940655e",
        "model-00003-of-00006.safetensors": "c1038a7d346a681a8fb6949e054c2246f3f3c80e826855c1cec6af1155cc607d",
        "model-00004-of-00006.safetensors": "33c0a21146ace02d36928787ae7f34be868f7c81b894dea98ec7b0e5a3ea01b2",
        "model-00005-of-00006.safetensors": "e7f82a3014ccfc0f67208f63785ae4bc71f09aba86db48bf6139d18178abbfed",
        "model-00006-of-00006.safetensors": "2dda0bdc36c113e54909a798f8847f76f052b17a082ceaf1fa8b0fd30b0b3041",
        "model.safetensors.index.json": "c285ec59423a5a7203724c6258f61d691c0816e4c3f79b1fede776298f894b07",
        "special_tokens_map.json": "3c6bf7c09d5473c303cee8575a22bb51e5153c17d177a721b43cd4785c6d09ae",
        "tokenizer.json": "73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca",
        "tokenizer_config.json": "91c69c665697785ace4ec7dbd159e1839bc9bb5033ab05a56bb0547521dc9ab0",
        "vocab.json": "9e14712c91b37c7aab74b1306baa46ac342d620637a4b44523cdc3aec7d24195",
    },
}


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
            ["git", "-C", str(ROOT), "status", "--porcelain", "experiments/molecular_2d_cross_generalization"],
            text=True,
        ).strip()
    )
    return commit, (code_dirty or exp_dirty)


def priority(text: str) -> bytes:
    return sha256(("M2D-L16/" + text).encode()).digest()


def load_all_historical_exclusions(archive_dir: Path) -> tuple[set[str], set[str]]:
    """Load 100% of historical L1..L9 connectivity keys and Murcko scaffolds."""
    from experiments.molecular_2d_minimal_pairs.panel import blocked

    keys, scaffolds, _, _ = blocked(
        archive_dir / "m2d_matrix.7YpUddXO",
        archive_dir / "m2d_subspace.ocQus9Fj/complete",
        archive_dir / "m2d_multiview.Ye7iB6RF",
        archive_dir / "m2d_aspects.545KypGN/extended",
        archive_dir / "m2d_replication.xDgP36Q3/paired",
        archive_dir / "literature_20261216",
        archive_dir / "crosswidth_20261216",
    )
    for p in (
        ROOT / "results/molecular_2d_minimal_pairs/panel/pairs.json",
        ROOT / "results/molecular_2d_positions/panel/pairs.json",
        ROOT / "results/molecular_2d_wording/panel/pairs.json",
    ):
        for row in json.loads(p.read_bytes()):
            keys.update(row["key"])
            scaffolds.add(row["scaffold"])
    for row in json.loads((ROOT / "results/molecular_2d_positions/panel/references.json").read_bytes()):
        keys.add(row["key"])
        scaffolds.add(row["scaffold"])
    return keys, scaffolds


def select_fresh_pairs(
    shards_dir: Path, sources_spec: dict, keys: set[str], scaffolds: set[str]
) -> tuple[list[dict], dict[str, int]]:
    """Scan pinned fresh shards and select 900 scaffold-disjoint fresh isomer pairs (100/cell)."""
    import pyarrow.parquet as pq
    from experiments.molecular_2d_positions.panel import ATOM, SITE, match, single
    from experiments.molecular_2d_positions.verify_pairs import verify_pairs

    candidates: dict[str, dict[int, tuple]] = defaultdict(dict)
    for fname, expected_sha in sorted(sources_spec["shards"].items()):
        sp = shards_dir / fname
        if not sp.exists():
            raise FileNotFoundError(f"Missing pinned fresh shard: {sp}")
        if digest(sp) != expected_sha:
            raise ValueError(f"SHA-256 mismatch on {fname}")
        pf = pq.ParquetFile(sp)
        if pf.metadata.num_rows != 1_000_000:
            raise ValueError(f"Unexpected row count in {fname}: {pf.metadata.num_rows}")
        for batch in pf.iter_batches(batch_size=65536, columns=["CID", "SMILES", "iupac"]):
            for cid, s, text in zip(*(a.to_pylist() for a in batch.columns), strict=True):
                if (
                    s
                    and text
                    and "phenyl" in text
                    and "." not in s
                    and SITE.search(text)
                    and len(re.findall("F|Cl|Br|I", s)) == 1
                    and not re.search(r"\[\d", s)
                ):
                    m = SITE.search(text)
                    key = text[: m.start()] + "@" + text[m.end(1) :]
                    candidates[key].setdefault(int(m[1]), (int(cid), s, text, ATOM[m[2]]))
        print(f"  [M2D-L16 prepare] verified & scanned {fname}", flush=True)

    # Exact M2D-L9 selection rule with M2D-L16 hash domain separation
    pools: dict[tuple[str, str], dict[str, dict]] = {c: {} for c in CELLS}
    for k in sorted((k for k, v in candidates.items() if len(v) > 1), key=priority):
        by = {j: single(item, j, keys, scaffolds) for j, item in candidates[k].items()}
        for i, j in combinations(sorted(v for v, r in by.items() if r), 2):
            pair = match(by[i], by[j])
            if pair:
                pools[(pair["group"], pair["element"])].setdefault(pair["scaffold"], pair)

    avail = {"_".join(c): len(pools[c]) for c in CELLS}
    print(f"  [M2D-L16 prepare] fresh candidate pool sizes: {avail}", flush=True)

    order = sorted(CELLS, key=lambda c: len(pools[c]))
    streams = {c: iter(pools[c].values()) for c in order}
    used_scaf = set(scaffolds)
    used_keys = set(keys)
    selected: list[dict] = []
    for _ in range(PER_CELL):
        row: dict[tuple[str, str], dict] = {}
        for c in order:
            item = next(
                (p for p in streams[c] if p["scaffold"] not in used_scaf and not (set(p["key"]) & used_keys)),
                None,
            )
            if item is None:
                raise RuntimeError(f"Exhausted fresh cell {c} before reaching {PER_CELL} pairs (got {len(selected)//9})")
            row[c] = item
            used_scaf.add(item["scaffold"])
            used_keys.update(item["key"])
        selected.extend(row[c] for c in CELLS)

    if len(selected) != 9 * PER_CELL:
        raise RuntimeError(f"Expected {9 * PER_CELL} fresh pairs, got {len(selected)}")

    # Verify 100% disjointness against all historical exclusions AND internal chemical/graph identity
    for p in selected:
        if p["scaffold"] in scaffolds:
            raise AssertionError("Historical scaffold overlap leaked into L16_FRESH")
        if set(p["key"]) & keys:
            raise AssertionError("Historical connectivity key overlap leaked into L16_FRESH")
    check = verify_pairs(selected)
    if check["checked"] != 900 or check["molecules"] != 1800 or check["scaffolds"] != 900:
        raise RuntimeError(f"verify_pairs count mismatch: {check}")
    print(f"  [M2D-L16 prepare] verify_pairs PASS: {check}", flush=True)
    return selected, avail


def embed_fresh_onto_frozen_l8_manifold(
    mol_l15: dict[str, np.ndarray], fresh_pairs: list[dict]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Inductively embed 1,800 fresh molecules onto exact frozen L8 4,095-anchor topological manifold."""
    from experiments.molecular_2d_composition_cancellation.build_topo_manifold import (
        compute_similarity_block,
        extract_topo_features,
        insert_queries_inductive,
    )
    from experiments.zero_nn_e7_frontier.build_e7_frozen_artifacts import compute_rdkit_physics

    l8_refs = json.loads((ROOT / "results/molecular_2d_positions/panel/references.json").read_bytes())
    l9_pairs = json.loads((ROOT / "results/molecular_2d_wording/panel/pairs.json").read_bytes())

    ref_smiles = [r["smiles"] for r in l8_refs]
    l9_smiles = [s for p in l9_pairs for s in p["smiles"]]
    l16_smiles = [s for p in fresh_pairs for s in p["smiles"]]

    print("  [M2D-L16 prepare] extracting 2D topological + resistance features (L8 refs, L9 self-check, L16 fresh)...", flush=True)
    ap_ref, ph_ref, mo_ref = extract_topo_features(ref_smiles)
    ap_l9, ph_l9, mo_l9 = extract_topo_features(l9_smiles)
    ap_l16, ph_l16, mo_l16 = extract_topo_features(l16_smiles)

    # Fit standardization STRICTLY on L8 4,095 anchors (exact build_topo_manifold.py formula)
    ph_mu, ph_sd = ph_ref.mean(axis=0), np.maximum(ph_ref.std(axis=0), 1e-12)
    mo_mu, mo_sd = mo_ref.mean(axis=0), np.maximum(mo_ref.std(axis=0), 1e-12)
    ph_ref_s = (ph_ref - ph_mu) / ph_sd
    ph_l9_s = (ph_l9 - ph_mu) / ph_sd
    ph_l16_s = (ph_l16 - ph_mu) / ph_sd
    mo_ref_s = (mo_ref - mo_mu) / mo_sd
    mo_l9_s = (mo_l9 - mo_mu) / mo_sd
    mo_l16_s = (mo_l16 - mo_mu) / mo_sd
    scale_ph = float(2.0 * ph_ref_s.shape[1])
    scale_mo = float(2.0 * mo_ref_s.shape[1])

    # Exact frozen Z_anchor from sealed M2D-L15 molecular.npz (zero re-settlement, zero drift)
    Z_anchor = mol_l15["ref_topo_live"].astype(np.float64)
    snap = Z_anchor.copy()

    # Mandatory self-check on L9 against sealed molecular.npz
    S_l9 = compute_similarity_block(ap_l9, ph_l9_s, mo_l9_s, ap_ref, ph_ref_s, mo_ref_s, scale_ph, scale_mo)
    l9_live_chk, l9_fix_chk, l9_motion = insert_queries_inductive(S_l9, Z_anchor)
    l9_live_err = float(np.max(np.abs(l9_live_chk.astype(np.float32) - mol_l15["q_topo_live"])))
    l9_fix_err = float(np.max(np.abs(l9_fix_chk.astype(np.float32) - mol_l15["q_topo_fixed"])))
    if max(l9_live_err, l9_fix_err) > 1e-4:
        raise RuntimeError(f"L9 topological inductive self-check FAILED: live_err={l9_live_err}, fix_err={l9_fix_err}")

    # Inductively embed L16_FRESH onto frozen Z_anchor
    S_l16 = compute_similarity_block(ap_l16, ph_l16_s, mo_l16_s, ap_ref, ph_ref_s, mo_ref_s, scale_ph, scale_mo)
    l16_live, l16_fix, l16_motion = insert_queries_inductive(S_l16, Z_anchor)
    anchor_drift = float(np.max(np.abs(Z_anchor - snap)))
    if anchor_drift != 0.0:
        raise RuntimeError(f"Anchor drift nonzero: {anchor_drift}")

    # 15D RDKit descriptors (exact compute_rdkit_physics["desc"] + mandatory L9 self-check)
    l9_desc_chk = np.asarray([compute_rdkit_physics(s)["desc"] for s in l9_smiles], dtype=np.float32)
    l9_desc_err = float(np.max(np.abs(l9_desc_chk - mol_l15["q_desc"])))
    if l9_desc_err > 1e-4:
        raise RuntimeError(f"L9 desc_15d self-check FAILED: max_err={l9_desc_err}")
    l16_desc = np.asarray([compute_rdkit_physics(s)["desc"] for s in l16_smiles], dtype=np.float32)

    diag = {
        "anchor_drift": anchor_drift,
        "l9_topo_live_selfcheck_max_err": l9_live_err,
        "l9_topo_fixed_selfcheck_max_err": l9_fix_err,
        "l9_desc_selfcheck_max_err": l9_desc_err,
        "l9_clr_motion": l9_motion,
        "l16_clr_motion": l16_motion,
    }
    print(f"  [M2D-L16 prepare] frozen-anchor embedding self-check PASS: {diag}", flush=True)
    return l16_live.astype(np.float32), l16_fix.astype(np.float32), l16_desc, diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pubchem_shards_dir", type=Path)
    ap.add_argument("l15_bundle_dir", type=Path)
    ap.add_argument("historical_archive_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    commit, dirty = git_head()
    if dirty and not args.allow_dirty:
        raise SystemExit(
            "ERROR: tracked code or experiments/molecular_2d_cross_generalization has uncommitted changes. "
            "Commit first or pass --allow-dirty."
        )

    # Verify M2D-L15 source bundle integrity
    src_dir = args.l15_bundle_dir.resolve()
    src_manifest = json.loads((src_dir / "manifest.json").read_bytes())
    for name, expected in src_manifest.items():
        if digest(src_dir / name) != expected:
            raise ValueError(f"Source M2D-L15 bundle integrity failure on {name}")
    src_lock = json.loads((src_dir / "lock.json").read_bytes())
    src_mol_path = src_dir / "molecular.npz"
    src_mol_sha = digest(src_mol_path)
    if src_mol_sha != src_lock["molecular_sha256"]:
        raise ValueError("Source molecular.npz SHA mismatch vs lock.json")
    mol_l15 = dict(np.load(src_mol_path))

    # Build L16_FRESH with 100% L1..L9 exclusion
    sources_spec = json.loads((HERE / "sources.json").read_bytes())
    excl_keys, excl_scafs = load_all_historical_exclusions(args.historical_archive_dir.resolve())
    print(f"[M2D-L16 prepare] Loaded {len(excl_keys)} historical keys and {len(excl_scafs)} scaffolds for exclusion", flush=True)
    fresh_pairs, avail_counts = select_fresh_pairs(args.pubchem_shards_dir.resolve(), sources_spec, excl_keys, excl_scafs)
    q16_live, q16_fix, q16_desc, emb_diag = embed_fresh_onto_frozen_l8_manifold(mol_l15, fresh_pairs)

    l16_group = np.array([GROUPS.index(p["group"]) for p in fresh_pairs], dtype=np.int32)
    l16_elem = np.array([ELEMS.index(p["element"]) for p in fresh_pairs], dtype=np.int32)
    l16_cell = (3 * l16_group + l16_elem).astype(np.int32)
    assert dict(Counter(l16_cell.tolist())) == {i: PER_CELL for i in range(9)}

    l9_prompts_path = ROOT / "experiments/molecular_2d_wording/prompts.json"
    texts_payload = build_texts_payload(json.loads(l9_prompts_path.read_bytes()))

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    # Save fresh_pairs.json (for complete public chemical verification)
    with (out_dir / "fresh_pairs.json").open("x") as f:
        json.dump(fresh_pairs, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    # Save unified molecular_l16.npz (frozen L8 + L9 + L16_FRESH)
    mol_out = {
        "ref_topo_live": mol_l15["ref_topo_live"],
        "ref_topo_fixed": mol_l15["ref_topo_fixed"],
        "ref_desc": mol_l15["ref_desc"],
        "l8p_topo_live": mol_l15["l8p_topo_live"],
        "l8p_topo_fixed": mol_l15["l8p_topo_fixed"],
        "l8p_desc": mol_l15["l8p_desc"],
        "l8p_group": mol_l15["l8p_group"],
        "q9_topo_live": mol_l15["q_topo_live"],
        "q9_topo_fixed": mol_l15["q_topo_fixed"],
        "q9_desc": mol_l15["q_desc"],
        "l9_group": mol_l15["l9_group"],
        "l9_cell": mol_l15["l9_cell"],
        "q16_topo_live": q16_live,
        "q16_topo_fixed": q16_fix,
        "q16_desc": q16_desc,
        "l16_group": l16_group,
        "l16_elem": l16_elem,
        "l16_cell": l16_cell,
    }
    for k, v in mol_out.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in molecular_l16.npz[{k}]")
    np.savez_compressed(out_dir / "molecular_l16.npz", **mol_out)

    with (out_dir / "texts.json").open("x") as f:
        json.dump(texts_payload, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    lock = {
        "tier": TIER,
        "experiment": "M2D-L16",
        "commit": commit,
        "dirty": dirty,
        "protocol_sha256": digest(HERE / "PROTOCOL.md"),
        "sources_sha256": digest(HERE / "sources.json"),
        "source_l15_manifest_sha256": digest(src_dir / "manifest.json"),
        "source_l15_molecular_sha256": src_mol_sha,
        "l9_prompts_sha256": digest(l9_prompts_path),
        "fresh_pairs_sha256": digest(out_dir / "fresh_pairs.json"),
        "molecular_l16_sha256": digest(out_dir / "molecular_l16.npz"),
        "texts_sha256": digest(out_dir / "texts.json"),
        "excluded_historical_keys": len(excl_keys),
        "excluded_historical_scaffolds": len(excl_scafs),
        "fresh_available_pool": avail_counts,
        "embedding_diagnostics": emb_diag,
        "n_refs": int(src_lock["n_refs"]),
        "n_l8_pairs": int(src_lock["n_l8_pairs"]),
        "n_l9_pairs": int(src_lock["n_l9_pairs"]),
        "n_l16_pairs": len(fresh_pairs),
        "models": {
            "qwen": src_lock["model"],
            "olmo2": OLMO2_MODEL_SPEC,
        },
    }
    with (out_dir / "lock.json").open("x") as f:
        json.dump(lock, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    manifest = {p.name: digest(p) for p in sorted(out_dir.iterdir()) if p.is_file()}
    with (out_dir / "manifest.json").open("x") as f:
        json.dump(manifest, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    print(
        f"\n[M2D-L16 prepare] SEALED bundle at {out_dir}\n"
        f"  commit={commit[:10]} dirty={dirty}\n"
        f"  excluded={len(excl_keys)} keys / {len(excl_scafs)} scaffolds\n"
        f"  fresh_pairs={len(fresh_pairs)} (100/cell across 9 cells)\n"
        f"  molecular_l16_sha256={lock['molecular_l16_sha256'][:16]}...",
        flush=True,
    )


if __name__ == "__main__":
    main()
