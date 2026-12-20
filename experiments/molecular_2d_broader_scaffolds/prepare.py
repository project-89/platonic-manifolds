"""Mine strictly unseen L19_BROADER_FRESH zero-halogen panel, build pure-physics K_topo_ring_spectral manifolds, and seal M2D-L19B bundle.

Run under uv with pinned RDKit + PyArrow + NumPy + SciPy:
  uv run --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 \
    --with rdkit==2025.9.1 --with pyarrow==19.0.1 \
    python -B experiments/molecular_2d_broader_scaffolds/prepare.py \
      <pubchem_shards_dir> <l18_bundle_dir> <l16_bundle_dir> <woven_archive_dir> <out_dir>
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdmolops
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_composition_cancellation.build_topo_manifold import (
    DIM,
    K_NN,
    LBFGS_STEPS,
    insert_queries_inductive,
    settle_anchors_coherence_capital,
)
from experiments.molecular_2d_wording_blind.prepare import insert_queries_pure_static
from experiments.molecular_2d_wording_blind_v2.prepare import (
    BROADER_BASE_FAM as OLD_BROADER_BASE_FAM,
    BROADER_BASE_NEU as OLD_BROADER_BASE_NEU,
    BROADER_CELLS,
    BROADER_FAMILIES,
    BROADER_FAMILIAR_SENTS,
    BROADER_GENERIC_ATLAS_CLAUSES,
    BROADER_PROMPTS,
    BROADER_SET_ORDER,
    FAMILY_TO_IDX,
    GROUP_TO_IDX,
    GROUPS,
    NONHAL_RE,
    PYR_RE,
    compute_desc_15d,
    compute_general_similarity_block,
    extract_general_topo_features,
    load_all_exclusions,
    parse_and_verify_broader_mol,
    scaffold_to_carbon_skeleton,
    verify_broader_clauses_disjoint,
    verify_broader_pair_obj,
    verify_broader_pairs_independent,
)

TIER = "PRELIMINARY / EXPLORATORY"
PER_CELL_FRESH_TEST = 100  # 900 brand-new zero-halogen pairs (1,800 molecules)

# Concrete, chemically accurate, site-neutral wording (zero benzene/halogen/orientation; zero BPE drift on Qwen2.5 & OLMo-2)
NEW_BROADER_BASE_NEU = (
    "A six-membered aromatic ring has two key positions.\n"
    "Relative ring geometry:"
)
NEW_BROADER_BASE_FAM = [
    f"A six-membered aromatic ring has its two key positions arranged in the {label} relationship.\nRelative ring geometry:"
    for label in ("ortho (1,2)", "meta (1,3)", "para (1,4)")
]

NEUTRAL_SPATIAL_LEAK_RE = re.compile(
    r"\b(ortho|meta|para|1,2|1,3|1,4|adjacent|opposite|neighboring|halogen|halogenated|benzene)\b",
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
            ["git", "-C", str(ROOT), "status", "--porcelain", "experiments/molecular_2d_broader_scaffolds"],
            text=True,
        ).strip()
    )
    return commit, (code_dirty or exp_dirty)


def priority_fresh(text: str) -> bytes:
    return sha256(("M2D-L19B/broader_fresh/" + text).encode()).digest()


def verify_wording_safety() -> None:
    """Verify neutral prefixes have zero spatial/halogen/benzene leaks and atlas clauses are strictly disjoint."""
    for tag, neu in (("new_wording", NEW_BROADER_BASE_NEU), ("old_wording", OLD_BROADER_BASE_NEU)):
        m = NEUTRAL_SPATIAL_LEAK_RE.search(neu)
        if m:
            raise ValueError(f"Spatial/halogen/benzene leak {m.group(0)!r} in {tag} neutral prefix: {neu!r}")
    for tag, fams in (("new_wording", NEW_BROADER_BASE_FAM), ("old_wording", OLD_BROADER_BASE_FAM)):
        for i, p in enumerate(fams):
            if re.search(r"\b(halogen|halogenated|benzene)\b", p, re.IGNORECASE):
                raise ValueError(f"Halogen/benzene word in {tag} calibration prompt {i}: {p!r}")
    verify_broader_clauses_disjoint(BROADER_GENERIC_ATLAS_CLAUSES, BROADER_PROMPTS)


# =============================================================================
# Zero-Knob Pure-Physics Universal Ring-Spectral 2D Graph Operator
# =============================================================================

def _branch_has_ring(mol: Chem.Mol, ring_set: set[int], start_atom: int, all_ring_atoms: set[int]) -> bool:
    """Pure graph BFS from exocyclic neighbor `start_atom` outside `ring_set`: True iff branch reaches any ring atom."""
    if start_atom in all_ring_atoms:
        return True
    visited = {start_atom}
    queue = [start_atom]
    while queue:
        u = queue.pop()
        for nb in mol.GetAtomWithIdx(u).GetNeighbors():
            v = nb.GetIdx()
            if v in ring_set or v in visited:
                continue
            if v in all_ring_atoms:
                return True
            visited.add(v)
            queue.append(v)
    return False


def extract_ring_spectral_features(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """100% general, unsupervised, label-blind, atom-order-invariant 2D graph & ring-spectral features.

    Zero family branches, zero halogen rules, zero SMILES/IUPAC text peeking, zero MolWt/formula/BertzCT.
    Returns:
      ap_sqrt   (N, 2048): sqrt-count AtomPair fingerprint
      tt_sqrt   (N, 2048): sqrt-count TopologicalTorsion fingerprint
      glob_geom (N, 40):   normalized all-pair & heteroatom shortest-path histograms (24) + global D/R moments (16)
      ring_spec (N, 24):   cycle-intrinsic aromatic 6-ring symmetry-breaking site cyclic-arc & Laplacian/heat-kernel spectra
    """
    ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
    tt_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)
    n = len(smiles_list)
    ap_sqrt = np.zeros((n, 2048), dtype=np.float32)
    tt_sqrt = np.zeros((n, 2048), dtype=np.float32)
    glob_geom = np.zeros((n, 40), dtype=np.float64)
    ring_spec = np.zeros((n, 24), dtype=np.float64)
    bins_d = np.arange(1, 14)

    for idx, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise ValueError(f"RDKit failed to parse SMILES at {idx}: {smi!r}")

        ap_sqrt[idx] = np.sqrt(ap_gen.GetCountFingerprintAsNumPy(m).astype(np.float32))
        tt_sqrt[idx] = np.sqrt(tt_gen.GetCountFingerprintAsNumPy(m).astype(np.float32))

        D = rdmolops.GetDistanceMatrix(m)
        A = rdmolops.GetAdjacencyMatrix(m).astype(np.float64)
        deg = A.sum(axis=1)
        L = np.diag(deg) - A
        evals_L, evecs_L = np.linalg.eigh(L)
        inv_ev = np.where(evals_L > 1e-10, 1.0 / np.maximum(evals_L, 1e-10), 0.0)
        Lp = (evecs_L * inv_ev[None, :]) @ evecs_L.T
        dLp = np.diag(Lp)
        R = dLp[:, None] + dLp[None, :] - 2.0 * Lp
        H05 = (evecs_L * np.exp(-0.5 * evals_L)[None, :]) @ evecs_L.T
        H15 = (evecs_L * np.exp(-1.5 * evals_L)[None, :]) @ evecs_L.T

        z = np.array([a.GetAtomicNum() for a in m.GetAtoms()], dtype=np.int32)
        n_at = len(z)
        triu = np.triu_indices(n_at, 1)
        d_all = D[triu] if n_at > 1 else np.array([0.0], dtype=np.float64)
        r_all = R[triu] if n_at > 1 else np.array([0.0], dtype=np.float64)
        h_all, _ = np.histogram(d_all, bins=bins_d)
        h_all_n = h_all.astype(np.float64) / max(float(n_at), 1.0)

        het_mask = ~np.isin(z, [6, 1])
        if het_mask.any():
            d_het = D[het_mask].ravel()
            r_het = R[het_mask].ravel()
            h_het, _ = np.histogram(d_het, bins=bins_d)
            h_het_n = h_het.astype(np.float64) / float(het_mask.sum())
            d_het_m, r_het_m = float(d_het.mean()), float(r_het.mean())
        else:
            h_het_n = np.zeros(12, dtype=np.float64)
            d_het_m, r_het_m = 0.0, 0.0

        deg1_mask = deg == 1.0
        if deg1_mask.any():
            d_deg1_m, r_deg1_m = float(D[deg1_mask].mean()), float(R[deg1_mask].mean())
        else:
            d_deg1_m, r_deg1_m = 0.0, 0.0

        glob_geom[idx, :12] = h_all_n
        glob_geom[idx, 12:24] = h_het_n
        glob_geom[idx, 24:] = np.array(
            [
                float(d_all.mean()),
                float(d_all.std()),
                float(np.percentile(d_all, 25)),
                float(np.percentile(d_all, 50)),
                float(np.percentile(d_all, 75)),
                float(d_all.sum()) / max(float(n_at), 1.0),
                float(r_all.mean()),
                float(r_all.std()),
                float(np.percentile(r_all, 25)),
                float(np.percentile(r_all, 50)),
                float(np.percentile(r_all, 75)),
                float(r_all.sum()) / max(float(n_at), 1.0),
                d_deg1_m,
                r_deg1_m,
                d_het_m,
                r_het_m,
            ],
            dtype=np.float64,
        )

        # Pure SSSR aromatic 6-ring symmetry-breaking site & spectral invariants
        info = m.GetRingInfo()
        atom_rings = info.AtomRings()
        all_ring_atoms: set[int] = set()
        for r in atom_rings:
            all_ring_atoms.update(r)

        leaf2_dc: list[int] = []
        leaf2_R: list[float] = []
        leaf2_H05: list[float] = []
        leaf2_H15: list[float] = []
        leaf2_lp_diag: list[float] = []
        leaf2_lp_off: list[float] = []
        all_R: list[float] = []
        all_H05: list[float] = []
        all_H15: list[float] = []

        for ring in atom_rings:
            if len(ring) != 6:
                continue
            ring_list = list(ring)
            atoms_r = [m.GetAtomWithIdx(v) for v in ring_list]
            if not all(a.GetIsAromatic() for a in atoms_r):
                continue
            if any(info.NumAtomRings(v) > 1 for v in ring_list):
                continue

            ring_set = set(ring_list)
            # Compute cyclic arc distance purely from induced 6-ring adjacency (100% atom-order independent!)
            A_ring = A[np.ix_(ring_list, ring_list)]
            A_ring2 = A_ring @ A_ring
            r_pos = {v: p for p, v in enumerate(ring_list)}

            def _cyc_dist(u: int, v: int) -> int:
                pu, pv = r_pos[u], r_pos[v]
                if pu == pv:
                    return 0
                if A_ring[pu, pv] > 0.5:
                    return 1
                if A_ring2[pu, pv] > 0.5:
                    return 2
                return 3

            sym_sites: list[int] = []
            n_cyc_branches = 0
            for v, a in zip(ring_list, atoms_r):
                has_exo = False
                has_cyc_exo = False
                for nb in a.GetNeighbors():
                    w = nb.GetIdx()
                    if w in ring_set:
                        continue
                    if m.GetBondBetweenAtoms(v, w).IsInRing():
                        continue
                    has_exo = True
                    if _branch_has_ring(m, ring_set, w, all_ring_atoms):
                        has_cyc_exo = True
                if has_cyc_exo:
                    n_cyc_branches += 1
                if has_exo or a.GetAtomicNum() != 6:
                    sym_sites.append(v)

            if len(sym_sites) < 2:
                continue
            is_leaf = n_cyc_branches <= 1

            n_pairs_r = len(sym_sites) * (len(sym_sites) - 1) / 2.0
            for ii in range(len(sym_sites)):
                for jj in range(ii + 1, len(sym_sites)):
                    u_s, v_s = sym_sites[ii], sym_sites[jj]
                    d_c = _cyc_dist(u_s, v_s)
                    if 1 <= d_c <= 3:
                        ring_spec[idx, 9 + d_c - 1] += 1.0 / n_pairs_r
                        if is_leaf:
                            ring_spec[idx, 12 + d_c - 1] += 1.0 / n_pairs_r
                    all_R.append(float(R[u_s, v_s]))
                    all_H05.append(float(H05[u_s, v_s]))
                    all_H15.append(float(H15[u_s, v_s]))

            if len(sym_sites) == 2:
                u_s, v_s = sym_sites[0], sym_sites[1]
                d_c = _cyc_dist(u_s, v_s)
                if 1 <= d_c <= 3:
                    ring_spec[idx, 6 + d_c - 1] += 1.0
                    if is_leaf:
                        leaf2_dc.append(d_c)
                        leaf2_R.append(float(R[u_s, v_s]))
                        leaf2_H05.append(float(H05[u_s, v_s]))
                        leaf2_H15.append(float(H15[u_s, v_s]))
                        leaf2_lp_diag.append(0.5 * float(Lp[u_s, u_s] + Lp[v_s, v_s]))
                        leaf2_lp_off.append(float(Lp[u_s, v_s]))

        if leaf2_dc:
            dc_arr = np.array(leaf2_dc, dtype=np.float64)
            dc_cnt = np.array([(dc_arr == 1).sum(), (dc_arr == 2).sum(), (dc_arr == 3).sum()], dtype=np.float64)
            ring_spec[idx, 0:3] = dc_cnt / float(len(leaf2_dc))
            ring_spec[idx, 3:6] = dc_cnt
            ring_spec[idx, 15] = float(np.mean(leaf2_R))
            ring_spec[idx, 16] = float(np.mean(leaf2_H05))
            ring_spec[idx, 17] = float(np.mean(leaf2_H15))
            ring_spec[idx, 21] = float(np.mean(leaf2_lp_diag))
            ring_spec[idx, 22] = float(np.mean(leaf2_lp_off))
            ring_spec[idx, 23] = float(dc_arr.mean())
        if all_R:
            ring_spec[idx, 18] = float(np.mean(all_R))
            ring_spec[idx, 19] = float(np.mean(all_H05))
            ring_spec[idx, 20] = float(np.mean(all_H15))

    if not (np.all(np.isfinite(glob_geom)) and np.all(np.isfinite(ring_spec))):
        raise ValueError("Non-finite value in extract_ring_spectral_features")
    return ap_sqrt, tt_sqrt, glob_geom, ring_spec


def _continuous_tanimoto(q: np.ndarray, a: np.ndarray) -> np.ndarray:
    q32 = q.astype(np.float32, copy=False)
    a32 = a.astype(np.float32, copy=False)
    dot = (q32 @ a32.T).astype(np.float64)
    nq = np.sum(q32 * q32, axis=1, keepdims=True, dtype=np.float64)
    na = np.sum(a32 * a32, axis=1, keepdims=True, dtype=np.float64).T
    denom = np.maximum(nq + na - dot, 1e-12)
    return np.clip(dot / denom, 0.0, 1.0)


def _rbf_sim(q: np.ndarray, a: np.ndarray, scale: float) -> np.ndarray:
    q2 = np.sum(q * q, axis=1, keepdims=True)
    a2 = np.sum(a * a, axis=1, keepdims=True).T
    d2 = np.maximum(q2 + a2 - 2.0 * (q @ a.T), 0.0)
    return np.exp(-d2 / scale)


def fit_anchor_standardizer(x_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit zero-leakage column standardization strictly on anchor rows."""
    mu = x_ref.mean(axis=0)
    sd = x_ref.std(axis=0)
    keep = sd > 1e-12
    if not np.any(keep):
        raise ValueError("All anchor columns had zero variance")
    return mu[keep], sd[keep], keep


def apply_anchor_standardizer(x: np.ndarray, mu: np.ndarray, sd: np.ndarray, keep: np.ndarray) -> np.ndarray:
    return (x[:, keep] - mu[None, :]) / sd[None, :]


SEALED_CODE_REL_PATHS = (
    "experiments/molecular_2d_broader_scaffolds/PROTOCOL.md",
    "experiments/molecular_2d_broader_scaffolds/prepare.py",
    "experiments/molecular_2d_broader_scaffolds/run_gpu.py",
    "experiments/molecular_2d_broader_scaffolds/analyze.py",
    "experiments/molecular_2d_wording_blind_v2/run_gpu.py",
    "experiments/molecular_2d_wording_blind_v2/prepare.py",
    "experiments/molecular_2d_wording_blind/prepare.py",
    "experiments/molecular_2d_composition_cancellation/build_topo_manifold.py",
    "experiments/molecular_2d_composition_cancellation/run_gpu.py",
)


def compute_sealed_code_sha256(root: Path = ROOT) -> dict[str, str]:
    """Compute SHA-256 digests for M2D-L19B scripts and their imported scientific dependencies."""
    return {rel: digest(root / rel) for rel in SEALED_CODE_REL_PATHS}


def count_all_broader_family_motifs(mol: Chem.Mol) -> list[tuple[str, int]]:
    """Count ALL qualifying methyl, methoxy, and pyridyl 6-ring motifs across positions {2, 3, 4}."""
    info = mol.GetRingInfo()
    found: list[tuple[str, int]] = []
    for ring in info.AtomRings():
        if len(ring) != 6:
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        if any(not a.GetIsAromatic() or info.NumAtomRings(a.GetIdx()) != 1 for a in atoms):
            continue
        ns = [a for a in atoms if a.GetAtomicNum() == 7]
        cs = [a for a in atoms if a.GetAtomicNum() == 6]
        if len(cs) == 6:
            exos = [(a.GetIdx(), b.GetIdx()) for a in atoms for b in a.GetNeighbors() if b.GetIdx() not in ring]
            if len(exos) == 2 and exos[0][0] != exos[1][0]:
                for k_sub in (0, 1):
                    site, sub_root = exos[k_sub]
                    origin, _ = exos[1 - k_sub]
                    ra = mol.GetAtomWithIdx(sub_root)
                    btype = mol.GetBondBetweenAtoms(site, sub_root).GetBondType()
                    if btype != Chem.BondType.SINGLE:
                        continue
                    loc = len(Chem.GetShortestPath(mol, origin, site))
                    if loc not in (2, 3, 4):
                        continue
                    if ra.GetAtomicNum() == 6 and ra.GetDegree() == 1:
                        found.append(("methyl", loc))
                    elif ra.GetAtomicNum() == 8 and ra.GetDegree() == 2:
                        other = [n for n in ra.GetNeighbors() if n.GetIdx() != site]
                        if len(other) == 1 and other[0].GetAtomicNum() == 6 and other[0].GetDegree() == 1:
                            found.append(("methoxy", loc))
        elif len(ns) == 1 and len(cs) == 5 and ns[0].GetDegree() == 2 and ns[0].GetNumExplicitHs() == 0:
            exos = [(a.GetIdx(), b.GetIdx()) for a in atoms for b in a.GetNeighbors() if b.GetIdx() not in ring]
            if len(exos) == 1:
                attach_c, _ = exos[0]
                if attach_c != ns[0].GetIdx():
                    loc = len(Chem.GetShortestPath(mol, ns[0].GetIdx(), attach_c))
                    if loc in (2, 3, 4):
                        found.append(("pyridyl", loc))
    return found


def parse_and_verify_broader_mol_cross_family_unique(smi: str, family: str, pos: int) -> dict | None:
    """Enforce single qualifying motif across the UNION of all three families (methyl U methoxy U pyridyl)."""
    r = parse_and_verify_broader_mol(smi, family, pos)
    if r is None:
        return None
    motifs = count_all_broader_family_motifs(r["mol"])
    if motifs != [(family, pos)]:
        return None
    return r


def verify_l19_fresh_pairs_independent(pairs: list[dict]) -> dict:
    """Independent end-to-end verification of L19_BROADER_FRESH including strict cross-family motif uniqueness."""
    chk = verify_broader_pairs_independent(pairs)
    for i, row in enumerate(pairs):
        fam = row["family"]
        a, b = row["positions"]
        if parse_and_verify_broader_mol_cross_family_unique(row["smiles"][0], fam, a) is None:
            raise ValueError(f"Fresh pair {i} mol 0 failed cross-family uniqueness check")
        if parse_and_verify_broader_mol_cross_family_unique(row["smiles"][1], fam, b) is None:
            raise ValueError(f"Fresh pair {i} mol 1 failed cross-family uniqueness check")
    chk["cross_family_unique"] = True
    return chk


def count_cross_family_ambiguous_pairs(pairs: list[dict]) -> int:
    """Count how many pairs contain at least one molecule with a secondary qualifying motif in another family."""
    n_amb = 0
    for row in pairs:
        fam = row["family"]
        a, b = row["positions"]
        m0 = parse_and_verify_broader_mol_cross_family_unique(row["smiles"][0], fam, a)
        m1 = parse_and_verify_broader_mol_cross_family_unique(row["smiles"][1], fam, b)
        if m0 is None or m1 is None:
            n_amb += 1
    return n_amb


def compute_count_glob_similarity_block(
    ap_q: np.ndarray,
    tt_q: np.ndarray,
    gg_q: np.ndarray,
    ap_a: np.ndarray,
    tt_a: np.ndarray,
    gg_a: np.ndarray,
    scale_gg: float,
) -> np.ndarray:
    """Ring-free pure-physics ablation K_topo_count_glob = (T_AP_cnt + T_TT_cnt + S_glob) / 3 (zero ring features)."""
    t_ap = _continuous_tanimoto(ap_q, ap_a)
    t_tt = _continuous_tanimoto(tt_q, tt_a)
    s_gg = _rbf_sim(gg_q, gg_a, scale_gg)
    return (t_ap + t_tt + s_gg) / 3.0


def compute_ring_spectral_similarity_block(
    ap_q: np.ndarray,
    tt_q: np.ndarray,
    gg_q: np.ndarray,
    rs_q: np.ndarray,
    ap_a: np.ndarray,
    tt_a: np.ndarray,
    gg_a: np.ndarray,
    rs_a: np.ndarray,
    scale_gg: float,
    scale_rs: float,
) -> np.ndarray:
    """Zero-knob equal-weight pure-physics K_topo_ring_spectral = 0.25*(T_AP_cnt + T_TT_cnt + S_glob + S_ring_spec)."""
    t_ap = _continuous_tanimoto(ap_q, ap_a)
    t_tt = _continuous_tanimoto(tt_q, tt_a)
    s_gg = _rbf_sim(gg_q, gg_a, scale_gg)
    s_rs = _rbf_sim(rs_q, rs_a, scale_rs)
    return 0.25 * (t_ap + t_tt + s_gg + s_rs)


# =============================================================================
# Brand-New Strictly Disjoint L19_BROADER_FRESH Pair Selection
# =============================================================================

def select_l19_broader_fresh_pairs(
    shards_dir: Path,
    sources_spec: dict,
    excl_keys: set[str],
    excl_scaffolds: set[str],
    per_cell: int = PER_CELL_FRESH_TEST,
) -> tuple[list[dict], dict]:
    """Scan all 22 SHA-256 pinned PubChem shards and mine `9 * per_cell` brand-new zero-halogen pairs disjoint from L1..L18."""
    import pyarrow.parquet as pq

    cands: dict[tuple[str, str], dict[int, tuple[int, str, str]]] = defaultdict(dict)
    for fname, expected_sha in sorted(sources_spec["shards"].items()):
        sp = shards_dir / fname
        if not sp.exists():
            raise FileNotFoundError(f"Missing pinned shard: {sp}")
        if digest(sp) != expected_sha:
            raise ValueError(f"SHA-256 mismatch on {fname}")
        pf = pq.ParquetFile(sp)
        if pf.metadata.num_rows != 1_000_000:
            raise ValueError(f"Unexpected row count in {fname}: {pf.metadata.num_rows}")
        for batch in pf.iter_batches(batch_size=65536, columns=["CID", "SMILES", "iupac"]):
            for cid, s, text in zip(*(a.to_pylist() for a in batch.columns), strict=True):
                if not s or not text or "." in s or re.search(r"\[\d", s) or re.search(r"F|Cl|Br|I", s):
                    continue
                if "phenyl" in text:
                    m = NONHAL_RE.search(text)
                    if m:
                        k = text[: m.start()] + "@" + text[m.end(1) :]
                        cands[(m.group(2), k)].setdefault(int(m.group(1)), (int(cid), s, text))
                if "pyridin-" in text:
                    m = PYR_RE.search(text)
                    if m:
                        k = text[: m.start()] + "@" + text[m.end(1) :]
                        cands[("pyridyl", k)].setdefault(int(m.group(1)), (int(cid), s, text))
        print(f"  [M2D-L19B prepare] verified & scanned {fname}", flush=True)

    used_keys = set(excl_keys)
    used_scaf = set(excl_scaffolds)
    pair_pools: dict[tuple[str, str], list[dict]] = {c: [] for c in BROADER_CELLS}

    multi_keys = sorted((ck for ck, d in cands.items() if len(d) >= 2), key=lambda ck: priority_fresh(f"{ck[0]}|{ck[1]}"))
    for ck in multi_keys:
        if all(len(pair_pools[c]) >= per_cell for c in BROADER_CELLS):
            break
        fam, _ = ck
        if all(len(pair_pools[(g, fam)]) >= per_cell for g in GROUPS):
            continue
        parsed = {}
        for pos, (cid, smi, _) in cands[ck].items():
            r = parse_and_verify_broader_mol_cross_family_unique(smi, fam, pos)
            if r is not None and r["key"] not in used_keys and r["scaffold"] not in used_scaf:
                parsed[pos] = (r, cid)
        for i, j in combinations(sorted(parsed.keys()), 2):
            cell = (f"{i}-{j}", fam)
            if len(pair_pools[cell]) >= per_cell:
                continue
            r1, cid1 = parsed[i]
            r2, cid2 = parsed[j]
            if r1["scaffold"] in used_scaf or r1["key"] in used_keys or r2["key"] in used_keys:
                continue
            pair = verify_broader_pair_obj(r1, r2, cid1, cid2)
            if pair is not None:
                pair_pools[cell].append(pair)
                used_scaf.add(pair["scaffold"])
                used_keys.update(pair["key"])
                break

    for c in BROADER_CELLS:
        if len(pair_pools[c]) < per_cell:
            raise RuntimeError(f"Insufficient fresh zero-halogen pairs for cell {c}: {len(pair_pools[c])} < {per_cell}")

    fresh_pairs: list[dict] = []
    for row_idx in range(per_cell):
        for c in BROADER_CELLS:
            fresh_pairs.append(pair_pools[c][row_idx])

    chk = verify_l19_fresh_pairs_independent(fresh_pairs)
    fresh_keys = {k for p in fresh_pairs for k in p["key"]}
    fresh_scafs = {p["scaffold"] for p in fresh_pairs}
    if fresh_keys & excl_keys:
        raise AssertionError("Connectivity key overlap leaked into L19_BROADER_FRESH")
    if fresh_scafs & excl_scaffolds:
        raise AssertionError("Carbon-skeleton scaffold overlap leaked into L19_BROADER_FRESH")

    stats = {
        "n_fresh_pairs": len(fresh_pairs),
        "fresh_verify": chk,
        "per_cell": per_cell,
        "cells": {f"{g}_{f}": len(pair_pools[(g, f)]) for g, f in BROADER_CELLS},
    }
    print(f"  [M2D-L19B prepare] L19_BROADER_FRESH verified: {stats}", flush=True)
    return fresh_pairs, stats


def _pair_meta_arrays(pairs: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grp = np.array([GROUP_TO_IDX[p["group"]] for p in pairs], dtype=np.int32)
    fam = np.array([FAMILY_TO_IDX[p["family"]] for p in pairs], dtype=np.int32)
    cell = (grp * len(BROADER_FAMILIES) + fam).astype(np.int32)
    return grp, fam, cell


def build_l19b_manifolds(
    anchors: list[dict],
    cal_pairs: list[dict],
    l19_fresh_pairs: list[dict],
    l18_test_pairs: list[dict],
    l18_mol: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict]:
    """Build upgraded K_topo_ring_spectral (living + static_e2e) AND preserve exact M2D-L18 K_topo_general for 2x2 ablation."""
    ref_smis = [r["smiles"] for r in anchors]
    cal_smis = [s for p in cal_pairs for s in p["smiles"]]
    l19_smis = [s for p in l19_fresh_pairs for s in p["smiles"]]
    l18_smis = [s for p in l18_test_pairs for s in p["smiles"]]

    # ---- 1. New Zero-Knob Pure-Physics K_topo_ring_spectral ----
    print("  [M2D-L19B prepare] extracting zero-knob K_topo_ring_spectral features...", flush=True)
    ap_r, tt_r, gg_r, rs_r = extract_ring_spectral_features(ref_smis)
    ap_c, tt_c, gg_c, rs_c = extract_ring_spectral_features(cal_smis)
    ap_19, tt_19, gg_19, rs_19 = extract_ring_spectral_features(l19_smis)
    ap_18, tt_18, gg_18, rs_18 = extract_ring_spectral_features(l18_smis)

    # Fit standardization strictly on 2,700 disjoint anchors (zero cal/test leakage!)
    gg_mu, gg_sd, gg_keep = fit_anchor_standardizer(gg_r)
    rs_mu, rs_sd, rs_keep = fit_anchor_standardizer(rs_r)
    gg_rs = apply_anchor_standardizer(gg_r, gg_mu, gg_sd, gg_keep)
    gg_cs = apply_anchor_standardizer(gg_c, gg_mu, gg_sd, gg_keep)
    gg_19s = apply_anchor_standardizer(gg_19, gg_mu, gg_sd, gg_keep)
    gg_18s = apply_anchor_standardizer(gg_18, gg_mu, gg_sd, gg_keep)
    rs_rs = apply_anchor_standardizer(rs_r, rs_mu, rs_sd, rs_keep)
    rs_cs = apply_anchor_standardizer(rs_c, rs_mu, rs_sd, rs_keep)
    rs_19s = apply_anchor_standardizer(rs_19, rs_mu, rs_sd, rs_keep)
    rs_18s = apply_anchor_standardizer(rs_18, rs_mu, rs_sd, rs_keep)
    scale_gg = float(2.0 * gg_rs.shape[1])
    scale_rs = float(2.0 * rs_rs.shape[1])

    print("  [M2D-L19B prepare] building 2,700-anchor normalized coupling matrix K_norm (K_topo_ring_spectral)...", flush=True)
    S_aa = compute_ring_spectral_similarity_block(
        ap_r, tt_r, gg_rs, rs_rs, ap_r, tt_r, gg_rs, rs_rs, scale_gg, scale_rs
    )
    np.fill_diagonal(S_aa, -np.inf)
    n_a = S_aa.shape[0]
    W_aa = np.zeros((n_a, n_a), dtype=np.float64)
    for i in range(n_a):
        top = np.argpartition(S_aa[i], -K_NN)[-K_NN:]
        W_aa[i, top] = np.maximum(S_aa[i, top], 1e-6)
    W_aa = np.maximum(W_aa, W_aa.T)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(W_aa.sum(axis=1), 1e-12))
    K_norm = (W_aa * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]

    # Static spectral baseline (dK/dt = 0)
    _, evecs = eigh(K_norm, subset_by_index=[max(0, n_a - DIM), n_a - 1])
    Z0 = evecs[:, ::-1].copy()
    Z0 /= np.maximum(np.linalg.norm(Z0, axis=1, keepdims=True), 1e-12)

    # Living Coherence Capital settlement (dK/dt != 0)
    print(f"  [M2D-L19B prepare] settling {n_a} anchors via Coherence Capital L-BFGS...", flush=True)
    Z_live_anchor, settle_info = settle_anchors_coherence_capital(K_norm, dim=DIM, maxiter=LBFGS_STEPS)
    if not settle_info["monotone_gain"]:
        raise RuntimeError(f"Non-monotone anchor settlement: {settle_info}")

    S_ca = compute_ring_spectral_similarity_block(ap_c, tt_c, gg_cs, rs_cs, ap_r, tt_r, gg_rs, rs_rs, scale_gg, scale_rs)
    S_19a = compute_ring_spectral_similarity_block(ap_19, tt_19, gg_19s, rs_19s, ap_r, tt_r, gg_rs, rs_rs, scale_gg, scale_rs)
    S_18a = compute_ring_spectral_similarity_block(ap_18, tt_18, gg_18s, rs_18s, ap_r, tt_r, gg_rs, rs_rs, scale_gg, scale_rs)

    print("  [M2D-L19B prepare] inductively inserting cal, L19_FRESH, & L18_BROADER (living CLR + static spectral)...", flush=True)
    cal_ring_live, _, cal_motion = insert_queries_inductive(S_ca, Z_live_anchor)
    l19_ring_live, _, l19_motion = insert_queries_inductive(S_19a, Z_live_anchor)
    l18_ring_live, _, l18_motion = insert_queries_inductive(S_18a, Z_live_anchor)

    cal_ring_static = insert_queries_pure_static(S_ca, Z0)
    l19_ring_static = insert_queries_pure_static(S_19a, Z0)
    l18_ring_static = insert_queries_pure_static(S_18a, Z0)

    G_live = Z_live_anchor @ Z_live_anchor.T
    G_z0 = Z0 @ Z0.T
    gram_rel_diff = float(np.linalg.norm(G_live - G_z0) / max(float(np.linalg.norm(G_live)), 1e-12))

    # ---- 1b. Ring-Free Ablation K_topo_count_glob (ZERO ring selector, ZERO cyclic-distance histograms!) ----
    print("  [M2D-L19B prepare] settling ring-free ablation K_topo_count_glob (living CLR)...", flush=True)
    S_aa_cg = compute_count_glob_similarity_block(ap_r, tt_r, gg_rs, ap_r, tt_r, gg_rs, scale_gg)
    np.fill_diagonal(S_aa_cg, -np.inf)
    W_aa_cg = np.zeros((n_a, n_a), dtype=np.float64)
    for i in range(n_a):
        top = np.argpartition(S_aa_cg[i], -K_NN)[-K_NN:]
        W_aa_cg[i, top] = np.maximum(S_aa_cg[i, top], 1e-6)
    W_aa_cg = np.maximum(W_aa_cg, W_aa_cg.T)
    inv_sqrt_d_cg = 1.0 / np.sqrt(np.maximum(W_aa_cg.sum(axis=1), 1e-12))
    K_norm_cg = (W_aa_cg * inv_sqrt_d_cg[:, None]) * inv_sqrt_d_cg[None, :]
    Z_cg_anchor, cg_settle_info = settle_anchors_coherence_capital(K_norm_cg, dim=DIM, maxiter=LBFGS_STEPS)
    if not cg_settle_info["monotone_gain"]:
        raise RuntimeError(f"Non-monotone count_glob anchor settlement: {cg_settle_info}")
    S_ca_cg = compute_count_glob_similarity_block(ap_c, tt_c, gg_cs, ap_r, tt_r, gg_rs, scale_gg)
    S_19a_cg = compute_count_glob_similarity_block(ap_19, tt_19, gg_19s, ap_r, tt_r, gg_rs, scale_gg)
    S_18a_cg = compute_count_glob_similarity_block(ap_18, tt_18, gg_18s, ap_r, tt_r, gg_rs, scale_gg)
    cal_cg_live, _, cal_cg_motion = insert_queries_inductive(S_ca_cg, Z_cg_anchor)
    l19_cg_live, _, l19_cg_motion = insert_queries_inductive(S_19a_cg, Z_cg_anchor)
    l18_cg_live, _, l18_cg_motion = insert_queries_inductive(S_18a_cg, Z_cg_anchor)

    # ---- 2. Exact M2D-L18 Old K_topo_general Living Embeddings (for exact 2x2 molecular-vs-wording ablation) ----
    print("  [M2D-L19B prepare] projecting L19_BROADER_FRESH onto sealed M2D-L18 K_topo_general anchors...", flush=True)
    Z_old_ref = l18_mol["broader_ref_topo_live"].astype(np.float64)
    o_ap_r, o_tt_r, o_ph_r, o_mo_r = extract_general_topo_features(ref_smis)
    o_ap_19, o_tt_19, o_ph_19, o_mo_19 = extract_general_topo_features(l19_smis)
    o_ph_mu, o_ph_sd = o_ph_r.mean(axis=0), np.maximum(o_ph_r.std(axis=0), 1e-12)
    o_mo_mu, o_mo_sd = o_mo_r.mean(axis=0), np.maximum(o_mo_r.std(axis=0), 1e-12)
    o_ph_rs, o_ph_19s = (o_ph_r - o_ph_mu) / o_ph_sd, (o_ph_19 - o_ph_mu) / o_ph_sd
    o_mo_rs, o_mo_19s = (o_mo_r - o_mo_mu) / o_mo_sd, (o_mo_19 - o_mo_mu) / o_mo_sd
    S_19a_old = compute_general_similarity_block(
        o_ap_19, o_tt_19, o_ph_19s, o_mo_19s, o_ap_r, o_tt_r, o_ph_rs, o_mo_rs,
        float(2.0 * o_ph_rs.shape[1]), float(2.0 * o_mo_rs.shape[1]),
    )
    l19_old_gen_live, _, l19_old_motion = insert_queries_inductive(S_19a_old, Z_old_ref)

    # Sanity-verify parity of old-kernel inductive insertion against first 10 sealed cal_pairs
    o_ap_chk, o_tt_chk, o_ph_chk, o_mo_chk = extract_general_topo_features(cal_smis[:20])
    S_chk = compute_general_similarity_block(
        o_ap_chk, o_tt_chk, (o_ph_chk - o_ph_mu) / o_ph_sd, (o_mo_chk - o_mo_mu) / o_mo_sd,
        o_ap_r, o_tt_r, o_ph_rs, o_mo_rs, float(2.0 * o_ph_rs.shape[1]), float(2.0 * o_mo_rs.shape[1]),
    )
    chk_old_live, _, _ = insert_queries_inductive(S_chk, Z_old_ref)
    old_replay_max_diff = float(np.max(np.abs(chk_old_live.astype(np.float32) - l18_mol["broader_cal_topo_live"][:20])))
    if old_replay_max_diff > 1e-4:
        raise RuntimeError(f"Old K_topo_general inductive replay drift exceeded 1e-4: {old_replay_max_diff}")

    # ---- 3. 15D RDKit Global-Descriptor Baseline ----
    l19_desc = compute_desc_15d(l19_smis)

    cal_g, cal_f, cal_c = _pair_meta_arrays(cal_pairs)
    l19_g, l19_f, l19_c = _pair_meta_arrays(l19_fresh_pairs)
    l18_g, l18_f, l18_c = _pair_meta_arrays(l18_test_pairs)

    arrs = {
        "ref_ring_live": Z_live_anchor.astype(np.float32),
        "cal_ring_live": cal_ring_live.astype(np.float32),
        "l19_ring_live": l19_ring_live.astype(np.float32),
        "l18_ring_live": l18_ring_live.astype(np.float32),
        "ref_ring_static_e2e": Z0.astype(np.float32),
        "cal_ring_static_e2e": cal_ring_static.astype(np.float32),
        "l19_ring_static_e2e": l19_ring_static.astype(np.float32),
        "l18_ring_static_e2e": l18_ring_static.astype(np.float32),
        "ref_count_glob_live": Z_cg_anchor.astype(np.float32),
        "cal_count_glob_live": cal_cg_live.astype(np.float32),
        "l19_count_glob_live": l19_cg_live.astype(np.float32),
        "l18_count_glob_live": l18_cg_live.astype(np.float32),
        "ref_old_gen_live": l18_mol["broader_ref_topo_live"].astype(np.float32),
        "cal_old_gen_live": l18_mol["broader_cal_topo_live"].astype(np.float32),
        "l19_old_gen_live": l19_old_gen_live.astype(np.float32),
        "l18_old_gen_live": l18_mol["broader_test_topo_live"].astype(np.float32),
        "ref_desc": l18_mol["broader_ref_desc"].astype(np.float32),
        "cal_desc": l18_mol["broader_cal_desc"].astype(np.float32),
        "l19_desc": l19_desc.astype(np.float32),
        "l18_desc": l18_mol["broader_test_desc"].astype(np.float32),
        "cal_group": cal_g,
        "cal_family": cal_f,
        "cal_cell": cal_c,
        "l19_group": l19_g,
        "l19_family": l19_f,
        "l19_cell": l19_c,
        "l18_group": l18_g,
        "l18_family": l18_f,
        "l18_cell": l18_c,
    }
    diag = {
        "ring_spectral_settle_info": settle_info,
        "ring_spectral_anchor_gram_rel_diff": gram_rel_diff,
        "ring_spectral_cal_clr_motion": cal_motion,
        "ring_spectral_l19_clr_motion": l19_motion,
        "ring_spectral_l18_clr_motion": l18_motion,
        "ring_spectral_kept_dims": {"glob_geom": int(gg_rs.shape[1]), "ring_spec": int(rs_rs.shape[1])},
        "count_glob_settle_info": cg_settle_info,
        "count_glob_cal_clr_motion": cal_cg_motion,
        "count_glob_l19_clr_motion": l19_cg_motion,
        "count_glob_l18_clr_motion": l18_cg_motion,
        "old_gen_l19_clr_motion": l19_old_motion,
        "old_gen_cal_replay_max_diff": old_replay_max_diff,
    }
    print(f"  [M2D-L19B prepare] manifold diagnostics: {diag}", flush=True)
    return arrs, diag


def build_texts_payload() -> dict:
    conts = {k: [" " + s for s in v] for k, v in BROADER_PROMPTS.items()}
    conts["familiar"] = [" " + s for s in BROADER_FAMILIAR_SENTS]
    return {
        "new_wording": {
            "set_order": list(BROADER_SET_ORDER),
            "base_neutral_prefix": NEW_BROADER_BASE_NEU,
            "base_calibration_prompts": list(NEW_BROADER_BASE_FAM),
            "generic_atlas_clauses": list(BROADER_GENERIC_ATLAS_CLAUSES),
            "continuations": conts,
        },
        "old_wording": {
            "set_order": list(BROADER_SET_ORDER),
            "base_neutral_prefix": OLD_BROADER_BASE_NEU,
            "base_calibration_prompts": list(OLD_BROADER_BASE_FAM),
            "generic_atlas_clauses": list(BROADER_GENERIC_ATLAS_CLAUSES),
            "continuations": conts,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pubchem_shards_dir", type=Path)
    ap.add_argument("l18_bundle_dir", type=Path)
    ap.add_argument("l16_bundle_dir", type=Path)
    ap.add_argument("woven_archive_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    commit, dirty = git_head()
    if dirty and not args.allow_dirty:
        raise SystemExit(
            "ERROR: tracked code or experiments/molecular_2d_broader_scaffolds has uncommitted changes. "
            "Commit first or pass --allow-dirty."
        )

    verify_wording_safety()

    l18_dir = args.l18_bundle_dir.resolve()
    l16_dir = args.l16_bundle_dir.resolve()
    l18_manifest = json.loads((l18_dir / "manifest.json").read_bytes())
    for name, expected in l18_manifest.items():
        if digest(l18_dir / name) != expected:
            raise ValueError(f"Source M2D-L18 bundle integrity failure on {name}")
    l18_lock = json.loads((l18_dir / "lock.json").read_bytes())
    l18_mol = dict(np.load(l18_dir / "molecular_l18.npz"))
    l18_cohort = json.loads((l18_dir / "broader_cohort.json").read_bytes())
    anchors = l18_cohort["anchors"]
    cal_pairs = l18_cohort["cal_pairs"]
    l18_test_pairs = l18_cohort["test_pairs"]

    # Build 100% exclusion set: ALL L1..L16 historical + ALL L18_BROADER (anchors + cal + test)
    excl_keys, excl_scafs = load_all_exclusions(args.woven_archive_dir.resolve(), l16_dir)
    for r in anchors:
        excl_keys.add(r["key"])
        excl_scafs.add(r["scaffold"])
        excl_scafs.add(scaffold_to_carbon_skeleton(r["scaffold"]))
    for p in (*cal_pairs, *l18_test_pairs):
        excl_keys.update(p["key"])
        excl_scafs.add(p["scaffold"])
        excl_scafs.add(scaffold_to_carbon_skeleton(p["scaffold"]))
    print(f"  [M2D-L19B prepare] loaded {len(excl_keys)} excluded keys and {len(excl_scafs)} excluded scaffolds (L1..L18)", flush=True)

    sources_path = ROOT / "experiments/molecular_2d_cross_generalization/sources.json"
    sources_spec = json.loads(sources_path.read_bytes())

    l19_fresh_pairs, fresh_stats = select_l19_broader_fresh_pairs(
        args.pubchem_shards_dir.resolve(), sources_spec, excl_keys, excl_scafs, per_cell=PER_CELL_FRESH_TEST
    )
    mol_arrs, man_diag = build_l19b_manifolds(anchors, cal_pairs, l19_fresh_pairs, l18_test_pairs, l18_mol)
    texts_payload = build_texts_payload()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mol_path = out_dir / "molecular_l19b.npz"
    np.savez_compressed(mol_path, **mol_arrs)

    texts_path = out_dir / "texts.json"
    texts_path.write_text(json.dumps(texts_payload, sort_keys=True, indent=2) + "\n")

    fresh_cohort_path = out_dir / "l19_broader_fresh_cohort.json"
    fresh_cohort_path.write_text(json.dumps({"l19_fresh_pairs": l19_fresh_pairs}, sort_keys=True, indent=1) + "\n")

    l18_cross_ambig_cal = count_cross_family_ambiguous_pairs(cal_pairs)
    l18_cross_ambig_test = count_cross_family_ambiguous_pairs(l18_test_pairs)
    print(
        f"  [M2D-L19B prepare] archived L18_BROADER cross-family secondary-motif pairs: "
        f"cal={l18_cross_ambig_cal}/{len(cal_pairs)}, test={l18_cross_ambig_test}/{len(l18_test_pairs)}",
        flush=True,
    )

    lock = {
        "experiment": "M2D-L19B",
        "tier": TIER,
        "commit": commit,
        "dirty": dirty,
        "protocol_sha256": digest(HERE / "PROTOCOL.md"),
        "prepare_sha256": digest(HERE / "prepare.py"),
        "run_gpu_sha256": digest(HERE / "run_gpu.py"),
        "analyze_sha256": digest(HERE / "analyze.py"),
        "code_sha256": compute_sealed_code_sha256(ROOT),
        "source_l18_lock_sha256": digest(l18_dir / "lock.json"),
        "source_l18_mol_sha256": digest(l18_dir / "molecular_l18.npz"),
        "source_l18_cohort_sha256": digest(l18_dir / "broader_cohort.json"),
        "source_pubchem_sources_sha256": digest(sources_path),
        "molecular_l19b_sha256": digest(mol_path),
        "texts_sha256": digest(texts_path),
        "l19_fresh_cohort_sha256": digest(fresh_cohort_path),
        "l19_fresh_stats": fresh_stats,
        "l18_broader_stats": l18_lock["broader_stats"],
        "l18_cross_family_ambiguous_pairs": {
            "cal": l18_cross_ambig_cal,
            "test": l18_cross_ambig_test,
        },
        "manifold_diagnostics": man_diag,
        "models": l18_lock["models"],
    }
    lock_path = out_dir / "lock.json"
    lock_path.write_text(json.dumps(lock, sort_keys=True, indent=2) + "\n")

    manifest = {
        "molecular_l19b.npz": digest(mol_path),
        "texts.json": digest(texts_path),
        "l19_broader_fresh_cohort.json": digest(fresh_cohort_path),
        "lock.json": digest(lock_path),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(f"[M2D-L19B prepare] SEALED bundle at {out_dir}", flush=True)
    for k, v in manifest.items():
        print(f"  {k:32s} sha256: {v}", flush=True)


if __name__ == "__main__":
    main()
