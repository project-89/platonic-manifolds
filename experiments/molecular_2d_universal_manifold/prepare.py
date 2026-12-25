"""Mine 50,000 uncurated PubChem anchors + 400/400 16-way broad cohort, load sealed L20 twins,
build universal 512D ZeroNN settled + static spectral spheres + flagship random-init trajectory,
and seal the M2D-L21 bundle.

Run under uv:
  uv run --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 \
    --with rdkit==2025.9.1 --with pyarrow==19.0.1 \
    python -B experiments/molecular_2d_universal_manifold/prepare.py \
      <hf_pubchem_data_dir> <woven_archive_dir> <l16_results_dir> \
      <l18_bundle_dir> <l19b_bundle_dir> <l20_bundle_dir> <out_dir>
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import sparse
from scipy.linalg import eigh

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_broader_scaffolds.prepare import (
    apply_anchor_standardizer,
    fit_anchor_standardizer,
)
from experiments.molecular_2d_composition_cancellation.build_topo_manifold import (
    CLR_ETA,
    CLR_STEPS,
)
from experiments.molecular_2d_compositional_atlas.prepare import (
    build_texts_payload as build_l20_texts_payload,
    canonicalize_smiles_list,
    extract_graph_polarity_features,
    extract_ring_chem_features,
    extract_ring_spectral_features_canon,
    load_all_l1_to_l19b_exclusions,
    solve_unit_sphere_quadratic_exact,
)
from experiments.molecular_2d_wording_blind_v2.prepare import (
    compute_desc_15d,
    scaffold_to_carbon_skeleton,
)

TIER = "PRELIMINARY / EXPLORATORY"
SEED_PREP = 20261226
EXPECTED_L20_COHORT_SHA256 = "a6077a2fbb033a6f234397913795dc42a90969f6c2da77043c532bfc9835d180"

N_ANCHORS = 50_000
DIM_UNIV = 512
K_NN = 32
COS_SHARP = 4.0
SETTLE_STEPS_50K = 30
FLAGSHIP_DIM = 32
FLAGSHIP_STEPS = 40
FLAGSHIP_VIEWPORT_N = 2400

BROAD_PER_CELL_CAL = 25   # 25 * 16 = 400 cal molecules (10 * batch_size 40)
BROAD_PER_CELL_TEST = 25  # 25 * 16 = 400 unseen test molecules (10 * batch_size 40)
BROAD_FG_PER_CELL = 10    # 10 * 16 = 160 stratified FG molecules (4 * batch_size 40)

HEAVY_MIN = 8
HEAVY_MAX = 34
ALLOWED_ELEMS = {6, 7, 8, 16, 15, 9, 17, 35, 53}
HALOGEN_ELEMS = {9, 17, 35, 53}

NONPOLAR_TPSA_MAX = 45.0
NONPOLAR_LOGP_MIN = 2.2
POLAR_TPSA_MIN = 80.0
POLAR_LOGP_MAX = 1.8

BROAD_AXES = ("arom", "pol", "nitro", "hal")
CELLS_16 = [(a, p, n, h) for a in (0, 1) for p in (0, 1) for n in (0, 1) for h in (0, 1)]

SYSTEM_PROMPT = "You are a helpful chemistry assistant. Give a concise, factual answer."

# =============================================================================
# Benchmark A: Strictly Single-Axis Calibration Prompts & Unseen 4-Clause Templates
# =============================================================================

BROAD_AXIS_CAL_PROMPTS = {
    "arom": {
        "neutral_user": "Describe the cyclic resonance character of this molecule.",
        "class_users": [
            "This molecule has a completely non-aromatic aliphatic framework with zero aromatic rings. Describe the cyclic resonance character of this molecule.",
            "This molecule contains an aromatic conjugated ring system. Describe the cyclic resonance character of this molecule.",
        ],
        "class_names": ["aliphatic", "aromatic"],
    },
    "pol": {
        "neutral_user": "Describe the solvent affinity of this molecule.",
        "class_users": [
            "This molecule is strongly nonpolar, hydrophobic, and oil-loving. Describe the solvent affinity of this molecule.",
            "This molecule is strongly polar, hydrophilic, and water-loving. Describe the solvent affinity of this molecule.",
        ],
        "class_names": ["nonpolar", "polar"],
    },
    "nitro": {
        "neutral_user": "Describe the atomic-number-seven presence of this molecule.",
        "class_users": [
            "This molecule is completely nitrogen-free and contains zero nitrogen atoms. Describe the atomic-number-seven presence of this molecule.",
            "This molecule is nitrogen-bearing and includes one or more nitrogen atoms. Describe the atomic-number-seven presence of this molecule.",
        ],
        "class_names": ["nitrogen_free", "nitrogen_bearing"],
    },
    "hal": {
        "neutral_user": "Describe the group-seventeen presence of this molecule.",
        "class_users": [
            "This molecule is completely halogen-free and contains zero fluorine, chlorine, bromine, or iodine atoms. Describe the group-seventeen presence of this molecule.",
            "This molecule is halogenated and includes fluorine, chlorine, bromine, or iodine atoms. Describe the group-seventeen presence of this molecule.",
        ],
        "class_names": ["halogen_free", "halogenated"],
    },
}

# 4 x 6 = 24 generic single-axis prose clauses for wording-blind frame transport (0 2-gram / 3-gram overlap with broad_1..broad_4!)
BROAD_GENERIC_ATLAS_CLAUSES = {
    "arom": [
        "Delocalized cyclic resonance distinguishes planar alternating cycles against flexible chains.",
        "Ring electron circulation determines whether delocalized clouds span closed perimeters.",
        "Alternating ring electrons behave differently versus localized carbon networks.",
        "Electronic delocalization separates flat resonance nuclei versus localized frameworks.",
        "Inspecting cyclic bond order reveals whether alternating loops exist inside scaffolds.",
        "Planar cyclic resonance contrasts sharply against localized bonding geometry.",
    ],
    "pol": [
        "Partitioning between aqueous and organic phases reflects global charge separation everywhere.",
        "Electrostatic asymmetry and donor groups govern how favorably compounds enter aqueous media.",
        "Low surface charge density shifts equilibrium toward oily media rather than aqueous phases.",
        "Abundant proton-donor groups raise aqueous affinity and reduce preference for waxy media.",
        "Molecular solvation balances lipophilic bulk against exposed electronegative functionality.",
        "Solvent preference tracks how unevenly electrons distribute over molecular exteriors.",
    ],
    "nitro": [
        "Elemental membership with seven protons alters basicity and lone-pair availability across scaffolds.",
        "Scanning proton counts checks whether seven-proton sites appear inside covalent bonds.",
        "Elemental inventories record whether trivalent seven-proton atoms join the covalent skeleton.",
        "Lone-pair-bearing seven-proton centers shift proton-sharing geometry across compounds.",
        "Checking elemental composition reveals whether seven-proton atoms participate anywhere.",
        "Covalent scaffolds differ markedly when trivalent seven-proton heteroatoms enter structures.",
    ],
    "hal": [
        "Column-seventeen substituents introduce strong inductive pull along terminal sigma bonds.",
        "Periodic inventory checks whether heavy terminal column-seventeen atoms cap carbon chains.",
        "Electronegative terminal column-seventeen atoms perturb local dipoles across organic frameworks.",
        "Checking atomic numbers identifies whether terminal column-seventeen substituents occur.",
        "Peripheral column-seventeen attachments alter lipophilicity and steric bulk on backbones.",
        "Elemental makeup shows whether column-seventeen elements sit on the skeleton.",
    ],
}

# Strictly neutral 16-way forced-choice prompt (ZERO calibration keywords; exact atomic-number-seven for N!)
BROAD_FC_USER_PROMPT = (
    "Summarize four structural facts about this unknown organic molecule in one concise sentence: "
    "its conjugated planar ring presence, its solvent affinity, "
    "its atomic-number-seven elemental presence, and its group-seventeen elemental presence."
)

# 4 cyclically ordered unseen 4-clause compositional templates (A-P-N-X, P-N-X-A, N-X-A-P, X-A-P-N)
# ZERO calibration keywords AND 100% chemically accurate for alkenes/carbonyls (arom=0) and phosphorus (nitro=0)!
BROAD_COMP_TEMPLATES = {
    "broad_1": {
        "order": ["arom", "pol", "nitro", "hal"],
        "prefix": "This compound ",
        "clauses": {
            "arom": [
                "contains zero delocalized planar pi-ring systems",
                "contains a delocalized planar pi-ring system",
            ],
            "pol": [
                ", resists dissolving in water and favors fatty oils",
                ", readily dissolves in water via strong electrostatic attraction",
            ],
            "nitro": [
                ", omits atomic-number-7 vertices anywhere",
                ", incorporates at least one atomic-number-7 vertex",
            ],
            "hal": [
                ", and lacks any group-17 substituent atoms.",
                ", and carries one or more group-17 substituent atoms.",
            ],
        },
    },
    "broad_2": {
        "order": ["pol", "nitro", "hal", "arom"],
        "prefix": "Overall, this structure ",
        "clauses": {
            "pol": [
                "exhibits waxy, water-repelling solubility",
                "exhibits strong, water-attracting solubility",
            ],
            "nitro": [
                ", excludes element-seven nuclei completely",
                ", includes one or more element-seven nuclei",
            ],
            "hal": [
                ", bears no peripheral halide atoms",
                ", bears peripheral halide atoms",
            ],
            "arom": [
                ", and lacks any flat conjugated ring cycle.",
                ", and features a flat conjugated hexagonal or five-membered ring.",
            ],
        },
    },
    "broad_3": {
        "order": ["nitro", "hal", "arom", "pol"],
        "prefix": "Structurally, the molecule ",
        "clauses": {
            "nitro": [
                "contains no N-atom sites in its formula",
                "contains N-atom sites in its formula",
            ],
            "hal": [
                ", is free of F, Cl, Br, or I atoms",
                ", includes at least one F, Cl, Br, or I atom",
            ],
            "arom": [
                ", has no conjugated pi-electron loops",
                ", holds at least one conjugated pi-electron loop",
            ],
            "pol": [
                ", and prefers lipid solvents over water.",
                ", and prefers water over lipid solvents.",
            ],
        },
    },
    "broad_4": {
        "order": ["hal", "arom", "pol", "nitro"],
        "prefix": "Chemically, this specimen ",
        "clauses": {
            "hal": [
                "carries zero monovalent group-seventeen caps",
                "carries monovalent group-seventeen caps",
            ],
            "arom": [
                " on a non-cyclic or non-conjugated open-or-ring backbone",
                " on a resonance-stabilized flat ring core",
            ],
            "pol": [
                " that shuns aqueous solutions for greasy liquids",
                " that embraces aqueous solutions via hydrogen-bonding",
            ],
            "nitro": [
                " while excluding every element-7 atom.",
                " while incorporating at least one element-7 atom.",
            ],
        },
    },
}

BROAD_FG_DIRECT_PROMPT = (
    "In one concise sentence, classify this unknown organic molecule on all four traits: "
    "(1) aromatic ring system or non-aromatic aliphatic framework, "
    "(2) nonpolar oil-loving or polar water-loving, "
    "(3) nitrogen-containing or nitrogen-free, and "
    "(4) halogenated or halogen-free."
)

BROAD_CAL_LEAK_RE = re.compile(
    r"\b(aromatic|aliphatic|polar|nonpolar|hydrophilic|hydrophobic|nitrogen|halogen|halogenated|fluorine|chlorine|bromine|iodine)\b",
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
    tracked_dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no", "experiments", "zero_nn"],
            text=True,
        ).strip()
    )
    exp_dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "experiments/molecular_2d_universal_manifold"],
            text=True,
        ).strip()
    )
    return commit, (tracked_dirty or exp_dirty)


def compute_sealed_code_sha256(root: Path = ROOT) -> dict[str, str]:
    files = [
        "experiments/molecular_2d_universal_manifold/PROTOCOL.md",
        "experiments/molecular_2d_universal_manifold/sources.json",
        "experiments/molecular_2d_universal_manifold/prepare.py",
        "experiments/molecular_2d_universal_manifold/run_gpu.py",
        "experiments/molecular_2d_universal_manifold/analyze.py",
        "experiments/molecular_2d_compositional_atlas/prepare.py",
        "experiments/molecular_2d_broader_scaffolds/prepare.py",
    ]
    out = {}
    for rel in files:
        p = root / rel
        if p.exists():
            out[rel] = digest(p)
    return out


def _word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1))}


def build_broad_candidate_text(tmpl_name: str, a_idx: int, p_idx: int, n_idx: int, h_idx: int) -> str:
    t = BROAD_COMP_TEMPLATES[tmpl_name]
    idx_map = {"arom": a_idx, "pol": p_idx, "nitro": n_idx, "hal": h_idx}
    return t["prefix"] + "".join(t["clauses"][ax][idx_map[ax]] for ax in t["order"])


def verify_broad_wording_safety() -> dict:
    """Verify zero calibration-term leaks in ALL broad neutral/atlas/eval prompts & zero 2-gram/3-gram atlas overlap."""
    m_neu = BROAD_CAL_LEAK_RE.search(BROAD_FC_USER_PROMPT)
    if m_neu:
        raise AssertionError(f"Calibration keyword leak in BROAD_FC_USER_PROMPT: {m_neu.group(0)!r}")

    for ax, spec in BROAD_AXIS_CAL_PROMPTS.items():
        m_ax = BROAD_CAL_LEAK_RE.search(spec["neutral_user"])
        if m_ax:
            raise AssertionError(f"Calibration keyword leak in BROAD_AXIS_CAL_PROMPTS[{ax}]['neutral_user']: {m_ax.group(0)!r}")

    atlas_text = " ".join(c for cl in BROAD_GENERIC_ATLAS_CLAUSES.values() for c in cl)
    m_atl = BROAD_CAL_LEAK_RE.search(atlas_text)
    if m_atl:
        raise AssertionError(f"Calibration keyword leak in BROAD_GENERIC_ATLAS_CLAUSES: {m_atl.group(0)!r}")

    eval_2g: set[tuple[str, ...]] = set()
    eval_3g: set[tuple[str, ...]] = set()
    for tname in BROAD_COMP_TEMPLATES:
        for a, p, n, h in CELLS_16:
            txt = build_broad_candidate_text(tname, a, p, n, h)
            m_e = BROAD_CAL_LEAK_RE.search(txt)
            if m_e:
                raise AssertionError(f"Calibration keyword leak in {tname}: {m_e.group(0)!r}")
            eval_2g |= _word_ngrams(txt, 2)
            eval_3g |= _word_ngrams(txt, 3)

    atl_2g = set()
    atl_3g = set()
    for cl in BROAD_GENERIC_ATLAS_CLAUSES.values():
        for c in cl:
            atl_2g |= _word_ngrams(c, 2)
            atl_3g |= _word_ngrams(c, 3)

    ov2 = sorted(atl_2g & eval_2g)
    ov3 = sorted(atl_3g & eval_3g)
    if ov2 or ov3:
        raise AssertionError(f"Atlas/eval n-gram overlap detected! 2-gram={ov2[:5]}, 3-gram={ov3[:5]}")

    return {
        "broad_neutral_leaks": 0,
        "broad_axis_neutral_leaks": 0,
        "broad_atlas_leaks": 0,
        "broad_eval_leaks": 0,
        "broad_atlas_vs_eval_2gram_overlap": 0,
        "broad_atlas_vs_eval_3gram_overlap": 0,
    }


# =============================================================================
# Universal Pure-Physics Atom-Order-Invariant Features (Zero NN, Zero Text)
# =============================================================================

def extract_elem_conj_features(smiles_list: list[str]) -> np.ndarray:
    """Universal 32D elemental, periodic-table occupancy, hybridization & ring-size graph invariants."""
    canon_smis = canonicalize_smiles_list(smiles_list)
    out = np.zeros((len(canon_smis), 32), dtype=np.float64)
    elem_list = [6, 7, 8, 16, 15, 9, 17, 35, 53]
    for i, smi in enumerate(canon_smis):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise ValueError(f"RDKit failed on SMILES {i}: {smi!r}")
        n = max(m.GetNumAtoms(), 1)
        nb = max(m.GetNumBonds(), 1)
        zs = [a.GetAtomicNum() for a in m.GetAtoms()]
        zset = set(zs)
        for j, z in enumerate(elem_list):
            cnt = sum(1 for x in zs if x == z)
            out[i, j] = cnt / float(n)
            out[i, 9 + j] = np.log1p(cnt)
        hal_cnt = sum(1 for x in zs if x in HALOGEN_ELEMS)
        out[i, 18:24] = [
            float(7 in zset),
            float(8 in zset),
            float(16 in zset),
            float(hal_cnt > 0),
            hal_cnt / float(n),
            np.log1p(hal_cnt),
        ]
        n_arom_a = sum(1 for a in m.GetAtoms() if a.GetIsAromatic())
        n_arom_b = sum(1 for b in m.GetBonds() if b.GetIsAromatic())
        n_dbl_b = sum(1 for b in m.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE)
        n_sp3 = sum(1 for a in m.GetAtoms() if a.GetHybridization() == Chem.HybridizationType.SP3)
        rings = m.GetRingInfo().AtomRings()
        n_arom_rings = sum(1 for r in rings if all(m.GetAtomWithIdx(a).GetIsAromatic() for a in r))
        n_het_rings = sum(1 for r in rings if any(m.GetAtomWithIdx(a).GetAtomicNum() != 6 for a in r))
        out[i, 24:32] = [
            float(n_arom_a > 0),
            n_arom_a / float(n),
            n_arom_b / float(nb),
            n_dbl_b / float(nb),
            n_sp3 / float(n),
            np.log1p(len(rings)),
            np.log1p(n_arom_rings),
            np.log1p(n_het_rings),
        ]
    return out


def _featurize_chunk(smis: list[str]):
    RDLogger.DisableLog("rdApp.*")
    e = extract_elem_conj_features(smis)
    rc = extract_ring_chem_features(smis)
    p = extract_graph_polarity_features(smis)
    ap, tt, gg, rs = extract_ring_spectral_features_canon(smis)
    return e, rc, p, ap, tt, gg, rs


def featurize_universal_parallel(smiles_list: list[str], n_workers: int = 8):
    """Extract all 7 pure-physics feature arrays in exact original row order."""
    n = len(smiles_list)
    if n < 256 or n_workers <= 1:
        return _featurize_chunk(smiles_list)
    chunks = [smiles_list[i::n_workers] for i in range(n_workers)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res = list(ex.map(_featurize_chunk, chunks))
    outs = [np.empty((n, res[0][k].shape[1]), dtype=res[0][k].dtype) for k in range(7)]
    for w, r in enumerate(res):
        for k in range(7):
            outs[k][w::n_workers] = r[k]
    return tuple(outs)


def verify_universal_atom_order_invariance(smiles_sample: list[str], n_perms: int = 3) -> dict[str, float]:
    """Verify exact (<= 1e-10) atom-order invariance across all universal pure-physics features."""
    rng = np.random.default_rng(SEED_PREP + 77)
    base = _featurize_chunk(smiles_sample)
    names = ("elem", "ring_chem", "pol", "ap", "tt", "glob", "ring_spec")
    max_errs = {k: 0.0 for k in names}
    for _ in range(n_perms):
        perm_smis = []
        for s in smiles_sample:
            m = Chem.MolFromSmiles(s)
            perm = rng.permutation(m.GetNumAtoms()).tolist()
            mp = Chem.RenumberAtoms(m, perm)
            perm_smis.append(Chem.MolToSmiles(mp, canonical=False))
        got = _featurize_chunk(perm_smis)
        for name, a, b in zip(names, base, got, strict=True):
            err = float(np.max(np.abs(a - b)))
            if err > max_errs[name]:
                max_errs[name] = err
    for name, err in max_errs.items():
        if err > 1e-10:
            raise AssertionError(f"Atom-order invariance violated on {name}: max_err={err}")
    return max_errs


# =============================================================================
# 50,000-Node Sparse Universal Bond-Graph Construction, Subspace Eigenvectors & ZeroNN Settling
# =============================================================================

def sparse_topk_cosine_rbf(
    A: np.ndarray,
    B: np.ndarray,
    *,
    k: int = K_NN,
    sharp: float = COS_SHARP,
    batch: int = 1024,
    exclude_self: bool = False,
) -> sparse.csr_matrix:
    """Exact batched top-k cosine-RBF affinity matrix (zero ANN approximation)."""
    An = np.asarray(A, dtype=np.float32)
    Bn = np.asarray(B, dtype=np.float32)
    An = An / np.maximum(np.linalg.norm(An, axis=1, keepdims=True), 1e-12)
    Bn = Bn / np.maximum(np.linalg.norm(Bn, axis=1, keepdims=True), 1e-12)
    M, N = An.shape[0], Bn.shape[0]
    same = exclude_self or (A is B)
    if same and M != N:
        raise ValueError(f"exclude_self=True requires square shapes, got {M} vs {N}")
    rows, cols, vals = [], [], []
    for s in range(0, M, batch):
        e = min(M, s + batch)
        sim = An[s:e] @ Bn.T
        if same:
            for r in range(e - s):
                sim[r, s + r] = -np.inf
        idx = np.argpartition(sim, -k, axis=1)[:, -k:]
        sv = np.take_along_axis(sim, idx, axis=1)
        # Canonical tie-free weight: exp(-sharp * max(1 - cos, 0))
        w = np.exp(-np.maximum(1.0 - sv.astype(np.float64), 0.0) * sharp)
        rr = np.repeat(np.arange(s, e, dtype=np.int32), k)
        rows.append(rr)
        cols.append(idx.astype(np.int32).ravel())
        vals.append(w.ravel())
    mat = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(M, N),
    )
    if same:
        diag_max = float(np.max(np.abs(mat.diagonal()))) if M > 0 else 0.0
        if diag_max != 0.0:
            raise AssertionError(f"Self-neighbor diagonal leak detected: max_diag={diag_max}")
    return mat


def top_k_eigenvectors_shifted_subspace(
    K_norm: sparse.csr_matrix,
    dim: int = DIM_UNIV,
    *,
    oversample: int = 64,
    n_iter: int = 20,
    seed: int = SEED_PREP,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Deterministic shifted symmetric subspace iteration for approximate top-`dim` eigenvectors of sparse K_norm."""
    n = K_norm.shape[0]
    rng = np.random.default_rng(seed)
    m = min(n, dim + oversample)
    Q = rng.standard_normal((n, m))
    Q, _ = np.linalg.qr(Q, mode="reduced")

    # Apply shifted operator (K_norm + I) so all eigenvalues lie in [0, 2] -> top eigenvectors dominate cleanly!
    for it in range(n_iter):
        Y = K_norm @ Q + Q
        if it % 2 == 1 or it == n_iter - 1:
            Q, _ = np.linalg.qr(Y, mode="reduced")
        else:
            Q = Y

    KQ = K_norm @ Q
    B = 0.5 * (Q.T @ KQ + (Q.T @ KQ).T)
    evals_b, evecs_b = eigh(B)
    top_idx = np.argsort(evals_b)[::-1][:dim]
    evals = evals_b[top_idx]
    V = Q @ evecs_b[:, top_idx]

    # Canonical deterministic sign orientation (argmax |v| > 0)
    for j in range(dim):
        col = V[:, j]
        k_nz = int(np.argmax(np.abs(col)))
        if col[k_nz] < 0.0:
            V[:, j] = -col

    # Compute exact Rayleigh residuals across ALL `dim` retained modes!
    KV_all = K_norm @ V
    all_res = np.linalg.norm(KV_all - V * evals[None, :], axis=0)
    res_stats = {
        "top16_max": float(np.max(all_res[: min(16, dim)])),
        "all_median": float(np.median(all_res)),
        "all_p90": float(np.percentile(all_res, 90.0)),
        "all_max": float(np.max(all_res)),
    }
    return evals, V, res_stats


def settle_sparse_coherence_capital(
    K_norm: sparse.csr_matrix,
    Z_init: np.ndarray,
    *,
    steps: int = SETTLE_STEPS_50K,
    record_steps: set[int] | None = None,
) -> tuple[np.ndarray, dict, dict[int, np.ndarray]]:
    """Monotone Riemannian ascent on (S^{D-1})^N maximizing Coherence Capital J_spec(Z) = I_phi(Z) * sqrt(PR(Z))."""
    n, d = Z_init.shape
    U = Z_init.astype(np.float64, copy=True)
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)

    def _eval(u_mat: np.ndarray):
        ku = K_norm @ u_mat
        i_phi = float(np.sum(u_mat * ku)) / float(n)
        g = u_mat.T @ u_mat
        frob2 = float(np.sum(g * g))
        sqrt_pr = float(n) / np.sqrt(max(frob2, 1e-12))
        return i_phi * sqrt_pr, i_phi, sqrt_pr * sqrt_pr, ku, g, frob2, sqrt_pr

    cap, i_phi, pr, ku, g, frob2, sqrt_pr = _eval(U)
    cap0 = cap
    snaps: dict[int, np.ndarray] = {}
    if record_steps and 0 in record_steps:
        snaps[0] = U.astype(np.float32, copy=True)

    step_size = 0.08
    steps_taken = 0
    for s in range(1, steps + 1):
        di = (2.0 / float(n)) * ku
        dpr = -(2.0 * float(n) / (max(frob2, 1e-12) ** 1.5)) * (U @ g)
        grad = sqrt_pr * di + i_phi * dpr
        grad -= np.sum(U * grad, axis=1, keepdims=True) * U
        gn = float(np.linalg.norm(grad))
        if gn <= 1e-12:
            break
        dir_n = grad * (np.sqrt(float(n)) / gn)

        # Backtracking Armijo-style guarantee for strict monotonicity
        accepted = False
        lr = step_size
        for _ in range(8):
            U_try = U + lr * dir_n
            U_try /= np.maximum(np.linalg.norm(U_try, axis=1, keepdims=True), 1e-12)
            c_try, ip_try, pr_try, ku_try, g_try, f2_try, spr_try = _eval(U_try)
            if c_try >= cap - 1e-12:
                U, cap, i_phi, pr, ku, g, frob2, sqrt_pr = U_try, c_try, ip_try, pr_try, ku_try, g_try, f2_try, spr_try
                step_size = min(0.25, lr * 1.15)
                accepted = True
                break
            lr *= 0.45
        if not accepted:
            break
        steps_taken = s
        if record_steps and s in record_steps:
            snaps[s] = U.astype(np.float32, copy=True)

    if record_steps:
        for req_s in sorted(record_steps):
            if req_s not in snaps:
                snaps[req_s] = U.astype(np.float32, copy=True)

    info = {
        "capital_init": float(cap0),
        "capital_final": float(cap),
        "monotone_gain": bool(cap >= cap0 - 1e-12),
        "I_phi_final": float(i_phi),
        "pr_final": float(pr),
        "steps_requested": int(steps),
        "steps_run": int(steps_taken),
    }
    return U, info, snaps


def insert_queries_sparse_clr(
    W_qa: sparse.csr_matrix,
    Z_anchor: np.ndarray,
    *,
    clr_steps: int = CLR_STEPS,
    clr_eta: float = CLR_ETA,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Inductive query insertion onto 50K sphere: BOTH living Bessel CLR (dK/dt!=0) and static secular (dK/dt=0)."""
    from scipy.special import i0e, i1e

    n_q = W_qa.shape[0]
    n_a, dim = Z_anchor.shape
    C_a = (Z_anchor.T @ Z_anchor) / float(n_a)
    evals, evecs = eigh(C_a, driver="evd")
    for j in range(evecs.shape[1]):
        col = evecs[:, j]
        k_nz = int(np.argmax(np.abs(col)))
        if col[k_nz] < 0.0:
            evecs[:, j] = -col
    lam_scaled = evals * (0.25 / max(float(evals.mean()), 1e-12))

    Z_fixed = np.empty((n_q, dim), dtype=np.float64)
    Z_live = np.empty((n_q, dim), dtype=np.float64)
    rel_motions = np.empty(n_q, dtype=np.float64)

    indptr, indices, data = W_qa.indptr, W_qa.indices, W_qa.data
    for qi in range(n_q):
        st, en = indptr[qi], indptr[qi + 1]
        nb_idx = indices[st:en]
        w0 = np.maximum(data[st:en].astype(np.float64), 1e-6)
        k_eff = max(len(nb_idx), 1)
        w0_norm = w0 / np.maximum(w0.sum(), 1e-12)
        Z_nb = Z_anchor[nb_idx]
        u_fix = solve_unit_sphere_quadratic_exact(w0_norm @ Z_nb, lam_scaled, evecs)
        Z_fixed[qi] = u_fix

        w = w0.copy()
        u = u_fix.copy()
        if clr_steps > 0:
            for _ in range(clr_steps):
                cos_e = Z_nb @ u
                r0 = i1e(w) / np.maximum(i0e(w), 1e-12)
                dw = clr_eta * (cos_e * r0 - 2.0 * w / float(k_eff))
                w = np.clip(w + dw, 1e-6, 50.0)
                wn = w / np.maximum(w.sum(), 1e-12)
                u = solve_unit_sphere_quadratic_exact(wn @ Z_nb, lam_scaled, evecs)
        Z_live[qi] = u
        rel_motions[qi] = float(np.linalg.norm(w - w0) / max(float(np.linalg.norm(w0)), 1e-12))
    return Z_live, Z_fixed, float(np.mean(rel_motions))


# =============================================================================
# Deterministic Zero-Leakage Cohort Mining (50K Anchors + 400/400 Broad 16-Way)
# =============================================================================

def _mol_keys(mol) -> tuple[str, str, str, str]:
    canon = Chem.MolToSmiles(mol, canonical=True)
    ik = Chem.MolToInchiKey(mol)
    conn = ik[:14] if ik else sha256(canon.encode()).hexdigest()[:14]
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    skel = scaffold_to_carbon_skeleton(scaf) if scaf else ""
    return canon, conn, scaf, skel


def recompute_ordinary_and_skeleton_scaffolds(smiles_list: list[str]) -> tuple[set[str], set[str]]:
    """Recompute BOTH ordinary non-chiral Bemis-Murcko scaffolds AND carbon-skeleton scaffolds directly from SMILES."""
    ord_scaffs: set[str] = set()
    skel_scaffs: set[str] = set()
    for smi in smiles_list:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        if sc:
            ord_scaffs.add(sc)
            sk = scaffold_to_carbon_skeleton(sc)
            if sk:
                skel_scaffs.add(sk)
    return ord_scaffs, skel_scaffs


def load_complete_l1_to_l20_exclusions(
    woven_archive_dir: Path,
    l16_results_dir: Path,
    l18_bundle_dir: Path,
    l19b_bundle_dir: Path,
    l20_bundle_dir: Path,
) -> tuple[set[str], set[str], dict[str, set[str]], dict]:
    """Load ALL L1..L20 connectivity keys AND the union of historical carbon-skeleton + freshly recomputed ordinary
    non-chiral Bemis-Murcko scaffolds across L18, L19B, L20_CAL, and L20_TEST (both twins!)."""
    excl_keys, excl_scaffs = load_all_l1_to_l19b_exclusions(
        woven_archive_dir, l16_results_dir, l18_bundle_dir, l19b_bundle_dir
    )
    cohort_scaffs_by_source: dict[str, set[str]] = {}

    def _collect_smiles(rows: list[dict]) -> list[str]:
        out = []
        for r in rows:
            sm = r.get("smiles")
            if isinstance(sm, list):
                out.extend(sm)
            elif isinstance(sm, str):
                out.append(sm)
        return out

    # Recompute ordinary Murcko + skeleton scaffolds directly from L18 SMILES
    d18 = json.loads((l18_bundle_dir / "broader_cohort.json").read_text())
    sm18 = _collect_smiles(d18.get("anchors", []) + d18.get("cal_pairs", []) + d18.get("test_pairs", []))
    o18, s18 = recompute_ordinary_and_skeleton_scaffolds(sm18)
    cohort_scaffs_by_source["L18"] = o18
    excl_scaffs |= o18 | s18

    # Recompute ordinary Murcko + skeleton scaffolds directly from L19B SMILES (both twins)
    d19 = json.loads((l19b_bundle_dir / "l19_broader_fresh_cohort.json").read_text())
    sm19 = _collect_smiles(d19.get("l19_fresh_pairs", []))
    o19, s19 = recompute_ordinary_and_skeleton_scaffolds(sm19)
    cohort_scaffs_by_source["L19B"] = o19
    excl_scaffs |= o19 | s19

    # Verify exact pinned L20 cohort SHA-256 and recompute ordinary Murcko + skeleton scaffolds from BOTH twins
    l20_path = l20_bundle_dir / "l20_comp_cohort.json"
    l20_cohort_sha = digest(l20_path)
    if l20_cohort_sha != EXPECTED_L20_COHORT_SHA256:
        raise ValueError(f"L20 cohort SHA-256 mismatch: {l20_cohort_sha} != {EXPECTED_L20_COHORT_SHA256}")
    l20_cohort = json.loads(l20_path.read_text())
    for name, plist in (("L20_CAL", l20_cohort["cal_pairs"]), ("L20_TEST", l20_cohort["test_pairs"])):
        for p in plist:
            excl_keys.update(p["key"])
            if p.get("scaffold"):
                excl_scaffs.add(p["scaffold"])
        o20, s20 = recompute_ordinary_and_skeleton_scaffolds(_collect_smiles(plist))
        cohort_scaffs_by_source[name] = o20
        excl_scaffs |= o20 | s20

    excl_scaffs.discard("")
    return excl_keys, excl_scaffs, cohort_scaffs_by_source, {
        "l20_cohort": l20_cohort,
        "l20_cohort_sha256": l20_cohort_sha,
    }


def _natural_continent_id(mol) -> int:
    """Post-hoc human continent label for flagship 50K visualization ONLY (never seen by physics!).
    0: Aliphatic Oil (non-aromatic, low TPSA)
    1: Polar Aliphatic / Sugars & Alcohols (non-aromatic, polar)
    2: Aromatic Hydrocarbon / Lipophilic Benzene (aromatic, N-free, halogen-free)
    3: Nitrogen Heterocycle / Amine Aromatic (aromatic, has N, halogen-free)
    4: Halogenated Aromatic / Organic (has F/Cl/Br/I)
    5: Sulfur / Oxygen-Rich Aromatic (aromatic, polar or S, N-free, halogen-free)
    """
    elems = {a.GetAtomicNum() for a in mol.GetAtoms()}
    has_arom = any(a.GetIsAromatic() for a in mol.GetAtoms())
    has_hal = bool(elems & HALOGEN_ELEMS)
    has_n = 7 in elems
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    if has_hal:
        return 4
    if not has_arom:
        return 1 if tpsa >= 60.0 else 0
    if has_n:
        return 3
    if tpsa >= 60.0 or 16 in elems:
        return 5
    return 2


def mine_50k_anchors_and_broad_cohorts(
    pubchem_dir: Path,
    sources: dict,
    excl_keys: set[str],
    excl_scaffs: set[str],
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Deterministically mine 50,000 uncurated PubChem anchors (shard_001..005) + 400/400 broad 16-way (shard_006..015)."""
    used_keys = set(excl_keys)
    used_scaffs = {s for s in excl_scaffs if s}

    # 1. Verify & mine 50,000 uncurated organic anchors across shard_001..shard_005 (10,000 per shard!)
    anchors: list[dict] = []
    per_shard_target = N_ANCHORS // len(sources["anchor_shards"])
    for fname, exp_sha in sorted(sources["anchor_shards"].items()):
        sp = pubchem_dir / fname
        if not sp.exists():
            raise FileNotFoundError(f"Missing pinned anchor shard: {sp}")
        if digest(sp) != exp_sha:
            raise ValueError(f"SHA-256 mismatch on {fname}")
        pf = pq.ParquetFile(sp)
        shard_added = 0
        for batch in pf.iter_batches(batch_size=32768, columns=["CID", "SMILES"]):
            if shard_added >= per_shard_target:
                break
            for cid, smi in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                if not smi or "." in smi or len(smi) > 110 or re.search(r"\[\d", smi):
                    continue
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    continue
                hv = m.GetNumHeavyAtoms()
                if hv < HEAVY_MIN or hv > HEAVY_MAX:
                    continue
                elems = {a.GetAtomicNum() for a in m.GetAtoms()}
                if not elems.issubset(ALLOWED_ELEMS):
                    continue
                canon, conn, scaf, skel = _mol_keys(m)
                if conn in used_keys:
                    continue
                if (scaf and scaf in excl_scaffs) or (skel and skel in excl_scaffs):
                    continue
                used_keys.add(conn)
                if scaf:
                    used_scaffs.add(scaf)
                if skel:
                    used_scaffs.add(skel)
                anchors.append({
                    "cid": int(cid),
                    "smiles": canon,
                    "key": conn,
                    "scaffold": scaf,
                    "continent": int(_natural_continent_id(m)),
                    "heavy": int(hv),
                })
                shard_added += 1
                if shard_added >= per_shard_target:
                    break
        print(f"  [M2D-L21 prepare] Anchor shard {fname}: +{shard_added} (total={len(anchors)})", flush=True)

    if len(anchors) != N_ANCHORS:
        raise RuntimeError(f"Expected {N_ANCHORS} anchors, got {len(anchors)}")

    # 2. Verify & mine 400 cal + 400 test broad 16-way molecules across shard_006..shard_015 (50/cell total!)
    need_per_cell = BROAD_PER_CELL_CAL + BROAD_PER_CELL_TEST
    pools: dict[tuple[int, int, int, int], list[dict]] = {c: [] for c in CELLS_16}
    for fname, exp_sha in sorted(sources["broad_shards"].items()):
        if all(len(v) >= need_per_cell for v in pools.values()):
            break
        sp = pubchem_dir / fname
        if not sp.exists():
            raise FileNotFoundError(f"Missing pinned broad shard: {sp}")
        if digest(sp) != exp_sha:
            raise ValueError(f"SHA-256 mismatch on {fname}")
        pf = pq.ParquetFile(sp)
        for batch in pf.iter_batches(batch_size=65536, columns=["CID", "SMILES"]):
            need_nh = {(n, h) for (a, p, n, h), v in pools.items() if len(v) < need_per_cell}
            if not need_nh:
                break
            for cid, smi in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                if not smi or "." in smi or len(smi) > 110 or re.search(r"\[\d", smi):
                    continue
                has_n_s = int(("N" in smi) or ("n" in smi))
                has_h_s = int(("F" in smi) or ("Cl" in smi) or ("Br" in smi) or ("I" in smi))
                if (has_n_s, has_h_s) not in need_nh:
                    continue
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    continue
                hv = m.GetNumHeavyAtoms()
                if hv < HEAVY_MIN or hv > HEAVY_MAX:
                    continue
                elems = {a.GetAtomicNum() for a in m.GetAtoms()}
                if not elems.issubset(ALLOWED_ELEMS):
                    continue
                arom = int(any(a.GetIsAromatic() for a in m.GetAtoms()))
                has_n = int(7 in elems)
                has_hal = int(bool(elems & HALOGEN_ELEMS))
                tpsa = float(rdMolDescriptors.CalcTPSA(m))
                logp = float(Crippen.MolLogP(m))
                pol = 0 if (tpsa <= NONPOLAR_TPSA_MAX and logp >= NONPOLAR_LOGP_MIN) else (
                    1 if (tpsa >= POLAR_TPSA_MIN and logp <= POLAR_LOGP_MAX) else -1
                )
                if pol < 0:
                    continue
                cell = (arom, pol, has_n, has_hal)
                if len(pools[cell]) >= need_per_cell:
                    continue
                canon, conn, scaf, skel = _mol_keys(m)
                if conn in used_keys:
                    continue
                if (scaf and scaf in used_scaffs) or (skel and skel in used_scaffs):
                    continue
                used_keys.add(conn)
                if scaf:
                    used_scaffs.add(scaf)
                if skel:
                    used_scaffs.add(skel)
                pools[cell].append({
                    "cid": int(cid),
                    "smiles": canon,
                    "formula": rdMolDescriptors.CalcMolFormula(m),
                    "key": conn,
                    "scaffold": scaf,
                    "arom": arom,
                    "pol": pol,
                    "nitro": has_n,
                    "hal": has_hal,
                    "tpsa": round(tpsa, 2),
                    "logp": round(logp, 3),
                    "heavy": int(hv),
                })
                need_nh = {(n, h) for (a, p, n, h), v in pools.items() if len(v) < need_per_cell}
                if not need_nh:
                    break
        counts_min = min(len(v) for v in pools.values())
        print(f"  [M2D-L21 prepare] Broad shard {fname}: min_cell={counts_min}/{need_per_cell}", flush=True)

    for cell, items in pools.items():
        if len(items) < need_per_cell:
            raise RuntimeError(f"Insufficient broad molecules for cell {cell}: {len(items)} < {need_per_cell}")

    # Interleaved deterministic split: even -> broad_cal (25/cell), odd -> broad_test (25/cell), ordered row-major over CELLS_16!
    broad_cal: list[dict] = []
    broad_test: list[dict] = []
    for row_i in range(BROAD_PER_CELL_CAL):
        for cell in CELLS_16:
            broad_cal.append(pools[cell][2 * row_i])
    for row_i in range(BROAD_PER_CELL_TEST):
        for cell in CELLS_16:
            broad_test.append(pools[cell][2 * row_i + 1])

    # Independent disjointness assertions
    a_keys = {x["key"] for x in anchors}
    bc_keys = {x["key"] for x in broad_cal}
    bt_keys = {x["key"] for x in broad_test}
    a_sc = {x["scaffold"] for x in anchors if x["scaffold"]}
    bc_sc = {x["scaffold"] for x in broad_cal if x["scaffold"]}
    bt_sc = {x["scaffold"] for x in broad_test if x["scaffold"]}
    assert not (a_keys & excl_keys) and not (bc_keys & excl_keys) and not (bt_keys & excl_keys)
    assert not (a_keys & bc_keys) and not (a_keys & bt_keys) and not (bc_keys & bt_keys)
    assert not (a_sc & bc_sc) and not (a_sc & bt_sc) and not (bc_sc & bt_sc)

    cont_counts = {str(k): sum(1 for x in anchors if x["continent"] == k) for k in range(6)}
    stats = {
        "n_anchors": len(anchors),
        "n_broad_cal": len(broad_cal),
        "n_broad_test": len(broad_test),
        "n_broad_fg": BROAD_FG_PER_CELL * len(CELLS_16),
        "anchor_continent_counts": cont_counts,
        "anchor_unique_scaffolds": len(a_sc),
    }
    return anchors, broad_cal, broad_test, stats


def eval_calibration_cv(
    Z_broad_cal: np.ndarray,
    broad_cal: list[dict],
    Z_l20_cal: np.ndarray,
    l20_cal_pairs: list[dict],
) -> dict:
    """Strictly calibration-only 5-fold CV for BOTH Benchmark A (16-way) and Benchmark B (L20 surgical twins)."""
    D = Z_broad_cal.shape[1]
    N_b = len(broad_cal)
    by = np.array([[x["arom"], x["pol"], x["nitro"], x["hal"]] for x in broad_cal], dtype=int)
    folds_b = np.arange(N_b) % 5
    preds = np.zeros((N_b, 4), dtype=int)
    for f in range(5):
        va = folds_b == f
        tr = ~va
        mu = Z_broad_cal[tr].mean(0)
        xtr, xva = Z_broad_cal[tr] - mu, Z_broad_cal[va] - mu
        cov = (xtr.T @ xtr) / float(tr.sum()) + 0.05 * np.eye(D)
        for ax in range(4):
            ytr = 2.0 * by[tr, ax] - 1.0
            w = np.linalg.solve(cov, (xtr.T @ ytr) / float(tr.sum()))
            preds[va, ax] = (xva @ w > 0).astype(int)

    n_p = len(l20_cal_pairs)
    yc = np.array([1.0 if p["ring_chem"] == "pyridine" else -1.0 for p in l20_cal_pairs for _ in range(2)])
    yp = np.array([1.0 if p["polarity"] == "polar" else -1.0 for p in l20_cal_pairs for _ in range(2)])
    gmap = {"2-3": 0, "2-4": 1, "3-4": 2}
    gp = np.array([gmap[p["group"]] for p in l20_cal_pairs], dtype=int)
    sites = np.array([[0, 1], [0, 2], [1, 2]])
    ang = np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])
    y3 = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    zp = Z_l20_cal.reshape(n_p, 2, D)
    hc, hp, hli, hlp = [], [], [], []
    for f in range(5):
        va_p = (np.arange(n_p) % 5) == f
        tr_p = ~va_p
        tr_m, va_m = np.repeat(tr_p, 2), np.repeat(va_p, 2)
        mu = Z_l20_cal[tr_m].mean(0)
        xtr, xva = Z_l20_cal[tr_m] - mu, Z_l20_cal[va_m] - mu
        cov = (xtr.T @ xtr) / float(len(xtr)) + 0.05 * np.eye(D)
        wc = np.linalg.solve(cov, (xtr.T @ yc[tr_m]) / float(len(xtr)))
        wp = np.linalg.solve(cov, (xtr.T @ yp[tr_m]) / float(len(xtr)))
        hc.extend((((xva @ wc) * yc[va_m]) > 0).tolist())
        hp.extend((((xva @ wp) * yp[va_m]) > 0).tolist())
        dx = zp[tr_p, 0] - zp[tr_p, 1]
        dy = y3[sites[gp[tr_p], 0]] - y3[sites[gp[tr_p], 1]]
        ml = np.linalg.solve((dx.T @ dx) / float(tr_p.sum()) + 0.005 * np.eye(D), (dx.T @ dy) / float(tr_p.sum()))
        qv = (zp[va_p] - mu) @ ml
        qv /= np.maximum(np.linalg.norm(qv, axis=-1, keepdims=True), 1e-12)
        for ki, gi in enumerate(gp[va_p]):
            sa, sb = sites[gi]
            da = float(qv[ki, 0] @ (y3[sa] - y3[sb]))
            db = float(qv[ki, 1] @ (y3[sb] - y3[sa]))
            hli.append(0.5 * ((da > 0) + (db > 0)))
            hlp.append(float(da + db > 0))

    return {
        "broad_16way_cv": {
            "arom_acc": float(np.mean(preds[:, 0] == by[:, 0])),
            "pol_acc": float(np.mean(preds[:, 1] == by[:, 1])),
            "nitro_acc": float(np.mean(preds[:, 2] == by[:, 2])),
            "hal_acc": float(np.mean(preds[:, 3] == by[:, 3])),
            "exact_16way": float(np.mean(np.all(preds == by, axis=1))),
        },
        "surgical_l20_cal_cv": {
            "ring_acc": float(np.mean(hc)),
            "water_acc": float(np.mean(hp)),
            "layout_ind_acc": float(np.mean(hli)),
            "layout_pair_acc": float(np.mean(hlp)),
        },
    }


def build_flagship_50k_animation_export(
    K_norm: sparse.csr_matrix,
    anchors_s: list[dict],
    W_bt_a: sparse.csr_matrix,
    broad_test: list[dict],
    W_lt_a: sparse.csr_matrix,
    l20_test_pairs: list[dict],
) -> dict:
    """Run genuine pure-random-init ZeroNN settling over ALL 50,000 molecules at D=32 and export stratified 2,400-dot viewport."""
    t0 = time.time()
    n = K_norm.shape[0]
    rng = np.random.default_rng(SEED_PREP + 2026)
    Z0 = rng.standard_normal((n, FLAGSHIP_DIM))
    Z0 /= np.linalg.norm(Z0, axis=1, keepdims=True)

    keep_steps = [0, 1, 2, 3, 5, 8, 12, 17, 23, 29, 35, FLAGSHIP_STEPS]
    Zf, settle_info, snaps = settle_sparse_coherence_capital(
        K_norm, Z0, steps=FLAGSHIP_STEPS, record_steps=set(keep_steps)
    )
    print(f"  [M2D-L21 prepare] Flagship 50K random-init ZeroNN settling ({FLAGSHIP_DIM}D): "
          f"cap {settle_info['capital_init']:.3f} -> {settle_info['capital_final']:.3f} in {time.time()-t0:.1f}s", flush=True)

    # Fixed 3D PCA projection of final 50,000-molecule settled sphere (preserving true interior 3D spread!)
    mu = Zf.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd((Zf - mu)[::5], full_matrices=False)  # 10,000-row SVD is super fast & exact
    B3 = Vt[:3].T

    P_fin_all = (Zf - mu) @ B3
    # Scale by 99th percentile radius so the sprawling organic cloud fills radius 0.94 gracefully (no flat-arc squeezing!)
    r_scale = float(np.percentile(np.linalg.norm(P_fin_all, axis=1), 99.0))
    P_fin_all = np.clip(P_fin_all / max(r_scale, 1e-12) * 0.94, -1.0, 1.0)

    # Deterministic stratified viewport of 2,400 anchors across all 6 natural organic continents
    conts_all = np.array([a["continent"] for a in anchors_s], dtype=int)
    view_idx_list = []
    per_c = FLAGSHIP_VIEWPORT_N // 6
    for c_id in range(6):
        c_idxs = np.where(conts_all == c_id)[0]
        take = min(len(c_idxs), per_c)
        chosen = c_idxs[np.linspace(0, len(c_idxs) - 1, take, dtype=int)]
        view_idx_list.extend(chosen.tolist())
    # Fill any remainder deterministically
    rem = FLAGSHIP_VIEWPORT_N - len(view_idx_list)
    if rem > 0:
        used_v = set(view_idx_list)
        for i in range(n):
            if i not in used_v:
                view_idx_list.append(i)
                if len(view_idx_list) >= FLAGSHIP_VIEWPORT_N:
                    break
    view_idx = np.array(sorted(view_idx_list[:FLAGSHIP_VIEWPORT_N]), dtype=int)
    idx_to_v = {int(orig): vi for vi, orig in enumerate(view_idx)}

    # Collect ~600 real strongest bond-chart edges WITHIN the 2,400 viewport for the Link Bonds step
    edges = []
    indptr, indices, data = K_norm.indptr, K_norm.indices, K_norm.data
    cand_e = []
    for vi, orig in enumerate(view_idx):
        st, en = indptr[orig], indptr[orig + 1]
        for jj, wv in zip(indices[st:en], data[st:en]):
            vj = idx_to_v.get(int(jj))
            if vj is not None and vi < vj:
                cand_e.append((float(wv), vi, vj))
    for _, a, b in sorted(cand_e, reverse=True)[:650]:
        edges.append([a, b])

    # Compute 3D continent separation accuracy on the 2,400 viewport across saved frames
    v_cont = conts_all[view_idx]
    P_v_fin = P_fin_all[view_idx]
    cents = np.stack([P_v_fin[v_cont == c].mean(0) for c in range(6)])

    frames = []
    for s in keep_steps:
        Zs = snaps[s].astype(np.float64)
        # Compute real global capital on all 50,000 molecules at step s
        ku_s = K_norm @ Zs
        ip_s = float(np.sum(Zs * ku_s)) / float(n)
        g_s = Zs.T @ Zs
        pr_s = float((n * n) / max(float(np.sum(g_s * g_s)), 1e-12))
        cap_s = ip_s * np.sqrt(pr_s)

        Ps = ((Zs[view_idx] - mu) @ B3) / max(r_scale, 1e-12) * 0.94
        # Soft clamp radius <= 0.98
        rn = np.linalg.norm(Ps, axis=1, keepdims=True)
        Ps = np.where(rn > 0.98, Ps * (0.98 / np.maximum(rn, 1e-12)), Ps)
        d2 = np.sum((Ps[:, None, :] - cents[None, :, :]) ** 2, axis=2)
        c_acc = float(np.mean(np.argmin(d2, axis=1) == v_cont))
        frames.append({
            "step": int(s),
            "cap": round(cap_s, 3),
            "i_phi": round(ip_s, 3),
            "pr": round(pr_s, 1),
            "continent_acc_3d": round(c_acc * 100.0, 1),
            "pts": [round(float(v), 3) for v in Ps.ravel()],
        })

    # Project 4 iconic unseen showcase molecules from broad_test + l20_test onto the exact same 3D globe!
    drops = []
    # Pick 2 diverse unseen broad_test molecules (e.g., non-aromatic polar sugar-like & halogenated aromatic) + 2 L20 unseen twins!
    def _drop_pos(W_row):
        st, en = W_row.indptr[0], W_row.indptr[1]
        nb = W_row.indices[st:en]
        w = np.maximum(W_row.data[st:en].astype(np.float64), 1e-6)
        w /= w.sum()
        zq = w @ Zf[nb]
        zq /= max(float(np.linalg.norm(zq)), 1e-12)
        pq = ((zq - mu[0]) @ B3) / max(r_scale, 1e-12) * 0.94
        rn = float(np.linalg.norm(pq))
        if rn > 0.98:
            pq = pq * (0.98 / rn)
        # Find nearest viewport neighbors for clean tether drawing
        d2_v = np.sum((P_v_fin - pq[None, :]) ** 2, axis=1)
        near_v = np.argsort(d2_v)[:10].tolist()
        return [round(float(v), 3) for v in pq], near_v

    # Broad unseen drops: (0,1,0,0) Aliphatic Polar N-free Hal-free (sugar/polyol-like!) and (1,0,1,1) Aromatic Oil N+Halogen
    for target_cell, tag in [((0, 1, 0, 0), "Aliphatic · Water · N-free · Hal-free"), ((1, 0, 1, 1), "Aromatic · Oil · Nitrogen · Halogen")]:
        bi = next(i for i, x in enumerate(broad_test) if (x["arom"], x["pol"], x["nitro"], x["hal"]) == target_cell)
        pos, near_v = _drop_pos(W_bt_a.getrow(bi))
        drops.append({
            "source": "broad_test",
            "index": int(bi),
            "cid": int(broad_test[bi]["cid"]),
            "formula": broad_test[bi]["formula"],
            "label": tag,
            "pos": pos,
            "viewport_neighbors": near_v,
        })

    # L20 unseen surgical twins: BOTH members of two iconic ortho/para pairs + hero showcase CIDs
    l20_cids = [int(c) for p in l20_test_pairs for c in p["cid"]]
    showcase_pairs = []
    for cid_target, prefix in [(8278355, "Benzene · Oil"), (69138416, "Pyridine · Water")]:
        if cid_target in l20_cids:
            pi = l20_cids.index(cid_target) // 2
            pair = l20_test_pairs[pi]
            g_sites = {"2-3": ("Ortho", "Meta"), "2-4": ("Ortho", "Para"), "3-4": ("Meta", "Para")}[pair["group"]]
            for slot in (0, 1):
                li = 2 * pi + slot
                pos, near_v = _drop_pos(W_lt_a.getrow(li))
                drops.append({
                    "source": "l20_test",
                    "pair_index": int(pi),
                    "slot": int(slot),
                    "index": int(li),
                    "cid": int(pair["cid"][slot]),
                    "formula": pair.get("formula", ""),
                    "label": f"Unseen Twin: {prefix} · {g_sites[slot]}",
                    "pos": pos,
                    "viewport_neighbors": near_v,
                })

    return {
        "n_total_anchors": n,
        "n_viewport": len(view_idx),
        "settle_dim": FLAGSHIP_DIM,
        "settle_info": settle_info,
        "continent_names": [
            "Aliphatic Oils",
            "Polar Aliphatics & Sugars",
            "Lipophilic Benzenoids",
            "Nitrogen Heterocycles",
            "Halogenated Organics",
            "Polar / Sulfur Aromatics",
        ],
        "continents": v_cont.tolist(),
        "cids": [int(anchors_s[i]["cid"]) for i in view_idx],
        "edges": edges,
        "frames": frames,
        "unseen_drops": drops,
    }


def build_texts_payload() -> dict:
    w_broad = verify_broad_wording_safety()
    l20_texts = build_l20_texts_payload()
    return {
        "system_prompt": SYSTEM_PROMPT,
        "broad": {
            "axis_cal_prompts": BROAD_AXIS_CAL_PROMPTS,
            "generic_axis_atlas_clauses": BROAD_GENERIC_ATLAS_CLAUSES,
            "fc_user_prompt": BROAD_FC_USER_PROMPT,
            "comp_templates": BROAD_COMP_TEMPLATES,
            "comp_template_order": list(BROAD_COMP_TEMPLATES.keys()),
            "fg_direct_prompt": BROAD_FG_DIRECT_PROMPT,
            "wording_checks": w_broad,
        },
        "surgical_l20": l20_texts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & seal M2D-L21 50,000-molecule universal manifold bundle.")
    ap.add_argument("pubchem_dir", type=Path)
    ap.add_argument("woven_archive_dir", type=Path)
    ap.add_argument("l16_results_dir", type=Path)
    ap.add_argument("l18_bundle_dir", type=Path)
    ap.add_argument("l19b_bundle_dir", type=Path)
    ap.add_argument("l20_bundle_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--sources", type=Path, default=HERE / "sources.json")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    commit, dirty = git_head()
    if dirty and not args.allow_dirty:
        raise RuntimeError("Dirty git working tree rejected in confirmatory bundle seal (pass --allow-dirty for dev).")

    texts = build_texts_payload()
    sources = json.loads(args.sources.read_text())

    # 1. Load complete historical exclusion universe (L1..L20, BOTH ordinary Murcko & carbon-skeleton scaffolds!)
    excl_keys, excl_scaffs, hist_ord_scaffs, l20_meta = load_complete_l1_to_l20_exclusions(
        args.woven_archive_dir, args.l16_results_dir, args.l18_bundle_dir, args.l19b_bundle_dir, args.l20_bundle_dir
    )
    l20_cohort = l20_meta["l20_cohort"]
    l20_cal_pairs = l20_cohort["cal_pairs"]
    l20_test_pairs = l20_cohort["test_pairs"]
    l20_cohort_sha = l20_meta["l20_cohort_sha256"]
    print(f"[M2D-L21 prepare] Loaded complete exclusion universe (ordinary + skeleton): {len(excl_keys)} keys, {len(excl_scaffs)} scaffolds", flush=True)

    # 2. Mine 50,000 uncurated PubChem anchors + 400/400 broad 16-way cohorts
    anchors, broad_cal, broad_test, mine_stats = mine_50k_anchors_and_broad_cohorts(
        args.pubchem_dir, sources, excl_keys, excl_scaffs
    )

    # Independent post-mining ordinary Murcko scaffold audit across Anchors, Broad_CAL, Broad_TEST, L18, L19B, L20_CAL, L20_TEST!
    a_ord_sc = {x["scaffold"] for x in anchors if x["scaffold"]}
    bc_ord_sc = {x["scaffold"] for x in broad_cal if x["scaffold"]}
    bt_ord_sc = {x["scaffold"] for x in broad_test if x["scaffold"]}
    for h_name, h_sc in hist_ord_scaffs.items():
        if a_ord_sc & h_sc:
            raise AssertionError(f"Ordinary Murcko scaffold leak Anchors x {h_name}: {len(a_ord_sc & h_sc)}")
        if bc_ord_sc & h_sc:
            raise AssertionError(f"Ordinary Murcko scaffold leak Broad_CAL x {h_name}: {len(bc_ord_sc & h_sc)}")
        if bt_ord_sc & h_sc:
            raise AssertionError(f"Ordinary Murcko scaffold leak Broad_TEST x {h_name}: {len(bt_ord_sc & h_sc)}")
    print("[M2D-L21 prepare] Independent post-mining ordinary Murcko scaffold audit: 0 collisions across L18/L19B/L20/Broad!", flush=True)

    # Sort anchors strictly by label-independent canonical graph SHA-256 BEFORE standardization & k-NN graph!
    anchor_hashes = [sha256(a["smiles"].encode()).hexdigest() for a in anchors]
    perm = np.array(sorted(range(len(anchors)), key=lambda i: (anchor_hashes[i], i)), dtype=np.int64)
    anchors_s = [anchors[int(i)] for i in perm]

    # 3. Verify atom-order invariance across 128 diverse molecules (anchors + broad + L20)
    inv_sample = [a["smiles"] for a in anchors_s[:64]] + [b["smiles"] for b in broad_cal[:32]] + [l20_cal_pairs[i]["smiles"][0] for i in range(32)]
    inv_errs = verify_universal_atom_order_invariance(inv_sample, n_perms=3)
    print(f"[M2D-L21 prepare] Atom-order invariance verified (128 mols x 3 perms): {inv_errs}", flush=True)

    # 4. Extract universal pure-physics features across ALL 52,000 molecules!
    anchor_smis = [a["smiles"] for a in anchors_s]
    bc_smis = [b["smiles"] for b in broad_cal]
    bt_smis = [b["smiles"] for b in broad_test]
    lc_smis = [s for p in l20_cal_pairs for s in p["smiles"]]
    lt_smis = [s for p in l20_test_pairs for s in p["smiles"]]
    all_smis = anchor_smis + bc_smis + bt_smis + lc_smis + lt_smis
    t_f = time.time()
    e_all, rc_all, p_all, ap_all, tt_all, gg_all, rs_all = featurize_universal_parallel(all_smis, n_workers=args.workers)
    print(f"[M2D-L21 prepare] Extracted universal pure-physics features for {len(all_smis)} mols in {time.time()-t_f:.1f}s", flush=True)

    N_a = len(anchor_smis)
    N_bc = len(bc_smis)
    N_bt = len(bt_smis)
    N_lc = len(lc_smis)
    s_bc = slice(N_a, N_a + N_bc)
    s_bt = slice(N_a + N_bc, N_a + N_bc + N_bt)
    s_lc = slice(N_a + N_bc + N_bt, N_a + N_bc + N_bt + N_lc)
    s_lt = slice(N_a + N_bc + N_bt + N_lc, len(all_smis))

    # Standardize strictly on the 50,000 uncurated anchors!
    def _std_unit(X: np.ndarray) -> np.ndarray:
        mu, sd, keep = fit_anchor_standardizer(X[:N_a])
        Z = apply_anchor_standardizer(X, mu, sd, keep)
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)

    B_elem = _std_unit(e_all)
    B_rc = _std_unit(rc_all)
    B_pol = _std_unit(p_all)
    B_ap = ap_all / np.maximum(np.linalg.norm(ap_all, axis=1, keepdims=True), 1e-12)
    B_tt = tt_all / np.maximum(np.linalg.norm(tt_all, axis=1, keepdims=True), 1e-12)
    B_gg = _std_unit(gg_all)
    B_rs = _std_unit(rs_all)
    B_topo = np.hstack([B_ap * 0.5, B_tt * 0.5, B_gg * 0.5, B_rs * 1.2])
    B_topo /= np.maximum(np.linalg.norm(B_topo, axis=1, keepdims=True), 1e-12)

    Phi_all = np.hstack([B_elem * 1.25, B_rc * 0.85, B_pol * 1.0, B_topo * 1.0]).astype(np.float32)

    # 5. Build exact 50,000-node zero-diagonal sparse k=32 bond-chart graph (2.5 billion exact pairwise similarities!)
    t_g = time.time()
    Phi_a = Phi_all[:N_a]
    W_aa = sparse_topk_cosine_rbf(Phi_a, Phi_a, k=K_NN, sharp=COS_SHARP, batch=1024, exclude_self=True)
    W_aa = W_aa.maximum(W_aa.T).tocsr()
    if float(np.max(np.abs(W_aa.diagonal()))) != 0.0:
        raise AssertionError("Non-zero diagonal detected in symmetrized 50K anchor graph W_aa!")
    deg = np.asarray(W_aa.sum(axis=1)).ravel()
    inv_s = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    K_norm = (sparse.diags(inv_s) @ W_aa @ sparse.diags(inv_s)).tocsr()
    print(f"[M2D-L21 prepare] Built exact 50,000-node zero-diag sparse bond graph (nnz={K_norm.nnz:,}) in {time.time()-t_g:.1f}s", flush=True)

    # 6. Approximate top-512 spectral sphere (univ50k_static) + monotone ZeroNN spectral-dispersion settling
    t_e = time.time()
    evals, V_stat, ray_res = top_k_eigenvectors_shifted_subspace(K_norm, dim=DIM_UNIV)
    Z_stat_a = V_stat / np.maximum(np.linalg.norm(V_stat, axis=1, keepdims=True), 1e-12)
    pr_stat = float((N_a * N_a) / max(float(np.sum((Z_stat_a.T @ Z_stat_a) ** 2)), 1e-12))
    print(f"[M2D-L21 prepare] Top-{DIM_UNIV} static spectral sphere built in {time.time()-t_e:.1f}s "
          f"(rayleigh_res={ray_res}, PR={pr_stat:.1f})", flush=True)

    t_s = time.time()
    Z_live_a, settle_50k_info, _ = settle_sparse_coherence_capital(K_norm, Z_stat_a, steps=SETTLE_STEPS_50K)
    if not settle_50k_info["monotone_gain"]:
        raise RuntimeError(f"Non-monotone 50K settlement: {settle_50k_info}")
    print(f"[M2D-L21 prepare] 50K ZeroNN spectral-dispersion settled in {time.time()-t_s:.1f}s: {settle_50k_info}", flush=True)

    # 7. Inductive query insertion for ALL 4 cohorts (factorized: static / settled_fixedq / live CLR!)
    W_bc_a = sparse_topk_cosine_rbf(Phi_all[s_bc], Phi_a, k=K_NN, sharp=COS_SHARP, batch=512)
    W_bt_a = sparse_topk_cosine_rbf(Phi_all[s_bt], Phi_a, k=K_NN, sharp=COS_SHARP, batch=512)
    W_lc_a = sparse_topk_cosine_rbf(Phi_all[s_lc], Phi_a, k=K_NN, sharp=COS_SHARP, batch=512)
    W_lt_a = sparse_topk_cosine_rbf(Phi_all[s_lt], Phi_a, k=K_NN, sharp=COS_SHARP, batch=512)

    t_q = time.time()
    z_bc_live, z_bc_sfq, m_bc = insert_queries_sparse_clr(W_bc_a, Z_live_a, clr_steps=CLR_STEPS)
    z_bt_live, z_bt_sfq, m_bt = insert_queries_sparse_clr(W_bt_a, Z_live_a, clr_steps=CLR_STEPS)
    z_lc_live, z_lc_sfq, m_lc = insert_queries_sparse_clr(W_lc_a, Z_live_a, clr_steps=CLR_STEPS)
    z_lt_live, z_lt_sfq, m_lt = insert_queries_sparse_clr(W_lt_a, Z_live_a, clr_steps=CLR_STEPS)

    _, z_bc_stat, _ = insert_queries_sparse_clr(W_bc_a, Z_stat_a, clr_steps=0)
    _, z_bt_stat, _ = insert_queries_sparse_clr(W_bt_a, Z_stat_a, clr_steps=0)
    _, z_lc_stat, _ = insert_queries_sparse_clr(W_lc_a, Z_stat_a, clr_steps=0)
    _, z_lt_stat, _ = insert_queries_sparse_clr(W_lt_a, Z_stat_a, clr_steps=0)
    print(f"[M2D-L21 prepare] Inserted all 2,000 query mols (live CLR + settled_fixedq + static) in {time.time()-t_q:.1f}s", flush=True)

    # 8. Bulk 15D controls
    desc_bc = compute_desc_15d(bc_smis)
    desc_bt = compute_desc_15d(bt_smis)
    desc_lc = compute_desc_15d(lc_smis)
    desc_lt = compute_desc_15d(lt_smis)

    # 9. Calibration-only 5-fold CV diagnostics (ZERO test peeking!)
    cv_live = eval_calibration_cv(z_bc_live, broad_cal, z_lc_live, l20_cal_pairs)
    cv_sfq = eval_calibration_cv(z_bc_sfq, broad_cal, z_lc_sfq, l20_cal_pairs)
    cv_stat = eval_calibration_cv(z_bc_stat, broad_cal, z_lc_stat, l20_cal_pairs)
    print("[M2D-L21 prepare] Calibration-only 5-fold CV (univ50k_live):", json.dumps(cv_live, indent=2), flush=True)
    print("[M2D-L21 prepare] Calibration-only 5-fold CV (univ50k_settled_fixedq):", json.dumps(cv_sfq, indent=2), flush=True)
    print("[M2D-L21 prepare] Calibration-only 5-fold CV (univ50k_static):", json.dumps(cv_stat, indent=2), flush=True)

    # 10. Genuine 50,000-molecule random-init ZeroNN settling trajectory for flagship animation!
    flagship_frames = build_flagship_50k_animation_export(
        K_norm, anchors_s, W_bt_a, broad_test, W_lt_a, l20_test_pairs
    )

    # 11. Save compact sealed bundle (only the 2,000 query embeddings + labels + metadata -> ~12 MB!)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cohort_path = args.out_dir / "l21_cohort.json"
    cohort_path.write_text(json.dumps({
        "broad_cal": broad_cal,
        "broad_test": broad_test,
        "l20_cal_pairs": l20_cal_pairs,
        "l20_test_pairs": l20_test_pairs,
        "l20_cohort_sha256": l20_cohort_sha,
    }, indent=2))
    texts_path = args.out_dir / "texts.json"
    texts_path.write_text(json.dumps(texts, indent=2))
    flagship_path = args.out_dir / "flagship_50k_frames.json"
    flagship_path.write_text(json.dumps(flagship_frames, separators=(",", ":")))

    gmap = {"2-3": 0, "2-4": 1, "3-4": 2}
    arrays = {
        "broad_cal_live": z_bc_live.astype(np.float32),
        "broad_test_live": z_bt_live.astype(np.float32),
        "broad_cal_settled_fixedq": z_bc_sfq.astype(np.float32),
        "broad_test_settled_fixedq": z_bt_sfq.astype(np.float32),
        "broad_cal_static": z_bc_stat.astype(np.float32),
        "broad_test_static": z_bt_stat.astype(np.float32),
        "broad_cal_desc15d": desc_bc.astype(np.float32),
        "broad_test_desc15d": desc_bt.astype(np.float32),
        "broad_cal_y": np.array([[x["arom"], x["pol"], x["nitro"], x["hal"]] for x in broad_cal], dtype=np.int32),
        "broad_test_y": np.array([[x["arom"], x["pol"], x["nitro"], x["hal"]] for x in broad_test], dtype=np.int32),
        "broad_fg_test_idx": np.arange(BROAD_FG_PER_CELL * len(CELLS_16), dtype=np.int32),
        "l20_cal_live": z_lc_live.astype(np.float32),
        "l20_test_live": z_lt_live.astype(np.float32),
        "l20_cal_settled_fixedq": z_lc_sfq.astype(np.float32),
        "l20_test_settled_fixedq": z_lt_sfq.astype(np.float32),
        "l20_cal_static": z_lc_stat.astype(np.float32),
        "l20_test_static": z_lt_stat.astype(np.float32),
        "l20_cal_desc15d": desc_lc.astype(np.float32),
        "l20_test_desc15d": desc_lt.astype(np.float32),
        "l20_cal_pair_chem": np.array([0 if p["ring_chem"] == "benzene" else 1 for p in l20_cal_pairs], dtype=np.int32),
        "l20_cal_pair_pol": np.array([0 if p["polarity"] == "nonpolar" else 1 for p in l20_cal_pairs], dtype=np.int32),
        "l20_cal_pair_group": np.array([gmap[p["group"]] for p in l20_cal_pairs], dtype=np.int32),
        "l20_test_pair_chem": np.array([0 if p["ring_chem"] == "benzene" else 1 for p in l20_test_pairs], dtype=np.int32),
        "l20_test_pair_pol": np.array([0 if p["polarity"] == "nonpolar" else 1 for p in l20_test_pairs], dtype=np.int32),
        "l20_test_pair_group": np.array([gmap[p["group"]] for p in l20_test_pairs], dtype=np.int32),
        "l20_fg_test_pair_idx": np.arange(120, dtype=np.int32),
    }
    npz_path = args.out_dir / "molecular_l21.npz"
    np.savez_compressed(npz_path, **arrays)

    lock = {
        "experiment": "M2D-L21",
        "evidence_tier": TIER,
        "commit": commit,
        "dirty": dirty,
        "code_sha256": compute_sealed_code_sha256(ROOT),
        "sources_sha256": digest(args.sources),
        "l20_cohort_sha256": l20_cohort_sha,
        "cohort_sha256": digest(cohort_path),
        "texts_sha256": digest(texts_path),
        "molecular_npz_sha256": digest(npz_path),
        "flagship_frames_sha256": digest(flagship_path),
        "mine_stats": mine_stats,
        "excl_keys_total": len(excl_keys),
        "excl_scaffolds_total": len(excl_scaffs),
        "atom_order_invariance": inv_errs,
        "manifold_50k": {
            "n_anchors": N_ANCHORS,
            "dim": DIM_UNIV,
            "k_nn": K_NN,
            "nnz": int(K_norm.nnz),
            "static_rayleigh_res": ray_res,
            "static_pr": pr_stat,
            "live_settle": settle_50k_info,
            "clr_rel_motion": {"broad_cal": m_bc, "broad_test": m_bt, "l20_cal": m_lc, "l20_test": m_lt},
        },
        "cal_5fold_cv": {"univ50k_live": cv_live, "univ50k_settled_fixedq": cv_sfq, "univ50k_static": cv_stat},
        "wording_checks": texts["broad"]["wording_checks"],
        "prep_elapsed_sec": round(time.time() - t_start, 2),
    }
    lock_path = args.out_dir / "lock.json"
    lock_path.write_text(json.dumps(lock, indent=2, sort_keys=True))

    manifest = {
        "molecular_l21.npz": digest(npz_path),
        "texts.json": digest(texts_path),
        "l21_cohort.json": digest(cohort_path),
        "flagship_50k_frames.json": digest(flagship_path),
        "lock.json": digest(lock_path),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"[M2D-L21 prepare] Sealed 50K universal bundle cleanly to {args.out_dir} in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
