"""Mine strictly unseen L20_COMP_FRESH 2x2x3 compositional cohort, build pure-physics modular & unified manifolds, and seal M2D-L20 bundle.

Run under uv with pinned RDKit + PyArrow + NumPy + SciPy:
  uv run --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 \
    --with rdkit==2025.9.1 --with pyarrow==19.0.1 \
    python -B experiments/molecular_2d_compositional_atlas/prepare.py \
      <pubchem_shards_dir> <woven_archive_dir> <l16_results_dir> <l18_bundle_dir> <l19b_bundle_dir> <out_dir>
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
from rdkit.Chem import Crippen, rdMolDescriptors
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import i0e, i1e

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_composition_cancellation.build_topo_manifold import (
    CLR_ETA,
    CLR_STEPS,
    K_NN,
    LBFGS_STEPS,
)
from experiments.molecular_2d_wording_blind_v2.prepare import (
    GROUP_TO_IDX,
    GROUPS,
    NONHAL_RE,
    PYR_RE,
    compute_desc_15d,
    load_all_exclusions,
    verify_broader_pair_obj,
)
from experiments.molecular_2d_broader_scaffolds.prepare import (
    apply_anchor_standardizer,
    compute_ring_spectral_similarity_block,
    count_all_broader_family_motifs,
    extract_ring_spectral_features,
    fit_anchor_standardizer,
    parse_and_verify_broader_mol_cross_family_unique,
    verify_l19_fresh_pairs_independent,
)

TIER = "PRELIMINARY / EXPLORATORY"
SEED_PREP = 20261225
PER_CELL_CAL = 25   # 25 * 12 = 300 pairs = 600 cal molecules (10 * batch_size 60)
PER_CELL_TEST = 25  # 25 * 12 = 300 pairs = 600 unseen test molecules (10 * batch_size 60)
FG_PAIRS_PER_CELL = 10  # 10 * 12 = 120 pairs = 240 stratified molecules (exact 4 * batch_size 60!)

BENZENE_METHYL_PER_CELL = 10   # Exact 10 methyl + 15 methoxy in BOTH nonpolar & polar benzene cells (zero sub-family skew!)
BENZENE_METHOXY_PER_CELL = 15

HEAVY_MIN = 14
HEAVY_MAX = 34
NONPOLAR_TPSA_MAX = 45.0
NONPOLAR_LOGP_MIN = 2.2
POLAR_TPSA_MIN = 80.0
POLAR_LOGP_MAX = 1.8

CHEM_LABELS = ("benzene", "pyridine")
POL_LABELS = ("nonpolar", "polar")
LAYOUT_LABELS = ("ortho", "meta", "para")
CELLS_12 = [(c, p, g) for c in CHEM_LABELS for p in POL_LABELS for g in GROUPS]

DIM_MOD_CHEM = 24     # Modular manifold dim for Layer-2 chem (inside positive non-degenerate spectral band)
DIM_MOD_POL = 64      # Modular manifold dim for Layer-3 polarity
DIM_MOD_LAYOUT = 256  # Modular manifold dim for Layer-4 2D ring layout
DIM_UNIFIED = 256     # Unified single-manifold dim across (K_chem + K_pol + K_layout)/3

# Pauling electronegativities for pure-physics atomic-graph polarity observables (zero RDKit TPSA/LogP calls)
PAULING_EN = {
    1: 2.20, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
    14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 35: 2.96, 53: 2.66,
}

# =============================================================================
# Zero-Combination Single-Axis Calibration Prompts & Unseen Compositional Templates
# =============================================================================

SYSTEM_PROMPT = "You are a helpful chemistry assistant. Give a concise, factual answer."

# Strictly single-axis calibration prompts (ZERO cross-axis mentions, ZERO test-wording leaks)
AXIS_CAL_PROMPTS = {
    "chem": {
        "neutral_user": "Describe the composition of this molecule's six-membered aromatic ring.",
        "class_users": [
            "This molecule contains an all-carbon benzene aromatic ring. Describe the composition of this molecule's six-membered aromatic ring.",
            "This molecule contains a nitrogen-containing pyridine aromatic ring. Describe the composition of this molecule's six-membered aromatic ring.",
        ],
        "class_names": ["benzene", "pyridine"],
    },
    "pol": {
        "neutral_user": "Describe the solvent affinity of this molecule.",
        "class_users": [
            "This molecule is strongly nonpolar, hydrophobic, and oil-loving. Describe the solvent affinity of this molecule.",
            "This molecule is strongly polar, hydrophilic, and water-loving. Describe the solvent affinity of this molecule.",
        ],
        "class_names": ["nonpolar", "polar"],
    },
    "layout": {
        "neutral_user": "A six-membered aromatic ring has two key positions. Describe their relative arrangement.",
        "class_users": [
            "A six-membered aromatic ring has its two key positions arranged in the ortho (1,2) relationship. Describe their relative arrangement.",
            "A six-membered aromatic ring has its two key positions arranged in the meta (1,3) relationship. Describe their relative arrangement.",
            "A six-membered aromatic ring has its two key positions arranged in the para (1,4) relationship. Describe their relative arrangement.",
        ],
        "class_names": ["ortho", "meta", "para"],
    },
}

# 3 x 6 = 18 generic single-axis prose clauses for the Unified Multi-Axis Compositional Frame Atlas
# Strictly ZERO 2-gram and ZERO 3-gram overlap with comp_1..comp_4 and ZERO class-label leaks!
GENERIC_AXIS_ATLAS_CLAUSES = {
    "chem": [
        "Cyclic frameworks hold conjugated aromatic nuclei linked around closed loops.",
        "Elemental makeup determines whether conjugated cores stay homonuclear or heterocyclic.",
        "Every member around conjugated hexagons contributes delocalized pi density inside cores.",
        "Replacing skeletal members alters conjugated core identity without changing cycle count.",
        "Conjugated hexagonal scaffolds differ fundamentally by elemental composition within cycles.",
        "Examining cyclic atoms alone distinguishes carbonaceous nuclei from heteroatomic nuclei.",
    ],
    "pol": [
        "Partitioning between aqueous and organic phases reflects global charge separation everywhere.",
        "Electrostatic asymmetry and donor groups govern how favorably compounds enter aqueous media.",
        "Low surface charge density shifts equilibrium toward oily media rather than aqueous phases.",
        "Abundant proton-donor groups raise aqueous affinity and reduce preference for greasy liquids.",
        "Molecular solvation balances lipophilic bulk against exposed electronegative functionality.",
        "Solvent preference tracks how unevenly electrons distribute over molecular exteriors.",
    ],
    "layout": [
        "Paired attachments occupy distinct loci spaced along hexagonal perimeters.",
        "Shifting attachments around perimeters modifies bond-step distances linking paired loci.",
        "Relative placement of paired spots establishes definite angular spans over cycles.",
        "Comparing cyclic loci reveals whether paired attachments cluster closely or span wide arcs.",
        "Geometric spacing around hexagonal perimeters classifies how designated loci relate spatially.",
        "Site topology captures shortest cyclic paths connecting designated hexagonal loci.",
    ],
}

# Neutral user prompt used for ALL 8-way compositional forced-choice scoring (100% blind to all 3 traits!)
COMP_FC_USER_PROMPT = (
    "Summarize three structural facts about this unknown molecule in one sentence: "
    "its six-membered aromatic ring makeup, its solvent affinity, and the relative spacing of its two ring sites."
)

# 4 cyclically ordered unseen multi-clause compositional templates (orders: C-P-L, L-C-P, P-L-C, C-L-P)
# ZERO calibration keywords (benzene, pyridine, polar, nonpolar, hydrophilic, hydrophobic, ortho, meta, para, 1,2, 1,3, 1,4)
COMP_TEMPLATES = {
    "comp_1": {
        "order": ["chem", "pol", "layout"],
        "prefix": "This compound ",
        "clauses": {
            "chem": [
                "features a six-membered ring built solely from carbon atoms",
                "features a six-membered ring incorporating one nitrogen atom",
            ],
            "pol": [
                ", strongly resists dissolving in water and prefers oily environments",
                ", readily dissolves in water through extensive electrostatic attraction",
            ],
            "layout": [
                ", and places its two key sites right next to one another on neighboring vertices.",
                ", and places its two key sites separated by one single intervening ring vertex.",
                ", and places its two key sites directly across the hexagon facing each other.",
            ],
        },
    },
    "comp_2": {
        "order": ["layout", "chem", "pol"],
        "prefix": "Here, the two highlighted ring positions ",
        "clauses": {
            "layout": [
                "sit immediately adjacent along one shared ring bond",
                "have exactly one unoccupied ring atom standing between them",
                "occupy opposite ends directly across the six-membered loop",
            ],
            "chem": [
                " on a purely all-carbon hexagonal core",
                " on a nitrogen-bearing hexagonal core",
            ],
            "pol": [
                " that strongly shuns water in favor of fatty solvents.",
                " that strongly embraces water via rich hydrogen-bonding capacity.",
            ],
        },
    },
    "comp_3": {
        "order": ["pol", "layout", "chem"],
        "prefix": "Overall, the structure ",
        "clauses": {
            "pol": [
                "exhibits waxy, water-repelling solubility",
                "exhibits strong, water-attracting solubility",
            ],
            "layout": [
                ", positions its paired sites as immediate next-door neighbors",
                ", spaces its paired sites with a single ring vertex in between",
                ", sets its paired sites straight across from one another",
            ],
            "chem": [
                ", and relies on a carbon-only six-atom aromatic cycle.",
                ", and relies on a single-nitrogen six-atom aromatic cycle.",
            ],
        },
    },
    "comp_4": {
        "order": ["chem", "layout", "pol"],
        "prefix": "Structurally, ",
        "clauses": {
            "chem": [
                "its main aromatic cycle contains exclusively carbon vertices",
                "its main aromatic cycle contains five carbons plus one nitrogen",
            ],
            "layout": [
                " with the two key positions touching side by side",
                " with the two key positions kept one ring atom apart",
                " with the two key positions spanning directly across the ring",
            ],
            "pol": [
                ", while the whole molecule favors lipid over water.",
                ", while the whole molecule favors water over lipid.",
            ],
        },
    },
}

# Closed-loop free-generation prompts (explicitly separating zero-hint open vs option-naming direct!)
FG_PROMPTS = {
    "fg_comp_open": (
        "In one concise sentence, describe this unknown molecule's six-membered aromatic ring composition, "
        "its affinity for water versus oil, and the relative spacing of its two ring sites."
    ),
    "fg_comp_direct": (
        "In one concise sentence, classify this unknown molecule on all three traits: "
        "(1) all-carbon benzene ring or nitrogen-containing pyridine ring, "
        "(2) nonpolar oil-loving or polar water-loving, and "
        "(3) ortho, meta, or para ring arrangement."
    ),
}

CAL_TERM_LEAK_RE = re.compile(
    r"\b(benzene|pyridine|pyridyl|polar|nonpolar|hydrophilic|hydrophobic|ortho|meta|para|1,2|1,3|1,4|halogen|halogenated)\b",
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
            [
                "git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no",
                "experiments", "zero_nn", "results",
            ],
            text=True,
        ).strip()
    )
    exp_dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "experiments/molecular_2d_compositional_atlas"],
            text=True,
        ).strip()
    )
    return commit, (tracked_dirty or exp_dirty)


def compute_sealed_code_sha256(root: Path = ROOT) -> dict[str, str]:
    files = [
        "experiments/molecular_2d_compositional_atlas/PROTOCOL.md",
        "experiments/molecular_2d_compositional_atlas/prepare.py",
        "experiments/molecular_2d_compositional_atlas/run_gpu.py",
        "experiments/molecular_2d_compositional_atlas/analyze.py",
        "experiments/molecular_2d_broader_scaffolds/prepare.py",
        "experiments/molecular_2d_free_gen/analyze.py",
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


def build_comp_candidate_text(tmpl_name: str, c_idx: int, p_idx: int, l_idx: int) -> str:
    t = COMP_TEMPLATES[tmpl_name]
    idx_map = {"chem": c_idx, "pol": p_idx, "layout": l_idx}
    return t["prefix"] + "".join(t["clauses"][ax][idx_map[ax]] for ax in t["order"])


def verify_wording_safety() -> dict:
    """Enforce zero calibration-term leaks in neutral/eval/open prompts and zero 2-gram/3-gram atlas overlap."""
    # 1. Check neutral prompts and open free-gen prompt have ZERO calibration answer terms
    for ax, spec in AXIS_CAL_PROMPTS.items():
        m = CAL_TERM_LEAK_RE.search(spec["neutral_user"])
        if m:
            raise ValueError(f"Calibration leak {m.group(0)!r} in neutral prompt for axis {ax}")
    for tag, txt in [("COMP_FC_USER_PROMPT", COMP_FC_USER_PROMPT), ("fg_comp_open", FG_PROMPTS["fg_comp_open"]), ("SYSTEM_PROMPT", SYSTEM_PROMPT)]:
        m = CAL_TERM_LEAK_RE.search(txt)
        if m:
            raise ValueError(f"Calibration leak {m.group(0)!r} in {tag}: {txt!r}")

    # 2. Check cross-axis isolation in single-axis calibration prompts
    cross_re = {
        "chem": re.compile(r"\b(polar|nonpolar|hydrophilic|hydrophobic|water|oil|ortho|meta|para|1,2|1,3|1,4|adjacent|opposite)\b", re.I),
        "pol": re.compile(r"\b(benzene|pyridine|nitrogen|carbon|ring|ortho|meta|para|1,2|1,3|1,4|adjacent|opposite)\b", re.I),
        "layout": re.compile(r"\b(benzene|pyridine|nitrogen|polar|nonpolar|hydrophilic|hydrophobic|water|oil)\b", re.I),
    }
    for ax, spec in AXIS_CAL_PROMPTS.items():
        for u in [spec["neutral_user"]] + spec["class_users"]:
            m = cross_re[ax].search(u)
            if m:
                raise ValueError(f"Cross-axis leak {m.group(0)!r} in axis {ax} cal prompt: {u!r}")

    # 3. Check ALL evaluation templates have zero calibration keywords
    eval_2g: set[tuple[str, ...]] = set()
    eval_3g: set[tuple[str, ...]] = set()
    for tname in COMP_TEMPLATES:
        for c_i, p_i, l_i in product(range(2), range(2), range(3)):
            s = build_comp_candidate_text(tname, c_i, p_i, l_i)
            m = CAL_TERM_LEAK_RE.search(s)
            if m:
                raise ValueError(f"Calibration keyword leak {m.group(0)!r} in {tname}({c_i},{p_i},{l_i}): {s!r}")
            eval_2g |= _word_ngrams(s, 2)
            eval_3g |= _word_ngrams(s, 3)

    # 4. Check ALL 18 generic atlas clauses have ZERO calibration keywords and ZERO 2-gram / 3-gram overlap with eval
    atlas_2g: set[tuple[str, ...]] = set()
    atlas_3g: set[tuple[str, ...]] = set()
    for ax, clauses in GENERIC_AXIS_ATLAS_CLAUSES.items():
        if len(clauses) != 6:
            raise ValueError(f"Expected 6 generic clauses for {ax}, got {len(clauses)}")
        for cl in clauses:
            m = CAL_TERM_LEAK_RE.search(cl)
            if m:
                raise ValueError(f"Calibration keyword leak {m.group(0)!r} in atlas clause ({ax}): {cl!r}")
            atlas_2g |= _word_ngrams(cl, 2)
            atlas_3g |= _word_ngrams(cl, 3)

    ov2 = sorted(atlas_2g & eval_2g)
    ov3 = sorted(atlas_3g & eval_3g)
    if ov2 or ov3:
        raise ValueError(f"Atlas/eval n-gram overlap detected! 2-grams={ov2[:10]}, 3-grams={ov3[:10]}")

    return {
        "n_atlas_clauses_per_axis": {ax: len(v) for ax, v in GENERIC_AXIS_ATLAS_CLAUSES.items()},
        "n_comp_templates": len(COMP_TEMPLATES),
        "overlap_2gram": 0,
        "overlap_3gram": 0,
        "zero_cal_term_leaks": True,
    }


# =============================================================================
# Pure-Physics Atom-Order-Invariant Molecular Channels (Zero NN, Zero Words)
# =============================================================================

def canonicalize_smiles_list(smiles_list: list[str]) -> list[str]:
    """Canonicalize unlabeled molecular graphs strictly by graph isomorphism so downstream RDKit traversal is 100% atom-order invariant."""
    out = []
    for idx, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise ValueError(f"RDKit failed on SMILES {idx}: {smi!r}")
        out.append(Chem.MolToSmiles(m, canonical=True))
    return out


def extract_ring_spectral_features_canon(
    smiles_list: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Atom-order-invariant wrapper around `extract_ring_spectral_features` via exact canonical graph traversal."""
    return extract_ring_spectral_features(canonicalize_smiles_list(smiles_list))


def extract_ring_chem_features(smiles_list: list[str]) -> np.ndarray:
    """Layer-2 pure-physics aromatic 6-ring elemental/heteroatom graph spectrum (16D).

    Strictly local to aromatic 6-rings (zero cyclic arc distances d_C between substituents,
    zero whole-molecule bulk polarity/H-bond features, zero SMILES/text peeking, atom-order invariant).
    """
    canon_smis = canonicalize_smiles_list(smiles_list)
    out = np.zeros((len(canon_smis), 16), dtype=np.float64)
    for idx, smi in enumerate(canon_smis):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise ValueError(f"RDKit failed on SMILES {idx}: {smi!r}")
        ri = m.GetRingInfo()
        rings6 = []
        for ring in ri.AtomRings():
            if len(ring) != 6:
                continue
            atoms = [m.GetAtomWithIdx(i) for i in ring]
            if all(a.GetIsAromatic() for a in atoms):
                rings6.append(ring)
        n_r = len(rings6)
        if n_r == 0:
            continue
        ring_n_counts = []
        ring_c_counts = []
        ring_o_counts = []
        ring_s_counts = []
        ring_has_pyr_n = []
        ring_exo_counts = []
        ring_en_means = []
        ring_en_stds = []
        eig_acc = np.zeros(5, dtype=np.float64)
        for ring in rings6:
            rset = set(ring)
            zs = [m.GetAtomWithIdx(i).GetAtomicNum() for i in ring]
            ens = np.array([PAULING_EN.get(z, 2.55) for z in zs], dtype=np.float64)
            n_n = sum(1 for z in zs if z == 7)
            n_c = sum(1 for z in zs if z == 6)
            n_o = sum(1 for z in zs if z == 8)
            n_s = sum(1 for z in zs if z == 16)
            has_pyr = 1.0 if any(
                m.GetAtomWithIdx(i).GetAtomicNum() == 7
                and m.GetAtomWithIdx(i).GetDegree() == 2
                and m.GetAtomWithIdx(i).GetTotalNumHs() == 0
                for i in ring
            ) else 0.0
            n_exo = sum(
                1 for i in ring for nb in m.GetAtomWithIdx(i).GetNeighbors() if nb.GetIdx() not in rset
            )
            ring_n_counts.append(n_n)
            ring_c_counts.append(n_c)
            ring_o_counts.append(n_o)
            ring_s_counts.append(n_s)
            ring_has_pyr_n.append(has_pyr)
            ring_exo_counts.append(n_exo)
            ring_en_means.append(float(ens.mean()))
            ring_en_stds.append(float(ens.std()))

            # Pauling-electronegativity-weighted normalized Laplacian spectrum of the 6-ring cycle (invariant to atom order & substituent placement)
            A = np.zeros((6, 6), dtype=np.float64)
            pos_map = {a_idx: k for k, a_idx in enumerate(ring)}
            for a_idx in ring:
                u = pos_map[a_idx]
                for nb in m.GetAtomWithIdx(a_idx).GetNeighbors():
                    if nb.GetIdx() in pos_map:
                        v = pos_map[nb.GetIdx()]
                        w = 0.5 * (PAULING_EN.get(m.GetAtomWithIdx(a_idx).GetAtomicNum(), 2.55)
                                   + PAULING_EN.get(nb.GetAtomicNum(), 2.55)) / 2.55
                        A[u, v] = w
            deg = A.sum(axis=1)
            inv_s = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
            L_norm = np.eye(6) - (A * inv_s[:, None]) * inv_s[None, :]
            vals = np.sort(eigh(L_norm, eigvals_only=True))
            eig_acc += vals[1:]  # 5 non-trivial eigenvalues

        # Summarize over aromatic 6-rings (mean/max invariants, strictly atom-order invariant)
        out[idx, 0] = float(n_r)
        out[idx, 1] = float(np.mean(ring_n_counts))
        out[idx, 2] = float(np.max(ring_n_counts))
        out[idx, 3] = float(np.mean(ring_c_counts)) / 6.0
        out[idx, 4] = float(np.mean(ring_o_counts))
        out[idx, 5] = float(np.mean(ring_s_counts))
        out[idx, 6] = float(np.mean(ring_has_pyr_n))
        out[idx, 7] = float(np.max(ring_has_pyr_n))
        out[idx, 8] = float(np.mean(ring_en_means))
        out[idx, 9] = float(np.max(ring_en_stds))
        out[idx, 10] = float(np.mean(ring_exo_counts))
        out[idx, 11:16] = eig_acc / float(n_r)
    return out


def extract_graph_polarity_features(smiles_list: list[str]) -> np.ndarray:
    """Layer-3 pure-physics whole-molecule graph-electronic polarity & H-bond field (20D).

    Computed strictly from atomic numbers, Pauling electronegativities, H counts, bond orders,
    and normalized graph Laplacian diffusion — ZERO RDKit CalcTPSA/MolLogP calls, ZERO ring-arc d_C,
    ZERO SMILES/text peeking, strictly atom-order invariant.
    """
    canon_smis = canonicalize_smiles_list(smiles_list)
    out = np.zeros((len(canon_smis), 20), dtype=np.float64)
    for idx, smi in enumerate(canon_smis):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise ValueError(f"RDKit failed on SMILES {idx}: {smi!r}")
        n = m.GetNumAtoms()
        if n == 0:
            continue
        zs = np.array([a.GetAtomicNum() for a in m.GetAtoms()], dtype=np.int32)
        hs = np.array([a.GetTotalNumHs() for a in m.GetAtoms()], dtype=np.float64)
        degs = np.array([a.GetDegree() for a in m.GetAtoms()], dtype=np.float64)
        ens = np.array([PAULING_EN.get(int(z), 2.55) for z in zs], dtype=np.float64)
        excess = np.maximum(ens - 2.55, 0.0)

        n_c = float(np.sum(zs == 6))
        n_n = float(np.sum(zs == 7))
        n_o = float(np.sum(zs == 8))
        n_s = float(np.sum(zs == 16))
        n_no = n_n + n_o
        nf = float(n)

        # Graph H-bond donor & acceptor potential directly from atomic number + H count + formal charge
        hbd_atoms = 0.0
        hbd_hs = 0.0
        hba_atoms = 0.0
        dbl_o = 0.0
        for a in m.GetAtoms():
            z = a.GetAtomicNum()
            nh = a.GetTotalNumHs()
            fc = a.GetFormalCharge()
            if z in (7, 8) and nh > 0:
                hbd_atoms += 1.0
                hbd_hs += float(nh)
            if z == 8 and fc <= 0:
                hba_atoms += 1.0
                if a.GetDegree() == 1 and any(b.GetBondType() == Chem.BondType.DOUBLE for b in a.GetBonds()):
                    dbl_o += 1.0
            elif z == 7 and fc <= 0 and a.GetDegree() <= 3:
                hba_atoms += 1.0

        # Bond-polarity moments + normalized graph Laplacian diffusion of electronegativity excess
        A = np.zeros((n, n), dtype=np.float64)
        bp_l1 = 0.0
        bp_l2 = 0.0
        n_b = max(m.GetNumBonds(), 1)
        for b in m.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            A[u, v] = 1.0
            A[v, u] = 1.0
            diff = abs(ens[u] - ens[v])
            bp_l1 += diff
            bp_l2 += diff * diff
        # Include implicit/explicit polar X-H bonds (C-H has |2.55-2.20|=0.35; O-H=1.24; N-H=0.84)
        xh_pol = float(np.sum(hs * np.where(zs != 6, np.abs(ens - 2.20), 0.0)))

        d_vec = A.sum(axis=1)
        inv_s = 1.0 / np.sqrt(np.maximum(d_vec, 1e-12))
        L_norm = np.eye(n) - (A * inv_s[:, None]) * inv_s[None, :]
        # Heat-kernel smoothed polarity field e^{-t L} excess at t = 0.5, 2.0
        vals, vecs = eigh(L_norm)
        proj = vecs.T @ excess
        f05 = vecs @ (np.exp(-0.5 * vals) * proj)
        f20 = vecs @ (np.exp(-2.0 * vals) * proj)

        out[idx] = [
            n_no / nf,
            n_o / nf,
            n_n / nf,
            n_s / nf,
            n_c / nf,
            n_no,
            float(excess.sum()),
            float(excess.mean()),
            float(ens.std()),
            bp_l1 / float(n_b),
            bp_l2 / float(n_b),
            xh_pol / nf,
            hbd_atoms,
            hbd_atoms / nf,
            hbd_hs / nf,
            hba_atoms,
            hba_atoms / nf,
            dbl_o / nf,
            float(np.linalg.norm(f05) / np.sqrt(nf)),
            float(np.linalg.norm(f20) / np.sqrt(nf)),
        ]
    return out


def _rbf_sim(q: np.ndarray, a: np.ndarray, scale: float) -> np.ndarray:
    q64 = np.asarray(q, dtype=np.float64)
    a64 = np.asarray(a, dtype=np.float64)
    qn = np.sum(q64 * q64, axis=1, keepdims=True)
    an = np.sum(a64 * a64, axis=1, keepdims=True).T
    d2 = np.maximum(qn + an - 2.0 * (q64 @ a64.T), 0.0)
    return np.exp(-d2 / scale)


def verify_atom_order_invariance(smiles_sample: list[str], n_perms: int = 3) -> dict[str, float]:
    """Verify <= 1e-12 atom-order permutation invariance across ALL three pure-physics channels."""
    rng = np.random.default_rng(SEED_PREP + 77)
    base_c = extract_ring_chem_features(smiles_sample)
    base_p = extract_graph_polarity_features(smiles_sample)
    ap0, tt0, gg0, rs0 = extract_ring_spectral_features_canon(smiles_sample)
    err_c = err_p = err_ap = err_tt = err_gg = err_rs = 0.0
    for _ in range(n_perms):
        perm_smis = []
        for s in smiles_sample:
            m = Chem.MolFromSmiles(s)
            order = rng.permutation(m.GetNumAtoms()).tolist()
            pm = Chem.RenumberAtoms(m, order)
            perm_smis.append(Chem.MolToSmiles(pm, canonical=False))
        pc = extract_ring_chem_features(perm_smis)
        pp = extract_graph_polarity_features(perm_smis)
        ap1, tt1, gg1, rs1 = extract_ring_spectral_features_canon(perm_smis)
        err_c = max(err_c, float(np.max(np.abs(pc - base_c))))
        err_p = max(err_p, float(np.max(np.abs(pp - base_p))))
        err_ap = max(err_ap, float(np.max(np.abs(ap1 - ap0))))
        err_tt = max(err_tt, float(np.max(np.abs(tt1 - tt0))))
        err_gg = max(err_gg, float(np.max(np.abs(gg1 - gg0))))
        err_rs = max(err_rs, float(np.max(np.abs(rs1 - rs0))))
    errs = {
        "max_err_chem": err_c,
        "max_err_pol": err_p,
        "max_err_ap": err_ap,
        "max_err_tt": err_tt,
        "max_err_glob": err_gg,
        "max_err_ring_spec": err_rs,
    }
    if max(errs.values()) > 1e-10:
        raise AssertionError(f"Atom-order invariance violated: {errs}")
    return errs


# =============================================================================
# Strict Full Exclusion Loading (L1..L19B) & Balanced 2x2x3 Mining
# =============================================================================

def load_all_l1_to_l19b_exclusions(
    woven_archive_dir: Path,
    l16_results_dir: Path,
    l18_bundle_dir: Path,
    l19b_bundle_dir: Path,
) -> tuple[set[str], set[str]]:
    excl_keys, excl_scaffs = load_all_exclusions(woven_archive_dir, l16_results_dir)
    d18 = json.loads((l18_bundle_dir / "broader_cohort.json").read_text())
    for k in ("anchors", "cal_pairs", "test_pairs"):
        for row in d18.get(k, []):
            rk = row.get("key")
            if isinstance(rk, list):
                excl_keys.update(rk)
            elif isinstance(rk, str):
                excl_keys.add(rk)
            if "scaffold" in row:
                excl_scaffs.add(row["scaffold"])
    d19 = json.loads((l19b_bundle_dir / "l19_broader_fresh_cohort.json").read_text())
    rows19 = d19.get("l19_fresh_pairs", [])
    if len(rows19) != 900:
        raise ValueError(f"Expected 900 l19_fresh_pairs in {l19b_bundle_dir}, got {len(rows19)}")
    for row in rows19:
        excl_keys.update(row["key"])
        excl_scaffs.add(row["scaffold"])
    return excl_keys, excl_scaffs


def priority_l20(text: str) -> bytes:
    return sha256(("M2D-L20/comp_fresh/" + text).encode()).digest()


def mine_l20_compositional_cohort(
    shards_dir: Path,
    sources_spec: dict,
    excl_keys: set[str],
    excl_scaffs: set[str],
) -> tuple[list[dict], list[dict], dict]:
    """Mine strictly disjoint L20_CAL (300 pairs) and L20_TEST (300 pairs) across all 12 (chem x pol x group) cells."""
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
        print(f"  [M2D-L20 prepare] verified & scanned {fname}", flush=True)

    used_keys = set(excl_keys)
    used_scaf = set(excl_scaffs)

    # Exact target pools per (chem, pol, group, subfam) so benzene has exact 10 methyl + 15 methoxy in BOTH cal & test!
    need_total = {}
    for pol in POL_LABELS:
        for g in GROUPS:
            need_total[("benzene", pol, g, "methyl")] = 2 * BENZENE_METHYL_PER_CELL
            need_total[("benzene", pol, g, "methoxy")] = 2 * BENZENE_METHOXY_PER_CELL
            need_total[("pyridine", pol, g, "pyridyl")] = 2 * PER_CELL_CAL

    pools: dict[tuple[str, str, str, str], list[dict]] = {k: [] for k in need_total}
    multi_keys = sorted(
        (ck for ck, d in cands.items() if len(d) >= 2),
        key=lambda ck: priority_l20(f"{ck[0]}|{ck[1]}"),
    )

    for ck in multi_keys:
        if all(len(pools[k]) >= need_total[k] for k in need_total):
            break
        fam, _ = ck
        chem = "benzene" if fam in ("methyl", "methoxy") else "pyridine"
        if all(len(pools[(chem, p, g, fam)]) >= need_total[(chem, p, g, fam)] for p in POL_LABELS for g in GROUPS):
            continue
        parsed = {}
        for pos, (cid, smi, _) in cands[ck].items():
            r = parse_and_verify_broader_mol_cross_family_unique(smi, fam, pos)
            if r is None or r["key"] in used_keys or r["scaffold"] in used_scaf:
                continue
            mol = r["mol"]
            hv = mol.GetNumHeavyAtoms()
            if hv < HEAVY_MIN or hv > HEAVY_MAX:
                continue
            tpsa = float(rdMolDescriptors.CalcTPSA(mol))
            logp = float(Crippen.MolLogP(mol))
            if tpsa <= NONPOLAR_TPSA_MAX and logp >= NONPOLAR_LOGP_MIN:
                pol = "nonpolar"
            elif tpsa >= POLAR_TPSA_MIN and logp <= POLAR_LOGP_MAX:
                pol = "polar"
            else:
                continue
            parsed[pos] = (r, cid, pol, tpsa, logp, hv)

        for i, j in combinations(sorted(parsed.keys()), 2):
            r1, cid1, p1, t1, l1, h1 = parsed[i]
            r2, cid2, p2, t2, l2, h2 = parsed[j]
            if p1 != p2:
                continue
            key_bucket = (chem, p1, f"{i}-{j}", fam)
            if len(pools[key_bucket]) >= need_total[key_bucket]:
                continue
            if r1["scaffold"] in used_scaf or r1["key"] in used_keys or r2["key"] in used_keys:
                continue
            pair = verify_broader_pair_obj(r1, r2, cid1, cid2)
            if pair is not None:
                pair["ring_chem"] = chem
                pair["polarity"] = p1
                pair["tpsa"] = [t1, t2]
                pair["logp"] = [l1, l2]
                pair["heavy"] = [int(h1), int(h2)]
                pools[key_bucket].append(pair)
                used_scaf.add(pair["scaffold"])
                used_keys.update(pair["key"])
                break

    for k, target in need_total.items():
        if len(pools[k]) < target:
            raise RuntimeError(f"Insufficient fresh compositional pairs for {k}: {len(pools[k])} < {target}")

    # Deterministic interleaved split into L20_CAL (even indices) and L20_TEST (odd indices) per sub-bucket!
    # Within each benzene cell (10 methyl + 15 methoxy), place exact 4 methyl + 6 methoxy into rows 0..9
    # so L20_FG_SUBSET (first 10 rows/cell = 120 pairs) has exact 24 methyl + 36 methoxy + 60 pyridyl!
    cal_sub: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    test_sub: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for (chem, pol, g, fam), items in sorted(pools.items()):
        for idx_i, pair in enumerate(items[: need_total[(chem, pol, g, fam)]]):
            if idx_i % 2 == 0:
                cal_sub[(chem, pol, g, fam)].append(pair)
            else:
                test_sub[(chem, pol, g, fam)].append(pair)

    def _assemble_cell(sub_map: dict, cell: tuple[str, str, str]) -> list[dict]:
        ch, po, gr = cell
        if ch == "pyridine":
            return list(sub_map[(ch, po, gr, "pyridyl")])
        meth = sub_map[(ch, po, gr, "methyl")]
        moxy = sub_map[(ch, po, gr, "methoxy")]
        # Exact 4 methyl + 6 methoxy in rows 0..9, remaining 6 methyl + 9 methoxy in rows 10..24
        return meth[:4] + moxy[:6] + meth[4:] + moxy[6:]

    cal_by_cell = {c: _assemble_cell(cal_sub, c) for c in CELLS_12}
    test_by_cell = {c: _assemble_cell(test_sub, c) for c in CELLS_12}

    cal_pairs: list[dict] = []
    test_pairs: list[dict] = []
    for row_i in range(PER_CELL_CAL):
        for c in CELLS_12:
            cal_pairs.append(cal_by_cell[c][row_i])
    for row_i in range(PER_CELL_TEST):
        for c in CELLS_12:
            test_pairs.append(test_by_cell[c][row_i])

    # Independent verification of BOTH splits and strict 3-way disjointness (L1..L19B vs CAL vs TEST)
    chk_cal = verify_l19_fresh_pairs_independent(cal_pairs)
    chk_test = verify_l19_fresh_pairs_independent(test_pairs)
    cal_keys = {k for p in cal_pairs for k in p["key"]}
    test_keys = {k for p in test_pairs for k in p["key"]}
    cal_scaf = {p["scaffold"] for p in cal_pairs}
    test_scaf = {p["scaffold"] for p in test_pairs}
    if (cal_keys & excl_keys) or (test_keys & excl_keys) or (cal_keys & test_keys):
        raise AssertionError("Connectivity key leakage detected across L1..L19B / L20_CAL / L20_TEST!")
    if (cal_scaf & excl_scaffs) or (test_scaf & excl_scaffs) or (cal_scaf & test_scaf):
        raise AssertionError("Carbon-skeleton scaffold leakage detected across L1..L19B / L20_CAL / L20_TEST!")

    # Summarize property distributions per (split, chem, pol)
    dist = {}
    for sname, plist in [("cal", cal_pairs), ("test", test_pairs)]:
        dist[sname] = {}
        for ch in CHEM_LABELS:
            for po in POL_LABELS:
                sub = [p for p in plist if p["ring_chem"] == ch and p["polarity"] == po]
                ts = [v for p in sub for v in p["tpsa"]]
                ls = [v for p in sub for v in p["logp"]]
                hs = [v for p in sub for v in p["heavy"]]
                dist[sname][f"{ch}_{po}"] = {
                    "n_pairs": len(sub),
                    "med_tpsa": float(np.median(ts)),
                    "med_logp": float(np.median(ls)),
                    "med_heavy": float(np.median(hs)),
                    "fams": {f: sum(1 for p in sub if p["family"] == f) for f in ("methyl", "methoxy", "pyridyl")},
                }

    fg_n = len(CELLS_12) * FG_PAIRS_PER_CELL
    fg_sub = test_pairs[:fg_n]
    stats = {
        "n_cal_pairs": len(cal_pairs),
        "n_test_pairs": len(test_pairs),
        "excl_keys_total": len(excl_keys),
        "excl_scaffolds_total": len(excl_scaffs),
        "cal_verify": chk_cal,
        "test_verify": chk_test,
        "distributions": dist,
        "fg_subset_fams": {f: sum(1 for p in fg_sub if p["family"] == f) for f in ("methyl", "methoxy", "pyridyl")},
    }
    print(f"  [M2D-L20 prepare] Mined & verified L20_CAL={len(cal_pairs)}, L20_TEST={len(test_pairs)}", flush=True)
    return cal_pairs, test_pairs, stats


# =============================================================================
# Calibration-Only 5-Fold 3x3 Cross-Talk Matrix (ZERO test peeking!)
# =============================================================================

def eval_cal_3x3_crosstalk(
    cal_pairs: list[dict],
    z_cal_by_ch: dict[str, np.ndarray],
) -> dict:
    """5-fold scaffold-grouped CV strictly on L20_CAL measuring 3x3 channel x axis separability."""
    n_p = len(cal_pairs)
    y_chem = np.array([1.0 if p["ring_chem"] == "pyridine" else -1.0 for p in cal_pairs for _ in range(2)], dtype=np.float64)
    y_pol = np.array([1.0 if p["polarity"] == "polar" else -1.0 for p in cal_pairs for _ in range(2)], dtype=np.float64)
    g_pair = np.array([GROUP_TO_IDX[p["group"]] for p in cal_pairs], dtype=np.int32)
    sites = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
    angles = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
    y3 = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    folds = np.arange(n_p) % 5
    table: dict[str, dict[str, float]] = {}
    for ch_name, z_cal in z_cal_by_ch.items():
        z64 = np.asarray(z_cal, dtype=np.float64)
        zp = z64.reshape(n_p, 2, -1)
        d = z64.shape[1]
        c_hits = []
        p_hits = []
        l_ind_hits = []
        l_pair_hits = []
        for f in range(5):
            tr_p = folds != f
            va_p = folds == f
            tr_m = np.repeat(tr_p, 2)
            va_m = np.repeat(va_p, 2)
            # Binary chem & pol ridge on centered molecules
            mu = z64[tr_m].mean(axis=0)
            xtr = z64[tr_m] - mu
            xva = z64[va_m] - mu
            cov = (xtr.T @ xtr) / float(len(xtr)) + 0.05 * np.eye(d)
            wc = np.linalg.solve(cov, (xtr.T @ y_chem[tr_m]) / float(len(xtr)))
            wp = np.linalg.solve(cov, (xtr.T @ y_pol[tr_m]) / float(len(xtr)))
            pc = xva @ wc
            pp = xva @ wp
            c_hits.extend(((pc * y_chem[va_m]) > 0).astype(float).tolist())
            p_hits.extend(((pp * y_pol[va_m]) > 0).astype(float).tolist())
            # 2D ring-layout pair-diff ridge
            dx = zp[tr_p, 0] - zp[tr_p, 1]
            a_i = sites[g_pair[tr_p], 0]
            b_i = sites[g_pair[tr_p], 1]
            dy = y3[a_i] - y3[b_i]
            cov_l = (dx.T @ dx) / float(len(dx)) + 0.05 * np.eye(d)
            ml = np.linalg.solve(cov_l, (dx.T @ dy) / float(len(dx)))
            q_va = (zp[va_p] - mu[None, None, :]) @ ml  # (n_va, 2, 2)
            q_nrm = np.linalg.norm(q_va, axis=-1, keepdims=True)
            q_u = np.where(q_nrm > 1e-12, q_va / np.maximum(q_nrm, 1e-12), 0.0)
            for k_i, g_i in enumerate(g_pair[va_p]):
                sa, sb = sites[g_i]
                da = float(q_u[k_i, 0] @ (y3[sa] - y3[sb]))
                db = float(q_u[k_i, 1] @ (y3[sb] - y3[sa]))
                l_ind_hits.append(0.5 * ((1.0 if da > 0 else (0.5 if da == 0 else 0.0))
                                         + (1.0 if db > 0 else (0.5 if db == 0 else 0.0))))
                s = da + db
                l_pair_hits.append(1.0 if s > 0 else (0.5 if s == 0 else 0.0))
        table[ch_name] = {
            "chem_acc": float(np.mean(c_hits)),
            "pol_acc": float(np.mean(p_hits)),
            "layout_ind_acc": float(np.mean(l_ind_hits)),
            "layout_pair_acc": float(np.mean(l_pair_hits)),
        }
    return table


def _tie_symmetric_topk_row(row: np.ndarray, k_nn: int = K_NN, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Select top-k_nn neighbors symmetrically without arbitrary index tie-breaking.

    When multiple neighbors tie within `tol` at the k_nn-th largest similarity, include ALL tied neighbors
    with exact fractional multiplicity `(k_nn - n_strict) / n_tied` so anchor row ordering has ZERO effect.
    """
    finite_mask = np.isfinite(row)
    finite_idx = np.where(finite_mask)[0]
    if len(finite_idx) <= k_nn:
        vals = np.maximum(row[finite_idx].astype(np.float64), 1e-6)
        return finite_idx, vals
    vals_f = row[finite_idx].astype(np.float64)
    kth = float(np.partition(vals_f, -k_nn)[-k_nn])
    strict_m = vals_f > kth + tol
    tied_m = np.abs(vals_f - kth) <= tol
    strict_idx = finite_idx[strict_m]
    tied_idx = finite_idx[tied_m]
    rem = max(k_nn - len(strict_idx), 0)
    if rem == 0 or len(tied_idx) == 0:
        return strict_idx, np.maximum(row[strict_idx].astype(np.float64), 1e-6)
    frac = float(rem) / float(len(tied_idx))
    idx_all = np.concatenate([strict_idx, tied_idx])
    w_all = np.concatenate([
        np.maximum(row[strict_idx].astype(np.float64), 1e-6),
        frac * np.maximum(row[tied_idx].astype(np.float64), 1e-6),
    ])
    return idx_all, w_all


def settle_anchors_coherence_capital_evd(
    k_norm: np.ndarray, dim: int, maxiter: int = LBFGS_STEPS
) -> tuple[np.ndarray, dict]:
    """Settle N anchors onto S^{dim-1} maximizing knob-free Coherence Capital C(Z) = I_phi(Z) * sqrt(PR(Z)).

    Uses divide-and-conquer LAPACK `driver='evd'` instead of MRRR (`subset_by_index`) so exact high-multiplicity
    degenerate cliques (as arise in tie-symmetric Layer-2 ring chemistry) never trigger LAPACK dsyevr instability.
    """
    n = k_norm.shape[0]
    _, evecs_all = eigh(k_norm, driver="evd")
    z0 = evecs_all[:, max(0, n - dim) : n][:, ::-1].copy()
    z0 /= np.maximum(np.linalg.norm(z0, axis=1, keepdims=True), 1e-12)

    def _capital_and_grad(z_flat: np.ndarray) -> tuple[float, np.ndarray]:
        z = z_flat.reshape(n, dim)
        norms = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        u = z / norms
        ku = k_norm @ u
        i_phi = float(np.sum(u * ku)) / n
        g = u.T @ u
        frob2 = float(np.sum(g * g))
        sqrt_pr = n / np.sqrt(max(frob2, 1e-12))
        cap = i_phi * sqrt_pr

        di_du = (2.0 / n) * ku
        dsqrt_pr_du = -(2.0 * n / (max(frob2, 1e-12) ** 1.5)) * (u @ g)
        dc_du = sqrt_pr * di_du + i_phi * dsqrt_pr_du
        radial = np.sum(u * dc_du, axis=1, keepdims=True)
        dc_dz = (dc_du - radial * u) / norms
        return -cap, (-dc_dz).ravel()

    cap0, _ = _capital_and_grad(z0.ravel())
    res = minimize(
        _capital_and_grad,
        z0.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8},
    )
    z_final = res.x.reshape(n, dim)
    z_final /= np.maximum(np.linalg.norm(z_final, axis=1, keepdims=True), 1e-12)
    cap_final, _ = _capital_and_grad(z_final.ravel())

    g_f = z_final.T @ z_final
    pr_final = float((n * n) / max(np.sum(g_f * g_f), 1e-12))
    i_final = float(np.sum(z_final * (k_norm @ z_final)) / n)
    info = {
        "capital_init": float(-cap0),
        "capital_final": float(-cap_final),
        "monotone_gain": bool((-cap_final) >= (-cap0) - 1e-12),
        "I_phi_final": i_final,
        "pr_final": pr_final,
        "nit": int(res.nit),
    }
    return z_final, info


def solve_unit_sphere_quadratic_exact(b: np.ndarray, evals: np.ndarray, evecs: np.ndarray) -> np.ndarray:
    """Exact global maximizer of b^T u - (1/2) u^T C u over ||u|| = 1, handling the Moré-Sorensen hard case.

    Works in the shifted non-negative variable delta = mu + lam_min >= 0 so (evals - lam_min) + delta never
    suffers floating-point cancellation near -lam_min, and resolves exact hard-case degeneracy (when b is
    orthogonal to the minimum eigenspace and ||(C - lam_min I)^+ b|| < 1) to machine precision.
    """
    b_e = evecs.T @ b
    b2 = b_e * b_e
    if float(b2.sum()) <= 1e-24:
        # Exact global maximizer of -0.5 u^T C u on S^{d-1} is a minimum-eigenvalue eigenvector
        return evecs[:, int(np.argmin(evals))].copy()

    lam_min = float(evals.min())
    d_ev = np.maximum(evals - lam_min, 0.0)
    tol_min = 1e-12 * max(1.0, float(d_ev.max()))
    gt = d_ev > tol_min

    r_min = float(np.sqrt(np.sum(b2[~gt])))
    s_gt = float(np.sum(b2[gt] / (d_ev[gt] ** 2))) if np.any(gt) else 0.0

    # Exact Moré-Sorensen hard case: b orthogonal to min eigenspace and ||u_par|| <= 1
    if r_min <= 1e-12 and s_gt <= 1.0:
        u_e = np.zeros_like(b_e)
        if np.any(gt):
            u_e[gt] = b_e[gt] / d_ev[gt]
        min_idx = int(np.argmin(evals))
        u_e[min_idx] = float(np.sqrt(max(0.0, 1.0 - float(np.sum(u_e * u_e)))))
        u = evecs @ u_e
        return u / float(np.linalg.norm(u))

    # Standard case: unique root delta > 0 of sum(b2 / (d_ev + delta)^2) == 1
    lo_d = 0.0 if r_min <= 1e-15 else min(1e-12, 0.25 * r_min)
    hi_d = max(lo_d + 1.0, float(np.sqrt(b2.sum())) + 1.0)
    while float(np.sum(b2 / ((d_ev + hi_d) ** 2))) > 1.0:
        hi_d *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo_d + hi_d)
        if mid == lo_d or mid == hi_d:
            break
        denom = d_ev + mid
        val = float(np.sum(b2[gt] / (denom[gt] ** 2))) if mid == 0.0 else float(np.sum(b2 / (denom ** 2)))
        if val > 1.0:
            lo_d = mid
        else:
            hi_d = mid
    delta = 0.5 * (lo_d + hi_d)
    u_e = np.zeros_like(b_e)
    nz = (d_ev + delta) > 0.0
    u_e[nz] = b_e[nz] / (d_ev[nz] + delta)
    u = evecs @ u_e
    nrm = float(np.linalg.norm(u))
    if not np.isfinite(nrm) or abs(nrm - 1.0) > 1e-6:
        raise ValueError(f"Secular sphere solver failed to reach unit norm: {nrm}")
    return u / nrm


def insert_queries_tie_symmetric(
    sim_qa: np.ndarray,
    Z_anchor: np.ndarray,
    *,
    k_nn: int = K_NN,
    clr_steps: int = CLR_STEPS,
    clr_eta: float = CLR_ETA,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Tie-symmetric inductive query insertion (both static dK/dt=0 and living Bessel CLR dK/dt!=0)."""
    n_q = sim_qa.shape[0]
    n_a, dim = Z_anchor.shape
    C_a = (Z_anchor.T @ Z_anchor) / float(n_a)
    evals, evecs = eigh(C_a, driver="evd")
    # Canonicalize eigenvector signs so hard-case tie resolution is 100% deterministic
    for j in range(evecs.shape[1]):
        col = evecs[:, j]
        k_nz = int(np.argmax(np.abs(col)))
        if col[k_nz] < 0.0:
            evecs[:, j] = -col
    lam_scaled = evals * (0.25 / max(float(evals.mean()), 1e-12))

    Z_fixed = np.empty((n_q, dim), dtype=np.float64)
    Z_live = np.empty((n_q, dim), dtype=np.float64)
    rel_motions = np.empty(n_q, dtype=np.float64)

    for qi in range(n_q):
        nb_idx, w0 = _tie_symmetric_topk_row(sim_qa[qi], k_nn=k_nn)
        w0_norm = w0 / np.maximum(w0.sum(), 1e-12)
        Z_nb = Z_anchor[nb_idx]
        b0 = w0_norm @ Z_nb
        u_fix = solve_unit_sphere_quadratic_exact(b0, lam_scaled, evecs)
        Z_fixed[qi] = u_fix

        w = w0.copy()
        u = u_fix.copy()
        if clr_steps > 0:
            for _ in range(clr_steps):
                cos_e = Z_nb @ u
                r0 = i1e(w) / np.maximum(i0e(w), 1e-12)
                dw = clr_eta * (cos_e * r0 - 2.0 * w / float(k_nn))
                w = np.clip(w + dw, 1e-6, 50.0)
                wn = w / np.maximum(w.sum(), 1e-12)
                u = solve_unit_sphere_quadratic_exact(wn @ Z_nb, lam_scaled, evecs)
        Z_live[qi] = u
        rel_motions[qi] = float(np.linalg.norm(w - w0) / max(float(np.linalg.norm(w0)), 1e-12))
    return Z_live, Z_fixed, float(np.mean(rel_motions))


def _settle_pair_of_manifolds(
    k_aa: np.ndarray,
    k_qa: np.ndarray,
    dim: int,
    tag: str,
    *,
    anchor_canon_keys: list[str] | None = None,
    partner_pairs: list[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Settle BOTH live (spectral dispersion I_phi*sqrt(PR) + 8-step CLR) AND end-to-end static spectral (dK/dt=0).

    Uses label-independent canonical graph-hash anchor ordering before numerical settlement & insertion,
    exact tie-symmetric top-K_NN weighting, and leave-pair-out masking for `cal`, then restores original row order.
    """
    n_a = k_aa.shape[0]
    if anchor_canon_keys is not None:
        if len(anchor_canon_keys) != n_a:
            raise ValueError(f"anchor_canon_keys len {len(anchor_canon_keys)} != {n_a}")
        perm = np.array(sorted(range(n_a), key=lambda i: (anchor_canon_keys[i], i)), dtype=np.int64)
    else:
        perm = np.arange(n_a, dtype=np.int64)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(n_a, dtype=np.int64)

    k_aa_s = np.asarray(k_aa, dtype=np.float64)[np.ix_(perm, perm)]
    k_qa_s = np.asarray(k_qa, dtype=np.float64)[:, perm]

    s_aa = k_aa_s.copy()
    np.fill_diagonal(s_aa, -np.inf)
    w_aa = np.zeros((n_a, n_a), dtype=np.float64)
    for i in range(n_a):
        nb_idx, w_row = _tie_symmetric_topk_row(s_aa[i], k_nn=K_NN)
        w_aa[i, nb_idx] = w_row
    w_aa = np.maximum(w_aa, w_aa.T)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(w_aa.sum(axis=1), 1e-12))
    k_norm = (w_aa * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]

    # Static spectral baseline (dK/dt = 0) via divide-and-conquer evd
    _, evecs_all = eigh(k_norm, driver="evd")
    z0_a = evecs_all[:, max(0, n_a - dim) : n_a][:, ::-1].copy()
    z0_a /= np.maximum(np.linalg.norm(z0_a, axis=1, keepdims=True), 1e-12)

    # Living spectral-dispersion anchor settlement (dK/dt != 0)
    z_live_a, settle_info = settle_anchors_coherence_capital_evd(k_norm, dim=dim, maxiter=LBFGS_STEPS)
    if not settle_info["monotone_gain"]:
        raise RuntimeError(f"Non-monotone anchor settlement on {tag}: {settle_info}")

    # Mask self + same-scaffold partner (tracked faithfully through canonical permutation!)
    s_cal_lpo = k_aa_s.copy()
    pairs_iter = partner_pairs if partner_pairs is not None else [(2 * p_i, 2 * p_i + 1) for p_i in range(n_a // 2)]
    for raw_i0, raw_i1 in pairs_iter:
        i0_s = int(inv_perm[raw_i0])
        i1_s = int(inv_perm[raw_i1])
        s_cal_lpo[i0_s, i0_s] = -np.inf
        s_cal_lpo[i0_s, i1_s] = -np.inf
        s_cal_lpo[i1_s, i0_s] = -np.inf
        s_cal_lpo[i1_s, i1_s] = -np.inf

    z_live_cal_s, _, cal_motion = insert_queries_tie_symmetric(s_cal_lpo, z_live_a, clr_steps=CLR_STEPS)
    z_live_q, _, q_motion = insert_queries_tie_symmetric(k_qa_s, z_live_a, clr_steps=CLR_STEPS)
    _, z_stat_cal_s, _ = insert_queries_tie_symmetric(s_cal_lpo, z0_a, clr_steps=0)
    _, z_stat_q, _ = insert_queries_tie_symmetric(k_qa_s, z0_a, clr_steps=0)

    # Restore exact requested calibration row order
    z_live_cal = z_live_cal_s[inv_perm]
    z_stat_cal = z_stat_cal_s[inv_perm]

    g_live = z_live_a @ z_live_a.T
    g_z0 = z0_a @ z0_a.T
    gram_diff = float(np.linalg.norm(g_live - g_z0) / max(float(np.linalg.norm(g_live)), 1e-12))
    diag = {
        "tag": tag,
        "dim": dim,
        "n_anchors": n_a,
        "anchor_gram_rel_diff_live_vs_static": gram_diff,
        "settle": settle_info,
        "cal_motion": cal_motion,
        "query_motion": q_motion,
    }
    return (
        z_live_cal.astype(np.float32),
        z_live_q.astype(np.float32),
        z_stat_cal.astype(np.float32),
        z_stat_q.astype(np.float32),
        diag,
    )


def build_l20_manifolds(cal_pairs: list[dict], test_pairs: list[dict]) -> tuple[dict[str, np.ndarray], dict]:
    cal_smis = [s for p in cal_pairs for s in p["smiles"]]
    test_smis = [s for p in test_pairs for s in p["smiles"]]
    cal_canon = canonicalize_smiles_list(cal_smis)
    # 100% label-independent, atom-order-independent canonical graph keys: sort anchors BEFORE standardization
    # and kernel construction so floating-point summation order is bit-for-bit invariant to pair permutation!
    cal_canon_keys = [sha256(cs.encode()).hexdigest() for cs in cal_canon]
    n_c = len(cal_canon)
    perm = np.array(sorted(range(n_c), key=lambda i: (cal_canon_keys[i], i)), dtype=np.int64)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(n_c, dtype=np.int64)
    cal_smis_s = [cal_canon[int(i)] for i in perm]
    partner_pairs_s = [(int(inv_perm[2 * p]), int(inv_perm[2 * p + 1])) for p in range(n_c // 2)]

    # 1. Atom-order invariance verification across ALL calibration molecules!
    inv_errs = verify_atom_order_invariance(cal_smis_s, n_perms=3)
    print(f"  [M2D-L20 prepare] Full-calibration ({len(cal_smis_s)} mols x 3 perms) atom-order invariance verified: {inv_errs}", flush=True)

    # 2. Extract pure-physics features & standardize strictly in canonical anchor order!
    print("  [M2D-L20 prepare] Extracting pure-physics Layer-2 (chem), Layer-3 (pol), Layer-4 (layout) features...", flush=True)
    f_chem_cal_s = extract_ring_chem_features(cal_smis_s)
    f_chem_test = extract_ring_chem_features(test_smis)
    mu_c, sd_c, keep_c = fit_anchor_standardizer(f_chem_cal_s)
    c_cal_z = apply_anchor_standardizer(f_chem_cal_s, mu_c, sd_c, keep_c)
    c_test_z = apply_anchor_standardizer(f_chem_test, mu_c, sd_c, keep_c)
    scale_c = float(2.0 * max(c_cal_z.shape[1], 1))
    k_chem_aa_s = _rbf_sim(c_cal_z, c_cal_z, scale=scale_c)
    k_chem_qa_s = _rbf_sim(c_test_z, c_cal_z, scale=scale_c)

    f_pol_cal_s = extract_graph_polarity_features(cal_smis_s)
    f_pol_test = extract_graph_polarity_features(test_smis)
    mu_p, sd_p, keep_p = fit_anchor_standardizer(f_pol_cal_s)
    p_cal_z = apply_anchor_standardizer(f_pol_cal_s, mu_p, sd_p, keep_p)
    p_test_z = apply_anchor_standardizer(f_pol_test, mu_p, sd_p, keep_p)
    scale_p = float(2.0 * max(p_cal_z.shape[1], 1))
    k_pol_aa_s = _rbf_sim(p_cal_z, p_cal_z, scale=scale_p)
    k_pol_qa_s = _rbf_sim(p_test_z, p_cal_z, scale=scale_p)

    ap_c, tt_c, gg_c, rs_c = extract_ring_spectral_features_canon(cal_smis_s)
    ap_t, tt_t, gg_t, rs_t = extract_ring_spectral_features_canon(test_smis)
    mu_g, sd_g, keep_g = fit_anchor_standardizer(gg_c)
    mu_r, sd_r, keep_r = fit_anchor_standardizer(rs_c)
    gg_cz = apply_anchor_standardizer(gg_c, mu_g, sd_g, keep_g)
    gg_tz = apply_anchor_standardizer(gg_t, mu_g, sd_g, keep_g)
    rs_cz = apply_anchor_standardizer(rs_c, mu_r, sd_r, keep_r)
    rs_tz = apply_anchor_standardizer(rs_t, mu_r, sd_r, keep_r)
    scale_gg = float(2.0 * max(gg_cz.shape[1], 1))
    scale_rs = float(2.0 * max(rs_cz.shape[1], 1))
    k_lay_aa_s = compute_ring_spectral_similarity_block(ap_c, tt_c, gg_cz, rs_cz, ap_c, tt_c, gg_cz, rs_cz, scale_gg, scale_rs)
    k_lay_qa_s = compute_ring_spectral_similarity_block(ap_t, tt_t, gg_tz, rs_tz, ap_c, tt_c, gg_cz, rs_cz, scale_gg, scale_rs)

    # Unified equal-weight single-manifold kernel (in canonical order)
    k_uni_aa_s = (k_chem_aa_s + k_pol_aa_s + k_lay_aa_s) / 3.0
    k_uni_qa_s = (k_chem_qa_s + k_pol_qa_s + k_lay_qa_s) / 3.0

    # 3. Settle BOTH live and end-to-end static spectral manifolds in canonical order, then map cal rows back via inv_perm!
    print("  [M2D-L20 prepare] Settling live spectral-dispersion + static spectral manifolds...", flush=True)
    zc_la_s, zc_lq, zc_sa_s, zc_sq, dc = _settle_pair_of_manifolds(k_chem_aa_s, k_chem_qa_s, DIM_MOD_CHEM, "chem", partner_pairs=partner_pairs_s)
    zp_la_s, zp_lq, zp_sa_s, zp_sq, dp = _settle_pair_of_manifolds(k_pol_aa_s, k_pol_qa_s, DIM_MOD_POL, "pol", partner_pairs=partner_pairs_s)
    zl_la_s, zl_lq, zl_sa_s, zl_sq, dl = _settle_pair_of_manifolds(k_lay_aa_s, k_lay_qa_s, DIM_MOD_LAYOUT, "layout", partner_pairs=partner_pairs_s)
    zu_la_s, zu_lq, zu_sa_s, zu_sq, du = _settle_pair_of_manifolds(k_uni_aa_s, k_uni_qa_s, DIM_UNIFIED, "unified", partner_pairs=partner_pairs_s)

    # Restore requested calibration row order for manifolds & saved PSD kernels
    zc_la, zc_sa = zc_la_s[inv_perm], zc_sa_s[inv_perm]
    zp_la, zp_sa = zp_la_s[inv_perm], zp_sa_s[inv_perm]
    zl_la, zl_sa = zl_la_s[inv_perm], zl_sa_s[inv_perm]
    zu_la, zu_sa = zu_la_s[inv_perm], zu_sa_s[inv_perm]
    k_chem_aa = k_chem_aa_s[np.ix_(inv_perm, inv_perm)]
    k_chem_qa = k_chem_qa_s[:, inv_perm]
    k_pol_aa = k_pol_aa_s[np.ix_(inv_perm, inv_perm)]
    k_pol_qa = k_pol_qa_s[:, inv_perm]
    k_lay_aa = k_lay_aa_s[np.ix_(inv_perm, inv_perm)]
    k_lay_qa = k_lay_qa_s[:, inv_perm]

    # 4. 15D bulk descriptor control (standardized strictly on L20_CAL)
    desc_cal = compute_desc_15d(cal_smis)
    desc_test = compute_desc_15d(test_smis)

    # 5. Calibration-ONLY 5-fold 3x3 cross-talk matrix (ZERO test peeking!)
    ct_cal = eval_cal_3x3_crosstalk(
        cal_pairs,
        {
            "chem_live": zc_la,
            "pol_live": zp_la,
            "layout_live": zl_la,
            "unified_live": zu_la,
            "desc_15d": desc_cal,
        },
    )
    print("  [M2D-L20 prepare] Calibration-only 5-fold 3x3 cross-talk matrix:", json.dumps(ct_cal, indent=2), flush=True)

    # 6. Metadata arrays + deterministic stratified free-gen subset (10 pairs/cell = 120 pairs = 240 mols = 4*60)
    def _meta(plist: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ch = np.array([0 if p["ring_chem"] == "benzene" else 1 for p in plist], dtype=np.int32)
        po = np.array([0 if p["polarity"] == "nonpolar" else 1 for p in plist], dtype=np.int32)
        gr = np.array([GROUP_TO_IDX[p["group"]] for p in plist], dtype=np.int32)
        return ch, po, gr

    cal_chem, cal_pol, cal_grp = _meta(cal_pairs)
    test_chem, test_pol, test_grp = _meta(test_pairs)
    # First FG_PAIRS_PER_CELL rows per cell (interleaved order -> first 12 * FG_PAIRS_PER_CELL pairs = 120 pairs)
    fg_pair_idx = np.arange(len(CELLS_12) * FG_PAIRS_PER_CELL, dtype=np.int32)

    arrays = {
        "cal_chem_live": zc_la, "test_chem_live": zc_lq,
        "cal_chem_static": zc_sa, "test_chem_static": zc_sq,
        "cal_pol_live": zp_la, "test_pol_live": zp_lq,
        "cal_pol_static": zp_sa, "test_pol_static": zp_sq,
        "cal_layout_live": zl_la, "test_layout_live": zl_lq,
        "cal_layout_static": zl_sa, "test_layout_static": zl_sq,
        "cal_unified_live": zu_la, "test_unified_live": zu_lq,
        "cal_unified_static": zu_sa, "test_unified_static": zu_sq,
        "cal_desc_15d": desc_cal.astype(np.float32),
        "test_desc_15d": desc_test.astype(np.float32),
        # Save PSD Gram blocks for exact CPU scale-invariant living CLR multi-channel gate G_CLR
        "K_chem_aa": k_chem_aa.astype(np.float32), "K_chem_qa": k_chem_qa.astype(np.float32),
        "K_pol_aa": k_pol_aa.astype(np.float32), "K_pol_qa": k_pol_qa.astype(np.float32),
        "K_layout_aa": k_lay_aa.astype(np.float32), "K_layout_qa": k_lay_qa.astype(np.float32),
        "cal_pair_chem": cal_chem, "cal_pair_pol": cal_pol, "cal_pair_group": cal_grp,
        "test_pair_chem": test_chem, "test_pair_pol": test_pol, "test_pair_group": test_grp,
        "fg_test_pair_idx": fg_pair_idx,
    }
    diag = {
        "atom_order_invariance": inv_errs,
        "cal_5fold_crosstalk": ct_cal,
        "manifolds": {"chem": dc, "pol": dp, "layout": dl, "unified": du},
        "feature_dims": {
            "chem_kept": int(c_cal_z.shape[1]),
            "pol_kept": int(p_cal_z.shape[1]),
            "glob_kept": int(gg_cz.shape[1]),
            "ring_spec_kept": int(rs_cz.shape[1]),
        },
    }
    return arrays, diag


def build_texts_payload() -> dict:
    w_chk = verify_wording_safety()
    return {
        "system_prompt": SYSTEM_PROMPT,
        "axis_cal_prompts": AXIS_CAL_PROMPTS,
        "generic_axis_atlas_clauses": GENERIC_AXIS_ATLAS_CLAUSES,
        "comp_fc_user_prompt": COMP_FC_USER_PROMPT,
        "comp_templates": COMP_TEMPLATES,
        "comp_template_order": list(COMP_TEMPLATES.keys()),
        "fg_prompts": FG_PROMPTS,
        "wording_checks": w_chk,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build sealed M2D-L20 compositional multi-axis bundle.")
    ap.add_argument("shards_dir", type=Path)
    ap.add_argument("woven_archive_dir", type=Path)
    ap.add_argument("l16_results_dir", type=Path)
    ap.add_argument("l18_bundle_dir", type=Path)
    ap.add_argument("l19b_bundle_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--sources", type=Path, default=ROOT / "experiments/molecular_2d_cross_generalization/sources.json")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    commit, dirty = git_head()
    if dirty and not args.allow_dirty:
        raise RuntimeError("Dirty git working tree rejected in confirmatory bundle seal (pass --allow-dirty for dev).")
    texts = build_texts_payload()
    sources_spec = json.loads(args.sources.read_text())
    excl_keys, excl_scaffs = load_all_l1_to_l19b_exclusions(
        args.woven_archive_dir, args.l16_results_dir, args.l18_bundle_dir, args.l19b_bundle_dir
    )
    cal_pairs, test_pairs, cohort_stats = mine_l20_compositional_cohort(
        args.shards_dir, sources_spec, excl_keys, excl_scaffs
    )
    arrays, mol_diag = build_l20_manifolds(cal_pairs, test_pairs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cohort_path = args.out_dir / "l20_comp_cohort.json"
    cohort_path.write_text(json.dumps({"cal_pairs": cal_pairs, "test_pairs": test_pairs}, indent=2))
    texts_path = args.out_dir / "texts.json"
    texts_path.write_text(json.dumps(texts, indent=2))
    npz_path = args.out_dir / "molecular_l20.npz"
    np.savez_compressed(npz_path, **arrays)

    lock = {
        "experiment": "M2D-L20",
        "evidence_tier": TIER,
        "commit": commit,
        "dirty": dirty,
        "code_sha256": compute_sealed_code_sha256(ROOT),
        "sources_sha256": digest(args.sources),
        "cohort_sha256": digest(cohort_path),
        "texts_sha256": digest(texts_path),
        "molecular_npz_sha256": digest(npz_path),
        "cohort_stats": cohort_stats,
        "manifold_diagnostics": mol_diag,
        "wording_checks": texts["wording_checks"],
    }
    lock_path = args.out_dir / "lock.json"
    lock_path.write_text(json.dumps(lock, indent=2, sort_keys=True))

    manifest = {
        "molecular_l20.npz": digest(npz_path),
        "texts.json": digest(texts_path),
        "l20_comp_cohort.json": digest(cohort_path),
        "lock.json": digest(lock_path),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"[M2D-L20 prepare] Bundle sealed cleanly to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
