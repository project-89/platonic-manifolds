"""Mine strictly verified zero-halogen L18_BROADER panel, build unified halogen-independent 2D graph manifolds, and seal M2D-L18 bundle.

Run under uv with pinned RDKit + PyArrow + NumPy + SciPy:
  uv run --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 \
    --with rdkit==2025.9.1 --with pyarrow==19.0.1 \
    python -B experiments/molecular_2d_wording_blind_v2/prepare.py \
      <pubchem_shards_dir> <l17_bundle_dir> <l16_bundle_dir> <woven_archive_dir> <out_dir>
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
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator, rdMolDescriptors, rdmolops
from rdkit.Chem.Scaffolds import MurckoScaffold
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
from experiments.molecular_2d_wording_blind.prepare import (
    GENERIC_ATLAS_CLAUSES as HAL_GENERIC_ATLAS_CLAUSES,
    insert_queries_pure_static,
    verify_generic_clauses_disjoint,
)

TIER = "PRELIMINARY / EXPLORATORY"
GROUPS = ("2-3", "2-4", "3-4")
GROUP_TO_IDX = {g: i for i, g in enumerate(GROUPS)}
BROADER_FAMILIES = ("methyl", "methoxy", "pyridyl")
FAMILY_TO_IDX = {f: i for i, f in enumerate(BROADER_FAMILIES)}
BROADER_CELLS = tuple(product(GROUPS, BROADER_FAMILIES))
POSITIONS = (2, 3, 4)
ANCHOR_CELLS = tuple(product(POSITIONS, BROADER_FAMILIES))

PER_CELL_CAL = 100     # 900 calibration pairs (1,800 molecules)
PER_CELL_TEST = 100    # 900 held-out test pairs (1,800 molecules)
PER_CELL_ANCHOR = 300  # 2,700 disjoint anchors (300 per (pos, family))
FREE_GEN_PER_CELL = 20 # 180 stratified pairs (360 molecules = 6 * 60)

NONHAL_RE = re.compile(r"(?<!\d)([234])-(methyl|methoxy)phenyl")
PYR_RE = re.compile(r"pyridin-([234])-yl")
HALOGEN_NUMS = frozenset((9, 17, 35, 53, 85, 117))

BROADER_BASE_NEU = (
    "A substituted six-membered aromatic ring carries two functional sites.\n"
    "Relative ring geometry:"
)
BROADER_BASE_FAM = [
    f"A substituted six-membered aromatic ring carries two functional sites in the {w} orientation.\nRelative ring geometry:"
    for w in ("ortho", "meta", "para")
]
BROADER_GENERIC_ATLAS_CLAUSES = [
    " In this aromatic compound, both functional units rest on",
    " Around this six-membered core, paired features connect to",
    " Along this cyclic frame, each ring feature joins at",
    " Within this parent skeleton, paired moieties sit upon",
    " Measuring along a planar cycle, key nodes span",
    " Looking at this aromatic perimeter, paired elements link via",
    " Inside this cyclic system, paired motifs reside at",
    " Over this planar framework, both ring features lie on",
]
BROADER_PROMPTS = {
    "s1": [
        "The two functional sites occupy adjacent positions on the ring.",
        "The two functional sites occupy ring positions with one atom between them.",
        "The two functional sites occupy opposite positions on the ring.",
    ],
    "s2": [
        "The two ring sites are joined by a single ring bond.",
        "The two ring sites share a common neighboring ring atom.",
        "The two ring sites lie directly across the ring from each other.",
    ],
    "s3": [
        "The shortest path between the two sites follows one ring bond.",
        "The shortest path between the two sites follows two ring bonds.",
        "The shortest path between the two sites follows three ring bonds.",
    ],
    "s4": [
        "The two sites sit next to each other around the ring.",
        "The two sites flank a single intervening atom on the ring.",
        "The two sites divide the ring into two equal arcs.",
    ],
    "s5": [
        "The two ring positions are separated by one ring bond.",
        "The two ring positions are separated by two ring bonds.",
        "The two ring positions are separated by three ring bonds.",
    ],
    "s6": [
        "The shortest path along the ring between the two sites spans one bond.",
        "The shortest path along the ring between the two sites spans two bonds.",
        "The shortest path along the ring between the two sites spans three bonds.",
    ],
    "s7": [
        "The two sites occupy neighboring corners of the hexagonal ring.",
        "The two sites occupy corners of the hexagonal ring with a single corner between them.",
        "The two sites occupy opposite corners of the hexagonal ring.",
    ],
    "s8": [
        "No ring atom lies between the two sites along the shorter arc.",
        "A single ring atom lies between the two sites along the shorter arc.",
        "Two ring atoms lie between the two sites in either direction around the ring.",
    ],
    "example": [
        "The two sites are adjacent to each other on the ring.",
        "The two sites are separated by one atom on the ring.",
        "The two sites are opposite each other on the ring.",
    ],
}
BROADER_FAMILIAR_SENTS = [
    "The two functional sites are ortho to each other on the ring.",
    "The two functional sites are meta to each other on the ring.",
    "The two functional sites are para to each other on the ring.",
]
BROADER_SET_ORDER = ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "example", "familiar"]
BROADER_FORBIDDEN_RE = re.compile(
    r"\b(ortho|meta|para|1,2|1,3|1,4|adjacent|opposite|neighboring|neighbor|flank|between|separated|equal|single|one|two|three|no|occupy|follows|attach|spans|corners|arc|arcs|shortest|path|bearing|share|bond|bonds|divide|unsubstituted|intervening|direct|directly|halogen|halogenated|benzene|joined|atom|atoms)\b",
    re.IGNORECASE,
)

FREE_GEN_PROMPTS = {
    "gen_lead_hal": {
        "panel": "l16_fresh",
        "atlas_key": "halogen",
        "lead_suffix": " In this molecule, the two groups",
    },
    "gen_bare_hal": {
        "panel": "l16_fresh",
        "atlas_key": "halogen",
        "lead_suffix": "",
    },
    "gen_lead_broader": {
        "panel": "broader",
        "atlas_key": "broader",
        "lead_suffix": " In this molecule, the two sites",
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
            ["git", "-C", str(ROOT), "status", "--porcelain", "experiments/molecular_2d_wording_blind_v2"],
            text=True,
        ).strip()
    )
    return commit, (code_dirty or exp_dirty)


def priority(text: str) -> bytes:
    return sha256(("M2D-L18/broader/" + text).encode()).digest()


def verify_broader_clauses_disjoint(clauses: list[str], prompts: dict) -> None:
    """Enforce zero forbidden spatial/halogen/benzene words and zero 2-gram/3-gram overlap with M2D-L9."""
    def _words(s: str) -> list[str]:
        return re.findall(r"[a-z]+", s.lower())

    def _ngrams(ws: list[str], n: int) -> set[tuple[str, ...]]:
        return {tuple(ws[i : i + n]) for i in range(max(0, len(ws) - n + 1))}

    test_sents = [s for lst in prompts.values() for s in lst]
    test_2g = set().union(*(_ngrams(_words(s), 2) for s in test_sents))
    test_3g = set().union(*(_ngrams(_words(s), 3) for s in test_sents))
    for i, c in enumerate(clauses):
        m = BROADER_FORBIDDEN_RE.search(c)
        if m:
            raise ValueError(f"Forbidden word {m.group(0)!r} in broader clause {i}: {c!r}")
        ws = _words(c)
        ov2 = _ngrams(ws, 2) & test_2g
        ov3 = _ngrams(ws, 3) & test_3g
        if ov2 or ov3:
            raise ValueError(f"Lexical overlap in broader clause {i}: 2g={ov2}, 3g={ov3}")


def carbon_skeleton_scaffold(mol: Chem.Mol) -> str | None:
    """Canonical carbon-skeleton Murcko scaffold (aromatic pyridyl N -> C) requiring >= 2 rings."""
    core = MurckoScaffold.GetScaffoldForMol(mol)
    if rdMolDescriptors.CalcNumRings(core) < 2:
        return None
    rw = Chem.RWMol(core)
    for a in rw.GetAtoms():
        if a.GetIsAromatic() and a.GetAtomicNum() == 7 and a.GetDegree() == 2 and a.GetNumExplicitHs() == 0:
            a.SetAtomicNum(6)
    try:
        Chem.SanitizeMol(rw)
        return Chem.MolToSmiles(rw, isomericSmiles=False)
    except Exception:
        return None


def scaffold_to_carbon_skeleton(scaf_smi: str) -> str:
    m = Chem.MolFromSmiles(scaf_smi)
    if m is None:
        return scaf_smi
    rw = Chem.RWMol(m)
    for a in rw.GetAtoms():
        if a.GetIsAromatic() and a.GetAtomicNum() == 7 and a.GetDegree() == 2 and a.GetNumExplicitHs() == 0:
            a.SetAtomicNum(6)
    try:
        Chem.SanitizeMol(rw)
        return Chem.MolToSmiles(rw, isomericSmiles=False)
    except Exception:
        return scaf_smi


def parse_and_verify_broader_mol(smi: str, family: str, pos: int) -> dict | None:
    """Strictly verify zero-halogen single-fragment molecule with unique motif across all positions and non-chiral root."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return None
    if not (10 <= mol.GetNumHeavyAtoms() <= 50) or Chem.GetFormalCharge(mol) != 0:
        return None
    if any(a.GetAtomicNum() in HALOGEN_NUMS for a in mol.GetAtoms()):
        return None

    # Exclude stereogenic attachment roots so bond relocation cannot invert tetrahedral parity (P2-1)
    chiral_idxs = {idx for idx, _ in Chem.FindMolChiralCenters(mol, includeUnassigned=True)}

    info = mol.GetRingInfo()
    # Collect ALL rings matching the family motif across ANY position (2, 3, 4) to enforce global motif uniqueness (P2-2)
    all_matches = []
    if family in ("methyl", "methoxy"):
        for ring in info.AtomRings():
            if len(ring) != 6:
                continue
            atoms = [mol.GetAtomWithIdx(i) for i in ring]
            if any(a.GetAtomicNum() != 6 or not a.GetIsAromatic() or info.NumAtomRings(a.GetIdx()) != 1 for a in atoms):
                continue
            exos = [(a.GetIdx(), b.GetIdx()) for a in atoms for b in a.GetNeighbors() if b.GetIdx() not in ring]
            if len(exos) != 2 or exos[0][0] == exos[1][0]:
                continue
            for k_sub in (0, 1):
                site, sub_root = exos[k_sub]
                origin, _ = exos[1 - k_sub]
                ra = mol.GetAtomWithIdx(sub_root)
                ok = False
                if family == "methyl":
                    ok = (
                        ra.GetAtomicNum() == 6
                        and ra.GetDegree() == 1
                        and mol.GetBondBetweenAtoms(site, sub_root).GetBondType() == Chem.BondType.SINGLE
                    )
                else:
                    if (
                        ra.GetAtomicNum() == 8
                        and ra.GetDegree() == 2
                        and mol.GetBondBetweenAtoms(site, sub_root).GetBondType() == Chem.BondType.SINGLE
                    ):
                        other = [n for n in ra.GetNeighbors() if n.GetIdx() != site]
                        ok = len(other) == 1 and other[0].GetAtomicNum() == 6 and other[0].GetDegree() == 1
                if ok:
                    loc = len(Chem.GetShortestPath(mol, origin, site))
                    if loc in POSITIONS:
                        all_matches.append((loc, site, sub_root, origin, ring))
    elif family == "pyridyl":
        for ring in info.AtomRings():
            if len(ring) != 6:
                continue
            atoms = [mol.GetAtomWithIdx(i) for i in ring]
            if any(not a.GetIsAromatic() or info.NumAtomRings(a.GetIdx()) != 1 for a in atoms):
                continue
            ns = [a for a in atoms if a.GetAtomicNum() == 7]
            cs = [a for a in atoms if a.GetAtomicNum() == 6]
            if len(ns) != 1 or len(cs) != 5 or ns[0].GetDegree() != 2 or ns[0].GetNumExplicitHs() != 0:
                continue
            exos = [(a.GetIdx(), b.GetIdx()) for a in atoms for b in a.GetNeighbors() if b.GetIdx() not in ring]
            if len(exos) != 1:
                continue
            attach_c, exo_atom = exos[0]
            if attach_c == ns[0].GetIdx():
                continue
            loc = len(Chem.GetShortestPath(mol, ns[0].GetIdx(), attach_c))
            if loc in POSITIONS:
                all_matches.append((loc, attach_c, exo_atom, ns[0].GetIdx(), ring))
    else:
        raise ValueError(f"Unknown broader family: {family}")

    if len(all_matches) != 1 or all_matches[0][0] != pos:
        return None
    _, site, sub_root, ref_atom, ring = all_matches[0]
    if sub_root in chiral_idxs or mol.GetAtomWithIdx(sub_root).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
        return None
    sc = carbon_skeleton_scaffold(mol)
    if not sc:
        return None
    key = Chem.MolToInchiKey(mol)[:14]
    if len(key) != 14:
        return None
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(mol)
    return {
        "mol": mol,
        "site": site,
        "sub_root": sub_root,
        "ref_atom": ref_atom,
        "ring": ring,
        "scaffold": sc,
        "key": key,
        "fp": fp,
        "smiles": smi,
        "position": pos,
        "family": family,
    }


def _relocate_bond_smiles(mol: Chem.Mol, old_ring_atom: int, exo_atom: int, new_ring_atom: int) -> str:
    ed = Chem.RWMol(mol)
    ed.RemoveBond(old_ring_atom, exo_atom)
    ed.AddBond(new_ring_atom, exo_atom, Chem.BondType.SINGLE)
    for i in (old_ring_atom, new_ring_atom):
        a = ed.GetAtomWithIdx(i)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(False)
    Chem.SanitizeMol(ed)
    Chem.AssignStereochemistry(ed, cleanIt=True, force=True)
    return Chem.MolToSmiles(ed, isomericSmiles=True)


def verify_broader_pair_obj(r1: dict, r2: dict, cid1: int, cid2: int) -> dict | None:
    """Verify exact single-bond-relocation isomer pair with identical formula, mass, scaffold, and Tanimoto >= 0.5."""
    if r1["family"] != r2["family"] or r1["scaffold"] != r2["scaffold"] or r1["key"] == r2["key"]:
        return None
    if r1["position"] >= r2["position"]:
        return None
    m1, m2 = r1["mol"], r2["mol"]
    if rdMolDescriptors.CalcMolFormula(m1) != rdMolDescriptors.CalcMolFormula(m2):
        return None
    if abs(rdMolDescriptors.CalcExactMolWt(m1) - rdMolDescriptors.CalcExactMolWt(m2)) > 1e-9:
        return None
    sim = float(DataStructs.TanimotoSimilarity(r1["fp"], r2["fp"]))
    if sim < 0.5:
        return None

    expected = Chem.MolToSmiles(m2, isomericSmiles=True)
    ref_atom = r1["ref_atom"]
    ok = False
    for target in r1["ring"]:
        if target != ref_atom and len(Chem.GetShortestPath(m1, ref_atom, target)) == r2["position"]:
            try:
                if _relocate_bond_smiles(m1, r1["site"], r1["sub_root"], target) == expected:
                    ok = True
                    break
            except Exception:
                pass
    if not ok:
        return None
    return {
        "group": f"{r1['position']}-{r2['position']}",
        "positions": [r1["position"], r2["position"]],
        "family": r1["family"],
        "similarity": sim,
        "scaffold": r1["scaffold"],
        "key": [r1["key"], r2["key"]],
        "smiles": [r1["smiles"], r2["smiles"]],
        "cid": [int(cid1), int(cid2)],
    }


def verify_broader_pairs_independent(pairs: list[dict]) -> dict:
    """Independent end-to-end verification of every selected broader pair."""
    if not pairs:
        raise ValueError("Empty broader pairs list")
    keys: set[str] = set()
    scaffolds: set[str] = set()
    max_mass_err = 0.0
    for i, row in enumerate(pairs):
        fam = row["family"]
        a, b = row["positions"]
        if row["scaffold"] in scaffolds:
            raise ValueError(f"Duplicate scaffold at pair {i}")
        scaffolds.add(row["scaffold"])
        r1 = parse_and_verify_broader_mol(row["smiles"][0], fam, a)
        r2 = parse_and_verify_broader_mol(row["smiles"][1], fam, b)
        if r1 is None or r2 is None:
            raise ValueError(f"Broader pair {i} failed independent molecule verification")
        if r1["scaffold"] != row["scaffold"] or r2["scaffold"] != row["scaffold"]:
            raise ValueError(f"Broader pair {i} scaffold mismatch")
        if r1["key"] != row["key"][0] or r2["key"] != row["key"][1]:
            raise ValueError(f"Broader pair {i} InChIKey-14 mismatch")
        if r1["key"] in keys or r2["key"] in keys or r1["key"] == r2["key"]:
            raise ValueError(f"Broader pair {i} repeated connectivity key")
        keys.update((r1["key"], r2["key"]))
        chk = verify_broader_pair_obj(r1, r2, row["cid"][0], row["cid"][1])
        if chk is None:
            raise ValueError(f"Broader pair {i} failed single-bond relocation verification")
        mass_err = abs(rdMolDescriptors.CalcExactMolWt(r1["mol"]) - rdMolDescriptors.CalcExactMolWt(r2["mol"]))
        if mass_err > max_mass_err:
            max_mass_err = mass_err
    return {
        "checked": len(pairs),
        "molecules": len(keys),
        "scaffolds": len(scaffolds),
        "max_mass_error_da": max_mass_err,
    }


def load_all_exclusions(archive_dir: Path, l16_bundle_dir: Path) -> tuple[set[str], set[str]]:
    """Load 100% of historical L1..L16 connectivity keys and carbon-skeleton Murcko scaffolds."""
    from experiments.molecular_2d_cross_generalization.prepare import load_all_historical_exclusions

    keys, raw_scaffolds = load_all_historical_exclusions(archive_dir)
    l16_pairs = json.loads((l16_bundle_dir / "fresh_pairs.json").read_bytes())
    for row in l16_pairs:
        keys.update(row["key"])
        raw_scaffolds.add(row["scaffold"])
    skel_scaffolds = {scaffold_to_carbon_skeleton(s) for s in raw_scaffolds} | set(raw_scaffolds)
    return keys, skel_scaffolds


def select_broader_cohort(
    shards_dir: Path, sources_spec: dict, excl_keys: set[str], excl_scaffolds: set[str]
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Scan all 22 pinned PubChem shards and deterministically select disjoint broader anchors, cal pairs, and test pairs."""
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
        print(f"  [M2D-L18 prepare] verified & scanned {fname}", flush=True)

    # Phase 1: Select balanced cal (900) and test (900) pairs from multi-position candidate groups
    used_keys = set(excl_keys)
    used_scaf = set(excl_scaffolds)
    pair_pools: dict[tuple[str, str], list[dict]] = {c: [] for c in BROADER_CELLS}
    need_per_cell = PER_CELL_CAL + PER_CELL_TEST

    multi_keys = sorted((ck for ck, d in cands.items() if len(d) >= 2), key=lambda ck: priority(f"{ck[0]}|{ck[1]}"))
    for ck in multi_keys:
        if all(len(pair_pools[c]) >= need_per_cell for c in BROADER_CELLS):
            break
        fam, _ = ck
        d = cands[ck]
        # Skip if all contrasts for this family are already full
        if all(len(pair_pools[(g, fam)]) >= need_per_cell for g in GROUPS):
            continue
        parsed = {}
        for pos, (cid, smi, _) in d.items():
            r = parse_and_verify_broader_mol(smi, fam, pos)
            if r is not None and r["key"] not in used_keys and r["scaffold"] not in used_scaf:
                parsed[pos] = (r, cid)
        for i, j in combinations(sorted(parsed.keys()), 2):
            cell = (f"{i}-{j}", fam)
            if len(pair_pools[cell]) >= need_per_cell:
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
                break  # At most one pair per scaffold group

    for c in BROADER_CELLS:
        if len(pair_pools[c]) < need_per_cell:
            raise RuntimeError(f"Insufficient broader pairs for cell {c}: {len(pair_pools[c])} < {need_per_cell}")

    # Interleave deterministically by row index across the 9 cells (exact L16_FRESH layout!)
    cal_pairs: list[dict] = []
    test_pairs: list[dict] = []
    for row_idx in range(PER_CELL_CAL):
        for c in BROADER_CELLS:
            cal_pairs.append(pair_pools[c][row_idx])
    for row_idx in range(PER_CELL_TEST):
        for c in BROADER_CELLS:
            test_pairs.append(pair_pools[c][PER_CELL_CAL + row_idx])

    # Phase 2: Select 2,700 strictly disjoint single-molecule anchors (300 per (pos, family) cell)
    anchor_pools: dict[tuple[int, str], list[dict]] = {c: [] for c in ANCHOR_CELLS}
    single_keys = sorted((ck for ck, d in cands.items() if len(d) == 1), key=lambda ck: priority(f"A|{ck[0]}|{ck[1]}"))
    for ck in single_keys:
        if all(len(anchor_pools[c]) >= PER_CELL_ANCHOR for c in ANCHOR_CELLS):
            break
        fam, _ = ck
        pos, (cid, smi, _) = next(iter(cands[ck].items()))
        cell = (pos, fam)
        if len(anchor_pools[cell]) >= PER_CELL_ANCHOR:
            continue
        r = parse_and_verify_broader_mol(smi, fam, pos)
        if r is None or r["key"] in used_keys or r["scaffold"] in used_scaf:
            continue
        anchor_pools[cell].append(
            {
                "cid": int(cid),
                "smiles": smi,
                "key": r["key"],
                "scaffold": r["scaffold"],
                "position": int(pos),
                "family": fam,
            }
        )
        used_keys.add(r["key"])
        used_scaf.add(r["scaffold"])

    for c in ANCHOR_CELLS:
        if len(anchor_pools[c]) < PER_CELL_ANCHOR:
            raise RuntimeError(f"Insufficient broader anchors for cell {c}: {len(anchor_pools[c])} < {PER_CELL_ANCHOR}")

    anchors = sorted(
        [row for c in ANCHOR_CELLS for row in anchor_pools[c]],
        key=lambda r: priority(f"REF|{r['key']}"),
    )

    # Independent verification of cal & test pairs and strict global disjointness
    chk_cal = verify_broader_pairs_independent(cal_pairs)
    chk_test = verify_broader_pairs_independent(test_pairs)
    all_keys = (
        [r["key"] for r in anchors]
        + [k for p in cal_pairs for k in p["key"]]
        + [k for p in test_pairs for k in p["key"]]
    )
    all_scafs = (
        [r["scaffold"] for r in anchors]
        + [p["scaffold"] for p in cal_pairs]
        + [p["scaffold"] for p in test_pairs]
    )
    if len(set(all_keys)) != len(all_keys):
        raise AssertionError("Connectivity key overlap inside L18_BROADER splits")
    if len(set(all_scafs)) != len(all_scafs):
        raise AssertionError("Carbon-skeleton scaffold overlap inside L18_BROADER splits")
    if set(all_keys) & excl_keys:
        raise AssertionError("Historical connectivity key overlap leaked into L18_BROADER")
    if set(all_scafs) & excl_scaffolds:
        raise AssertionError("Historical scaffold overlap leaked into L18_BROADER")

    stats = {
        "n_anchors": len(anchors),
        "n_cal_pairs": len(cal_pairs),
        "n_test_pairs": len(test_pairs),
        "cal_verify": chk_cal,
        "test_verify": chk_test,
        "anchor_cells": {f"{p}_{f}": len(anchor_pools[(p, f)]) for p, f in ANCHOR_CELLS},
    }
    print(f"  [M2D-L18 prepare] L18_BROADER verified: {stats}", flush=True)
    return anchors, cal_pairs, test_pairs, stats


def extract_general_topo_features(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unified halogen-independent, element-aware 2D molecular graph features: AtomPair (2048), TopoTorsion (2048), path_hist (24), moments (16)."""
    ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
    tt_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)
    n = len(smiles_list)
    ap_mat = np.zeros((n, 2048), dtype=np.float32)
    tt_mat = np.zeros((n, 2048), dtype=np.float32)
    path_hist = np.zeros((n, 24), dtype=np.float64)
    moments = np.zeros((n, 16), dtype=np.float64)
    bins_d = np.arange(1, 14)

    for idx, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise ValueError(f"RDKit failed to parse SMILES at {idx}: {smi!r}")
        ap_mat[idx] = ap_gen.GetFingerprintAsNumPy(m).astype(np.float32)
        tt_mat[idx] = tt_gen.GetFingerprintAsNumPy(m).astype(np.float32)

        D = rdmolops.GetDistanceMatrix(m)
        A = rdmolops.GetAdjacencyMatrix(m).astype(np.float64)
        deg = A.sum(axis=1)
        L = np.diag(deg) - A
        Lp = np.linalg.pinv(L)
        dLp = np.diag(Lp)
        R = dLp[:, None] + dLp[None, :] - 2.0 * Lp

        z = np.array([a.GetAtomicNum() for a in m.GetAtoms()], dtype=np.int32)
        n_at = len(z)
        triu = np.triu_indices(n_at, 1)
        d_all = D[triu]
        r_all = R[triu]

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
            d_deg1_m = float(D[deg1_mask].mean())
            r_deg1_m = float(R[deg1_mask].mean())
        else:
            d_deg1_m, r_deg1_m = 0.0, 0.0

        path_hist[idx, :12] = h_all_n
        path_hist[idx, 12:] = h_het_n
        moments[idx] = np.array(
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

    return ap_mat, tt_mat, path_hist, moments


def compute_desc_15d(smiles_list: list[str]) -> np.ndarray:
    """Exact 15D RDKit global-descriptor baseline (includes BertzCT)."""
    out = np.empty((len(smiles_list), 15), dtype=np.float64)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit failed to parse SMILES at {i}: {smi!r}")
        out[i] = np.array(
            [
                Descriptors.MolWt(mol),
                Descriptors.MolLogP(mol),
                Descriptors.TPSA(mol),
                Descriptors.NumHDonors(mol),
                Descriptors.NumHAcceptors(mol),
                Descriptors.NumRotatableBonds(mol),
                Descriptors.NumAromaticRings(mol),
                Descriptors.NumAliphaticRings(mol),
                Descriptors.FractionCSP3(mol),
                Descriptors.HeavyAtomCount(mol),
                Descriptors.BertzCT(mol),
                Descriptors.MolMR(mol),
                QED.qed(mol),
                Descriptors.RingCount(mol),
                Descriptors.NumHeteroatoms(mol),
            ],
            dtype=np.float64,
        )
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite value in compute_desc_15d")
    return out


def compute_general_similarity_block(
    ap_q: np.ndarray,
    tt_q: np.ndarray,
    ph_q: np.ndarray,
    mo_q: np.ndarray,
    ap_a: np.ndarray,
    tt_a: np.ndarray,
    ph_a: np.ndarray,
    mo_a: np.ndarray,
    scale_ph: float,
    scale_mo: float,
) -> np.ndarray:
    """Pure-physics K_gen = 0.40*T_AP + 0.20*T_TT + 0.20*S_path + 0.20*S_resist."""
    def _tanimoto(q: np.ndarray, a: np.ndarray) -> np.ndarray:
        dot = q @ a.T
        nq = q.sum(axis=1, keepdims=True)
        na = a.sum(axis=1, keepdims=True).T
        denom = nq + na - dot
        return np.where(denom > 1e-12, dot / np.maximum(denom, 1e-12), 0.0).astype(np.float64)

    t_ap = _tanimoto(ap_q, ap_a)
    t_tt = _tanimoto(tt_q, tt_a)

    ph_q2 = (ph_q * ph_q).sum(axis=1, keepdims=True)
    ph_a2 = (ph_a * ph_a).sum(axis=1, keepdims=True).T
    d2_ph = np.maximum(ph_q2 + ph_a2 - 2.0 * (ph_q @ ph_a.T), 0.0)
    s_ph = np.exp(-d2_ph / scale_ph)

    mo_q2 = (mo_q * mo_q).sum(axis=1, keepdims=True)
    mo_a2 = (mo_a * mo_a).sum(axis=1, keepdims=True).T
    d2_mo = np.maximum(mo_q2 + mo_a2 - 2.0 * (mo_q @ mo_a.T), 0.0)
    s_mo = np.exp(-d2_mo / scale_mo)

    return 0.40 * t_ap + 0.20 * t_tt + 0.20 * s_ph + 0.20 * s_mo


def build_broader_manifolds(
    anchors: list[dict], cal_pairs: list[dict], test_pairs: list[dict]
) -> tuple[dict[str, np.ndarray], dict]:
    """Build living (dK/dt != 0) + end-to-end static spectral (dK/dt = 0) + desc_15d manifolds for L18_BROADER."""
    ref_smiles = [r["smiles"] for r in anchors]
    cal_smiles = [s for p in cal_pairs for s in p["smiles"]]
    test_smiles = [s for p in test_pairs for s in p["smiles"]]

    print("  [M2D-L18 prepare] extracting halogen-independent element-aware 2D graph & resistance features for L18_BROADER...", flush=True)
    ap_r, tt_r, ph_r, mo_r = extract_general_topo_features(ref_smiles)
    ap_c, tt_c, ph_c, mo_c = extract_general_topo_features(cal_smiles)
    ap_t, tt_t, ph_t, mo_t = extract_general_topo_features(test_smiles)

    # Fit standardization strictly on the 2,700 disjoint anchors (zero cal/test leakage!)
    ph_mu, ph_sd = ph_r.mean(axis=0), np.maximum(ph_r.std(axis=0), 1e-12)
    mo_mu, mo_sd = mo_r.mean(axis=0), np.maximum(mo_r.std(axis=0), 1e-12)
    ph_rs, ph_cs, ph_ts = (ph_r - ph_mu) / ph_sd, (ph_c - ph_mu) / ph_sd, (ph_t - ph_mu) / ph_sd
    mo_rs, mo_cs, mo_ts = (mo_r - mo_mu) / mo_sd, (mo_c - mo_mu) / mo_sd, (mo_t - mo_mu) / mo_sd
    scale_ph = float(2.0 * ph_rs.shape[1])
    scale_mo = float(2.0 * mo_rs.shape[1])

    print("  [M2D-L18 prepare] constructing 2,700-anchor normalized coupling matrix K_norm...", flush=True)
    S_aa = compute_general_similarity_block(ap_r, tt_r, ph_rs, mo_rs, ap_r, tt_r, ph_rs, mo_rs, scale_ph, scale_mo)
    np.fill_diagonal(S_aa, -np.inf)
    n_a = S_aa.shape[0]
    W_aa = np.zeros((n_a, n_a), dtype=np.float64)
    for i in range(n_a):
        top = np.argpartition(S_aa[i], -K_NN)[-K_NN:]
        W_aa[i, top] = np.maximum(S_aa[i, top], 1e-6)
    W_aa = np.maximum(W_aa, W_aa.T)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(W_aa.sum(axis=1), 1e-12))
    K_norm = (W_aa * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]

    # 1. Pure static spectral Z0 anchors (dK/dt = 0)
    _, evecs = eigh(K_norm, subset_by_index=[max(0, n_a - DIM), n_a - 1])
    Z0 = evecs[:, ::-1].copy()
    Z0 /= np.maximum(np.linalg.norm(Z0, axis=1, keepdims=True), 1e-12)

    # 2. Living Coherence Capital L-BFGS settled anchors (dK/dt != 0)
    print(f"  [M2D-L18 prepare] settling {n_a} broader anchors via Coherence Capital L-BFGS...", flush=True)
    Z_live_anchor, settle_info = settle_anchors_coherence_capital(K_norm, dim=DIM, maxiter=LBFGS_STEPS)
    if not settle_info["monotone_gain"]:
        raise RuntimeError(f"Non-monotone anchor settlement on L18_BROADER: {settle_info}")

    S_ca = compute_general_similarity_block(ap_c, tt_c, ph_cs, mo_cs, ap_r, tt_r, ph_rs, mo_rs, scale_ph, scale_mo)
    S_ta = compute_general_similarity_block(ap_t, tt_t, ph_ts, mo_ts, ap_r, tt_r, ph_rs, mo_rs, scale_ph, scale_mo)

    print("  [M2D-L18 prepare] inductively inserting cal & test pairs (living CLR + static spectral)...", flush=True)
    cal_live, _, cal_motion = insert_queries_inductive(S_ca, Z_live_anchor)
    test_live, _, test_motion = insert_queries_inductive(S_ta, Z_live_anchor)
    cal_static_e2e = insert_queries_pure_static(S_ca, Z0)
    test_static_e2e = insert_queries_pure_static(S_ta, Z0)

    ref_desc = compute_desc_15d(ref_smiles)
    cal_desc = compute_desc_15d(cal_smiles)
    test_desc = compute_desc_15d(test_smiles)

    G_live = Z_live_anchor @ Z_live_anchor.T
    G_z0 = Z0 @ Z0.T
    gram_rel_diff = float(np.linalg.norm(G_live - G_z0) / max(float(np.linalg.norm(G_live)), 1e-12))

    broader_cal_group = np.array([GROUP_TO_IDX[p["group"]] for p in cal_pairs], dtype=np.int32)
    broader_test_group = np.array([GROUP_TO_IDX[p["group"]] for p in test_pairs], dtype=np.int32)
    broader_test_family = np.array([FAMILY_TO_IDX[p["family"]] for p in test_pairs], dtype=np.int32)
    broader_test_cell = np.array(
        [GROUP_TO_IDX[p["group"]] * len(BROADER_FAMILIES) + FAMILY_TO_IDX[p["family"]] for p in test_pairs],
        dtype=np.int32,
    )

    arrs = {
        "broader_ref_topo_live": Z_live_anchor.astype(np.float32),
        "broader_cal_topo_live": cal_live.astype(np.float32),
        "broader_test_topo_live": test_live.astype(np.float32),
        "broader_ref_topo_static_e2e": Z0.astype(np.float32),
        "broader_cal_topo_static_e2e": cal_static_e2e.astype(np.float32),
        "broader_test_topo_static_e2e": test_static_e2e.astype(np.float32),
        "broader_ref_desc": ref_desc.astype(np.float32),
        "broader_cal_desc": cal_desc.astype(np.float32),
        "broader_test_desc": test_desc.astype(np.float32),
        "broader_cal_group": broader_cal_group,
        "broader_test_group": broader_test_group,
        "broader_test_family": broader_test_family,
        "broader_test_cell": broader_test_cell,
    }
    diag = {
        "anchor_settle_info": settle_info,
        "cal_clr_mean_rel_motion": cal_motion,
        "test_clr_mean_rel_motion": test_motion,
        "anchor_gram_rel_diff": gram_rel_diff,
    }
    print(f"  [M2D-L18 prepare] L18_BROADER manifold diagnostics: {diag}", flush=True)
    return arrs, diag


def select_stratified_free_gen_indices(cells: np.ndarray, per_cell: int = FREE_GEN_PER_CELL) -> np.ndarray:
    """Deterministically select first `per_cell` pairs per stratum (9 * 20 = 180 pairs = 360 mols = 6 * 60)."""
    uniq = np.unique(cells)
    if len(uniq) != 9:
        raise ValueError(f"Expected 9 strata, got {len(uniq)}")
    by_c = [np.where(cells == u)[0][:per_cell] for u in uniq]
    if any(len(ix) != per_cell for ix in by_c):
        raise ValueError("Stratum had fewer pairs than FREE_GEN_PER_CELL")
    # Interleave row-by-row across the 9 cells so every batch of 60 molecules stays stratum-balanced
    out = []
    for r in range(per_cell):
        for c_arr in by_c:
            out.append(int(c_arr[r]))
    return np.array(out, dtype=np.int32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pubchem_shards_dir", type=Path)
    ap.add_argument("l17_bundle_dir", type=Path)
    ap.add_argument("l16_bundle_dir", type=Path)
    ap.add_argument("woven_archive_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    commit, dirty = git_head()
    if dirty and not args.allow_dirty:
        raise SystemExit(
            "ERROR: tracked code or experiments/molecular_2d_wording_blind_v2 has uncommitted changes. "
            "Commit first or pass --allow-dirty."
        )

    l17_dir = args.l17_bundle_dir.resolve()
    l16_dir = args.l16_bundle_dir.resolve()
    l17_manifest = json.loads((l17_dir / "manifest.json").read_bytes())
    for name, expected in l17_manifest.items():
        if digest(l17_dir / name) != expected:
            raise ValueError(f"Source M2D-L17 bundle integrity failure on {name}")
    l17_lock = json.loads((l17_dir / "lock.json").read_bytes())
    l17_texts = json.loads((l17_dir / "texts.json").read_bytes())
    l17_mol = dict(np.load(l17_dir / "molecular_l17.npz"))

    l9_prompts_path = ROOT / "experiments/molecular_2d_wording/prompts.json"
    l9_prompts = json.loads(l9_prompts_path.read_bytes())
    verify_generic_clauses_disjoint(HAL_GENERIC_ATLAS_CLAUSES, l9_prompts)
    verify_broader_clauses_disjoint(BROADER_GENERIC_ATLAS_CLAUSES, BROADER_PROMPTS)

    sources_path = ROOT / "experiments/molecular_2d_cross_generalization/sources.json"
    sources_spec = json.loads(sources_path.read_bytes())

    excl_keys, excl_scafs = load_all_exclusions(args.woven_archive_dir.resolve(), l16_dir)
    print(f"  [M2D-L18 prepare] loaded {len(excl_keys)} historical keys and {len(excl_scafs)} excluded scaffolds", flush=True)

    anchors, cal_pairs, test_pairs, broader_stats = select_broader_cohort(
        args.pubchem_shards_dir.resolve(), sources_spec, excl_keys, excl_scafs
    )
    broader_arrs, broader_diag = build_broader_manifolds(anchors, cal_pairs, test_pairs)

    l16_fg_idx = select_stratified_free_gen_indices(l17_mol["l16_cell"].astype(np.int32), FREE_GEN_PER_CELL)
    broader_fg_idx = select_stratified_free_gen_indices(broader_arrs["broader_test_cell"], FREE_GEN_PER_CELL)

    # Combine sealed L16_FRESH arrays + brand-new L18_BROADER arrays
    mol_out = {
        "ref_topo_live": l17_mol["ref_topo_live"],
        "l8p_topo_live": l17_mol["l8p_topo_live"],
        "q16_topo_live": l17_mol["q16_topo_live"],
        "ref_desc": l17_mol["ref_desc"],
        "l8p_desc": l17_mol["l8p_desc"],
        "q16_desc": l17_mol["q16_desc"],
        "l8p_group": l17_mol["l8p_group"],
        "l16_group": l17_mol["l16_group"],
        "l16_cell": l17_mol["l16_cell"],
        "l16_free_gen_pair_idx": l16_fg_idx,
        "broader_free_gen_pair_idx": broader_fg_idx,
        **broader_arrs,
    }

    # Build dual text payloads (halogen L16_FRESH with a1..b4; broader L18_BROADER with chemically valid site-neutral s1..s8)
    b2_conts_hal = dict(l17_texts["block2_format_b"]["continuations"])
    b2_conts_broader = {k: [" " + s for s in v] for k, v in BROADER_PROMPTS.items()}
    b2_conts_broader["familiar"] = [" " + s for s in BROADER_FAMILIAR_SENTS]

    texts_payload = {
        "halogen": {
            "set_order": list(l17_texts["block2_format_b"]["set_order"]),
            "base_neutral_prefix": l17_texts["base_neutral_prefix"],
            "base_calibration_prompts": list(l17_texts["base_calibration_prompts"]),
            "generic_atlas_clauses": list(HAL_GENERIC_ATLAS_CLAUSES),
            "continuations": b2_conts_hal,
        },
        "broader": {
            "set_order": list(BROADER_SET_ORDER),
            "base_neutral_prefix": BROADER_BASE_NEU,
            "base_calibration_prompts": list(BROADER_BASE_FAM),
            "generic_atlas_clauses": list(BROADER_GENERIC_ATLAS_CLAUSES),
            "continuations": b2_conts_broader,
        },
        "free_gen_prompts": FREE_GEN_PROMPTS,
    }

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mol_path = out_dir / "molecular_l18.npz"
    np.savez_compressed(mol_path, **mol_out)

    texts_path = out_dir / "texts.json"
    texts_path.write_text(json.dumps(texts_payload, sort_keys=True, indent=2) + "\n")

    broader_meta_path = out_dir / "broader_cohort.json"
    broader_meta_path.write_text(
        json.dumps(
            {"anchors": anchors, "cal_pairs": cal_pairs, "test_pairs": test_pairs},
            sort_keys=True,
            indent=1,
        )
        + "\n"
    )

    lock = {
        "experiment": "M2D-L18",
        "tier": TIER,
        "commit": commit,
        "dirty": dirty,
        "protocol_sha256": digest(HERE / "PROTOCOL.md"),
        "prepare_sha256": digest(HERE / "prepare.py"),
        "run_gpu_sha256": digest(HERE / "run_gpu.py"),
        "analyze_sha256": digest(HERE / "analyze.py"),
        "source_l17_lock_sha256": digest(l17_dir / "lock.json"),
        "source_l17_mol_sha256": digest(l17_dir / "molecular_l17.npz"),
        "source_pubchem_sources_sha256": digest(sources_path),
        "l9_prompts_sha256": digest(l9_prompts_path),
        "molecular_l18_sha256": digest(mol_path),
        "texts_sha256": digest(texts_path),
        "broader_cohort_sha256": digest(broader_meta_path),
        "broader_stats": broader_stats,
        "broader_manifold_diagnostics": broader_diag,
        "free_gen_subset_sizes": {
            "l16_fresh_pairs": int(len(l16_fg_idx)),
            "broader_pairs": int(len(broader_fg_idx)),
        },
        "models": l17_lock["models"],
    }
    lock_path = out_dir / "lock.json"
    lock_path.write_text(json.dumps(lock, sort_keys=True, indent=2) + "\n")

    manifest = {
        "molecular_l18.npz": digest(mol_path),
        "texts.json": digest(texts_path),
        "broader_cohort.json": digest(broader_meta_path),
        "lock.json": digest(lock_path),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(f"[M2D-L18 prepare] SEALED bundle at {out_dir}", flush=True)
    print(f"  molecular_l18.npz sha256: {manifest['molecular_l18.npz']}", flush=True)
    print(f"  texts.json        sha256: {manifest['texts.json']}", flush=True)


if __name__ == "__main__":
    main()
