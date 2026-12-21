"""Outcome-blind M3D-24 (multisite01) cohort miner, full historical + spent-dev exclusion
enforcer, rdCIPLabeler ground-truth builder, automorphism-safe MM_homo correspondence,
and exact mirror-reflection parity sealer over 3D-untouched shard_004..042.

Zero neural networks. Zero Cremer-Pople rejection. Zero outcome peeking.
All 12 Astra Stage-1 Co-Design corrections integrated prior to Commit 2.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdCIPLabeler, rdFingerprintGenerator

from .adapter import HERE, RESULTS, ROOT, digest, require
from .multisite_physics import (
    canonical_tuple_sort_key,
    canonicalize_core_tuples,
    extract_multisite_molecule_features,
)
from .ring3d_cohort import (
    _chiral_parity_signature,
    _tuple_stereo_labels,
    compile_ecfp4_fps,
    max_ecfp4_against_ref,
)
from .ring3d_physics import build_stereo_blind_graph_2d, extract_stereo_blind_cores
from .stereo3d_cohort import (
    ALLOWED_Z,
    K_CONF,
    MAX_EMBED_ATTEMPTS,
    MMFF_MAX_ITERS,
    _has_cohort_b_ring_motif,
    _multiring_murcko,
    _pick_canonical_iso,
    _reflect_mol_x,
    _seed_u31,
    _sha256_str,
    _sorted_keys_sha,
    _standardize_parent_ik14,
    _strip_stereo,
    align_partner_mols,
    build_joint_components,
    ring_topological_cis_trans,
    verify_cross_split_disjointness,
)

RDLogger.DisableLog("rdApp.*")

MANIFEST_PATH = HERE / "multisite_inputs.sha256"
SOURCES_PATH = HERE / "multisite_sources.json"
EXPECTED_SOURCES_SHA256 = "fcb4bf47e3709f63d7621529b4a19bc37f721d419223be47ed833ae7cc19f621"
EXPECTED_MANIFEST_SHA256 = "9fe9a236255aa5b8abb7e415aea987fa14beb8f03036b668168e065c630b04c3"

OUT_DIR = RESULTS / "multisite01"
M3D22_DIR = RESULTS / "stereo3d01"
M3D23_DIR = RESULTS / "ring3d01"

# Preregistered M3D-24 targets (M3D-24-AMEND-V1 outcome-blind supply alignment)
TARGET_RC_ANCHOR = 512
TARGET_RC_CAL_RING = 60       # balanced 30 R + 30 S spectator
TARGET_RC_CAL_CHIRAL = 60     # balanced 30 trans + 30 cis spectator
TARGET_RC_TEST_RING = 200     # floor >= 180
TARGET_RC_TEST_CHIRAL = 250   # natural supply floor >= 140

TARGET_AC_ANCHOR = 512
TARGET_AC_CAL_ALK = 60        # balanced R/S spectator, matched 50/50 with AC_cal_chiral
TARGET_AC_CAL_CHIRAL = 60     # balanced E/Z spectator
TARGET_AC_TEST_ALK = 150      # optional diagnostic if scarce
TARGET_AC_TEST_CHIRAL = 150   # takes all remaining mutually-disjoint chiral flips up to 150

TARGET_MM_HETERO_RING = 150   # Commit-1 confirmatory floor >= 100 strictly preserved!
TARGET_MM_HETERO_ALK = 150
TARGET_MM_HOMO_MAX = 200      # Commit-1 confirmatory floor >= 100 strictly preserved!


def verify_multisite_inputs() -> Tuple[Dict[str, str], dict]:
    src_sha = digest(SOURCES_PATH)
    require(
        src_sha == EXPECTED_SOURCES_SHA256,
        f"multisite_sources.json mismatch: {src_sha} != {EXPECTED_SOURCES_SHA256}",
    )
    man_sha = digest(MANIFEST_PATH)
    require(
        man_sha == EXPECTED_MANIFEST_SHA256,
        f"multisite_inputs.sha256 mismatch: {man_sha} != {EXPECTED_MANIFEST_SHA256}",
    )
    sources = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    entries: Dict[str, str] = {}
    for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        exp, rel = line.split()
        act = digest(ROOT / rel)
        require(act == exp, f"M3D-24 input SHA-256 mismatch for {rel}: {act} != {exp}")
        entries[rel] = act
    require(len(entries) == 15, f"Expected 15 entries in multisite_inputs.sha256, got {len(entries)}")
    return entries, sources


# ---------------------------------------------------------------------------
# 1. Complete M3D-24 Exclusion Universe (Dev 4M + 24,280 Retained + 2,069 Rejected)
# ---------------------------------------------------------------------------

def _dev_base_ik14_chunk(pair_chunk: Sequence[Tuple[Optional[str], Optional[str]]]) -> List[str]:
    """Fast exact reconstruction of M3D-22's 4,275,222 dev base ik14 keys (matching 4d2417ee...)."""
    out: List[str] = []
    for smi, inc in pair_chunk:
        raw_ik = ""
        inc_str = inc if (isinstance(inc, str) and inc.startswith("InChI=")) else ""
        smi_str = smi if (isinstance(smi, str) and smi) else ""
        if inc_str:
            try:
                ik = Chem.InchiToInchiKey(inc_str)
                if ik and len(ik) >= 14:
                    raw_ik = ik[:14]
                    out.append(raw_ik)
            except Exception:
                pass
        mol_flat = None
        if not raw_ik and smi_str:
            mol = Chem.MolFromSmiles(smi_str)
            if mol is not None:
                mol_flat = _strip_stereo(mol)
                try:
                    ik = Chem.MolToInchiKey(mol_flat)[:14]
                    if ik:
                        raw_ik = ik
                        out.append(raw_ik)
                except Exception:
                    pass
        inc_parts = inc_str.split("/") if inc_str else []
        inc_needs_parent = bool(len(inc_parts) > 1 and ("." in inc_parts[1] or "/q" in inc_str or "/p" in inc_str))
        smi_needs_parent = bool(smi_str and ("." in smi_str or "+" in smi_str or ("[" in smi_str and "-" in smi_str)))
        if smi_needs_parent or inc_needs_parent:
            if mol_flat is None and smi_str:
                m = Chem.MolFromSmiles(smi_str)
                if m is not None:
                    mol_flat = _strip_stereo(m)
            if mol_flat is None and inc_str:
                try:
                    m = Chem.MolFromInchi(inc_str)
                    if m is not None:
                        mol_flat = _strip_stereo(m)
                except Exception:
                    pass
            if mol_flat is not None:
                std = _standardize_parent_ik14(mol_flat)
                if std and std != raw_ik:
                    out.append(std)
    return out


def build_multisite_exclusion_universe(
    sources: dict,
    workers: int = 8,
    woven_archive: Optional[Path] = None,
) -> Dict[str, object]:
    """Reconstruct complete M3D-24 exclusion universe:
      - Full 4,292,903 M3D-22 baseline ik14 (reconstructed from shard_001..003, 043 + verified SHA)
      - Verified dev_shards_excl_v2.json.gz extra raw-SMILES ik14 (215) & dev multiring scaffolds (1,480,782)
      - ALL 24,280 retained prior-study flat SMILES (M2D-L16 + M3D-01..M3D-23, verified SHA 3025c729...)
      - ALL 2,069 additional spent-development flat SMILES from M3D-23 r1_rejected_pre_audit
      - Compiled stereo-blind ECFP4 reference fingerprints for all 26,349 prior/spent flat SMILES!
    """
    frozen_hist = json.loads(gzip.decompress((M3D22_DIR / "exclusion_universe.json.gz").read_bytes()).decode("utf-8"))
    hist_ik14 = set(frozen_hist["historical_ik14"])
    hist_flat = set(frozen_hist["historical_flat_smi"])
    hist_mr = set(frozen_hist["historical_multiring"])

    if woven_archive is not None and woven_archive.exists():
        from experiments.molecular_2d_cross_generalization.prepare import load_all_historical_exclusions

        m2d_keys, m2d_scaf = load_all_historical_exclusions(woven_archive)
        require(
            len(m2d_keys) == int(frozen_hist["hist_m2d_keys_n"])
            and len(m2d_scaf) == int(frozen_hist["hist_m2d_scaf_n"])
            and m2d_keys.issubset(hist_ik14),
            "Woven archive M2D L1-L9 mismatch",
        )

    # 1. Reconstruct full dev base ik14 union from shard_001..003, 043 & verify exact M3D-22 SHA
    dev_base_ik14: set = set()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sname, exp_sha in sorted(sources["development_excluded_shards_sha256"].items()):
            lp = Path(
                hf_hub_download(
                    repo_id=sources["dataset"],
                    filename=f"data/{sname}",
                    repo_type="dataset",
                    revision=sources["revision"],
                )
            )
            require(digest(lp) == exp_sha, f"Dev shard SHA mismatch: {sname}")
            tbl = pq.read_table(lp, columns=["SMILES", "inchi"])
            smis = tbl.column("SMILES").to_pylist()
            inchis = tbl.column("inchi").to_pylist()
            ch_sz = max(12000, (len(smis) + workers * 8 - 1) // (workers * 8))
            chunks = [list(zip(smis[i : i + ch_sz], inchis[i : i + ch_sz])) for i in range(0, len(smis), ch_sz)]
            for ks in ex.map(_dev_base_ik14_chunk, chunks):
                dev_base_ik14.update(ks)

    baseline_union = hist_ik14 | dev_base_ik14
    exp_n = int(sources["prior_exclusion_pins"]["m3d22_combined_excl_ik14_n"])
    exp_sha = str(sources["prior_exclusion_pins"]["m3d22_combined_excl_ik14_sha256"])
    require(
        len(baseline_union) == exp_n and _sorted_keys_sha(baseline_union) == exp_sha,
        f"M3D-22 baseline exclusion mismatch: n={len(baseline_union)} (exp {exp_n}), sha={_sorted_keys_sha(baseline_union)}",
    )

    # 2. Load verified dev_shards_excl_v2.json.gz (extra raw-SMILES ik14 + 1,480,782 dev multiring scaffolds)
    dev_v2 = json.loads(gzip.decompress((M3D23_DIR / "dev_shards_excl_v2.json.gz").read_bytes()).decode("utf-8"))
    require(
        _sorted_keys_sha(dev_base_ik14) == dev_v2["dev_base_ik14_sha256"],
        "Reconstructed dev_base_ik14 SHA does not match dev_shards_excl_v2.json.gz!",
    )
    dev_extra_ik14 = set(dev_v2["dev_extra_ik14"])
    dev_multiring = set(dev_v2["dev_multiring"])

    # 3. Load M3D-22 retained (4,700) + M3D-23 retained (2,756) => exact 24,280 retained prior-study flat SMILES
    m22_ret = json.loads(gzip.decompress((M3D23_DIR / "m3d22_retained_4700.json.gz").read_bytes()).decode("utf-8"))
    m23_lock = json.loads((M3D23_DIR / "cohort_lock.json").read_text(encoding="utf-8"))
    m23_r1_rej = json.loads((M3D23_DIR / "r1_rejected_pre_audit/cohort_lock.json").read_text(encoding="utf-8"))

    retained_flats: set = set(hist_flat)
    for recs in m22_ret["splits"].values():
        for r in recs:
            retained_flats.add(r["flat_smi"])
    for recs in m23_lock["manifests"].values():
        for r in recs:
            retained_flats.add(r["flat_smi"])

    require(
        len(retained_flats) == int(sources["prior_exclusion_pins"]["m3d23_retained_24280_flat_smi_n"])
        and _sorted_keys_sha(retained_flats) == sources["prior_exclusion_pins"]["m3d23_retained_24280_flat_smi_sha256"],
        f"Retained 24,280 flat SMILES digest mismatch: n={len(retained_flats)}, sha={_sorted_keys_sha(retained_flats)}",
    )

    spent_dev_extra_flats: set = set()
    for recs in m23_r1_rej["manifests"].values():
        for r in recs:
            fs = r["flat_smi"]
            if fs not in retained_flats:
                spent_dev_extra_flats.add(fs)
    require(
        len(spent_dev_extra_flats) == int(sources["prior_exclusion_pins"]["m3d23_r1_rejected_extra_flat_smi_n"]),
        f"Expected 2069 spent-dev extra flat SMILES, got {len(spent_dev_extra_flats)}",
    )

    # Recompute ik14, std_ik14, and multiring Murcko scaffolds for ALL M3D-22, M3D-23 retained, and spent-dev SMILES
    all_new_flats = (retained_flats - hist_flat) | spent_dev_extra_flats
    extra_prior_ik14: set = set()
    extra_prior_mr: set = set()
    for fs in sorted(all_new_flats):
        m = Chem.MolFromSmiles(fs)
        require(m is not None, f"Invalid prior flat_smi: {fs}")
        extra_prior_ik14.add(Chem.MolToInchiKey(m)[:14])
        std = _standardize_parent_ik14(m)
        if std:
            extra_prior_ik14.add(std)
        mr = _multiring_murcko(m)
        if mr:
            extra_prior_mr.add(mr)

    excl_ik14 = baseline_union | dev_extra_ik14 | extra_prior_ik14
    excl_flat = retained_flats | spent_dev_extra_flats
    excl_mr = hist_mr | dev_multiring | extra_prior_mr

    ecfp4_ref_smis = sorted(excl_flat)
    ecfp4_ref_fps, _ = compile_ecfp4_fps(ecfp4_ref_smis)

    return {
        "ik14": excl_ik14,
        "flat_smi": excl_flat,
        "multiring": excl_mr,
        "ecfp4_fps": ecfp4_ref_fps,
        "retained_flat_n": len(retained_flats),
        "retained_flat_sha256": _sorted_keys_sha(retained_flats),
        "spent_dev_extra_flat_n": len(spent_dev_extra_flats),
        "spent_dev_extra_flat_sha256": _sorted_keys_sha(spent_dev_extra_flats),
        "ecfp4_ref_n": len(ecfp4_ref_smis),
        "ecfp4_ref_sha256": _sorted_keys_sha(ecfp4_ref_smis),
        "n_ik14": len(excl_ik14),
        "n_flat_smi": len(excl_flat),
        "n_multiring": len(excl_mr),
        "ik14_sha256": _sorted_keys_sha(excl_ik14),
        "flat_smi_sha256": _sorted_keys_sha(excl_flat),
        "multiring_sha256": _sorted_keys_sha(excl_mr),
    }


# ---------------------------------------------------------------------------
# 2. Accurate rdCIPLabeler Multi-Site Candidate Classifier & Automorphism Check
# ---------------------------------------------------------------------------

def assign_exact_cip(mol: Chem.Mol) -> Tuple[Dict[int, str], Dict[Tuple[int, int], str]]:
    """Assign exact IUPAC/CIP R/S and E/Z labels using RDKit's accurate rdCIPLabeler."""
    m = Chem.Mol(mol)
    rdCIPLabeler.AssignCIPLabels(m)
    chiral_map: Dict[int, str] = {}
    for a in m.GetAtoms():
        if a.HasProp("_CIPCode"):
            code = a.GetProp("_CIPCode")
            if code in ("R", "S"):
                chiral_map[int(a.GetIdx())] = code
    ez_map: Dict[Tuple[int, int], str] = {}
    for b in m.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and b.HasProp("_CIPCode"):
            code = b.GetProp("_CIPCode")
            if code in ("E", "Z"):
                i, j = int(b.GetBeginAtomIdx()), int(b.GetEndAtomIdx())
                ez_map[(min(i, j), max(i, j))] = code
    return chiral_map, ez_map


def _tuple_atoms(t: dict) -> set:
    return set(t["core"]) | {int(t["site1"][0]), int(t["site1"][1]), int(t["site2"][0]), int(t["site2"][1])}


def _tuple_ring_anchors(t: dict) -> set:
    return {int(t["site1"][0]), int(t["site2"][0])}


def _exact_tuple_labels_cip(mol_nh: Chem.Mol, tuples: Sequence[dict]) -> Optional[List[str]]:
    """Exact stereo label ('E'/'Z' via rdCIPLabeler or 'cis'/'trans' via topological ring parity)
    for every stereo-blind tuple in `tuples`.
    """
    _, ez_map = assign_exact_cip(mol_nh)
    out: List[str] = []
    for t in tuples:
        if t["kind"] == "alkene":
            i, j = int(t["core"][0]), int(t["core"][1])
            key = (min(i, j), max(i, j))
            if key not in ez_map:
                return None
            out.append(ez_map[key])
        else:
            cyc = list(t["core"])
            c1, c2 = int(t["site1"][0]), int(t["site2"][0])
            rel = ring_topological_cis_trans(mol_nh, cyc, c1, c2)
            if rel not in ("cis", "trans"):
                return None
            out.append(rel)
    return out


def check_tuple_orbit_nonexchangeable(flat_mol: Chem.Mol, tuples: Sequence[dict]) -> Tuple[bool, int]:
    """Enumerate stereo-blind graph automorphisms of `flat_mol` BEFORE consulting any labels.
    Returns `(non_exchangeable, n_automorphisms)` where `non_exchangeable` is True iff
    NO stereo-blind automorphism maps tuple 0's (core, sites) onto tuple 1's (core, sites)!
    """
    if len(tuples) != 2:
        return False, 0
    # Require distinct cores and zero shared stereochemical attachments!
    if _tuple_atoms(tuples[0]) & _tuple_atoms(tuples[1]):
        return False, 0

    sig0 = (frozenset(tuples[0]["core"]), frozenset({tuple(tuples[0]["site1"]), tuple(tuples[0]["site2"])}))
    sig1 = (frozenset(tuples[1]["core"]), frozenset({tuple(tuples[1]["site1"]), tuple(tuples[1]["site2"])}))
    matches = flat_mol.GetSubstructMatches(flat_mol, uniquify=False, maxMatches=2048)
    if not matches or len(matches) >= 2048:
        return False, len(matches)
    for perm in matches:
        mapped0 = (
            frozenset(perm[i] for i in tuples[0]["core"]),
            frozenset({
                (perm[tuples[0]["site1"][0]], perm[tuples[0]["site1"][1]]),
                (perm[tuples[0]["site2"][0]], perm[tuples[0]["site2"][1]]),
            }),
        )
        if mapped0 == sig1:
            return False, len(matches)
    # Require strictly distinct stereo-blind canonical orbit keys so site 0 vs site 1 is 100% atom-renumbering invariant!
    ranks = list(Chem.CanonicalRankAtoms(flat_mol, breakTies=False))
    if canonical_tuple_sort_key(flat_mol, tuples[0], ranks=ranks) == canonical_tuple_sort_key(flat_mol, tuples[1], ranks=ranks):
        return False, len(matches)
    return True, len(matches)


def classify_multisite_smiles(smi: str) -> Optional[Tuple[str, str, dict]]:
    """Classify a PubChem SMILES into M3D-24 multi-site pools (`RC`, `AC`, `MM_hetero`, `MM_homo`)
    using accurate `rdCIPLabeler` and literal `IsInRing()` checks.
    Returns `(cat, canonical_iso_smi, meta)` or None.
    """
    if "." in smi or "+" in smi or "-]" in smi or len(smi) < 6 or len(smi) > 220:
        return None
    if ("@" not in smi) and ("/" not in smi) and ("\\" not in smi):
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy < 7 or n_heavy > 38:
        return None
    for a in mol.GetAtoms():
        if a.GetAtomicNum() not in ALLOWED_Z:
            return None
        if a.GetFormalCharge() != 0 or a.GetNumRadicalElectrons() != 0 or a.GetIsotope() != 0:
            return None

    # Exact zero-false-negative O(1) structural prefilter BEFORE expensive CIP/core enumeration:
    # every eligible RC/AC/MM_hetero/MM_homo molecule MUST have >=1 acyclic CH=CH OR >=1 disubstituted 5/6-ring!
    has_alk_cand = False
    for b in mol.GetBonds():
        if (not b.IsInRing()) and b.GetBondType() == Chem.BondType.DOUBLE:
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if (
                a1.GetAtomicNum() == 6 and a2.GetAtomicNum() == 6
                and a1.GetDegree() == 2 and a2.GetDegree() == 2
                and a1.GetTotalNumHs() == 1 and a2.GetTotalNumHs() == 1
            ):
                has_alk_cand = True
                break
    if (not has_alk_cand) and (not _has_cohort_b_ring_motif(mol)):
        return None

    # Require ALL potential stereo centers/bonds to be explicitly specified (zero unspecified '?')
    pot = list(Chem.FindPotentialStereo(mol))
    if not pot or any(si.specified != Chem.StereoSpecified.Specified for si in pot):
        return None
    chiral_map, ez_map = assign_exact_cip(mol)
    for si in pot:
        if si.type == Chem.StereoType.Atom_Tetrahedral:
            a = mol.GetAtomWithIdx(int(si.centeredOn))
            if a.GetChiralTag() not in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
                return None
        elif si.type == Chem.StereoType.Bond_Double:
            b = mol.GetBondWithIdx(int(si.centeredOn))
            if b.GetStereo() not in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ):
                return None

    g2 = build_stereo_blind_graph_2d(mol)
    ci = extract_stereo_blind_cores(g2)
    tuples = ci["tuples"]
    n_tot = len(tuples)
    n_alk = int(ci["n_alkene_cores"])
    n_ring = int(ci["n_ring_cores"])
    if n_tot == 0 or n_tot > 2:
        return None

    # Literal acyclic vs ring chiral centers (Astra Sec. 9 & 10 fix!)
    acyc_chiral = sorted(idx for idx in chiral_map if not mol.GetAtomWithIdx(idx).IsInRing())
    ring_chiral = sorted(idx for idx in chiral_map if mol.GetAtomWithIdx(idx).IsInRing())
    all_db_stereo = len(ez_map)
    if all_db_stereo != n_alk:
        return None

    iso_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)

    # 1. Cohort RC: n_ring == 1, n_alk == 0, exactly 1 literal acyclic chiral R/S,
    #    and ALL ring chiral centers lie strictly inside the 1 eligible ring tuple's 2 anchors!
    if n_tot == 1 and n_ring == 1 and n_alk == 0 and len(acyc_chiral) == 1:
        t = tuples[0]
        r_anchors = _tuple_ring_anchors(t)
        if set(ring_chiral).issubset(r_anchors):
            # Verify no other tetrahedral tagged atoms outside ring anchors + the 1 acyclic center
            tet_sig = _chiral_parity_signature(mol)
            if tet_sig is None or not set(tet_sig.keys()).issubset(r_anchors | {acyc_chiral[0]}):
                return None
            lbls = _exact_tuple_labels_cip(mol, tuples)
            if lbls is None:
                return None
            cyc = list(t["core"])
            rlen = len(cyc)
            p1, p2 = cyc.index(int(t["site1"][0])), cyc.index(int(t["site2"][0]))
            rdist = min((p1 - p2) % rlen, (p2 - p1) % rlen)
            is_het = any(mol.GetAtomWithIdx(a).GetAtomicNum() != 6 for a in cyc)
            return (
                "RC",
                iso_smi,
                {
                    "ring_label": lbls[0],
                    "chiral_label": chiral_map[acyc_chiral[0]],
                    "ring_size": int(rlen),
                    "ring_dist": int(rdist),
                    "is_heterocycle": bool(is_het),
                },
            )
        return None

    # 2. Cohort AC: n_alk == 1, n_ring == 0, literal ZERO ring chiral centers (`len(ring_chiral) == 0`),
    #    and exactly 1 literal acyclic chiral R/S!
    if n_tot == 1 and n_alk == 1 and n_ring == 0 and len(acyc_chiral) == 1 and len(ring_chiral) == 0:
        tet_sig = _chiral_parity_signature(mol)
        if tet_sig is None or set(tet_sig.keys()) != {acyc_chiral[0]}:
            return None
        lbls = _exact_tuple_labels_cip(mol, tuples)
        if lbls is None:
            return None
        return (
            "AC",
            iso_smi,
            {
                "alk_label": lbls[0],
                "chiral_label": chiral_map[acyc_chiral[0]],
                "n_rings_total": int(mol.GetRingInfo().NumRings()),
            },
        )

    # 3. Cohort MM_hetero: n_tot == 2 with 1 alkene + 1 disubstituted ring (distinct cores,
    #    allowing fixed spectator chiral centers whose local parity stays identical across the pair;
    #    strict C0 flag logged!)
    if n_tot == 2 and n_alk == 1 and n_ring == 1:
        if _tuple_atoms(tuples[0]) & _tuple_atoms(tuples[1]):
            return None
        t_ring = tuples[0] if tuples[0]["kind"] == "ring" else tuples[1]
        r_anchors = _tuple_ring_anchors(t_ring)
        lbls = _exact_tuple_labels_cip(mol, tuples)
        if lbls is None:
            return None
        ring_idx = 0 if tuples[0]["kind"] == "ring" else 1
        alk_idx = 1 - ring_idx
        extra_chiral = [idx for idx in chiral_map if idx not in r_anchors]
        return (
            "MM_hetero",
            iso_smi,
            {
                "ring_label": lbls[ring_idx],
                "alk_label": lbls[alk_idx],
                "n_extra_chiral": len(extra_chiral),
                "is_strict_c0": len(extra_chiral) == 0,
            },
        )

    # 4. Cohort MM_homo: n_tot == 2, BOTH rings (`A0_R2_*`) OR BOTH alkenes (`A2_R0_*`),
    #    distinct cores, zero shared attachments (allowing fixed spectator chiral centers held identical!)
    if n_tot == 2 and ((n_ring == 2 and n_alk == 0) or (n_alk == 2 and n_ring == 0)):
        if _tuple_atoms(tuples[0]) & _tuple_atoms(tuples[1]):
            return None
        lbls = _exact_tuple_labels_cip(mol, tuples)
        if lbls is None:
            return None
        return (
            "MM_homo",
            iso_smi,
            {
                "homo_kind": "ring2" if n_ring == 2 else "alkene2",
                "n_acyc_chiral": len(acyc_chiral),
            },
        )

    return None


def _scan_multisite_chunk(
    pair_chunk: Sequence[Tuple[str, Optional[str]]],
) -> List[Tuple[str, str, dict, str, str, str, str, str]]:
    out = []
    for smi, inc in pair_chunk:
        if not isinstance(smi, str):
            continue
        cls = classify_multisite_smiles(smi)
        if cls is None:
            continue
        cat, iso_smi, meta = cls
        mol = Chem.MolFromSmiles(iso_smi)
        if mol is None:
            continue
        flat = _strip_stereo(mol)
        flat_smi = Chem.MolToSmiles(flat, isomericSmiles=False, canonical=True)
        try:
            ik14_rd = Chem.MolToInchiKey(flat)[:14]
        except Exception:
            continue
        std_ik14 = _standardize_parent_ik14(flat)
        ik14_inc = ""
        if isinstance(inc, str) and inc.startswith("InChI="):
            try:
                ik = Chem.InchiToInchiKey(inc)
                if ik and len(ik) >= 14:
                    ik14_inc = ik[:14]
            except Exception:
                pass
        mr = _multiring_murcko(flat)
        out.append((cat, iso_smi, meta, flat_smi, ik14_rd, std_ik14, ik14_inc, mr))
    return out


# ---------------------------------------------------------------------------
# 3. Single-Site Flip Matching (Exact Fixed Spectator Local Parity!)
# ---------------------------------------------------------------------------

def _match_rc_pairs(isos: Sequence[str], flat_smi: str) -> Dict[str, dict]:
    """From all co-occurring stereoisomers of one RC connectivity group, extract clean
    single-site flips with ALL other local tetrahedral parities held fixed:
      - 'ring_flip':   dR=1, dC=0 (free acyclic center stays IDENTICAL R or S!)
      - 'chiral_flip': dR=0, dC=1 (ring stays IDENTICAL cis or trans AND ring tetrahedral parities IDENTICAL!)
    """
    isos_s = sorted(set(isos))
    if len(isos_s) < 2:
        return {}
    ref = isos_s[0]
    m0 = Chem.MolFromSmiles(ref)
    if m0 is None:
        return {}
    g2 = build_stereo_blind_graph_2d(m0)
    ci = extract_stereo_blind_cores(g2)
    tuples = ci["tuples"]
    if len(tuples) != 1 or tuples[0]["kind"] != "ring":
        return {}
    ring_core = _tuple_ring_anchors(tuples[0])

    recs = []
    for iso in isos_s:
        al = align_partner_mols(ref, iso)
        if al is None:
            continue
        _, m = al
        lbls = _exact_tuple_labels_cip(m, tuples)
        if lbls is None:
            continue
        ch_map, _ = assign_exact_cip(m)
        acyc = sorted(idx for idx in ch_map if not m.GetAtomWithIdx(idx).IsInRing())
        if len(acyc) != 1:
            continue
        sig = _chiral_parity_signature(m)
        if sig is None or acyc[0] not in sig:
            continue
        ring_sig = tuple(sorted((k, v) for k, v in sig.items() if k in ring_core))
        recs.append({
            "iso": iso,
            "ring_lbl": lbls[0],
            "chiral_lbl": ch_map[acyc[0]],
            "acyc_parity": int(sig[acyc[0]]),
            "ring_sig": ring_sig,
        })

    out: Dict[str, dict] = {}
    # Ring flip: ring_lbl differs (trans vs cis), chiral_lbl & acyc_parity IDENTICAL!
    r_cands = []
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            a, b = recs[i], recs[j]
            if a["ring_lbl"] != b["ring_lbl"] and a["chiral_lbl"] == b["chiral_lbl"] and a["acyc_parity"] == b["acyc_parity"]:
                pos, neg = (a, b) if a["ring_lbl"] == "trans" else (b, a)
                r_cands.append((_sha256_str(f"M3D-24/RC/rf|{flat_smi}|{pos['iso']}|{neg['iso']}"), pos, neg))
    if r_cands:
        r_cands.sort(key=lambda x: x[0])
        _, pos, neg = r_cands[0]
        out["ring_flip"] = {
            "pos_smi": pos["iso"],
            "neg_smi": neg["iso"],
            "pos_y_ring": 1,
            "neg_y_ring": -1,
            "pos_y_chiral": 1 if pos["chiral_lbl"] == "R" else -1,
            "neg_y_chiral": 1 if neg["chiral_lbl"] == "R" else -1,
            "spectator_label": pos["chiral_lbl"],
        }

    # Chiral flip: chiral_lbl & acyc_parity differ (R vs S), ring_lbl & ring_sig IDENTICAL!
    c_cands = []
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            a, b = recs[i], recs[j]
            if a["chiral_lbl"] != b["chiral_lbl"] and a["ring_lbl"] == b["ring_lbl"] and a["ring_sig"] == b["ring_sig"]:
                pos, neg = (a, b) if a["chiral_lbl"] == "R" else (b, a)
                c_cands.append((_sha256_str(f"M3D-24/RC/cf|{flat_smi}|{pos['iso']}|{neg['iso']}"), pos, neg))
    if c_cands:
        c_cands.sort(key=lambda x: x[0])
        _, pos, neg = c_cands[0]
        out["chiral_flip"] = {
            "pos_smi": pos["iso"],
            "neg_smi": neg["iso"],
            "pos_y_ring": 1 if pos["ring_lbl"] == "trans" else -1,
            "neg_y_ring": 1 if neg["ring_lbl"] == "trans" else -1,
            "pos_y_chiral": 1,
            "neg_y_chiral": -1,
            "spectator_label": pos["ring_lbl"],
        }
    return out


def _match_ac_pairs(isos: Sequence[str], flat_smi: str) -> Dict[str, dict]:
    """Clean single-site flips for AC (1 acyclic alkene E/Z + 1 free acyclic chiral R/S)."""
    isos_s = sorted(set(isos))
    if len(isos_s) < 2:
        return {}
    ref = isos_s[0]
    m0 = Chem.MolFromSmiles(ref)
    if m0 is None:
        return {}
    g2 = build_stereo_blind_graph_2d(m0)
    ci = extract_stereo_blind_cores(g2)
    tuples = ci["tuples"]
    if len(tuples) != 1 or tuples[0]["kind"] != "alkene":
        return {}

    recs = []
    for iso in isos_s:
        al = align_partner_mols(ref, iso)
        if al is None:
            continue
        _, m = al
        lbls = _exact_tuple_labels_cip(m, tuples)
        if lbls is None:
            continue
        ch_map, _ = assign_exact_cip(m)
        acyc = sorted(idx for idx in ch_map if not m.GetAtomWithIdx(idx).IsInRing())
        if len(acyc) != 1:
            continue
        sig = _chiral_parity_signature(m)
        if sig is None or acyc[0] not in sig:
            continue
        recs.append({
            "iso": iso,
            "alk_lbl": lbls[0],
            "chiral_lbl": ch_map[acyc[0]],
            "acyc_parity": int(sig[acyc[0]]),
        })

    out: Dict[str, dict] = {}
    a_cands = []
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            a, b = recs[i], recs[j]
            if a["alk_lbl"] != b["alk_lbl"] and a["chiral_lbl"] == b["chiral_lbl"] and a["acyc_parity"] == b["acyc_parity"]:
                pos, neg = (a, b) if a["alk_lbl"] == "E" else (b, a)
                a_cands.append((_sha256_str(f"M3D-24/AC/af|{flat_smi}|{pos['iso']}|{neg['iso']}"), pos, neg))
    if a_cands:
        a_cands.sort(key=lambda x: x[0])
        _, pos, neg = a_cands[0]
        out["alk_flip"] = {
            "pos_smi": pos["iso"],
            "neg_smi": neg["iso"],
            "pos_y_alk": 1,
            "neg_y_alk": -1,
            "pos_y_chiral": 1 if pos["chiral_lbl"] == "R" else -1,
            "neg_y_chiral": 1 if neg["chiral_lbl"] == "R" else -1,
            "spectator_label": pos["chiral_lbl"],
        }

    c_cands = []
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            a, b = recs[i], recs[j]
            if a["chiral_lbl"] != b["chiral_lbl"] and a["alk_lbl"] == b["alk_lbl"]:
                pos, neg = (a, b) if a["chiral_lbl"] == "R" else (b, a)
                c_cands.append((_sha256_str(f"M3D-24/AC/cf|{flat_smi}|{pos['iso']}|{neg['iso']}"), pos, neg))
    if c_cands:
        c_cands.sort(key=lambda x: x[0])
        _, pos, neg = c_cands[0]
        out["chiral_flip"] = {
            "pos_smi": pos["iso"],
            "neg_smi": neg["iso"],
            "pos_y_alk": 1 if pos["alk_lbl"] == "E" else -1,
            "neg_y_alk": 1 if neg["alk_lbl"] == "E" else -1,
            "pos_y_chiral": 1,
            "neg_y_chiral": -1,
            "spectator_label": pos["alk_lbl"],
        }
    return out


def _match_mm_hetero_pairs(isos: Sequence[str], flat_smi: str) -> Dict[str, dict]:
    """Single-site flips on MM_hetero (1 alkene + 1 ring, fixed acyclic chiral spectators)."""
    isos_s = sorted(set(isos))
    if len(isos_s) < 2:
        return {}
    ref = isos_s[0]
    m0 = Chem.MolFromSmiles(ref)
    if m0 is None:
        return {}
    g2 = build_stereo_blind_graph_2d(m0)
    ci = extract_stereo_blind_cores(g2)
    tuples = ci["tuples"]
    if len(tuples) != 2 or ci["n_alkene_cores"] != 1 or ci["n_ring_cores"] != 1:
        return {}
    r_idx = 0 if tuples[0]["kind"] == "ring" else 1
    a_idx = 1 - r_idx
    ring_core = _tuple_ring_anchors(tuples[r_idx])

    recs = []
    for iso in isos_s:
        al = align_partner_mols(ref, iso)
        if al is None:
            continue
        _, m = al
        lbls = _exact_tuple_labels_cip(m, tuples)
        if lbls is None:
            continue
        sig = _chiral_parity_signature(m)
        if sig is None:
            continue
        acyc_sig = tuple(sorted((k, v) for k, v in sig.items() if k not in ring_core))
        ring_sig = tuple(sorted((k, v) for k, v in sig.items() if k in ring_core))
        recs.append({
            "iso": iso,
            "ring_lbl": lbls[r_idx],
            "alk_lbl": lbls[a_idx],
            "acyc_sig": acyc_sig,
            "ring_sig": ring_sig,
            "is_strict_c0": len(acyc_sig) == 0,
        })

    out: Dict[str, dict] = {}
    rf = []
    af = []
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            x, y = recs[i], recs[j]
            if x["acyc_sig"] != y["acyc_sig"]:
                continue
            if x["ring_lbl"] != y["ring_lbl"] and x["alk_lbl"] == y["alk_lbl"]:
                pos, neg = (x, y) if x["ring_lbl"] == "trans" else (y, x)
                rf.append((_sha256_str(f"M3D-24/MMh/rf|{flat_smi}|{pos['iso']}|{neg['iso']}"), pos, neg))
            elif x["alk_lbl"] != y["alk_lbl"] and x["ring_lbl"] == y["ring_lbl"] and x["ring_sig"] == y["ring_sig"]:
                pos, neg = (x, y) if x["alk_lbl"] == "E" else (y, x)
                af.append((_sha256_str(f"M3D-24/MMh/af|{flat_smi}|{pos['iso']}|{neg['iso']}"), pos, neg))
    if rf:
        rf.sort(key=lambda z: z[0])
        _, pos, neg = rf[0]
        out["ring_flip"] = {
            "pos_smi": pos["iso"],
            "neg_smi": neg["iso"],
            "pos_y_ring": 1,
            "neg_y_ring": -1,
            "pos_y_alk": 1 if pos["alk_lbl"] == "E" else -1,
            "neg_y_alk": 1 if neg["alk_lbl"] == "E" else -1,
            "is_strict_c0": bool(pos["is_strict_c0"]),
            "active_site": "ring",
        }
    if af:
        af.sort(key=lambda z: z[0])
        _, pos, neg = af[0]
        out["alk_flip"] = {
            "pos_smi": pos["iso"],
            "neg_smi": neg["iso"],
            "pos_y_ring": 1 if pos["ring_lbl"] == "trans" else -1,
            "neg_y_ring": 1 if neg["ring_lbl"] == "trans" else -1,
            "pos_y_alk": 1,
            "neg_y_alk": -1,
            "is_strict_c0": bool(pos["is_strict_c0"]),
            "active_site": "alkene",
        }
    return out


def _match_mm_homo_pair(isos: Sequence[str], flat_smi: str) -> Tuple[Optional[dict], str]:
    """Automorphism-safe single-site flip matching on MM_homo (2 rings OR 2 alkenes).
    Returns `(payload_or_None, status)` where status is 'ok', 'exchangeable_orbit', or 'no_single_flip'.
    """
    isos_s = sorted(set(isos))
    if len(isos_s) < 2:
        return None, "lt2"
    ref = isos_s[0]
    m0 = Chem.MolFromSmiles(ref)
    if m0 is None:
        return None, "bad_mol"
    flat_mol = _strip_stereo(m0)
    g2 = build_stereo_blind_graph_2d(m0)
    ci = canonicalize_core_tuples(m0, extract_stereo_blind_cores(g2))
    tuples = ci["tuples"]
    if len(tuples) != 2:
        return None, "bad_tuples"

    # Automorphism orbit check STRICTLY BEFORE consulting labels (Astra Sec. 8!)
    non_exch, n_aut = check_tuple_orbit_nonexchangeable(flat_mol, tuples)
    if not non_exch:
        return None, "exchangeable_orbit"

    homo_kind = "ring2" if tuples[0]["kind"] == "ring" else "alkene2"
    c0_atoms = _tuple_ring_anchors(tuples[0])
    c1_atoms = _tuple_ring_anchors(tuples[1])
    recs = []
    for iso in isos_s:
        al = align_partner_mols(ref, iso)
        if al is None:
            continue
        _, m = al
        lbls = _exact_tuple_labels_cip(m, tuples)
        if lbls is None:
            continue
        sig = _chiral_parity_signature(m)
        if sig is None:
            continue
        other_sig = tuple(sorted((k, v) for k, v in sig.items() if k not in c0_atoms and k not in c1_atoms))
        s0_sig = tuple(sorted((k, v) for k, v in sig.items() if k in c0_atoms))
        s1_sig = tuple(sorted((k, v) for k, v in sig.items() if k in c1_atoms))
        recs.append({
            "iso": iso,
            "lbls": lbls,
            "other_sig": other_sig,
            "s0_sig": s0_sig,
            "s1_sig": s1_sig,
        })

    cands = []
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            a, b = recs[i], recs[j]
            if a["other_sig"] != b["other_sig"]:
                continue
            d0 = a["lbls"][0] != b["lbls"][0]
            d1 = a["lbls"][1] != b["lbls"][1]
            if d0 and (not d1):
                if homo_kind == "ring2" and a["s1_sig"] != b["s1_sig"]:
                    continue
                t_star = 0
            elif d1 and (not d0):
                if homo_kind == "ring2" and a["s0_sig"] != b["s0_sig"]:
                    continue
                t_star = 1
            else:
                continue
            pos, neg = (a, b) if a["lbls"][t_star] in ("trans", "E") else (b, a)
            cands.append((_sha256_str(f"M3D-24/MMho|{flat_smi}|{pos['iso']}|{neg['iso']}"), pos, neg, t_star))

    if not cands:
        return None, "no_single_flip"
    cands.sort(key=lambda z: z[0])
    _, pos, neg, t_star = cands[0]

    # Randomize partner order (M_1, M_2) STRICTLY independent of labels!
    swap = (int(_sha256_str(f"M3D-24/MMho/order|{flat_smi}")[:8], 16) % 2) == 1
    m1_rec, m2_rec = (neg, pos) if swap else (pos, neg)
    y1 = -1 if swap else 1
    y2 = 1 if swap else -1
    spec_idx = 1 - t_star
    y_spec = 1 if m1_rec["lbls"][spec_idx] in ("trans", "E") else -1
    return (
        {
            "m1_smi": m1_rec["iso"],
            "m2_smi": m2_rec["iso"],
            "y1_active": y1,
            "y2_active": y2,
            "y_spectator": y_spec,
            "target_tuple_idx": int(t_star),
            "homo_kind": homo_kind,
            "n_automorphisms": int(n_aut),
        },
        "ok",
    )


# ---------------------------------------------------------------------------
# 4. Cremer-Pople-Free Conformer Generation + Exact Reflection Parity
# ---------------------------------------------------------------------------

def _validate_multisite_conformer(
    mol_h: Chem.Mol,
    conf_id: int,
    expected_tuples: Sequence[dict],
    expected_tuple_lbls: Sequence[str],
    expected_chiral_sig: Dict[int, int],
) -> bool:
    """Post-MMFF94 3D stereochemistry verification from coordinates alone (ZERO Cremer-Pople rule!)."""
    m_chk = _strip_stereo(mol_h)
    try:
        Chem.AssignStereochemistryFrom3D(m_chk, confId=int(conf_id), replaceExistingTags=True)
    except Exception:
        return False
    m_nh = Chem.RemoveHs(m_chk)
    lbls = _exact_tuple_labels_cip(m_nh, expected_tuples)
    if lbls is None or list(lbls) != list(expected_tuple_lbls):
        return False
    sig = _chiral_parity_signature(m_nh)
    if sig is None or sig != expected_chiral_sig:
        return False
    return True


def embed_and_extract_multisite(
    mol_nh: Chem.Mol,
    flat_smi: str,
    seed_ns: str = "M3D-24/conf/v1",
    with_reflection: bool = False,
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Dict[str, np.ndarray]], str]:
    """Generate K=4 converged MMFF94 conformers (zero Cremer-Pople rejection), extract
    all stereo-blind features on X, and optionally compute exact mirror-reflected JX features
    with <= 1e-12 even-invariance & odd-antisymmetry audit!
    """
    g2 = build_stereo_blind_graph_2d(mol_nh)
    ci = canonicalize_core_tuples(mol_nh, extract_stereo_blind_cores(g2))
    tuples = ci["tuples"]
    exp_lbls = _exact_tuple_labels_cip(mol_nh, tuples)
    exp_sig = _chiral_parity_signature(mol_nh)
    if exp_lbls is None or exp_sig is None:
        return None, None, "bad_expected_stereo"

    mol_h = Chem.AddHs(Chem.Mol(mol_nh))
    accepted_mols: List[Chem.Mol] = []
    for k in range(K_CONF):
        ok_k = False
        for att in range(MAX_EMBED_ATTEMPTS):
            seed = _seed_u31(f"{seed_ns}|{flat_smi}|k{k}|a{att}")
            m_try = Chem.Mol(mol_h)
            params = AllChem.ETKDGv3()
            params.randomSeed = seed
            params.useRandomCoords = att >= 4
            cid = AllChem.EmbedMolecule(m_try, params)
            if cid < 0:
                continue
            try:
                rc = AllChem.MMFFOptimizeMolecule(m_try, confId=cid, maxIters=MMFF_MAX_ITERS)
            except Exception:
                continue
            if rc != 0:
                continue
            if not _validate_multisite_conformer(m_try, cid, tuples, exp_lbls, exp_sig):
                continue
            accepted_mols.append(m_try)
            ok_k = True
            break
        if not ok_k:
            return None, None, f"embed_fail_k{k}"

    mol_out = Chem.Mol(accepted_mols[0])
    for m_k in accepted_mols[1:]:
        mol_out.AddConformer(m_k.GetConformer(0), assignId=True)
    conf_ids = [c.GetId() for c in mol_out.GetConformers()]
    require(len(conf_ids) == K_CONF, "Bad conf_ids count")

    feats_x = extract_multisite_molecule_features(mol_out, conf_ids, core_info=ci)
    for k_arr, arr in feats_x.items():
        if not np.all(np.isfinite(arr)):
            return None, None, f"nonfinite_{k_arr}"

    feats_jx = None
    if with_reflection:
        m_ref = _reflect_mol_x(mol_out, conf_ids)
        feats_jx = extract_multisite_molecule_features(m_ref, conf_ids, core_info=ci)
        for ch_e in ("NB_Ring", "NB_Alkene", "NB_Pooled", "Global_Spec3D", "Metric_3D2D"):
            if float(np.max(np.abs(feats_x[ch_e] - feats_jx[ch_e]))) > 1e-12:
                return None, None, f"mirror_even_fail_{ch_e}"
        for ch_o in ("Chiral_Acyclic", "Chiral_Ring", "Chiral_All"):
            if float(np.max(np.abs(feats_x[ch_o] + feats_jx[ch_o]))) > 1e-12:
                return None, None, f"mirror_odd_fail_{ch_o}"
    return feats_x, feats_jx, "ok"


def _worker_anchor_ms(task: Tuple[str, str, bool]) -> Tuple[str, str, Optional[Dict[str, np.ndarray]]]:
    flat_smi, iso_smi, with_refl = task
    mol = Chem.MolFromSmiles(iso_smi)
    if mol is None:
        return flat_smi, "bad_smiles", None
    fx, _, st = embed_and_extract_multisite(mol, flat_smi, seed_ns="M3D-24/anc/v1", with_reflection=with_refl)
    return flat_smi, st, fx


def _worker_pair_ms(task: Tuple[str, str, str, str, bool]) -> Tuple[str, str, Optional[dict]]:
    flat_smi, smi1, smi2, seed_ns, with_refl = task
    al = align_partner_mols(smi1, smi2)
    if al is None:
        return flat_smi, "align_fail", None
    m1, m2 = al
    fx1, fj1, st1 = embed_and_extract_multisite(m1, flat_smi, seed_ns=seed_ns, with_reflection=with_refl)
    if fx1 is None:
        return flat_smi, f"m1_{st1}", None
    fx2, fj2, st2 = embed_and_extract_multisite(m2, flat_smi, seed_ns=seed_ns, with_reflection=with_refl)
    if fx2 is None:
        return flat_smi, f"m2_{st2}", None
    return flat_smi, "ok", {"m1": fx1, "m2": fx2, "m1_ref": fj1, "m2_ref": fj2}


# ---------------------------------------------------------------------------
# 5. Full 39-Shard Outcome-Blind Mining & Cohort Builder
# ---------------------------------------------------------------------------

def mine_shards_m3d24(
    sources: dict,
    excl: Dict[str, object],
    max_shards: Optional[int] = None,
    workers: int = 8,
) -> Dict[str, object]:
    """Scan all 39 3D-untouched shards (shard_004..042) with SHA-256 verification and
    pre-stopping full exclusion enforcement (exact ik14/std_ik14/flat_smi, dev+prior multiring
    scaffolds, AND stereo-blind ECFP4 < 0.40 against all 26,349 prior/spent molecules).
    """
    repo_id = sources["dataset"]
    revision = sources["revision"]
    shard_items = sorted(sources["evaluation_shards_3d_untouched"].items())
    if max_shards is not None:
        shard_items = shard_items[:max_shards]

    excl_flat = excl["flat_smi"]
    excl_ik14 = excl["ik14"]
    excl_mr = excl["multiring"]
    excl_fps = excl["ecfp4_fps"]
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    ecfp_cache: Dict[str, bool] = {}

    pools: Dict[str, Dict[str, dict]] = {
        "RC": {},
        "AC": {},
        "MM_hetero": {},
        "MM_homo": {},
    }
    scanned_shards: List[dict] = []
    total_rows = 0
    excl_hits = Counter()

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sname, exp_sha in shard_items:
            lp = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=f"data/{sname}",
                    repo_type="dataset",
                    revision=revision,
                )
            )
            act_sha = digest(lp)
            require(act_sha == exp_sha, f"Shard SHA mismatch for {sname}: {act_sha} != {exp_sha}")
            tbl = pq.read_table(lp, columns=["SMILES", "inchi"])
            smis = tbl.column("SMILES").to_pylist()
            inchis = tbl.column("inchi").to_pylist()
            n_rows = len(smis)
            total_rows += n_rows
            ch_sz = max(5000, (n_rows + workers * 4 - 1) // (workers * 4))
            chunks = [list(zip(smis[i : i + ch_sz], inchis[i : i + ch_sz])) for i in range(0, n_rows, ch_sz)]
            for chunk_res in ex.map(_scan_multisite_chunk, chunks):
                for cat, iso_smi, meta, flat_smi, ik14_rd, std_ik14, ik14_inc, mr in chunk_res:
                    if flat_smi in excl_flat:
                        excl_hits["flat_smi"] += 1
                        continue
                    if ik14_rd in excl_ik14 or (ik14_inc and ik14_inc in excl_ik14):
                        excl_hits["ik14"] += 1
                        continue
                    if std_ik14 and std_ik14 in excl_ik14:
                        excl_hits["std_ik14"] += 1
                        continue
                    if mr and mr in excl_mr:
                        excl_hits["multiring"] += 1
                        continue
                    ok_e = ecfp_cache.get(flat_smi)
                    if ok_e is None:
                        ok_e = bool(max_ecfp4_against_ref(flat_smi, excl_fps, fp_gen) < 0.40)
                        ecfp_cache[flat_smi] = ok_e
                    if not ok_e:
                        excl_hits["historical_ecfp4_ge_040"] += 1
                        continue
                    pool = pools[cat]
                    rec = pool.get(flat_smi)
                    if rec is None:
                        rec = {
                            "isos": set(),
                            "meta": meta,
                            "ik14": ik14_rd,
                            "std_ik14": std_ik14,
                            "mr": mr,
                        }
                        pool[flat_smi] = rec
                    rec["isos"].add(iso_smi)

            n_rc_m = sum(1 for r in pools["RC"].values() if len(r["isos"]) >= 2)
            n_ac_m = sum(1 for r in pools["AC"].values() if len(r["isos"]) >= 2)
            n_mh_m = sum(1 for r in pools["MM_hetero"].values() if len(r["isos"]) >= 2)
            n_mo_m = sum(1 for r in pools["MM_homo"].values() if len(r["isos"]) >= 2)
            scanned_shards.append({
                "shard": sname,
                "sha256": act_sha,
                "n_rows": n_rows,
                "cum_RC_multi": n_rc_m,
                "cum_AC_multi": n_ac_m,
                "cum_MM_hetero_multi": n_mh_m,
                "cum_MM_homo_multi": n_mo_m,
            })
            print(
                f"[m3d24-scan] {sname}: RC_m={n_rc_m} (tot={len(pools['RC'])}), "
                f"AC_m={n_ac_m} (tot={len(pools['AC'])}), "
                f"MMh_m={n_mh_m}, MMho_m={n_mo_m}, ecfp_rej={excl_hits['historical_ecfp4_ge_040']}",
                flush=True,
            )

    return {
        "pools": pools,
        "scanned_shards": scanned_shards,
        "total_rows_scanned": total_rows,
        "excluded_hits": dict(excl_hits),
    }


def _stack_feats(feat_list: List[Dict[str, np.ndarray]], prefix: str) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    if not feat_list:
        return out
    keys = sorted(k for k in feat_list[0].keys() if not k.startswith("_"))
    for k in keys:
        arr = np.stack([f[k] for f in feat_list], axis=0)
        out[f"{prefix}__{k}"] = arr.astype(np.uint8) if k in ("Blind_2D_ap", "Blind_2D_tt") else arr.astype(np.float64)
    return out


def build_cohorts_m3d24(
    workers: int = 8,
    max_shards: Optional[int] = None,
    woven_archive: Optional[Path] = None,
) -> Dict[str, object]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, sources = verify_multisite_inputs()
    print("[1/5] Verified Commit-1 multisite_inputs.sha256 (15/15) & multisite_sources.json.", flush=True)

    excl = build_multisite_exclusion_universe(sources, workers=workers, woven_archive=woven_archive)
    print(
        f"[2/5] Built M3D-24 exclusion universe: ik14={excl['n_ik14']}, mr={excl['n_multiring']}, "
        f"ecfp4_ref={excl['ecfp4_ref_n']} (24,280 retained + 2,069 spent-dev).",
        flush=True,
    )

    mined = mine_shards_m3d24(sources, excl, max_shards=max_shards, workers=workers)
    pools = mined["pools"]
    print(f"[3/5] Scanned {len(mined['scanned_shards'])} 3D-untouched shards ({mined['total_rows_scanned']} rows).", flush=True)

    # Match single-site flips across all 4 pools!
    node_map: Dict[str, dict] = {}
    mm_homo_orbit_stats = Counter()

    def _reg(fs: str, raw: dict, role: str, payload: dict) -> None:
        if fs not in node_map:
            node_map[fs] = {
                "flat_smi": fs,
                "ik14": raw["ik14"],
                "std_ik14": raw["std_ik14"],
                "mr": raw["mr"],
                "roles": {},
            }
        node_map[fs]["roles"][role] = payload

    # RC pairs & anchors
    for fs in sorted(pools["RC"].keys()):
        raw = pools["RC"][fs]
        if len(raw["isos"]) >= 2:
            matched = _match_rc_pairs(list(raw["isos"]), fs)
            if "ring_flip" in matched:
                _reg(fs, raw, "RC_ring_flip", matched["ring_flip"])
            if "chiral_flip" in matched:
                _reg(fs, raw, "RC_chiral_flip", matched["chiral_flip"])
        else:
            iso = _pick_canonical_iso(raw["isos"], "M3D-24/RC/anc")
            _reg(fs, raw, "RC_anchor", {"iso_smi": iso, **raw["meta"]})

    # AC pairs & anchors
    for fs in sorted(pools["AC"].keys()):
        raw = pools["AC"][fs]
        if len(raw["isos"]) >= 2:
            matched = _match_ac_pairs(list(raw["isos"]), fs)
            if "alk_flip" in matched:
                _reg(fs, raw, "AC_alk_flip", matched["alk_flip"])
            if "chiral_flip" in matched:
                _reg(fs, raw, "AC_chiral_flip", matched["chiral_flip"])
        else:
            iso = _pick_canonical_iso(raw["isos"], "M3D-24/AC/anc")
            _reg(fs, raw, "AC_anchor", {"iso_smi": iso, **raw["meta"]})

    # MM_hetero pairs
    for fs in sorted(pools["MM_hetero"].keys()):
        raw = pools["MM_hetero"][fs]
        if len(raw["isos"]) >= 2:
            matched = _match_mm_hetero_pairs(list(raw["isos"]), fs)
            if "ring_flip" in matched:
                _reg(fs, raw, "MM_hetero_ring", matched["ring_flip"])
            if "alk_flip" in matched:
                _reg(fs, raw, "MM_hetero_alk", matched["alk_flip"])

    # MM_homo automorphism-safe pairs
    for fs in sorted(pools["MM_homo"].keys()):
        raw = pools["MM_homo"][fs]
        if len(raw["isos"]) >= 2:
            matched, st = _match_mm_homo_pair(list(raw["isos"]), fs)
            mm_homo_orbit_stats[st] += 1
            if matched is not None:
                _reg(fs, raw, "MM_homo", matched)

    # Pre-compile ECFP4 fingerprints for all registered candidate nodes to enforce fast greedy cross-split disjointness
    all_nodes = [node_map[k] for k in sorted(node_map.keys())]
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    for n in all_nodes:
        m = Chem.MolFromSmiles(n["flat_smi"])
        n["_fp"] = fp_gen.GetFingerprint(m)

    role_counts = Counter(role for n in all_nodes for role in n["roles"])
    print(
        f"[4/5] Matched candidates: {dict(sorted(role_counts.items()))}; MM_homo orbit stats={dict(mm_homo_orbit_stats)}",
        flush=True,
    )

    from rdkit import DataStructs

    def _is_disjoint_from(cand: dict, forbidden: Sequence[dict], forb_ik: set, forb_mr: set, forb_fps: list) -> bool:
        if cand["ik14"] in forb_ik or (cand["std_ik14"] and cand["std_ik14"] in forb_ik):
            return False
        if cand["mr"] and cand["mr"] in forb_mr:
            return False
        if forb_fps:
            sims = DataStructs.BulkTanimotoSimilarity(cand["_fp"], forb_fps)
            if sims and max(sims) >= 0.40:
                return False
        return True

    def _filter_disjoint(cands: Sequence[dict], forbidden: Sequence[dict]) -> List[dict]:
        forb_ik = {r["ik14"] for r in forbidden} | {r["std_ik14"] for r in forbidden if r["std_ik14"]}
        forb_mr = {r["mr"] for r in forbidden if r["mr"]}
        forb_fps = [r["_fp"] for r in forbidden]
        return [c for c in cands if _is_disjoint_from(c, forbidden, forb_ik, forb_mr, forb_fps)]

    attrition: Dict[str, Counter] = defaultdict(Counter)

    def _select_pairs(
        cands: Sequence[dict],
        role: str,
        target_n: int,
        seed_ns: str,
        with_refl: bool,
        smi_keys: Tuple[str, str] = ("pos_smi", "neg_smi"),
        self_disjoint: bool = True,
    ) -> Tuple[List[dict], List[dict]]:
        # Greedily select structurally mutually-disjoint candidates if self_disjoint=True
        chosen_recs: List[dict] = []
        chosen_feats: List[dict] = []
        used_ik: set = set()
        used_mr: set = set()
        used_fps: list = []

        # Batch conformer embedding cleanly across workers
        ordered = list(cands)
        cursor = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            while len(chosen_recs) < target_n and cursor < len(ordered):
                need = target_n - len(chosen_recs)
                batch_nodes: List[dict] = []
                # Gather candidate batch checking self-disjointness only among accepted so far
                while cursor < len(ordered) and len(batch_nodes) < max(need * 2, workers * 4):
                    nd = ordered[cursor]
                    cursor += 1
                    if self_disjoint and not _is_disjoint_from(nd, chosen_recs, used_ik, used_mr, used_fps):
                        continue
                    batch_nodes.append(nd)
                if not batch_nodes:
                    break
                tasks = [
                    (nd["flat_smi"], nd["roles"][role][smi_keys[0]], nd["roles"][role][smi_keys[1]], seed_ns, with_refl)
                    for nd in batch_nodes
                ]
                by_fs = {nd["flat_smi"]: nd for nd in batch_nodes}
                for fs, st, fdict in ex.map(_worker_pair_ms, tasks):
                    attrition[role][st] += 1
                    if st != "ok" or fdict is None:
                        continue
                    nd = by_fs[fs]
                    if self_disjoint and not _is_disjoint_from(nd, chosen_recs, used_ik, used_mr, used_fps):
                        continue
                    chosen_recs.append(nd)
                    chosen_feats.append(fdict)
                    used_ik.add(nd["ik14"])
                    if nd["std_ik14"]:
                        used_ik.add(nd["std_ik14"])
                    if nd["mr"]:
                        used_mr.add(nd["mr"])
                    used_fps.append(nd["_fp"])
                    if len(chosen_recs) >= target_n:
                        break
        return chosen_recs, chosen_feats

    def _select_anchors(cands: Sequence[dict], role: str, target_n: int) -> Tuple[List[dict], List[Dict[str, np.ndarray]]]:
        chosen_recs: List[dict] = []
        chosen_feats: List[Dict[str, np.ndarray]] = []
        ordered = list(cands)
        cursor = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            while len(chosen_recs) < target_n and cursor < len(ordered):
                need = target_n - len(chosen_recs)
                batch = ordered[cursor : cursor + max(need * 2, workers * 4)]
                cursor += len(batch)
                tasks = [(nd["flat_smi"], nd["roles"][role]["iso_smi"], False) for nd in batch]
                by_fs = {nd["flat_smi"]: nd for nd in batch}
                for fs, st, fx in ex.map(_worker_anchor_ms, tasks):
                    attrition[role][st] += 1
                    if st != "ok" or fx is None:
                        continue
                    chosen_recs.append(by_fs[fs])
                    chosen_feats.append(fx)
                    if len(chosen_recs) >= target_n:
                        break
        return chosen_recs, chosen_feats

    print("[5/5] Selecting mutually disjoint balanced multi-site cohorts & embedding K=4 MMFF94 conformers...", flush=True)
    selected_so_far: List[dict] = []

    # 1. Cohort RC: balanced RC_cal_joint (30 R + 30 S ring_flips; 30 trans + 30 cis chiral_flips),
    #    RC_test_chiral (allocated before RC_test_ring, prioritizing chiral-only nodes!),
    #    RC_test_ring (200, prioritizing ring-only nodes!), RC_anchor (512)
    rc_rf_all = [n for n in all_nodes if "RC_ring_flip" in n["roles"]]
    rc_rf_all.sort(key=lambda n: (1 if "RC_chiral_flip" in n["roles"] else 0, _sha256_str(f"M3D-24/RC/rf_ord|{n['flat_smi']}")))
    rc_rf_R = [n for n in rc_rf_all if n["roles"]["RC_ring_flip"]["spectator_label"] == "R"]
    rc_rf_S = [n for n in rc_rf_all if n["roles"]["RC_ring_flip"]["spectator_label"] == "S"]

    rc_cal_rf_R, rc_cal_rf_R_f = _select_pairs(rc_rf_R, "RC_ring_flip", TARGET_RC_CAL_RING // 2, "M3D-24/RC/v1", True)
    selected_so_far.extend(rc_cal_rf_R)
    rc_cal_rf_S, rc_cal_rf_S_f = _select_pairs(
        _filter_disjoint(rc_rf_S, selected_so_far), "RC_ring_flip", TARGET_RC_CAL_RING // 2, "M3D-24/RC/v1", True
    )
    selected_so_far.extend(rc_cal_rf_S)

    rc_cf_all = [n for n in all_nodes if "RC_chiral_flip" in n["roles"]]
    rc_cf_all.sort(key=lambda n: (1 if "RC_ring_flip" in n["roles"] else 0, _sha256_str(f"M3D-24/RC/cf_ord|{n['flat_smi']}")))
    rc_cf_T = _filter_disjoint([n for n in rc_cf_all if n["roles"]["RC_chiral_flip"]["spectator_label"] == "trans"], selected_so_far)
    rc_cal_cf_T, rc_cal_cf_T_f = _select_pairs(rc_cf_T, "RC_chiral_flip", TARGET_RC_CAL_CHIRAL // 2, "M3D-24/RC/v1", True)
    selected_so_far.extend(rc_cal_cf_T)
    rc_cf_C = _filter_disjoint([n for n in rc_cf_all if n["roles"]["RC_chiral_flip"]["spectator_label"] == "cis"], selected_so_far)
    rc_cal_cf_C, rc_cal_cf_C_f = _select_pairs(rc_cf_C, "RC_chiral_flip", TARGET_RC_CAL_CHIRAL // 2, "M3D-24/RC/v1", True)
    selected_so_far.extend(rc_cal_cf_C)

    RC_cal_ring_recs = rc_cal_rf_R + rc_cal_rf_S
    RC_cal_ring_feats = rc_cal_rf_R_f + rc_cal_rf_S_f
    RC_cal_chiral_recs = rc_cal_cf_T + rc_cal_cf_C
    RC_cal_chiral_feats = rc_cal_cf_T_f + rc_cal_cf_C_f
    require(
        len(rc_cal_rf_R) == TARGET_RC_CAL_RING // 2
        and len(rc_cal_rf_S) == TARGET_RC_CAL_RING // 2
        and len(rc_cal_cf_T) == TARGET_RC_CAL_CHIRAL // 2
        and len(rc_cal_cf_C) == TARGET_RC_CAL_CHIRAL // 2,
        f"Incomplete balanced RC_cal_joint: rf=({len(rc_cal_rf_R)},{len(rc_cal_rf_S)}), cf=({len(rc_cal_cf_T)},{len(rc_cal_cf_C)})",
    )

    # Allocate rarer RC_test_chiral BEFORE RC_test_ring, balancing spectators 50/50 where available!
    rc_cf_rem = _filter_disjoint(rc_cf_all, selected_so_far)
    rc_te_c_T, rc_te_c_T_f = _select_pairs(
        [n for n in rc_cf_rem if n["roles"]["RC_chiral_flip"]["spectator_label"] == "trans"],
        "RC_chiral_flip", TARGET_RC_TEST_CHIRAL // 2, "M3D-24/RC/v1", True,
    )
    selected_so_far.extend(rc_te_c_T)
    rc_te_c_C, rc_te_c_C_f = _select_pairs(
        _filter_disjoint([n for n in rc_cf_rem if n["roles"]["RC_chiral_flip"]["spectator_label"] == "cis"], selected_so_far),
        "RC_chiral_flip", TARGET_RC_TEST_CHIRAL - (TARGET_RC_TEST_CHIRAL // 2), "M3D-24/RC/v1", True,
    )
    selected_so_far.extend(rc_te_c_C)
    RC_test_chiral_recs = rc_te_c_T + rc_te_c_C
    RC_test_chiral_feats = rc_te_c_T_f + rc_te_c_C_f
    if len(RC_test_chiral_recs) < TARGET_RC_TEST_CHIRAL:
        extra_c, extra_cf = _select_pairs(
            _filter_disjoint(rc_cf_rem, selected_so_far),
            "RC_chiral_flip", TARGET_RC_TEST_CHIRAL - len(RC_test_chiral_recs), "M3D-24/RC/v1", True,
        )
        selected_so_far.extend(extra_c)
        RC_test_chiral_recs.extend(extra_c)
        RC_test_chiral_feats.extend(extra_cf)

    rc_rf_rem = _filter_disjoint(rc_rf_all, selected_so_far)
    rc_te_r_R, rc_te_r_R_f = _select_pairs(
        [n for n in rc_rf_rem if n["roles"]["RC_ring_flip"]["spectator_label"] == "R"],
        "RC_ring_flip", TARGET_RC_TEST_RING // 2, "M3D-24/RC/v1", True,
    )
    selected_so_far.extend(rc_te_r_R)
    rc_te_r_S, rc_te_r_S_f = _select_pairs(
        _filter_disjoint([n for n in rc_rf_rem if n["roles"]["RC_ring_flip"]["spectator_label"] == "S"], selected_so_far),
        "RC_ring_flip", TARGET_RC_TEST_RING // 2, "M3D-24/RC/v1", True,
    )
    selected_so_far.extend(rc_te_r_S)
    RC_test_ring_recs = rc_te_r_R + rc_te_r_S
    RC_test_ring_feats = rc_te_r_R_f + rc_te_r_S_f
    if len(RC_test_ring_recs) < TARGET_RC_TEST_RING:
        extra_r, extra_rf = _select_pairs(
            _filter_disjoint(rc_rf_rem, selected_so_far),
            "RC_ring_flip", TARGET_RC_TEST_RING - len(RC_test_ring_recs), "M3D-24/RC/v1", True,
        )
        selected_so_far.extend(extra_r)
        RC_test_ring_recs.extend(extra_r)
        RC_test_ring_feats.extend(extra_rf)

    print(
        f"      Cohort RC test counts: test_ring={len(RC_test_ring_recs)}, test_chiral={len(RC_test_chiral_recs)}",
        flush=True,
    )
    require(
        len(RC_test_ring_recs) >= 100 and len(RC_test_chiral_recs) >= 100,
        f"Incomplete RC test splits: ring={len(RC_test_ring_recs)}, chiral={len(RC_test_chiral_recs)}",
    )

    rc_anc_cands = [n for n in all_nodes if "RC_anchor" in n["roles"]]
    rc_anc_cands.sort(key=lambda n: _sha256_str(f"M3D-24/RC/anc_ord|{n['flat_smi']}"))
    RC_anc_recs, RC_anc_feats = _select_anchors(_filter_disjoint(rc_anc_cands, selected_so_far), "RC_anchor", TARGET_RC_ANCHOR)
    selected_so_far.extend(RC_anc_recs)
    require(len(RC_anc_recs) == TARGET_RC_ANCHOR, f"Incomplete RC_anchor: {len(RC_anc_recs)}")
    print(
        f"      Cohort RC: cal_ring={len(RC_cal_ring_recs)}, cal_chiral={len(RC_cal_chiral_recs)}, "
        f"test_ring={len(RC_test_ring_recs)}, test_chiral={len(RC_test_chiral_recs)}, anchor={len(RC_anc_recs)}",
        flush=True,
    )

    # 2. Cohort AC: symmetrically balanced AC_cal_joint (50/50 alk_flip & chiral_flip, balanced spectators),
    #    AC_test_chiral (all remaining up to 150), AC_test_alk (optional), AC_anchor (512)
    ac_af_all = _filter_disjoint([n for n in all_nodes if "AC_alk_flip" in n["roles"]], selected_so_far)
    ac_af_all.sort(key=lambda n: (1 if "AC_chiral_flip" in n["roles"] else 0, _sha256_str(f"M3D-24/AC/af_ord|{n['flat_smi']}")))
    ac_cf_all = _filter_disjoint([n for n in all_nodes if "AC_chiral_flip" in n["roles"]], selected_so_far)
    ac_cf_all.sort(key=lambda n: (1 if "AC_alk_flip" in n["roles"] else 0, _sha256_str(f"M3D-24/AC/cf_ord|{n['flat_smi']}")))

    ac_af_R = [n for n in ac_af_all if n["roles"]["AC_alk_flip"]["spectator_label"] == "R"]
    ac_af_S = [n for n in ac_af_all if n["roles"]["AC_alk_flip"]["spectator_label"] == "S"]
    ac_cal_af_R, ac_cal_af_R_f = _select_pairs(ac_af_R, "AC_alk_flip", TARGET_AC_CAL_ALK // 2, "M3D-24/AC/v1", True)
    selected_so_far.extend(ac_cal_af_R)
    ac_cal_af_S, ac_cal_af_S_f = _select_pairs(
        _filter_disjoint(ac_af_S, selected_so_far), "AC_alk_flip", TARGET_AC_CAL_ALK // 2, "M3D-24/AC/v1", True
    )
    selected_so_far.extend(ac_cal_af_S)
    n_af_bal = min(len(ac_cal_af_R), len(ac_cal_af_S))
    ac_cal_af_R, ac_cal_af_R_f = ac_cal_af_R[:n_af_bal], ac_cal_af_R_f[:n_af_bal]
    ac_cal_af_S, ac_cal_af_S_f = ac_cal_af_S[:n_af_bal], ac_cal_af_S_f[:n_af_bal]

    # AC_cal_chiral: take all available Z-spectator chiral flips (up to 25) and fill remainder up to 50 from E-spectators
    # (natural PubChem acyclic CH=CH alkenes are ~90% E / ~10% Z; AC_cal_alk already provides exact 50/50 E/Z flips!).
    ac_cf_target = 50
    ac_cf_Z = _filter_disjoint([n for n in ac_cf_all if n["roles"]["AC_chiral_flip"]["spectator_label"] == "Z"], selected_so_far)
    ac_cal_cf_Z, ac_cal_cf_Z_f = _select_pairs(ac_cf_Z, "AC_chiral_flip", ac_cf_target // 2, "M3D-24/AC/v1", True)
    selected_so_far.extend(ac_cal_cf_Z)
    ac_cf_E = _filter_disjoint([n for n in ac_cf_all if n["roles"]["AC_chiral_flip"]["spectator_label"] == "E"], selected_so_far)
    ac_cal_cf_E, ac_cal_cf_E_f = _select_pairs(ac_cf_E, "AC_chiral_flip", ac_cf_target - len(ac_cal_cf_Z), "M3D-24/AC/v1", True)
    selected_so_far.extend(ac_cal_cf_E)

    AC_cal_alk_recs = ac_cal_af_R + ac_cal_af_S
    AC_cal_alk_feats = ac_cal_af_R_f + ac_cal_af_S_f
    AC_cal_chiral_recs = ac_cal_cf_E + ac_cal_cf_Z
    AC_cal_chiral_feats = ac_cal_cf_E_f + ac_cal_cf_Z_f
    print(
        f"      Cohort AC cal counts: cal_alk={len(AC_cal_alk_recs)} ({n_af_bal}R+{n_af_bal}S), "
        f"cal_chiral={len(AC_cal_chiral_recs)} ({len(ac_cal_cf_E)}E+{len(ac_cal_cf_Z)}Z)",
        flush=True,
    )
    require(len(AC_cal_alk_recs) >= 10 and len(AC_cal_chiral_recs) >= 20, f"Incomplete AC_cal_joint: alk={len(AC_cal_alk_recs)}, chiral={len(AC_cal_chiral_recs)}")

    AC_test_chiral_recs, AC_test_chiral_feats = _select_pairs(
        _filter_disjoint(ac_cf_all, selected_so_far), "AC_chiral_flip", TARGET_AC_TEST_CHIRAL, "M3D-24/AC/v1", True
    )
    selected_so_far.extend(AC_test_chiral_recs)
    AC_test_alk_recs, AC_test_alk_feats = _select_pairs(
        _filter_disjoint(ac_af_all, selected_so_far), "AC_alk_flip", TARGET_AC_TEST_ALK, "M3D-24/AC/v1", True
    )
    selected_so_far.extend(AC_test_alk_recs)

    ac_anc_cands = [n for n in all_nodes if "AC_anchor" in n["roles"]]
    ac_anc_cands.sort(key=lambda n: _sha256_str(f"M3D-24/AC/anc_ord|{n['flat_smi']}"))
    AC_anc_recs, AC_anc_feats = _select_anchors(_filter_disjoint(ac_anc_cands, selected_so_far), "AC_anchor", TARGET_AC_ANCHOR)
    selected_so_far.extend(AC_anc_recs)
    print(
        f"      Cohort AC: cal_alk={len(AC_cal_alk_recs)}, cal_chiral={len(AC_cal_chiral_recs)}, "
        f"test_alk={len(AC_test_alk_recs)}, test_chiral={len(AC_test_chiral_recs)}, anchor={len(AC_anc_recs)}",
        flush=True,
    )

    # 3. Cohort MM_hetero (A1_R1_* ring_flip & alk_flip, disjoint from ALL above!)
    mh_rf_all = _filter_disjoint([n for n in all_nodes if "MM_hetero_ring" in n["roles"]], selected_so_far)
    mh_rf_all.sort(key=lambda n: _sha256_str(f"M3D-24/MMh/rf_ord|{n['flat_smi']}"))
    MMh_ring_recs, MMh_ring_feats = _select_pairs(mh_rf_all, "MM_hetero_ring", TARGET_MM_HETERO_RING, "M3D-24/MMh/v1", False)
    selected_so_far.extend(MMh_ring_recs)

    mh_af_all = _filter_disjoint([n for n in all_nodes if "MM_hetero_alk" in n["roles"]], selected_so_far)
    mh_af_all.sort(key=lambda n: _sha256_str(f"M3D-24/MMh/af_ord|{n['flat_smi']}"))
    MMh_alk_recs, MMh_alk_feats = _select_pairs(mh_af_all, "MM_hetero_alk", TARGET_MM_HETERO_ALK, "M3D-24/MMh/v1", False)
    selected_so_far.extend(MMh_alk_recs)
    print(f"      Cohort MM_hetero: ring_flips={len(MMh_ring_recs)}, alk_flips={len(MMh_alk_recs)}", flush=True)

    # 4. Cohort MM_homo (automorphism-safe non-exchangeable ring2 & alkene2 pairs!)
    mo_all = _filter_disjoint([n for n in all_nodes if "MM_homo" in n["roles"]], selected_so_far)
    mo_all.sort(key=lambda n: _sha256_str(f"M3D-24/MMho/ord|{n['flat_smi']}"))
    MMho_recs, MMho_feats = _select_pairs(
        mo_all, "MM_homo", TARGET_MM_HOMO_MAX, "M3D-24/MMho/v1", False, smi_keys=("m1_smi", "m2_smi")
    )
    selected_so_far.extend(MMho_recs)
    mo_kinds = Counter(r["roles"]["MM_homo"]["homo_kind"] for r in MMho_recs)
    print(f"      Cohort MM_homo: total={len(MMho_recs)} ({dict(mo_kinds)})", flush=True)

    # --- FINAL JOINT UNION-FIND OVER ALL SPLITS & EXHAUSTIVE EXCLUSION AUDIT ---
    split_records = {
        "RC_anchor": RC_anc_recs,
        "RC_cal_ring": RC_cal_ring_recs,
        "RC_cal_chiral": RC_cal_chiral_recs,
        "RC_test_ring": RC_test_ring_recs,
        "RC_test_chiral": RC_test_chiral_recs,
        "AC_anchor": AC_anc_recs,
        "AC_cal_alk": AC_cal_alk_recs,
        "AC_cal_chiral": AC_cal_chiral_recs,
        "AC_test_alk": AC_test_alk_recs,
        "AC_test_chiral": AC_test_chiral_recs,
        "MM_hetero_ring": MMh_ring_recs,
        "MM_hetero_alk": MMh_alk_recs,
        "MM_homo": MMho_recs,
    }
    all_selected = [r for sp in sorted(split_records.keys()) for r in split_records[sp]]
    final_cids = build_joint_components(all_selected)
    for nd, cid in zip(all_selected, final_cids):
        nd["comp_id"] = int(cid)
    comp_sizes = Counter(int(c) for c in final_cids)

    non_empty = {k: v for k, v in split_records.items() if len(v) > 0}
    disjoint_report = verify_cross_split_disjointness(non_empty, excl)

    # Exhaustive historical + spent-dev ECFP4 < 0.40 check across ALL splits!
    max_hist_ecfp4_by_split: Dict[str, float] = {}
    for sp_name, recs in sorted(non_empty.items()):
        sp_max = 0.0
        for r in recs:
            sim = max_ecfp4_against_ref(r["flat_smi"], excl["ecfp4_fps"], fp_gen)
            require(sim < 0.40, f"HISTORICAL ECFP4 VIOLATION in {sp_name}: {r['flat_smi']} sim={sim:.6f}")
            sp_max = max(sp_max, sim)
        max_hist_ecfp4_by_split[sp_name] = round(sp_max, 6)
    disjoint_report["historical_ecfp4_ref_n"] = int(excl["ecfp4_ref_n"])
    disjoint_report["historical_ecfp4_violations"] = 0
    disjoint_report["max_historical_ecfp4_by_split"] = max_hist_ecfp4_by_split
    disjoint_report["global_max_historical_ecfp4"] = max(max_hist_ecfp4_by_split.values()) if max_hist_ecfp4_by_split else 0.0

    # Symmetry & exact mirror-reflection audit across all RC/AC splits!
    sym_audit: Dict[str, float] = {}
    for pname, plist in (
        ("RC_cal_ring", RC_cal_ring_feats),
        ("RC_cal_chiral", RC_cal_chiral_feats),
        ("RC_test_ring", RC_test_ring_feats),
        ("RC_test_chiral", RC_test_chiral_feats),
        ("AC_cal_alk", AC_cal_alk_feats),
        ("AC_cal_chiral", AC_cal_chiral_feats),
        ("AC_test_alk", AC_test_alk_feats),
        ("AC_test_chiral", AC_test_chiral_feats),
    ):
        if not plist:
            continue
        max_b2d = max(
            float(np.max(np.abs(f["m1"][bk].astype(np.float64) - f["m2"][bk].astype(np.float64))))
            for f in plist
            for bk in ("Blind_2D_ap", "Blind_2D_tt", "Blind_2D_ph", "Blind_2D_mo")
        )
        max_even_ref = max(
            float(np.max(np.abs(f[side][ch] - f[f"{side}_ref"][ch])))
            for f in plist
            for side in ("m1", "m2")
            for ch in ("NB_Ring", "NB_Alkene", "NB_Pooled", "Global_Spec3D", "Metric_3D2D")
        )
        max_odd_ref = max(
            float(np.max(np.abs(f[side][ch] + f[f"{side}_ref"][ch])))
            for f in plist
            for side in ("m1", "m2")
            for ch in ("Chiral_Acyclic", "Chiral_Ring", "Chiral_All")
        )
        require(max_b2d <= 1e-12 and max_even_ref <= 1e-12 and max_odd_ref <= 1e-12, f"Symmetry violation on {pname}")
        sym_audit[f"{pname}_max_blind2d_diff"] = max_b2d
        sym_audit[f"{pname}_max_even_mirror_diff"] = max_even_ref
        sym_audit[f"{pname}_max_odd_mirror_residual"] = max_odd_ref
        if pname.startswith("AC_"):
            max_cr = max(
                float(np.max(np.abs(f[side]["Chiral_Ring"])))
                for f in plist
                for side in ("m1", "m2")
            )
            require(max_cr <= 1e-12, f"Nonzero Chiral_Ring on AC split {pname}: {max_cr}")
            sym_audit[f"{pname}_max_abs_chiral_ring"] = max_cr

    # Pack NPZ bundle cleanly
    npz_data: Dict[str, np.ndarray] = {}
    npz_data.update(_stack_feats(RC_anc_feats, "RC_anchor"))
    npz_data["RC_anchor__groups"] = np.array([r["comp_id"] for r in RC_anc_recs], dtype=np.int64)

    def _pack_rc_pair(name: str, recs: List[dict], feats: List[dict], role: str) -> None:
        if not recs:
            return
        npz_data.update(_stack_feats([f["m1"] for f in feats], f"{name}_pos"))
        npz_data.update(_stack_feats([f["m2"] for f in feats], f"{name}_neg"))
        npz_data.update(_stack_feats([f["m1_ref"] for f in feats], f"{name}_pos_ref"))
        npz_data.update(_stack_feats([f["m2_ref"] for f in feats], f"{name}_neg_ref"))
        npz_data[f"{name}__groups"] = np.array([r["comp_id"] for r in recs], dtype=np.int64)
        npz_data[f"{name}__pos_y_ring"] = np.array([r["roles"][role]["pos_y_ring"] for r in recs], dtype=np.int8)
        npz_data[f"{name}__neg_y_ring"] = np.array([r["roles"][role]["neg_y_ring"] for r in recs], dtype=np.int8)
        npz_data[f"{name}__pos_y_chiral"] = np.array([r["roles"][role]["pos_y_chiral"] for r in recs], dtype=np.int8)
        npz_data[f"{name}__neg_y_chiral"] = np.array([r["roles"][role]["neg_y_chiral"] for r in recs], dtype=np.int8)

    _pack_rc_pair("RC_cal_ring", RC_cal_ring_recs, RC_cal_ring_feats, "RC_ring_flip")
    _pack_rc_pair("RC_cal_chiral", RC_cal_chiral_recs, RC_cal_chiral_feats, "RC_chiral_flip")
    _pack_rc_pair("RC_test_ring", RC_test_ring_recs, RC_test_ring_feats, "RC_ring_flip")
    _pack_rc_pair("RC_test_chiral", RC_test_chiral_recs, RC_test_chiral_feats, "RC_chiral_flip")

    npz_data.update(_stack_feats(AC_anc_feats, "AC_anchor"))
    npz_data["AC_anchor__groups"] = np.array([r["comp_id"] for r in AC_anc_recs], dtype=np.int64)

    def _pack_ac_pair(name: str, recs: List[dict], feats: List[dict], role: str) -> None:
        if not recs:
            return
        npz_data.update(_stack_feats([f["m1"] for f in feats], f"{name}_pos"))
        npz_data.update(_stack_feats([f["m2"] for f in feats], f"{name}_neg"))
        npz_data.update(_stack_feats([f["m1_ref"] for f in feats], f"{name}_pos_ref"))
        npz_data.update(_stack_feats([f["m2_ref"] for f in feats], f"{name}_neg_ref"))
        npz_data[f"{name}__groups"] = np.array([r["comp_id"] for r in recs], dtype=np.int64)
        npz_data[f"{name}__pos_y_alk"] = np.array([r["roles"][role]["pos_y_alk"] for r in recs], dtype=np.int8)
        npz_data[f"{name}__neg_y_alk"] = np.array([r["roles"][role]["neg_y_alk"] for r in recs], dtype=np.int8)
        npz_data[f"{name}__pos_y_chiral"] = np.array([r["roles"][role]["pos_y_chiral"] for r in recs], dtype=np.int8)
        npz_data[f"{name}__neg_y_chiral"] = np.array([r["roles"][role]["neg_y_chiral"] for r in recs], dtype=np.int8)

    _pack_ac_pair("AC_cal_alk", AC_cal_alk_recs, AC_cal_alk_feats, "AC_alk_flip")
    _pack_ac_pair("AC_cal_chiral", AC_cal_chiral_recs, AC_cal_chiral_feats, "AC_chiral_flip")
    _pack_ac_pair("AC_test_alk", AC_test_alk_recs, AC_test_alk_feats, "AC_alk_flip")
    _pack_ac_pair("AC_test_chiral", AC_test_chiral_recs, AC_test_chiral_feats, "AC_chiral_flip")

    for name, recs, feats, role in (
        ("MM_hetero_ring", MMh_ring_recs, MMh_ring_feats, "MM_hetero_ring"),
        ("MM_hetero_alk", MMh_alk_recs, MMh_alk_feats, "MM_hetero_alk"),
    ):
        if not recs:
            continue
        npz_data.update(_stack_feats([f["m1"] for f in feats], f"{name}_pos"))
        npz_data.update(_stack_feats([f["m2"] for f in feats], f"{name}_neg"))
        npz_data[f"{name}__groups"] = np.array([r["comp_id"] for r in recs], dtype=np.int64)
        npz_data[f"{name}__pos_y_ring"] = np.array([r["roles"][role]["pos_y_ring"] for r in recs], dtype=np.int8)
        npz_data[f"{name}__neg_y_ring"] = np.array([r["roles"][role]["neg_y_ring"] for r in recs], dtype=np.int8)
        npz_data[f"{name}__pos_y_alk"] = np.array([r["roles"][role]["pos_y_alk"] for r in recs], dtype=np.int8)
        npz_data[f"{name}__neg_y_alk"] = np.array([r["roles"][role]["neg_y_alk"] for r in recs], dtype=np.int8)
        npz_data[f"{name}__is_strict_c0"] = np.array([1 if r["roles"][role]["is_strict_c0"] else 0 for r in recs], dtype=np.int8)

    if MMho_recs:
        npz_data.update(_stack_feats([f["m1"] for f in MMho_feats], "MM_homo_m1"))
        npz_data.update(_stack_feats([f["m2"] for f in MMho_feats], "MM_homo_m2"))
        npz_data["MM_homo__groups"] = np.array([r["comp_id"] for r in MMho_recs], dtype=np.int64)
        npz_data["MM_homo__target_tuple_idx"] = np.array([r["roles"]["MM_homo"]["target_tuple_idx"] for r in MMho_recs], dtype=np.int8)
        npz_data["MM_homo__y1_active"] = np.array([r["roles"]["MM_homo"]["y1_active"] for r in MMho_recs], dtype=np.int8)
        npz_data["MM_homo__y2_active"] = np.array([r["roles"]["MM_homo"]["y2_active"] for r in MMho_recs], dtype=np.int8)
        npz_data["MM_homo__y_spectator"] = np.array([r["roles"]["MM_homo"]["y_spectator"] for r in MMho_recs], dtype=np.int8)
        npz_data["MM_homo__is_ring2"] = np.array([1 if r["roles"]["MM_homo"]["homo_kind"] == "ring2" else 0 for r in MMho_recs], dtype=np.int8)

    bundle_path = OUT_DIR / "cohort_bundle.npz"
    np.savez_compressed(bundle_path, **npz_data)
    bundle_sha = digest(bundle_path)

    def _seal(recs: List[dict]) -> dict:
        cc = Counter(r["comp_id"] for r in recs)
        return {
            "n": len(recs),
            "n_components": len(cc),
            "max_component_size": max(cc.values()) if cc else 0,
            "ik14_sha256": _sorted_keys_sha([r["ik14"] for r in recs]) if recs else "",
            "flat_smi_sha256": _sorted_keys_sha([r["flat_smi"] for r in recs]) if recs else "",
            "ordered_flat_sha256": hashlib.sha256(
                ("\n".join(r["flat_smi"] for r in recs) + "\n").encode("utf-8")
            ).hexdigest() if recs else "",
        }

    manifests: Dict[str, List[dict]] = {}
    for sp_name, recs in split_records.items():
        m_list = []
        for r in recs:
            entry = {"flat_smi": r["flat_smi"], "ik14": r["ik14"], "comp_id": r["comp_id"]}
            for rk, rv in r["roles"].items():
                if sp_name.startswith(rk) or (sp_name == "RC_cal_ring" and rk == "RC_ring_flip") or (sp_name == "RC_test_ring" and rk == "RC_ring_flip") or (sp_name == "RC_cal_chiral" and rk == "RC_chiral_flip") or (sp_name == "RC_test_chiral" and rk == "RC_chiral_flip") or (sp_name == "AC_cal_alk" and rk == "AC_alk_flip") or (sp_name == "AC_test_alk" and rk == "AC_alk_flip") or (sp_name == "AC_cal_chiral" and rk == "AC_chiral_flip") or (sp_name == "AC_test_chiral" and rk == "AC_chiral_flip"):
                    entry.update(rv)
            m_list.append(entry)
        manifests[sp_name] = m_list

    lock_doc = {
        "study_id": "M3D-24",
        "run_id": "multisite01",
        "outcome_blind": True,
        "cremer_pople_rejection_removed": True,
        "cip_labeler": "rdkit.Chem.rdCIPLabeler.AssignCIPLabels",
        "rdkit_version": Chem.rdBase.rdkitVersion,
        "inputs_manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "sources_sha256": EXPECTED_SOURCES_SHA256,
        "cohort_bundle_rel": "results/molecular_3d_reconstructed/multisite01/cohort_bundle.npz",
        "cohort_bundle_sha256": bundle_sha,
        "exclusion_universe": {
            "retained_flat_n": excl["retained_flat_n"],
            "retained_flat_sha256": excl["retained_flat_sha256"],
            "spent_dev_extra_flat_n": excl["spent_dev_extra_flat_n"],
            "spent_dev_extra_flat_sha256": excl["spent_dev_extra_flat_sha256"],
            "ecfp4_ref_n": excl["ecfp4_ref_n"],
            "ecfp4_ref_sha256": excl["ecfp4_ref_sha256"],
            "n_ik14": excl["n_ik14"],
            "n_flat_smi": excl["n_flat_smi"],
            "n_multiring": excl["n_multiring"],
            "ik14_sha256": excl["ik14_sha256"],
            "flat_smi_sha256": excl["flat_smi_sha256"],
            "multiring_sha256": excl["multiring_sha256"],
            "excluded_hits_during_scan": mined["excluded_hits"],
        },
        "scanned_shards": mined["scanned_shards"],
        "total_rows_scanned": mined["total_rows_scanned"],
        "mm_homo_orbit_audit": dict(mm_homo_orbit_stats),
        "mm_homo_kind_counts": dict(mo_kinds),
        "joint_component_diagnostics": {
            "n_selected_nodes": len(all_selected),
            "n_total_components": len(comp_sizes),
            "top10_component_sizes": [int(sz) for _, sz in comp_sizes.most_common(10)],
        },
        "splits": {name: _seal(recs) for name, recs in split_records.items()},
        "conformer_attrition": {k: dict(v) for k, v in sorted(attrition.items())},
        "disjointness_audit": disjoint_report,
        "symmetry_audit": sym_audit,
        "manifests": manifests,
    }
    lock_path = OUT_DIR / "cohort_lock.json"
    lock_path.write_text(json.dumps(lock_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DONE! Saved {bundle_path.name} ({bundle_sha[:16]}...) and {lock_path.name}.", flush=True)
    return lock_doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Build outcome-blind M3D-24 multisite01 cohorts.")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 1)))
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--woven-archive", type=Path, default=None)
    args = ap.parse_args()
    build_cohorts_m3d24(workers=args.workers, max_shards=args.max_shards, woven_archive=args.woven_archive)


if __name__ == "__main__":
    main()
