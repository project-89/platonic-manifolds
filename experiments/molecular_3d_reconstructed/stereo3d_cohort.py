"""Outcome-blind M3D-22 (stereo3d01) cohort miner, exclusion verifier, conformer builder,
and structural-component split sealer.

Scans strictly untouched PubChem-124M shards (shard_044..shard_093) verified against
pinned LFS SHA-256 digests in stereo3d_sources.json, enforces the complete M2D/M3D
historical exclusion universe, builds connectivity- and structural-component-disjoint
splits for Cohort A (Alkene E/Z), Cohort B (Ring cis/trans, zero calibration), and
Cohort C (Chiral R/S secondary ledger), and extracts stereo-flag-blind 3D spectral &
Clifford features averaged across K_conf = 4 converged ETKDGv3 + MMFF94 conformers.

Outcome-blind: zero LLM calls, zero held-out predictive evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from .adapter import HERE, RESULTS, ROOT, digest, require
from .cavity_cohort import D1_PANEL, D2_PANEL, D3_PANEL, build_m3d01_20_exclusion_universe
from .fullfield_cohort import HIST_COHORT, ORI_PANEL
from .pauli_cohort import (
    B1_ARCHIVE,
    B2_ARCHIVE,
    CONTRASTS_PANEL,
    HYDR_EXTERNAL,
    HYDR_FREESOLV,
    derive_c1_hydration,
    derive_c2_chembl,
    derive_c3_contrasts,
)
from .stereo3d_physics import CHANNEL_NAMES, extract_molecule_averaged_features

RDLogger.DisableLog("rdApp.*")

MANIFEST_PATH = HERE / "stereo3d_inputs.sha256"
SOURCES_PATH = HERE / "stereo3d_sources.json"
AMEND_SOURCES_PATH = HERE / "stereo3d_amendment_sources.json"
EXPECTED_MANIFEST_SHA256 = "22f7487a54af7b2357c5ec7aaea7f0b90a742c761d56cd6999ed451ce9257770"
EXPECTED_SOURCES_SHA256 = "fa2113e2ce88c432f63982ffc21513822a402fc1428b384783c1b4887b389e81"

OUT_DIR = RESULTS / "stereo3d01"
ALLOWED_Z = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}

# Preregistered targets (STEREO3D_PROTOCOL.md Sec. 2.2 & 2.4)
TARGET_A_ANCHOR = 2400  # 1200 E + 1200 Z
TARGET_A_CAL = 200
TARGET_A_TEST = 300
TARGET_A_INDEP_SEED_N = 60
TARGET_B_TEST = 180
TARGET_C_ANCHOR = 1200  # 600 R + 600 S
TARGET_C_CAL = 180
TARGET_C_TEST = 240

POOL_STOP_A_PAIRS = 950
POOL_STOP_B_PAIRS = 300
POOL_STOP_C_PAIRS = 700
POOL_STOP_A_ANCHORS = 3600  # at least 1800 E and 1800 Z
POOL_STOP_C_ANCHORS = 1800  # at least 900 R and 900 S

K_CONF = 4
MMFF_MAX_ITERS = 300
MAX_EMBED_ATTEMPTS = 12
CP_PROJ_MIN = 0.15


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sorted_keys_sha(keys: Sequence[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(set(keys))) + "\n").encode("utf-8")).hexdigest()


def _seed_u31(tag: str) -> int:
    val = int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16) % ((1 << 31) - 1)
    return max(1, val)


def _strip_stereo(mol: Chem.Mol) -> Chem.Mol:
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    return m


def _multiring_murcko(mol: Chem.Mol) -> str:
    m = _strip_stereo(mol)
    sc = MurckoScaffold.GetScaffoldForMol(m)
    if sc is None or sc.GetNumAtoms() == 0:
        return ""
    if int(sc.GetRingInfo().NumRings()) >= 2:
        return Chem.MolToSmiles(sc, isomericSmiles=False, canonical=True)
    return ""


_LFC = None
_UNCHARGER = None


def _standardize_parent_ik14(mol: Chem.Mol) -> str:
    global _LFC, _UNCHARGER
    try:
        if _LFC is None:
            _LFC = rdMolStandardize.LargestFragmentChooser()
            _UNCHARGER = rdMolStandardize.Uncharger()
        m = _UNCHARGER.uncharge(_LFC.choose(_strip_stereo(mol)))
        if m is None or m.GetNumAtoms() == 0:
            return ""
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return ""


def verify_stereo3d_inputs() -> Tuple[Dict[str, str], dict]:
    """Verify stereo3d_inputs.sha256 (19 files) and stereo3d_sources.json before any mining."""
    man_sha = digest(MANIFEST_PATH)
    require(
        man_sha == EXPECTED_MANIFEST_SHA256,
        f"stereo3d_inputs.sha256 mismatch: {man_sha} != {EXPECTED_MANIFEST_SHA256}",
    )
    entries: Dict[str, str] = {}
    for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split()
        actual = digest(ROOT / rel)
        require(actual == expected, f"M3D-22 input SHA-256 mismatch for {rel}: {actual} != {expected}")
        entries[rel] = actual
    require(len(entries) == 19, f"Expected 19 entries in stereo3d_inputs.sha256, found {len(entries)}")
    src_sha = digest(SOURCES_PATH)
    require(
        src_sha == EXPECTED_SOURCES_SHA256,
        f"stereo3d_sources.json mismatch: {src_sha} != {EXPECTED_SOURCES_SHA256}",
    )
    sources = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    return entries, sources


def verify_amendment_sources() -> dict:
    """Verify all pinned additional historical sources in stereo3d_amendment_sources.json."""
    amend = json.loads(AMEND_SOURCES_PATH.read_text(encoding="utf-8"))
    for rel, expected_sha in amend["additional_repo_exclusion_sources_sha256"].items():
        actual = digest(ROOT / rel)
        require(actual == expected_sha, f"Amendment source SHA-256 mismatch for {rel}: {actual} != {expected_sha}")
    return amend


def _canon_multiring_chunk(scaf_chunk: Sequence[str]) -> List[str]:
    out = []
    for sc in scaf_chunk:
        if not sc:
            continue
        m = Chem.MolFromSmiles(sc)
        if m is None:
            continue
        if int(m.GetRingInfo().NumRings()) >= 2:
            m_flat = _strip_stereo(m)
            out.append(Chem.MolToSmiles(m_flat, isomericSmiles=False, canonical=True))
            mr = _multiring_murcko(m_flat)
            if mr:
                out.append(mr)
    return out


def _dev_shard_ik14_chunk(
    pair_chunk: Sequence[Tuple[Optional[str], Optional[str]]],
) -> Tuple[List[str], int, int, int, int, int]:
    """Extract raw ik14 (inchi OR SMILES fallback) AND standardized-parent ik14 unconditionally."""
    out: List[str] = []
    n_inchi = 0
    n_smi_fb = 0
    n_unparseable = 0
    n_parent_added = 0
    n_parent_unresolved = 0
    for smi, inc in pair_chunk:
        got = False
        raw_ik = ""
        inc_str = inc if (isinstance(inc, str) and inc.startswith("InChI=")) else ""
        if inc_str:
            try:
                ik = Chem.InchiToInchiKey(inc_str)
                if ik and len(ik) >= 14:
                    raw_ik = ik[:14]
                    out.append(raw_ik)
                    n_inchi += 1
                    got = True
            except Exception:
                pass
        flat = None
        smi_str = smi if (isinstance(smi, str) and smi) else ""
        if not got:
            if not smi_str:
                n_unparseable += 1
                continue
            mol = Chem.MolFromSmiles(smi_str)
            if mol is None:
                n_unparseable += 1
                continue
            flat = _strip_stereo(mol)
            try:
                ik = Chem.MolToInchiKey(flat)
                if ik and len(ik) >= 14:
                    raw_ik = ik[:14]
                    out.append(raw_ik)
                    n_smi_fb += 1
                else:
                    n_unparseable += 1
            except Exception:
                n_unparseable += 1
        # Unconditional standardized-parent extraction for salts/mixtures/charged records,
        # independent of whether raw InChI conversion succeeded!
        inc_parts = inc_str.split("/") if inc_str else []
        inc_needs_parent = bool(
            len(inc_parts) > 1
            and ("." in inc_parts[1] or "/q" in inc_str or "/p" in inc_str)
        )
        smi_needs_parent = bool(
            smi_str
            and ("." in smi_str or "+" in smi_str or ("[" in smi_str and "-" in smi_str))
        )
        if smi_needs_parent or inc_needs_parent:
            if flat is None:
                mol = Chem.MolFromSmiles(smi_str) if smi_str else None
                if mol is None and inc_str:
                    try:
                        mol = Chem.MolFromInchi(inc_str)
                    except Exception:
                        mol = None
                if mol is not None:
                    flat = _strip_stereo(mol)
            if flat is not None:
                std = _standardize_parent_ik14(flat)
                if std:
                    if std != raw_ik:
                        out.append(std)
                        n_parent_added += 1
                else:
                    n_parent_unresolved += 1
            else:
                n_parent_unresolved += 1
    return out, n_inchi, n_smi_fb, n_unparseable, n_parent_added, n_parent_unresolved


def build_complete_exclusion_universe(
    woven_archive: Optional[Path] = None,
    workers: int = 6,
    freeze_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Rebuild the complete M2D L1-L9 (125,652 keys + 78,068 scaffolds) + M2D-L16 +
    M3D-01..M3D-21 (all keys, parents, flat SMILES, & multiring Murcko scaffolds) +
    all 4,000,000 development-shard (001..003, 043) connectivity keys.
    """
    amend = verify_amendment_sources()
    excl_ik14, m3d01_20_sha = build_m3d01_20_exclusion_universe()
    excl_ik14 = set(excl_ik14)
    excl_flat_smi: set = set()
    excl_multiring: set = set()

    def _add_smiles(smi: str) -> None:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return
        flat = _strip_stereo(m)
        excl_flat_smi.add(Chem.MolToSmiles(flat, isomericSmiles=False, canonical=True))
        try:
            excl_ik14.add(Chem.MolToInchiKey(flat)[:14])
        except Exception:
            pass
        std = _standardize_parent_ik14(flat)
        if std:
            excl_ik14.add(std)
        mr = _multiring_murcko(flat)
        if mr:
            excl_multiring.add(mr)

    # 1. Full M2D L1..L9 historical archive (125,652 keys + 78,068 scaffolds) via canonical prepare.py loader
    hist_m2d_keys_n = 0
    hist_m2d_scaf_n = 0
    if woven_archive is not None and woven_archive.exists():
        from experiments.molecular_2d_cross_generalization.prepare import load_all_historical_exclusions

        m2d_keys, m2d_scaffolds = load_all_historical_exclusions(woven_archive)
        hist_m2d_keys_n = len(m2d_keys)
        hist_m2d_scaf_n = len(m2d_scaffolds)
        exp_k = amend["historical_m2d_expected_counts"]["excluded_historical_keys"]
        exp_s = amend["historical_m2d_expected_counts"]["excluded_historical_scaffolds"]
        require(
            hist_m2d_keys_n == exp_k and hist_m2d_scaf_n == exp_s,
            f"Historical M2D L1-L9 count mismatch: keys={hist_m2d_keys_n} (exp {exp_k}), "
            f"scaffolds={hist_m2d_scaf_n} (exp {exp_s})",
        )
        excl_ik14.update(m2d_keys)
        scaf_list = sorted(m2d_scaffolds)
        ch_sz = max(2000, (len(scaf_list) + workers * 4 - 1) // (workers * 4))
        chunks = [scaf_list[i : i + ch_sz] for i in range(0, len(scaf_list), ch_sz)]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_canon_multiring_chunk, chunks):
                excl_multiring.update(res)
    elif freeze_path is not None and freeze_path.exists():
        frozen = json.loads(gzip.decompress(freeze_path.read_bytes()).decode("utf-8"))
        excl_ik14.update(frozen["historical_ik14"])
        excl_flat_smi.update(frozen["historical_flat_smi"])
        excl_multiring.update(frozen["historical_multiring"])
        hist_m2d_keys_n = int(frozen["hist_m2d_keys_n"])
        hist_m2d_scaf_n = int(frozen["hist_m2d_scaf_n"])
    else:
        raise FileNotFoundError(
            "Must supply --woven-archive (or existing frozen exclusion_universe.json.gz) to load complete M2D L1-L9 exclusions."
        )

    # 2. All M3D-01..M3D-21 structures & multiring Murcko scaffolds
    c1 = derive_c1_hydration()
    c3 = derive_c3_contrasts(c1_ik14=c1["ik14_all"])
    c2 = derive_c2_chembl(c1_ik14=c1["ik14_all"], c3_ik14=c3["ik14_all"])

    for r in json.loads(HIST_COHORT.read_bytes())["items"]:
        if r.get("ik14"):
            excl_ik14.add(r["ik14"])
        if r.get("smiles"):
            _add_smiles(r["smiles"])
    for gz_path in (B1_ARCHIVE, B2_ARCHIVE):
        for r in json.loads(gzip.decompress(gz_path.read_bytes()))["rows"]:
            if r.get("ik14"):
                excl_ik14.add(r["ik14"])
            if r.get("smiles"):
                _add_smiles(r["smiles"])
    for p in (D1_PANEL, D2_PANEL, D3_PANEL, ORI_PANEL, HYDR_FREESOLV, HYDR_EXTERNAL, CONTRASTS_PANEL):
        for r in json.loads(p.read_bytes())["rows"]:
            if r.get("ik14"):
                excl_ik14.add(r["ik14"])
            if r.get("smiles"):
                _add_smiles(r["smiles"])
    for r in c2["rows"]:
        if r.get("ik14"):
            excl_ik14.add(r["ik14"])
        if r.get("smiles"):
            _add_smiles(r["smiles"])

    # 3. All tracked M2D pair/reference manifests (including M2D-L9 wording & M2D-L16 fresh)
    for rel in (
        "results/molecular_2d_cross_generalization/fresh_pairs.json",
        "results/molecular_2d_minimal_pairs/panel/pairs.json",
        "results/molecular_2d_positions/panel/pairs.json",
        "results/molecular_2d_positions/panel/references.json",
        "results/molecular_2d_wording/panel/pairs.json",
    ):
        items = json.loads((ROOT / rel).read_bytes())
        for item in items:
            keys = item.get("key")
            if isinstance(keys, list):
                for k in keys:
                    if k:
                        excl_ik14.add(k)
            elif isinstance(keys, str) and keys:
                excl_ik14.add(keys)
            smis = item.get("smiles")
            if isinstance(smis, list):
                for s in smis:
                    if s:
                        _add_smiles(s)
            elif isinstance(smis, str) and smis:
                _add_smiles(smis)
            scaf = item.get("scaffold")
            if isinstance(scaf, str) and scaf:
                m_sc = Chem.MolFromSmiles(scaf)
                if m_sc is not None:
                    if int(m_sc.GetRingInfo().NumRings()) >= 2:
                        excl_multiring.add(Chem.MolToSmiles(_strip_stereo(m_sc), isomericSmiles=False, canonical=True))
                    mr = _multiring_murcko(m_sc)
                    if mr:
                        excl_multiring.add(mr)

    hist_ik14_only = set(excl_ik14)
    hist_ik14_sha = _sorted_keys_sha(hist_ik14_only)
    hist_flat_sha = _sorted_keys_sha(excl_flat_smi)
    hist_mr_sha = _sorted_keys_sha(excl_multiring)

    if freeze_path is not None:
        freeze_payload = {
            "hist_m2d_keys_n": hist_m2d_keys_n,
            "hist_m2d_scaf_n": hist_m2d_scaf_n,
            "historical_ik14": sorted(hist_ik14_only),
            "historical_flat_smi": sorted(excl_flat_smi),
            "historical_multiring": sorted(excl_multiring),
        }
        freeze_path.parent.mkdir(parents=True, exist_ok=True)
        freeze_path.write_bytes(gzip.compress(json.dumps(freeze_payload, sort_keys=True).encode("utf-8"), mtime=0))

    # 4. Complete development-shard connectivity keys (shard_001, 002, 003, 043 — 4,000,000 records,
    #    with unconditional SMILES fallback for null-inchi rows such as shard_003.parquet!)
    dev_ik14: set = set()
    dev_shards_checked = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sname, exp_sha in sorted(amend["development_excluded_shards_sha256"].items()):
            lp = Path(
                hf_hub_download(
                    repo_id=amend["dataset"],
                    filename=f"data/{sname}",
                    repo_type="dataset",
                    revision=amend["revision"],
                )
            )
            act_sha = digest(lp)
            require(act_sha == exp_sha, f"Dev shard SHA-256 mismatch for {sname}: {act_sha} != {exp_sha}")
            schema_names = pq.read_schema(lp).names
            smi_col = next((c for c in schema_names if c.lower() == "smiles"), None)
            inc_col = next((c for c in schema_names if c.lower() == "inchi"), None)
            require(smi_col is not None and inc_col is not None, f"Missing SMILES/inchi in dev {sname}")
            tbl = pq.read_table(lp, columns=[smi_col, inc_col])
            smis = tbl.column(smi_col).to_pylist()
            inchis = tbl.column(inc_col).to_pylist()
            n_rows = len(smis)
            ch_sz = max(10000, (n_rows + workers * 8 - 1) // (workers * 8))
            chunks = [list(zip(smis[i : i + ch_sz], inchis[i : i + ch_sz])) for i in range(0, n_rows, ch_sz)]
            sh_inchi = 0
            sh_smi_fb = 0
            sh_unp = 0
            sh_parent_added = 0
            sh_parent_unres = 0
            for keys_c, ni, ns, nu, npa, npu in ex.map(_dev_shard_ik14_chunk, chunks):
                dev_ik14.update(keys_c)
                sh_inchi += ni
                sh_smi_fb += ns
                sh_unp += nu
                sh_parent_added += npa
                sh_parent_unres += npu
            dev_shards_checked.append(
                {
                    "shard": sname,
                    "sha256": act_sha,
                    "n_rows": n_rows,
                    "n_from_inchi": sh_inchi,
                    "n_from_smiles_fallback": sh_smi_fb,
                    "n_unparseable_smiles": sh_unp,
                    "n_parent_added": sh_parent_added,
                    "n_parent_unresolved": sh_parent_unres,
                }
            )
            print(
                f"      [dev-excl] {sname}: rows={n_rows}, from_inchi={sh_inchi}, "
                f"from_smiles_fallback={sh_smi_fb}, unparseable={sh_unp}, "
                f"parent_added={sh_parent_added}, parent_unresolved={sh_parent_unres}",
                flush=True,
            )

    dev_ik14_sha = _sorted_keys_sha(dev_ik14)
    excl_ik14 |= dev_ik14

    return {
        "m3d01_20_sha256": m3d01_20_sha,
        "hist_m2d_keys_n": hist_m2d_keys_n,
        "hist_m2d_scaf_n": hist_m2d_scaf_n,
        "ik14": excl_ik14,
        "historical_ik14_n": len(hist_ik14_only),
        "historical_ik14_sha256": hist_ik14_sha,
        "dev_shards": dev_shards_checked,
        "dev_ik14_n": len(dev_ik14),
        "dev_ik14_sha256": dev_ik14_sha,
        "flat_smi": excl_flat_smi,
        "multiring": excl_multiring,
        "n_ik14": len(excl_ik14),
        "n_flat_smi": len(excl_flat_smi),
        "n_multiring": len(excl_multiring),
        "ik14_sha256": _sorted_keys_sha(excl_ik14),
        "flat_smi_sha256": hist_flat_sha,
        "multiring_sha256": hist_mr_sha,
    }


# ---------------------------------------------------------------------------
# Independent Topological Ring Parity & Eligibility Classifiers
# ---------------------------------------------------------------------------

def _perm_sign(src: Sequence[int], dst: Sequence[int]) -> int:
    idx = [src.index(x) for x in dst]
    inv = 0
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            if idx[i] > idx[j]:
                inv += 1
    return -1 if (inv % 2) else 1


def ring_topological_cis_trans(
    mol_nh: Chem.Mol,
    ring: Sequence[int],
    c1: int,
    c2: int,
) -> Optional[str]:
    """Compute relative ring configuration (cis/trans) purely from SMILES tetrahedral
    chiral tags under cyclic ring atom ordering (independent of 3D coordinates).
    """
    m = Chem.AddHs(mol_nh)
    n = len(ring)
    for i in range(n):
        if m.GetBondBetweenAtoms(ring[i], ring[(i + 1) % n]) is None:
            return None
    parities: List[int] = []
    for c in (c1, c2):
        pos = ring.index(c)
        prev_a = ring[(pos - 1) % n]
        next_a = ring[(pos + 1) % n]
        atom = m.GetAtomWithIdx(c)
        nbrs_bond = [b.GetOtherAtomIdx(c) for b in atom.GetBonds()]
        if len(nbrs_bond) != 4:
            return None
        h_nbrs = [x for x in nbrs_bond if m.GetAtomWithIdx(x).GetAtomicNum() == 1]
        sub_nbrs = [x for x in nbrs_bond if x not in (prev_a, next_a) and x not in h_nbrs]
        if len(h_nbrs) != 1 or len(sub_nbrs) != 1:
            return None
        tag = atom.GetChiralTag()
        if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            tag_sgn = 1
        elif tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            tag_sgn = -1
        else:
            return None
        p = tag_sgn * _perm_sign(nbrs_bond, [prev_a, next_a, sub_nbrs[0], h_nbrs[0]])
        parities.append(p)
    return "cis" if (parities[0] * parities[1] == 1) else "trans"


def cremer_pople_projections(
    mol_h: Chem.Mol,
    conf_id: int,
    ring: Sequence[int],
    c1: int,
    c2: int,
) -> Optional[Tuple[float, float]]:
    """Compute Cremer-Pople mean-plane normal projections f_i = n_hat . (r_sub - r_ring)/||...||."""
    conf = mol_h.GetConformer(conf_id)
    R = np.array([list(conf.GetAtomPosition(int(i))) for i in ring], dtype=np.float64)
    R = R - R.mean(axis=0, keepdims=True)
    N = len(ring)
    j = np.arange(N, dtype=np.float64)
    r1 = np.sum(R * np.sin(2.0 * math.pi * j / N)[:, None], axis=0)
    r2 = np.sum(R * np.cos(2.0 * math.pi * j / N)[:, None], axis=0)
    n_vec = np.cross(r1, r2)
    n_norm = float(np.linalg.norm(n_vec))
    if n_norm < 1e-8:
        return None
    n_hat = n_vec / n_norm

    ring_set = set(ring)
    fs: List[float] = []
    for c in (c1, c2):
        atom = mol_h.GetAtomWithIdx(int(c))
        subs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1 and nb.GetIdx() not in ring_set]
        if len(subs) != 1:
            return None
        v = np.array(list(conf.GetAtomPosition(subs[0])), dtype=np.float64) - np.array(
            list(conf.GetAtomPosition(int(c))), dtype=np.float64
        )
        vn = float(np.linalg.norm(v))
        if vn < 1e-8:
            return None
        fs.append(float(np.dot(n_hat, v / vn)))
    return fs[0], fs[1]


def _has_cohort_b_ring_motif(mol: Chem.Mol) -> bool:
    """Return True if mol contains a non-aromatic 5- or 6-membered saturated ring with >=2 substituted carbons."""
    ri = mol.GetRingInfo()
    for ar in ri.AtomRings():
        if len(ar) not in (5, 6):
            continue
        if any(mol.GetAtomWithIdx(a).GetIsAromatic() for a in ar):
            continue
        sat = True
        for i in range(len(ar)):
            b = mol.GetBondBetweenAtoms(ar[i], ar[(i + 1) % len(ar)])
            if b is None or b.GetBondType() != Chem.BondType.SINGLE:
                sat = False
                break
        if not sat:
            continue
        sub_cnt = 0
        for a in ar:
            at = mol.GetAtomWithIdx(a)
            if at.GetAtomicNum() == 6 and at.GetTotalNumHs() == 1 and ri.NumAtomRings(a) == 1:
                exo = [nb.GetIdx() for nb in at.GetNeighbors() if nb.GetAtomicNum() > 1 and nb.GetIdx() not in ar]
                if len(exo) == 1:
                    sub_cnt += 1
        if sub_cnt >= 2:
            return True
    return False


def classify_smiles_candidate(smi: str) -> Optional[Tuple[str, str, str, dict]]:
    """Classify a single PubChem SMILES into Cohort A, B, or C (or None if ineligible).

    Returns (cohort, label_key, iso_smi, meta_dict) where:
      - cohort == 'A': label_key in ('E', 'Z'), meta includes 'has_b_ring_motif'
      - cohort == 'B': label_key in ('cis', 'trans'), meta includes 'ring_size', 'ring_dist'
      - cohort == 'C': label_key in ('R', 'S')
    """
    if "." in smi or "+" in smi or "-]" in smi or len(smi) < 5 or len(smi) > 160:
        return None
    if ("@" not in smi) and ("/" not in smi) and ("\\" not in smi):
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy < 6 or n_heavy > 24:
        return None
    for a in mol.GetAtoms():
        if a.GetAtomicNum() not in ALLOWED_Z:
            return None
        if a.GetFormalCharge() != 0 or a.GetNumRadicalElectrons() != 0 or a.GetIsotope() != 0:
            return None

    Chem.AssignStereochemistry(mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)
    chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    pot_stereo = list(Chem.FindPotentialStereo(mol))
    db_pot = [si for si in pot_stereo if si.type == Chem.StereoType.Bond_Double]

    # --- Cohort A: Alkene E/Z (0 chiral centers, exactly 1 acyclic CH=CH double bond stereo) ---
    if len(chiral) == 0:
        ez_bonds = []
        for b in mol.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE:
                st = b.GetStereo()
                if st in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ):
                    ez_bonds.append((b, "E" if st == Chem.BondStereo.STEREOE else "Z"))
                elif st == Chem.BondStereo.STEREOANY:
                    return None
        if len(ez_bonds) == 1 and len(db_pot) == 1:
            b, ez_label = ez_bonds[0]
            if not b.IsInRing():
                a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                if (
                    a1.GetAtomicNum() == 6
                    and a2.GetAtomicNum() == 6
                    and a1.GetTotalNumHs() == 1
                    and a2.GetTotalNumHs() == 1
                    and a1.GetDegree() == 2
                    and a2.GetDegree() == 2
                ):
                    iso_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
                    return ("A", ez_label, iso_smi, {"has_b_ring_motif": _has_cohort_b_ring_motif(mol)})
        return None

    # Cohorts B & C require zero double-bond stereo / zero potential double-bond stereo
    if len(db_pot) > 0:
        return None
    for b in mol.GetBonds():
        if b.GetStereo() not in (Chem.BondStereo.STEREONONE,):
            return None

    # --- Cohort C: Chiral R/S (exactly 1 assigned chiral center, 6 <= heavy <= 22) ---
    if len(chiral) == 1 and n_heavy <= 22:
        _, rs = chiral[0]
        if rs in ("R", "S"):
            iso_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
            return ("C", rs, iso_smi, {})
        return None

    # --- Cohort B: Saturated 5/6-membered ring cis/trans (exactly 2 assigned chiral centers) ---
    if len(chiral) == 2 and n_heavy >= 7:
        (c1, rs1), (c2, rs2) = chiral
        if rs1 not in ("R", "S") or rs2 not in ("R", "S"):
            return None
        ri = mol.GetRingInfo()
        if ri.NumAtomRings(c1) != 1 or ri.NumAtomRings(c2) != 1:
            return None
        a1, a2 = mol.GetAtomWithIdx(c1), mol.GetAtomWithIdx(c2)
        if a1.GetAtomicNum() != 6 or a2.GetAtomicNum() != 6:
            return None
        if a1.GetTotalNumHs() != 1 or a2.GetTotalNumHs() != 1:
            return None

        target_ring = None
        for ar in ri.AtomRings():
            if len(ar) in (5, 6) and c1 in ar and c2 in ar:
                target_ring = list(ar)
                break
        if target_ring is None:
            return None
        rlen = len(target_ring)
        if any(mol.GetAtomWithIdx(a).GetIsAromatic() for a in target_ring):
            return None
        for i in range(rlen):
            b = mol.GetBondBetweenAtoms(target_ring[i], target_ring[(i + 1) % rlen])
            if b is None or b.GetBondType() != Chem.BondType.SINGLE:
                return None
        ring_set = set(target_ring)
        for c in (c1, c2):
            exo = [
                nb.GetIdx()
                for nb in mol.GetAtomWithIdx(c).GetNeighbors()
                if nb.GetAtomicNum() > 1 and nb.GetIdx() not in ring_set
            ]
            if len(exo) != 1:
                return None
        topo = ring_topological_cis_trans(mol, target_ring, c1, c2)
        if topo not in ("cis", "trans"):
            return None
        p1, p2 = target_ring.index(c1), target_ring.index(c2)
        dist = min((p1 - p2) % rlen, (p2 - p1) % rlen)
        iso_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        return ("B", topo, iso_smi, {"ring_size": int(rlen), "ring_dist": int(dist)})

    return None


# ---------------------------------------------------------------------------
# Untouched Shard Scanning (Outcome-Blind)
# ---------------------------------------------------------------------------

def _scan_smiles_chunk(
    pair_chunk: Sequence[Tuple[str, Optional[str]]],
) -> List[Tuple[str, str, str, dict, str, str, str, str, str]]:
    """Worker: classify SMILES and extract exact RDKit ik14, std_ik14, parquet ik14, flat_smi, and multiring Murcko."""
    out = []
    for smi, inc in pair_chunk:
        if not isinstance(smi, str):
            continue
        cls = classify_smiles_candidate(smi)
        if cls is None:
            continue
        cohort, label, iso_smi, meta = cls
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
        out.append((cohort, label, iso_smi, meta, flat_smi, ik14_rd, std_ik14, ik14_inc, mr))
    return out


def _enrich_and_filter_node(flat_smi: str, rec: dict, excl: Dict[str, object]) -> Optional[dict]:
    """Compute exact (ik14, std_ik14, multiring Murcko) and verify against complete exclusion universe."""
    m = Chem.MolFromSmiles(flat_smi)
    if m is None:
        return None
    if flat_smi in excl["flat_smi"]:
        return None
    try:
        ik14 = Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None
    if ik14 in excl["ik14"]:
        return None
    std_ik14 = _standardize_parent_ik14(m)
    if std_ik14 and std_ik14 in excl["ik14"]:
        return None
    mr = _multiring_murcko(m)
    if mr and mr in excl["multiring"]:
        return None
    return {
        "flat_smi": flat_smi,
        "ik14": ik14,
        "std_ik14": std_ik14,
        "mr": mr,
        "labels": rec["labels"],
        "meta": rec["meta"],
    }


def mine_untouched_shards(
    sources: dict,
    excl: Dict[str, object],
    max_shards: Optional[int] = None,
    workers: int = 6,
) -> Dict[str, object]:
    """Scan untouched PubChem shards 044..093 sequentially with SHA-256 verification."""
    repo_id = sources["dataset"]
    revision = sources["revision"]
    shard_map: Dict[str, str] = sources["shards"]
    shard_names = sorted(shard_map.keys())
    if max_shards is not None:
        shard_names = shard_names[:max_shards]

    excl_flat = excl["flat_smi"]
    excl_ik14 = excl["ik14"]
    excl_mr = excl["multiring"]

    # flat_smi -> {"labels": {label: set(iso_smi)}, "meta": {...}}
    pool_A: Dict[str, dict] = {}
    pool_B: Dict[str, dict] = {}
    pool_C: Dict[str, dict] = {}

    scanned_shards: List[dict] = []
    total_rows_scanned = 0
    excluded_hits = Counter()

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sname in shard_names:
            expected_sha = shard_map[sname]
            local_path = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=f"data/{sname}",
                    repo_type="dataset",
                    revision=revision,
                )
            )
            actual_sha = digest(local_path)
            require(
                actual_sha == expected_sha,
                f"PubChem shard SHA-256 mismatch for {sname}: {actual_sha} != {expected_sha}",
            )
            schema_names = pq.read_schema(local_path).names
            smi_col = next((c for c in schema_names if c.lower() == "smiles"), None)
            inc_col = next((c for c in schema_names if c.lower() == "inchi"), None)
            require(smi_col is not None and inc_col is not None, f"Missing SMILES/inchi in {sname}: {schema_names}")
            tbl = pq.read_table(local_path, columns=[smi_col, inc_col])
            smiles_col = tbl.column(smi_col).to_pylist()
            inchi_col = tbl.column(inc_col).to_pylist()
            n_rows = len(smiles_col)
            total_rows_scanned += n_rows

            chunk_sz = max(4000, (n_rows + workers * 4 - 1) // (workers * 4))
            chunks = [
                list(zip(smiles_col[i : i + chunk_sz], inchi_col[i : i + chunk_sz]))
                for i in range(0, n_rows, chunk_sz)
            ]
            for chunk_res in ex.map(_scan_smiles_chunk, chunks):
                for cohort, label, iso_smi, meta, flat_smi, ik14_rd, std_ik14, ik14_inc, mr in chunk_res:
                    if flat_smi in excl_flat:
                        excluded_hits["flat_smi"] += 1
                        continue
                    if ik14_rd in excl_ik14 or (ik14_inc and ik14_inc in excl_ik14):
                        excluded_hits["ik14"] += 1
                        continue
                    if std_ik14 and std_ik14 in excl_ik14:
                        excluded_hits["std_ik14"] += 1
                        continue
                    if mr and mr in excl_mr:
                        excluded_hits["multiring"] += 1
                        continue
                    pool = pool_A if cohort == "A" else (pool_B if cohort == "B" else pool_C)
                    rec = pool.get(flat_smi)
                    if rec is None:
                        rec = {
                            "labels": defaultdict(set),
                            "meta": meta,
                            "ik14": ik14_rd,
                            "std_ik14": std_ik14,
                            "mr": mr,
                        }
                        pool[flat_smi] = rec
                    rec["labels"][label].add(iso_smi)

            n_A_pairs = sum(1 for r in pool_A.values() if "E" in r["labels"] and "Z" in r["labels"])
            n_A_E = sum(
                1
                for r in pool_A.values()
                if "E" in r["labels"]
                and "Z" not in r["labels"]
                and not r["meta"].get("has_b_ring_motif", False)
            )
            n_A_Z = sum(
                1
                for r in pool_A.values()
                if "Z" in r["labels"]
                and "E" not in r["labels"]
                and not r["meta"].get("has_b_ring_motif", False)
            )
            n_B_pairs = sum(1 for r in pool_B.values() if "cis" in r["labels"] and "trans" in r["labels"])
            n_C_pairs = sum(1 for r in pool_C.values() if "R" in r["labels"] and "S" in r["labels"])
            n_C_R = sum(1 for r in pool_C.values() if "R" in r["labels"] and "S" not in r["labels"])
            n_C_S = sum(1 for r in pool_C.values() if "S" in r["labels"] and "R" not in r["labels"])

            scanned_shards.append(
                {
                    "shard": sname,
                    "sha256": actual_sha,
                    "n_rows": n_rows,
                    "cum_A_pairs": n_A_pairs,
                    "cum_A_E_clean": n_A_E,
                    "cum_A_Z_clean": n_A_Z,
                    "cum_B_pairs": n_B_pairs,
                    "cum_C_pairs": n_C_pairs,
                    "cum_C_R": n_C_R,
                    "cum_C_S": n_C_S,
                }
            )
            print(
                f"[scan] {sname} ({n_rows} rows): "
                f"A_pairs={n_A_pairs}, A_E/Z={n_A_E}/{n_A_Z}, "
                f"B_pairs={n_B_pairs}, C_pairs={n_C_pairs}, C_R/S={n_C_R}/{n_C_S}",
                flush=True,
            )

            if (
                n_A_pairs >= POOL_STOP_A_PAIRS
                and n_B_pairs >= POOL_STOP_B_PAIRS
                and n_C_pairs >= POOL_STOP_C_PAIRS
                and n_A_E >= POOL_STOP_A_ANCHORS // 2
                and n_A_Z >= POOL_STOP_A_ANCHORS // 2
                and n_C_R >= POOL_STOP_C_ANCHORS // 2
                and n_C_S >= POOL_STOP_C_ANCHORS // 2
            ):
                break

    return {
        "pool_A": pool_A,
        "pool_B": pool_B,
        "pool_C": pool_C,
        "scanned_shards": scanned_shards,
        "total_rows_scanned": total_rows_scanned,
        "excluded_hits": dict(excluded_hits),
    }


# ---------------------------------------------------------------------------
# Conformer Generation, Matched Atom Alignment & Post-Opt Stereo Validation
# ---------------------------------------------------------------------------

def _pick_canonical_iso(iso_set: set, salt: str) -> str:
    return min(iso_set, key=lambda s: _sha256_str(f"{salt}|{s}"))


def align_partner_mols(pos_smi: str, neg_smi: str) -> Optional[Tuple[Chem.Mol, Chem.Mol]]:
    """Align heavy-atom order of (pos, neg) stereoisomer partners identically via 2D isomorphism."""
    m_pos = Chem.MolFromSmiles(pos_smi)
    m_neg = Chem.MolFromSmiles(neg_smi)
    if m_pos is None or m_neg is None:
        return None
    f_pos = _strip_stereo(m_pos)
    _ = Chem.MolToSmiles(f_pos, isomericSmiles=False, canonical=True)
    order_pos = list(f_pos.GetPropsAsDict(includePrivate=True, includeComputed=True).get("_smilesAtomOutputOrder", ()))
    if len(order_pos) == m_pos.GetNumAtoms():
        m_pos = Chem.RenumberAtoms(m_pos, order_pos)
    f_pos = _strip_stereo(m_pos)
    f_neg = _strip_stereo(m_neg)
    match = f_neg.GetSubstructMatch(f_pos, useChirality=False)
    if len(match) != m_pos.GetNumAtoms():
        return None
    m_neg = Chem.RenumberAtoms(m_neg, list(match))
    # Verify exact heavy-atom alignment
    if [a.GetAtomicNum() for a in m_pos.GetAtoms()] != [a.GetAtomicNum() for a in m_neg.GetAtoms()]:
        return None
    return m_pos, m_neg


def _validate_conformer_stereo(
    mol_h: Chem.Mol,
    conf_id: int,
    cohort: str,
    expected_label: str,
) -> Tuple[bool, Optional[Tuple[float, float]]]:
    """Post-optimization 3D stereochemistry revalidation from coordinates alone."""
    m_check = _strip_stereo(mol_h)
    Chem.AssignStereochemistryFrom3D(m_check, confId=conf_id, replaceExistingTags=True)
    m_nh = Chem.RemoveHs(m_check)
    Chem.AssignStereochemistry(m_nh, cleanIt=True, force=True)

    if cohort == "A":
        ez_found = []
        for b in m_nh.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE and not b.IsInRing():
                a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                if (
                    a1.GetAtomicNum() == 6
                    and a2.GetAtomicNum() == 6
                    and a1.GetTotalNumHs() == 1
                    and a2.GetTotalNumHs() == 1
                ):
                    st = b.GetStereo()
                    if st == Chem.BondStereo.STEREOE:
                        ez_found.append("E")
                    elif st == Chem.BondStereo.STEREOZ:
                        ez_found.append("Z")
                    else:
                        return False, None
        return (len(ez_found) == 1 and ez_found[0] == expected_label), None

    if cohort == "C":
        ch = Chem.FindMolChiralCenters(m_nh, includeUnassigned=True)
        return (len(ch) == 1 and ch[0][1] == expected_label), None

    if cohort == "B":
        ch = Chem.FindMolChiralCenters(m_nh, includeUnassigned=True)
        if len(ch) != 2 or any(lbl not in ("R", "S") for _, lbl in ch):
            return False, None
        c1, c2 = ch[0][0], ch[1][0]
        ri = m_nh.GetRingInfo()
        target_ring = None
        for ar in ri.AtomRings():
            if len(ar) in (5, 6) and c1 in ar and c2 in ar:
                target_ring = list(ar)
                break
        if target_ring is None:
            return False, None
        topo3d = ring_topological_cis_trans(m_nh, target_ring, c1, c2)
        if topo3d != expected_label:
            return False, None
        proj = cremer_pople_projections(mol_h, conf_id, target_ring, c1, c2)
        if proj is None:
            return False, None
        f1, f2 = proj
        if min(abs(f1), abs(f2)) < CP_PROJ_MIN:
            return False, None
        cp_lbl = "cis" if (f1 * f2 > 0.0) else "trans"
        return (cp_lbl == expected_label), (f1, f2)

    return False, None


def _conformer_min_d3_diff(mol_h: Chem.Mol, conf_ids: Sequence[int]) -> float:
    """Minimum pairwise heavy-atom distance-matrix max-abs-diff (Angstroms) across K conformers."""
    heavy = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]
    d_mats = []
    for cid in conf_ids:
        conf = mol_h.GetConformer(int(cid))
        pos = np.array([list(conf.GetAtomPosition(i)) for i in heavy], dtype=np.float64)
        d3 = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        d_mats.append(d3)
    min_diff = float("inf")
    for i in range(len(d_mats)):
        for j in range(i + 1, len(d_mats)):
            diff = float(np.max(np.abs(d_mats[i] - d_mats[j])))
            if diff < min_diff:
                min_diff = diff
    return min_diff if math.isfinite(min_diff) else 0.0


def embed_and_extract_single(
    mol_nh: Chem.Mol,
    flat_smi: str,
    cohort: str,
    expected_label: str,
    seed_namespace: str = "M3D-22/conf/v1",
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Chem.Mol], Optional[List[int]], str]:
    """Generate K_CONF distinct converged MMFF94 conformers with deterministic stereo-independent seeds,
    revalidate 3D stereochemistry on every conformer, and return averaged stereo-flag-blind features.
    """
    mol_h = Chem.AddHs(mol_nh)
    mol_h.RemoveAllConformers()
    if not AllChem.MMFFHasAllMoleculeParams(mol_h):
        return None, None, None, "no_mmff_params"

    mol_out = Chem.Mol(mol_h)
    mol_out.RemoveAllConformers()
    conf_ids: List[int] = []
    for k in range(K_CONF):
        ok_k = False
        for attempt in range(MAX_EMBED_ATTEMPTS):
            m_tmp = Chem.Mol(mol_h)
            seed = _seed_u31(f"{seed_namespace}|{flat_smi}|k={k}|a={attempt}")
            params = AllChem.ETKDGv3()
            params.randomSeed = seed
            params.useRandomCoords = attempt >= 6
            params.numThreads = 1
            cid = AllChem.EmbedMolecule(m_tmp, params)
            if cid < 0:
                continue
            try:
                rc = AllChem.MMFFOptimizeMolecule(m_tmp, confId=cid, maxIters=MMFF_MAX_ITERS)
            except Exception:
                rc = -1
            if rc != 0:
                continue
            valid, _ = _validate_conformer_stereo(m_tmp, cid, cohort, expected_label)
            if not valid:
                continue
            new_cid = mol_out.AddConformer(m_tmp.GetConformer(cid), assignId=True)
            conf_ids.append(int(new_cid))
            ok_k = True
            break
        if not ok_k:
            return None, None, None, f"embed_or_validate_fail_k{k}"

    if len(set(conf_ids)) != K_CONF:
        return None, None, None, "duplicate_conf_id"
    feats = extract_molecule_averaged_features(mol_out, conf_ids)
    for k_arr, arr in feats.items():
        if not np.all(np.isfinite(arr)):
            return None, None, None, f"nonfinite_{k_arr}"
    feats["_min_conf_d3_diff"] = np.array([_conformer_min_d3_diff(mol_out, conf_ids)], dtype=np.float64)
    return feats, mol_out, conf_ids, "ok"


def _reflect_mol_x(mol_h: Chem.Mol, conf_ids: Sequence[int]) -> Chem.Mol:
    """Create exact x -> -x mirror-reflected copy of all conformers on a stereo-stripped mol."""
    m_ref = _strip_stereo(mol_h)
    for cid in conf_ids:
        conf = m_ref.GetConformer(int(cid))
        for i in range(m_ref.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, (-p.x, p.y, p.z))
    return m_ref


def _worker_anchor(task: Tuple[str, str, str, str]) -> Tuple[str, str, Optional[Dict[str, np.ndarray]]]:
    flat_smi, iso_smi, cohort, label = task
    mol = Chem.MolFromSmiles(iso_smi)
    if mol is None:
        return flat_smi, "bad_smiles", None
    feats, _, _, status = embed_and_extract_single(mol, flat_smi, cohort, label)
    return flat_smi, status, feats


def _worker_pair(
    task: Tuple[str, str, str, str, str, str, str],
) -> Tuple[str, str, Optional[dict]]:
    flat_smi, pos_smi, neg_smi, cohort, pos_lbl, neg_lbl, seed_ns = task
    aligned = align_partner_mols(pos_smi, neg_smi)
    if aligned is None:
        return flat_smi, "align_fail", None
    m_pos, m_neg = aligned

    if cohort in ("A", "B"):
        if seed_ns == "M3D-22/conf_indep_v1":
            # Independent partner seeds with label-independent partner order
            swap = (int(_sha256_str(f"M3D-22/indep_order|{flat_smi}")[:8], 16) % 2) == 1
            ns_p = f"{seed_ns}/p{1 if swap else 0}"
            ns_n = f"{seed_ns}/p{0 if swap else 1}"
        else:
            ns_p = seed_ns
            ns_n = seed_ns
        f_pos, _, _, st_p = embed_and_extract_single(m_pos, flat_smi, cohort, pos_lbl, seed_namespace=ns_p)
        if f_pos is None:
            return flat_smi, f"pos_{st_p}", None
        f_neg, _, _, st_n = embed_and_extract_single(m_neg, flat_smi, cohort, neg_lbl, seed_namespace=ns_n)
        if f_neg is None:
            return flat_smi, f"neg_{st_n}", None
        return flat_smi, "ok", {"pos": f_pos, "neg": f_neg}

    if cohort == "C":
        # Both independent ETKDGv3 conformers AND exact label-independent mirror-reflected conformers!
        f_pos_ind, mol_pos_h, cids_pos, st_p = embed_and_extract_single(
            m_pos, flat_smi, "C", pos_lbl, seed_namespace=seed_ns
        )
        if f_pos_ind is None or mol_pos_h is None or cids_pos is None:
            return flat_smi, f"pos_{st_p}", None
        f_neg_ind, mol_neg_h, cids_neg, st_n = embed_and_extract_single(
            m_neg, flat_smi, "C", neg_lbl, seed_namespace=seed_ns
        )
        if f_neg_ind is None or mol_neg_h is None or cids_neg is None:
            return flat_smi, f"neg_{st_n}", None

        # Choose exact mirror source independently of R/S label via SHA-256 of flat_smi
        src_is_pos = (int(_sha256_str(f"M3D-22/C/mirror_src|{flat_smi}")[:8], 16) % 2) == 0
        if src_is_pos:
            m_ref = _reflect_mol_x(mol_pos_h, cids_pos)
            for cid in cids_pos:
                ok_ref, _ = _validate_conformer_stereo(m_ref, cid, "C", neg_lbl)
                if not ok_ref:
                    return flat_smi, "mirror_validate_fail", None
            f_pos_mir = f_pos_ind
            f_neg_mir = extract_molecule_averaged_features(m_ref, cids_pos)
        else:
            m_ref = _reflect_mol_x(mol_neg_h, cids_neg)
            for cid in cids_neg:
                ok_ref, _ = _validate_conformer_stereo(m_ref, cid, "C", pos_lbl)
                if not ok_ref:
                    return flat_smi, "mirror_validate_fail", None
            f_pos_mir = extract_molecule_averaged_features(m_ref, cids_neg)
            f_neg_mir = f_neg_ind

        # Hard symmetry verification on exact mirror pair
        for ch in ("R3D_EffRes", "Spec3D_BurgHeat", "Shape3D_Fold"):
            if float(np.max(np.abs(f_pos_mir[ch] - f_neg_mir[ch]))) > 1e-11:
                return flat_smi, f"mirror_e3_fail_{ch}", None
        if float(np.max(np.abs(f_pos_mir["Chiral3D_Clifford"] + f_neg_mir["Chiral3D_Clifford"]))) > 1e-11:
            return flat_smi, "mirror_chiral_odd_fail", None

        return flat_smi, "ok", {
            "pos_mir": f_pos_mir,
            "neg_mir": f_neg_mir,
            "pos_ind": f_pos_ind,
            "neg_ind": f_neg_ind,
            "mirror_src": "R" if src_is_pos else "S",
        }

    return flat_smi, "unknown_cohort", None


# ---------------------------------------------------------------------------
# Joint Structural Union-Find (ECFP4 >= 0.40, ik14, std_ik14, multiring Murcko)
# ---------------------------------------------------------------------------

def build_joint_components(records: Sequence[dict]) -> np.ndarray:
    """Deterministic minimum-root union-find over stereo-stripped candidate records."""
    n = len(records)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    fps = []
    for r in records:
        m = Chem.MolFromSmiles(r["flat_smi"])
        require(m is not None, f"Invalid flat_smi in union-find: {r['flat_smi']}")
        fps.append(gen.GetFingerprint(m))

    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            lo, hi = (ra, rb) if ra < rb else (rb, ra)
            parent[hi] = lo

    # Index exact matches in O(N)
    by_ik: Dict[str, int] = {}
    by_std: Dict[str, int] = {}
    by_flat: Dict[str, int] = {}
    by_mr: Dict[str, int] = {}
    for i, r in enumerate(records):
        for d_map, key in (
            (by_ik, r["ik14"]),
            (by_std, r["std_ik14"]),
            (by_flat, r["flat_smi"]),
            (by_mr, r["mr"]),
        ):
            if key:
                if key in d_map:
                    union(d_map[key], i)
                else:
                    d_map[key] = i

    # Pairwise stereo-blind ECFP4 >= 0.40
    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        for off, s in enumerate(sims):
            if s >= 0.40:
                union(i, i + 1 + off)

    roots = [find(i) for i in range(n)]
    uniq = {r: cid for cid, r in enumerate(sorted(set(roots)))}
    return np.array([uniq[r] for r in roots], dtype=np.int64)


def verify_cross_split_disjointness(
    split_records: Dict[str, List[dict]],
    excl: Dict[str, object],
) -> Dict[str, object]:
    """Hard verification of zero overlap across all splits and against the exclusion universe."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    split_names = sorted(split_records.keys())
    split_fps: Dict[str, list] = {}
    split_ik: Dict[str, set] = {}
    split_std: Dict[str, set] = {}
    split_flat: Dict[str, set] = {}
    split_mr: Dict[str, set] = {}
    split_comp: Dict[str, set] = {}

    for sp in split_names:
        recs = split_records[sp]
        split_fps[sp] = [gen.GetFingerprint(Chem.MolFromSmiles(r["flat_smi"])) for r in recs]
        split_ik[sp] = {r["ik14"] for r in recs}
        split_std[sp] = {r["std_ik14"] for r in recs if r["std_ik14"]}
        split_flat[sp] = {r["flat_smi"] for r in recs}
        split_mr[sp] = {r["mr"] for r in recs if r["mr"]}
        split_comp[sp] = {int(r["comp_id"]) for r in recs}

        # Exclusion checks
        require(len(split_ik[sp] & excl["ik14"]) == 0, f"Exclusion ik14 leak in {sp}")
        require(len(split_std[sp] & excl["ik14"]) == 0, f"Exclusion std_ik14 leak in {sp}")
        require(len(split_flat[sp] & excl["flat_smi"]) == 0, f"Exclusion flat_smi leak in {sp}")
        require(len(split_mr[sp] & excl["multiring"]) == 0, f"Exclusion multiring Murcko leak in {sp}")

    max_cross_ecfp4 = {}
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            require(len(split_ik[s1] & split_ik[s2]) == 0, f"ik14 leak: {s1} vs {s2}")
            require(len(split_std[s1] & split_std[s2]) == 0, f"std_ik14 leak: {s1} vs {s2}")
            require(len(split_flat[s1] & split_flat[s2]) == 0, f"flat_smi leak: {s1} vs {s2}")
            require(len(split_mr[s1] & split_mr[s2]) == 0, f"multiring Murcko leak: {s1} vs {s2}")
            require(len(split_comp[s1] & split_comp[s2]) == 0, f"comp_id leak: {s1} vs {s2}")
            mx = 0.0
            for fp in split_fps[s1]:
                if split_fps[s2]:
                    cur = max(DataStructs.BulkTanimotoSimilarity(fp, split_fps[s2]))
                    if cur > mx:
                        mx = float(cur)
            require(mx < 0.40, f"ECFP4 >= 0.40 leak between {s1} and {s2}: max={mx:.4f}")
            max_cross_ecfp4[f"{s1}_vs_{s2}"] = round(mx, 6)

    # Also log monocyclic shared Murcko cores between A and B transparently (Protocol Sec. 2.3)
    def _mono_cores(recs: List[dict]) -> set:
        out = set()
        for r in recs:
            m = Chem.MolFromSmiles(r["flat_smi"])
            sc = MurckoScaffold.GetScaffoldForMol(m)
            if sc is not None and sc.GetNumAtoms() > 0 and sc.GetRingInfo().NumRings() == 1:
                out.add(Chem.MolToSmiles(sc, isomericSmiles=False, canonical=True))
        return out

    mono_A_cal = _mono_cores(split_records.get("A_cal", []))
    mono_A_anc = _mono_cores(split_records.get("A_anchor", []))
    mono_B = _mono_cores(split_records.get("B_test", []))

    return {
        "max_cross_ecfp4": max_cross_ecfp4,
        "shared_monocyclic_cores_A_cal_vs_B_test": sorted(mono_A_cal & mono_B),
        "shared_monocyclic_cores_A_anchor_vs_B_test": sorted(mono_A_anc & mono_B),
    }


def _stack_feature_dict(feat_list: List[Dict[str, np.ndarray]], prefix: str) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    keys = sorted(k for k in feat_list[0].keys() if not k.startswith("_"))
    for k in keys:
        arr = np.stack([f[k] for f in feat_list], axis=0)
        if k in ("Blind_2D_ap", "Blind_2D_tt"):
            arr = arr.astype(np.uint8)
        else:
            arr = arr.astype(np.float64)
        out[f"{prefix}__{k}"] = arr
    return out


def build_cohorts(
    workers: int = 6,
    max_shards: Optional[int] = None,
    woven_archive: Optional[Path] = None,
) -> Dict[str, object]:
    """Run complete outcome-blind M3D-22 cohort construction and save cohort_bundle.npz + cohort_lock.json."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    input_entries, sources = verify_stereo3d_inputs()
    print("[1/5] Verified stereo3d_inputs.sha256 (19 files) & stereo3d_sources.json.", flush=True)

    excl_freeze_path = OUT_DIR / "exclusion_universe.json.gz"
    excl = build_complete_exclusion_universe(
        woven_archive=woven_archive, workers=workers, freeze_path=excl_freeze_path
    )
    excl_freeze_sha = digest(excl_freeze_path)
    print(
        f"[2/5] Built comprehensive exclusion universe: total_ik14={excl['n_ik14']} "
        f"(historical={excl['historical_ik14_n']}, dev_shards={excl['dev_ik14_n']}), "
        f"flat_smi={excl['n_flat_smi']}, multiring={excl['n_multiring']}",
        flush=True,
    )

    mined = mine_untouched_shards(sources, excl, max_shards=max_shards, workers=workers)
    pool_A = mined["pool_A"]
    pool_B = mined["pool_B"]
    pool_C = mined["pool_C"]
    print(f"[3/5] Scanned {len(mined['scanned_shards'])} untouched shards ({mined['total_rows_scanned']} rows).", flush=True)

    # Assemble & strictly exclusion-filter unique connectivity candidate nodes
    # Compute exact (ik14, std_ik14, multiring Murcko) on all pairs and top deterministic anchor pools
    node_map: Dict[str, dict] = {}
    post_scan_excl = Counter()

    def _register(flat_smi: str, raw_rec: dict, role: str, payload: dict) -> None:
        if flat_smi not in node_map:
            enriched = _enrich_and_filter_node(flat_smi, raw_rec, excl)
            if enriched is None:
                post_scan_excl[role] += 1
                return
            node_map[flat_smi] = {
                "flat_smi": flat_smi,
                "ik14": enriched["ik14"],
                "std_ik14": enriched["std_ik14"],
                "mr": enriched["mr"],
                "roles": {},
            }
        node_map[flat_smi]["roles"][role] = payload

    # All Cohort B pairs (capped to top 5000 by deterministic hash if huge)
    b_pair_keys = [k for k, r in pool_B.items() if "cis" in r["labels"] and "trans" in r["labels"]]
    b_pair_keys.sort(key=lambda s: _sha256_str(f"M3D-22/B/pool|{s}"))
    for flat_smi in b_pair_keys[:5000]:
        r = pool_B[flat_smi]
        _register(
            flat_smi,
            r,
            "B_pair",
            {
                "pos_smi": _pick_canonical_iso(r["labels"]["trans"], "M3D-22/B/pos"),
                "neg_smi": _pick_canonical_iso(r["labels"]["cis"], "M3D-22/B/neg"),
                "ring_size": r["meta"]["ring_size"],
                "ring_dist": r["meta"]["ring_dist"],
            },
        )

    # All Cohort A pairs + top 7000 E and 7000 Z clean anchor singletons
    a_pair_keys = [k for k, r in pool_A.items() if "E" in r["labels"] and "Z" in r["labels"]]
    a_pair_keys.sort(key=lambda s: _sha256_str(f"M3D-22/A/pool|{s}"))
    for flat_smi in a_pair_keys:
        r = pool_A[flat_smi]
        _register(
            flat_smi,
            r,
            "A_pair",
            {
                "pos_smi": _pick_canonical_iso(r["labels"]["E"], "M3D-22/A/pos"),
                "neg_smi": _pick_canonical_iso(r["labels"]["Z"], "M3D-22/A/neg"),
                "has_b_ring_motif": bool(r["meta"].get("has_b_ring_motif", False)),
            },
        )
    a_e_keys = [
        k for k, r in pool_A.items()
        if "E" in r["labels"] and "Z" not in r["labels"] and not r["meta"].get("has_b_ring_motif", False)
    ]
    a_z_keys = [
        k for k, r in pool_A.items()
        if "Z" in r["labels"] and "E" not in r["labels"] and not r["meta"].get("has_b_ring_motif", False)
    ]
    a_e_keys.sort(key=lambda s: _sha256_str(f"M3D-22/A/ancE_ord|{s}"))
    a_z_keys.sort(key=lambda s: _sha256_str(f"M3D-22/A/ancZ_ord|{s}"))
    for flat_smi in a_e_keys[:7000]:
        r = pool_A[flat_smi]
        _register(flat_smi, r, "A_anchor_E", {"iso_smi": _pick_canonical_iso(r["labels"]["E"], "M3D-22/A/ancE")})
    for flat_smi in a_z_keys[:7000]:
        r = pool_A[flat_smi]
        _register(flat_smi, r, "A_anchor_Z", {"iso_smi": _pick_canonical_iso(r["labels"]["Z"], "M3D-22/A/ancZ")})

    # Top 4500 Cohort C pairs + top 4000 R and 4000 S anchor singletons
    c_pair_keys = [k for k, r in pool_C.items() if "R" in r["labels"] and "S" in r["labels"]]
    c_pair_keys.sort(key=lambda s: _sha256_str(f"M3D-22/C/pair_ord|{s}"))
    for flat_smi in c_pair_keys[:4500]:
        r = pool_C[flat_smi]
        _register(
            flat_smi,
            r,
            "C_pair",
            {
                "pos_smi": _pick_canonical_iso(r["labels"]["R"], "M3D-22/C/pos"),
                "neg_smi": _pick_canonical_iso(r["labels"]["S"], "M3D-22/C/neg"),
            },
        )
    c_r_keys = [k for k, r in pool_C.items() if "R" in r["labels"] and "S" not in r["labels"]]
    c_s_keys = [k for k, r in pool_C.items() if "S" in r["labels"] and "R" not in r["labels"]]
    c_r_keys.sort(key=lambda s: _sha256_str(f"M3D-22/C/ancR_ord|{s}"))
    c_s_keys.sort(key=lambda s: _sha256_str(f"M3D-22/C/ancS_ord|{s}"))
    for flat_smi in c_r_keys[:4000]:
        r = pool_C[flat_smi]
        _register(flat_smi, r, "C_anchor_R", {"iso_smi": _pick_canonical_iso(r["labels"]["R"], "M3D-22/C/ancR")})
    for flat_smi in c_s_keys[:4000]:
        r = pool_C[flat_smi]
        _register(flat_smi, r, "C_anchor_S", {"iso_smi": _pick_canonical_iso(r["labels"]["S"], "M3D-22/C/ancS")})
    print(f"      Enriched & exclusion-filtered {len(node_map)} candidate nodes (post-scan excl={dict(post_scan_excl)}).", flush=True)
    require(len(post_scan_excl) == 0, f"Expected 0 post-scan exclusions (all exclusions enforced pre-stopping), got {dict(post_scan_excl)}")

    # --- Helper: fast exact stereo-blind ECFP4 + exact-key cross-split exclusion filter ---
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)

    def _get_fp(node: dict):
        fp = node.get("_fp")
        if fp is None:
            m = Chem.MolFromSmiles(node["flat_smi"])
            require(m is not None, f"Invalid flat_smi: {node['flat_smi']}")
            fp = fp_gen.GetFingerprint(m)
            node["_fp"] = fp
        return fp

    def _filter_disjoint(cands: List[dict], forbidden_nodes: Sequence[dict]) -> List[dict]:
        """Keep strictly candidates with zero ik14/std_ik14/flat_smi/multiring overlap and ECFP4 < 0.40 to forbidden_nodes."""
        if not forbidden_nodes:
            return list(cands)
        f_ik = {n["ik14"] for n in forbidden_nodes}
        f_std = {n["std_ik14"] for n in forbidden_nodes if n["std_ik14"]}
        f_flat = {n["flat_smi"] for n in forbidden_nodes}
        f_mr = {n["mr"] for n in forbidden_nodes if n["mr"]}
        f_fps = [_get_fp(n) for n in forbidden_nodes]
        kept = []
        for n in cands:
            if n["ik14"] in f_ik or n["flat_smi"] in f_flat:
                continue
            if n["std_ik14"] and n["std_ik14"] in f_std:
                continue
            if n["mr"] and n["mr"] in f_mr:
                continue
            fp = _get_fp(n)
            if f_fps and max(DataStructs.BulkTanimotoSimilarity(fp, f_fps)) >= 0.40:
                continue
            kept.append(n)
        return kept

    attrition: Dict[str, Counter] = defaultdict(Counter)

    def _run_pair_pool(
        cands: List[dict],
        role: str,
        cohort: str,
        pos_lbl: str,
        neg_lbl: str,
        target_n: int,
        seed_ns: str = "M3D-22/conf/v1",
        max_per_comp: Optional[int] = None,
        forbid_b_motif: bool = False,
        min_self_ecfp_disjoint: bool = False,
    ) -> Tuple[List[dict], List[dict]]:
        selected_recs: List[dict] = []
        selected_feats: List[dict] = []
        selected_fps = []
        comp_counts: Counter = Counter()
        batch_size = max(workers * 4, 24)
        cursor = 0
        filtered = [
            n
            for n in cands
            if (not forbid_b_motif or not n["roles"][role].get("has_b_ring_motif", False))
        ]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            while len(selected_recs) < target_n and cursor < len(filtered):
                batch_nodes = filtered[cursor : cursor + batch_size]
                cursor += len(batch_nodes)
                # Pre-skip candidates that would exceed max_per_comp or self-diversity cap before embedding
                active_nodes = []
                for n in batch_nodes:
                    if max_per_comp is not None and comp_counts[n.get("comp_id", -1)] >= max_per_comp:
                        continue
                    active_nodes.append(n)
                if not active_nodes:
                    continue
                tasks = [
                    (
                        n["flat_smi"],
                        n["roles"][role]["pos_smi"],
                        n["roles"][role]["neg_smi"],
                        cohort,
                        pos_lbl,
                        neg_lbl,
                        seed_ns,
                    )
                    for n in active_nodes
                ]
                results = list(ex.map(_worker_pair, tasks))
                for n, (_, status, feat_dict) in zip(active_nodes, results):
                    if len(selected_recs) >= target_n:
                        break
                    if max_per_comp is not None and comp_counts[n.get("comp_id", -1)] >= max_per_comp:
                        continue
                    if min_self_ecfp_disjoint and selected_fps:
                        fp = _get_fp(n)
                        if max(DataStructs.BulkTanimotoSimilarity(fp, selected_fps)) >= 0.40:
                            continue
                    attrition[f"{cohort}_{role}"][status] += 1
                    if status == "ok" and feat_dict is not None:
                        selected_recs.append(n)
                        selected_feats.append(feat_dict)
                        comp_counts[n.get("comp_id", -1)] += 1
                        if min_self_ecfp_disjoint:
                            selected_fps.append(_get_fp(n))
        return selected_recs, selected_feats

    def _run_anchor_pool(
        cands: List[dict],
        role: str,
        cohort: str,
        label: str,
        target_n: int,
    ) -> Tuple[List[dict], List[Dict[str, np.ndarray]]]:
        selected_recs: List[dict] = []
        selected_feats: List[Dict[str, np.ndarray]] = []
        batch_size = max(workers * 8, 48)
        cursor = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            while len(selected_recs) < target_n and cursor < len(cands):
                batch_nodes = cands[cursor : cursor + batch_size]
                cursor += len(batch_nodes)
                tasks = [
                    (n["flat_smi"], n["roles"][role]["iso_smi"], cohort, label)
                    for n in batch_nodes
                ]
                results = list(ex.map(_worker_anchor, tasks))
                for n, (_, status, feat_dict) in zip(batch_nodes, results):
                    if len(selected_recs) >= target_n:
                        break
                    attrition[f"{cohort}_{role}"][status] += 1
                    if status == "ok" and feat_dict is not None:
                        selected_recs.append(n)
                        selected_feats.append(feat_dict)
        return selected_recs, selected_feats

    # --- 1. Cohort A pairs -> Calibration & Held-Out Test (mutually ECFP4 < 0.40 singleton A_cal shatters aliphatic bridge chains!) ---
    a_pair_nodes = [node_map[k] for k in sorted(node_map.keys()) if "A_pair" in node_map[k]["roles"]]
    a_pair_nodes.sort(key=lambda n: _sha256_str(f"M3D-22/A/pair_ord|{n['flat_smi']}"))
    print(f"[4/5] Selecting mutually ECFP4<0.40 Cohort A cal & disjoint Cohort A test from {len(a_pair_nodes)} pairs...", flush=True)
    print(f"[5/5] Generating K={K_CONF} converged MMFF94 conformers (workers={workers})...", flush=True)

    # First select TARGET_A_CAL (200) clean, mutually ECFP4 < 0.40 singleton calibration pairs (zero Cohort B motifs!)
    A_cal_recs, A_cal_feats = _run_pair_pool(
        a_pair_nodes,
        "A_pair",
        "A",
        "E",
        "Z",
        TARGET_A_CAL,
        forbid_b_motif=True,
        min_self_ecfp_disjoint=True,
    )
    require(180 <= len(A_cal_recs) <= 240, f"Cohort A cal out of window [180,240]: {len(A_cal_recs)}")

    # Strictly filter remaining A_pairs to ECFP4 < 0.40 (plus exact keys/murcko) against ALL of A_cal!
    a_test_cands = _filter_disjoint(a_pair_nodes, A_cal_recs)
    # First select mutually ECFP4 < 0.40 singleton test pairs, then fill remaining up to TARGET_A_TEST from clean small components!
    A_test_recs, A_test_feats = _run_pair_pool(
        a_test_cands,
        "A_pair",
        "A",
        "E",
        "Z",
        TARGET_A_TEST,
        min_self_ecfp_disjoint=True,
    )
    if len(A_test_recs) < TARGET_A_TEST:
        used_f = {r["flat_smi"] for r in A_test_recs}
        rem = [n for n in a_test_cands if n["flat_smi"] not in used_f]
        extra_r, extra_f = _run_pair_pool(
            rem, "A_pair", "A", "E", "Z", TARGET_A_TEST - len(A_test_recs), min_self_ecfp_disjoint=False
        )
        A_test_recs.extend(extra_r)
        A_test_feats.extend(extra_f)

    require(len(A_test_recs) >= 240, f"Cohort A test too small: {len(A_test_recs)} (cands={len(a_test_cands)})")
    print(
        f"      Cohort A cal={len(A_cal_recs)}, test={len(A_test_recs)} (from {len(a_test_cands)} cal-disjoint cands).",
        flush=True,
    )

    # Independent-seed 4-conformer sensitivity replicate on first 60 Cohort A test pairs
    indep_n = min(TARGET_A_INDEP_SEED_N, len(A_test_recs))
    indep_recs, indep_feats = _run_pair_pool(
        A_test_recs[:indep_n],
        "A_pair",
        "A",
        "E",
        "Z",
        indep_n,
        seed_ns="M3D-22/conf_indep_v1",
    )
    print(f"      Cohort A indep-seed replicate: {len(indep_recs)}/{indep_n} converged.", flush=True)

    # --- 2. Cohort B (Ring cis/trans, zero calibration, strictly ECFP4 < 0.40 to A_cal & A_test!) ---
    b_raw_nodes = [node_map[k] for k in sorted(node_map.keys()) if "B_pair" in node_map[k]["roles"]]
    b_clean_nodes = _filter_disjoint(b_raw_nodes, A_cal_recs + A_test_recs)
    # Stratify round-robin across the 5 feasible (ring_size, ring_dist) cells deterministically
    b_cells: Dict[Tuple[int, int], List[dict]] = defaultdict(list)
    for n in b_clean_nodes:
        cell = (n["roles"]["B_pair"]["ring_size"], n["roles"]["B_pair"]["ring_dist"])
        b_cells[cell].append(n)
    for cell in b_cells:
        b_cells[cell].sort(key=lambda n: _sha256_str(f"M3D-22/B/node|{n['flat_smi']}"))
    b_ordered: List[dict] = []
    cell_keys = sorted(b_cells.keys())
    idx_per_cell = {c: 0 for c in cell_keys}
    while True:
        prog = False
        for c in cell_keys:
            if idx_per_cell[c] < len(b_cells[c]):
                b_ordered.append(b_cells[c][idx_per_cell[c]])
                idx_per_cell[c] += 1
                prog = True
        if not prog:
            break

    # First pass: strictly diverse independent components (ECFP4 < 0.40 between B_test pairs!)
    B_test_recs, B_test_feats = _run_pair_pool(
        b_ordered, "B_pair", "B", "trans", "cis", TARGET_B_TEST, min_self_ecfp_disjoint=True
    )
    if len(B_test_recs) < TARGET_B_TEST:
        used_f = {r["flat_smi"] for r in B_test_recs}
        rem = [n for n in b_ordered if n["flat_smi"] not in used_f]
        extra_r, extra_f = _run_pair_pool(rem, "B_pair", "B", "trans", "cis", TARGET_B_TEST - len(B_test_recs))
        B_test_recs.extend(extra_r)
        B_test_feats.extend(extra_f)
    require(len(B_test_recs) >= 120, f"Too few Cohort B pairs converged: {len(B_test_recs)}")
    print(f"      Cohort B test: {len(B_test_recs)} pairs (from {len(b_clean_nodes)} A-disjoint candidates).", flush=True)

    # --- 3. Cohort A Unlabeled Anchor Bath (1200 E + 1200 Z, strictly ECFP4 < 0.40 to A_cal, A_test, B_test!) ---
    forbid_for_A_anc = A_cal_recs + A_test_recs + B_test_recs
    a_anc_E_raw = [node_map[k] for k in sorted(node_map.keys()) if "A_anchor_E" in node_map[k]["roles"]]
    a_anc_Z_raw = [node_map[k] for k in sorted(node_map.keys()) if "A_anchor_Z" in node_map[k]["roles"]]
    a_anc_E_raw.sort(key=lambda n: _sha256_str(f"M3D-22/A/ancE_ord|{n['flat_smi']}"))
    a_anc_Z_raw.sort(key=lambda n: _sha256_str(f"M3D-22/A/ancZ_ord|{n['flat_smi']}"))
    a_anc_E_cands = _filter_disjoint(a_anc_E_raw, forbid_for_A_anc)
    a_anc_Z_cands = _filter_disjoint(a_anc_Z_raw, forbid_for_A_anc)

    A_anc_E_recs, A_anc_E_feats = _run_anchor_pool(a_anc_E_cands, "A_anchor_E", "A", "E", TARGET_A_ANCHOR // 2)
    A_anc_Z_recs, A_anc_Z_feats = _run_anchor_pool(a_anc_Z_cands, "A_anchor_Z", "A", "Z", TARGET_A_ANCHOR // 2)
    A_anc_recs = A_anc_E_recs + A_anc_Z_recs
    A_anc_feats = A_anc_E_feats + A_anc_Z_feats
    require(
        len(A_anc_E_recs) == TARGET_A_ANCHOR // 2 and len(A_anc_Z_recs) == TARGET_A_ANCHOR // 2,
        f"Incomplete Cohort A anchors: E={len(A_anc_E_recs)}, Z={len(A_anc_Z_recs)} "
        f"(cands E={len(a_anc_E_cands)}, Z={len(a_anc_Z_cands)})",
    )
    A_anc_labels = np.array([1] * len(A_anc_E_recs) + [-1] * len(A_anc_Z_recs), dtype=np.int8)
    print(f"      Cohort A anchors: {len(A_anc_E_recs)} E + {len(A_anc_Z_recs)} Z = {len(A_anc_recs)}.", flush=True)

    # --- 4. Cohort C (Chiral R/S Secondary Ledger, strictly ECFP4 < 0.40 to ALL A/B splits & across C splits!) ---
    forbid_AB = A_cal_recs + A_test_recs + B_test_recs + A_anc_recs
    c_pair_raw = [node_map[k] for k in sorted(node_map.keys()) if "C_pair" in node_map[k]["roles"]]
    c_pair_raw.sort(key=lambda n: _sha256_str(f"M3D-22/C/pair_ord|{n['flat_smi']}"))
    c_pair_clean = _filter_disjoint(c_pair_raw, forbid_AB)

    # Select C_cal (180 self-diverse pairs), then C_test (240 self-diverse pairs disjoint from C_cal!)
    C_cal_recs, C_cal_feats = _run_pair_pool(
        c_pair_clean, "C_pair", "C", "R", "S", TARGET_C_CAL, min_self_ecfp_disjoint=True
    )
    c_test_clean = _filter_disjoint(c_pair_clean, C_cal_recs)
    C_test_recs, C_test_feats = _run_pair_pool(
        c_test_clean, "C_pair", "C", "R", "S", TARGET_C_TEST, min_self_ecfp_disjoint=True
    )
    require(
        len(C_cal_recs) == TARGET_C_CAL and len(C_test_recs) == TARGET_C_TEST,
        f"Incomplete Cohort C pairs: cal={len(C_cal_recs)}, test={len(C_test_recs)}",
    )

    forbid_for_C_anc = forbid_AB + C_cal_recs + C_test_recs
    c_anc_R_raw = [node_map[k] for k in sorted(node_map.keys()) if "C_anchor_R" in node_map[k]["roles"]]
    c_anc_S_raw = [node_map[k] for k in sorted(node_map.keys()) if "C_anchor_S" in node_map[k]["roles"]]
    c_anc_R_raw.sort(key=lambda n: _sha256_str(f"M3D-22/C/ancR_ord|{n['flat_smi']}"))
    c_anc_S_raw.sort(key=lambda n: _sha256_str(f"M3D-22/C/ancS_ord|{n['flat_smi']}"))
    c_anc_R_cands = _filter_disjoint(c_anc_R_raw, forbid_for_C_anc)
    c_anc_S_cands = _filter_disjoint(c_anc_S_raw, forbid_for_C_anc)

    C_anc_R_recs, C_anc_R_feats = _run_anchor_pool(c_anc_R_cands, "C_anchor_R", "C", "R", TARGET_C_ANCHOR // 2)
    C_anc_S_recs, C_anc_S_feats = _run_anchor_pool(c_anc_S_cands, "C_anchor_S", "C", "S", TARGET_C_ANCHOR // 2)
    C_anc_recs = C_anc_R_recs + C_anc_S_recs
    C_anc_feats = C_anc_R_feats + C_anc_S_feats
    require(
        len(C_anc_R_recs) == TARGET_C_ANCHOR // 2 and len(C_anc_S_recs) == TARGET_C_ANCHOR // 2,
        f"Incomplete Cohort C anchors: R={len(C_anc_R_recs)}, S={len(C_anc_S_recs)}",
    )
    C_anc_labels = np.array([1] * len(C_anc_R_recs) + [-1] * len(C_anc_S_recs), dtype=np.int8)
    print(
        f"      Cohort C anchors={len(C_anc_recs)}, cal={len(C_cal_recs)}, test={len(C_test_recs)}.",
        flush=True,
    )

    # --- FINAL JOINT STRUCTURAL UNION-FIND ON ALL SELECTED MOLECULES ACROSS ALL 7 SPLITS ---
    split_records = {
        "A_anchor": A_anc_recs,
        "A_cal": A_cal_recs,
        "A_test": A_test_recs,
        "B_test": B_test_recs,
        "C_anchor": C_anc_recs,
        "C_cal": C_cal_recs,
        "C_test": C_test_recs,
    }
    all_selected_nodes = [r for sp in sorted(split_records.keys()) for r in split_records[sp]]
    final_comp_ids = build_joint_components(all_selected_nodes)
    for n, cid in zip(all_selected_nodes, final_comp_ids):
        n["comp_id"] = int(cid)
    comp_sizes = Counter(int(c) for c in final_comp_ids)
    all_nodes = all_selected_nodes
    print(
        f"      FINAL joint union-find ({len(all_selected_nodes)} selected molecules across 7 splits): "
        f"total_components={len(comp_sizes)}, top5_sizes={comp_sizes.most_common(5)}",
        flush=True,
    )

    # --- Hard Disjointness & Exact Symmetry Invariant Audits ---
    disjoint_report = verify_cross_split_disjointness(split_records, excl)

    # Verify exact 0.0 Blind_2D & desc_15d pair difference on ALL pairs across A, B, C!
    sym_audit: Dict[str, float] = {}
    for pname, plist, pkey, nkey in (
        ("A_cal", A_cal_feats, "pos", "neg"),
        ("A_test", A_test_feats, "pos", "neg"),
        ("B_test", B_test_feats, "pos", "neg"),
        ("C_cal_mir", C_cal_feats, "pos_mir", "neg_mir"),
        ("C_test_mir", C_test_feats, "pos_mir", "neg_mir"),
        ("C_test_ind", C_test_feats, "pos_ind", "neg_ind"),
    ):
        max_b2d = 0.0
        max_d15 = 0.0
        for f in plist:
            for bk in ("Blind_2D_ap", "Blind_2D_tt", "Blind_2D_ph", "Blind_2D_mo"):
                max_b2d = max(max_b2d, float(np.max(np.abs(f[pkey][bk].astype(np.float64) - f[nkey][bk].astype(np.float64)))))
            max_d15 = max(max_d15, float(np.max(np.abs(f[pkey]["desc_15d"] - f[nkey]["desc_15d"]))))
        require(max_b2d <= 1e-12, f"Nonzero Blind_2D pair diff in {pname}: {max_b2d}")
        require(max_d15 <= 1e-12, f"Nonzero desc_15d pair diff in {pname}: {max_d15}")
        sym_audit[f"{pname}_max_blind2d_diff"] = max_b2d
        sym_audit[f"{pname}_max_desc15_diff"] = max_d15

    # Exact Cohort C mirror parity & reflection oddness audit
    for cname, plist in (("C_cal_mir", C_cal_feats), ("C_test_mir", C_test_feats)):
        max_e3 = max(
            float(np.max(np.abs(f["pos_mir"][ch] - f["neg_mir"][ch])))
            for f in plist
            for ch in ("R3D_EffRes", "Spec3D_BurgHeat", "Shape3D_Fold", "Rg_only", "R3_shell3_only")
        )
        max_odd = max(
            float(np.max(np.abs(f["pos_mir"]["Chiral3D_Clifford"] + f["neg_mir"]["Chiral3D_Clifford"])))
            for f in plist
        )
        require(max_e3 <= 1e-12, f"Nonzero E(3) mirror diff in {cname}: {max_e3}")
        require(max_odd <= 1e-12, f"Nonzero chiral oddness residual in {cname}: {max_odd}")
        sym_audit[f"{cname}_max_e3_mirror_diff"] = max_e3
        sym_audit[f"{cname}_max_chiral_odd_residual"] = max_odd

    # Pack NPZ bundle cleanly
    npz_data: Dict[str, np.ndarray] = {}
    npz_data.update(_stack_feature_dict(A_anc_feats, "A_anchor"))
    npz_data["A_anchor__labels"] = A_anc_labels
    npz_data["A_anchor__groups"] = np.array([r["comp_id"] for r in A_anc_recs], dtype=np.int64)

    npz_data.update(_stack_feature_dict([f["pos"] for f in A_cal_feats], "A_cal_pos"))
    npz_data.update(_stack_feature_dict([f["neg"] for f in A_cal_feats], "A_cal_neg"))
    npz_data["A_cal__groups"] = np.array([r["comp_id"] for r in A_cal_recs], dtype=np.int64)

    npz_data.update(_stack_feature_dict([f["pos"] for f in A_test_feats], "A_test_pos"))
    npz_data.update(_stack_feature_dict([f["neg"] for f in A_test_feats], "A_test_neg"))
    npz_data["A_test__groups"] = np.array([r["comp_id"] for r in A_test_recs], dtype=np.int64)

    indep_idx_map = {r["flat_smi"]: i for i, r in enumerate(A_test_recs)}
    npz_data["A_test_indep__idx"] = np.array([indep_idx_map[r["flat_smi"]] for r in indep_recs], dtype=np.int64)
    npz_data.update(_stack_feature_dict([f["pos"] for f in indep_feats], "A_test_indep_pos"))
    npz_data.update(_stack_feature_dict([f["neg"] for f in indep_feats], "A_test_indep_neg"))

    npz_data.update(_stack_feature_dict([f["pos"] for f in B_test_feats], "B_test_pos"))
    npz_data.update(_stack_feature_dict([f["neg"] for f in B_test_feats], "B_test_neg"))
    npz_data["B_test__groups"] = np.array([r["comp_id"] for r in B_test_recs], dtype=np.int64)
    npz_data["B_test__ring_size"] = np.array([r["roles"]["B_pair"]["ring_size"] for r in B_test_recs], dtype=np.int32)
    npz_data["B_test__ring_dist"] = np.array([r["roles"]["B_pair"]["ring_dist"] for r in B_test_recs], dtype=np.int32)

    npz_data.update(_stack_feature_dict(C_anc_feats, "C_anchor"))
    npz_data["C_anchor__labels"] = C_anc_labels
    npz_data["C_anchor__groups"] = np.array([r["comp_id"] for r in C_anc_recs], dtype=np.int64)

    npz_data.update(_stack_feature_dict([f["pos_mir"] for f in C_cal_feats], "C_cal_mir_pos"))
    npz_data.update(_stack_feature_dict([f["neg_mir"] for f in C_cal_feats], "C_cal_mir_neg"))
    npz_data.update(_stack_feature_dict([f["pos_ind"] for f in C_cal_feats], "C_cal_ind_pos"))
    npz_data.update(_stack_feature_dict([f["neg_ind"] for f in C_cal_feats], "C_cal_ind_neg"))
    npz_data["C_cal__groups"] = np.array([r["comp_id"] for r in C_cal_recs], dtype=np.int64)

    npz_data.update(_stack_feature_dict([f["pos_mir"] for f in C_test_feats], "C_test_mir_pos"))
    npz_data.update(_stack_feature_dict([f["neg_mir"] for f in C_test_feats], "C_test_mir_neg"))
    npz_data.update(_stack_feature_dict([f["pos_ind"] for f in C_test_feats], "C_test_ind_pos"))
    npz_data.update(_stack_feature_dict([f["neg_ind"] for f in C_test_feats], "C_test_ind_neg"))
    npz_data["C_test__groups"] = np.array([r["comp_id"] for r in C_test_recs], dtype=np.int64)

    bundle_path = OUT_DIR / "cohort_bundle.npz"
    np.savez_compressed(bundle_path, **npz_data)
    bundle_sha = digest(bundle_path)

    # Stratified B cell counts
    b_cell_counts = Counter(
        f"r{r['roles']['B_pair']['ring_size']}_d{r['roles']['B_pair']['ring_dist']}" for r in B_test_recs
    )

    def _split_seal(recs: List[dict]) -> dict:
        c_cnts = Counter(r["comp_id"] for r in recs)
        return {
            "n": len(recs),
            "n_components": len(c_cnts),
            "max_component_size": max(c_cnts.values()) if c_cnts else 0,
            "ik14_sha256": _sorted_keys_sha([r["ik14"] for r in recs]),
            "flat_smi_sha256": _sorted_keys_sha([r["flat_smi"] for r in recs]),
            "ordered_flat_sha256": hashlib.sha256(
                ("\n".join(r["flat_smi"] for r in recs) + "\n").encode("utf-8")
            ).hexdigest(),
        }

    def _dup_rate(feat_dicts: Sequence[Dict[str, np.ndarray]]) -> dict:
        vals = [float(d["_min_conf_d3_diff"][0]) for d in feat_dicts if "_min_conf_d3_diff" in d]
        n_dup = sum(1 for v in vals if v < 1e-4)
        return {
            "n_mols": len(vals),
            "n_with_near_dup_lt_1e4A": n_dup,
            "near_dup_rate": round(n_dup / max(len(vals), 1), 6),
        }

    conf_diversity = {
        "A_anchor": _dup_rate(A_anc_feats),
        "A_cal": _dup_rate([f["pos"] for f in A_cal_feats] + [f["neg"] for f in A_cal_feats]),
        "A_test": _dup_rate([f["pos"] for f in A_test_feats] + [f["neg"] for f in A_test_feats]),
        "B_test": _dup_rate([f["pos"] for f in B_test_feats] + [f["neg"] for f in B_test_feats]),
        "C_anchor": _dup_rate(C_anc_feats),
        "C_cal_ind": _dup_rate([f["pos_ind"] for f in C_cal_feats] + [f["neg_ind"] for f in C_cal_feats]),
        "C_test_ind": _dup_rate([f["pos_ind"] for f in C_test_feats] + [f["neg_ind"] for f in C_test_feats]),
    }

    lock_doc = {
        "study_id": "M3D-22",
        "run_id": "stereo3d01",
        "amendment_id": "M3D-22-AMEND-V1",
        "outcome_blind": True,
        "rdkit_version": Chem.rdBase.rdkitVersion,
        "inputs_manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "sources_sha256": EXPECTED_SOURCES_SHA256,
        "amendment_sources_sha256": digest(AMEND_SOURCES_PATH),
        "cohort_bundle_rel": "results/molecular_3d_reconstructed/stereo3d01/cohort_bundle.npz",
        "cohort_bundle_sha256": bundle_sha,
        "exclusion_universe_rel": "results/molecular_3d_reconstructed/stereo3d01/exclusion_universe.json.gz",
        "exclusion_universe_sha256": excl_freeze_sha,
        "exclusion_universe": {
            "m3d01_20_sha256": excl["m3d01_20_sha256"],
            "hist_m2d_keys_n": excl["hist_m2d_keys_n"],
            "hist_m2d_scaf_n": excl["hist_m2d_scaf_n"],
            "historical_ik14_n": excl["historical_ik14_n"],
            "historical_ik14_sha256": excl["historical_ik14_sha256"],
            "dev_shards": excl["dev_shards"],
            "dev_ik14_n": excl["dev_ik14_n"],
            "dev_ik14_sha256": excl["dev_ik14_sha256"],
            "n_ik14": excl["n_ik14"],
            "n_flat_smi": excl["n_flat_smi"],
            "n_multiring": excl["n_multiring"],
            "ik14_sha256": excl["ik14_sha256"],
            "flat_smi_sha256": excl["flat_smi_sha256"],
            "multiring_sha256": excl["multiring_sha256"],
            "excluded_hits_during_scan": mined["excluded_hits"],
        },
        "conformer_diversity": conf_diversity,
        "scanned_shards": mined["scanned_shards"],
        "total_rows_scanned": mined["total_rows_scanned"],
        "joint_component_diagnostics": {
            "n_candidate_nodes": len(all_nodes),
            "n_total_components": len(comp_sizes),
            "top10_component_sizes": [int(sz) for _, sz in comp_sizes.most_common(10)],
        },
        "splits": {name: _split_seal(recs) for name, recs in split_records.items()},
        "cohort_A_indep_seed_n": len(indep_recs),
        "cohort_B_cell_counts": dict(sorted(b_cell_counts.items())),
        "cohort_C_mirror_src_counts": {
            "cal": dict(Counter(f["mirror_src"] for f in C_cal_feats)),
            "test": dict(Counter(f["mirror_src"] for f in C_test_feats)),
        },
        "conformer_attrition": {k: dict(v) for k, v in sorted(attrition.items())},
        "disjointness_audit": disjoint_report,
        "symmetry_audit": sym_audit,
        # Exact pair manifests (canonical flat_smi + iso_smi + comp_id) for full auditability
        "manifests": {
            "A_cal": [
                {
                    "flat_smi": r["flat_smi"],
                    "ik14": r["ik14"],
                    "comp_id": r["comp_id"],
                    "pos_smi": r["roles"]["A_pair"]["pos_smi"],
                    "neg_smi": r["roles"]["A_pair"]["neg_smi"],
                }
                for r in A_cal_recs
            ],
            "A_test": [
                {
                    "flat_smi": r["flat_smi"],
                    "ik14": r["ik14"],
                    "comp_id": r["comp_id"],
                    "pos_smi": r["roles"]["A_pair"]["pos_smi"],
                    "neg_smi": r["roles"]["A_pair"]["neg_smi"],
                }
                for r in A_test_recs
            ],
            "B_test": [
                {
                    "flat_smi": r["flat_smi"],
                    "ik14": r["ik14"],
                    "comp_id": r["comp_id"],
                    "pos_smi": r["roles"]["B_pair"]["pos_smi"],
                    "neg_smi": r["roles"]["B_pair"]["neg_smi"],
                    "ring_size": r["roles"]["B_pair"]["ring_size"],
                    "ring_dist": r["roles"]["B_pair"]["ring_dist"],
                }
                for r in B_test_recs
            ],
            "C_cal": [
                {
                    "flat_smi": r["flat_smi"],
                    "ik14": r["ik14"],
                    "comp_id": r["comp_id"],
                    "pos_smi": r["roles"]["C_pair"]["pos_smi"],
                    "neg_smi": r["roles"]["C_pair"]["neg_smi"],
                    "mirror_src": f["mirror_src"],
                }
                for r, f in zip(C_cal_recs, C_cal_feats)
            ],
            "C_test": [
                {
                    "flat_smi": r["flat_smi"],
                    "ik14": r["ik14"],
                    "comp_id": r["comp_id"],
                    "pos_smi": r["roles"]["C_pair"]["pos_smi"],
                    "neg_smi": r["roles"]["C_pair"]["neg_smi"],
                    "mirror_src": f["mirror_src"],
                }
                for r, f in zip(C_test_recs, C_test_feats)
            ],
        },
    }

    lock_path = OUT_DIR / "cohort_lock.json"
    lock_path.write_text(json.dumps(lock_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DONE! Saved {bundle_path.name} ({bundle_sha[:16]}...) and {lock_path.name}.", flush=True)
    return lock_doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Build outcome-blind M3D-22 stereo3d01 cohorts.")
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 1)))
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--woven-archive", type=Path, default=None)
    args = ap.parse_args()
    build_cohorts(workers=args.workers, max_shards=args.max_shards, woven_archive=args.woven_archive)


if __name__ == "__main__":
    main()
