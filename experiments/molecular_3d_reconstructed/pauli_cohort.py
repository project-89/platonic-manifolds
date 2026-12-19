"""M3D-20 Cohorts. Outcome-blind derivation and digest sealing for C1 (Hydration), C2 (ChEMBL ATC-1), and C3 (Contrasts)."""

from collections import Counter
import gzip
from hashlib import sha256
import json
import numpy as np

from .adapter import HERE, RESULTS, ROOT, digest, require
from .fullfield_cohort import (ALLOWED_Z, CHEMBL_PAGES, FOLDS, HIST_COHORT,
                               ORI_PANEL, SEED, _grouped_folds, _import_v11,
                               _union_find_groups)

MANIFEST = HERE / "pauli_inputs.sha256"
HYDR_FREESOLV = ROOT / "results/molecular_2d_hydration/panel/panel.json"
HYDR_EXTERNAL = ROOT / "results/molecular_2d_hydration_external/panel/panel.json"
CONTRASTS_PANEL = ROOT / "results/molecular_2d_contrasts/panel/panel.json"
CONTRASTS_QWEN = ROOT / "results/molecular_2d_contrasts/qwen.npz"
CONTRASTS_FEAT = ROOT / "results/molecular_2d_contrasts/features/features.npz"
B1_ARCHIVE = RESULTS / "fullfield01/b1_cohort_d1.json.gz"
B2_ARCHIVE = RESULTS / "fullfield01/b2_cohort_d1.json.gz"

# Outcome-blind pre-verified digests from Astra Stage-1 Co-Design
EXPECTED_C2_KEYS_SHA256 = "6d97f445f60a5c7443276f7eaf4a77645b29139b129bb0fc695c9604570ae652"
EXPECTED_C3_IDX_SHA256 = "2e40f53d99c6e3ffa909a9ce2b6d79dceebdc1626b0b8d74aa6f398ccadc7043"
EXPECTED_C3_FOLDS_SHA256 = "2894c1c3b5cbcc3617e28f7b07241836778ee258d3fc38e0ff6724e6f40e1723"

C2_MIN_CLASS = 10


def verify_pauli_inputs():
    """Verify all 21 SHA-256 digests in pauli_inputs.sha256 before any cohort derivation."""
    entries = {}
    for line in MANIFEST.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split()
        path = ROOT / rel
        actual = digest(path)
        require(actual == expected, f"M3D-20 input SHA-256 mismatch for {rel}: {actual} != {expected}")
        entries[rel] = actual
    require(len(entries) == 21, f"Expected 21 manifest entries, found {len(entries)}")
    return entries


def build_2d_e7c_channels(smiles_list):
    """Compute exact M2D-02 / E7c 2D sub-kernel matrices (fp4, fp6, maccs), combined e7c, and descriptors."""
    from rdkit import DataStructs
    from experiments.zero_nn_e7_frontier.build_e7_frozen_artifacts import compute_rdkit_physics

    phys = [compute_rdkit_physics(sm) for sm in smiles_list]

    def sim_mat(fps):
        m = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps], dtype=np.float64)
        return 0.5 * (m + m.T)

    fp4 = sim_mat([p["fp4"] for p in phys])
    fp6 = sim_mat([p["fp6"] for p in phys])
    maccs = sim_mat([p["maccs"] for p in phys])
    desc = np.stack([p["desc"] for p in phys]).astype(np.float64)
    require(np.isfinite(desc).all(), "Nonfinite RDKit descriptors in E7c channel build")
    e7c = 0.45 * fp4 + 0.25 * fp6 + 0.20 * maccs
    e7c = 0.5 * (e7c + e7c.T)
    return dict(e7c=e7c, fp4=fp4, fp6=fp6, maccs=maccs, desc=desc)


def _historical_excluded_sets():
    """Return expanded raw + standardized historical ik14 sets for A, B1, B2, and historical ChEMBL IDs."""
    from rdkit import Chem

    pe11, _, _ = _import_v11()
    hist_items = json.loads(HIST_COHORT.read_bytes())["items"]
    hist_ids = {x["chembl_id"] for x in hist_items}
    hist_ik14 = {x["ik14"] for x in hist_items}
    for x in hist_items:
        m = pe11.standardize_for_protonation(x["smiles"])
        if m is not None:
            hist_ik14.add(Chem.MolToInchiKey(m)[:14])

    ori_rows = json.loads(ORI_PANEL.read_bytes())["rows"]
    ori_ik14 = {r["ik14"] for r in ori_rows}
    for r in ori_rows:
        m = pe11.standardize_for_protonation(r["smiles"])
        if m is not None:
            ori_ik14.add(Chem.MolToInchiKey(m)[:14])

    b1_rows = json.loads(gzip.decompress(B1_ARCHIVE.read_bytes()))["rows"]
    b1_ik14 = {r["ik14"] for r in b1_rows}
    for r in b1_rows:
        m = pe11.standardize_for_protonation(r["smiles"])
        if m is not None:
            b1_ik14.add(Chem.MolToInchiKey(m)[:14])

    b2_rows = json.loads(gzip.decompress(B2_ARCHIVE.read_bytes()))["rows"]
    b2_ik14 = {r["ik14"] for r in b2_rows}
    for r in b2_rows:
        m = pe11.standardize_for_protonation(r["smiles"])
        if m is not None:
            b2_ik14.add(Chem.MolToInchiKey(m)[:14])

    return hist_ids, hist_ik14, ori_ik14, b1_ik14, b2_ik14


def _structural_novelty_against_refs(query_smiles, ref_smiles):
    """Compute exact multiring (>=2-ring) Murcko scaffold overlap and ECFP4 >= 0.40 overlap."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    ref_mols = [Chem.MolFromSmiles(s) for s in ref_smiles]
    q_mols = [Chem.MolFromSmiles(s) for s in query_smiles]
    require(all(m is not None for m in ref_mols) and all(m is not None for m in q_mols),
            "Invalid SMILES in structural novelty check")
    ref_fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in ref_mols]
    q_fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in q_mols]

    ref_multi = set()
    for m in ref_mols:
        sc = MurckoScaffold.GetScaffoldForMol(m)
        if sc.GetNumAtoms() > 0 and sc.GetRingInfo().NumRings() >= 2:
            ref_multi.add(Chem.MolToSmiles(sc))

    shared_scaf = np.zeros(len(query_smiles), dtype=bool)
    high_ecfp = np.zeros(len(query_smiles), dtype=bool)
    peak_ecfp = np.zeros(len(query_smiles), dtype=np.float64)
    for i, (m, fp) in enumerate(zip(q_mols, q_fps)):
        sc = MurckoScaffold.GetScaffoldForMol(m)
        if sc.GetNumAtoms() > 0 and sc.GetRingInfo().NumRings() >= 2:
            if Chem.MolToSmiles(sc) in ref_multi:
                shared_scaf[i] = True
        mx = float(max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps))) if ref_fps else 0.0
        peak_ecfp[i] = mx
        high_ecfp[i] = mx >= 0.40
    return shared_scaf, high_ecfp, peak_ecfp


def derive_c1_hydration():
    """Derive C1: FreeSolv (338 ref) -> External direct Henry/partition (234 test) hydration cohort."""
    _, hist_ik14, ori_ik14, b1_ik14, b2_ik14 = _historical_excluded_sets()
    prior_ik14 = hist_ik14 | ori_ik14 | b1_ik14 | b2_ik14

    fs_rows = json.loads(HYDR_FREESOLV.read_bytes())["rows"]
    ex_rows = json.loads(HYDR_EXTERNAL.read_bytes())["rows"]
    require(len(fs_rows) == 338 and len(ex_rows) == 234,
            f"Unexpected C1 sizes: FreeSolv={len(fs_rows)}, External={len(ex_rows)}")

    fs_ik = [r["ik14"] for r in fs_rows]
    ex_ik = [r["ik14"] for r in ex_rows]
    require(len(set(fs_ik)) == 338 and len(set(ex_ik)) == 234, "Duplicate ik14 inside C1 panels")
    require(len(set(fs_ik) & set(ex_ik)) == 0, "FreeSolv and External overlap in ik14")
    require(len((set(fs_ik) | set(ex_ik)) & prior_ik14) == 0, "C1 overlaps historical M3D cohorts")

    fs_smiles = [r["smiles"] for r in fs_rows]
    ex_smiles = [r["smiles"] for r in ex_rows]
    ex_groups, ex_bm, ex_rings, ex_gen = _union_find_groups(ex_smiles, ex_ik)
    shared_scaf, high_ecfp, peak_ecfp = _structural_novelty_against_refs(ex_smiles, fs_smiles)
    distant_mask = (~shared_scaf) & (~high_ecfp)
    require(int(shared_scaf.sum()) == 124 and int(high_ecfp.sum()) == 95 and int(distant_mask.sum()) == 74,
            f"C1 structural novelty mismatch: scaf={shared_scaf.sum()}, ecfp={high_ecfp.sum()}, dist={distant_mask.sum()}")

    all_smiles = fs_smiles + ex_smiles
    channels = build_2d_e7c_channels(all_smiles)
    y_ref = np.array([float(r["dg"]) for r in fs_rows], dtype=np.float64)
    y_te = np.array([float(r["dg"]) for r in ex_rows], dtype=np.float64)
    require(np.isfinite(y_ref).all() and np.isfinite(y_te).all(), "Nonfinite hydration dg values")

    grp_counts = Counter(int(g) for g in ex_groups)
    split_digest = sha256(
        "\n".join(f"{r['ik14']}\t{int(g)}" for r, g in zip(ex_rows, ex_groups)).encode("utf-8")
    ).hexdigest()

    return dict(
        cohort="c1_hydration",
        n_ref=len(fs_rows),
        n_te=len(ex_rows),
        n_total=len(all_smiles),
        tr=np.arange(len(fs_rows), dtype=int),
        te=np.arange(len(fs_rows), len(all_smiles), dtype=int),
        y_ref=y_ref,
        y_te=y_te,
        ref_rows=[dict(id=r["id"], ik14=r["ik14"], smiles=r["smiles"], dg=float(r["dg"])) for r in fs_rows],
        te_rows=[
            dict(
                ik14=r["ik14"],
                smiles=r["smiles"],
                dg=float(r["dg"]),
                source=r["source"],
                archived_strict=bool(r.get("strict", False)),
                group=int(ex_groups[i]),
                shared_multiring_scaf=bool(shared_scaf[i]),
                ecfp4_ge_40=bool(high_ecfp[i]),
                peak_ecfp4=float(peak_ecfp[i]),
                struct_distant=bool(distant_mask[i]),
            )
            for i, r in enumerate(ex_rows)
        ],
        te_groups=ex_groups,
        n_te_groups=int(len(grp_counts)),
        largest_te_group=int(max(grp_counts.values())),
        n_shared_scaf=int(shared_scaf.sum()),
        n_high_ecfp=int(high_ecfp.sum()),
        n_struct_distant=int(distant_mask.sum()),
        n_archived_strict_and_distant=int(sum(
            1 for i, r in enumerate(ex_rows) if bool(r.get("strict", False)) and bool(distant_mask[i])
        )),
        split_digest=split_digest,
        ik14_all=set(fs_ik) | set(ex_ik),
        channels=channels,
    )


def _union_find_groups_with_stems(smiles_list, ik14_list, stems_list):
    """Historical structural union-find PLUS edges linking identical nonempty USAN stems."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    n = len(smiles_list)
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    require(all(m is not None for m in mols), "Invalid SMILES in stem+structure grouping")
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in mols]
    bm_scaf, bm_rings, gen_scaf = [], [], []
    for m in mols:
        sc = MurckoScaffold.GetScaffoldForMol(m)
        if sc.GetNumAtoms() > 0:
            bm_scaf.append(Chem.MolToSmiles(sc))
            bm_rings.append(int(sc.GetRingInfo().NumRings()))
            gen_scaf.append(Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc)))
        else:
            bm_scaf.append("")
            bm_rings.append(0)
            gen_scaf.append("")

    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            lo, hi = (ra, rb) if ra < rb else (rb, ra)
            parent[hi] = lo

    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
        for off, s in enumerate(sims):
            j = i + 1 + off
            same_ik = ik14_list[i] == ik14_list[j]
            same_bm2 = (bm_rings[i] >= 2) and (bm_scaf[i] == bm_scaf[j])
            same_stem = bool(stems_list[i]) and (stems_list[i] == stems_list[j])
            if same_ik or same_bm2 or (s >= 0.40) or same_stem:
                union(i, j)

    roots = [find(i) for i in range(n)]
    uniq = {r: cid for cid, r in enumerate(sorted(set(roots)))}
    groups = np.array([uniq[r] for r in roots], dtype=int)
    return groups, bm_scaf, bm_rings, gen_scaf


def derive_c3_contrasts(c1_ik14=None):
    """Derive C3: 430 M3D-disjoint molecular_2d_contrasts drugs with stem+structure grouped 5-fold CV."""
    _, hist_ik14, ori_ik14, b1_ik14, b2_ik14 = _historical_excluded_sets()
    prior_ik14 = hist_ik14 | ori_ik14 | b1_ik14 | b2_ik14

    panel_rows = json.loads(CONTRASTS_PANEL.read_bytes())["rows"]
    require(len(panel_rows) == 488, f"Expected 488 contrasts panel rows, found {len(panel_rows)}")

    idx = np.array(
        [j for j, row in enumerate(panel_rows) if row["ik14"] not in prior_ik14],
        dtype=np.int64,
    )
    require(len(idx) == 430, f"Expected 430 C3 M3D-disjoint rows, got {len(idx)}")
    idx_sha = sha256(idx.astype("<i8").tobytes()).hexdigest()
    require(idx_sha == EXPECTED_C3_IDX_SHA256,
            f"C3 retained index SHA-256 mismatch: {idx_sha} != {EXPECTED_C3_IDX_SHA256}")

    rows = [panel_rows[int(j)] for j in idx]
    ik14_list = [r["ik14"] for r in rows]
    require(len(set(ik14_list)) == 430, "Duplicate ik14 in C3")
    if c1_ik14 is not None:
        require(len(set(ik14_list) & set(c1_ik14)) == 0, "C3 overlaps C1")

    smiles_list = [r["smiles"] for r in rows]
    stems_list = [str(r.get("stem") or "").strip() for r in rows]
    groups, bm_scaf, bm_rings, gen_scaf = _union_find_groups_with_stems(smiles_list, ik14_list, stems_list)
    folds = _grouped_folds(groups, n_folds=FOLDS, seed=SEED)
    folds_sha = sha256(folds.astype("<i8").tobytes()).hexdigest()
    require(folds_sha == EXPECTED_C3_FOLDS_SHA256,
            f"C3 stem-grouped folds SHA-256 mismatch: {folds_sha} != {EXPECTED_C3_FOLDS_SHA256}")

    # Verify zero known stems cross folds and exact 86/fold balance
    fold_sizes = [int(np.sum(folds == f)) for f in range(FOLDS)]
    require(fold_sizes == [86, 86, 86, 86, 86], f"Unexpected C3 fold sizes: {fold_sizes}")
    cross_stem = 0
    for f in range(FOLDS):
        tr_stems = {stems_list[i] for i in np.flatnonzero(folds != f) if stems_list[i]}
        for i in np.flatnonzero(folds == f):
            if stems_list[i] and stems_list[i] in tr_stems:
                cross_stem += 1
    require(cross_stem == 0, f"C3 known stems crossed folds: {cross_stem}")

    # Load verified Qwen2.5-7B and ZeroNN target matrices
    qwen_raw = np.load(CONTRASTS_QWEN)["states"]
    feat_raw = np.load(CONTRASTS_FEAT)["atlas"]
    require(qwen_raw.shape == (1256, 6, 3584) and feat_raw.shape == (488, 1024),
            f"Unexpected contrasts archive shapes: qwen={qwen_raw.shape}, atlas={feat_raw.shape}")
    qwen = qwen_raw[768 + idx].reshape(len(idx), 21504).astype(np.float64)
    zeronn = feat_raw[idx].astype(np.float64)
    require(np.isfinite(qwen).all() and np.isfinite(zeronn).all(), "Nonfinite C3 target states")
    require(np.all(np.linalg.norm(qwen, axis=1) > 1e-6) and np.all(np.linalg.norm(zeronn, axis=1) > 1e-6),
            "Zero-norm C3 target state")
    require(len({qwen[i].tobytes() for i in range(len(idx))}) == len(idx), "Duplicate Qwen vectors in C3")
    require(len({zeronn[i].tobytes() for i in range(len(idx))}) == len(idx), "Duplicate ZeroNN vectors in C3")

    # Known-stem + generic-scaffold-disjoint subset mask (per fold: query has recorded stem AND its generic scaffold does not appear in train)
    has_stem = np.array([bool(s) for s in stems_list], dtype=bool)
    gen_strict_mask = np.zeros(len(rows), dtype=bool)
    for f in range(FOLDS):
        tr_gen = {gen_scaf[i] for i in np.flatnonzero(folds != f) if gen_scaf[i]}
        for i in np.flatnonzero(folds == f):
            if has_stem[i] and (not gen_scaf[i] or gen_scaf[i] not in tr_gen):
                gen_strict_mask[i] = True

    channels = build_2d_e7c_channels(smiles_list)
    grp_counts = Counter(int(g) for g in groups)

    return dict(
        cohort="c3_contrasts",
        n=len(rows),
        orig_indices=idx,
        idx_sha256=idx_sha,
        folds=folds,
        folds_sha256=folds_sha,
        fold_sizes=fold_sizes,
        groups=groups,
        n_groups=int(len(grp_counts)),
        largest_group=int(max(grp_counts.values())),
        rows=[
            dict(
                orig_idx=int(idx[i]),
                chembl_id=r["chembl_id"],
                ik14=r["ik14"],
                subject=r["subject"],
                smiles=r["smiles"],
                atc=r["atc"],
                stem=stems_list[i],
                has_stem=bool(has_stem[i]),
                gen_strict=bool(gen_strict_mask[i]),
                group=int(groups[i]),
                fold=int(folds[i]),
            )
            for i, r in enumerate(rows)
        ],
        names=[r["subject"] for r in rows],
        has_stem=has_stem,
        gen_strict_mask=gen_strict_mask,
        n_recorded_stems=int(has_stem.sum()),
        n_missing_stems=int((~has_stem).sum()),
        n_gen_strict=int(gen_strict_mask.sum()),
        qwen=qwen,
        zeronn=zeronn,
        ik14_all=set(ik14_list),
        channels=channels,
    )


def derive_c2_chembl(c1_ik14, c3_ik14):
    """Derive corrected C2: 228 standardized-parent ChEMBL phase-4 single-ATC1 drugs across 13 classes."""
    from rdkit import Chem

    pe11, _, _ = _import_v11()
    hist_ids, hist_ik14, ori_ik14, b1_ik14, b2_ik14 = _historical_excluded_sets()

    # Expand C1 and C3 exclusions by standardized parent ik14 as well
    excluded_ik14 = set(hist_ik14) | set(ori_ik14) | set(b1_ik14) | set(b2_ik14) | set(c1_ik14) | set(c3_ik14)
    for panel_path in (HYDR_FREESOLV, HYDR_EXTERNAL, CONTRASTS_PANEL):
        for r in json.loads(panel_path.read_bytes())["rows"]:
            excluded_ik14.add(r["ik14"])
            m = pe11.standardize_for_protonation(r["smiles"])
            if m is not None:
                excluded_ik14.add(Chem.MolToInchiKey(m)[:14])

    records = {}
    for page in CHEMBL_PAGES:
        data = json.loads(page.read_bytes())
        mols = data["molecules"] if isinstance(data, dict) and "molecules" in data else data
        for m in mols:
            cid = m.get("molecule_chembl_id")
            if cid and cid not in records:
                records[cid] = m

    filter_counts = Counter()
    by_ik14 = {}
    for cid, m in sorted(records.items()):
        raw_sm = (m.get("molecule_structures") or {}).get("canonical_smiles")
        atcs = m.get("atc_classifications") or []
        if not raw_sm or not atcs:
            filter_counts["no_smiles_or_atc"] += 1
            continue
        if cid in hist_ids:
            filter_counts["hist_chembl_id"] += 1
            continue
        mol = pe11.standardize_for_protonation(raw_sm)
        if mol is None:
            filter_counts["std_failed"] += 1
            continue
        ha = mol.GetNumHeavyAtoms()
        zs = {a.GetAtomicNum() for a in mol.GetAtoms()}
        if 6 not in zs:
            filter_counts["no_carbon"] += 1
            continue
        if not zs.issubset(ALLOWED_Z):
            filter_counts["elem_out"] += 1
            continue
        if ha < 4 or ha > 50:
            filter_counts["size_out"] += 1
            continue
        ik14 = Chem.MolToInchiKey(mol)[:14]
        if ik14 in excluded_ik14:
            filter_counts["excluded_parent_ik14"] += 1
            continue
        c1s = {a[0] for a in atcs if isinstance(a, str) and len(a) >= 1}
        if not c1s:
            filter_counts["no_atc1"] += 1
            continue
        std_sm = Chem.MolToSmiles(mol, canonical=True)
        entry = by_ik14.setdefault(ik14, dict(atc1=set(), candidates=[]))
        entry["atc1"].update(c1s)
        num_id = int(cid[6:]) if cid.startswith("CHEMBL") and cid[6:].isdigit() else 10**12
        entry["candidates"].append((
            1 if "." in raw_sm else 0,
            num_id,
            cid,
            std_sm,
            m.get("pref_name") or "",
            bool(m.get("withdrawn_flag")),
            m.get("first_approval"),
        ))

    eligible = []
    for ik14 in sorted(by_ik14):
        entry = by_ik14[ik14]
        if len(entry["atc1"]) != 1:
            filter_counts["multi_or_conflict_atc1"] += 1
            continue
        entry["candidates"].sort()
        _, _, cid, std_sm, pref_name, withdrawn, first_app = entry["candidates"][0]
        eligible.append(dict(
            chembl_id=cid,
            ik14=ik14,
            atc1=next(iter(entry["atc1"])),
            smiles=std_sm,
            subject=pref_name,
            withdrawn_flag=withdrawn,
            first_approval=first_app,
        ))

    cls_counts = Counter(r["atc1"] for r in eligible)
    kept_classes = sorted(c for c, cnt in cls_counts.items() if cnt >= C2_MIN_CLASS)
    dropped_classes = {c: cnt for c, cnt in sorted(cls_counts.items()) if cnt < C2_MIN_CLASS}
    rows = sorted([r for r in eligible if r["atc1"] in kept_classes], key=lambda r: r["ik14"])
    keys_sha = sha256(("\n".join(r["ik14"] for r in rows) + "\n").encode("utf-8")).hexdigest()
    require(len(rows) == 228 and len(kept_classes) == 13,
            f"Unexpected C2 size: n={len(rows)}, classes={len(kept_classes)}")
    require(keys_sha == EXPECTED_C2_KEYS_SHA256,
            f"C2 sorted keys SHA-256 mismatch: {keys_sha} != {EXPECTED_C2_KEYS_SHA256}")

    cls_to_idx = {c: i for i, c in enumerate(kept_classes)}
    labels = np.array([cls_to_idx[r["atc1"]] for r in rows], dtype=int)
    smiles_list = [r["smiles"] for r in rows]
    ik14_list = [r["ik14"] for r in rows]
    groups, bm_scaf, bm_rings, gen_scaf = _union_find_groups(smiles_list, ik14_list)
    folds = _grouped_folds(groups, n_folds=FOLDS, seed=SEED)

    grp_counts = Counter(int(g) for g in groups)
    fold_sizes = [int(np.sum(folds == f)) for f in range(FOLDS)]
    require(len(grp_counts) == 172 and max(grp_counts.values()) == 8 and sorted(fold_sizes, reverse=True) == [46, 46, 46, 45, 45],
            f"Unexpected C2 grouping: n_groups={len(grp_counts)}, max={max(grp_counts.values())}, folds={fold_sizes}")

    min_ref_cls = min(
        min(Counter(int(labels[i]) for i in np.flatnonzero(folds != f)).values())
        for f in range(FOLDS)
    )
    require(min_ref_cls >= 5, f"C2 fold has class with < 5 training refs: {min_ref_cls}")

    # Structural novelty disclosure against historical Part A + B1 + B2
    hist_smiles = [x["smiles"] for x in json.loads(HIST_COHORT.read_bytes())["items"]]
    hist_smiles += [r["smiles"] for r in json.loads(gzip.decompress(B1_ARCHIVE.read_bytes()))["rows"]]
    hist_smiles += [r["smiles"] for r in json.loads(gzip.decompress(B2_ARCHIVE.read_bytes()))["rows"]]
    shared_scaf, high_ecfp, peak_ecfp = _structural_novelty_against_refs(smiles_list, hist_smiles)

    # Withdrawal-excluded sensitivity mask (exclude withdrawn representatives, then keep classes >= 10)
    non_wd_counts = Counter(r["atc1"] for r in rows if not r["withdrawn_flag"])
    non_wd_classes = {c for c, cnt in non_wd_counts.items() if cnt >= C2_MIN_CLASS}
    non_wd_mask = np.array([(not r["withdrawn_flag"]) and (r["atc1"] in non_wd_classes) for r in rows], dtype=bool)
    min_ref_nwd = min(
        min(Counter(int(labels[i]) for i in np.flatnonzero((folds != f) & non_wd_mask)).values())
        for f in range(FOLDS)
    )
    require(min_ref_nwd >= 3, f"C2 non-withdrawn sensitivity fold has class with < 3 refs: {min_ref_nwd}")

    channels = build_2d_e7c_channels(smiles_list)
    split_digest = sha256(
        "\n".join(f"{r['chembl_id']}\t{r['ik14']}\t{int(g)}\t{int(f)}"
                  for r, g, f in zip(rows, groups, folds)).encode("utf-8")
    ).hexdigest()

    return dict(
        cohort="c2_chembl_atc1",
        n=len(rows),
        classes=kept_classes,
        class_counts={c: int(cls_counts[c]) for c in kept_classes},
        dropped_classes=dropped_classes,
        labels=labels,
        groups=groups,
        folds=folds,
        fold_sizes=fold_sizes,
        n_groups=int(len(grp_counts)),
        largest_group=int(max(grp_counts.values())),
        min_ref_class_count=int(min_ref_cls),
        keys_sha256=keys_sha,
        split_digest=split_digest,
        n_withdrawn=int(sum(1 for r in rows if r["withdrawn_flag"])),
        n_missing_first_approval=int(sum(1 for r in rows if r["first_approval"] is None)),
        non_withdrawn_mask=non_wd_mask,
        n_non_withdrawn_kept=int(non_wd_mask.sum()),
        n_non_withdrawn_classes=int(len(non_wd_classes)),
        n_shared_hist_multiring=int(shared_scaf.sum()),
        n_hist_ecfp_ge_40=int(high_ecfp.sum()),
        filter_counts=dict(sorted(filter_counts.items())),
        rows=[
            dict(
                chembl_id=r["chembl_id"],
                ik14=r["ik14"],
                atc1=r["atc1"],
                smiles=r["smiles"],
                subject=r["subject"],
                withdrawn_flag=r["withdrawn_flag"],
                first_approval=r["first_approval"],
                group=int(groups[i]),
                fold=int(folds[i]),
                shared_hist_multiring=bool(shared_scaf[i]),
                hist_ecfp_ge_40=bool(high_ecfp[i]),
                peak_hist_ecfp4=float(peak_ecfp[i]),
            )
            for i, r in enumerate(rows)
        ],
        ik14_all=set(ik14_list),
        channels=channels,
    )
