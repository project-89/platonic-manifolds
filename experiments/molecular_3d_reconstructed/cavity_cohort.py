"""M3D-21 Cohorts. Outcome-blind derivation, exclusion seals, and Astra Stage-1 digest verification for D1, D2, D3."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import re
import numpy as np

from .adapter import HERE, ROOT, digest, require
from .cavity_physics import compute_10_channel_raw
from .fullfield_cohort import ALLOWED_Z, FOLDS, SEED, _grouped_folds, _import_v11
from .pauli_cohort import (CONTRASTS_PANEL, HYDR_EXTERNAL, HYDR_FREESOLV,
                           _historical_excluded_sets,
                           _structural_novelty_against_refs,
                           build_2d_e7c_channels, derive_c1_hydration,
                           derive_c2_chembl, derive_c3_contrasts,
                           verify_pauli_inputs)

MANIFEST = HERE / "cavity_inputs.sha256"
EXPECTED_MANIFEST_SHA256 = "cbafd8129fe98c120dea972c52f6acb5611d36632ee1b7c5572deba8cfcaf8dc"
EXPECTED_EXCLUSION_SHA256 = "4aa90bec3d61a7e732e58c100c7aa9870f7f44b300bb4fba04fab04a7325d238"

# Exact Astra Stage-1 §3.7 derived cohort & split seals
EXPECTED_SEALS = dict(
    d1_keys="9f4e1a3f771b18677a44aa2f27340ba911623d5813f35b7712035425f72d2096",
    d1_groups="59a001b16dac8def8f1ff42ead030886b53e050a4c477cd672fc089b2436e277",
    d1_fixed_split="8b92da591df0dd7fcccc387f52b436be43d2ddfa5fca1303276b73fda6865e5c",
    d1_five_fold="f9a9ca2f2d16361fda76bcfbd8412208b3feec433d40e9cb3a7cf0bbcfaabd87",
    d1_bound_split="d4b3d6e2b7227479ecade8794cbe4ef62a1de632404fce2396eb928327dd0ba8",
    d2_keys="920647c3a7e3751ea82f9bf869dbe67cf027b12a49d84b6a6402840f538d0066",
    d2_groups="acc966ea9b0c6ef7d21a73e7f90e2a90b4bc25c93005296c72d26a08ade5588d",
    d2_fixed_split="7a5be9981a5577ba2a75f8e8c82d0c24b49397301da6bcb0e4847b783719cc8f",
    d2_five_fold="dd68b35a186b86ba7fe8c8f4e88da5cdee384405fec036d5926bd07f2b9ae97e",
    d2_bound_split="35e820b031316d706e7d5878a872284aaa8acf53078139b9ab3668c903e32e62",
    d3_orig_idx="6733bd041d277e546ff10d2b21c8574a55915d9f2834d4f99b3cb3b3fbd6113c",
    d3_keys="863947f81a0f2f4b091efba49ed6f6e0bb7313646a89e50890242f6ead710e67",
    d3_groups="73eb52f8e60e3514c7b0c5f3325a9d81554d6ff33def1e01b094219435f288d9",
    d3_fixed_split="8f3b988ae28ef021812759f4e0b2455f933765cb45fd410ad8a1ef04b9a1fcbf",
    d3_ref_orig_idx="3feef8adb2bcf972217900216614d1e9a92f0fde633747863d1ffb8d82fd1af2",
    d3_gal_orig_idx="07de1fd1b45336717b560ab46ac9688c79fefffa8836d7ed0e82bbf139c1d2f4",
    d3_qwen_ref_idx="dcf3a27b7730982cad40c415a09ef61874f015135c0041e7ea3db8592f85d2e2",
    d3_qwen_gal_idx="44f48a92b04ac6bf11d8700bb30d5324729bc846b047ba4f3cf1dd8aa7172fc6",
    d3_bound_split="65e762028b0cc1b3a91d3234ab7e976796af659e3ccf08179bac5b93f9bd697d",
)

D1_PANEL = ROOT / "results/molecular_2d_hydration_balance/panel/panel.json"
D2_PANEL = ROOT / "results/molecular_2d_properties/panel/panel.json"
D2_QWEN = ROOT / "results/molecular_2d_properties/qwen.npz"
D2_FEAT = ROOT / "results/molecular_2d_properties/features.npz"
D3_PANEL = ROOT / "results/molecular_2d_differences/panel/panel.json"
D3_QWEN = ROOT / "results/molecular_2d_differences/qwen.npz"
D3_FEAT = ROOT / "results/molecular_2d_differences/features/features.npz"
D3_QWEN_OFFSET = 768


def _i64_sha(arr):
    return sha256(np.asarray(arr, dtype="<i8").tobytes()).hexdigest()


def _sorted_keys_sha(keys):
    return sha256(("\n".join(sorted(keys)) + "\n").encode("utf-8")).hexdigest()


def _bound_split_sha(orig_indices, ik14_list, groups, split):
    payload = "".join(
        f"{int(idx)}\t{ik}\t{int(g)}\t{int(sp)}\n"
        for idx, ik, g, sp in zip(orig_indices, ik14_list, groups, split)
    ).encode("utf-8")
    return sha256(payload).hexdigest()


def verify_cavity_inputs():
    """Verify cavity_inputs.sha256 manifest digest, all 25 entries, and nested pauli_inputs.sha256 (21 entries)."""
    man_sha = digest(MANIFEST)
    require(man_sha == EXPECTED_MANIFEST_SHA256,
            f"cavity_inputs.sha256 manifest mismatch: {man_sha} != {EXPECTED_MANIFEST_SHA256}")
    entries = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split()
        actual = digest(ROOT / rel)
        require(actual == expected, f"M3D-21 input SHA-256 mismatch for {rel}: {actual} != {expected}")
        entries[rel] = actual
    require(len(entries) == 25, f"Expected 25 manifest entries in cavity_inputs.sha256, got {len(entries)}")
    pauli_entries = verify_pauli_inputs()
    return entries, pauli_entries


def build_m3d01_20_exclusion_universe():
    """Construct the exact expanded 3,751-key raw + standardized M3D-01..M3D-20 exclusion universe."""
    from rdkit import Chem

    pe11, _, _ = _import_v11()
    _, hist_ik14, ori_ik14, b1_ik14, b2_ik14 = _historical_excluded_sets()
    c1 = derive_c1_hydration()
    c3 = derive_c3_contrasts(c1_ik14=c1["ik14_all"])
    c2 = derive_c2_chembl(c1_ik14=c1["ik14_all"], c3_ik14=c3["ik14_all"])

    excl = (
        set(hist_ik14)
        | set(ori_ik14)
        | set(b1_ik14)
        | set(b2_ik14)
        | set(c1["ik14_all"])
        | set(c2["ik14_all"])
        | set(c3["ik14_all"])
    )
    for panel_path in (HYDR_FREESOLV, HYDR_EXTERNAL, CONTRASTS_PANEL):
        for r in json.loads(panel_path.read_bytes())["rows"]:
            excl.add(r["ik14"])
            m = pe11.standardize_for_protonation(r["smiles"])
            if m is not None:
                excl.add(Chem.MolToInchiKey(m)[:14])
    for r in c2["rows"]:
        excl.add(r["ik14"])
        m = pe11.standardize_for_protonation(r["smiles"])
        if m is not None:
            excl.add(Chem.MolToInchiKey(m)[:14])

    excl_sha = _sorted_keys_sha(excl)
    require(len(excl) == 3751 and excl_sha == EXPECTED_EXCLUSION_SHA256,
            f"M3D-01..20 exclusion universe mismatch: n={len(excl)}, sha={excl_sha}")
    return excl, excl_sha


def _uf_groups_minroot(smiles_list, ik14_list, extra_edge_pairs=()):
    """Canonical structural union-find (same ik14, shared >=2-ring Murcko scaffold, or ECFP4 >= 0.40) + extra edges.

    Uses minimum-member roots ranked in ascending root order (exact Astra Stage-1 §3.7 convention).
    """
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    n = len(smiles_list)
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    require(all(m is not None for m in mols), "Invalid SMILES in _uf_groups_minroot")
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
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        for off, s in enumerate(sims):
            j = i + 1 + off
            same_ik = ik14_list[i] == ik14_list[j]
            same_bm2 = (bm_rings[i] >= 2) and (bm_scaf[i] == bm_scaf[j])
            if same_ik or same_bm2 or (s >= 0.40):
                union(i, j)

    for a, b in extra_edge_pairs:
        union(int(a), int(b))

    roots = [find(i) for i in range(n)]
    uniq = {r: cid for cid, r in enumerate(sorted(set(roots)))}
    groups = np.array([uniq[r] for r in roots], dtype=np.int64)
    return groups, bm_scaf, bm_rings, gen_scaf


def _fixed_split_largest_k(groups, k_ref):
    """Assign top-k largest components (tie-break: smallest component ID) to reference (0), rest to held-out (1)."""
    counts = Counter(int(g) for g in groups)
    ranked = sorted(counts.keys(), key=lambda gid: (-counts[gid], gid))
    ref_gids = set(ranked[: int(k_ref)])
    split = np.array([0 if int(g) in ref_gids else 1 for g in groups], dtype=np.int64)
    return split, sorted(ref_gids)


def _check_zero_cross_structure(smiles_list, split):
    ref_sm = [s for s, sp in zip(smiles_list, split) if sp == 0]
    te_sm = [s for s, sp in zip(smiles_list, split) if sp == 1]
    shared_scaf, high_ecfp, peak_ecfp = _structural_novelty_against_refs(te_sm, ref_sm)
    require(int(shared_scaf.sum()) == 0 and int(high_ecfp.sum()) == 0,
            f"Cross-split structural leak: scaf={shared_scaf.sum()}, ecfp40={high_ecfp.sum()}")
    return float(np.max(peak_ecfp)) if len(peak_ecfp) else 0.0


def _standardized_parent_ik14s(smiles_list):
    from rdkit import Chem

    pe11, _, _ = _import_v11()
    out = []
    for s in smiles_list:
        m = pe11.standardize_for_protonation(s)
        out.append(Chem.MolToInchiKey(m)[:14] if m is not None else "")
    return out


def derive_d1_hydration_balance(excl_ik14):
    """Derive D1 (`molecular_2d_hydration_balance`, n=334, fixed 110->224 + 5-fold + 116 direct+reserved)."""
    rows = json.loads(D1_PANEL.read_bytes())["rows"]
    require(len(rows) == 334, f"Expected 334 D1 rows, found {len(rows)}")
    orig_idx = np.arange(len(rows), dtype=np.int64)
    ik14_list = [r["ik14"] for r in rows]
    smiles_list = [r["smiles"] for r in rows]
    std_ik14 = _standardized_parent_ik14s(smiles_list)

    require(len(set(ik14_list)) == 334, "Duplicate ik14 in D1")
    require(len((set(ik14_list) | {k for k in std_ik14 if k}) & excl_ik14) == 0,
            "D1 overlaps M3D-01..20 exclusion universe")

    keys_sha = _sorted_keys_sha(ik14_list)
    require(keys_sha == EXPECTED_SEALS["d1_keys"], f"D1 keys SHA mismatch: {keys_sha}")

    groups, bm_scaf, bm_rings, gen_scaf = _uf_groups_minroot(smiles_list, ik14_list)
    groups_sha = _i64_sha(groups)
    require(groups_sha == EXPECTED_SEALS["d1_groups"], f"D1 groups SHA mismatch: {groups_sha}")

    split, ref_gids = _fixed_split_largest_k(groups, k_ref=2)
    split_sha = _i64_sha(split)
    require(split_sha == EXPECTED_SEALS["d1_fixed_split"], f"D1 fixed split SHA mismatch: {split_sha}")
    bound_sha = _bound_split_sha(orig_idx, ik14_list, groups, split)
    require(bound_sha == EXPECTED_SEALS["d1_bound_split"], f"D1 bound split SHA mismatch: {bound_sha}")

    folds = _grouped_folds(groups, n_folds=FOLDS, seed=SEED).astype(np.int64)
    folds_sha = _i64_sha(folds)
    require(folds_sha == EXPECTED_SEALS["d1_five_fold"], f"D1 5-fold SHA mismatch: {folds_sha}")

    max_cross_ecfp4 = _check_zero_cross_structure(smiles_list, split)
    tr = np.flatnonzero(split == 0)
    te = np.flatnonzero(split == 1)
    require(len(tr) == 110 and len(te) == 224 and len(set(groups[te])) == 137,
            f"Unexpected D1 fixed split counts: tr={len(tr)}, te={len(te)}, te_g={len(set(groups[te]))}")

    dg = np.array([float(r["dg"]) for r in rows], dtype=np.float64)
    mp = np.array([float(r["mp"]) for r in rows], dtype=np.float64)
    require(np.isfinite(dg).all() and np.isfinite(mp).all(), "Nonfinite D1 dg/mp values")
    prov = [str(r["group"]) for r in rows]
    prov_counts = Counter(prov)
    require(prov_counts == Counter(direct=71, reserved=45, indirect=218),
            f"Unexpected D1 provenance counts: {prov_counts}")

    # Direct + reserved sensitivity subset (n=116, 72 components, 5-fold grouped CV)
    dr_idx = np.array([i for i, p in enumerate(prov) if p in ("direct", "reserved")], dtype=np.int64)
    require(len(dr_idx) == 116, f"Expected 116 direct+reserved D1 rows, got {len(dr_idx)}")
    dr_groups, _, _, _ = _uf_groups_minroot([smiles_list[i] for i in dr_idx], [ik14_list[i] for i in dr_idx])
    dr_folds = _grouped_folds(dr_groups, n_folds=FOLDS, seed=SEED).astype(np.int64)
    dr_fold_sizes = [int(np.sum(dr_folds == f)) for f in range(FOLDS)]
    require(len(set(dr_groups)) == 72 and dr_fold_sizes == [24, 23, 23, 23, 23],
            f"Unexpected D1 direct+reserved groups/folds: ng={len(set(dr_groups))}, folds={dr_fold_sizes}")

    raw_10 = compute_10_channel_raw(smiles_list)
    grp_counts = Counter(int(g) for g in groups)

    return dict(
        cohort="d1_hydration_balance",
        n=len(rows),
        orig_indices=orig_idx,
        ik14_list=ik14_list,
        ik14_all=set(ik14_list) | {k for k in std_ik14 if k},
        smiles=smiles_list,
        provenance=prov,
        dg=dg,
        mp=mp,
        groups=groups,
        split=split,
        tr=tr,
        te=te,
        folds=folds,
        fold_sizes=[int(np.sum(folds == f)) for f in range(FOLDS)],
        dr_idx=dr_idx,
        dr_groups=dr_groups,
        dr_folds=dr_folds,
        dr_fold_sizes=dr_fold_sizes,
        n_groups=int(len(grp_counts)),
        largest_group=int(max(grp_counts.values())),
        n_te_groups=int(len(set(groups[te]))),
        max_cross_ecfp4=max_cross_ecfp4,
        seals=dict(
            keys=keys_sha,
            groups=groups_sha,
            fixed_split=split_sha,
            five_fold=folds_sha,
            bound_split=bound_sha,
        ),
        raw_10=raw_10,
    )


def derive_d2_properties(excl_ik14, d1_ik14):
    """Derive D2 (`molecular_2d_properties`, n=288, corrected 166 groups, fixed 91->197 + 5-fold + 272 organic)."""
    from rdkit import Chem

    rows = json.loads(D2_PANEL.read_bytes())["rows"]
    require(len(rows) == 288, f"Expected 288 D2 rows, found {len(rows)}")
    orig_idx = np.arange(len(rows), dtype=np.int64)
    ik14_list = [r["ik14"] for r in rows]
    smiles_list = [r["smiles"] for r in rows]
    std_ik14 = _standardized_parent_ik14s(smiles_list)

    require(len(set(ik14_list)) == 288, "Duplicate raw ik14 in D2")
    d2_keys_expanded = set(ik14_list) | {k for k in std_ik14 if k}
    require(len(d2_keys_expanded & excl_ik14) == 0, "D2 overlaps M3D-01..20 exclusion universe")
    require(len(d2_keys_expanded & d1_ik14) == 0, "D2 overlaps D1")

    keys_sha = _sorted_keys_sha(ik14_list)
    require(keys_sha == EXPECTED_SEALS["d2_keys"], f"D2 keys SHA mismatch: {keys_sha}")

    # Extra outcome-blind edges: standardized-parent duplicates + sorted-word-bag duplicate descriptions
    extra_edges = []
    by_std = defaultdict(list)
    for i, sk in enumerate(std_ik14):
        if sk:
            by_std[sk].append(i)
    std_dup_pairs = []
    for idxs in by_std.values():
        if len(idxs) > 1:
            for j in idxs[1:]:
                extra_edges.append((idxs[0], j))
                std_dup_pairs.append((idxs[0], j))

    by_bag = defaultdict(list)
    for i, r in enumerate(rows):
        bag = tuple(sorted(re.findall(r"[a-z0-9]+", str(r.get("text") or "").casefold())))
        if bag:
            by_bag[bag].append(i)
    bag_dup_pairs = []
    for idxs in by_bag.values():
        if len(idxs) > 1:
            for j in idxs[1:]:
                extra_edges.append((idxs[0], j))
                bag_dup_pairs.append((idxs[0], j))

    require(sorted(std_dup_pairs) == [(131, 227)],
            f"Unexpected D2 standardized-parent duplicate pairs: {std_dup_pairs}")
    require(sorted(bag_dup_pairs) == [(9, 161), (31, 163), (47, 134), (101, 112)],
            f"Unexpected D2 word-bag duplicate pairs: {bag_dup_pairs}")

    groups, bm_scaf, bm_rings, gen_scaf = _uf_groups_minroot(smiles_list, ik14_list, extra_edge_pairs=extra_edges)
    groups_sha = _i64_sha(groups)
    require(groups_sha == EXPECTED_SEALS["d2_groups"], f"D2 corrected groups SHA mismatch: {groups_sha}")

    split, _ = _fixed_split_largest_k(groups, k_ref=2)
    split_sha = _i64_sha(split)
    require(split_sha == EXPECTED_SEALS["d2_fixed_split"], f"D2 fixed split SHA mismatch: {split_sha}")
    bound_sha = _bound_split_sha(orig_idx, ik14_list, groups, split)
    require(bound_sha == EXPECTED_SEALS["d2_bound_split"], f"D2 bound split SHA mismatch: {bound_sha}")

    folds = _grouped_folds(groups, n_folds=FOLDS, seed=SEED).astype(np.int64)
    folds_sha = _i64_sha(folds)
    require(folds_sha == EXPECTED_SEALS["d2_five_fold"], f"D2 5-fold SHA mismatch: {folds_sha}")

    max_cross_ecfp4 = _check_zero_cross_structure(smiles_list, split)
    tr = np.flatnonzero(split == 0)
    te = np.flatnonzero(split == 1)
    y_state = np.array([1.0 if r["state"] == "solid" else 0.0 for r in rows], dtype=np.float64)
    require(all(r["state"] in ("solid", "liquid") for r in rows), "Unexpected D2 state label")
    require(len(tr) == 91 and len(te) == 197 and len(set(groups[te])) == 164,
            f"Unexpected D2 fixed split counts: tr={len(tr)}, te={len(te)}, te_g={len(set(groups[te]))}")
    require(int(np.sum(y_state[tr] == 1.0)) == 53 and int(np.sum(y_state[tr] == 0.0)) == 38,
            "Unexpected D2 ref solid/liquid balance")
    require(int(np.sum(y_state[te] == 1.0)) == 91 and int(np.sum(y_state[te] == 0.0)) == 106,
            "Unexpected D2 test solid/liquid balance")

    # 272-molecule carbon-containing historical-element sensitivity mask
    org_mask = np.zeros(len(rows), dtype=bool)
    for i, sm in enumerate(smiles_list):
        m = Chem.MolFromSmiles(sm)
        zs = {a.GetAtomicNum() for a in m.GetAtoms()}
        if (6 in zs) and zs.issubset(ALLOWED_Z):
            org_mask[i] = True
    require(int(np.sum(org_mask)) == 272, f"Expected 272 carbon-containing organic D2 rows, got {int(np.sum(org_mask))}")

    # Load Qwen & ZeroNN appearance vectors (strictly for separate locked secondary language experiments)
    qwen = np.load(D2_QWEN)["states"].astype(np.float64)
    zeronn = np.load(D2_FEAT)["atlas"].astype(np.float64)
    require(qwen.shape == (288, 3584) and zeronn.shape == (288, 1024),
            f"Unexpected D2 target shapes: qwen={qwen.shape}, atlas={zeronn.shape}")
    require(np.isfinite(qwen).all() and np.isfinite(zeronn).all(), "Nonfinite D2 language targets")

    raw_10 = compute_10_channel_raw(smiles_list)
    grp_counts = Counter(int(g) for g in groups)

    return dict(
        cohort="d2_properties",
        n=len(rows),
        orig_indices=orig_idx,
        ik14_list=ik14_list,
        ik14_all=d2_keys_expanded,
        smiles=smiles_list,
        y_state=y_state,
        organic_mask=org_mask,
        qwen=qwen,
        zeronn=zeronn,
        groups=groups,
        split=split,
        tr=tr,
        te=te,
        folds=folds,
        fold_sizes=[int(np.sum(folds == f)) for f in range(FOLDS)],
        n_groups=int(len(grp_counts)),
        largest_group=int(max(grp_counts.values())),
        n_te_groups=int(len(set(groups[te]))),
        max_cross_ecfp4=max_cross_ecfp4,
        seals=dict(
            keys=keys_sha,
            groups=groups_sha,
            fixed_split=split_sha,
            five_fold=folds_sha,
            bound_split=bound_sha,
        ),
        raw_10=raw_10,
    )


def _split_stem_tokens(stem_str):
    return [tok.strip().casefold() for tok in str(stem_str or "").split(";") if tok.strip()]


def derive_d3_differences(excl_ik14, d1_ik14, d2_ik14):
    """Derive D3 (`molecular_2d_differences`, n=1,035 retained, 499->536 semicolon-stem+structure disjoint)."""
    panel_rows = json.loads(D3_PANEL.read_bytes())["rows"]
    require(len(panel_rows) == 1037, f"Expected 1037 raw D3 panel rows, found {len(panel_rows)}")

    pe11, _, _ = _import_v11()
    from rdkit import Chem

    prior_all = set(excl_ik14) | set(d1_ik14) | set(d2_ik14)
    kept_idx = []
    excluded_idx = []
    for j, r in enumerate(panel_rows):
        ik = r["ik14"]
        m = pe11.standardize_for_protonation(r["smiles"])
        sk = Chem.MolToInchiKey(m)[:14] if m is not None else ""
        if (ik in prior_all) or (sk and sk in prior_all):
            excluded_idx.append((j, ik))
        else:
            kept_idx.append(j)

    require(excluded_idx == [(285, "YXRDKMPIGHSVRX"), (759, "PTOAARAWEBMLNO")],
            f"Unexpected D3 excluded rows: {excluded_idx}")
    orig_idx = np.array(kept_idx, dtype=np.int64)
    require(len(orig_idx) == 1035, f"Expected 1035 retained D3 rows, got {len(orig_idx)}")
    orig_idx_sha = _i64_sha(orig_idx)
    require(orig_idx_sha == EXPECTED_SEALS["d3_orig_idx"], f"D3 orig_idx SHA mismatch: {orig_idx_sha}")

    rows = [panel_rows[int(j)] for j in orig_idx]
    ik14_list = [r["ik14"] for r in rows]
    smiles_list = [r["smiles"] for r in rows]
    names = [str(r["subject"]) for r in rows]
    require(len(set(ik14_list)) == 1035, "Duplicate ik14 in retained D3")

    keys_sha = _sorted_keys_sha(ik14_list)
    require(keys_sha == EXPECTED_SEALS["d3_keys"], f"D3 keys SHA mismatch: {keys_sha}")

    # Semicolon-separated stem token edges
    stem_tokens = [_split_stem_tokens(r.get("stem")) for r in rows]
    by_tok = defaultdict(list)
    for i, toks in enumerate(stem_tokens):
        for tok in set(toks):
            by_tok[tok].append(i)
    stem_edges = []
    for idxs in by_tok.values():
        if len(idxs) > 1:
            for j in idxs[1:]:
                stem_edges.append((idxs[0], j))

    groups, bm_scaf, bm_rings, gen_scaf = _uf_groups_minroot(smiles_list, ik14_list, extra_edge_pairs=stem_edges)
    groups_sha = _i64_sha(groups)
    require(groups_sha == EXPECTED_SEALS["d3_groups"], f"D3 corrected groups SHA mismatch: {groups_sha}")

    split, _ = _fixed_split_largest_k(groups, k_ref=1)
    split_sha = _i64_sha(split)
    require(split_sha == EXPECTED_SEALS["d3_fixed_split"], f"D3 fixed split SHA mismatch: {split_sha}")
    bound_sha = _bound_split_sha(orig_idx, ik14_list, groups, split)
    require(bound_sha == EXPECTED_SEALS["d3_bound_split"], f"D3 bound split SHA mismatch: {bound_sha}")

    tr = np.flatnonzero(split == 0)
    te = np.flatnonzero(split == 1)
    ref_orig_idx = orig_idx[tr]
    gal_orig_idx = orig_idx[te]
    qwen_ref_idx = D3_QWEN_OFFSET + ref_orig_idx
    qwen_gal_idx = D3_QWEN_OFFSET + gal_orig_idx

    ref_orig_sha = _i64_sha(ref_orig_idx)
    gal_orig_sha = _i64_sha(gal_orig_idx)
    qwen_ref_sha = _i64_sha(qwen_ref_idx)
    qwen_gal_sha = _i64_sha(qwen_gal_idx)
    require(ref_orig_sha == EXPECTED_SEALS["d3_ref_orig_idx"], "D3 ref orig idx SHA mismatch")
    require(gal_orig_sha == EXPECTED_SEALS["d3_gal_orig_idx"], "D3 gal orig idx SHA mismatch")
    require(qwen_ref_sha == EXPECTED_SEALS["d3_qwen_ref_idx"], "D3 qwen ref idx SHA mismatch")
    require(qwen_gal_sha == EXPECTED_SEALS["d3_qwen_gal_idx"], "D3 qwen gal idx SHA mismatch")

    # Verify zero individual stem token crossings & zero structural crossings
    tr_stems = {tok for i in tr for tok in stem_tokens[i]}
    te_stems = {tok for i in te for tok in stem_tokens[i]}
    require(len(tr_stems & te_stems) == 0, f"D3 individual stem leak: {tr_stems & te_stems}")
    max_cross_ecfp4 = _check_zero_cross_structure(smiles_list, split)
    require(len(tr) == 499 and len(te) == 536 and len(set(groups[te])) == 91,
            f"Unexpected D3 split counts: tr={len(tr)}, te={len(te)}, te_g={len(set(groups[te]))}")

    # Generic-scaffold-disjoint gallery subset (n=465)
    tr_gen = {gen_scaf[i] for i in tr if gen_scaf[i]}
    gen_disjoint_te = np.array([(not gen_scaf[i]) or (gen_scaf[i] not in tr_gen) for i in te], dtype=bool)
    require(int(np.sum(gen_disjoint_te)) == 465,
            f"Expected 465 D3 generic-scaffold-disjoint gallery drugs, got {int(np.sum(gen_disjoint_te))}")

    # Load Qwen2.5-7B & ZeroNN targets
    qwen_raw = np.load(D3_QWEN)["states"]
    feat_raw = np.load(D3_FEAT)["atlas"]
    require(qwen_raw.shape == (1805, 6, 3584) and feat_raw.shape == (1037, 1024),
            f"Unexpected D3 archive shapes: qwen={qwen_raw.shape}, atlas={feat_raw.shape}")
    qwen = qwen_raw[D3_QWEN_OFFSET + orig_idx].reshape(len(orig_idx), 21504).astype(np.float64)
    zeronn = feat_raw[orig_idx].astype(np.float64)
    require(np.isfinite(qwen).all() and np.isfinite(zeronn).all(), "Nonfinite D3 target states")
    require(np.all(np.linalg.norm(qwen, axis=1) > 1e-6) and np.all(np.linalg.norm(zeronn, axis=1) > 1e-6),
            "Zero-norm D3 target state")
    require(len({qwen[i].tobytes() for i in range(len(orig_idx))}) == len(orig_idx), "Duplicate Qwen vectors in D3")
    require(len({zeronn[i].tobytes() for i in range(len(orig_idx))}) == len(orig_idx), "Duplicate ZeroNN vectors in D3")

    # Build BOTH 10-channel living chemistry AND exact historical E7c channels (for H4 static replication!)
    raw_10 = compute_10_channel_raw(smiles_list)
    e7c_channels = build_2d_e7c_channels(smiles_list)
    grp_counts = Counter(int(g) for g in groups)

    return dict(
        cohort="d3_differences",
        n=len(rows),
        orig_indices=orig_idx,
        ik14_list=ik14_list,
        smiles=smiles_list,
        names=names,
        stems=stem_tokens,
        qwen=qwen,
        zeronn=zeronn,
        groups=groups,
        split=split,
        tr=tr,
        te=te,
        gen_disjoint_te=gen_disjoint_te,
        n_groups=int(len(grp_counts)),
        largest_group=int(max(grp_counts.values())),
        n_te_groups=int(len(set(groups[te]))),
        n_tr_stems=int(len(tr_stems)),
        n_te_stems=int(len(te_stems)),
        n_gen_disjoint_te=int(np.sum(gen_disjoint_te)),
        max_cross_ecfp4=max_cross_ecfp4,
        seals=dict(
            orig_idx=orig_idx_sha,
            keys=keys_sha,
            groups=groups_sha,
            fixed_split=split_sha,
            ref_orig_idx=ref_orig_sha,
            gal_orig_idx=gal_orig_sha,
            qwen_ref_idx=qwen_ref_sha,
            qwen_gal_idx=qwen_gal_sha,
            bound_split=bound_sha,
        ),
        raw_10=raw_10,
        e7c_channels=e7c_channels,
    )
