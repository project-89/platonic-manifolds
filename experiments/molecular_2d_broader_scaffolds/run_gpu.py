"""M2D-L19B GPU runner: Pure-physics K_topo_ring_spectral, concrete site-neutral wording, & 2x2 broader-scaffold attribution."""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_wording_blind_v2.run_gpu import (
    ALPHA_PRIMARY,
    DEFAULT_BATCH_SIZE,
    GAMMA_MAX,
    LAM_DIFF,
    MAX_TILE_SPREAD_TOL,
    N_SHUFFLE,
    SITES,
    TAU_PRIMARY,
    build_generic_frame_atlas,
    capture_pre_cut_state,
    check_parity_for_layer,
    compute_routing_and_gamma,
    digest,
    load_checkpoint,
    make_delta_vec,
    make_u_2d,
    score_norm_frame_field_molecules,
    score_norm_matched_const_molecules,
    score_specs_single_or_field,
    standardize_desc,
    unit_or_zero,
    verify_and_build_panel_specs,
)

SEED = 20261224


def make_sign_flips_l19b(tag: str, n_shuf: int, n_pairs: int) -> list[np.ndarray]:
    seed_int = int.from_bytes(sha256(f"{SEED}:{tag}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed_int)
    return [rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=n_pairs) for _ in range(n_shuf)]


def build_panel_mol_views(mol: dict[str, np.ndarray]) -> dict[str, dict]:
    ref_d, cal_d = standardize_desc(mol["ref_desc"], mol["cal_desc"])
    _, l19_d = standardize_desc(mol["ref_desc"], mol["l19_desc"])
    _, l18_d = standardize_desc(mol["ref_desc"], mol["l18_desc"])

    cal_g = mol["cal_group"].astype(np.int32)
    mu_ring_live = mol["ref_ring_live"].astype(np.float64).mean(axis=0)
    mu_ring_static = mol["ref_ring_static_e2e"].astype(np.float64).mean(axis=0)
    mu_count_glob = mol["ref_count_glob_live"].astype(np.float64).mean(axis=0)
    mu_old_gen = mol["ref_old_gen_live"].astype(np.float64).mean(axis=0)
    mu_desc = ref_d.mean(axis=0)

    def _pack(pkey: str, q_prefix: str) -> dict:
        return {
            "cal_group": cal_g,
            "test_group": mol[f"{q_prefix}_group"].astype(np.int32),
            "views": {
                "topo_ring_live": (
                    mol["cal_ring_live"].astype(np.float64),
                    mu_ring_live,
                    mol[f"{q_prefix}_ring_live"].astype(np.float64),
                    False,
                ),
                "topo_ring_static_e2e": (
                    mol["cal_ring_static_e2e"].astype(np.float64),
                    mu_ring_static,
                    mol[f"{q_prefix}_ring_static_e2e"].astype(np.float64),
                    False,
                ),
                "topo_count_glob_live": (
                    mol["cal_count_glob_live"].astype(np.float64),
                    mu_count_glob,
                    mol[f"{q_prefix}_count_glob_live"].astype(np.float64),
                    False,
                ),
                "topo_old_gen_live": (
                    mol["cal_old_gen_live"].astype(np.float64),
                    mu_old_gen,
                    mol[f"{q_prefix}_old_gen_live"].astype(np.float64),
                    False,
                ),
                "desc_15d": (
                    cal_d,
                    mu_desc,
                    l19_d if pkey == "l19_fresh" else l18_d,
                    True,
                ),
            },
        }

    return {
        "l19_fresh": _pack("l19_fresh", "l19"),
        "l18_broader": _pack("l18_broader", "l18"),
    }


RUNTIME_CODE_REL_PATHS = (
    "experiments/molecular_2d_broader_scaffolds/run_gpu.py",
    "experiments/molecular_2d_wording_blind_v2/run_gpu.py",
)


def _git_available(root: Path = ROOT) -> bool:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--is-inside-work-tree"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out == "true"
    except Exception:
        return False


def resolve_execution_provenance(
    explicit_commit: str | None,
    lock: dict,
    *,
    allow_dirty: bool = False,
    root: Path = ROOT,
    force_no_git: bool = False,
) -> dict:
    """Verify execution commit, Git cleanliness (when available), and sealed runtime code SHA-256 digests."""
    if explicit_commit is not None:
        c_arg = explicit_commit.strip().lower()
        if len(c_arg) != 40 or any(ch not in "0123456789abcdef" for ch in c_arg):
            raise ValueError(f"Invalid --execution-commit (expected 40-char git SHA): {explicit_commit!r}")
    else:
        c_arg = None

    has_git = (not force_no_git) and _git_available(root)
    if has_git:
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip().lower()
        code_dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no", "experiments", "zero_nn"],
                text=True,
            ).strip()
        )
        exp_dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(root), "status", "--porcelain", "experiments/molecular_2d_broader_scaffolds"],
                text=True,
            ).strip()
        )
        dirty = code_dirty or exp_dirty
        if c_arg is not None and c_arg != commit and not allow_dirty:
            raise RuntimeError(
                f"Confirmatory provenance failure: --execution-commit {c_arg} != checked-out Git HEAD {commit}"
            )
        if dirty and not allow_dirty:
            raise RuntimeError("Refusing to run M2D-L19B from dirty git checkout. Commit first or pass --allow-dirty.")
        provenance_mode = "verified_git_dirty" if dirty else "verified_git_clean"
    else:
        if c_arg is None:
            raise RuntimeError("Git checkout unavailable (exported bundle): --execution-commit is required.")
        commit = c_arg
        dirty = False
        provenance_mode = "exported_bundle_sha_verified"

    lock_commit = str(lock.get("commit", "")).strip().lower()
    if lock_commit and commit != lock_commit and not allow_dirty:
        raise RuntimeError(
            f"Confirmatory provenance failure: execution commit {commit} != bundle lock commit {lock_commit}"
        )

    verified_code: dict[str, str] = {}
    sealed_map = lock.get("code_sha256")
    if isinstance(sealed_map, dict) and sealed_map:
        check_paths = [p for p in RUNTIME_CODE_REL_PATHS if p in sealed_map]
    else:
        check_paths = []
        if "run_gpu_sha256" in lock:
            sealed_map = {"experiments/molecular_2d_broader_scaffolds/run_gpu.py": lock["run_gpu_sha256"]}
            check_paths = ["experiments/molecular_2d_broader_scaffolds/run_gpu.py"]

    for rel in check_paths:
        fpath = root / rel
        if not fpath.exists():
            if not allow_dirty:
                raise RuntimeError(f"Missing runtime file for SHA-256 verification: {rel}")
            continue
        actual = digest(fpath)
        expected = str(sealed_map[rel]).strip().lower()
        verified_code[rel] = actual
        if actual != expected and not allow_dirty:
            raise RuntimeError(
                f"Confirmatory code digest mismatch on {rel}: actual={actual} != lock={expected}"
            )

    if not has_git and not verified_code and not allow_dirty:
        raise RuntimeError("Exported execution requires sealed code_sha256 or run_gpu_sha256 in bundle lock.json.")

    return {
        "execution_commit": commit,
        "execution_dirty": dirty,
        "provenance_mode": provenance_mode,
        "verified_code_sha256": verified_code,
    }


def save_outputs(out_dir: Path, npz_data: dict[str, np.ndarray], meta: dict) -> None:
    tmp_npz = out_dir / "part_broader_scaffolds.tmp.npz"
    final_npz = out_dir / "part_broader_scaffolds.npz"
    np.savez_compressed(tmp_npz, **npz_data)
    tmp_npz.replace(final_npz)

    tmp_meta = out_dir / "run_meta.tmp.json"
    final_meta = out_dir / "run_meta.json"
    tmp_meta.write_text(json.dumps(meta, sort_keys=True, indent=1, allow_nan=False) + "\n")
    tmp_meta.replace(final_meta)


def run_experiment(
    bundle_dir: Path,
    out_dir: Path,
    *,
    device: str = "cuda",
    batch_size: int = DEFAULT_BATCH_SIZE,
    execution_commit: str | None = None,
    allow_dirty: bool = False,
    prune_hf_cache_after_model: bool = False,
    enforce_zero_gamma_clip: bool = True,
    model_tok_map: dict | None = None,
) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((bundle_dir / "manifest.json").read_bytes())
    for name, expected in manifest.items():
        if digest(bundle_dir / name) != expected:
            raise ValueError(f"Bundle integrity failure on {name}")
    lock = json.loads((bundle_dir / "lock.json").read_bytes())
    prov = resolve_execution_provenance(execution_commit, lock, allow_dirty=allow_dirty)
    exec_commit = prov["execution_commit"]
    exec_dirty = prov["execution_dirty"]
    texts = json.loads((bundle_dir / "texts.json").read_bytes())
    mol = dict(np.load(bundle_dir / "molecular_l19b.npz"))
    panel_views_map = build_panel_mol_views(mol)

    for pname in ("l19_fresh", "l18_broader"):
        n_q = 2 * len(panel_views_map[pname]["test_group"])
        if n_q % batch_size != 0 or batch_size % 3 != 0:
            raise ValueError(f"batch_size={batch_size} incompatible with {pname} (n_q={n_q})")

    npz_data: dict[str, np.ndarray] = {}
    max_spread_global = 0.0

    def _store_scores(prefix: str, tm, ts, fm, fs, spread: float = 0.0):
        nonlocal max_spread_global
        if spread > max_spread_global:
            max_spread_global = spread
        npz_data[f"{prefix}__tail_mean_lp"] = tm
        npz_data[f"{prefix}__tail_sum_lp"] = ts
        npz_data[f"{prefix}__full_mean_lp"] = fm
        npz_data[f"{prefix}__full_sum_lp"] = fs

    meta: dict = {
        "experiment": "M2D-L19B",
        "tier": lock["tier"],
        "seed": SEED,
        "lam_diff": LAM_DIFF,
        "tau_primary": TAU_PRIMARY,
        "alpha_primary": ALPHA_PRIMARY,
        "gamma_max": GAMMA_MAX,
        "enforce_zero_gamma_clip": enforce_zero_gamma_clip,
        "batch_size": batch_size,
        "device": device,
        "precision": "bfloat16" if device == "cuda" else "float32_or_mock",
        "bundle_lock": lock,
        "execution_commit": exec_commit,
        "execution_dirty": exec_dirty,
        "provenance_mode": prov["provenance_mode"],
        "verified_code_sha256": prov["verified_code_sha256"],
        "run_gpu_sha256": digest(Path(__file__).resolve()),
        "models": {},
    }

    model_configs = [
        {"mkey": "qwen", "primary_cut": 21},
        {"mkey": "olmo2", "primary_cut": 24},
    ]

    for cfg in model_configs:
        mkey = cfg["mkey"]
        p_cut = cfg["primary_cut"]
        t_mod = time.time()
        print(f"\n==================== M2D-L19B MODEL: {mkey} (primary=cut{p_cut}) ====================", flush=True)

        local_snapshot: Path | None = None
        if model_tok_map is None:
            import torch

            torch.manual_seed(SEED)
            torch.set_grad_enabled(False)
            model, tok, local_snapshot = load_checkpoint(lock["models"][mkey], device)
        else:
            model, tok = model_tok_map[mkey]

        tok_by_w = {
            wkey: verify_and_build_panel_specs(tok, texts[wkey], texts[wkey]["set_order"])
            for wkey in ("new_wording", "old_wording")
        }
        atlas_by_w = {
            wkey: build_generic_frame_atlas(model, tok, texts[wkey], tok_by_w[wkey], p_cut, device)
            for wkey in ("new_wording", "old_wording")
        }

        # Exact 0.0 preflight parity check on BOTH new_wording and old_wording!
        parity = {
            f"cut{p_cut}_new_wording": check_parity_for_layer(model, tok, texts["new_wording"]["base_neutral_prefix"], p_cut, device),
            f"cut{p_cut}_old_wording": check_parity_for_layer(model, tok, texts["old_wording"]["base_neutral_prefix"], p_cut, device),
        }
        print(f"[{mkey}] Preflight exact 0.0 layer parity PASS for both new_wording and old_wording!", flush=True)

        mod_meta: dict = {
            "repo": lock["models"][mkey]["repo"],
            "revision": lock["models"][mkey]["revision"],
            "primary_cut": p_cut,
            "parity": parity,
            "atlas_stats": {},
            "gamma_diagnostics": {},
            "token_info": {
                wkey: {
                    "pb_len": tok_by_w[wkey]["pb_len"],
                    "set_order": texts[wkey]["set_order"],
                    "set_slices": tok_by_w[wkey]["set_slices"],
                }
                for wkey in ("new_wording", "old_wording")
            },
            "oracles": {"new_wording": [], "old_wording": []},
            "arms": {"l19_fresh": [], "l18_broader": []},
            "arm_wordings": {"l19_fresh": {}, "l18_broader": {}},
            "field_norm_diagnostics": {"l19_fresh": {}, "l18_broader": {}},
            "norm_match_diagnostics": {"l19_fresh": {}, "l18_broader": {}},
        }
        meta["models"][mkey] = mod_meta

        panel_bufs = {
            pkey: {k: [] for k in ("tail_mean", "tail_sum", "full_mean", "full_sum")}
            for pkey in ("l19_fresh", "l18_broader")
        }

        def _rec(pkey: str, wkey: str, aname: str, tm, ts, fm, fs, mean_nrm: float, ta: float):
            mod_meta["arms"][pkey].append(aname)
            mod_meta["arm_wordings"][pkey][aname] = wkey
            panel_bufs[pkey]["tail_mean"].append(tm)
            panel_bufs[pkey]["tail_sum"].append(ts)
            panel_bufs[pkey]["full_mean"].append(fm)
            panel_bufs[pkey]["full_sum"].append(fs)
            mod_meta["field_norm_diagnostics"][pkey][aname] = mean_nrm
            print(f"  [{mkey} {pkey} {wkey}] {aname:46s} norm={mean_nrm:.3f} ({time.time()-ta:5.1f}s)", flush=True)

        import torch

        def _precompute_wording_cache(wkey: str):
            tok_info = tok_by_w[wkey]
            atlas_p = atlas_by_w[wkey]
            specs_full = tok_info["specs"]
            specs_post = [{**sp, "patch_pos": int(sp["patch_pos"]) + 1} for sp in specs_full]
            pre_cache: dict = {}
            w_full_l, g_full_l, ek_full_l, gs_full_l = [], [], [], []
            w_post_l, g_post_l, ek_post_l, gs_post_l = [], [], [], []
            with torch.inference_mode():
                for sp in specs_full:
                    full_ids = sp["full_ids"]
                    ppos = int(sp["patch_pos"])
                    base_ids = torch.tensor(full_ids, dtype=torch.long, device=device)
                    inp_b = base_ids.unsqueeze(0).expand(batch_size, -1)
                    attn_b = torch.ones_like(inp_b)
                    h_pre, kw_pre = capture_pre_cut_state(model, inp_b, attn_b, p_cut)
                    pre_cache[(p_cut, tuple(full_ids), batch_size)] = (h_pre, kw_pre)
                    h_np = h_pre[0, ppos:, :].float().cpu().numpy()
                    wf, gf, ekf, gsf = compute_routing_and_gamma(h_np, atlas_p, tau=TAU_PRIMARY, post_only=False)
                    wp, gp, ekp, gsp = compute_routing_and_gamma(h_np[1:], atlas_p, tau=TAU_PRIMARY, post_only=True)
                    w_full_l.append(wf)
                    g_full_l.append(gf)
                    ek_full_l.append(ekf)
                    gs_full_l.append(gsf)
                    w_post_l.append(wp)
                    g_post_l.append(gp)
                    ek_post_l.append(ekp)
                    gs_post_l.append(gsp)

            mod_meta["atlas_stats"][wkey] = {
                "n_raw": atlas_p["n_raw"],
                "n_valid": atlas_p["n_valid"],
                "n_post_valid": atlas_p["n_post_valid"],
                "mean_rad": float(atlas_p["rad_all"].mean()),
                "colon_rad": float(atlas_p["colon_plane"]["rad"]),
                "post_mean_rad": float(atlas_p["post_mean_plane"]["rad"]),
                "mean_eff_k_with_colon": float(np.mean(ek_full_l)),
                "mean_eff_k_post_only": float(np.mean(ek_post_l)),
            }
            g_diag = {
                "with_colon": {
                    "min": float(min(x["min"] for x in gs_full_l)),
                    "mean": float(np.mean([x["mean"] for x in gs_full_l])),
                    "max": float(max(x["max"] for x in gs_full_l)),
                    "max_raw": float(max(x["max_raw"] for x in gs_full_l)),
                    "total_capped": int(sum(x["n_capped"] for x in gs_full_l)),
                },
                "post_only": {
                    "min": float(min(x["min"] for x in gs_post_l)),
                    "mean": float(np.mean([x["mean"] for x in gs_post_l])),
                    "max": float(max(x["max"] for x in gs_post_l)),
                    "max_raw": float(max(x["max_raw"] for x in gs_post_l)),
                    "total_capped": int(sum(x["n_capped"] for x in gs_post_l)),
                },
            }
            mod_meta["gamma_diagnostics"][wkey] = g_diag
            if enforce_zero_gamma_clip and (
                g_diag["post_only"]["total_capped"] > 0 or g_diag["with_colon"]["total_capped"] > 0
            ):
                raise RuntimeError(f"[{mkey} {wkey}] Zero gamma clipping violated: {g_diag}")
            return specs_full, specs_post, pre_cache, w_full_l, g_full_l, w_post_l, g_post_l

        # =====================================================================
        # WORDING PASS 1: Concrete Site-Neutral `new_wording` (Primary)
        # =====================================================================
        print(f"[{mkey}] Running Wording Pass 1: new_wording (concrete site-neutral)...", flush=True)
        atlas_new = atlas_by_w["new_wording"]
        sf_new, sp_new, cache_new, wf_new, gf_new, wp_new, gp_new = _precompute_wording_cache("new_wording")

        # Shared unpatched & oracle_3 for new_wording
        tm, ts, fm, fs, sp_u, _ = score_specs_single_or_field(model, sf_new, None, None, None, device, batch_size)
        _store_scores(f"{mkey}__new_wording__unpatched", tm, ts, fm, fs, sp_u)

        cp_new = atlas_new["colon_plane"]
        pm_new = atlas_new["post_mean_plane"]
        for oname, sp_use, op_m, vec_o in [
            ("colon_single", sf_new, "add_single", cp_new["oracle_exact"]),
            ("const_post_only_a0.75", sp_new, "add_stream", (ALPHA_PRIMARY * pm_new["oracle_exact"]).astype(np.float32)),
            (
                "dyn_post_only_a0.75",
                sp_new,
                "add_field",
                [
                    (ALPHA_PRIMARY * gp_new[ci][None, :, None] * np.einsum("tm,mkd->ktd", wp_new[ci].astype(np.float64), atlas_new["hc_all"])).astype(np.float32)
                    for ci in range(len(sp_new))
                ],
            ),
            (
                "dyn_with_colon_a0.75",
                sf_new,
                "add_field",
                [
                    (ALPHA_PRIMARY * gf_new[ci][None, :, None] * np.einsum("tm,mkd->ktd", wf_new[ci].astype(np.float64), atlas_new["hc_all"])).astype(np.float32)
                    for ci in range(len(sf_new))
                ],
            ),
        ]:
            tm, ts, fm, fs, sp_o, _ = score_specs_single_or_field(
                model, sp_use, p_cut, op_m, vec_o, device, batch_size, cache_new
            )
            _store_scores(f"{mkey}__new_wording__oracle__{oname}", tm, ts, fm, fs, sp_o)
            mod_meta["oracles"]["new_wording"].append(oname)

        def _get_u_for(pv: dict, atlas_p: dict, mtag: str, swap: bool, sf_vec: np.ndarray | None) -> np.ndarray:
            return np.stack(
                [make_u_2d(pv, mtag, atlas_p["y_all"][m], sign_flips=sf_vec, swap=swap) for m in range(atlas_p["n_valid"])],
                axis=0,
            )

        # ---- Panel 1: L19_BROADER_FRESH (13 new_wording arms) ----
        pv19 = panel_views_map["l19_fresh"]
        sh_19 = make_sign_flips_l19b(f"{mkey}_l19_fresh_po", N_SHUFFLE, n_pairs=len(pv19["cal_group"]))

        # 1. Colon single baseline (alpha = 1.0)
        ta = time.time()
        v_col1 = make_delta_vec(pv19, "topo_ring_live", cp_new["y_f3"], cp_new["basis_f3"], cp_new["rad"], alpha=1.0)
        tm, ts, fm, fs, _, nrm = score_specs_single_or_field(
            model, sf_new, p_cut, "add_single", v_col1, device, batch_size, cache_new
        )
        _rec("l19_fresh", "new_wording", "colon_single__topo_ring_live", tm, ts, fm, fs, nrm, ta)

        # 2-3. Primary dyn_post_only (live & label_swap) capturing exact realized per-(mol,tok) L2 norms
        dyn_post_norms_19: dict[bool, list[np.ndarray]] = {}
        u19_ring_live = _get_u_for(pv19, atlas_new, "topo_ring_live", False, None)
        u19_ring_swap = _get_u_for(pv19, atlas_new, "topo_ring_live", True, None)
        for swap, u_use in ((False, u19_ring_live), (True, u19_ring_swap)):
            ta = time.time()
            aname = "dyn_post_only__topo_ring_live_swap" if swap else "dyn_post_only__topo_ring_live"
            tm, ts, fm, fs, nrm, nrms_list = score_norm_frame_field_molecules(
                model, sp_new, p_cut, wp_new, gp_new, u_use, atlas_new["B_scaled"], ALPHA_PRIMARY,
                device, batch_size, cache_new, return_norms=True,
            )
            dyn_post_norms_19[swap] = nrms_list
            _rec("l19_fresh", "new_wording", aname, tm, ts, fm, fs, nrm, ta)

        # 4-5. Exact per-(mol,tok) float32 norm-matched constant post-colon controls
        for swap in (False, True):
            ta = time.time()
            v_pm_raw = make_delta_vec(pv19, "topo_ring_live", pm_new["y_f3"], pm_new["basis_f3"], pm_new["rad"], alpha=1.0, swap=swap)
            u_pm_dir = unit_or_zero(v_pm_raw).astype(np.float32)
            tm, ts, fm, fs, nrm, err = score_norm_matched_const_molecules(
                model, sp_new, p_cut, u_pm_dir, dyn_post_norms_19[swap], device, batch_size, cache_new
            )
            aname = "const_post_only__topo_ring_live_swap" if swap else "const_post_only__topo_ring_live"
            mod_meta["norm_match_diagnostics"]["l19_fresh"][aname] = err
            _rec("l19_fresh", "new_wording", aname, tm, ts, fm, fs, nrm, ta)

        # 6-13. Shuffles, desc_15d, static_e2e, dyn_with_colon diagnostic, and old_gen_live 2x2 cell
        l19_new_jobs = [
            *[
                (f"dyn_post_only__topo_ring_live_shuf_{i}", "topo_ring_live", sp_new, wp_new, gp_new, False, sf)
                for i, sf in enumerate(sh_19)
            ],
            ("dyn_post_only__desc_15d", "desc_15d", sp_new, wp_new, gp_new, False, None),
            ("dyn_post_only__topo_ring_static_e2e", "topo_ring_static_e2e", sp_new, wp_new, gp_new, False, None),
            ("dyn_post_only__topo_count_glob_live", "topo_count_glob_live", sp_new, wp_new, gp_new, False, None),
            ("dyn_with_colon__topo_ring_live", "topo_ring_live", sf_new, wf_new, gf_new, False, None),
            ("dyn_post_only__topo_old_gen_live", "topo_old_gen_live", sp_new, wp_new, gp_new, False, None),
        ]
        for aname, mtag, sp_u, wl, gl, sw, sfv in l19_new_jobs:
            ta = time.time()
            u_all = u19_ring_live if (mtag == "topo_ring_live" and not sw and sfv is None) else _get_u_for(pv19, atlas_new, mtag, sw, sfv)
            tm, ts, fm, fs, nrm = score_norm_frame_field_molecules(
                model, sp_u, p_cut, wl, gl, u_all, atlas_new["B_scaled"], ALPHA_PRIMARY, device, batch_size, cache_new
            )
            _rec("l19_fresh", "new_wording", aname, tm, ts, fm, fs, nrm, ta)

        # ---- Panel 2: L18_BROADER exploratory replay (4 new_wording arms, reusing cache_new!) ----
        pv18 = panel_views_map["l18_broader"]
        for aname, mtag, sw in [
            ("dyn_post_only__topo_ring_live", "topo_ring_live", False),
            ("dyn_post_only__topo_ring_live_swap", "topo_ring_live", True),
            ("dyn_post_only__topo_ring_static_e2e", "topo_ring_static_e2e", False),
            ("dyn_post_only__topo_old_gen_live", "topo_old_gen_live", False),
        ]:
            ta = time.time()
            u_all = _get_u_for(pv18, atlas_new, mtag, sw, None)
            tm, ts, fm, fs, nrm = score_norm_frame_field_molecules(
                model, sp_new, p_cut, wp_new, gp_new, u_all, atlas_new["B_scaled"], ALPHA_PRIMARY, device, batch_size, cache_new
            )
            _rec("l18_broader", "new_wording", aname, tm, ts, fm, fs, nrm, ta)

        cache_new.clear()
        if device == "cuda":
            torch.cuda.empty_cache()

        # =====================================================================
        # WORDING PASS 2: M2D-L18 `old_wording` (Exact 2x2 Attribution Control)
        # =====================================================================
        print(f"[{mkey}] Running Wording Pass 2: old_wording (2x2 molecular-vs-wording attribution)...", flush=True)
        atlas_old = atlas_by_w["old_wording"]
        sf_old, sp_old, cache_old, wf_old, gf_old, wp_old, gp_old = _precompute_wording_cache("old_wording")

        tm, ts, fm, fs, sp_u, _ = score_specs_single_or_field(model, sf_old, None, None, None, device, batch_size)
        _store_scores(f"{mkey}__old_wording__unpatched", tm, ts, fm, fs, sp_u)

        for oname, sp_use, wl, gl in [
            ("dyn_post_only_a0.75", sp_old, wp_old, gp_old),
            ("dyn_with_colon_a0.75", sf_old, wf_old, gf_old),
        ]:
            vec_o = [
                (ALPHA_PRIMARY * gl[ci][None, :, None] * np.einsum("tm,mkd->ktd", wl[ci].astype(np.float64), atlas_old["hc_all"])).astype(np.float32)
                for ci in range(len(sp_use))
            ]
            tm, ts, fm, fs, sp_o, _ = score_specs_single_or_field(
                model, sp_use, p_cut, "add_field", vec_o, device, batch_size, cache_old
            )
            _store_scores(f"{mkey}__old_wording__oracle__{oname}", tm, ts, fm, fs, sp_o)
            mod_meta["oracles"]["old_wording"].append(oname)

        for pkey, pv in (("l19_fresh", pv19), ("l18_broader", pv18)):
            for aname, mtag in [
                ("old_wording__dyn_post_only__topo_old_gen_live", "topo_old_gen_live"),
                ("old_wording__dyn_post_only__topo_ring_live", "topo_ring_live"),
            ]:
                ta = time.time()
                u_all = _get_u_for(pv, atlas_old, mtag, False, None)
                tm, ts, fm, fs, nrm = score_norm_frame_field_molecules(
                    model, sp_old, p_cut, wp_old, gp_old, u_all, atlas_old["B_scaled"], ALPHA_PRIMARY, device, batch_size, cache_old
                )
                _rec(pkey, "old_wording", aname, tm, ts, fm, fs, nrm, ta)

        cache_old.clear()
        if device == "cuda":
            torch.cuda.empty_cache()

        for pkey in ("l19_fresh", "l18_broader"):
            for k_suf, k_buf in (
                ("tail_mean_lp", "tail_mean"),
                ("tail_sum_lp", "tail_sum"),
                ("full_mean_lp", "full_mean"),
                ("full_sum_lp", "full_sum"),
            ):
                npz_data[f"{mkey}__{pkey}__{k_suf}"] = np.stack(panel_bufs[pkey][k_buf], axis=0)

        mod_meta["elapsed_s"] = round(time.time() - t_mod, 2)
        meta["max_tile_copy_spread"] = max_spread_global
        save_outputs(out_dir, npz_data, meta)
        print(f"[{mkey}] Completed in {mod_meta['elapsed_s']}s", flush=True)

        if model_tok_map is None:
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            if prune_hf_cache_after_model and local_snapshot is not None:
                hub_repo_dir = local_snapshot.parents[1] if len(local_snapshot.parents) >= 2 else None
                if hub_repo_dir is not None and hub_repo_dir.name.startswith("models--"):
                    shutil.rmtree(hub_repo_dir, ignore_errors=True)
                    print(f"[{mkey}] Pruned HF hub cache dir: {hub_repo_dir.name}", flush=True)

    meta["elapsed_s"] = round(time.time() - t0, 2)
    meta["max_tile_copy_spread"] = max_spread_global
    save_outputs(out_dir, npz_data, meta)
    print(f"\n[M2D-L19B] DONE in {meta['elapsed_s']}s | max_tile_copy_spread={max_spread_global:.3e}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--execution-commit", default=None)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--prune-hf-cache-after-model", action="store_true")
    args = ap.parse_args()
    run_experiment(
        args.bundle_dir.resolve(),
        args.out_dir.resolve(),
        device=args.device,
        batch_size=args.batch_size,
        execution_commit=args.execution_commit,
        allow_dirty=args.allow_dirty,
        prune_hf_cache_after_model=args.prune_hf_cache_after_model,
    )


if __name__ == "__main__":
    main()
