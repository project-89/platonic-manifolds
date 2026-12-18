"""Git-locked confirmatory runner, summary checker, and full bit-exact replay verifier for R-X10."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np
import scipy

from . import baselines, physics, score, world
from .world import require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCOPES = (
    Path("experiments/geometry_of_number/faithful_crystal"),
    Path("experiments/geometry_of_number/faithful_crystal_proof"),
)


def encode(obj):
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(folder):
    """Deterministic artifact manifest (excludes volatile wall-clock runtime.json)."""
    return "".join(
        f"{digest(p.read_bytes())}  {p.name}\n"
        for p in sorted(folder.iterdir())
        if p.suffix in (".npz", ".json") and p.name != "runtime.json"
    )


def lock(repo, commit):
    """Bind executing checkout `ROOT` strictly to clean `commit` across both scoped directories."""
    repo_path = Path(repo).resolve()
    require(
        repo_path == ROOT.resolve(),
        f"--repo ({repo_path}) must resolve to executing checkout ({ROOT.resolve()})",
    )

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo_path), *args])

    full = git("rev-parse", commit + "^{commit}").decode().strip()
    require(full == commit, "Provide full 40-char commit SHA")
    head = git("rev-parse", "HEAD").decode().strip()
    require(head == commit, f"Executing repo HEAD ({head}) must match pin ({commit})")
    porcelain = git("status", "--porcelain", "--", *(str(s) for s in SCOPES)).decode().strip()
    require(porcelain == "", f"Dirty scoped working tree:\n{porcelain}")

    files = {}
    for scope in SCOPES:
        tracked = git("ls-tree", "--name-only", "-r", commit, "--", str(scope)).decode().splitlines()
        local = sorted(
            str(p.relative_to(ROOT))
            for p in (ROOT / scope).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        )
        require(sorted(tracked) == local, f"Clean git inventory mismatch in {scope}")
        for name in tracked:
            data = git("show", f"{commit}:{name}")
            require(data == (ROOT / name).read_bytes(), f"Dirty file {name}")
            files[name] = digest(data)
    require(str(SCOPES[0] / "PROTOCOL.md") in files, "PROTOCOL.md missing")
    require(str(SCOPES[1] / "receipt.json") in files, "Lean receipt.json missing")
    return dict(
        commit=commit,
        files=files,
        pre_run_bundle_sha256=digest(encode(files).encode()),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        platform=sys.platform,
        machine=platform.machine(),
        locked_physics_params=physics.LOCKED_PARAMS,
    )


def save_npz(folder, name, data):
    with (folder / f"{name}.npz").open("xb") as handle:
        np.savez_compressed(handle, **data)


def load_npz(folder, name):
    with np.load(folder / f"{name}.npz", allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    for k, v in out.items():
        if np.issubdtype(v.dtype, np.number):
            require(bool(np.isfinite(v).all()), f"Nonfinite array {k} in {name}")
    return out


def _get_or_run(folder, name, fn, create):
    if create:
        res = fn()
        save_npz(folder, name, res)
    return load_npz(folder, name)


def _subset_public(pub, idx):
    return dict(
        N=pub["N"],
        n_ops=pub["n_ops"],
        world_ids=pub["world_ids"][idx],
        obs_edges=pub["obs_edges"][idx],
    )


def _subset_answers(ans, idx):
    return {
        k: (v if k in ("N", "kind", "group_name", "rel_orders") else v[idx])
        for k, v in ans.items()
    }


def _pack_split(d):
    return {k: (np.array(v) if isinstance(v, str) else v) for k, v in d.items()}


def process(folder, create):
    splits = world.generate_all_splits()

    # Save or verify exact deterministic split ground-truth archives
    for name, (pub, ans) in splits.items():
        p_packed = _pack_split(pub)
        a_packed = _pack_split(ans)
        if create:
            save_npz(folder, f"{name}_public", p_packed)
            save_npz(folder, f"{name}_answers", a_packed)
        else:
            sp = load_npz(folder, f"{name}_public")
            sa = load_npz(folder, f"{name}_answers")
            for k in p_packed:
                require(np.array_equal(sp[k], p_packed[k]), f"{name}_public mismatch on {k}")
            for k in a_packed:
                require(np.array_equal(sa[k], a_packed[k]), f"{name}_answers mismatch on {k}")

    # Dev hyperparameter selection (STRICTLY on disjoint dev_f13 + dev_f19 + dev_a4)
    if create:
        dev_sel = baselines.select_dev_hyperparameters(splits, score)
        (folder / "dev_selection.json").write_text(encode(dev_sel))
    else:
        dev_sel = json.loads((folder / "dev_selection.json").read_text())

    p_hf = dev_sel["huber_flow_infonce"]["params"]
    p_tf = dev_sel["tukey_flow_infonce"]["params"]
    p_ung = dev_sel["ungated_clr_infonce"]["params"]
    p_hi = dev_sel["huber_irls_procrustes"]["params"]
    p_ti = dev_sel["tukey_irls_procrustes"]["params"]

    monitored_recs = []

    # ── SPLIT A: Composite Shadow-Collapse Immunity + Prime Control ───────────
    pa = physics.LOCKED_PARAMS["split_a"]
    split_a_metrics = {
        arm: {} for arm in ("live_infonce", "live_nematic", "frozen_k_infonce", "abelian_so2_infonce")
    }
    for key, D, crt_mods, tag_off in (
        ("z15", 6, (3, 5), 0),
        ("z21", 9, (3, 7), 1),
    ):
        pub, ans = splits[f"eval_a_{key}"]
        arm_fns = dict(
            live_infonce=lambda p=pub, D_=D, o=tag_off: physics.simulate_batch(
                p, D=D_, mode="live", steps=pa["steps"], gamma2=pa["gamma2"], gamma_d=pa["gamma_d"],
                r_clr=pa["r_clr"], n_restarts=pa["n_restarts"], init_seed_tag=500 + o, check_capital=True,
            ),
            live_nematic=lambda p=pub, D_=D, o=tag_off: physics.simulate_batch(
                p, D=D_, mode="live", steps=pa["steps"], gamma2=pa["gamma2"], gamma_d=0.0,
                r_clr=pa["r_clr"], n_restarts=pa["n_restarts"], init_seed_tag=500 + o, check_capital=False,
            ),
            frozen_k_infonce=lambda p=pub, D_=D, o=tag_off: physics.simulate_batch(
                p, D=D_, mode="frozen_k", steps=pa["steps"], gamma2=pa["gamma2"], gamma_d=pa["gamma_d"],
                r_clr=pa["r_clr"], n_restarts=pa["n_restarts"], init_seed_tag=500 + o, check_capital=False,
            ),
            abelian_so2_infonce=lambda p=pub, o=tag_off: physics.simulate_batch(
                p, D=2, mode="abelian_so2", steps=pa["steps"], gamma2=pa["gamma2"], gamma_d=pa["gamma_d"],
                r_clr=pa["r_clr"], n_restarts=pa["n_restarts"], init_seed_tag=500 + o, check_capital=False,
            ),
        )
        for arm, fn in arm_fns.items():
            rec = _get_or_run(folder, f"eval_a_{key}_{arm}", fn, create)
            if arm == "live_infonce":
                monitored_recs.append(rec)
            split_a_metrics[arm][key] = score.score_ring_batch(rec, pub, ans, compute_crt_mods=crt_mods)

    pub_f17, ans_f17 = splits["eval_a_f17"]
    for D_f17 in (6, 9):
        rec = _get_or_run(
            folder,
            f"eval_a_f17_so{D_f17}",
            lambda D_=D_f17: physics.simulate_batch(
                pub_f17, D=D_, mode="live", steps=pa["steps"], gamma2=pa["gamma2"], gamma_d=pa["gamma_d"],
                r_clr=pa["r_clr"], n_restarts=pa["n_restarts"], init_seed_tag=520 + D_, check_capital=True,
            ),
            create,
        )
        monitored_recs.append(rec)
        split_a_metrics[f"f17_so{D_f17}"] = score.score_ring_batch(rec, pub_f17, ans_f17)

    # ── SPLIT B1: Corrupted Prime Fields (16 F_13 + 16 F_19) ──────────────────
    pb = physics.LOCKED_PARAMS["split_b"]
    b_arms = (
        "live_infonce", "live_nematic", "huber_flow_infonce", "tukey_flow_infonce",
        "ungated_clr_infonce", "frozen_k_infonce", "abelian_so2_infonce",
        "transition_table", "huber_irls_procrustes", "tukey_irls_procrustes",
    )
    split_b_corrupt_metrics = {arm: {} for arm in b_arms}
    eval_b_f19_live_rec = None

    for fld, o in (("f13", 0), ("f19", 1)):
        pub, ans = splits[f"eval_b_{fld}"]
        arm_fns = dict(
            live_infonce=lambda p=pub, o_=o: physics.simulate_batch(
                p, D=pb["D"], mode="live", steps=pb["steps"], gamma2=pb["gamma2"], gamma_d=pb["gamma_d"],
                r_clr=pb["r_clr"], n_restarts=pb["n_restarts"], init_seed_tag=600 + o_, check_capital=True,
            ),
            live_nematic=lambda p=pub, o_=o: physics.simulate_batch(
                p, D=pb["D"], mode="live", steps=pb["steps"], gamma2=pb["gamma2"], gamma_d=0.0,
                r_clr=pb["r_clr"], n_restarts=pb["n_restarts"], init_seed_tag=600 + o_, check_capital=False,
            ),
            huber_flow_infonce=lambda p=pub, o_=o: physics.simulate_batch(
                p, D=pb["D"], mode="huber_flow", steps=pb["steps"], gamma2=pb["gamma2"], gamma_d=pb["gamma_d"],
                r_clr=pb["r_clr"], n_restarts=pb["n_restarts"], init_seed_tag=600 + o_, **p_hf,
            ),
            tukey_flow_infonce=lambda p=pub, o_=o: physics.simulate_batch(
                p, D=pb["D"], mode="tukey_flow", steps=pb["steps"], gamma2=pb["gamma2"], gamma_d=pb["gamma_d"],
                r_clr=pb["r_clr"], n_restarts=pb["n_restarts"], init_seed_tag=600 + o_, **p_tf,
            ),
            ungated_clr_infonce=lambda p=pub, o_=o: physics.simulate_batch(
                p, D=pb["D"], mode="ungated_clr", steps=pb["steps"], gamma2=pb["gamma2"], gamma_d=pb["gamma_d"],
                r_clr=pb["r_clr"], n_restarts=pb["n_restarts"], init_seed_tag=600 + o_, **p_ung,
            ),
            frozen_k_infonce=lambda p=pub, o_=o: physics.simulate_batch(
                p, D=pb["D"], mode="frozen_k", steps=pb["steps"], gamma2=pb["gamma2"], gamma_d=pb["gamma_d"],
                r_clr=pb["r_clr"], n_restarts=pb["n_restarts"], init_seed_tag=600 + o_,
            ),
            abelian_so2_infonce=lambda p=pub, o_=o: physics.simulate_batch(
                p, D=2, mode="abelian_so2", steps=pb["steps"], gamma2=pb["gamma2"], gamma_d=pb["gamma_d"],
                r_clr=pb["r_clr"], n_restarts=pb["n_restarts"], init_seed_tag=600 + o_,
            ),
            transition_table=lambda p=pub: baselines.run_transition_table(p),
            huber_irls_procrustes=lambda p=pub, o_=o: baselines.run_alt_procrustes(
                p, D=pb["D"], weight_mode="huber", n_restarts=pb["n_restarts"], seed_tag=630 + o_, **p_hi
            ),
            tukey_irls_procrustes=lambda p=pub, o_=o: baselines.run_alt_procrustes(
                p, D=pb["D"], weight_mode="tukey", n_restarts=pb["n_restarts"], seed_tag=640 + o_, **p_ti
            ),
        )
        for arm in b_arms:
            rec = _get_or_run(folder, f"eval_b_{fld}_{arm}", arm_fns[arm], create)
            if arm == "live_infonce":
                monitored_recs.append(rec)
                if fld == "f19":
                    eval_b_f19_live_rec = rec
            if arm == "transition_table":
                split_b_corrupt_metrics[arm][fld] = score.score_ring_transition_table(rec, pub, ans)
            else:
                split_b_corrupt_metrics[arm][fld] = score.score_ring_batch(rec, pub, ans)

    # ── SPLIT B2: Clean Settled Crystals -> Violent Curvature Kick & Online Betrayal Shock
    shock_arms = (
        "pre_clean", "live_post_kick", "frozen_r_post_kick",
        "live_post_shock", "frozen_k_post_shock", "ungated_clr_post_shock",
        "huber_post_shock", "restored_post_shock",
    )
    split_b_shock_metrics = {arm: {} for arm in shock_arms}
    restored_shock_diffs = []
    shock_pre_diffs = []
    shock_pre_betrayed_diag = {}

    for fld, o in (("f13", 0), ("f19", 1)):
        pub, ans = splits[f"eval_b_shock_{fld}"]
        shock_edges = pub["shock_obs_edges"]
        bmask = ans["betrayed_mask"]

        pre_rec = _get_or_run(
            folder,
            f"eval_b_shock_{fld}_pre_clean",
            lambda p=pub, o_=o: physics.simulate_batch(
                p, D=pb["D"], mode="live", steps=pb["steps"], gamma2=pb["gamma2"], gamma_d=pb["gamma_d"],
                r_clr=pb["r_clr"], n_restarts=pb["n_restarts"], init_seed_tag=670 + o_, check_capital=True,
            ),
            create,
        )
        monitored_recs.append(pre_rec)
        split_b_shock_metrics["pre_clean"][fld] = score.score_ring_batch(pre_rec, pub, ans)
        k_bet = pre_rec["K"][bmask]
        k_oth = pre_rec["K"][~bmask]
        shock_pre_betrayed_diag[fld] = dict(
            n_betrayed_edges=int(k_bet.size),
            pre_shock_betrayed_K_mean=float(np.mean(k_bet)),
            pre_shock_betrayed_K_min=float(np.min(k_bet)),
            pre_shock_unbetrayed_K_mean=float(np.mean(k_oth)),
        )

        # Fork 4a: Violent SO(6) curvature kick eps=2.0 to R_mul (identical kicked start!)
        U_kick = physics.make_curvature_kick(pub["world_ids"], pb["D"], pb["kick_eps"], seed_tag=7711)
        R_kicked = pre_rec["R"].copy()
        R_kicked[:, 1] = np.einsum("wij,wjk->wik", U_kick, R_kicked[:, 1])

        kick_fns = dict(
            live_post_kick=lambda p=pub, Q0=pre_rec["Q"], R0=R_kicked, K0=pre_rec["K"]: physics.simulate_from_snapshot(
                p["obs_edges"], Q0, R0, K0, mode="live", steps=pb["kick_steps"],
                gamma2=pb["gamma2"], gamma_d=pb["gamma_d"], r_clr=pb["r_clr"], check_capital=True,
            ),
            frozen_r_post_kick=lambda p=pub, Q0=pre_rec["Q"], R0=R_kicked, K0=pre_rec["K"]: physics.simulate_from_snapshot(
                p["obs_edges"], Q0, R0, K0, mode="frozen_r", steps=pb["kick_steps"],
                gamma2=pb["gamma2"], gamma_d=pb["gamma_d"], r_clr=pb["r_clr"], check_capital=False,
            ),
        )
        kick_recs = {}
        for arm, fn in kick_fns.items():
            rec = _get_or_run(folder, f"eval_b_shock_{fld}_{arm}", fn, create)
            kick_recs[arm] = rec
            if arm == "live_post_kick":
                monitored_recs.append(rec)
            for arr, ref in (("Q_pre", pre_rec["Q"]), ("R_pre", R_kicked), ("K_pre", pre_rec["K"])):
                shock_pre_diffs.append(float(np.max(np.abs(rec[arr] - ref))))
            split_b_shock_metrics[arm][fld] = score.score_ring_batch(rec, pub, ans)
        shock_pre_diffs.append(float(np.max(np.abs(kick_recs["frozen_r_post_kick"]["F_start"] - kick_recs["live_post_kick"]["F_start"]))))

        # Fork 4b: Online 2-edge betrayal shock from bit-identical settled crystal
        shock_fns = dict(
            live_post_shock=lambda se=shock_edges, Q0=pre_rec["Q"], R0=pre_rec["R"], K0=pre_rec["K"]: physics.simulate_from_snapshot(
                se, Q0, R0, K0, mode="live", steps=pb["shock_steps"],
                gamma2=pb["gamma2"], gamma_d=pb["gamma_d"], r_clr=pb["r_clr"], check_capital=True,
            ),
            frozen_k_post_shock=lambda se=shock_edges, Q0=pre_rec["Q"], R0=pre_rec["R"], K0=pre_rec["K"]: physics.simulate_from_snapshot(
                se, Q0, R0, K0, mode="frozen_k", steps=pb["shock_steps"],
                gamma2=pb["gamma2"], gamma_d=pb["gamma_d"], r_clr=pb["r_clr"], check_capital=False,
            ),
            ungated_clr_post_shock=lambda se=shock_edges, Q0=pre_rec["Q"], R0=pre_rec["R"], K0=pre_rec["K"]: physics.simulate_from_snapshot(
                se, Q0, R0, K0, mode="ungated_clr", steps=pb["shock_steps"],
                gamma2=pb["gamma2"], gamma_d=pb["gamma_d"], r_clr=pb["r_clr"], check_capital=False, **p_ung,
            ),
            huber_post_shock=lambda se=shock_edges, Q0=pre_rec["Q"], R0=pre_rec["R"], K0=pre_rec["K"]: physics.simulate_from_snapshot(
                se, Q0, R0, K0, mode="huber_flow", steps=pb["shock_steps"],
                gamma2=pb["gamma2"], gamma_d=pb["gamma_d"], r_clr=pb["r_clr"], check_capital=False, **p_hf,
            ),
            restored_post_shock=lambda se=shock_edges, Q0=pre_rec["Q"], R0=pre_rec["R"], K0=pre_rec["K"]: physics.simulate_from_snapshot(
                se, Q0, R0, K0, mode="live", steps=pb["shock_steps"],
                gamma2=pb["gamma2"], gamma_d=pb["gamma_d"], r_clr=pb["r_clr"], check_capital=False, restore_verify=True,
            ),
        )
        live_s_rec = None
        rest_s_rec = None
        shock_recs = {}
        for arm, fn in shock_fns.items():
            rec = _get_or_run(folder, f"eval_b_shock_{fld}_{arm}", fn, create)
            shock_recs[arm] = rec
            if arm == "live_post_shock":
                monitored_recs.append(rec)
                live_s_rec = rec
            if arm == "restored_post_shock":
                rest_s_rec = rec
            for arr, ref in (("Q_pre", pre_rec["Q"]), ("R_pre", pre_rec["R"]), ("K_pre", pre_rec["K"])):
                shock_pre_diffs.append(float(np.max(np.abs(rec[arr] - ref))))
            split_b_shock_metrics[arm][fld] = score.score_ring_batch(
                rec, pub, ans, obs_edges_override=shock_edges, betrayed_mask=bmask
            )
        for arm in ("frozen_k_post_shock", "ungated_clr_post_shock", "restored_post_shock"):
            shock_pre_diffs.append(float(np.max(np.abs(shock_recs[arm]["F_start"] - live_s_rec["F_start"]))))
        for arr in ("Q", "R", "K", "W"):
            restored_shock_diffs.append(float(np.max(np.abs(rest_s_rec[arr] - live_s_rec[arr]))))

    # ── SPLIT C: Beyond Arithmetic — Emergent 3D Symmetry (20 A_4 + 20 S_4) ───
    pc = physics.LOCKED_PARAMS["split_c"]
    c_arms = (
        "live_infonce", "live_nematic", "huber_flow_infonce", "tukey_flow_infonce",
        "ungated_clr_infonce", "frozen_k_infonce", "abelian_so2_infonce",
        "transition_table", "huber_irls_procrustes", "tukey_irls_procrustes",
        "live_fork", "preserved_k_held", "scrambled_k_held", "restored_k",
    )
    split_c_metrics = {arm: {} for arm in c_arms}
    restored_c_diffs = []
    fork_pre_diffs = []
    fork_sorted_k_diffs = []
    eval_c_s4_live_rec = None

    for grp, D_g, o in (("a4", 3, 0), ("s4", 6, 1)):
        pub, ans = splits[f"eval_c_{grp}"]
        arm_fns = dict(
            live_infonce=lambda p=pub, D_=D_g, o_=o: physics.simulate_batch(
                p, D=D_, mode="live", steps=pc["steps"], gamma2=pc["gamma2"], gamma_d=pc["gamma_d"],
                r_clr=pc["r_clr"], n_restarts=pc["n_restarts"], init_seed_tag=700 + o_, check_capital=True,
            ),
            live_nematic=lambda p=pub, D_=D_g, o_=o: physics.simulate_batch(
                p, D=D_, mode="live", steps=pc["steps"], gamma2=pc["gamma2"], gamma_d=0.0,
                r_clr=pc["r_clr"], n_restarts=pc["n_restarts"], init_seed_tag=700 + o_, check_capital=False,
            ),
            huber_flow_infonce=lambda p=pub, D_=D_g, o_=o: physics.simulate_batch(
                p, D=D_, mode="huber_flow", steps=pc["steps"], gamma2=pc["gamma2"], gamma_d=pc["gamma_d"],
                r_clr=pc["r_clr"], n_restarts=pc["n_restarts"], init_seed_tag=700 + o_, **p_hf,
            ),
            tukey_flow_infonce=lambda p=pub, D_=D_g, o_=o: physics.simulate_batch(
                p, D=D_, mode="tukey_flow", steps=pc["steps"], gamma2=pc["gamma2"], gamma_d=pc["gamma_d"],
                r_clr=pc["r_clr"], n_restarts=pc["n_restarts"], init_seed_tag=700 + o_, **p_tf,
            ),
            ungated_clr_infonce=lambda p=pub, D_=D_g, o_=o: physics.simulate_batch(
                p, D=D_, mode="ungated_clr", steps=pc["steps"], gamma2=pc["gamma2"], gamma_d=pc["gamma_d"],
                r_clr=pc["r_clr"], n_restarts=pc["n_restarts"], init_seed_tag=700 + o_, **p_ung,
            ),
            frozen_k_infonce=lambda p=pub, D_=D_g, o_=o: physics.simulate_batch(
                p, D=D_, mode="frozen_k", steps=pc["steps"], gamma2=pc["gamma2"], gamma_d=pc["gamma_d"],
                r_clr=pc["r_clr"], n_restarts=pc["n_restarts"], init_seed_tag=700 + o_,
            ),
            abelian_so2_infonce=lambda p=pub, o_=o: physics.simulate_batch(
                p, D=2, mode="abelian_so2", steps=pc["steps"], gamma2=pc["gamma2"], gamma_d=pc["gamma_d"],
                r_clr=pc["r_clr"], n_restarts=pc["n_restarts"], init_seed_tag=700 + o_,
            ),
            transition_table=lambda p=pub: baselines.run_transition_table(p),
            huber_irls_procrustes=lambda p=pub, D_=D_g, o_=o: baselines.run_alt_procrustes(
                p, D=D_, weight_mode="huber", n_restarts=pc["n_restarts"], seed_tag=730 + o_, **p_hi
            ),
            tukey_irls_procrustes=lambda p=pub, D_=D_g, o_=o: baselines.run_alt_procrustes(
                p, D=D_, weight_mode="tukey", n_restarts=pc["n_restarts"], seed_tag=740 + o_, **p_ti
            ),
            live_fork=lambda p=pub, D_=D_g, o_=o: physics.simulate_batch(
                p, D=D_, mode="live_fork", steps=pc["steps"], gamma2=pc["gamma2"], gamma_d=pc["gamma_d"],
                r_clr=pc["r_clr"], n_restarts=pc["n_restarts"], init_seed_tag=700 + o_,
                intervention_step=pc["intervention_step"], select_at_intervention=True,
            ),
            preserved_k_held=lambda p=pub, D_=D_g, o_=o: physics.simulate_batch(
                p, D=D_, mode="preserved_k_held", steps=pc["steps"], gamma2=pc["gamma2"], gamma_d=pc["gamma_d"],
                r_clr=pc["r_clr"], n_restarts=pc["n_restarts"], init_seed_tag=700 + o_,
                intervention_step=pc["intervention_step"], select_at_intervention=True,
            ),
            scrambled_k_held=lambda p=pub, D_=D_g, o_=o: physics.simulate_batch(
                p, D=D_, mode="scrambled_k_held", steps=pc["steps"], gamma2=pc["gamma2"], gamma_d=pc["gamma_d"],
                r_clr=pc["r_clr"], n_restarts=pc["n_restarts"], init_seed_tag=700 + o_,
                intervention_step=pc["intervention_step"], select_at_intervention=True,
            ),
            restored_k=lambda p=pub, D_=D_g, o_=o: physics.simulate_batch(
                p, D=D_, mode="restored_k", steps=pc["steps"], gamma2=pc["gamma2"], gamma_d=pc["gamma_d"],
                r_clr=pc["r_clr"], n_restarts=pc["n_restarts"], init_seed_tag=700 + o_,
                intervention_step=pc["intervention_step"], select_at_intervention=False,
            ),
        )
        recs_grp = {}
        for arm in c_arms:
            rec = _get_or_run(folder, f"eval_c_{grp}_{arm}", arm_fns[arm], create)
            recs_grp[arm] = rec
            if arm == "live_infonce":
                monitored_recs.append(rec)
                if grp == "s4":
                    eval_c_s4_live_rec = rec
            if arm == "transition_table":
                split_c_metrics[arm][grp] = score.score_group_transition_table(rec, pub, ans)
            else:
                split_c_metrics[arm][grp] = score.score_group_batch(rec, pub, ans)

        for arr in ("Q", "R", "K", "W"):
            restored_c_diffs.append(float(np.max(np.abs(recs_grp["restored_k"][arr] - recs_grp["live_infonce"][arr]))))
        for arr in ("Q_at_int", "R_at_int", "K_at_int", "F_at_int"):
            for other in ("preserved_k_held", "scrambled_k_held"):
                fork_pre_diffs.append(float(np.max(np.abs(recs_grp[other][arr] - recs_grp["live_fork"][arr]))))
        pk_sort = np.sort(recs_grp["preserved_k_held"]["K"], axis=-1)
        sk_sort = np.sort(recs_grp["scrambled_k_held"]["K"], axis=-1)
        fork_sorted_k_diffs.append(float(np.max(np.abs(pk_sort - sk_sort))))

    # ── Step-halving numerical refinement (noncontiguous world_ids [0, 5, 10, 15] on F_19 & S_4)
    ref_idx = np.array([0, 5, 10, 15], dtype=np.int64)
    coarse_diffs = []
    per_family_ref = {}

    ref_specs = (
        ("f19", splits["eval_b_f19"], eval_b_f19_live_rec, pb["D"], pb["gamma2"], pb["gamma_d"], pb["r_clr"], 601, "ring"),
        ("s4", splits["eval_c_s4"], eval_c_s4_live_rec, 6, pc["gamma2"], pc["gamma_d"], pc["r_clr"], 701, "group"),
    )
    for tag, (pub, ans), eval_rec, D_, g2_, gd_, rc_, stag, kind in ref_specs:
        sub_pub = _subset_public(pub, ref_idx)
        sub_ans = _subset_answers(ans, ref_idx)
        c_sub = _get_or_run(
            folder, f"refine_{tag}_coarse",
            lambda p=sub_pub, D=D_, g2=g2_, gd=gd_, rc=rc_, st=stag: physics.simulate_batch(
                p, D=D, mode="live", steps=2500, dt=physics.LOCKED_PARAMS["dt"],
                gamma2=g2, gamma_d=gd, r_clr=rc, n_restarts=5, init_seed_tag=st, check_capital=False,
            ),
            create,
        )
        f_sub = _get_or_run(
            folder, f"refine_{tag}_fine",
            lambda p=sub_pub, D=D_, g2=g2_, gd=gd_, rc=rc_, st=stag: physics.simulate_batch(
                p, D=D, mode="live", steps=physics.LOCKED_PARAMS["refinement_steps"],
                dt=physics.LOCKED_PARAMS["refinement_dt"],
                gamma2=g2, gamma_d=gd, r_clr=rc, n_restarts=5, init_seed_tag=st, check_capital=True,
            ),
            create,
        )
        fam_coarse_diff = float(max(float(np.max(np.abs(c_sub[arr] - eval_rec[arr][ref_idx]))) for arr in ("Q", "R", "K")))
        coarse_diffs.append(fam_coarse_diff)
        if kind == "ring":
            mc = score.score_ring_batch(c_sub, sub_pub, sub_ans)
            mf = score.score_ring_batch(f_sub, sub_pub, sub_ans)
            acc_k, err_k = "arith_acc", "comm_err"
        else:
            mc = score.score_group_batch(c_sub, sub_pub, sub_ans)
            mf = score.score_group_batch(f_sub, sub_pub, sub_ans)
            acc_k, err_k = "group_acc", "rel_err"
        per_family_ref[tag] = dict(
            coarse_vs_eval_max_diff=fam_coarse_diff,
            fine_min_dF_all=float(f_sub["min_dF_all"]),
            err_metric=err_k,
            abs_mean_acc_diff=float(abs(float(np.mean(mc[acc_k])) - float(np.mean(mf[acc_k])))),
            abs_mean_held_align_diff=float(abs(float(np.mean(mc["held_align"])) - float(np.mean(mf["held_align"])))),
            abs_mean_err_diff=float(abs(float(np.mean(mc[err_k])) - float(np.mean(mf[err_k])))),
        )

    gate1_info = dict(
        live_min_dF_all=float(min(float(r["min_dF_all"]) for r in monitored_recs)),
        live_balance_err=float(max(float(r["balance_err"]) for r in monitored_recs)),
        max_ortho_err=float(max(float(r["ortho_err"]) for r in monitored_recs)),
        max_det_err=float(max(float(r["det_err"]) for r in monitored_recs)),
        max_norm_err=float(max(float(r["norm_err"]) for r in monitored_recs)),
        restored_c_max_diff=float(max(restored_c_diffs)),
        restored_shock_max_diff=float(max(restored_shock_diffs)),
        causal_fork_pre_int_max_diff=float(max(fork_pre_diffs)),
        causal_fork_sorted_k_max_diff=float(max(fork_sorted_k_diffs)),
        shock_fork_pre_state_max_diff=float(max(shock_pre_diffs)),
        refinement=dict(
            subset_world_indices=ref_idx.tolist(),
            dt_coarse=physics.LOCKED_PARAMS["dt"],
            dt_fine=physics.LOCKED_PARAMS["refinement_dt"],
            steps_coarse=2500,
            steps_fine=physics.LOCKED_PARAMS["refinement_steps"],
            coarse_vs_eval_max_diff=float(max(coarse_diffs)),
            fine_min_dF_all=float(min(v["fine_min_dF_all"] for v in per_family_ref.values())),
            max_abs_mean_acc_diff=float(max(v["abs_mean_acc_diff"] for v in per_family_ref.values())),
            max_abs_mean_held_align_diff=float(max(v["abs_mean_held_align_diff"] for v in per_family_ref.values())),
            max_abs_mean_err_diff=float(max(v["abs_mean_err_diff"] for v in per_family_ref.values())),
            per_family=per_family_ref,
        ),
    )

    # Exact composition-constituent overlap diagnostics across all evaluation splits
    zshot_overlaps = {}
    for key in ("eval_a_z15", "eval_a_z21", "eval_a_f17", "eval_b_f13", "eval_b_f19", "eval_b_shock_f13", "eval_b_shock_f19"):
        p, a = splits[key]
        # Ring: zshot_mr = mul(add(x)) = op1(op0(x)); zshot_rm = add(mul(x)) = op0(op1(x))
        frac, nb, nt = score._zshot_overlap_frac(p["obs_edges"], a["is_true"], a["zshot_mr"], a["zshot_rm"])
        zshot_overlaps[key] = dict(frac=frac, both_observed=nb, total_queries=nt)
    for key in ("eval_c_a4", "eval_c_s4"):
        p, a = splits[key]
        # Group: zshot_21 = op1(op0(x)); zshot_12 = op0(op1(x))
        frac, nb, nt = score._zshot_overlap_frac(p["obs_edges"], a["is_true"], a["zshot_21"], a["zshot_12"])
        zshot_overlaps[key] = dict(frac=frac, both_observed=nb, total_queries=nt)

    confirmatory = score.evaluate_all_gates(
        gate1_info=gate1_info,
        split_a_metrics=split_a_metrics,
        split_b_corrupt_metrics=split_b_corrupt_metrics,
        split_b_shock_metrics=split_b_shock_metrics,
        split_c_metrics=split_c_metrics,
        zshot_overlaps=zshot_overlaps,
        shock_pre_betrayed_diag=shock_pre_betrayed_diag,
    )

    return dict(
        tier="PRELIMINARY / EXPLORATORY",
        study="R-X10 · Faithful Crystals: Boltzmann Self-Distinguishability, Shadow-Collapse Immunity, Online Immune Cauterization, and Emergent 3D Symmetry",
        splits=dict(
            dev=dict(f13=world.DEV_PER_FAMILY, f19=world.DEV_PER_FAMILY, a4=world.DEV_PER_FAMILY),
            eval_a=dict(z15=world.EVAL_A_COMPOSITE, z21=world.EVAL_A_COMPOSITE, f17=world.EVAL_A_PRIME),
            eval_b_corrupt=dict(f13=world.EVAL_B_PER_FIELD, f19=world.EVAL_B_PER_FIELD),
            eval_b_shock=dict(f13=world.EVAL_B_SHOCK_PER_FIELD, f19=world.EVAL_B_SHOCK_PER_FIELD),
            eval_c=dict(a4=world.EVAL_C_PER_GROUP, s4=world.EVAL_C_PER_GROUP),
        ),
        dev_selection=dev_sel,
        confirmatory=confirmatory,
    )


def verify_archive_lock(archive_dir, repo=ROOT):
    """Authenticate archive manifest and bind executing checkout + clean HEAD strictly to lock.json."""
    require(manifest(archive_dir) == (archive_dir / "receipts.sha256").read_text(), "Archive manifest mismatch")
    archived = json.loads((archive_dir / "lock.json").read_text())
    current = lock(repo, archived["commit"])
    require(
        current["pre_run_bundle_sha256"] == archived["pre_run_bundle_sha256"],
        "Executing source bundle digest mismatch against archived lock.json",
    )
    require(current["files"] == archived["files"], "Executing scoped file digests mismatch")
    require(
        current["locked_physics_params"] == archived["locked_physics_params"],
        "Executing locked_physics_params mismatch",
    )
    return archived, current


def verify_full_replay(archive_dir, repo=ROOT):
    """Genuine full deterministic replay: bind executing checkout & HEAD first, rerun everything into a
    clean temporary folder, and verify literal dtype + shape + contiguous bytes of every NPZ & JSON.
    """
    verify_archive_lock(archive_dir, repo=repo)
    with tempfile.TemporaryDirectory() as tmp:
        replay_dir = Path(tmp) / "replay"
        replay_dir.mkdir()
        report = process(replay_dir, create=True)
        (replay_dir / "report.json").write_text(encode(report))

        for name in ("dev_selection.json", "report.json"):
            require(
                (replay_dir / name).read_bytes() == (archive_dir / name).read_bytes(),
                f"Full replay JSON mismatch on {name}",
            )

        expected_npzs = sorted(p.name for p in archive_dir.iterdir() if p.suffix == ".npz")
        replayed_npzs = sorted(p.name for p in replay_dir.iterdir() if p.suffix == ".npz")
        require(expected_npzs == replayed_npzs, "Full replay NPZ inventory mismatch")
        for name in expected_npzs:
            a = load_npz(archive_dir, name[:-4])
            b = load_npz(replay_dir, name[:-4])
            require(sorted(a.keys()) == sorted(b.keys()), f"NPZ key mismatch in {name}")
            for k in a:
                va, vb = a[k], b[k]
                require(va.dtype == vb.dtype and va.shape == vb.shape, f"NPZ dtype/shape mismatch in {name}:{k}")
                require(np.ascontiguousarray(va).tobytes() == np.ascontiguousarray(vb).tobytes(),
                        f"NPZ bit-exact mismatch in {name}:{k}")
        return len(expected_npzs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--commit", type=str)
    ap.add_argument("--repo", type=Path, default=ROOT)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()

    if args.replay:
        n_npz = verify_full_replay(args.folder, repo=args.repo)
        print(f"PASS locked genuine full deterministic replay ({n_npz} NPZ archives + JSON reports bit-exact)")
        return

    if args.check:
        verify_archive_lock(args.folder, repo=args.repo)
        report = process(args.folder, create=False)
        require(encode(report) == (args.folder / "report.json").read_text(), "report.json recomputation mismatch")
        print("PASS execution-pin lock, manifest, and exact report recomputation")
        return

    require(args.commit is not None, "--commit <40-char SHA> is required for a locked confirmatory run")
    lock_rec = lock(args.repo, args.commit)
    args.folder.mkdir(parents=True, exist_ok=False)
    (args.folder / "lock.json").write_text(encode(lock_rec))

    t0 = time.perf_counter()
    report = process(args.folder, create=True)
    elapsed = round(time.perf_counter() - t0, 2)
    (args.folder / "report.json").write_text(encode(report))
    (args.folder / "receipts.sha256").write_text(manifest(args.folder))

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    runtime_rec = dict(
        seconds=elapsed,
        peak_rss_native=int(rss),
        verdict=report["confirmatory"]["verdict"],
        gates_passed=report["confirmatory"]["gates_passed"],
        gates_total=report["confirmatory"]["gates_total"],
        all_gates_passed=report["confirmatory"]["all_gates_passed"],
    )
    (args.folder / "runtime.json").write_text(encode(runtime_rec))
    print(f"DONE verdict={runtime_rec['verdict']} ({runtime_rec['gates_passed']}/{runtime_rec['gates_total']} gates) in {elapsed}s")


if __name__ == "__main__":
    main()
