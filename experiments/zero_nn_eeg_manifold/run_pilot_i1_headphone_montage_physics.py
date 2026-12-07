"""
Pilot I1 — Commercial Zero-ML EEG Headphone Form-Factor Physics Benchmark
(Audited Subset-Strict Referencing + Nullspace-Safe Dual-GCV + Bucket-Free Continuous Spectrum).

Tests FIVE realistic consumer/research wearable geometries on 20 unseen human subjects
(PhysioNet `eegmmidb`, strict 5-fold cross-subject CV, ZERO neural networks, ZERO cross-channel CAR leak!):
  1. `muse_4ch` (4ch forehead + mastoid: T9, Af7, Af8, T10 — Muse 2 physical layout, Fpz ref & 4ch CAR)
  2. `earcup_only_12ch` (12ch strictly around the two over-ear headphone cups:
     T9, T10, T7, T8, Ft7, Ft8, Tp7, Tp8, C5, C6, P7, P8 — Neurable MW75-style, ZERO headband sensors!)
  3. `headphone_cup_plus_arch_16ch` (16ch everyday over-ear headphone silhouette:
     11 earcup sensors + 5 crown sensors `C3, C1, Cz, C2, C4` tucked under the padded headband strap!)
  4. `headband_arch_only_5ch` (`C3, C1, Cz, C2, C4` — minimal top-arch-only control isolating sensorimotor crown!)
  5. `lab_cap_64ch` (all 64 channels — research ceiling)

Evaluates ALL FOUR real human brain tasks (ZERO muscle movement on the imagery tasks!):
  - Task 1: Eyes Open (`R01`) vs. Eyes Closed (`R02`)
  - Task 2: Rest (`T0`) vs. Active Pure Mental Motor Imagery (`T1+T2` across R04/R08/R06/R10)
  - Task 3: Pure Mental **Imagined Left Hand (`T1`) vs. Imagined Right Hand (`T2`)** (`R04, R08`)
  - Task 4: Pure Mental **Imagined Both Fists (`T1`) vs. Imagined Both Feet (`T2`)** (`R06, R10`)

Uses 100% of our Round-3 PASS audited primitives from `Pilot H2 v3` (per-channel temporal DC removal,
subset-strict referencing strictly AFTER slicing `ch_idx`, uniform Band5 & Bucket-Free continuous
spectrum, and active-subspace nullspace-safe Dual GCV).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parents[1]
for _p in (str(_THIS_DIR), str(_PM_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_pilot_h2_hd_eeg_to_muse_manifold import (  # noqa: E402
    COMMON_FS,
    PHYS_DIR,
    read_edf_plus,
)
from run_pilot_h2_v2_subset_strict_eeg_to_muse import (  # noqa: E402
    apply_subset_strict_reference_and_filter,
    extract_uniform_band5_features,
    extract_uniform_bucket_free_features,
)
from run_pilot_h2_v3_audited_final import (  # noqa: E402
    eval_cross_subject_binary_v3,
    resample_dc_removed_unreferenced_to_128hz,
)

OUT_JSON = _THIS_DIR / "results_pilot_i1_headphone_montage_physics.json"


def build_headphone_montages(ch_names: List[str]) -> Dict[str, Tuple[np.ndarray, str]]:
    idx = {n: i for i, n in enumerate(ch_names)}
    earcup_12 = [
        idx["T9.."], idx["T10."], idx["T7.."], idx["T8.."],
        idx["Ft7."], idx["Ft8."], idx["Tp7."], idx["Tp8."],
        idx["C5.."], idx["C6.."], idx["P7.."], idx["P8.."],
    ]
    arch_5 = [idx["C3.."], idx["C1.."], idx["Cz.."], idx["C2.."], idx["C4.."]]
    # Over-ear headphones with 11 earcup sensors + 5 crown sensors under the padded headband strap = 16ch!
    cup_plus_arch_16 = [
        idx["T9.."], idx["T10."], idx["T7.."], idx["T8.."],
        idx["Ft7."], idx["Ft8."], idx["Tp7."], idx["Tp8."],
        idx["C5.."], idx["C6.."], idx["P7.."],
    ] + arch_5
    muse_4 = [idx["T9.."], idx["Af7."], idx["Af8."], idx["T10."]]
    return {
        "muse_4ch_fpz_ref": (np.array(muse_4, dtype=int), "fpz"),
        "muse_4ch_car": (np.array(muse_4, dtype=int), "subset_car"),
        "headband_arch_only_5ch": (np.array(arch_5, dtype=int), "subset_car"),
        "earcup_only_headphones_12ch": (np.array(earcup_12, dtype=int), "subset_car"),
        "earcup_plus_arch_headphones_16ch": (np.array(cup_plus_arch_16, dtype=int), "subset_car"),
        "lab_cap_64ch": (np.arange(len(ch_names), dtype=int), "subset_car"),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT I1] Commercial Zero-ML EEG Headphone Form-Factor Physics (20 Unseen Humans) ===")
    subjects = list(range(1, 21))
    ch_names: List[str] = []
    raw_eoec: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    raw_lr: Dict[int, List[Tuple[np.ndarray, List[Tuple[float, float, str]]]]] = {}
    raw_ff: Dict[int, List[Tuple[np.ndarray, List[Tuple[float, float, str]]]]] = {}

    for s in subjects:
        stag = f"S{s:03d}"
        Xeo, fs1, names, _ = read_edf_plus(PHYS_DIR / stag / f"{stag}R01.edf")
        Xec, fs2, _, _ = read_edf_plus(PHYS_DIR / stag / f"{stag}R02.edf")
        if not ch_names:
            ch_names = names
        raw_eoec[s] = (resample_dc_removed_unreferenced_to_128hz(Xeo, fs1), resample_dc_removed_unreferenced_to_128hz(Xec, fs2))
        raw_lr[s] = []
        for r in ("R04", "R08"):
            Xr, fsr, _, evs = read_edf_plus(PHYS_DIR / stag / f"{stag}{r}.edf")
            raw_lr[s].append((resample_dc_removed_unreferenced_to_128hz(Xr, fsr), evs))
        raw_ff[s] = []
        for r in ("R06", "R10"):
            Xr, fsr, _, evs = read_edf_plus(PHYS_DIR / stag / f"{stag}{r}.edf")
            raw_ff[s].append((resample_dc_removed_unreferenced_to_128hz(Xr, fsr), evs))

    fpz_idx = ch_names.index("Fpz.")
    montages = build_headphone_montages(ch_names)
    win_eoec, win_mi = 256, 320  # 2.0s EO/EC, 2.5s Imagery (0.5..3.0s post-cue)

    results: Dict[str, object] = {}
    for mname, (ch_idx, rmode) in montages.items():
        tm = time.perf_counter()
        eoec_b, eoec_bf, eoec_y = {}, {}, {}
        rm_b, rm_bf, rm_y = {}, {}, {}
        lr_b, lr_bf, lr_y = {}, {}, {}
        ff_b, ff_bf, ff_y = {}, {}, {}

        for s in subjects:
            Xeo = apply_subset_strict_reference_and_filter(raw_eoec[s][0], ch_idx, ref_mode=rmode, ref_ch_idx=fpz_idx)
            Xec = apply_subset_strict_reference_and_filter(raw_eoec[s][1], ch_idx, ref_mode=rmode, ref_ch_idx=fpz_idx)
            sl_eo = [(k * win_eoec, (k + 1) * win_eoec) for k in range(len(Xeo) // win_eoec)]
            sl_ec = [(k * win_eoec, (k + 1) * win_eoec) for k in range(len(Xec) // win_eoec)]
            eoec_b[s] = np.vstack([extract_uniform_band5_features(Xeo, sl_eo), extract_uniform_band5_features(Xec, sl_ec)])
            eoec_bf[s] = np.vstack([extract_uniform_bucket_free_features(Xeo, sl_eo), extract_uniform_bucket_free_features(Xec, sl_ec)])
            eoec_y[s] = np.concatenate([np.zeros(len(sl_eo), dtype=int), np.ones(len(sl_ec), dtype=int)])

            def _extract_mi_task(run_list):
                rm_bl, rm_bfl, rm_yl = [], [], []
                c_bl, c_bfl, c_yl = [], [], []
                for Xr_raw, evs in run_list:
                    Xr = apply_subset_strict_reference_and_filter(Xr_raw, ch_idx, ref_mode=rmode, ref_ch_idx=fpz_idx)
                    sl0, sl1, sl2 = [], [], []
                    for onset, dur, lb in evs:
                        i0 = int(round((onset + 0.5) * COMMON_FS))
                        i1 = i0 + win_mi
                        if i1 <= len(Xr):
                            if lb == "T0":
                                sl0.append((i0, i1))
                            elif lb == "T1":
                                sl1.append((i0, i1))
                            elif lb == "T2":
                                sl2.append((i0, i1))
                    if sl0 and (sl1 or sl2):
                        sl_act = sl1 + sl2
                        rm_bl.append(extract_uniform_band5_features(Xr, sl0 + sl_act))
                        rm_bfl.append(extract_uniform_bucket_free_features(Xr, sl0 + sl_act))
                        rm_yl.append(np.concatenate([np.zeros(len(sl0), dtype=int), np.ones(len(sl_act), dtype=int)]))
                    if sl1 and sl2:
                        c_bl.append(extract_uniform_band5_features(Xr, sl1 + sl2))
                        c_bfl.append(extract_uniform_bucket_free_features(Xr, sl1 + sl2))
                        c_yl.append(np.concatenate([np.zeros(len(sl1), dtype=int), np.ones(len(sl2), dtype=int)]))
                return rm_bl, rm_bfl, rm_yl, c_bl, c_bfl, c_yl

            rm1_b, rm1_bf, rm1_y, lr1_b, lr1_bf, lr1_y = _extract_mi_task(raw_lr[s])
            rm2_b, rm2_bf, rm2_y, ff1_b, ff1_bf, ff1_y = _extract_mi_task(raw_ff[s])
            rm_b[s] = np.vstack(rm1_b + rm2_b)
            rm_bf[s] = np.vstack(rm1_bf + rm2_bf)
            rm_y[s] = np.concatenate(rm1_y + rm2_y)
            lr_b[s], lr_bf[s], lr_y[s] = np.vstack(lr1_b), np.vstack(lr1_bf), np.concatenate(lr1_y)
            ff_b[s], ff_bf[s], ff_y[s] = np.vstack(ff1_b), np.vstack(ff1_bf), np.concatenate(ff1_y)

        res_m = {
            "n_channels": int(len(ch_idx)),
            "ref_mode": rmode,
            "channels": [ch_names[i] for i in ch_idx],
            "eo_vs_ec": {
                "band5": eval_cross_subject_binary_v3(eoec_b, eoec_y),
                "bucket_free": eval_cross_subject_binary_v3(eoec_bf, eoec_y),
            },
            "rest_vs_imagery_all4runs": {
                "band5": eval_cross_subject_binary_v3(rm_b, rm_y),
                "bucket_free": eval_cross_subject_binary_v3(rm_bf, rm_y),
            },
            "imagined_left_vs_right_hand": {
                "band5": eval_cross_subject_binary_v3(lr_b, lr_y),
                "bucket_free": eval_cross_subject_binary_v3(lr_bf, lr_y),
            },
            "imagined_fists_vs_feet": {
                "band5": eval_cross_subject_binary_v3(ff_b, ff_y),
                "bucket_free": eval_cross_subject_binary_v3(ff_bf, ff_y),
            },
            "elapsed_s": round(time.perf_counter() - tm, 2),
        }
        results[mname] = res_m
        print(
            f"  [{mname:32s}] EO/EC wAUC={res_m['eo_vs_ec']['band5']['mean_within_subject_auc']:.3f} (BF on={res_m['eo_vs_ec']['bucket_free']['online_single_window_acc']:.3f}) | "
            f"Rest/MI wAUC={res_m['rest_vs_imagery_all4runs']['band5']['mean_within_subject_auc']:.3f} | "
            f"Left/Right wAUC: B5={res_m['imagined_left_vs_right_hand']['band5']['mean_within_subject_auc']:.3f}, BF={res_m['imagined_left_vs_right_hand']['bucket_free']['mean_within_subject_auc']:.3f} | "
            f"Fists/Feet wAUC: B5={res_m['imagined_fists_vs_feet']['band5']['mean_within_subject_auc']:.3f}, BF={res_m['imagined_fists_vs_feet']['bucket_free']['mean_within_subject_auc']:.3f}"
        )

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "PhysioNet eegmmidb (20 unseen humans, 5-fold cross-subject CV, subset-strict referencing, nullspace-safe Dual GCV)",
        "montages": results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_JSON.name} in {out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
