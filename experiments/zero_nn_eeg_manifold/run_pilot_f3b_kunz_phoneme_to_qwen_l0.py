"""
Pilot F3b — Pure-Physics Phoneme-Oscillator Verbatim Sentences -> Frozen `Qwen3-4B-4bit` Layer 0
(Head-to-Head vs RuxyTrace's 49M-Param 5-Layer BiGRU + Cross-Attention Adapter on Kunz T12).

Takes the 100 unseen T12 imagined sentences decoded with ZERO neural networks in `Pilot F3`
(`cache/kunz2025/oof_kunz_t12_phoneme_viterbi.json`) and feeds them directly into Layer 0 of
frozen `Qwen3-4B-4bit` (ZERO fine-tuning, ZERO adapter!) to score the EXACT SAME 100-trial
4-Way Abstract Intent QA (`abstract_intent` choices from `cache/ruxytrace/is5_all_trials.json`)
against `SWAPPED_NULL` and against RuxyTrace's 49M-param BiGRU (`62/100` CoT / `25/100` NoCoT /
`15/100` swapped).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import mlx.core as mx
sys.modules["torchvision"] = None  # type: ignore[assignment]
import transformers.utils.import_utils as _tf_iu

_tf_iu._torchvision_available = False
_tf_iu.is_torchvision_available = lambda: False
import mlx_lm
import numpy as np
from scipy import stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from run_pilot_d3a_layer_depth_and_readout import (  # noqa: E402
    _get_abcd_ids,
    _score_abcd_from_logp,
    forward_with_prefix_patch,
)

IN_OOF_JSON = _THIS_DIR / "cache" / "kunz2025" / "oof_kunz_t12_phoneme_viterbi.json"
OUT_JSON = _THIS_DIR / "results_pilot_f3b_kunz_phoneme_qwen_l0.json"


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT F3b] Pure-Physics Phoneme-Oscillator Sentences -> Frozen `Qwen3-4B-4bit` Layer-0 QA ===")
    recs = json.load(open(IN_OOF_JSON, "r", encoding="utf-8"))
    N = len(recs)
    foil_offset = N // 2
    gists = [r["abstract_intent"] for r in recs]

    model, tok = mlx_lm.load("mlx-community/Qwen3-4B-4bit")
    abcd_ids = _get_abcd_ids(tok)

    def make_opts(i: int) -> Tuple[List[str], int]:
        g_true = gists[i]
        used = {g_true}
        foils = []
        for cand in [(i + foil_offset) % N, (i + max(2, N // 3)) % N, (i + max(3, (2 * N) // 3)) % N]:
            j = cand
            while gists[j] in used:
                j = (j + 1) % N
            used.add(gists[j])
            foils.append(gists[j])
        pos4 = i % 4
        opts = list(foils)
        opts.insert(pos4, g_true)
        return opts, pos4

    arm_names = list(recs[0]["zero_nn_all_arms"].keys())
    eval_arms = [(a, False) for a in arm_names] + [
        (arm_names[-1], True),   # Swapped negative control
        ("ORACLE_TRUE_SENTENCE", False),  # Clean text ceiling on Qwen3-4B-4bit!
    ]

    results = {}
    for arm_key, is_swapped in eval_arms:
        hits4, hits2, margins = [], [], []
        for i in range(N):
            opts, pos4 = make_opts(i)
            src_i = (i + foil_offset) % N if is_swapped else i
            if arm_key == "ORACLE_TRUE_SENTENCE":
                sent = recs[src_i]["true_sentence"]
            else:
                sent = recs[src_i]["zero_nn_all_arms"][arm_key]

            q_str = (
                f'The person is silently thinking: "{sent}".\n'
                "Question: Which communicative intent matches the person's thought above?\n"
                f"(A) {opts[0]}\n(B) {opts[1]}\n(C) {opts[2]}\n(D) {opts[3]}\n"
                "Answer (A, B, C, or D):"
            )
            lp = forward_with_prefix_patch(model, tok.encode(q_str, add_special_tokens=True), 0, None)
            sc = _score_abcd_from_logp(lp, abcd_ids)
            hits4.append(int(int(np.argmax(sc)) == pos4))
            # Exact 2-way against primary foil (first foil inserted outside pos4)
            foil0 = 0 if pos4 != 0 else 1
            hits2.append(int(sc[pos4] > sc[foil0]))
            margins.append(float(sc[pos4] - np.mean([sc[k] for k in range(4) if k != pos4])))

        tag = f"{arm_key}__SWAPPED_NULL" if is_swapped else arm_key
        p4 = float(stats.binomtest(sum(hits4), N, 0.25, alternative="greater").pvalue)
        results[tag] = {
            "qa4_hits": int(sum(hits4)),
            "qa4_acc": round(float(np.mean(hits4)), 4),
            "qa4_binom_p": p4,
            "qa2_acc": round(float(np.mean(hits2)), 4),
            "mean_margin": round(float(np.mean(margins)), 4),
        }
        print(
            f"  [{tag:46s}] QA4={sum(hits4):2d}/100 ({np.mean(hits4):5.1%}, p={p4:.3g}, m={np.mean(margins):+.3f}) | "
            f"QA2={np.mean(hits2):5.1%}"
        )

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "mlx-community/Qwen3-4B-4bit (frozen, Layer-0, zero adapter)",
        "ruxytrace_49M_BiGRU_ref": {"qa4_cot": 62, "qa4_nocot": 25, "qa4_swapped": 15, "exact": 21},
        "results": results,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot F3b saved -> {OUT_JSON.name} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
