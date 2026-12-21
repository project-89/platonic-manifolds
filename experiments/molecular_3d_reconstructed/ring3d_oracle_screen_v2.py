"""Molecule-blind dual-7B text-only oracle screening Round 2 for M3D-23 (ring3d01).

Preserves Round 1 (`ring3d_oracle_screen.py` + `oracle_screen_receipt.json`) untouched.
Round 1 already selected and locked SHARED (`shared_stem_4`, 6/6 JOINT PASS on Qwen2.5-7B & OLMo-2-1124-7B).

Round 2 screens ONLY the remaining three families (`RING`, `CHIRAL`, `CHIRAL_REV`) after fixing
the two purely syntactic prompt-drafting bugs diagnosed from Round 1 (zero molecular data touched):
  1. Syntax-matched stems placing `{cis|trans}` / `{R|S}` right before the colon (matching winning `shared_stem_4`)
     and eliminating neutral-vs-familiar syntactic offset.
  2. Exact semantic first-divergent token (`fdiv`) alignment (`same` vs `opposite`, `one` vs `opposite`,
     `together` vs `apart`, `clockwise` vs `counterclockwise`, never `the` vs `two` or `in` vs `count`)
     while preserving exact equal pos/neg continuation token lengths in BOTH tokenizers!

Uses the EXACT SAME bilateral acceptance floors (Astra Stage-1 Co-Design Sec. 3 — zero relaxation!):
  full_mean_lp: m_+ >= +0.010, m_- <= -0.010
  fdiv:         m_+ >= +0.050, m_- <= -0.050
  suf_mean_lp:  m_+ >= +0.010, m_- <= -0.010
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:
    from .ring3d_oracle_screen import (
        BATCH_SIZE,
        FLOOR_FDIV,
        FLOOR_FULL,
        FLOOR_SUF,
        FORBIDDEN_CHIRAL,
        FORBIDDEN_CHIRAL_RS,
        FORBIDDEN_CIS_TRANS,
        GENERIC_RING_CLAUSES,
        MODELS,
        _first_diff,
        _ngrams,
        _norm_words,
        _split_cont,
    )
except ImportError:
    from ring3d_oracle_screen import (
        BATCH_SIZE,
        FLOOR_FDIV,
        FLOOR_FULL,
        FLOOR_SUF,
        FORBIDDEN_CHIRAL,
        FORBIDDEN_CHIRAL_RS,
        FORBIDDEN_CIS_TRANS,
        GENERIC_RING_CLAUSES,
        MODELS,
        _first_diff,
        _ngrams,
        _norm_words,
        _split_cont,
    )

# ---------------------------------------------------------------------------
# RING Round 2: 4 syntax-matched stems (end-of-sentence cis/trans like winning shared_stem_4!)
# + 8 slots (rg1..rg8), 4 cands/slot, semantic fdiv + exact equal lengths + div_k >= 2 + 0 atlas overlap
# ---------------------------------------------------------------------------

RING_V2_STEMS: List[Dict[str, str]] = [
    {
        "id": "ring_v2_stem_1",
        "neu": "Two substituents are attached to different ring carbons of a saturated five- or six-membered ring.\nRelative to the ring plane:",
        "neg": "Two substituents are attached to different ring carbons of a saturated five- or six-membered ring in the cis arrangement.\nRelative to the ring plane:",
        "pos": "Two substituents are attached to different ring carbons of a saturated five- or six-membered ring in the trans arrangement.\nRelative to the ring plane:",
    },
    {
        "id": "ring_v2_stem_2",
        "neu": "Two substituents are bonded to separate carbons of a saturated cycloalkane ring.\nTheir relative orientation is:",
        "neg": "Two substituents are bonded to separate carbons of a saturated cycloalkane ring in the cis arrangement.\nTheir relative orientation is:",
        "pos": "Two substituents are bonded to separate carbons of a saturated cycloalkane ring in the trans arrangement.\nTheir relative orientation is:",
    },
    {
        "id": "ring_v2_stem_3",
        "neu": "On a disubstituted saturated ring, two external substituents sit at distinct ring carbons.\nRelative to the mean ring plane, their arrangement is:",
        "neg": "On a disubstituted saturated ring, two external substituents sit at distinct ring carbons in the cis configuration.\nRelative to the mean ring plane, their arrangement is:",
        "pos": "On a disubstituted saturated ring, two external substituents sit at distinct ring carbons in the trans configuration.\nRelative to the mean ring plane, their arrangement is:",
    },
    {
        "id": "ring_v2_stem_4",
        "neu": "Two chemical substituents sit at separate positions on a saturated five- or six-membered ring.\nAcross the ring plane:",
        "neg": "Two chemical substituents sit at separate positions on a saturated five- or six-membered ring in the cis arrangement.\nAcross the ring plane:",
        "pos": "Two chemical substituents sit at separate positions on a saturated five- or six-membered ring in the trans arrangement.\nAcross the ring plane:",
    },
]

# Every pair has semantic fdiv (' same' vs ' opposite', ' one' vs ' opposite', ' together' vs ' apart', etc.)!
RING_V2_SLOTS: Dict[str, List[Tuple[str, str]]] = {
    "rg1": [
        (" Relative to the first substituent, the second lies on the same side of the ring.",
         " Relative to the first substituent, the second lies on the opposite side of the ring."),
        (" Relative to the first group, the second sits on the same side of the ring.",
         " Relative to the first group, the second sits on the opposite side of the ring."),
        (" Compared to the first substituent, the second rests on the same side of the plane.",
         " Compared to the first substituent, the second rests on the opposite side of the plane."),
        (" Relative to the first attachment, the second projects toward the same side of the ring.",
         " Relative to the first attachment, the second projects toward the opposite side of the ring."),
    ],
    "rg2": [
        (" Viewed edge-on to the ring, both substituents project toward one face.",
         " Viewed edge-on to the ring, both substituents project toward opposite faces."),
        (" Looking sideways at the ring, the two groups point toward one face.",
         " Looking sideways at the ring, the two groups point toward opposite faces."),
        (" From the side of the ring, both substituents lean toward one face.",
         " From the side of the ring, both substituents lean toward opposite faces."),
        (" Seen edge-on to the cycle, both branches extend toward one face.",
         " Seen edge-on to the cycle, both branches extend toward opposite faces."),
    ],
    "rg3": [
        (" Projected onto the ring normal, the second bond points in the same direction as the first.",
         " Projected onto the ring normal, the second bond points in the opposite direction as the first."),
        (" Perpendicular to the ring surface, the two bonds point in the same direction.",
         " Perpendicular to the ring surface, the two bonds point in the opposite direction."),
        (" Out of the mean plane, both attached bonds point in the same direction.",
         " Out of the mean plane, both attached bonds point in the opposite direction."),
        (" Normal to the ring plane, the two vectors point in the same direction.",
         " Normal to the ring plane, the two vectors point in the opposite direction."),
    ],
    "rg4": [
        (" Relative to the first substituent, the second occupies the same face of the ring.",
         " Relative to the first substituent, the second occupies the opposite face of the ring."),
        (" Across the ring plane, the two substituents lie on one side.",
         " Across the ring plane, the two substituents lie on opposite sides."),
        (" Across the mean plane, both attached groups sit on one face.",
         " Across the mean plane, both attached groups sit on opposite faces."),
        (" Across the ring disk, the two external groups occupy one face.",
         " Across the ring disk, the two external groups occupy opposite faces."),
    ],
    "rg5": [
        (" In three dimensions, the two substituents face together on one side.",
         " In three dimensions, the two substituents face apart on opposite sides."),
        (" In spatial geometry, both substituents point together on one side.",
         " In spatial geometry, both substituents point apart on opposite sides."),
        (" In 3D space, the two groups stay closer on one side.",
         " In 3D space, the two groups stay farther on opposite sides."),
        (" In three-dimensional space, both groups lean together on one side.",
         " In three-dimensional space, both groups lean apart on opposite sides."),
    ],
    "rg6": [
        (" Comparing the two attachment bonds, both point toward one side of the ring.",
         " Comparing the two attachment bonds, both point toward opposite sides of the ring."),
        (" Comparing the two external bonds, both extend toward one side of the plane.",
         " Comparing the two external bonds, both extend toward opposite sides of the plane."),
        (" Checking the two attached bonds, the second faces the same side as the first.",
         " Checking the two attached bonds, the second faces the opposite side as the first."),
        (" Comparing the two side bonds, both emerge on one side of the plane.",
         " Comparing the two side bonds, both emerge on opposite sides of the plane."),
    ],
    "rg7": [
        (" Projected along the plane normal, the two attachment vectors carry matching signs.",
         " Projected along the plane normal, the two attachment vectors carry opposite signs."),
        (" Along the perpendicular axis, the two bond projections show matching signs.",
         " Along the perpendicular axis, the two bond projections show opposite signs."),
        (" Projected onto the ring normal, the two bonds have matching signs.",
         " Projected onto the ring normal, the two bonds have opposite signs."),
        (" Along the out-of-plane axis, the two substituent bonds show matching signs.",
         " Along the out-of-plane axis, the two substituent bonds show opposite signs."),
    ],
    "rg8": [
        (" Around the ring plane, both substituents emerge from one face.",
         " Around the ring plane, both substituents emerge from opposite faces."),
        (" Over the ring surface, both substituents extend from one face.",
         " Over the ring surface, both substituents extend from opposite faces."),
        (" Relative to the first group, the second substituent faces the same way across the ring.",
         " Relative to the first group, the second substituent faces the opposite way across the ring."),
        (" On the mean plane, both substituent groups lie on one side.",
         " On the mean plane, both substituent groups lie on opposite sides."),
    ],
}

# ---------------------------------------------------------------------------
# CHIRAL Round 2: Syntax-matched CIP stems (placing R/S RIGHT BEFORE the colon
# with matched neutral placeholder to eliminate common syntax offset!)
# + semantic fdiv-aligned clockwise vs counterclockwise continuations (exact equal token lengths!)
# ---------------------------------------------------------------------------

CHIRAL_V2_STEMS: List[Dict[str, str]] = [
    {
        "id": "chiral_v2_stem_1",
        "neu": "Using Cahn-Ingold-Prelog priority rules with lowest-priority group 4 pointing away from the viewer, a stereocenter with unspecified configuration has priority sequence 1 -> 2 -> 3 turning:",
        "neg": "Using Cahn-Ingold-Prelog priority rules with lowest-priority group 4 pointing away from the viewer, a stereocenter with the S configuration has priority sequence 1 -> 2 -> 3 turning:",
        "pos": "Using Cahn-Ingold-Prelog priority rules with lowest-priority group 4 pointing away from the viewer, a stereocenter with the R configuration has priority sequence 1 -> 2 -> 3 turning:",
    },
    {
        "id": "chiral_v2_stem_2",
        "neu": "Under the Cahn-Ingold-Prelog system, when priority group 4 points away behind a chiral center of unknown label, going from priority 1 to 2 to 3 proceeds:",
        "neg": "Under the Cahn-Ingold-Prelog system, when priority group 4 points away behind a chiral center of the S label, going from priority 1 to 2 to 3 proceeds:",
        "pos": "Under the Cahn-Ingold-Prelog system, when priority group 4 points away behind a chiral center of the R label, going from priority 1 to 2 to 3 proceeds:",
    },
    {
        "id": "chiral_v2_stem_3",
        "neu": "In organic stereochemistry, viewing a tetrahedral chiral carbon with priority group 4 pointing away from the observer:\nFor this chiral center, tracing 1 -> 2 -> 3 goes:",
        "neg": "In organic stereochemistry, viewing a tetrahedral chiral carbon with priority group 4 pointing away from the observer:\nFor the S center, tracing 1 -> 2 -> 3 goes:",
        "pos": "In organic stereochemistry, viewing a tetrahedral chiral carbon with priority group 4 pointing away from the observer:\nFor the R center, tracing 1 -> 2 -> 3 goes:",
    },
    {
        "id": "chiral_v2_stem_4",
        "neu": "For a tetrahedral chiral center viewed with lowest-priority group 4 in back, the CIP assignment determines whether 1 -> 2 -> 3 turns clockwise or counterclockwise.\nHere, the 1 -> 2 -> 3 direction is:",
        "neg": "For a tetrahedral chiral center viewed with lowest-priority group 4 in back, the CIP assignment determines whether 1 -> 2 -> 3 turns clockwise or counterclockwise.\nFor the S configuration, the 1 -> 2 -> 3 direction is:",
        "pos": "For a tetrahedral chiral center viewed with lowest-priority group 4 in back, the CIP assignment determines whether 1 -> 2 -> 3 turns clockwise or counterclockwise.\nFor the R configuration, the 1 -> 2 -> 3 direction is:",
    },
]

# Every slot aligns the semantic antonym RIGHT AT fdiv!
# Notice: ' counterclockwise' = 4 tokens, ' clockwise' = 1 token -> pad 3 neutral tokens AFTER ' clockwise'!
# Notice: ' anticlockwise' = 3 tokens, ' clockwise' = 1 token -> pad 2 neutral tokens AFTER ' clockwise'!
# Notice: ' counter-clockwise' = 3 tokens, ' clockwise' = 1 token -> pad 2 neutral tokens AFTER ' clockwise'!
CHIRAL_V2_SLOTS: Dict[str, List[Tuple[str, str]]] = {
    "ch1": [
        (" counterclockwise around the bond.",
         " clockwise around the front central carbon bond."),
        (" counterclockwise around the axis.",
         " clockwise around the front central viewing axis."),
        (" counterclockwise around the center.",
         " clockwise around the front central carbon center."),
        (" counterclockwise in front.",
         " clockwise in front of the center."),
    ],
    "ch2": [
        (" in a counterclockwise turn.",
         " in a clockwise turn around the center."),
        (" in a counterclockwise circle.",
         " in a clockwise circle around the center."),
        (" in a counterclockwise arc.",
         " in a clockwise arc around the bond."),
        (" in a counterclockwise direction.",
         " in a clockwise direction around the bond."),
    ],
    "ch3": [
        (" anticlockwise around the center.",
         " clockwise around the central carbon center."),
        (" anticlockwise around the axis.",
         " clockwise around the central viewing axis."),
        (" anticlockwise around the bond.",
         " clockwise around the central carbon bond."),
        (" anticlockwise in a circle.",
         " clockwise in a smooth closed circle."),
    ],
    "ch4": [
        (" counter-clockwise around the center.",
         " clockwise around the central carbon center."),
        (" counter-clockwise around the axis.",
         " clockwise around the central viewing axis."),
        (" counter-clockwise around the bond.",
         " clockwise around the central carbon bond."),
        (" counter-clockwise in the plane.",
         " clockwise in the front viewing plane."),
    ],
    "ch5": [
        (" to the left around the viewing axis.",
         " to the right around the viewing axis."),
        (" in a left-handed turn around the center.",
         " in a right-handed turn around the center."),
        (" in the left-handed sense around the axis.",
         " in the right-handed sense around the axis."),
        (" leftward around the viewing axis.",
         " rightward around the viewing axis."),
    ],
    "ch6": [
        (" in the counterclockwise sense.",
         " in the clockwise sense around the center."),
        (" along a counterclockwise path.",
         " along a clockwise path around the center."),
        (" following a counterclockwise loop.",
         " following a clockwise loop around the bond."),
        (" with a counterclockwise rotation.",
         " with a clockwise rotation around the axis."),
    ],
}

# Reversed-view diagnostic: group 4 points TOWARD the viewer (R = counterclockwise, S = clockwise!)
CHIRAL_REV_V2_STEMS: List[Dict[str, str]] = [
    {
        "id": "chiral_rev_v2_stem_1",
        "neu": "Under Cahn-Ingold-Prelog rules, when lowest-priority group 4 points TOWARD the viewer instead of away, the apparent rotation reverses (clockwise indicates S and counterclockwise indicates R).\nHere, tracing 1 -> 2 -> 3 turns:",
        "neg": "Under Cahn-Ingold-Prelog rules, when lowest-priority group 4 points TOWARD the viewer instead of away, the apparent rotation reverses (clockwise indicates S and counterclockwise indicates R).\nFor the S configuration, tracing 1 -> 2 -> 3 turns:",
        "pos": "Under Cahn-Ingold-Prelog rules, when lowest-priority group 4 points TOWARD the viewer instead of away, the apparent rotation reverses (clockwise indicates S and counterclockwise indicates R).\nFor the R configuration, tracing 1 -> 2 -> 3 turns:",
    },
    {
        "id": "chiral_rev_v2_stem_2",
        "neu": "Viewing a chiral carbon from the reversed side with lowest-priority group 4 pointing TOWARD the observer instead of away, the standard CIP direction reverses.\nHere, tracing 1 -> 2 -> 3 goes:",
        "neg": "Viewing a chiral carbon from the reversed side with lowest-priority group 4 pointing TOWARD the observer instead of away, the standard CIP direction reverses.\nFor the S configuration, tracing 1 -> 2 -> 3 goes:",
        "pos": "Viewing a chiral carbon from the reversed side with lowest-priority group 4 pointing TOWARD the observer instead of away, the standard CIP direction reverses.\nFor the R configuration, tracing 1 -> 2 -> 3 goes:",
    },
]

CHIRAL_REV_V2_SLOTS: Dict[str, List[Tuple[str, str]]] = {
    "ch_rev1": [(pos, neg) for (neg, pos) in CHIRAL_V2_SLOTS["ch1"]],
    "ch_rev2": [(pos, neg) for (neg, pos) in CHIRAL_V2_SLOTS["ch2"]],
    "ch_rev3": [(pos, neg) for (neg, pos) in CHIRAL_V2_SLOTS["ch3"]],
    "ch_rev4": [(pos, neg) for (neg, pos) in CHIRAL_V2_SLOTS["ch6"]],
}


def check_syntactic_eligibility_v2(tokenizers: Dict[str, object]) -> Dict[str, dict]:
    atlas_2g = set()
    atlas_3g = set()
    for cl in GENERIC_RING_CLAUSES:
        w = _norm_words(cl)
        atlas_2g |= _ngrams(w, 2)
        atlas_3g |= _ngrams(w, 3)

    families = {
        "ring": (RING_V2_STEMS, RING_V2_SLOTS, 2, FORBIDDEN_CIS_TRANS, False),
        "chiral": (CHIRAL_V2_STEMS, CHIRAL_V2_SLOTS, 0, FORBIDDEN_CHIRAL, True),
        "chiral_rev": (CHIRAL_REV_V2_STEMS, CHIRAL_REV_V2_SLOTS, 0, FORBIDDEN_CHIRAL, True),
    }

    report: Dict[str, dict] = {}
    for fam, (stems, slots, min_div, forb_re, check_rs) in families.items():
        fam_rep = {"stems": {}, "slots": {}}
        for st in stems:
            ok_stem = True
            errs = []
            stem_meta = {}
            for mkey, tok in tokenizers.items():
                n_ids = list(tok.encode(st["neu"], add_special_tokens=True))
                fn_ids = list(tok.encode(st["neg"], add_special_tokens=True))
                fp_ids = list(tok.encode(st["pos"], add_special_tokens=True))
                if len(fn_ids) != len(fp_ids):
                    ok_stem = False
                    errs.append(f"{mkey}: fam len mismatch {len(fn_ids)} vs {len(fp_ids)}")
                else:
                    diffs = [i for i, (a, b) in enumerate(zip(fn_ids, fp_ids)) if a != b]
                    if len(diffs) != 1:
                        ok_stem = False
                        errs.append(f"{mkey}: fam diffs={diffs}")
                    else:
                        stem_meta[mkey] = {"neu_len": len(n_ids), "fam_len": len(fn_ids), "diff_idx": diffs[0]}
            fam_rep["stems"][st["id"]] = {"ok": ok_stem, "errors": errs, "meta": stem_meta}

        for slot_id, cands in slots.items():
            slot_res = []
            for ci, (neg_t, pos_t) in enumerate(cands):
                errs = []
                if forb_re.search(neg_t) or forb_re.search(pos_t):
                    errs.append("forbidden_word")
                if check_rs and (FORBIDDEN_CHIRAL_RS.search(neg_t) or FORBIDDEN_CHIRAL_RS.search(pos_t)):
                    errs.append("forbidden_RS_letter")
                if fam == "ring":
                    for side_t in (neg_t, pos_t):
                        w = _norm_words(side_t)
                        ov2 = _ngrams(w, 2) & atlas_2g
                        ov3 = _ngrams(w, 3) & atlas_3g
                        if ov2 or ov3:
                            errs.append(f"atlas_ngram_overlap:{ov2|ov3}")
                per_model = {}
                for mkey, tok in tokenizers.items():
                    ref_cn = ref_cp = None
                    for st in stems:
                        try:
                            _, cn_n = _split_cont(tok, st["neu"], neg_t)
                            _, cp_n = _split_cont(tok, st["neu"], pos_t)
                            _, cn_fn = _split_cont(tok, st["neg"], neg_t)
                            _, cp_fn = _split_cont(tok, st["neg"], pos_t)
                            _, cn_fp = _split_cont(tok, st["pos"], neg_t)
                            _, cp_fp = _split_cont(tok, st["pos"], pos_t)
                        except ValueError as e:
                            errs.append(f"{mkey}/{st['id']}:{e}")
                            continue
                        if not (cn_n == cn_fn == cn_fp and cp_n == cp_fn == cp_fp):
                            errs.append(f"{mkey}/{st['id']}:cont_id_mismatch")
                        if len(cn_n) != len(cp_n):
                            errs.append(f"{mkey}/{st['id']}:len_mismatch({len(cn_n)} vs {len(cp_n)})")
                        div_k = _first_diff(cn_n, cp_n)
                        if div_k < min_div:
                            errs.append(f"{mkey}/{st['id']}:div_k={div_k}<{min_div}")
                        if ref_cn is None:
                            ref_cn, ref_cp = cn_n, cp_n
                    if ref_cn is not None and ref_cp is not None:
                        div_k = _first_diff(ref_cn, ref_cp)
                        per_model[mkey] = {
                            "len": len(ref_cn),
                            "div_k": div_k,
                            "fdiv_neg_tok": tok.decode([ref_cn[div_k]]),
                            "fdiv_pos_tok": tok.decode([ref_cp[div_k]]),
                        }
                slot_res.append({
                    "cand_idx": ci,
                    "neg": neg_t,
                    "pos": pos_t,
                    "syntax_ok": len(errs) == 0,
                    "errors": errs,
                    "tok": per_model,
                })
            fam_rep["slots"][slot_id] = slot_res
        report[fam] = fam_rep
    return report


def run_gpu_screen_v2(out_path: Path, device_req: str = "auto") -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device_req == "auto":
        dev_kind = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "none")
    else:
        dev_kind = device_req
    if dev_kind == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
    elif dev_kind == "mps":
        device = torch.device("mps")
        gpu_name = "Apple Silicon MPS"
    else:
        raise RuntimeError(f"Unsupported device: {dev_kind}")
    print(f"=== [Oracle Screen V2] Device: {dev_kind} ({gpu_name}) ===", flush=True)

    tokenizers = {
        mkey: AutoTokenizer.from_pretrained(cfg["repo"], revision=cfg["revision"], use_fast=True)
        for mkey, cfg in MODELS.items()
    }
    syn = check_syntactic_eligibility_v2(tokenizers)
    for fam, frep in syn.items():
        bad_stems = [k for k, v in frep["stems"].items() if not v["ok"]]
        if bad_stems:
            raise RuntimeError(f"Syntactic stem failure in {fam}: {bad_stems}")
        for sid, cands in frep["slots"].items():
            if not any(c["syntax_ok"] for c in cands):
                raise RuntimeError(f"Zero syntactically eligible cands in {fam}/{sid}")

    families_cfg = {
        "ring": (RING_V2_STEMS, RING_V2_SLOTS),
        "chiral": (CHIRAL_V2_STEMS, CHIRAL_V2_SLOTS),
        "chiral_rev": (CHIRAL_REV_V2_STEMS, CHIRAL_REV_V2_SLOTS),
    }

    def _score_packed(model, seqs: Sequence[Sequence[int]], pb_len: int, div_k: int) -> List[Tuple[float, float, float]]:
        K = len(seqs)
        reps = (BATCH_SIZE // K) if dev_kind == "cuda" else 1
        T = len(seqs[0])
        rows = [s for s in seqs for _ in range(reps)]
        x = torch.tensor(rows, dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(input_ids=x, use_cache=False).logits
        pred_logits = logits[:, pb_len - 1 : T - 1, :].float()
        log_p = torch.log_softmax(pred_logits, dim=-1)
        targets = torch.tensor([s[pb_len:] for s in seqs for _ in range(reps)], dtype=torch.long, device=device)
        tok_lp = log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        full_v = tok_lp.mean(dim=1).cpu().numpy().astype(np.float64)
        fdiv_v = tok_lp[:, div_k].cpu().numpy().astype(np.float64)
        suf_v = tok_lp[:, div_k:].mean(dim=1).cpu().numpy().astype(np.float64)
        del x, logits, pred_logits, log_p, targets, tok_lp

        out: List[Tuple[float, float, float]] = []
        for i in range(K):
            lo, hi = i * reps, (i + 1) * reps
            if reps > 1:
                sp = float(max(np.ptp(full_v[lo:hi]), np.ptp(fdiv_v[lo:hi]), np.ptp(suf_v[lo:hi])))
                if sp > 1e-6:
                    raise RuntimeError(f"Non-zero batch-60 tile spread: {sp}")
            out.append((float(full_v[lo]), float(fdiv_v[lo]), float(suf_v[lo])))
        return out

    scores_by_model: Dict[str, dict] = {}
    for mkey, cfg in MODELS.items():
        print(f"\n=== [Oracle Screen V2] Loading {cfg['repo']} @ {cfg['revision'][:12]} ===", flush=True)
        tok = tokenizers[mkey]
        model = AutoModelForCausalLM.from_pretrained(
            cfg["repo"], revision=cfg["revision"], dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device).eval()

        m_scores: Dict[str, dict] = {}
        for fam, (stems, slots) in families_cfg.items():
            m_scores[fam] = {}
            for st in stems:
                sid_map: Dict[str, list] = {}
                for slot_id, cands in slots.items():
                    slot_out = []
                    for ci, (neg_t, pos_t) in enumerate(cands):
                        if not syn[fam]["slots"][slot_id][ci]["syntax_ok"]:
                            slot_out.append({"cand_idx": ci, "syntax_ok": False})
                            continue
                        p_n, cn = _split_cont(tok, st["neu"], neg_t)
                        _, cp = _split_cont(tok, st["neu"], pos_t)
                        p_fn, _ = _split_cont(tok, st["neg"], neg_t)
                        p_fp, _ = _split_cont(tok, st["pos"], neg_t)
                        div_k = _first_diff(cn, cp)
                        (nf_neg, nd_neg, ns_neg), (nf_pos, nd_pos, ns_pos) = _score_packed(
                            model, [p_n + cn, p_n + cp], len(p_n), div_k
                        )
                        (
                            (fnf_neg, fnd_neg, fns_neg),
                            (fnf_pos, fnd_pos, fns_pos),
                            (fpf_neg, fpd_neg, fps_neg),
                            (fpf_pos, fpd_pos, fps_pos),
                        ) = _score_packed(
                            model, [p_fn + cn, p_fn + cp, p_fp + cn, p_fp + cp], len(p_fn), div_k
                        )
                        base_full = nf_pos - nf_neg
                        base_fdiv = nd_pos - nd_neg
                        base_suf = ns_pos - ns_neg
                        m_neg_full = (fnf_pos - fnf_neg) - base_full
                        m_pos_full = (fpf_pos - fpf_neg) - base_full
                        m_neg_fdiv = (fnd_pos - fnd_neg) - base_fdiv
                        m_pos_fdiv = (fpd_pos - fpd_neg) - base_fdiv
                        m_neg_suf = (fns_pos - fns_neg) - base_suf
                        m_pos_suf = (fps_pos - fps_neg) - base_suf
                        passed = (
                            m_pos_full >= FLOOR_FULL
                            and m_neg_full <= -FLOOR_FULL
                            and m_pos_fdiv >= FLOOR_FDIV
                            and m_neg_fdiv <= -FLOOR_FDIV
                            and m_pos_suf >= FLOOR_SUF
                            and m_neg_suf <= -FLOOR_SUF
                        )
                        slot_out.append({
                            "cand_idx": ci,
                            "syntax_ok": True,
                            "passed": bool(passed),
                            "m_pos_full": m_pos_full,
                            "m_neg_full": m_neg_full,
                            "m_pos_fdiv": m_pos_fdiv,
                            "m_neg_fdiv": m_neg_fdiv,
                            "m_pos_suf": m_pos_suf,
                            "m_neg_suf": m_neg_suf,
                            "base_full": base_full,
                            "div_k": div_k,
                            "len_tok": len(cn),
                        })
                    sid_map[slot_id] = slot_out
                m_scores[fam][st["id"]] = sid_map
                n_ok = sum(1 for sl in sid_map.values() if any(c.get("passed", False) for c in sl))
                print(f"  [{mkey}] {fam:10s} / {st['id']}: {n_ok}/{len(sid_map)} slots PASS", flush=True)
        scores_by_model[mkey] = m_scores
        del model
        gc.collect()
        if dev_kind == "cuda":
            torch.cuda.empty_cache()
        elif dev_kind == "mps":
            torch.mps.empty_cache()

    selected: Dict[str, dict] = {}
    for fam, (stems, slots) in families_cfg.items():
        chosen = None
        for st in stems:
            st_id = st["id"]
            picks = {}
            all_ok = True
            for slot_id, cands in slots.items():
                pick_idx = None
                for ci in range(len(cands)):
                    q_ok = scores_by_model["qwen"][fam][st_id][slot_id][ci].get("passed", False)
                    o_ok = scores_by_model["olmo2"][fam][st_id][slot_id][ci].get("passed", False)
                    if q_ok and o_ok:
                        pick_idx = ci
                        break
                if pick_idx is None:
                    all_ok = False
                    break
                picks[slot_id] = {
                    "cand_idx": pick_idx,
                    "neg": cands[pick_idx][0],
                    "pos": cands[pick_idx][1],
                    "qwen": scores_by_model["qwen"][fam][st_id][slot_id][pick_idx],
                    "olmo2": scores_by_model["olmo2"][fam][st_id][slot_id][pick_idx],
                }
            if all_ok:
                chosen = {"stem_id": st_id, "stem": st, "slots": picks, "complete": True}
                break
        if chosen is None:
            cov = {}
            for st in stems:
                st_id = st["id"]
                cov[st_id] = {
                    slot_id: [
                        ci for ci in range(len(cands))
                        if scores_by_model["qwen"][fam][st_id][slot_id][ci].get("passed", False)
                        and scores_by_model["olmo2"][fam][st_id][slot_id][ci].get("passed", False)
                    ]
                    for slot_id, cands in slots.items()
                }
            chosen = {"complete": False, "joint_coverage_by_stem": cov}
        selected[fam] = chosen
        print(f"=== JOINT SELECTION V2 [{fam}]: complete={chosen['complete']} ({chosen.get('stem_id', 'NONE')}) ===", flush=True)

    receipt = {
        "study_id": "M3D-23",
        "run_id": "ring3d01",
        "screen_round": 2,
        "screen_type": "molecule_blind_text_only_oracle_calibration_v2",
        "gpu_name": gpu_name,
        "device_kind": dev_kind,
        "torch_version": torch.__version__,
        "thresholds": {"floor_full": FLOOR_FULL, "floor_fdiv": FLOOR_FDIV, "floor_suf": FLOOR_SUF},
        "models": MODELS,
        "generic_ring_clauses": list(GENERIC_RING_CLAUSES),
        "syntax_report": syn,
        "selected": selected,
        "all_scores": scores_by_model,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="M3D-23 molecule-blind dual-7B oracle screener V2.")
    ap.add_argument("--check-tokenizers-only", action="store_true")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps"])
    ap.add_argument("--out", type=Path, default=Path("oracle_screen_v2_receipt.json"))
    args = ap.parse_args()

    if args.check_tokenizers_only:
        from transformers import AutoTokenizer
        tokenizers = {
            mkey: AutoTokenizer.from_pretrained(cfg["repo"], revision=cfg["revision"], use_fast=True)
            for mkey, cfg in MODELS.items()
        }
        syn = check_syntactic_eligibility_v2(tokenizers)
        total_ok = 0
        total_cands = 0
        bad = []
        for fam, frep in syn.items():
            for st_id, sv in frep["stems"].items():
                if not sv["ok"]:
                    bad.append(f"STEM {fam}/{st_id}: {sv['errors']}")
            for sid, clist in frep["slots"].items():
                total_ok += sum(1 for c in clist if c["syntax_ok"])
                total_cands += len(clist)
                for c in clist:
                    if not c["syntax_ok"]:
                        bad.append(f"CAND {fam}/{sid}[{c['cand_idx']}]: {c['errors']}")
                    else:
                        q_t = c["tok"]["qwen"]
                        o_t = c["tok"]["olmo2"]
                        if c["cand_idx"] == 0:
                            print(f"  {fam:10s} {sid:7s}#0: Q(len={q_t['len']}, div={q_t['div_k']}, {q_t['fdiv_neg_tok']!r} vs {q_t['fdiv_pos_tok']!r}) | O(len={o_t['len']}, div={o_t['div_k']}, {o_t['fdiv_neg_tok']!r} vs {o_t['fdiv_pos_tok']!r})")
        print(f"Syntactic eligibility V2: {total_ok}/{total_cands} candidates PASS.")
        for b in bad:
            print("  ISSUE:", b)
        if bad:
            raise SystemExit(1)
        print("ALL V2 STEMS & CANDIDATES 100% DUAL-TOKENIZER VERIFIED!")
    else:
        run_gpu_screen_v2(args.out, device_req=args.device)


if __name__ == "__main__":
    main()
