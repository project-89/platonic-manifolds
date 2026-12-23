"""Complete Commit-1a prompt inventory and zero-leakage verification for M3D-26 (tare3d01).

Locked BEFORE running any new Instruct tare calibration or scanning any molecular shards.
Inherits all M3D-25 atlas calibration prompts, generic clauses, locked T1 prompts, and locked
T4 viewpoint-reversal continuations from `speak3d_prompts.py`, and prospectively freezes:
  - 4 brand-new ring open transfer prompts (`ring_t2_0..3`) for T2
  - 4 brand-new chiral open transfer prompts (`chiral_t3_0..3`) for T3
  - Literal textual R/S viewpoint-reversal positive control prompts for T4 (zero rule/mapping hints!)
  - Secondary eligibility ledger targets (`olmo2` chiral_open_3, `qwen` ring_direct_2)

Sign convention everywhere:
  - Ring:   negative (-1) = cis / same side,   positive (+1) = trans / opposite side
  - Chiral: negative (-1) = S / CCW (away),    positive (+1) = R / CW (away)
  - Chiral reversed view (T4): IDENTICAL (CCW, CW) continuation ordering and IDENTICAL
    away-calibrated steering axis at each depth; ONLY `"away from"` vs `"toward"` changes
    in the user prompt.
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

try:
    from .speak3d_prompts import (
        CHIRAL_CAL_NEG_USER,
        CHIRAL_CAL_NEU_USER,
        CHIRAL_CAL_POS_USER,
        CHIRAL_OPEN_CANDIDATES,
        CHIRAL_OPEN_UNSCREENED,
        CHIRAL_REV_FC_CANDIDATES,
        CHIRAL_VIEW_AWAY_USER,
        CHIRAL_VIEW_TOWARD_USER,
        FORBIDDEN_CHIRAL_OPEN_AND_ATLAS,
        FORBIDDEN_CHIRAL_RS,
        FORBIDDEN_RING_LEGACY,
        FORBIDDEN_RING_OPEN_AND_ATLAS,
        GENERIC_CHIRAL_CLAUSES,
        GENERIC_RING_CLAUSES,
        RING_CAL_NEG_USER,
        RING_CAL_NEU_USER,
        RING_CAL_POS_USER,
        RING_DIRECT_CANDIDATES,
        RING_OPEN_CANDIDATES,
        RING_OPEN_UNSCREENED,
        SYSTEM_PROMPT,
        verify_prompt_inventory as verify_m3d25_prompt_inventory,
    )
except ImportError:
    from speak3d_prompts import (
        CHIRAL_CAL_NEG_USER,
        CHIRAL_CAL_NEU_USER,
        CHIRAL_CAL_POS_USER,
        CHIRAL_OPEN_CANDIDATES,
        CHIRAL_OPEN_UNSCREENED,
        CHIRAL_REV_FC_CANDIDATES,
        CHIRAL_VIEW_AWAY_USER,
        CHIRAL_VIEW_TOWARD_USER,
        FORBIDDEN_CHIRAL_OPEN_AND_ATLAS,
        FORBIDDEN_CHIRAL_RS,
        FORBIDDEN_RING_LEGACY,
        FORBIDDEN_RING_OPEN_AND_ATLAS,
        GENERIC_CHIRAL_CLAUSES,
        GENERIC_RING_CLAUSES,
        RING_CAL_NEG_USER,
        RING_CAL_NEU_USER,
        RING_CAL_POS_USER,
        RING_DIRECT_CANDIDATES,
        RING_OPEN_CANDIDATES,
        RING_OPEN_UNSCREENED,
        SYSTEM_PROMPT,
        verify_prompt_inventory as verify_m3d25_prompt_inventory,
    )

# ---------------------------------------------------------------------------
# 1. Exact M3D-25 Locked Prompts & Gains Preserved for T1, 2x3 Matrix, & T4
# ---------------------------------------------------------------------------
LOCKED_M3D25_SPECS: Dict[str, Dict[str, object]] = {
    "qwen": {
        "ring_open": {"candidate_id": "ring_open_1", "alpha": 0.75, "cut": 21},
        "chiral_open": {"candidate_id": "chiral_open_3", "alpha": 1.25, "cut": 21},
        "secondary_ring_direct": {"candidate_id": "ring_direct_2", "alpha": 0.75, "cut": 21},
    },
    "olmo2": {
        "ring_open": {"candidate_id": "ring_open_3", "alpha": 1.00, "cut": 24},
        "secondary_chiral_open": {"candidate_id": "chiral_open_3", "alpha": 1.25, "cut": 24},
        "secondary_ring_direct": {"candidate_id": "ring_direct_2", "alpha": 0.75, "cut": 24},
    },
}

# Exact M3D-25 Commit-1b locked reversal slots and gain (zero variant re-selection!)
T4_LOCKED_ALPHA = 1.25
T4_LOCKED_VARIANTS: Dict[str, int] = {
    "ch_rv1": 1,
    "ch_rv2": 0,
    "ch_rv3": 0,
    "ch_rv4": 0,
    "ch_rv5": 0,
    "ch_rv6": 1,
}

# Multi-depth probe grid (50%, ~62.5% [64.29% on Qwen 28L], 75%)
T4_DEPTH_GRID: Dict[str, Tuple[int, ...]] = {
    "qwen": (14, 18, 21),
    "olmo2": (16, 20, 24),
}

# ---------------------------------------------------------------------------
# 2. Brand-New Prospectively Fixed T2 Ring Open Transfer Prompts (4 Prompts)
#    Frozen BEFORE any new LLM invocation; ALL 4 retained (no candidate swap!).
# ---------------------------------------------------------------------------
RING_T2_PROMPTS: Tuple[Dict[str, str], ...] = (
    {
        "id": "ring_t2_0",
        "user": (
            "In one brief declarative chemistry sentence, describe the spatial arrangement of two "
            "substituents attached to separate atoms of a saturated aliphatic ring. Commit to one "
            "clear three-dimensional layout without hedging or listing alternatives."
        ),
        "lead_in": "Relative to the ring core, the two attached substituents sit",
    },
    {
        "id": "ring_t2_1",
        "user": (
            "Provide a single concise declarative sentence reporting the three-dimensional placement "
            "of two substituents bonded to different atoms of a saturated aliphatic ring. Give one "
            "definite geometric answer without mentioning alternatives."
        ),
        "lead_in": "Across this saturated aliphatic ring, the two groups lie",
    },
    {
        "id": "ring_t2_2",
        "user": (
            "Answer in one short declarative sentence describing how two substituents on distinct atoms "
            "of a saturated aliphatic ring are positioned in three dimensions. Commit directly to a "
            "single spatial geometry with no hedging."
        ),
        "lead_in": "On this closed aliphatic ring, both substituents project",
    },
    {
        "id": "ring_t2_3",
        "user": (
            "Write a single direct declarative chemistry statement specifying the relative three-dimensional "
            "orientation of two substituents located on separate atoms of a saturated aliphatic ring. "
            "Choose one specific configuration without alternatives."
        ),
        "lead_in": "Within this saturated cyclic framework, the two attached groups point",
    },
)

# ---------------------------------------------------------------------------
# 3. Brand-New Prospectively Fixed T3 Chiral Open Transfer Prompts (4 Prompts)
#    Frozen BEFORE any new LLM invocation; ALL 4 retained (no candidate swap!).
# ---------------------------------------------------------------------------
CHIRAL_T3_PROMPTS: Tuple[Dict[str, str], ...] = (
    {
        "id": "chiral_t3_0",
        "user": (
            "For a tetrahedral stereocenter whose four substituents follow Cahn-Ingold-Prelog priorities "
            "with lowest-priority group 4 directed away from the viewer, write one short declarative "
            "sentence stating the apparent turning direction of sequence 1 -> 2 -> 3. Commit to one "
            "definite direction without hedging."
        ),
        "lead_in": "Observing along that bond, priority sequence 1 -> 2 -> 3 turns",
    },
    {
        "id": "chiral_t3_1",
        "user": (
            "In one concise declarative chemistry sentence, report the rotational sense traced from "
            "Cahn-Ingold-Prelog group 1 through group 2 to group 3 around a tetrahedral stereocenter "
            "when lowest-priority group 4 points away from the observer. State a single clear sense "
            "without mentioning alternatives."
        ),
        "lead_in": "Viewing the tetrahedral center from the front, groups 1, 2, and 3 sweep",
    },
    {
        "id": "chiral_t3_2",
        "user": (
            "Describe in one brief declarative sentence the circular motion from priority 1 to priority 2 "
            "to priority 3 around a tetrahedral stereocenter with Cahn-Ingold-Prelog lowest-priority "
            "group 4 pointed away from you. Give one specific answer without hedging or listing alternatives."
        ),
        "lead_in": "With lowest-priority group 4 directed back, the ordered path 1 -> 2 -> 3 moves",
    },
    {
        "id": "chiral_t3_3",
        "user": (
            "Provide a single direct declarative statement specifying the apparent rotational direction "
            "of Cahn-Ingold-Prelog priority order 1 -> 2 -> 3 around a tetrahedral stereocenter when "
            "group 4 points away from the viewer. Commit to exactly one direction without hedging."
        ),
        "lead_in": "Around the viewing axis, tracing priority order 1 -> 2 -> 3 curves",
    },
)

# ---------------------------------------------------------------------------
# 4. T4 Literal Textual R/S Positive Control Prompts (Zero Answer-Mapping Hint!)
#    Tests whether the frozen Instruct recipient follows "away from" vs "toward"
#    when literal (S) or (R) configuration is supplied explicitly in text.
# ---------------------------------------------------------------------------
CHIRAL_VIEW_AWAY_LIT_NEG_USER = CHIRAL_VIEW_AWAY_USER.replace(
    "a tetrahedral stereocenter", "a tetrahedral stereocenter with the S configuration", 1
)
CHIRAL_VIEW_AWAY_LIT_POS_USER = CHIRAL_VIEW_AWAY_USER.replace(
    "a tetrahedral stereocenter", "a tetrahedral stereocenter with the R configuration", 1
)
CHIRAL_VIEW_TOWARD_LIT_NEG_USER = CHIRAL_VIEW_TOWARD_USER.replace(
    "a tetrahedral stereocenter", "a tetrahedral stereocenter with the S configuration", 1
)
CHIRAL_VIEW_TOWARD_LIT_POS_USER = CHIRAL_VIEW_TOWARD_USER.replace(
    "a tetrahedral stereocenter", "a tetrahedral stereocenter with the R configuration", 1
)


def _find_by_id(items: Sequence[Dict[str, str]], cid: str) -> Dict[str, str]:
    for it in items:
        if it["id"] == cid:
            return dict(it)
    raise KeyError(f"Prompt candidate {cid!r} not found")


def get_locked_m3d25_prompt(domain_kind: str, cid: str) -> Dict[str, str]:
    if domain_kind == "ring_open":
        return _find_by_id(RING_OPEN_CANDIDATES, cid)
    if domain_kind == "ring_direct":
        return _find_by_id(RING_DIRECT_CANDIDATES, cid)
    if domain_kind == "chiral_open":
        return _find_by_id(CHIRAL_OPEN_CANDIDATES, cid)
    raise ValueError(f"Unknown domain_kind={domain_kind!r}")


def get_locked_t4_continuations() -> Dict[str, Tuple[str, str]]:
    out: Dict[str, Tuple[str, str]] = {}
    for sid, vi in T4_LOCKED_VARIANTS.items():
        neg_t, pos_t = CHIRAL_REV_FC_CANDIDATES[sid][vi]
        out[sid] = (neg_t, pos_t)
    return out


def verify_tare3d_prompt_inventory() -> Dict[str, int]:
    """Fail-closed verification of zero forbidden leakage, distinctness from M3D-25 prompts, and exact T4 symmetry."""
    base_counts = verify_m3d25_prompt_inventory()

    prior_ring_users = {c["user"] for c in (*RING_OPEN_CANDIDATES, RING_OPEN_UNSCREENED)}
    prior_ring_leads = {c["lead_in"] for c in (*RING_OPEN_CANDIDATES, RING_OPEN_UNSCREENED)}
    seen_t2_ids: set = set()
    seen_t2_users: set = set()
    seen_t2_leads: set = set()
    for cand in RING_T2_PROMPTS:
        cid = cand["id"]
        if cid in seen_t2_ids:
            raise ValueError(f"Duplicate T2 prompt id: {cid}")
        seen_t2_ids.add(cid)
        for fld in ("user", "lead_in"):
            txt = cand[fld]
            if not txt.strip():
                raise ValueError(f"Empty {fld} in {cid}")
            if txt.startswith(" "):
                raise ValueError(f"Leading space in {cid}.{fld}: {txt!r}")
            if FORBIDDEN_RING_LEGACY.search(txt) or FORBIDDEN_RING_OPEN_AND_ATLAS.search(txt):
                raise ValueError(f"Forbidden ring word in {cid}.{fld}: {txt!r}")
        if cand["user"] in prior_ring_users or cand["user"] in seen_t2_users:
            raise ValueError(f"Non-unique ring user prompt in {cid}")
        if cand["lead_in"] in prior_ring_leads or cand["lead_in"] in seen_t2_leads:
            raise ValueError(f"Non-unique ring lead_in in {cid}")
        seen_t2_users.add(cand["user"])
        seen_t2_leads.add(cand["lead_in"])

    prior_chiral_users = {c["user"] for c in (*CHIRAL_OPEN_CANDIDATES, CHIRAL_OPEN_UNSCREENED)}
    prior_chiral_leads = {c["lead_in"] for c in (*CHIRAL_OPEN_CANDIDATES, CHIRAL_OPEN_UNSCREENED)}
    seen_t3_ids: set = set()
    seen_t3_users: set = set()
    seen_t3_leads: set = set()
    for cand in CHIRAL_T3_PROMPTS:
        cid = cand["id"]
        if cid in seen_t3_ids:
            raise ValueError(f"Duplicate T3 prompt id: {cid}")
        seen_t3_ids.add(cid)
        for fld in ("user", "lead_in"):
            txt = cand[fld]
            if not txt.strip():
                raise ValueError(f"Empty {fld} in {cid}")
            if txt.startswith(" "):
                raise ValueError(f"Leading space in {cid}.{fld}: {txt!r}")
            if FORBIDDEN_CHIRAL_OPEN_AND_ATLAS.search(txt) or FORBIDDEN_CHIRAL_RS.search(txt):
                raise ValueError(f"Forbidden chiral word in {cid}.{fld}: {txt!r}")
        if cand["user"] in prior_chiral_users or cand["user"] in seen_t3_users:
            raise ValueError(f"Non-unique chiral user prompt in {cid}")
        if cand["lead_in"] in prior_chiral_leads or cand["lead_in"] in seen_t3_leads:
            raise ValueError(f"Non-unique chiral lead_in in {cid}")
        seen_t3_users.add(cand["user"])
        seen_t3_leads.add(cand["lead_in"])

    # Verify literal textual R/S positive controls: zero turning/answer-mapping hints & exact away/toward match
    for lbl, txt in (
        ("away_lit_neg", CHIRAL_VIEW_AWAY_LIT_NEG_USER),
        ("away_lit_pos", CHIRAL_VIEW_AWAY_LIT_POS_USER),
        ("toward_lit_neg", CHIRAL_VIEW_TOWARD_LIT_NEG_USER),
        ("toward_lit_pos", CHIRAL_VIEW_TOWARD_LIT_POS_USER),
    ):
        if FORBIDDEN_CHIRAL_OPEN_AND_ATLAS.search(txt):
            raise ValueError(f"Answer-mapping hint leaked into {lbl}: {txt!r}")
    if CHIRAL_VIEW_AWAY_LIT_NEG_USER.replace("away from", "toward") != CHIRAL_VIEW_TOWARD_LIT_NEG_USER:
        raise ValueError("Literal neg away/toward prompts must differ ONLY in 'away from' vs 'toward'")
    if CHIRAL_VIEW_AWAY_LIT_POS_USER.replace("away from", "toward") != CHIRAL_VIEW_TOWARD_LIT_POS_USER:
        raise ValueError("Literal pos away/toward prompts must differ ONLY in 'away from' vs 'toward'")
    if CHIRAL_VIEW_AWAY_LIT_NEG_USER == CHIRAL_VIEW_AWAY_USER or CHIRAL_VIEW_AWAY_LIT_POS_USER == CHIRAL_VIEW_AWAY_USER:
        raise ValueError("Literal R/S replacement failed")

    # Verify locked M3D-25 references exist
    _ = get_locked_m3d25_prompt("ring_open", "ring_open_1")
    _ = get_locked_m3d25_prompt("ring_open", "ring_open_3")
    _ = get_locked_m3d25_prompt("ring_direct", "ring_direct_2")
    _ = get_locked_m3d25_prompt("chiral_open", "chiral_open_3")
    _ = get_locked_t4_continuations()

    return {
        **base_counts,
        "n_ring_t2_prompts": len(RING_T2_PROMPTS),
        "n_chiral_t3_prompts": len(CHIRAL_T3_PROMPTS),
        "n_t4_locked_slots": len(T4_LOCKED_VARIANTS),
    }


def build_tare3d_inventory() -> Dict[str, object]:
    counts = verify_tare3d_prompt_inventory()
    return {
        "counts": counts,
        "system_prompt": SYSTEM_PROMPT,
        "locked_m3d25_specs": LOCKED_M3D25_SPECS,
        "t4_locked_alpha": T4_LOCKED_ALPHA,
        "t4_locked_variants": dict(T4_LOCKED_VARIANTS),
        "t4_depth_grid": {k: list(v) for k, v in T4_DEPTH_GRID.items()},
        "ring": {
            "cal_neu_user": RING_CAL_NEU_USER,
            "cal_neg_user": RING_CAL_NEG_USER,
            "cal_pos_user": RING_CAL_POS_USER,
            "generic_clauses": list(GENERIC_RING_CLAUSES),
            "locked_open": {
                "qwen": get_locked_m3d25_prompt("ring_open", "ring_open_1"),
                "olmo2": get_locked_m3d25_prompt("ring_open", "ring_open_3"),
            },
            "secondary_direct": get_locked_m3d25_prompt("ring_direct", "ring_direct_2"),
            "t2_prompts": [dict(c) for c in RING_T2_PROMPTS],
        },
        "chiral": {
            "cal_neu_user": CHIRAL_CAL_NEU_USER,
            "cal_neg_user": CHIRAL_CAL_NEG_USER,
            "cal_pos_user": CHIRAL_CAL_POS_USER,
            "generic_clauses": list(GENERIC_CHIRAL_CLAUSES),
            "locked_open": get_locked_m3d25_prompt("chiral_open", "chiral_open_3"),
            "t3_prompts": [dict(c) for c in CHIRAL_T3_PROMPTS],
            "view_away_user": CHIRAL_VIEW_AWAY_USER,
            "view_toward_user": CHIRAL_VIEW_TOWARD_USER,
            "view_away_lit_neg_user": CHIRAL_VIEW_AWAY_LIT_NEG_USER,
            "view_away_lit_pos_user": CHIRAL_VIEW_AWAY_LIT_POS_USER,
            "view_toward_lit_neg_user": CHIRAL_VIEW_TOWARD_LIT_NEG_USER,
            "view_toward_lit_pos_user": CHIRAL_VIEW_TOWARD_LIT_POS_USER,
            "rev_fc_locked": {k: list(v) for k, v in get_locked_t4_continuations().items()},
        },
    }
