"""Locked, dual-tokenizer-verified, molecule-blind pre-validated prompt suite for M3D-23 (ring3d01).

Locked verbatim from archived molecule-blind dual-7B text oracle screens:
  - Round 1: results/molecular_3d_reconstructed/ring3d01/oracle_screen_receipt.json
      -> SHARED (`shared_stem_4`, 6/6 strict joint bilateral pass on Qwen2.5-7B & OLMo-2-1124-7B)
  - Round 2: results/molecular_3d_reconstructed/ring3d01/oracle_screen_v2_receipt.json
      -> RING (`ring_v2_stem_2`, 8/8 strong trans-cis contrast on both models, div_k=10..14,
               0 word 2/3-gram overlap with GENERIC_RING_CLAUSES)
      -> CHIRAL (`chiral_v2_stem_1`, prespecified secondary diagnostic: Qwen 4/6 strict bilateral pass,
                 OLMo-2 0/6 honest outcome-blind oracle-development failure!)
      -> CHIRAL_REV (`chiral_rev_v2_stem_1`, reversed-view secondary diagnostic: 0/4 in both models)

Sign convention everywhere: tuple is ALWAYS (neg_text [cis / Z / S], pos_text [trans / E / R]).
Zero molecular data, zero steering vectors, and zero hidden-state patching touched prompt selection.
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

FORBIDDEN_CIS_TRANS = re.compile(
    r"\b(cis|trans|isomer|isomers|stereoisomer|stereoisomers|entgegen|zusammen|diastereomer)\b",
    re.IGNORECASE,
)
FORBIDDEN_CHIRAL = re.compile(
    r"\b(enantiomer|enantiomers|stereoisomer|stereoisomers|isomer|isomers|dextro|levo|rectus|sinister)\b",
    re.IGNORECASE,
)
FORBIDDEN_CHIRAL_RS = re.compile(r"\b[RS]\b")

# 8 strictly disjoint generic saturated-ring prose clauses (0 word 2/3-gram overlap with rg1..rg8)
GENERIC_RING_CLAUSES: Tuple[str, ...] = (
    " Inside this cyclic aliphatic skeleton, carbon junctions link",
    " Around this puckered hydrocarbon loop, ring members join",
    " Along this closed carbocyclic core, single bonds connect",
    " Within this saturated cyclic scaffold, backbone atoms hold",
    " Measuring through this alicyclic loop, pendant branches meet",
    " Tracing around this buckled cyclic frame, heavy centers anchor",
    " Inspecting this nonaromatic closed unit, paired positions sit",
    " Across this flexible cyclic backbone, organic units bind",
)

# ---------------------------------------------------------------------------
# 1. SHARED Cross-Motif Stem (`shared_stem_4`, 6/6 STRICT JOINT PASS in Round 1)
#    Gate G3 primary suite (branch_single on BOTH A_test & B_test_single)
# ---------------------------------------------------------------------------
SHARED_NEU = (
    "Two chemical substituents are attached to different atoms of a double bond or ring framework.\n"
    "Their relative orientation is:"
)
SHARED_FAM_NEG = (
    "Two chemical substituents are attached to different atoms of a double bond or ring framework in the cis arrangement.\n"
    "Their relative orientation is:"
)
SHARED_FAM_POS = (
    "Two chemical substituents are attached to different atoms of a double bond or ring framework in the trans arrangement.\n"
    "Their relative orientation is:"
)

SHARED_SETS: Dict[str, Tuple[str, str]] = {
    "sh1": (
        " The two substituents lie on the same side of the reference plane.",
        " The two substituents lie on two opposite sides of the reference plane.",
    ),
    "sh2": (
        " Across the reference plane, the two groups project toward one face.",
        " Across the reference plane, the two groups project toward opposing faces.",
    ),
    "sh3": (
        " Comparing their normal projections, the two substituent vectors have matching directions.",
        " Comparing their normal projections, the two substituent vectors have reversed directions.",
    ),
    "sh4": (
        " In 3D geometry, both attached groups stay closer together on one side.",
        " In 3D geometry, both attached groups stay farther apart on opposing sides.",
    ),
    "sh5": (
        " The two groups extend toward the same side of the framework.",
        " The two groups extend toward two opposite sides of the framework.",
    ),
    "sh6": (
        " Both chemical substituents occupy the same side of the dividing plane.",
        " Both chemical substituents occupy two opposite sides of the dividing plane.",
    ),
}

# ---------------------------------------------------------------------------
# 2. RING-Specific Wording-Blind Stem (`ring_v2_stem_2`, Round 2)
#    Gate G4 primary suite (dyn_post t >= colon+1, ring-specific 8-clause atlas)
#    Selected indices: rg1#1, rg2#1, rg3#0, rg4#1, rg5#0, rg6#2, rg7#2, rg8#2
# ---------------------------------------------------------------------------
RING_NEU = (
    "Two substituents are bonded to separate carbons of a saturated cycloalkane ring.\n"
    "Their relative orientation is:"
)
RING_FAM_NEG = (
    "Two substituents are bonded to separate carbons of a saturated cycloalkane ring in the cis arrangement.\n"
    "Their relative orientation is:"
)
RING_FAM_POS = (
    "Two substituents are bonded to separate carbons of a saturated cycloalkane ring in the trans arrangement.\n"
    "Their relative orientation is:"
)

RING_SETS: Dict[str, Tuple[str, str]] = {
    "rg1": (
        " Relative to the first group, the second sits on the same side of the ring.",
        " Relative to the first group, the second sits on the opposite side of the ring.",
    ),
    "rg2": (
        " Looking sideways at the ring, the two groups point toward one face.",
        " Looking sideways at the ring, the two groups point toward opposite faces.",
    ),
    "rg3": (
        " Projected onto the ring normal, the second bond points in the same direction as the first.",
        " Projected onto the ring normal, the second bond points in the opposite direction as the first.",
    ),
    "rg4": (
        " Across the ring plane, the two substituents lie on one side.",
        " Across the ring plane, the two substituents lie on opposite sides.",
    ),
    "rg5": (
        " In three dimensions, the two substituents face together on one side.",
        " In three dimensions, the two substituents face apart on opposite sides.",
    ),
    "rg6": (
        " Checking the two attached bonds, the second faces the same side as the first.",
        " Checking the two attached bonds, the second faces the opposite side as the first.",
    ),
    "rg7": (
        " Projected onto the ring normal, the two bonds have matching signs.",
        " Projected onto the ring normal, the two bonds have opposite signs.",
    ),
    "rg8": (
        " Relative to the first group, the second substituent faces the same way across the ring.",
        " Relative to the first group, the second substituent faces the opposite way across the ring.",
    ),
}

# ---------------------------------------------------------------------------
# 3. CHIRAL Secondary Diagnostic Stem (`chiral_v2_stem_1`, Round 2)
#    Honest outcome-blind dual-7B oracle failure documented before Commit 1:
#      Qwen2.5-7B passed 4/6 strict bilateral slots; OLMo-2-1124-7B passed 0/6!
#    Selected indices: ch1#1, ch2#2, ch3#0, ch4#3, ch5#0, ch6#3
# ---------------------------------------------------------------------------
CHIRAL_NEU = (
    "Using Cahn-Ingold-Prelog priority rules with lowest-priority group 4 pointing away from the viewer, "
    "a stereocenter with unspecified configuration has priority sequence 1 -> 2 -> 3 turning:"
)
CHIRAL_FAM_NEG = (
    "Using Cahn-Ingold-Prelog priority rules with lowest-priority group 4 pointing away from the viewer, "
    "a stereocenter with the S configuration has priority sequence 1 -> 2 -> 3 turning:"
)
CHIRAL_FAM_POS = (
    "Using Cahn-Ingold-Prelog priority rules with lowest-priority group 4 pointing away from the viewer, "
    "a stereocenter with the R configuration has priority sequence 1 -> 2 -> 3 turning:"
)

CHIRAL_SETS: Dict[str, Tuple[str, str]] = {
    "ch1": (
        " counterclockwise around the axis.",
        " clockwise around the front central viewing axis.",
    ),
    "ch2": (
        " in a counterclockwise arc.",
        " in a clockwise arc around the bond.",
    ),
    "ch3": (
        " anticlockwise around the center.",
        " clockwise around the central carbon center.",
    ),
    "ch4": (
        " counter-clockwise in the plane.",
        " clockwise in the front viewing plane.",
    ),
    "ch5": (
        " to the left around the viewing axis.",
        " to the right around the viewing axis.",
    ),
    "ch6": (
        " with a counterclockwise rotation.",
        " with a clockwise rotation around the axis.",
    ),
}

# ---------------------------------------------------------------------------
# 4. CHIRAL_REV Reversed-View Secondary Diagnostic (`chiral_rev_v2_stem_1`, Round 2)
#    Honest outcome-blind failure in BOTH models (0/4 in Qwen & OLMo-2)
# ---------------------------------------------------------------------------
CHIRAL_REV_NEU = (
    "Under Cahn-Ingold-Prelog rules, when lowest-priority group 4 points TOWARD the viewer instead of away, "
    "the apparent rotation reverses (clockwise indicates S and counterclockwise indicates R).\n"
    "Here, tracing 1 -> 2 -> 3 turns:"
)
CHIRAL_REV_FAM_NEG = (
    "Under Cahn-Ingold-Prelog rules, when lowest-priority group 4 points TOWARD the viewer instead of away, "
    "the apparent rotation reverses (clockwise indicates S and counterclockwise indicates R).\n"
    "For the S configuration, tracing 1 -> 2 -> 3 turns:"
)
CHIRAL_REV_FAM_POS = (
    "Under Cahn-Ingold-Prelog rules, when lowest-priority group 4 points TOWARD the viewer instead of away, "
    "the apparent rotation reverses (clockwise indicates S and counterclockwise indicates R).\n"
    "For the R configuration, tracing 1 -> 2 -> 3 turns:"
)

CHIRAL_REV_SETS: Dict[str, Tuple[str, str]] = {
    "ch_rev1": (
        " clockwise around the front central viewing axis.",
        " counterclockwise around the axis.",
    ),
    "ch_rev2": (
        " in a clockwise arc around the bond.",
        " in a counterclockwise arc.",
    ),
    "ch_rev3": (
        " clockwise around the central carbon center.",
        " anticlockwise around the center.",
    ),
    "ch_rev4": (
        " with a clockwise rotation around the axis.",
        " with a counterclockwise rotation.",
    ),
}


def _norm_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(words: Sequence[str], n: int) -> set:
    return {tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def verify_prompt_integrity() -> Dict[str, int]:
    """Verify zero forbidden words and zero 2/3-gram overlap between GENERIC_RING_CLAUSES and RING_SETS."""
    atlas_2g: set = set()
    atlas_3g: set = set()
    for cl in GENERIC_RING_CLAUSES:
        if FORBIDDEN_CIS_TRANS.search(cl):
            raise ValueError(f"Forbidden word in generic ring clause: {cl!r}")
        w = _norm_words(cl)
        atlas_2g |= _ngrams(w, 2)
        atlas_3g |= _ngrams(w, 3)

    for sid, (neg_t, pos_t) in SHARED_SETS.items():
        if FORBIDDEN_CIS_TRANS.search(neg_t) or FORBIDDEN_CIS_TRANS.search(pos_t):
            raise ValueError(f"Forbidden word in SHARED_SETS[{sid}]")

    for sid, (neg_t, pos_t) in RING_SETS.items():
        for side_t in (neg_t, pos_t):
            if FORBIDDEN_CIS_TRANS.search(side_t):
                raise ValueError(f"Forbidden word in RING_SETS[{sid}]: {side_t!r}")
            w = _norm_words(side_t)
            if (_ngrams(w, 2) & atlas_2g) or (_ngrams(w, 3) & atlas_3g):
                raise ValueError(f"Atlas n-gram overlap in RING_SETS[{sid}]: {side_t!r}")

    for sdict_name, sdict in (("CHIRAL_SETS", CHIRAL_SETS), ("CHIRAL_REV_SETS", CHIRAL_REV_SETS)):
        for sid, (neg_t, pos_t) in sdict.items():
            for side_t in (neg_t, pos_t):
                if FORBIDDEN_CHIRAL.search(side_t) or FORBIDDEN_CHIRAL_RS.search(side_t):
                    raise ValueError(f"Forbidden word in {sdict_name}[{sid}]: {side_t!r}")

    return {
        "n_generic_ring_clauses": len(GENERIC_RING_CLAUSES),
        "n_shared": len(SHARED_SETS),
        "n_ring": len(RING_SETS),
        "n_chiral": len(CHIRAL_SETS),
        "n_chiral_rev": len(CHIRAL_REV_SETS),
    }


def build_prompt_payload() -> dict:
    verify_prompt_integrity()
    return {
        "generic_ring_clauses": list(GENERIC_RING_CLAUSES),
        "shared_neu": SHARED_NEU,
        "shared_fam_neg": SHARED_FAM_NEG,
        "shared_fam_pos": SHARED_FAM_POS,
        "shared_sets": {k: list(v) for k, v in SHARED_SETS.items()},
        "ring_neu": RING_NEU,
        "ring_fam_neg": RING_FAM_NEG,
        "ring_fam_pos": RING_FAM_POS,
        "ring_sets": {k: list(v) for k, v in RING_SETS.items()},
        "chiral_neu": CHIRAL_NEU,
        "chiral_fam_neg": CHIRAL_FAM_NEG,
        "chiral_fam_pos": CHIRAL_FAM_POS,
        "chiral_sets": {k: list(v) for k, v in CHIRAL_SETS.items()},
        "chiral_rev_neu": CHIRAL_REV_NEU,
        "chiral_rev_fam_neg": CHIRAL_REV_FAM_NEG,
        "chiral_rev_fam_pos": CHIRAL_REV_FAM_POS,
        "chiral_rev_sets": {k: list(v) for k, v in CHIRAL_REV_SETS.items()},
    }
