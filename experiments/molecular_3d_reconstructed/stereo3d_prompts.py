"""Locked dual-tokenizer-verified prompt suite & wording-blind atlas definitions for M3D-22 (stereo3d01)."""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

ALK_NEU = (
    "A disubstituted alkene has a rigid carbon-carbon double bond.\n"
    "Relative 3D arrangement:"
)
ALK_FAM_CIS = (
    "A disubstituted alkene has a rigid carbon-carbon double bond with its two "
    "substituents in the cis configuration.\nRelative 3D arrangement:"
)
ALK_FAM_TRANS = (
    "A disubstituted alkene has a rigid carbon-carbon double bond with its two "
    "substituents in the trans configuration.\nRelative 3D arrangement:"
)

SHARED_NEU = (
    "Compare the directions of the two marked attachments relative to the reference plane.\n"
    "Their spatial relationship is:"
)
SHARED_FAM_CIS = (
    "Compare the directions of the two marked attachments relative to the reference plane "
    "in the cis arrangement.\nTheir spatial relationship is:"
)
SHARED_FAM_TRANS = (
    "Compare the directions of the two marked attachments relative to the reference plane "
    "in the trans arrangement.\nTheir spatial relationship is:"
)

RING_NEU = (
    "A saturated ring carries two substituents.\n"
    "Relative to the ring plane:"
)

CHIRAL_NEU = (
    "A tetrahedral stereocenter has four distinct substituents numbered in conventional "
    "stereochemical priority order. Viewing down the bond to the fourth substituent, "
    "the path from first through second to third runs:"
)
CHIRAL_FAM_R = (
    "A tetrahedral stereocenter has four distinct substituents in the R configuration, "
    "numbered in conventional stereochemical priority order. Viewing down the bond to the "
    "fourth substituent, the path from first through second to third runs:"
)
CHIRAL_FAM_S = (
    "A tetrahedral stereocenter has four distinct substituents in the S configuration, "
    "numbered in conventional stereochemical priority order. Viewing down the bond to the "
    "fourth substituent, the path from first through second to third runs:"
)

# 8 strictly disjoint generic 3D-alkene prose clauses (0 2-gram / 0 3-gram overlap with ALL test sets)
GENERIC_ALK_CLAUSES: Tuple[str, ...] = (
    " In this unsaturated hydrocarbon, the vinyl framework holds",
    " Within this planar olefinic core, the sp2 scaffold keeps",
    " Along this fixed ethylene unit, every vinyl center anchors",
    " Around this rigid carbon-carbon moiety, paired residues connect",
    " Inside this flat alkene skeleton, non-hydrogen pendants extend",
    " Measuring across this olefinic bridge, heavy functional units rest",
    " Examining this substituted vinyl motif, both pendant fragments join",
    " Throughout this constrained planar unit, organic moieties bind",
)

# Each pair is ordered as (neg_label_text [cis / S], pos_label_text [trans / R])
# Consistent with y = -1 (cis / S) and y = +1 (trans / R) throughout M3D-22!
ALK_K0_SETS: Dict[str, Tuple[str, str]] = {
    "k0_1": (" same side of the double bond.", " opposite sides of the double bond."),
    "k0_2": (" paired on one face of the bond.", " placed across opposing faces of the bond."),
    "k0_3": (" adjacent on one edge of the rigid bond.", " diagonal across the rigid bond."),
}

ALK_FULL_SETS: Dict[str, Tuple[str, str]] = {
    "s1": (
        " The two attached groups lie on the same side of the rigid double bond.",
        " The two attached groups lie on opposite sides of the rigid double bond.",
    ),
    "s2": (
        " Relative to the axis of the double bond, both substituents project toward a single face.",
        " Relative to the axis of the double bond, the substituents project toward opposing faces.",
    ),
    "s3": (
        " Across the planar carbon link, the two heavy branches sit closer together on one edge.",
        " Across the planar carbon link, the two heavy branches sit farther apart on opposing edges.",
    ),
    "s4": (
        " Looking perpendicular to the central double bond, the paired branches point in matching directions.",
        " Looking perpendicular to the central double bond, the paired branches point in reversed directions.",
    ),
    "s5": (
        " Around the rigid central link, both side groups occupy the same half-plane.",
        " Around the rigid central link, the side groups occupy opposite half-planes.",
    ),
    "s6": (
        " Viewed edge-on to the carbon bridge, the two substituents share one side of the axis.",
        " Viewed edge-on to the carbon bridge, the two substituents straddle opposing sides of the axis.",
    ),
    "s7": (
        " In three-dimensional space, the paired attachments face toward each other across the bond.",
        " In three-dimensional space, the paired attachments face away from each other across the bond.",
    ),
    "s8": (
        " Same side of the double bond holds both substituents.",
        " Opposite sides of the double bond hold both substituents.",
    ),
}

SHARED_SETS: Dict[str, Tuple[str, str]] = {
    "sh1": (
        " Both attachments point toward the same side of the reference plane.",
        " The attachments point toward opposite sides of the reference plane.",
    ),
    "sh2": (
        " Relative to the dividing plane, the two marked groups occupy one common face.",
        " Relative to the dividing plane, the two marked groups occupy opposing faces.",
    ),
    "sh3": (
        " Projected perpendicular to the plane, both vectors share a matching direction.",
        " Projected perpendicular to the plane, the two vectors point in reversed directions.",
    ),
    "sh4": (
        " Same side of the reference plane holds both marked attachments.",
        " Opposite sides of the reference plane hold the two marked attachments.",
    ),
}

RING_SETS: Dict[str, Tuple[str, str]] = {
    "rg1": (
        " Both ring substituents project from the same face of the saturated ring.",
        " The two ring substituents project from opposite faces of the saturated ring.",
    ),
    "rg2": (
        " Relative to the mean ring plane, the paired groups sit on one side.",
        " Relative to the mean ring plane, the paired groups sit on opposing sides.",
    ),
    "rg3": (
        " Across the saturated ring framework, both attached branches point together in one direction.",
        " Across the saturated ring framework, the attached branches point away in opposing directions.",
    ),
    "rg4": (
        " Same face of the saturated ring carries both substituents.",
        " Opposite faces of the saturated ring carry the two substituents.",
    ),
}

# Ordered (S = -1 [counterclockwise], R = +1 [clockwise])
CHIRAL_SETS: Dict[str, Tuple[str, str]] = {
    "ch1": (" counterclockwise.", " clockwise."),
    "ch2": (" in a counterclockwise direction around the center.", " in a clockwise direction around the center."),
    "ch3": (" following a left-handed counterclockwise turn.", " following a right-handed clockwise turn."),
    "ch4": (" turning to the left around the viewing axis.", " turning to the right around the viewing axis."),
}

FORBIDDEN_UNFAM_WORDS = re.compile(
    r"\b(cis|trans|isomer|isomers|stereoisomer|stereoisomers|entgegen|zusammen|dextro|levo)\b",
    re.IGNORECASE,
)
FORBIDDEN_ATLAS_WORDS = re.compile(
    r"\b(cis|trans|same|opposite|opposing|single|matching|reversed|closer|farther|"
    r"together|away|straddle|share|face|faces|side|sides|edge|edges|half|"
    r"clockwise|counterclockwise|right|left)\b",
    re.IGNORECASE,
)


def _words(s: str) -> List[str]:
    return re.findall(r"[a-z]+", s.lower())


def _ngrams(ws: List[str], n: int) -> set:
    return {tuple(ws[i : i + n]) for i in range(max(0, len(ws) - n + 1))}


def verify_prompt_integrity() -> Dict[str, int]:
    """Programmatically verify zero forbidden words and zero 2-gram/3-gram overlap."""
    all_test = [
        s
        for d in (ALK_K0_SETS, ALK_FULL_SETS, SHARED_SETS, RING_SETS, CHIRAL_SETS)
        for pair in d.values()
        for s in pair
    ]
    for s in all_test:
        m = FORBIDDEN_UNFAM_WORDS.search(s)
        if m:
            raise ValueError(f"Forbidden label word {m.group(0)!r} in test sentence: {s!r}")

    t2 = set().union(*(_ngrams(_words(s), 2) for s in all_test))
    t3 = set().union(*(_ngrams(_words(s), 3) for s in all_test))
    for i, c in enumerate(GENERIC_ALK_CLAUSES):
        m = FORBIDDEN_ATLAS_WORDS.search(c)
        if m:
            raise ValueError(f"Forbidden spatial word {m.group(0)!r} in generic clause {i}: {c!r}")
        ov2 = _ngrams(_words(c), 2) & t2
        ov3 = _ngrams(_words(c), 3) & t3
        if ov2 or ov3:
            raise ValueError(f"Lexical overlap in generic clause {i}: 2g={ov2}, 3g={ov3}")
    return {
        "n_generic_clauses": len(GENERIC_ALK_CLAUSES),
        "n_alk_k0": len(ALK_K0_SETS),
        "n_alk_full": len(ALK_FULL_SETS),
        "n_shared": len(SHARED_SETS),
        "n_ring": len(RING_SETS),
        "n_chiral": len(CHIRAL_SETS),
    }


def build_prompt_payload() -> dict:
    """Return deterministic JSON-serializable prompt payload for GPU runner."""
    verify_prompt_integrity()
    return {
        "alk_neu": ALK_NEU,
        "alk_fam_neg": ALK_FAM_CIS,
        "alk_fam_pos": ALK_FAM_TRANS,
        "shared_neu": SHARED_NEU,
        "shared_fam_neg": SHARED_FAM_CIS,
        "shared_fam_pos": SHARED_FAM_TRANS,
        "ring_neu": RING_NEU,
        "chiral_neu": CHIRAL_NEU,
        "chiral_fam_neg": CHIRAL_FAM_S,
        "chiral_fam_pos": CHIRAL_FAM_R,
        "generic_alk_clauses": list(GENERIC_ALK_CLAUSES),
        "alk_k0_sets": {k: list(v) for k, v in ALK_K0_SETS.items()},
        "alk_full_sets": {k: list(v) for k, v in ALK_FULL_SETS.items()},
        "shared_sets": {k: list(v) for k, v in SHARED_SETS.items()},
        "ring_sets": {k: list(v) for k, v in RING_SETS.items()},
        "chiral_sets": {k: list(v) for k, v in CHIRAL_SETS.items()},
    }
