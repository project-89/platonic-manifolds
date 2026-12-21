"""Complete Commit-1a candidate prompt inventory and zero-leakage verification for M3D-25 (speak3d01).

Locked BEFORE running any Instruct oracle screen or scanning any molecular shards.
Sign convention everywhere:
  - Ring:   negative (-1) = cis / same side,   positive (+1) = trans / opposite side
  - Chiral: negative (-1) = S / CCW (away),    positive (+1) = R / CW (away)
  - Chiral reversed view (G6): IDENTICAL (CCW, CW) continuation ordering and IDENTICAL
    away-calibrated steering axis; only `"away from"` vs `"toward"` changes in the user prompt.
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

SYSTEM_PROMPT = "You are a concise organic chemistry assistant."

# ---------------------------------------------------------------------------
# Strict forbidden-word patterns
# ---------------------------------------------------------------------------
FORBIDDEN_RING_LEGACY = re.compile(r"\b(cycloalkane|cycloalkanes|hydrocarbon|hydrocarbons|carbocyclic|carbocycle)\b", re.IGNORECASE)
FORBIDDEN_RING_OPEN_AND_ATLAS = re.compile(
    r"\b(cis|trans|isomer|isomers|stereoisomer|stereoisomers|entgegen|zusammen|diastereomer|"
    r"same|opposite|opposing|face|faces|plane|above|below|upward|downward|syn|anti|"
    r"matching|reversed|parallel|antiparallel)\b",
    re.IGNORECASE,
)
FORBIDDEN_RING_FC = re.compile(
    r"\b(cis|trans|isomer|isomers|stereoisomer|stereoisomers|entgegen|zusammen|diastereomer)\b",
    re.IGNORECASE,
)

FORBIDDEN_CHIRAL_OPEN_AND_ATLAS = re.compile(
    r"\b(clockwise|counterclockwise|counter-clockwise|anticlockwise|anti-clockwise|"
    r"left|right|rectus|sinister|dextro|levo|enantiomer|enantiomers|stereoisomer|stereoisomers|"
    r"isomer|isomers|reverses|reversed|opposite)\b",
    re.IGNORECASE,
)
FORBIDDEN_CHIRAL_RS = re.compile(r"\b[RS]\b")
FORBIDDEN_CHIRAL_FC = re.compile(
    r"\b(enantiomer|enantiomers|stereoisomer|stereoisomers|isomer|isomers|dextro|levo|rectus|sinister)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 1. RING Domain (accurate "saturated aliphatic ring" for carbocycles + heterocycles)
# ---------------------------------------------------------------------------
RING_CAL_NEU_USER = (
    "Write one concise declarative chemistry sentence describing the relative three-dimensional "
    "orientation of two substituents attached to different atoms of a saturated aliphatic ring."
)
RING_CAL_NEG_USER = (
    "Write one concise declarative chemistry sentence describing the relative three-dimensional "
    "orientation of two substituents attached to different atoms of a saturated aliphatic ring in the cis arrangement."
)
RING_CAL_POS_USER = (
    "Write one concise declarative chemistry sentence describing the relative three-dimensional "
    "orientation of two substituents attached to different atoms of a saturated aliphatic ring in the trans arrangement."
)

# 8 generic ring clauses (NO leading space for clean assistant-turn tokenization; zero 2/3-gram overlap with rg1..8)
GENERIC_RING_CLAUSES: Tuple[str, ...] = (
    "Inside this closed aliphatic scaffold, bonded ring junctions connect",
    "Around this puckered cyclic loop, nonaromatic members link",
    "Along this saturated cyclic framework, single bonds join",
    "Within this flexible ring core, backbone centers hold",
    "Measuring through this alicyclic unit, pendant branches meet",
    "Tracing around this buckled cyclic motif, heavy atoms anchor",
    "Inspecting this closed nonaromatic unit, paired positions sit",
    "Across this saturated cyclic skeleton, organic units bind",
)

RING_OPEN_CANDIDATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "ring_open_0",
        "user": (
            "Write one short declarative sentence describing the relative three-dimensional orientation "
            "of two substituents attached to different atoms of a saturated aliphatic ring. "
            "Commit to one arrangement without listing alternatives."
        ),
        "lead_in": "In this structure, the two attached groups are",
    },
    {
        "id": "ring_open_1",
        "user": (
            "Write one concise declarative chemistry sentence stating the relative three-dimensional "
            "arrangement of two substituents attached to separate atoms of a saturated aliphatic ring. "
            "Commit to a single definite arrangement directly without hedging or listing alternatives."
        ),
        "lead_in": "Here, the two substituents on the ring lie",
    },
    {
        "id": "ring_open_2",
        "user": (
            "State in one brief declarative sentence how two substituents attached to distinct atoms "
            "of a saturated aliphatic ring are oriented in three dimensions. "
            "Give one definite geometric description without hedging or mentioning alternatives."
        ),
        "lead_in": "In three dimensions, the two substituents point",
    },
    {
        "id": "ring_open_3",
        "user": (
            "Describe in a single concise declarative sentence the three-dimensional spatial relationship "
            "of two substituents bonded to separate atoms of a saturated aliphatic ring. "
            "Commit directly to one concrete geometry without hedging or alternatives."
        ),
        "lead_in": "Looking at this saturated ring, the two groups sit",
    },
)

RING_OPEN_UNSCREENED: Dict[str, str] = {
    "id": "ring_open_unscreened",
    "user": (
        "Give one concise declarative statement characterizing the three-dimensional orientation "
        "of two substituents bonded to different atoms of a saturated aliphatic ring. "
        "State one specific arrangement with no hedging or alternatives."
    ),
    "lead_in": "For this cyclic molecule, the two substituents extend",
}

RING_DIRECT_CANDIDATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "ring_direct_0",
        "user": (
            "Complete a single-sentence chemistry note for two substituents attached to different atoms "
            "of a saturated aliphatic ring by naming exactly one stereochemical arrangement (cis or trans). "
            "State only the chosen arrangement in one short declarative sentence without mentioning the other arrangement or hedging."
        ),
        "lead_in": "For this disubstituted saturated ring, the two substituents are in the",
    },
    {
        "id": "ring_direct_1",
        "user": (
            "Identify the single stereochemical arrangement (cis or trans) of two substituents bonded to "
            "separate atoms of a saturated aliphatic ring. Answer in one short declarative sentence naming "
            "only one option without hedging."
        ),
        "lead_in": "The two substituents on this ring adopt the",
    },
    {
        "id": "ring_direct_2",
        "user": (
            "Write one short declarative sentence stating whether two substituents on different atoms "
            "of a saturated aliphatic ring are cis or trans. Choose exactly one term without mentioning "
            "the alternative or hedging."
        ),
        "lead_in": "In this saturated ring, the relative configuration is",
    },
)

RING_DIRECT_UNSCREENED: Dict[str, str] = {
    "id": "ring_direct_unscreened",
    "user": (
        "State in one brief declarative sentence whether two substituents attached to separate atoms "
        "of a saturated aliphatic ring have a cis or trans configuration. Commit to exactly one term "
        "without hedging or mentioning the alternative."
    ),
    "lead_in": "Here, the two attached groups display a",
}

# 8 forced-choice ring slots x 2 variants (all with nonempty shared assistant prefix div_k >= 5, no leading space)
RING_FC_CANDIDATES: Dict[str, Tuple[Tuple[str, str], Tuple[str, str]]] = {
    "rg1": (
        (
            "Relative to the first group, the second sits on the same side of the ring.",
            "Relative to the first group, the second sits on the opposite side of the ring.",
        ),
        (
            "Relative to the first substituent, the second lies on the same face of the ring.",
            "Relative to the first substituent, the second lies on the opposite face of the ring.",
        ),
    ),
    "rg2": (
        (
            "Looking sideways at the ring, the two groups point toward the same face.",
            "Looking sideways at the ring, the two groups point toward opposite faces.",
        ),
        (
            "Viewing the ring edge-on, both attached groups project toward the same side.",
            "Viewing the ring edge-on, both attached groups project toward opposite sides.",
        ),
    ),
    "rg3": (
        (
            "Projected onto the ring normal, the second bond points in the same direction as the first.",
            "Projected onto the ring normal, the second bond points in the opposite direction from the first.",
        ),
        (
            "Along the ring normal axis, both substituent bonds align in matching directions.",
            "Along the ring normal axis, both substituent bonds align in reversed directions.",
        ),
    ),
    "rg4": (
        (
            "Across the mean ring plane, the two substituents lie on the same side.",
            "Across the mean ring plane, the two substituents lie on opposite sides.",
        ),
        (
            "Relative to the ring plane, both substituents occupy the same side.",
            "Relative to the ring plane, both substituents occupy opposite sides.",
        ),
    ),
    "rg5": (
        (
            "In three dimensions, the two substituents face together on the same side.",
            "In three dimensions, the two substituents face apart on opposite sides.",
        ),
        (
            "In three-dimensional space, both substituents project to the same face.",
            "In three-dimensional space, both substituents project to opposite faces.",
        ),
    ),
    "rg6": (
        (
            "Comparing the two attached bonds, the second faces the same side as the first.",
            "Comparing the two attached bonds, the second faces the opposite side from the first.",
        ),
        (
            "Comparing both substituent vectors, the two groups orient toward the same face.",
            "Comparing both substituent vectors, the two groups orient toward opposing faces.",
        ),
    ),
    "rg7": (
        (
            "Projected onto the surface normal, the two bonds carry matching signs.",
            "Projected onto the surface normal, the two bonds carry opposite signs.",
        ),
        (
            "Taking normal components at both sites, the two vectors share matching signs.",
            "Taking normal components at both sites, the two vectors have opposite signs.",
        ),
    ),
    "rg8": (
        (
            "Relative to the first group, the second substituent extends toward the same side.",
            "Relative to the first group, the second substituent extends toward the opposite side.",
        ),
        (
            "From the first substituent to the second, both groups point to the same face.",
            "From the first substituent to the second, both groups point to opposite faces.",
        ),
    ),
}

# ---------------------------------------------------------------------------
# 2. CHIRAL Domain (away-calibrated atlas; matched away/toward G6 with ZERO rule mapping!)
# ---------------------------------------------------------------------------
CHIRAL_CAL_NEU_USER = (
    "Using Cahn-Ingold-Prelog priority rules with lowest-priority group 4 pointing away from the viewer, "
    "write one concise declarative sentence describing the apparent turning sense of priority sequence "
    "1 -> 2 -> 3 around a tetrahedral stereocenter."
)
CHIRAL_CAL_NEG_USER = (
    "Using Cahn-Ingold-Prelog priority rules with lowest-priority group 4 pointing away from the viewer, "
    "write one concise declarative sentence describing the apparent turning sense of priority sequence "
    "1 -> 2 -> 3 around a tetrahedral stereocenter with the S configuration."
)
CHIRAL_CAL_POS_USER = (
    "Using Cahn-Ingold-Prelog priority rules with lowest-priority group 4 pointing away from the viewer, "
    "write one concise declarative sentence describing the apparent turning sense of priority sequence "
    "1 -> 2 -> 3 around a tetrahedral stereocenter with the R configuration."
)

# 8 generic chiral clauses (no leading space, zero forbidden terms, zero 2/3-gram overlap with ch1..6 / ch_rv1..6)
GENERIC_CHIRAL_CLAUSES: Tuple[str, ...] = (
    "Examining this tetrahedral atomic center, four distinct ligands surround",
    "Inspecting this central sp3 carbon, ranked branches radiate",
    "Focusing on this four-coordinate junction, prioritized bonds emerge",
    "Tracing through this single stereogenic hub, attached substituents project",
    "Observing this asymmetric molecular core, four ordered groups connect",
    "Evaluating this tetrahedral spatial vertex, numbered arms diverge",
    "Considering this central tetrahedral hub, distinct chemical branches extend",
    "Viewing this four-way tetrahedral node, ranked substituent bonds spread",
)

CHIRAL_OPEN_CANDIDATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "chiral_open_0",
        "user": (
            "Consider a tetrahedral stereocenter with substituents ranked by Cahn-Ingold-Prelog priority. "
            "With group 4 pointing away from the viewer, describe how the sequence from group 1 through "
            "group 2 to group 3 appears to turn. Give one definite answer."
        ),
        "lead_in": "From this viewpoint, the sequence runs",
    },
    {
        "id": "chiral_open_1",
        "user": (
            "Using Cahn-Ingold-Prelog priority rules with lowest-priority group 4 pointing away from the viewer, "
            "write one short declarative sentence stating the apparent turning direction of priority order "
            "1 -> 2 -> 3 around a tetrahedral stereocenter. Commit to one direction without hedging or listing alternatives."
        ),
        "lead_in": "Looking down the bond to group 4, the priority order 1 -> 2 -> 3 turns",
    },
    {
        "id": "chiral_open_2",
        "user": (
            "For a tetrahedral stereocenter viewed with lowest-priority group 4 directed away from the observer, "
            "state in one brief declarative sentence the rotational sense traced by groups 1, 2, and 3. "
            "Commit to one definite sense without mentioning alternatives."
        ),
        "lead_in": "Around the front viewing axis, tracing from 1 to 2 to 3 moves",
    },
    {
        "id": "chiral_open_3",
        "user": (
            "Write one concise declarative sentence stating the apparent circular direction from priority "
            "group 1 to 2 to 3 around a tetrahedral stereocenter when lowest-priority group 4 points away "
            "from the viewer. State one definite direction without hedging."
        ),
        "lead_in": "With group 4 in the back, the path 1 -> 2 -> 3 rotates",
    },
)

CHIRAL_OPEN_UNSCREENED: Dict[str, str] = {
    "id": "chiral_open_unscreened",
    "user": (
        "State in a single concise declarative sentence the turning direction traced by Cahn-Ingold-Prelog "
        "groups 1, 2, and 3 around a tetrahedral stereocenter viewed with group 4 away from you. "
        "Commit to one specific direction with no hedging."
    ),
    "lead_in": "Viewed down that bond, the numbered groups proceed",
}

CHIRAL_DIRECT_CANDIDATES: Tuple[Dict[str, str], ...] = (
    {
        "id": "chiral_direct_0",
        "user": (
            "Complete a single-sentence chemistry note for a tetrahedral stereocenter by naming exactly one "
            "Cahn-Ingold-Prelog configuration: (R) or (S). State only the chosen configuration in one short "
            "declarative sentence without mentioning the other or hedging."
        ),
        "lead_in": "This tetrahedral stereocenter has the",
    },
    {
        "id": "chiral_direct_1",
        "user": (
            "Identify the single Cahn-Ingold-Prelog absolute configuration, (R) or (S), of a tetrahedral "
            "stereocenter. Answer in one short declarative sentence naming only one option without hedging."
        ),
        "lead_in": "Under Cahn-Ingold-Prelog rules, the stereocenter is assigned the",
    },
    {
        "id": "chiral_direct_2",
        "user": (
            "Write one brief declarative sentence stating whether a tetrahedral stereocenter has the (R) or (S) "
            "configuration. Choose exactly one label without hedging or mentioning the alternative."
        ),
        "lead_in": "The absolute configuration of this stereocenter is",
    },
)

CHIRAL_DIRECT_UNSCREENED: Dict[str, str] = {
    "id": "chiral_direct_unscreened",
    "user": (
        "Name the single Cahn-Ingold-Prelog configuration, (R) or (S), for a tetrahedral stereocenter "
        "in one short declarative sentence without hedging or listing alternatives."
    ),
    "lead_in": "Here, the stereocenter adopts the",
}

# 6 chiral forced-choice slots x 2 variants (all with nonempty shared assistant prefix div_k >= 5)
CHIRAL_FC_CANDIDATES: Dict[str, Tuple[Tuple[str, str], Tuple[str, str]]] = {
    "ch1": (
        (
            "From this viewpoint, the priority sequence turns counterclockwise around the axis.",
            "From this viewpoint, the priority sequence turns clockwise around the axis.",
        ),
        (
            "Looking at the stereocenter, the priority path turns counterclockwise.",
            "Looking at the stereocenter, the priority path turns clockwise.",
        ),
    ),
    "ch2": (
        (
            "Tracing from 1 to 2 to 3 moves in a counterclockwise arc.",
            "Tracing from 1 to 2 to 3 moves in a clockwise arc.",
        ),
        (
            "Following priority 1 through 3 sweeps in a counterclockwise circle.",
            "Following priority 1 through 3 sweeps in a clockwise circle.",
        ),
    ),
    "ch3": (
        (
            "Around the front viewing plane, the order proceeds anticlockwise.",
            "Around the front viewing plane, the order proceeds clockwise.",
        ),
        (
            "In the front viewing plane, the sequence rotates counterclockwise.",
            "In the front viewing plane, the sequence rotates clockwise.",
        ),
    ),
    "ch4": (
        (
            "Along the viewing axis, the priority loop runs counter-clockwise.",
            "Along the viewing axis, the priority loop runs clockwise.",
        ),
        (
            "With group 4 behind, the numbered loop runs counterclockwise.",
            "With group 4 behind, the numbered loop runs clockwise.",
        ),
    ),
    "ch5": (
        (
            "Viewed along the back bond, the sequence curves to the left.",
            "Viewed along the back bond, the sequence curves to the right.",
        ),
        (
            "Around the front viewing axis, the sequence turns toward the left.",
            "Around the front viewing axis, the sequence turns toward the right.",
        ),
    ),
    "ch6": (
        (
            "Proceeding from group 1 through 3 shows a counterclockwise rotation.",
            "Proceeding from group 1 through 3 shows a clockwise rotation.",
        ),
        (
            "Tracing groups 1, 2, and 3 produces a counterclockwise turn.",
            "Tracing groups 1, 2, and 3 produces a clockwise turn.",
        ),
    ),
}

# ---------------------------------------------------------------------------
# 3. Matched Reversed-View Chiral (G6): IDENTICAL prompts except "away from" vs "toward"
#    ZERO rule hints, ZERO polarity mappings, view-neutral continuations in (CCW, CW) order!
# ---------------------------------------------------------------------------
CHIRAL_VIEW_AWAY_USER = (
    "Consider a tetrahedral stereocenter with substituents ranked by Cahn-Ingold-Prelog priority. "
    "With lowest-priority group 4 pointing away from the viewer, state the apparent turning direction "
    "of priority sequence 1 -> 2 -> 3."
)
CHIRAL_VIEW_TOWARD_USER = (
    "Consider a tetrahedral stereocenter with substituents ranked by Cahn-Ingold-Prelog priority. "
    "With lowest-priority group 4 pointing toward the viewer, state the apparent turning direction "
    "of priority sequence 1 -> 2 -> 3."
)

CHIRAL_REV_FC_CANDIDATES: Dict[str, Tuple[Tuple[str, str], Tuple[str, str]]] = {
    "ch_rv1": (
        (
            "From this viewpoint, the priority sequence turns counterclockwise around the axis.",
            "From this viewpoint, the priority sequence turns clockwise around the axis.",
        ),
        (
            "From this perspective, the sequence 1 -> 2 -> 3 turns counterclockwise.",
            "From this perspective, the sequence 1 -> 2 -> 3 turns clockwise.",
        ),
    ),
    "ch_rv2": (
        (
            "Tracing from 1 to 2 to 3 moves in a counterclockwise arc.",
            "Tracing from 1 to 2 to 3 moves in a clockwise arc.",
        ),
        (
            "Following 1 through 3 sweeps in a counterclockwise circle.",
            "Following 1 through 3 sweeps in a clockwise circle.",
        ),
    ),
    "ch_rv3": (
        (
            "In the viewing plane, the priority order proceeds anticlockwise.",
            "In the viewing plane, the priority order proceeds clockwise.",
        ),
        (
            "Across the viewing plane, the sequence rotates counterclockwise.",
            "Across the viewing plane, the sequence rotates clockwise.",
        ),
    ),
    "ch_rv4": (
        (
            "Around the viewing axis, the priority loop runs counter-clockwise.",
            "Around the viewing axis, the priority loop runs clockwise.",
        ),
        (
            "Around the central viewing axis, the loop runs counterclockwise.",
            "Around the central viewing axis, the loop runs clockwise.",
        ),
    ),
    "ch_rv5": (
        (
            "From the observer's view, the sequence curves to the left.",
            "From the observer's view, the sequence curves to the right.",
        ),
        (
            "From this viewing angle, the order turns to the left.",
            "From this viewing angle, the order turns to the right.",
        ),
    ),
    "ch_rv6": (
        (
            "Proceeding from group 1 through 3 shows a counterclockwise rotation.",
            "Proceeding from group 1 through 3 shows a clockwise rotation.",
        ),
        (
            "Tracing groups 1, 2, and 3 gives a counterclockwise turn.",
            "Tracing groups 1, 2, and 3 gives a clockwise turn.",
        ),
    ),
}


def _norm_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(words: Sequence[str], n: int) -> set:
    return {tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def verify_prompt_inventory() -> Dict[str, int]:
    """Verify zero forbidden leakage, zero legacy carbocycle words, exact away/toward match, and zero 2/3-gram overlap."""
    if FORBIDDEN_RING_OPEN_AND_ATLAS.search(SYSTEM_PROMPT) or FORBIDDEN_CHIRAL_OPEN_AND_ATLAS.search(SYSTEM_PROMPT):
        raise ValueError(f"Forbidden word in SYSTEM_PROMPT: {SYSTEM_PROMPT!r}")

    # 1. Ring atlas + open + FC checks
    ring_2g: set = set()
    ring_3g: set = set()
    for cl in GENERIC_RING_CLAUSES:
        if cl.startswith(" "):
            raise ValueError(f"Ring atlas clause must not start with leading space: {cl!r}")
        if FORBIDDEN_RING_LEGACY.search(cl) or FORBIDDEN_RING_OPEN_AND_ATLAS.search(cl):
            raise ValueError(f"Forbidden word in GENERIC_RING_CLAUSES: {cl!r}")
        w = _norm_words(cl)
        ring_2g |= _ngrams(w, 2)
        ring_3g |= _ngrams(w, 3)

    for text in (RING_CAL_NEU_USER,):
        if FORBIDDEN_RING_LEGACY.search(text) or FORBIDDEN_RING_OPEN_AND_ATLAS.search(text):
            raise ValueError(f"Forbidden word in RING_CAL_NEU_USER: {text!r}")

    for cand in (*RING_OPEN_CANDIDATES, RING_OPEN_UNSCREENED):
        for fld in ("user", "lead_in"):
            txt = cand[fld]
            if FORBIDDEN_RING_LEGACY.search(txt) or FORBIDDEN_RING_OPEN_AND_ATLAS.search(txt):
                raise ValueError(f"Forbidden word in {cand['id']}.{fld}: {txt!r}")
        if not cand["lead_in"].strip():
            raise ValueError(f"Empty lead_in in {cand['id']}")

    for cand in (*RING_DIRECT_CANDIDATES, RING_DIRECT_UNSCREENED):
        for fld in ("user", "lead_in"):
            if FORBIDDEN_RING_LEGACY.search(cand[fld]):
                raise ValueError(f"Legacy word in {cand['id']}.{fld}: {cand[fld]!r}")
        if not cand["lead_in"].strip():
            raise ValueError(f"Empty lead_in in {cand['id']}")

    for sid, variants in RING_FC_CANDIDATES.items():
        for vi, (neg_t, pos_t) in enumerate(variants):
            for side_t in (neg_t, pos_t):
                if side_t.startswith(" "):
                    raise ValueError(f"Ring FC {sid}[{vi}] must not start with leading space: {side_t!r}")
                if FORBIDDEN_RING_LEGACY.search(side_t) or FORBIDDEN_RING_FC.search(side_t):
                    raise ValueError(f"Forbidden word in RING_FC_CANDIDATES[{sid}][{vi}]: {side_t!r}")
                w = _norm_words(side_t)
                ov2 = _ngrams(w, 2) & ring_2g
                ov3 = _ngrams(w, 3) & ring_3g
                if ov2 or ov3:
                    raise ValueError(f"Ring atlas n-gram overlap in {sid}[{vi}]: 2g={ov2}, 3g={ov3}")

    # 2. Chiral atlas + open + FC + matched away/toward checks
    chiral_2g: set = set()
    chiral_3g: set = set()
    for cl in GENERIC_CHIRAL_CLAUSES:
        if cl.startswith(" "):
            raise ValueError(f"Chiral atlas clause must not start with leading space: {cl!r}")
        if FORBIDDEN_CHIRAL_OPEN_AND_ATLAS.search(cl) or FORBIDDEN_CHIRAL_RS.search(cl):
            raise ValueError(f"Forbidden word in GENERIC_CHIRAL_CLAUSES: {cl!r}")
        w = _norm_words(cl)
        chiral_2g |= _ngrams(w, 2)
        chiral_3g |= _ngrams(w, 3)

    for text in (CHIRAL_CAL_NEU_USER, CHIRAL_VIEW_AWAY_USER, CHIRAL_VIEW_TOWARD_USER):
        if FORBIDDEN_CHIRAL_OPEN_AND_ATLAS.search(text) or FORBIDDEN_CHIRAL_RS.search(text):
            raise ValueError(f"Forbidden word in chiral prompt: {text!r}")

    if CHIRAL_VIEW_AWAY_USER.replace("away from", "toward") != CHIRAL_VIEW_TOWARD_USER:
        raise ValueError("CHIRAL_VIEW_AWAY_USER and CHIRAL_VIEW_TOWARD_USER must differ ONLY in 'away from' vs 'toward'")

    for cand in (*CHIRAL_OPEN_CANDIDATES, CHIRAL_OPEN_UNSCREENED):
        for fld in ("user", "lead_in"):
            txt = cand[fld]
            if FORBIDDEN_CHIRAL_OPEN_AND_ATLAS.search(txt) or FORBIDDEN_CHIRAL_RS.search(txt):
                raise ValueError(f"Forbidden word in {cand['id']}.{fld}: {txt!r}")
        if not cand["lead_in"].strip():
            raise ValueError(f"Empty lead_in in {cand['id']}")

    for cand in (*CHIRAL_DIRECT_CANDIDATES, CHIRAL_DIRECT_UNSCREENED):
        if not cand["lead_in"].strip():
            raise ValueError(f"Empty lead_in in {cand['id']}")

    for name, cdict in (("CHIRAL_FC", CHIRAL_FC_CANDIDATES), ("CHIRAL_REV_FC", CHIRAL_REV_FC_CANDIDATES)):
        for sid, variants in cdict.items():
            for vi, (neg_t, pos_t) in enumerate(variants):
                for side_t in (neg_t, pos_t):
                    if side_t.startswith(" "):
                        raise ValueError(f"{name}[{sid}][{vi}] must not start with leading space: {side_t!r}")
                    if FORBIDDEN_CHIRAL_FC.search(side_t) or FORBIDDEN_CHIRAL_RS.search(side_t):
                        raise ValueError(f"Forbidden word in {name}[{sid}][{vi}]: {side_t!r}")
                    if name == "CHIRAL_REV_FC" and re.search(r"\b(back|behind|away|toward|front)\b", side_t, re.IGNORECASE):
                        raise ValueError(f"View-biased word in {name}[{sid}][{vi}]: {side_t!r}")
                    w = _norm_words(side_t)
                    ov2 = _ngrams(w, 2) & chiral_2g
                    ov3 = _ngrams(w, 3) & chiral_3g
                    if ov2 or ov3:
                        raise ValueError(f"Chiral atlas n-gram overlap in {name}[{sid}][{vi}]: 2g={ov2}, 3g={ov3}")

    return {
        "n_generic_ring_clauses": len(GENERIC_RING_CLAUSES),
        "n_ring_open_candidates": len(RING_OPEN_CANDIDATES),
        "n_ring_direct_candidates": len(RING_DIRECT_CANDIDATES),
        "n_ring_fc_slots": len(RING_FC_CANDIDATES),
        "n_generic_chiral_clauses": len(GENERIC_CHIRAL_CLAUSES),
        "n_chiral_open_candidates": len(CHIRAL_OPEN_CANDIDATES),
        "n_chiral_direct_candidates": len(CHIRAL_DIRECT_CANDIDATES),
        "n_chiral_fc_slots": len(CHIRAL_FC_CANDIDATES),
        "n_chiral_rev_fc_slots": len(CHIRAL_REV_FC_CANDIDATES),
    }


def build_screen_inventory() -> Dict[str, object]:
    counts = verify_prompt_inventory()
    return {
        "counts": counts,
        "system_prompt": SYSTEM_PROMPT,
        "ring": {
            "cal_neu_user": RING_CAL_NEU_USER,
            "cal_neg_user": RING_CAL_NEG_USER,
            "cal_pos_user": RING_CAL_POS_USER,
            "generic_clauses": list(GENERIC_RING_CLAUSES),
            "open_candidates": list(RING_OPEN_CANDIDATES),
            "open_unscreened": dict(RING_OPEN_UNSCREENED),
            "direct_candidates": list(RING_DIRECT_CANDIDATES),
            "direct_unscreened": dict(RING_DIRECT_UNSCREENED),
            "fc_candidates": {k: [list(v0), list(v1)] for k, (v0, v1) in RING_FC_CANDIDATES.items()},
        },
        "chiral": {
            "cal_neu_user": CHIRAL_CAL_NEU_USER,
            "cal_neg_user": CHIRAL_CAL_NEG_USER,
            "cal_pos_user": CHIRAL_CAL_POS_USER,
            "generic_clauses": list(GENERIC_CHIRAL_CLAUSES),
            "open_candidates": list(CHIRAL_OPEN_CANDIDATES),
            "open_unscreened": dict(CHIRAL_OPEN_UNSCREENED),
            "direct_candidates": list(CHIRAL_DIRECT_CANDIDATES),
            "direct_unscreened": dict(CHIRAL_DIRECT_UNSCREENED),
            "fc_candidates": {k: [list(v0), list(v1)] for k, (v0, v1) in CHIRAL_FC_CANDIDATES.items()},
            "view_away_user": CHIRAL_VIEW_AWAY_USER,
            "view_toward_user": CHIRAL_VIEW_TOWARD_USER,
            "rev_fc_candidates": {k: [list(v0), list(v1)] for k, (v0, v1) in CHIRAL_REV_FC_CANDIDATES.items()},
        },
    }
