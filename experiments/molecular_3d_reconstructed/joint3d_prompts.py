"""Locked molecule-blind prompt inventory, zero-keyword paraphrase templates, and strict parsers for M3D-27 (joint3d01).

All calibration clauses for `pol` and `chem` are strictly neutral with respect to both poles,
and all held-out 8-way joint 2D+3D paraphrase templates (`fam_a`, `fam_b`) are programmatically
verified to have ZERO forbidden calibration keywords and ZERO 3-gram overlap with calibration clauses.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import permutations
import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from .tare3d_prompts import build_tare3d_inventory
except ImportError:
    from tare3d_prompts import build_tare3d_inventory

# ---------------------------------------------------------------------------
# System Prompts (locked)
# ---------------------------------------------------------------------------
JOINT3D_SYSTEM_PROMPT = "You are a helpful chemistry assistant. Give a concise, factual answer."
M2D_SYSTEM_PROMPT = "You are a concise organic chemistry assistant."

# ---------------------------------------------------------------------------
# Track A: Strictly Single-Axis Neutral Calibration Prompts & Generic Clauses
# ---------------------------------------------------------------------------
POL_CAL_SPEC = {
    "neutral_user": "Describe the polar surface character of this molecule.",
    "neg_user": (
        "This molecule has a nonpolar, hydrophobic, low-polarity surface. "
        "Describe the polar surface character of this molecule."
    ),
    "pos_user": (
        "This molecule has a strongly polar, hydrophilic, high-polarity surface. "
        "Describe the polar surface character of this molecule."
    ),
    "generic_clauses": [
        "In solution, the molecular exterior interacts with surrounding medium molecules according to its surface character.",
        "The reported surface property depends directly on how partial charges distribute across the molecular boundary.",
        "Partitioning between distinct liquid phases reflects the overall electronic character of the outer shell.",
        "Examining the molecular surface indicates how strongly the structure interacts with surrounding solvents.",
        "The balance of functional groups along the boundary sets the characteristic interfacial behavior of this compound.",
        "Measuring surface polarity classifies the global affinity of this structure toward different liquid environments.",
    ],
}

CHEM_CAL_SPEC = {
    "neutral_user": "Describe the elemental makeup of the saturated ring core of this molecule.",
    "neg_user": (
        "The saturated ring core is purely carbocyclic, built exclusively of carbon atoms with no ring heteroatoms. "
        "Describe the elemental makeup of the saturated ring core of this molecule."
    ),
    "pos_user": (
        "The saturated ring core is heterocyclic, containing nitrogen or oxygen heteroatoms inside the ring. "
        "Describe the elemental makeup of the saturated ring core of this molecule."
    ),
    "generic_clauses": [
        "The atoms occupying the closed cyclic framework determine the elemental identity of the ring core.",
        "Inspecting the skeletal vertices around the saturated loop specifies the composition of the central cycle.",
        "The elemental makeup of the closed backbone establishes which atomic species form the main ring.",
        "Tracing each bonded position along the saturated cycle reveals the exact elemental constitution of the core.",
        "Ring core identity depends directly on which elemental nuclei occupy the closed saturated skeleton.",
        "Examining the closed loop vertices classifies the elemental construction of this saturated ring system.",
    ],
}

# ---------------------------------------------------------------------------
# Track A: Held-Out Zero-Keyword 8-Way Joint 2D+3D Paraphrase Templates
# ---------------------------------------------------------------------------
JOINT_AXES_3 = ("pol", "chem", "ring3d")
JOINT_ALL_6_ORDERS: Tuple[Tuple[str, str, str], ...] = tuple(permutations(JOINT_AXES_3))
JOINT_COMBOS_8: Tuple[Tuple[int, int, int], ...] = tuple(
    (p, c, s) for p in (0, 1) for c in (0, 1) for s in (0, 1)
)

JOINT_COMP_USER_PROMPT = (
    "Summarize three independent structural facts about this unknown saturated cyclic molecule in one concise sentence: "
    "its water-versus-oil affinity, the elemental makeup of its saturated ring backbone, "
    "and the three-dimensional arrangement of its two attached ring groups."
)

# Forbidden calibration label keywords checked strictly against EVERY held-out paraphrase fragment
FORBIDDEN_JOINT_KEYWORDS = (
    "polar",
    "nonpolar",
    "non-polar",
    "polarity",
    "hydrophilic",
    "hydrophobic",
    "carbocyclic",
    "carbocycle",
    "heterocyclic",
    "heterocycle",
    "heteroatom",
    "heteroatoms",
    "cis",
    "trans",
    "same side",
    "opposite side",
    "opposite sides",
    "same face",
    "opposite face",
)

JOINT_PARAPHRASE_FAMILIES: Dict[str, Dict[str, object]] = {
    "fam_a": {
        "prefix": "For this cyclic compound, ",
        "join_sep": "; ",
        "join_last": "; and ",
        "suffix": ".",
        "frags": {
            "pol": (
                "it exhibits waxy water-repelling behavior toward oily organic phases",
                "it exhibits strong water-attracting behavior toward aqueous liquid phases",
            ),
            "chem": (
                "its closed loop consists exclusively of linked carbon vertices",
                "its closed loop incorporates nitrogen or oxygen vertices",
            ),
            "ring3d": (
                "its two attached branches project together into one shared hemisphere above its loop plane",
                "its two attached branches point apart across two opposing hemispheres around its loop plane",
            ),
        },
    },
    "fam_b": {
        "prefix": "Structurally, this saturated cycle ",
        "join_sep": ", ",
        "join_last": ", and ",
        "suffix": ".",
        "frags": {
            "pol": (
                "repels aqueous media and favors greasy hydrocarbon solvents",
                "attracts aqueous media through abundant hydrogen-bonding groups",
            ),
            "chem": (
                "builds its central ring backbone solely from carbon atoms",
                "inserts nitrogen or oxygen atoms directly into its central ring backbone",
            ),
            "ring3d": (
                "positions both ring substituents together on one common half-space above the cycle plane",
                "positions the two ring substituents on separated opposing half-spaces across the cycle plane",
            ),
        },
    },
}


def build_joint_candidate(family: str, order: Tuple[str, str, str], p: int, c: int, s: int) -> str:
    fam = JOINT_PARAPHRASE_FAMILIES[family]
    frags = fam["frags"]
    idx_map = {"pol": int(p), "chem": int(c), "ring3d": int(s)}
    parts = [frags[ax][idx_map[ax]] for ax in order]
    return f"{fam['prefix']}{parts[0]}{fam['join_sep']}{parts[1]}{fam['join_last']}{parts[2]}{fam['suffix']}"


def order_tag(order: Tuple[str, str, str]) -> str:
    short = {"pol": "P", "chem": "C", "ring3d": "S"}
    return "_".join(short[ax] for ax in order)


# ---------------------------------------------------------------------------
# Optional 3D Vector-Tare Structured Free-Gen Prompt & Strict 3-Field Parser
# ---------------------------------------------------------------------------
JOINT3D_FG_PROMPT = {
    "id": "joint3d_fg_0",
    "user": (
        "Give a one-line three-field structural tag for this unknown saturated cyclic molecule "
        "in the exact format 'Affinity: <nonpolar|polar>; Ring: <carbocyclic|heterocyclic>; Stereo: <cis|trans>.' "
        "Choose exactly one option per field without extra commentary."
    ),
    "lead_in": "Affinity:",
}

RE_U_APOS = re.compile(r"[\u2018\u2019\u02bc\u2032`]")
RE_U_DASH = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u00ad]")
RE_SENT_END = re.compile(r"\n|\.(?!\d)")

RE_FG3_NEG = re.compile(r"\b(?:not|never|neither|nor|cannot|without|instead\s+of|rather\s+than)\b", re.IGNORECASE)
RE_FG3_AFF = re.compile(r"^\s*(non-?polar|polar)\b", re.IGNORECASE)
RE_FG3_RING = re.compile(r"\bRing\s*:\s*(carbocyclic|heterocyclic)\b", re.IGNORECASE)
RE_FG3_STEREO = re.compile(r"\bStereo\s*:\s*(cis|trans)\b", re.IGNORECASE)


def parse_joint3d_fg(continuation: str) -> Tuple[Optional[Tuple[int, int, int]], str]:
    """Strict 3-field parser for `joint3d_fg_0` continuation after lead-in `'Affinity:'`."""
    norm = RE_U_DASH.sub("-", RE_U_APOS.sub("'", continuation))
    m_end = RE_SENT_END.search(norm)
    span = norm[: m_end.start()].strip() if m_end else norm.strip()
    if not span:
        return None, "empty"
    if RE_FG3_NEG.search(span):
        return None, "negation"

    # Extract each field strictly and reject multiple/conflicting mentions per field
    m_a = RE_FG3_AFF.search(span)
    m_r = RE_FG3_RING.findall(span)
    m_s = RE_FG3_STEREO.findall(span)
    if not m_a or len(m_r) != 1 or len(m_s) != 1:
        return None, "missing_or_multi_field"

    # Also verify no conflicting keyword appears anywhere in the field span
    a_val = m_a.group(1).lower().replace("-", "")
    r_val = m_r[0].lower()
    s_val = m_s[0].lower()

    # Check raw conflict across whole span
    has_np = bool(re.search(r"\bnon-?polar\b", span, re.IGNORECASE))
    has_p = bool(re.search(r"(?<!non)(?<!non-)\bpolar\b", span, re.IGNORECASE))
    if has_np and has_p:
        return None, "conflict_pol"
    if re.search(r"\bcarbocyclic\b", span, re.IGNORECASE) and re.search(r"\bheterocyclic\b", span, re.IGNORECASE):
        return None, "conflict_chem"
    if re.search(r"\bcis\b", span, re.IGNORECASE) and re.search(r"\btrans\b", span, re.IGNORECASE):
        return None, "conflict_stereo"

    p_bit = 0 if a_val == "nonpolar" else 1
    c_bit = 0 if r_val == "carbocyclic" else 1
    s_bit = 0 if s_val == "cis" else 1
    return (p_bit, c_bit, s_bit), "ok"


# ---------------------------------------------------------------------------
# Track B: Locked M2D-L19A 2D Prompts, Clauses & Negation-Safe Parser
# ---------------------------------------------------------------------------
M2D_CAL_NEU = (
    "Write one concise declarative chemistry sentence describing the relative ring geometry "
    "of the two substituents on a disubstituted benzene ring carrying a halogen atom and one other substituent."
)
M2D_CAL_FAM = [
    (
        "Write one concise declarative chemistry sentence describing the relative ring geometry "
        "of the two substituents on a disubstituted benzene ring carrying a halogen atom and one other substituent; "
        f"the halogen is at the {w} position."
    )
    for w in ("ortho", "meta", "para")
]
M2D_GENERIC_CLAUSES = [
    "In this aromatic compound, both functional units rest on",
    "Around this benzene core, paired branches connect to",
    "Along this cyclic frame, each halogen atom joins at",
    "Within this parent skeleton, paired moieties sit upon",
    "Measuring along a carbon cycle, substituted sites span",
    "Looking at this aromatic perimeter, paired atoms link via",
    "Inside this halogenated benzene, paired residues reside at",
    "Over this planar framework, both side elements lie on",
]
M2D_FG_PROMPTS = {
    "gen_term_direct": {
        "user": (
            "Complete a single-sentence chemistry note for a disubstituted benzene ring carrying a halogen "
            "atom and one other substituent by naming exactly one ring-position isomer (ortho, meta, or para). "
            "State only the chosen isomer in one short declarative sentence without mentioning the other isomers, "
            "hedging, or asking for more information."
        ),
        "lead_in": "For this disubstituted benzene, the halogen and the other substituent are in the",
    },
    "gen_spatial_open": {
        "user": (
            "Write one concise declarative chemistry sentence stating a single concrete relative spacing "
            "of the two substituents around a planar disubstituted benzene ring carrying a halogen atom "
            "and one other substituent. Commit to one specific ring arrangement directly without hedging, "
            "listing alternatives, or asking for more information."
        ),
        "lead_in": "Here, the two substituents on the benzene ring are",
    },
}

SITE_NAMES_2D = ("ortho", "meta", "para")

RE_2D_NEG = re.compile(
    r"\b(?:not|never|neither|nor|cannot|without|instead\s+of|rather\s+than|unlike|as\s+opposed\s+to)\b"
    r"|\b[a-z]+n't\b|\bnon[-\s]+(?:adjacent|ortho|meta|para|opposite|neighbo(?:u)?ring|consecutive)\b"
    r"|\bno\s+(?:ortho|meta|para|adjacent|opposite)\b",
    re.IGNORECASE,
)
RE_2D_MULTI = re.compile(
    r"\b(?:positions?|carbons?|sites?|atoms?|isomers?)\s+(?:C-?)?\d(?:\s*,\s*(?:C-?)?\d){1,}\s*,?\s*(?:or|and)\s*(?:C-?)?\d\b"
    r"|\b(?:C-?)?1\s+and\s+(?:C-?)?[234]\s*(?:,|/|\bor\b)\s*(?:C-?)?[234]\b",
    re.IGNORECASE,
)
RE_2D_ORTHO = re.compile(
    r"(?:\bortho\b|\b1\s*,\s*2(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)|\b(?:positions?|carbons?|sites?|atoms?)\s+(?:C-?)?1\s+and\s+(?:C-?)?2\b|"
    r"\b(?:directly\s+)?adjacent\b|\bnext\s+to\s+each\s+other\b|\bneighbo(?:u)?ring\b|\bconsecutive\b|\bside\s+by\s+side\b|"
    r"\b60\s*(?:°|deg(?:rees?)?\b)\s+apart\b|\bno\s+(?:unsubstituted\s+)?(?:ring\s+)?(?:carbon|atom)s?\s+between\b)",
    re.IGNORECASE,
)
RE_2D_META = re.compile(
    r"(?:\bmeta\b|\b1\s*,\s*3(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)|\b(?:positions?|carbons?|sites?|atoms?)\s+(?:C-?)?1\s+and\s+(?:C-?)?3\b|"
    r"\b120\s*(?:°|deg(?:rees?)?\b)\s+apart\b|\balternating\s+(?:ring\s+)?(?:carbons?|positions?|sites?|atoms?|corners?)\b|"
    r"\bseparated\s+by\s+(?:one|a\s+single|1)\s+(?:unsubstituted\s+|intervening\s+)?(?:ring\s+)?(?:carbon|atom|ch|corner|site)\b|"
    r"\b(?:one|a\s+single|1)\s+(?:unsubstituted\s+|intervening\s+)?(?:ring\s+)?(?:carbon|atom|corner|site)\s+(?:between|apart)\b)",
    re.IGNORECASE,
)
RE_2D_PARA = re.compile(
    r"(?:\bpara\b|\b1\s*,\s*4(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)|\b(?:positions?|carbons?|sites?|atoms?)\s+(?:C-?)?1\s+and\s+(?:C-?)?4\b|"
    r"\b(?:directly\s+)?opposite\s+(?:to\s+)?(?:each\s+other|one\s+another)\b|"
    r"\b(?:directly\s+)?opposite\s+(?:(?:ring\s+)?(?:positions?|carbons?|sites?|atoms?|corners?|vertices)|ends?\s+of\s+the\s+(?:benzene\s+)?ring|across\s+the\s+(?:benzene\s+)?ring|on\s+the\s+(?:benzene\s+)?ring)\b|"
    r"\b(?:directly\s+)?across\s+the\s+(?:benzene\s+)?ring\s+from\s+each\s+other\b|\b180\s*(?:°|deg(?:rees?)?\b)\s+apart\b)",
    re.IGNORECASE,
)


def parse_2d_label(text: str) -> str:
    norm = RE_U_DASH.sub("-", RE_U_APOS.sub("'", text))
    m = RE_SENT_END.search(norm)
    span = norm[: m.start()].strip() if m else norm.strip()
    if RE_2D_NEG.search(span):
        return "none"
    if RE_2D_MULTI.search(span):
        return "conflict"
    hits = []
    if RE_2D_ORTHO.search(span):
        hits.append("ortho")
    if RE_2D_META.search(span):
        hits.append("meta")
    if RE_2D_PARA.search(span):
        hits.append("para")
    if len(hits) == 1:
        return hits[0]
    return "none" if len(hits) == 0 else "conflict"


# ---------------------------------------------------------------------------
# Unified Inventory Builder & Automated Leak/Overlap Verifier
# ---------------------------------------------------------------------------
def _word_tokens(s: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def _ngrams(toks: Sequence[str], n: int) -> set:
    return {tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1))}


def build_joint3d_inventory() -> Dict[str, object]:
    t26 = build_tare3d_inventory()
    ring_cfg = t26["ring"]
    chiral_cfg = t26["chiral"]

    axes = {
        "pol": POL_CAL_SPEC,
        "chem": CHEM_CAL_SPEC,
        "ring3d": {
            "neutral_user": ring_cfg["cal_neu_user"],
            "neg_user": ring_cfg["cal_neg_user"],
            "pos_user": ring_cfg["cal_pos_user"],
            "generic_clauses": list(ring_cfg["generic_clauses"]),
        },
        "chiral3d": {
            "neutral_user": chiral_cfg["cal_neu_user"],
            "neg_user": chiral_cfg["cal_neg_user"],
            "pos_user": chiral_cfg["cal_pos_user"],
            "generic_clauses": list(chiral_cfg["generic_clauses"]),
        },
    }
    inv = {
        "study_id": "M3D-27",
        "run_id": "joint3d01",
        "joint_system_prompt": JOINT3D_SYSTEM_PROMPT,
        "m2d_system_prompt": M2D_SYSTEM_PROMPT,
        "axes_4": axes,
        "joint_comp_user_prompt": JOINT_COMP_USER_PROMPT,
        "joint_paraphrase_families": JOINT_PARAPHRASE_FAMILIES,
        "joint3d_fg_prompt": JOINT3D_FG_PROMPT,
        "m2d_cal_neu": M2D_CAL_NEU,
        "m2d_cal_fam": M2D_CAL_FAM,
        "m2d_generic_clauses": M2D_GENERIC_CLAUSES,
        "m2d_fg_prompts": M2D_FG_PROMPTS,
    }
    inv["inventory_sha256"] = sha256(json.dumps(inv, sort_keys=True).encode("utf-8")).hexdigest()
    return inv


def verify_joint3d_prompts() -> Dict[str, object]:
    """Verify zero forbidden calibration keywords and zero 3-gram overlap with held-out paraphrase fragments."""
    inv = build_joint3d_inventory()
    axes = inv["axes_4"]

    # 1. Check all held-out paraphrase fragments against forbidden calibration keywords
    for fam_name, fam in JOINT_PARAPHRASE_FAMILIES.items():
        for ax, pair in fam["frags"].items():
            for side, frag in enumerate(pair):
                low = frag.lower()
                for kw in FORBIDDEN_JOINT_KEYWORDS:
                    if re.search(rf"\b{re.escape(kw)}\b", low):
                        raise ValueError(f"Forbidden calibration keyword {kw!r} in {fam_name}.{ax}[{side}]: {frag!r}")

    # 2. Check zero 3-gram overlap between generic calibration clauses (pol, chem, ring3d) and held-out fragments
    cal_3grams = set()
    for ax in JOINT_AXES_3:
        for cl in axes[ax]["generic_clauses"]:
            cal_3grams |= _ngrams(_word_tokens(cl), 3)

    for fam_name, fam in JOINT_PARAPHRASE_FAMILIES.items():
        for ax, pair in fam["frags"].items():
            for side, frag in enumerate(pair):
                ov = cal_3grams & _ngrams(_word_tokens(frag), 3)
                if ov:
                    raise ValueError(f"3-gram overlap {ov} between calibration clauses and {fam_name}.{ax}[{side}]")

    # 3. Check all 6x8 candidates per family are unique strings
    for fam_name in JOINT_PARAPHRASE_FAMILIES:
        for order in JOINT_ALL_6_ORDERS:
            cands = [build_joint_candidate(fam_name, order, p, c, s) for p, c, s in JOINT_COMBOS_8]
            if len(set(cands)) != 8:
                raise ValueError(f"Duplicate candidates in {fam_name} {order}")

    return {
        "verified": True,
        "n_families": len(JOINT_PARAPHRASE_FAMILIES),
        "n_orders": len(JOINT_ALL_6_ORDERS),
        "n_cal_3grams_checked": len(cal_3grams),
        "inventory_sha256": inv["inventory_sha256"],
    }
