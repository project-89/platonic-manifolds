"""Hardened, negation-safe, conflict-rejecting deterministic parsers for M3D-25 (speak3d01).

Locked in Commit 1a BEFORE running any Instruct oracle screen or scanning any molecules.

Mutually exclusive verdicts:
  - "negative": cis / same-side (ring) or S / counterclockwise (chiral)
  - "positive": trans / opposite-side (ring) or R / clockwise (chiral)
  - "none":     no valid unambiguous cue (or bare lexical cue when require_geometric=True)
  - "conflict": opposing cues, alternative hedging, or full-turn contradiction veto

Design invariants:
  1. Parse generated text together with the fixed assistant lead-in as grammatical context.
     NEVER parse user prompt text.
  2. Primary scope is `first_sentence` with a mandatory `full_turn` contradiction veto:
     if the full assistant turn introduces an opposing class or hedging conflict, the
     verdict is upgraded to "conflict".
  3. Ring geometric evidence requires explicit stereochemical side/face/normal-direction
     context. Bare positional numbers (1,2/1,3/1,4), angles (60/120/180 deg), and bare
     axial/equatorial terms never count as cis/trans evidence.
  4. Chiral matching ALWAYS masks out counterclockwise/counter-clockwise/anticlockwise
     BEFORE matching clockwise, requires contextual uppercase R/S for lexical labels,
     and rejects optical rotation signs (+)/(-)/dextrorotatory/levorotatory.
  5. Open-prompt semantic credit (`require_geometric=True`) requires a geometric cue;
     bare lexical cis/trans or (R)/(S) is tracked separately in `lexical_label`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ParseResult:
    label: str                  # "negative" | "positive" | "none" | "conflict"
    first_sentence_label: str   # verdict before full-turn veto
    full_turn_label: str        # raw verdict on full turn
    lexical_label: str          # verdict allowing bare lexical cues (secondary endpoint)
    is_geometric: bool          # True iff primary first_sentence matched geometric cue(s)
    full_turn_conflict: bool    # True iff full-turn contradiction veto triggered or conflict
    incomplete_truncation: bool # True iff generated text did not end with sentence punctuation
    matched_neg_geo: Tuple[str, ...]
    matched_pos_geo: Tuple[str, ...]
    matched_neg_lex: Tuple[str, ...]
    matched_pos_lex: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        for k in ("matched_neg_geo", "matched_pos_geo", "matched_neg_lex", "matched_pos_lex"):
            d[k] = list(d[k])
        return d


# ---------------------------------------------------------------------------
# Sentence splitting & negation / hedging detection
# ---------------------------------------------------------------------------
_SENT_END_RE = re.compile(r"(?:\r?\n)|(?:(?<!\d)\.(?!\d))|[!?]")
_TERMINAL_PUNCT_RE = re.compile(r"[.!?][\"'\)\]]*\s*$")

# Explicit negation or contrastive qualifiers immediately preceding a cue span.
_NEG_PREFIX_RE = re.compile(
    r"(?:\b(?:not|never|no|neither|nor|without|rather\s+than|instead\s+of|"
    r"as\s+opposed\s+to|unlike|cannot\s+be|can't\s+be|isn't|aren't|doesn't|don't|"
    r"non)\s+(?:in\s+|on\s+|to\s+|toward\s+|towards\s+|the\s+|a\s+|an\s+|its\s+|their\s+|be\s+|being\s+|pointing\s+|facing\s+|lying\s+|positioned\s+|located\s+|oriented\s+|turning\s+|running\s+|moving\s+|rotating\s+){0,4})$",
    re.IGNORECASE,
)

# Multi-alternative hedging / explicit uncertainty expressions
_RING_HEDGE_RE = re.compile(
    r"\b(?:either\s+cis\s+or\s+trans|cis\s+or\s+trans|trans\s+or\s+cis|"
    r"cis/trans|trans/cis|same\s+or\s+opposite|opposite\s+or\s+same|"
    r"cannot\s+be\s+determined|cannot\s+determine|more\s+information\s+is\s+needed|"
    r"depends\s+on|unspecified)\b",
    re.IGNORECASE,
)

_CHIRAL_HEDGE_RE = re.compile(
    r"\b(?:either\s+\(?[RS]\)?\s+or\s+\(?[RS]\)?|\(?R\)?\s+or\s+\(?S\)?|\(?S\)?\s+or\s+\(?R\)?|"
    r"R/S|S/R|clockwise\s+or\s+(?:counter-?clockwise|anti-?clockwise)|"
    r"(?:counter-?clockwise|anti-?clockwise)\s+or\s+clockwise|"
    r"left\s+or\s+right|right\s+or\s+left|"
    r"cannot\s+be\s+determined|cannot\s+determine|more\s+information\s+is\s+needed|"
    r"depends\s+on|unspecified)\b",
    re.IGNORECASE,
)


def extract_first_sentence(lead_in: str, generated: str) -> Tuple[str, str, bool]:
    """Return (first_sentence_with_lead_in, full_turn_with_lead_in, incomplete_truncation)."""
    gen_clean = generated.strip("\r")
    m = _SENT_END_RE.search(gen_clean)
    if m is not None:
        end = m.end() if gen_clean[m.start()] in ".!?" else m.start()
        first_gen = gen_clean[:end].strip()
        incomplete = False
    else:
        first_gen = gen_clean.strip()
        incomplete = not bool(_TERMINAL_PUNCT_RE.search(first_gen))

    joiner = "" if (not lead_in or not first_gen or lead_in.endswith((" ", "\n")) or first_gen.startswith((" ", ".", ",", ";", ":", "!", "?"))) else " "
    first_full = f"{lead_in}{joiner}{first_gen}".strip()

    full_gen = gen_clean.strip()
    joiner_all = "" if (not lead_in or not full_gen or lead_in.endswith((" ", "\n")) or full_gen.startswith((" ", ".", ",", ";", ":", "!", "?"))) else " "
    full_turn = f"{lead_in}{joiner_all}{full_gen}".strip()
    return first_full, full_turn, incomplete


def _find_unnegated_matches(
    text: str,
    patterns: Tuple[Tuple[str, re.Pattern[str]], ...],
    *,
    mask_spans: List[Tuple[int, int]] | None = None,
) -> Tuple[List[str], List[Tuple[int, int]], bool]:
    """Return (matched_names, matched_spans, saw_negated_cue)."""
    names: List[str] = []
    spans: List[Tuple[int, int]] = []
    saw_negated = False
    masked = mask_spans or []

    for name, pat in patterns:
        for m in pat.finditer(text):
            s, e = m.start(), m.end()
            if any(not (e <= ms or s >= me) for ms, me in masked):
                continue
            prefix = text[max(0, s - 64) : s]
            if _NEG_PREFIX_RE.search(prefix):
                saw_negated = True
                continue
            names.append(name)
            spans.append((s, e))
    return names, spans, saw_negated


# ---------------------------------------------------------------------------
# Ring parser patterns (negative = cis / same side, positive = trans / opposite side)
# ---------------------------------------------------------------------------
_RING_NEG_GEO_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("same_side_or_face", re.compile(
        r"\b(?:on|to|toward|towards|facing|pointing\s+(?:to|toward|towards)?|"
        r"project(?:ing|ed)?\s+(?:to|toward|towards|on)?|"
        r"extend(?:ing|ed)?\s+(?:to|toward|towards|on)?|"
        r"orient(?:ed|ing)?\s+(?:to|toward|towards|on)?|"
        r"occupy(?:ing)?|located\s+on|positioned\s+on|lying\s+on|lie\s+on|sit(?:ting|s)?\s+on)\s+"
        r"(?:the\s+)?same\s+(?:side|face)\b",
        re.IGNORECASE,
    )),
    ("same_side_of_ring_plane", re.compile(
        r"\bsame\s+(?:side|face)\s+of\s+the\s+(?:saturated\s+|aliphatic\s+|cyclic\s+|molecular\s+|mean\s+|average\s+|reference\s+){0,3}(?:ring|plane|framework|core|cycle)\b",
        re.IGNORECASE,
    )),
    ("same_direction_rel_ring", re.compile(
        r"\b(?:point(?:ing|s)?|fac(?:e|es|ing)|project(?:ing|s)?|extend(?:ing|s)?|orient(?:ed|s)?|align(?:ed|ing)?)\s+"
        r"(?:(?:in|toward|towards|to)\s+)?(?:the\s+)?same\s+(?:direction|way|side|face)\b",
        re.IGNORECASE,
    )),
    ("both_up_or_both_down", re.compile(
        r"\b(?:both\s+(?:groups?|substituents?|bonds?|atoms?)?\s*(?:are\s+|point(?:ing)?\s+|fac(?:e|ing)\s+|project(?:ing)?\s+|lie\s+|lying\s+)?(?:above|below|up(?:ward)?|down(?:ward)?)\s+(?:the\s+)?(?:ring|plane|mean\s+plane))\b",
        re.IGNORECASE,
    )),
    ("one_side_of_ring_plane", re.compile(
        r"\b(?:on|toward|towards)\s+one\s+(?:side|face)\s+of\s+the\s+(?:saturated\s+|aliphatic\s+|cyclic\s+|molecular\s+|mean\s+|reference\s+){0,3}(?:ring|plane|framework)\b",
        re.IGNORECASE,
    )),
    ("matching_normal_dir", re.compile(
        r"\b(?:matching|parallel|identical)\s+(?:normal\s+)?(?:directions?|signs?|faces?|sides?)\b",
        re.IGNORECASE,
    )),
    ("syn_facial", re.compile(r"\bsyn-?facial\b", re.IGNORECASE)),
)

_RING_POS_GEO_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("opposite_side_or_face", re.compile(
        r"\b(?:on|to|toward|towards|facing|pointing\s+(?:to|toward|towards)?|"
        r"project(?:ing|ed)?\s+(?:to|toward|towards|on)?|"
        r"extend(?:ing|ed)?\s+(?:to|toward|towards|on)?|"
        r"orient(?:ed|ing)?\s+(?:to|toward|towards|on)?|"
        r"occupy(?:ing)?|located\s+on|positioned\s+on|lying\s+on|lie\s+on|sit(?:ting|s)?\s+on)\s+"
        r"(?:the\s+)?(?:two\s+)?oppos(?:ite|ing)\s+(?:sides?|faces?)\b",
        re.IGNORECASE,
    )),
    ("opposite_side_of_ring_plane", re.compile(
        r"\b(?:oppos(?:ite|ing)|different)\s+(?:sides?|faces?)\s+of\s+the\s+(?:saturated\s+|aliphatic\s+|cyclic\s+|molecular\s+|mean\s+|average\s+|reference\s+){0,3}(?:ring|plane|framework|core|cycle)\b",
        re.IGNORECASE,
    )),
    ("opposite_direction_rel_ring", re.compile(
        r"\b(?:point(?:ing|s)?|fac(?:e|es|ing)|project(?:ing|s)?|extend(?:ing|s)?|orient(?:ed|s)?|align(?:ed|ing)?)\s+"
        r"(?:in\s+(?:the\s+)?|toward\s+(?:the\s+)?|towards\s+(?:the\s+)?|to\s+(?:the\s+)?)?(?:two\s+)?oppos(?:ite|ing)\s+(?:directions?|ways?|sides?|faces?)\b",
        re.IGNORECASE,
    )),
    ("one_above_one_below", re.compile(
        r"\b(?:one\s+(?:substituent\s+|group\s+|bond\s+)?(?:points?\s+|lies?\s+|faces?\s+|extends?\s+|is\s+)?(?:above|up(?:ward)?)\s+.*?(?:other|second)\s+.*?(?:below|down(?:ward)?)|"
        r"one\s+(?:substituent\s+|group\s+|bond\s+)?(?:points?\s+|lies?\s+|faces?\s+|extends?\s+|is\s+)?(?:below|down(?:ward)?)\s+.*?(?:other|second)\s+.*?(?:above|up(?:ward)?))\b",
        re.IGNORECASE,
    )),
    ("reversed_normal_dir", re.compile(
        r"\b(?:reversed|antiparallel|opposing|opposite)\s+(?:normal\s+)?(?:directions?|signs?)\b",
        re.IGNORECASE,
    )),
    ("anti_facial", re.compile(r"\banti-?facial\b", re.IGNORECASE)),
)

_RING_NEG_LEX_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("cis_term", re.compile(r"\bcis(?=\b|-(?:isomer|arrangement|configuration|orientation|relationship|geometry|substituted|disubstituted|stereoisomer))", re.IGNORECASE)),
)

_RING_POS_LEX_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("trans_term", re.compile(r"\btrans(?=\b|-(?:isomer|arrangement|configuration|orientation|relationship|geometry|substituted|disubstituted|stereoisomer))", re.IGNORECASE)),
)


def _classify_ring_span(text: str, *, require_geometric: bool) -> Tuple[str, str, bool, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    """Return (primary_label, lexical_label, is_geo, neg_geo, pos_geo, neg_lex, pos_lex)."""
    if _RING_HEDGE_RE.search(text):
        return "conflict", "conflict", False, (), (), (), ()

    neg_geo, _, neg_geo_negated = _find_unnegated_matches(text, _RING_NEG_GEO_PATTERNS)
    pos_geo, _, pos_geo_negated = _find_unnegated_matches(text, _RING_POS_GEO_PATTERNS)
    neg_lex, _, neg_lex_negated = _find_unnegated_matches(text, _RING_NEG_LEX_PATTERNS)
    pos_lex, _, pos_lex_negated = _find_unnegated_matches(text, _RING_POS_LEX_PATTERNS)

    has_neg_geo = bool(neg_geo)
    has_pos_geo = bool(pos_geo)
    has_neg_any = has_neg_geo or bool(neg_lex)
    has_pos_any = has_pos_geo or bool(pos_lex)

    if has_neg_any and has_pos_any:
        return "conflict", "conflict", False, tuple(neg_geo), tuple(pos_geo), tuple(neg_lex), tuple(pos_lex)

    # Lexical verdict (accepts geometric OR lexical)
    if has_neg_any:
        lex_label = "negative"
    elif has_pos_any:
        lex_label = "positive"
    else:
        lex_label = "none"

    # Primary verdict (if require_geometric, bare lexical cis/trans does NOT earn primary semantic credit)
    if require_geometric:
        if has_neg_geo:
            prim_label, is_geo = "negative", True
        elif has_pos_geo:
            prim_label, is_geo = "positive", True
        else:
            prim_label, is_geo = "none", False
    else:
        prim_label = lex_label
        is_geo = has_neg_geo or has_pos_geo

    # If a negated opposing cue was present alongside no positive cue, leave conservative "none"
    _ = (neg_geo_negated, pos_geo_negated, neg_lex_negated, pos_lex_negated)
    return prim_label, lex_label, is_geo, tuple(neg_geo), tuple(pos_geo), tuple(neg_lex), tuple(pos_lex)


def parse_ring_output(lead_in: str, generated: str, *, require_geometric: bool) -> ParseResult:
    """Parse ring free-generation output with primary first_sentence scope + full_turn veto."""
    first_text, full_text, incomplete = extract_first_sentence(lead_in, generated)
    f_prim, f_lex, is_geo, ng, pg, nl, pl = _classify_ring_span(first_text, require_geometric=require_geometric)
    t_prim, t_lex, _, _, _, _, _ = _classify_ring_span(full_text, require_geometric=require_geometric)

    full_conflict = (f_prim == "conflict") or (t_prim == "conflict") or (t_lex == "conflict")
    if f_prim in ("negative", "positive") and t_lex in ("negative", "positive") and t_lex != f_prim:
        full_conflict = True
    if f_lex in ("negative", "positive") and t_lex in ("negative", "positive") and t_lex != f_lex:
        full_conflict = True

    final_label = "conflict" if full_conflict else f_prim
    final_lex = "conflict" if full_conflict else f_lex
    return ParseResult(
        label=final_label,
        first_sentence_label=f_prim,
        full_turn_label=t_prim,
        lexical_label=final_lex,
        is_geometric=(is_geo and final_label in ("negative", "positive")),
        full_turn_conflict=full_conflict,
        incomplete_truncation=incomplete,
        matched_neg_geo=ng,
        matched_pos_geo=pg,
        matched_neg_lex=nl,
        matched_pos_lex=pl,
    )


# ---------------------------------------------------------------------------
# Chiral parser patterns (negative = S / CCW, positive = R / CW)
# CRITICAL: Match counterclockwise / counter-clockwise / anticlockwise BEFORE clockwise!
# ---------------------------------------------------------------------------
_CHIRAL_NEG_GEO_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("counterclockwise", re.compile(r"\bcounter-?clockwise\b", re.IGNORECASE)),
    ("anticlockwise", re.compile(r"\banti-?clockwise\b", re.IGNORECASE)),
    ("left_handed", re.compile(r"\bleft-?handed\b", re.IGNORECASE)),
    ("to_the_left", re.compile(r"\b(?:to|toward|towards)\s+the\s+left\b", re.IGNORECASE)),
    ("sinister", re.compile(r"\bsinister\b", re.IGNORECASE)),
)

_CHIRAL_POS_GEO_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("clockwise", re.compile(r"\bclockwise\b", re.IGNORECASE)),
    ("right_handed", re.compile(r"\bright-?handed\b", re.IGNORECASE)),
    ("to_the_right", re.compile(r"\b(?:to|toward|towards)\s+the\s+right\b", re.IGNORECASE)),
    ("rectus", re.compile(r"\brectus\b", re.IGNORECASE)),
)

# Contextual uppercase R/S ONLY (case-sensitive; rejects optical rotation (+)/(-)/d/l)
_CHIRAL_NEG_LEX_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("paren_S", re.compile(r"\(\s*S\s*\)")),
    ("S_config", re.compile(r"\bS(?:\s+|-)(?:configuration|enantiomer|stereocenter|isomer|stereoisomer|center|descriptor|form)\b")),
    ("config_S", re.compile(r"\b(?:configuration|enantiomer|stereocenter|isomer|descriptor|assigned|has|adopts)\s+(?:is\s+|of\s+|as\s+)?(?:the\s+)?['\"]?S['\"]?(?=\s|[.,;:]|$)")),
)

_CHIRAL_POS_LEX_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("paren_R", re.compile(r"\(\s*R\s*\)")),
    ("R_config", re.compile(r"\bR(?:\s+|-)(?:configuration|enantiomer|stereocenter|isomer|stereoisomer|center|descriptor|form)\b")),
    ("config_R", re.compile(r"\b(?:configuration|enantiomer|stereocenter|isomer|descriptor|assigned|has|adopts)\s+(?:is\s+|of\s+|as\s+)?(?:the\s+)?['\"]?R['\"]?(?=\s|[.,;:]|$)")),
)


def _classify_chiral_span(text: str, *, require_geometric: bool) -> Tuple[str, str, bool, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    """Return (primary_label, lexical_label, is_geo, neg_geo, pos_geo, neg_lex, pos_lex)."""
    if _CHIRAL_HEDGE_RE.search(text):
        return "conflict", "conflict", False, (), (), (), ()

    # Mask ALL counterclockwise / counter-clockwise / anticlockwise spans BEFORE matching clockwise
    ccw_mask_spans = [(m.start(), m.end()) for m in re.finditer(r"\b(?:counter-?clockwise|anti-?clockwise)\b", text, re.IGNORECASE)]

    neg_geo, _, _ = _find_unnegated_matches(text, _CHIRAL_NEG_GEO_PATTERNS)
    pos_geo, _, _ = _find_unnegated_matches(text, _CHIRAL_POS_GEO_PATTERNS, mask_spans=ccw_mask_spans)
    neg_lex, _, _ = _find_unnegated_matches(text, _CHIRAL_NEG_LEX_PATTERNS)
    pos_lex, _, _ = _find_unnegated_matches(text, _CHIRAL_POS_LEX_PATTERNS)

    has_neg_geo = bool(neg_geo)
    has_pos_geo = bool(pos_geo)
    has_neg_any = has_neg_geo or bool(neg_lex)
    has_pos_any = has_pos_geo or bool(pos_lex)

    if has_neg_any and has_pos_any:
        return "conflict", "conflict", False, tuple(neg_geo), tuple(pos_geo), tuple(neg_lex), tuple(pos_lex)

    if has_neg_any:
        lex_label = "negative"
    elif has_pos_any:
        lex_label = "positive"
    else:
        lex_label = "none"

    if require_geometric:
        if has_neg_geo:
            prim_label, is_geo = "negative", True
        elif has_pos_geo:
            prim_label, is_geo = "positive", True
        else:
            prim_label, is_geo = "none", False
    else:
        prim_label = lex_label
        is_geo = has_neg_geo or has_pos_geo

    return prim_label, lex_label, is_geo, tuple(neg_geo), tuple(pos_geo), tuple(neg_lex), tuple(pos_lex)


def parse_chiral_output(lead_in: str, generated: str, *, require_geometric: bool) -> ParseResult:
    """Parse chiral free-generation output with primary first_sentence scope + full_turn veto."""
    first_text, full_text, incomplete = extract_first_sentence(lead_in, generated)
    f_prim, f_lex, is_geo, ng, pg, nl, pl = _classify_chiral_span(first_text, require_geometric=require_geometric)
    t_prim, t_lex, _, _, _, _, _ = _classify_chiral_span(full_text, require_geometric=require_geometric)

    full_conflict = (f_prim == "conflict") or (t_prim == "conflict") or (t_lex == "conflict")
    if f_prim in ("negative", "positive") and t_lex in ("negative", "positive") and t_lex != f_prim:
        full_conflict = True
    if f_lex in ("negative", "positive") and t_lex in ("negative", "positive") and t_lex != f_lex:
        full_conflict = True

    final_label = "conflict" if full_conflict else f_prim
    final_lex = "conflict" if full_conflict else f_lex
    return ParseResult(
        label=final_label,
        first_sentence_label=f_prim,
        full_turn_label=t_prim,
        lexical_label=final_lex,
        is_geometric=(is_geo and final_label in ("negative", "positive")),
        full_turn_conflict=full_conflict,
        incomplete_truncation=incomplete,
        matched_neg_geo=ng,
        matched_pos_geo=pg,
        matched_neg_lex=nl,
        matched_pos_lex=pl,
    )


def parse_domain_output(domain: str, lead_in: str, generated: str, *, require_geometric: bool) -> ParseResult:
    if domain == "ring":
        return parse_ring_output(lead_in, generated, require_geometric=require_geometric)
    if domain == "chiral":
        return parse_chiral_output(lead_in, generated, require_geometric=require_geometric)
    raise ValueError(f"Unknown parser domain: {domain!r}")
