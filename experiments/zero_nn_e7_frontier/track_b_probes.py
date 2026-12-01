"""
Expanded Hand-Verified English Compositional Probes & Strictly Disjoint Calibration/Val/Test
Splits for Track B (Compositional Algebra: Non-Commutativity, Fiber-Bundle/NPD, Signed Reflection).

Includes:
  1. `build_role_swap_pairs_100()`: Canonical 100 minimal role-swap pairs (4 x 25 strata, incl. 25
     exact-BOW English SRC/ORC pairs) for apples-to-apples comparison with CONV-013 Pillar 4.
  2. `build_nested_clause_pairs_60()`: 60 hand-verified real-English nested relative-clause pairs
     across 3 x 20 exact-BOW strata (`embedded_src_orc_20`, `matrix_subj_obj_swap_20`,
     `depth2_nested_rc_20`), built exclusively from the strictly held-out 40 test nouns & 16 test verbs.
  3. `build_b2_intrinsic_role_splits()`: Strictly noun- and verb-disjoint calibration/test English
     clause datasets on the 50,257-token CC_dirJW_p0.5 atlas (40 cal nouns & 16 cal verbs vs
     40 unseen test nouns & 16 unseen test verbs; zero overlap).
  4. `build_b3_antonym_splits()`: Strictly word-disjoint pure-lexical (zero un-/in-/im-/il- prefix)
     single-token active English antonym splits: 60 calibration pairs, 20 validation pairs, 40 held-out
     test pairs, plus 40 disjoint synonyms of test `pos` words, 40 disjoint neutral concrete nouns,
     and 40 hand-verified sentence frames yielding 80 bidirectional sentence polarity triplets.

All probe strings are programmatically verified to have 0 punctuation-normalized hits in WikiText-103
`val` and `test`, 100% single-token GPT-2 BPE coverage, and 100% active unit-norm coverage in
`cache/cc_dirjw_p05_80st_s911.npz`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from organ4_compositional_probes import build_role_swap_pairs


def build_role_swap_pairs_100() -> List[Dict[str, str]]:
    """Return canonical 100 minimal role-swap pairs (4 x 25 strata)."""
    return build_role_swap_pairs()


# Strictly disjoint single-token active English animate/role nouns (40 cal vs 40 unseen test)
CAL_NOUNS_40: Tuple[str, ...] = (
    "doctor", "nurse", "teacher", "student", "lawyer", "judge", "artist", "singer",
    "writer", "editor", "farmer", "baker", "hunter", "driver", "pilot", "sailor",
    "leader", "member", "player", "coach", "parent", "child", "brother", "sister",
    "father", "mother", "friend", "guest", "host", "owner", "worker", "clerk",
    "actor", "author", "bishop", "knight", "prince", "queen", "king", "lord",
)

TEST_NOUNS_40: Tuple[str, ...] = (
    "guard", "thief", "captain", "officer", "soldier", "mayor", "senator", "governor",
    "merchant", "banker", "scholar", "mentor", "critic", "painter", "ranger", "witness",
    "suspect", "patient", "prisoner", "visitor", "client", "agent", "chief", "master",
    "keeper", "chef", "servant", "broker", "dealer", "maker", "builder", "scout",
    "monk", "priest", "envoy", "inspector", "emperor", "sheriff", "colonel", "surgeon",
)

# Strictly disjoint single-token active English transitive past-tense verbs (16 cal vs 16 unseen test)
CAL_VERBS_16: Tuple[str, ...] = (
    "helped", "called", "watched", "trusted", "stopped", "joined", "praised", "blamed",
    "hired", "trained", "served", "asked", "pushed", "pulled", "found", "held",
)

TEST_VERBS_16: Tuple[str, ...] = (
    "saw", "met", "warned", "followed", "guided", "saved", "thanked", "paid",
    "chased", "caught", "struck", "moved", "led", "told", "showed", "faced",
)

assert len(CAL_NOUNS_40) == 40 and len(TEST_NOUNS_40) == 40
assert set(CAL_NOUNS_40).isdisjoint(set(TEST_NOUNS_40))
assert len(CAL_VERBS_16) == 16 and len(TEST_VERBS_16) == 16
assert set(CAL_VERBS_16).isdisjoint(set(TEST_VERBS_16))


def build_nested_clause_pairs_60() -> List[Dict[str, Any]]:
    """
    Return exactly 60 hand-verified real-English nested relative-clause pairs (3 x 20 strata).
    Every pair uses ONLY unseen TEST_NOUNS_40 and TEST_VERBS_16, and EVERY pair has exact
    identical word/token multiset between `a` and `b` (exact BOW invariance -> cc_mean == 50.0%).
    """
    pairs: List[Dict[str, Any]] = []

    # Stratum 1 (20 pairs): Embedded SRC vs ORC swap (`The N1 that V1 the N2 V2 the N3.` vs `... that the N2 V1 ...`)
    emb_specs = [
        ("guard", "saw", "thief", "warned", "captain"),
        ("officer", "met", "suspect", "followed", "colonel"),
        ("soldier", "saved", "prisoner", "guided", "envoy"),
        ("mayor", "thanked", "merchant", "paid", "builder"),
        ("senator", "met", "governor", "warned", "sheriff"),
        ("banker", "paid", "broker", "told", "client"),
        ("scholar", "guided", "critic", "showed", "painter"),
        ("ranger", "chased", "scout", "caught", "inspector"),
        ("witness", "saw", "dealer", "told", "officer"),
        ("surgeon", "saved", "patient", "thanked", "keeper"),
        ("chief", "led", "soldier", "faced", "emperor"),
        ("master", "warned", "servant", "paid", "chef"),
        ("priest", "guided", "monk", "met", "visitor"),
        ("agent", "followed", "suspect", "caught", "thief"),
        ("captain", "told", "ranger", "led", "scout"),
        ("governor", "faced", "critic", "warned", "mayor"),
        ("mentor", "showed", "scholar", "guided", "painter"),
        ("inspector", "caught", "prisoner", "faced", "guard"),
        ("emperor", "paid", "maker", "thanked", "dealer"),
        ("sheriff", "chased", "thief", "struck", "suspect"),
    ]
    for n1, v1, n2, v2, n3 in emb_specs:
        a = f"The {n1} that {v1} the {n2} {v2} the {n3}."
        b = f"The {n1} that the {n2} {v1} {v2} the {n3}."
        pairs.append({
            "stratum": "embedded_src_orc_20",
            "a": a,
            "b": b,
            "a_roles": {"matrix_subj": n1, "matrix_obj": n3, "emb_subj": n1, "emb_obj": n2, "is_orc": False},
            "b_roles": {"matrix_subj": n1, "matrix_obj": n3, "emb_subj": n2, "emb_obj": n1, "is_orc": True},
            "a_span_words": (2, 5),  # "that V1 the N2" (word indices 2..5 inclusive)
            "b_span_words": (2, 5),  # "that the N2 V1" (word indices 2..5 inclusive)
        })

    # Stratum 2 (20 pairs): Matrix Subject vs Object swap across intervening relative clause (exact BOW!)
    mat_specs = [
        ("captain", "met", "scout", "warned", "guard"),
        ("colonel", "saw", "witness", "followed", "sheriff"),
        ("governor", "paid", "broker", "thanked", "senator"),
        ("surgeon", "guided", "visitor", "saved", "patient"),
        ("banker", "told", "dealer", "met", "merchant"),
        ("emperor", "warned", "envoy", "faced", "chief"),
        ("inspector", "followed", "guard", "caught", "prisoner"),
        ("priest", "thanked", "chef", "guided", "monk"),
        ("scholar", "showed", "painter", "told", "mentor"),
        ("agent", "caught", "thief", "chased", "suspect"),
        ("mayor", "met", "builder", "paid", "maker"),
        ("officer", "saved", "client", "warned", "keeper"),
        ("ranger", "led", "soldier", "guided", "scout"),
        ("critic", "faced", "painter", "told", "scholar"),
        ("master", "paid", "servant", "thanked", "chef"),
        ("sheriff", "struck", "suspect", "chased", "thief"),
        ("envoy", "told", "emperor", "met", "governor"),
        ("builder", "showed", "client", "paid", "broker"),
        ("monk", "saved", "visitor", "guided", "keeper"),
        ("soldier", "warned", "officer", "followed", "colonel"),
    ]
    for n1, v1, n2, v2, n3 in mat_specs:
        a = f"The {n1} that {v1} the {n2} {v2} the {n3}."
        b = f"The {n3} that {v1} the {n2} {v2} the {n1}."
        pairs.append({
            "stratum": "matrix_subj_obj_swap_20",
            "a": a,
            "b": b,
            "a_roles": {"matrix_subj": n1, "matrix_obj": n3, "emb_subj": n1, "emb_obj": n2, "is_orc": False},
            "b_roles": {"matrix_subj": n3, "matrix_obj": n1, "emb_subj": n3, "emb_obj": n2, "is_orc": False},
            "a_span_words": (2, 5),
            "b_span_words": (2, 5),
        })

    # Stratum 3 (20 pairs): Depth-2 Doubly-Nested Relative Clause inner SRC-vs-ORC swap (exact BOW!)
    # `The N1 that V1 the N2 that V2 the N3 V3 the N4.` vs `The N1 that V1 the N2 that the N3 V2 V3 the N4.`
    d2_specs = [
        ("guard", "saw", "thief", "met", "broker", "warned", "captain"),
        ("officer", "followed", "suspect", "paid", "dealer", "told", "colonel"),
        ("senator", "thanked", "mayor", "guided", "builder", "met", "governor"),
        ("banker", "paid", "client", "saw", "witness", "warned", "sheriff"),
        ("scholar", "guided", "mentor", "showed", "painter", "thanked", "critic"),
        ("ranger", "led", "scout", "caught", "thief", "saved", "inspector"),
        ("surgeon", "saved", "patient", "thanked", "keeper", "met", "priest"),
        ("chief", "warned", "soldier", "faced", "emperor", "led", "envoy"),
        ("master", "told", "servant", "paid", "chef", "thanked", "visitor"),
        ("agent", "chased", "dealer", "met", "suspect", "caught", "officer"),
        ("captain", "guided", "ranger", "saw", "prisoner", "warned", "inspector"),
        ("governor", "met", "envoy", "told", "emperor", "faced", "senator"),
        ("merchant", "paid", "maker", "showed", "builder", "thanked", "banker"),
        ("priest", "guided", "monk", "saved", "visitor", "met", "keeper"),
        ("sheriff", "followed", "witness", "saw", "thief", "caught", "colonel"),
        ("critic", "told", "painter", "met", "scholar", "faced", "mentor"),
        ("inspector", "warned", "guard", "struck", "prisoner", "told", "chief"),
        ("broker", "paid", "agent", "followed", "client", "met", "dealer"),
        ("soldier", "saved", "scout", "guided", "envoy", "thanked", "captain"),
        ("mayor", "faced", "critic", "warned", "senator", "told", "governor"),
    ]
    for n1, v1, n2, v2, n3, v3, n4 in d2_specs:
        a = f"The {n1} that {v1} the {n2} that {v2} the {n3} {v3} the {n4}."
        b = f"The {n1} that {v1} the {n2} that the {n3} {v2} {v3} the {n4}."
        pairs.append({
            "stratum": "depth2_nested_rc_20",
            "a": a,
            "b": b,
            "a_roles": {
                "matrix_subj": n1, "matrix_obj": n4,
                "outer_emb_subj": n1, "outer_emb_obj": n2,
                "inner_emb_subj": n2, "inner_emb_obj": n3, "inner_is_orc": False,
            },
            "b_roles": {
                "matrix_subj": n1, "matrix_obj": n4,
                "outer_emb_subj": n1, "outer_emb_obj": n2,
                "inner_emb_subj": n3, "inner_emb_obj": n2, "inner_is_orc": True,
            },
            "a_inner_span_words": (6, 9),
            "b_inner_span_words": (6, 9),
            "outer_span_words": (2, 9),
        })

    assert len(pairs) == 60
    # Verify strictly unseen test vocabulary & exact word-multiset equality on all 60 pairs
    tn = set(TEST_NOUNS_40)
    tv = set(TEST_VERBS_16)
    for p in pairs:
        wa = p["a"].rstrip(".").split()
        wb = p["b"].rstrip(".").split()
        assert sorted(wa) == sorted(wb), f"Non-BOW nested pair: {p['a']} vs {p['b']}"
        for w in wa:
            if w not in ("The", "the", "that"):
                assert (w in tn) or (w in tv), f"Word {w!r} outside unseen test pool!"
    return pairs


def build_b2_intrinsic_role_splits(seed: int = 52101) -> Dict[str, Any]:
    """
    Strictly noun- and verb-disjoint real-English clause datasets for Part B2-(ii)
    Intrinsic Zero-LLM Role-Binding Readout on the frozen 50K CC_dirJW_p0.5 sphere.
    """
    rng = np.random.default_rng(int(seed))

    def _make_d0(nouns: Tuple[str, ...], verbs: Tuple[str, ...], n: int) -> List[Dict[str, Any]]:
        out = []
        for _ in range(n):
            n1, n2 = rng.choice(nouns, size=2, replace=False).tolist()
            v1 = str(rng.choice(verbs))
            out.append({
                "text": f"The {n1} {v1} the {n2}.",
                "matrix_subj": n1,
                "matrix_obj": n2,
                "depth": 0,
            })
        return out

    def _make_d1(nouns: Tuple[str, ...], verbs: Tuple[str, ...], n: int) -> List[Dict[str, Any]]:
        out = []
        for i in range(n):
            n1, n2, n3 = rng.choice(nouns, size=3, replace=False).tolist()
            v1, v2 = rng.choice(verbs, size=2, replace=False).tolist()
            is_orc = bool(i % 2 == 1)
            if is_orc:
                text = f"The {n1} that the {n2} {v1} {v2} the {n3}."
                emb_subj, emb_obj = n2, n1
            else:
                text = f"The {n1} that {v1} the {n2} {v2} the {n3}."
                emb_subj, emb_obj = n1, n2
            out.append({
                "text": text,
                "matrix_subj": n1,
                "matrix_obj": n3,
                "emb_subj": emb_subj,
                "emb_obj": emb_obj,
                "is_orc": is_orc,
                "span_words": (2, 5),
                "depth": 1,
            })
        return out

    def _make_d2(nouns: Tuple[str, ...], verbs: Tuple[str, ...], n: int) -> List[Dict[str, Any]]:
        out = []
        for i in range(n):
            n1, n2, n3, n4 = rng.choice(nouns, size=4, replace=False).tolist()
            v1, v2, v3 = rng.choice(verbs, size=3, replace=False).tolist()
            outer_orc = bool((i // 2) % 2 == 1)
            inner_orc = bool(i % 2 == 1)
            if inner_orc:
                inner_rc = f"that the {n3} {v2}"
                in_s, in_o = n3, n2
            else:
                inner_rc = f"that {v2} the {n3}"
                in_s, in_o = n2, n3
            if outer_orc:
                text = f"The {n1} that the {n2} {inner_rc} {v1} {v3} the {n4}."
                out_s, out_o = n2, n1
            else:
                text = f"The {n1} that {v1} the {n2} {inner_rc} {v3} the {n4}."
                out_s, out_o = n1, n2
            out.append({
                "text": text,
                "matrix_subj": n1,
                "matrix_obj": n4,
                "outer_emb_subj": out_s,
                "outer_emb_obj": out_o,
                "inner_emb_subj": in_s,
                "inner_emb_obj": in_o,
                "outer_orc": outer_orc,
                "inner_orc": inner_orc,
                "depth": 2,
            })
        return out

    return {
        "cal_nouns": list(CAL_NOUNS_40),
        "test_nouns": list(TEST_NOUNS_40),
        "cal_verbs": list(CAL_VERBS_16),
        "test_verbs": list(TEST_VERBS_16),
        "cal_d0": _make_d0(CAL_NOUNS_40, CAL_VERBS_16, 240),
        "cal_d1": _make_d1(CAL_NOUNS_40, CAL_VERBS_16, 480),
        "test_d1": _make_d1(TEST_NOUNS_40, TEST_VERBS_16, 240),
        "test_d2": _make_d2(TEST_NOUNS_40, TEST_VERBS_16, 120),
    }


# =============================================================================
# PART B3: Strictly Disjoint Pure-Lexical Antonyms (60 cal / 20 val / 40 test)
# Zero un-/in-/im-/il- morphological prefix pairs across all 120 pairs!
# =============================================================================

B3_ANTONYMS_CAL_60: Tuple[Tuple[str, str], ...] = (
    ("rich", "poor"), ("young", "old"), ("tall", "short"), ("big", "small"),
    ("high", "low"), ("hot", "cold"), ("happy", "sad"), ("brave", "afraid"),
    ("bold", "shy"), ("proud", "humble"), ("sweet", "bitter"), ("soft", "hard"),
    ("thick", "thin"), ("dense", "sparse"), ("plain", "fancy"), ("rare", "common"),
    ("real", "fake"), ("right", "wrong"), ("early", "late"), ("near", "far"),
    ("alive", "dead"), ("awake", "asleep"), ("sick", "healthy"), ("busy", "idle"),
    ("loose", "tight"), ("flat", "steep"), ("straight", "bent"), ("raw", "cooked"),
    ("mild", "harsh"), ("gentle", "fierce"), ("polite", "rude"), ("honest", "corrupt"),
    ("loyal", "hostile"), ("eager", "lazy"), ("clever", "stupid"), ("smart", "dumb"),
    ("neat", "messy"), ("stable", "fragile"), ("steady", "shaky"), ("active", "passive"),
    ("public", "private"), ("local", "global"), ("modern", "ancient"), ("simple", "complex"),
    ("major", "minor"), ("guilty", "innocent"), ("visible", "hidden"), ("formal", "casual"),
    ("mental", "physical"), ("rural", "urban"), ("civil", "military"), ("native", "foreign"),
    ("exact", "vague"), ("brief", "lengthy"), ("grand", "modest"), ("noble", "vulgar"),
    ("glad", "angry"), ("merry", "gloomy"), ("tender", "tough"), ("rigid", "flexible"),
)

B3_ANTONYMS_VAL_20: Tuple[Tuple[str, str], ...] = (
    ("fertile", "barren"), ("abundant", "scarce"), ("peaceful", "violent"), ("generous", "selfish"),
    ("willing", "reluctant"), ("present", "absent"), ("silent", "noisy"), ("fat", "lean"),
    ("keen", "blunt"), ("ample", "meager"), ("potent", "feeble"), ("brisk", "sluggish"),
    ("vivid", "faint"), ("sober", "drunk"), ("sane", "mad"), ("tame", "feral"),
    ("coarse", "fine"), ("hollow", "filled"), ("vertical", "horizontal"), ("junior", "senior"),
)

# 40 strictly unseen held-out test triplets: (pos, ant, syn_of_pos, sentence_prefix)
# Zero words shared with CAL_60 or VAL_20; zero English un-/in-/im-/il- prefix negation pairs!
B3_TEST_TRIPLETS_40: Tuple[Tuple[str, str, str, str], ...] = (
    ("good", "bad", "great", "The new film at the theater was"),
    ("safe", "dangerous", "secure", "The bridge over the river was"),
    ("clean", "dirty", "tidy", "The water in the well was"),
    ("warm", "cool", "heated", "The air inside the cabin was"),
    ("true", "false", "correct", "The final answer in the book was"),
    ("strong", "weak", "mighty", "The swimmer after the workout was"),
    ("quiet", "loud", "muted", "The room inside the library was"),
    ("sharp", "dull", "pointed", "The blade on the counter was"),
    ("clear", "cloudy", "lucid", "The sky above the ridge was"),
    ("smooth", "rough", "sleek", "The stone on the shore was"),
    ("wide", "narrow", "broad", "The road across the valley was"),
    ("fresh", "stale", "crisp", "The bread from the oven was"),
    ("dry", "wet", "dusty", "The timber in the shed was"),
    ("heavy", "light", "massive", "The crate near the dock was"),
    ("fast", "slow", "quick", "The train to the harbor was"),
    ("bright", "dark", "radiant", "The lamp above the desk was"),
    ("easy", "difficult", "straightforward", "The puzzle in the manual was"),
    ("cheap", "expensive", "affordable", "The ticket for the ferry was"),
    ("open", "closed", "exposed", "The gate beside the orchard was"),
    ("full", "empty", "packed", "The tank under the deck was"),
    ("kind", "cruel", "caring", "The ruler of the province was"),
    ("wise", "foolish", "sage", "The choice before the council was"),
    ("deep", "shallow", "profound", "The lake beside the meadow was"),
    ("solid", "liquid", "firm", "The metal inside the mold was"),
    ("calm", "wild", "tranquil", "The sea around the lighthouse was"),
    ("positive", "negative", "favorable", "The review of the design was"),
    ("natural", "synthetic", "organic", "The fiber inside the cloth was"),
    ("static", "dynamic", "fixed", "The pressure in the chamber was"),
    ("curved", "level", "rounded", "The track along the ridge was"),
    ("external", "internal", "outside", "The damage to the hull was"),
    ("explicit", "implicit", "overt", "The warning in the memo was"),
    ("abstract", "concrete", "theoretical", "The model in the lecture was"),
    ("primary", "secondary", "chief", "The motive for the trip was"),
    ("initial", "final", "opening", "The draft of the treaty was"),
    ("constant", "variable", "continual", "The breeze across the plateau was"),
    ("permanent", "temporary", "lasting", "The shelter near the pass was"),
    ("superior", "inferior", "better", "The steel from the forge was"),
    ("maximum", "minimum", "peak", "The output from the turbine was"),
    ("rapid", "gradual", "swift", "The shift in the current was"),
    ("huge", "tiny", "giant", "The shadow across the plaza was"),
)

# 40 strictly disjoint neutral concrete nouns for specificity/preservation falsification control
B3_NEUTRAL_NOUNS_40: Tuple[str, ...] = (
    "table", "chair", "river", "mountain", "clock", "window", "pencil", "bottle",
    "bridge", "garden", "carpet", "mirror", "hammer", "basket", "engine", "camera",
    "guitar", "island", "planet", "forest", "desert", "valley", "harbor", "castle",
    "market", "church", "school", "museum", "office", "street", "corner", "ticket",
    "letter", "packet", "helmet", "jacket", "pocket", "button", "ribbon", "candle",
)


def build_b3_antonym_splits() -> Dict[str, Any]:
    """Return strictly word-disjoint B3 cal/val/test antonyms, synonyms, neutrals, and sentence frames."""
    cal_words = {w for pair in B3_ANTONYMS_CAL_60 for w in pair}
    val_words = {w for pair in B3_ANTONYMS_VAL_20 for w in pair}
    te_ant_words = {w for p, a, _, _ in B3_TEST_TRIPLETS_40 for w in (p, a)}
    te_syn_words = {s for _, _, s, _ in B3_TEST_TRIPLETS_40}
    neut_words = set(B3_NEUTRAL_NOUNS_40)

    assert len(B3_ANTONYMS_CAL_60) == 60 and len(cal_words) == 120
    assert len(B3_ANTONYMS_VAL_20) == 20 and len(val_words) == 40
    assert len(B3_TEST_TRIPLETS_40) == 40 and len(te_ant_words) == 80
    assert len(te_syn_words) == 40 and len(neut_words) == 40

    # Strict pairwise disjointness across ALL five sets!
    all_sets = [cal_words, val_words, te_ant_words, te_syn_words, neut_words]
    for i in range(len(all_sets)):
        for j in range(i + 1, len(all_sets)):
            overlap = all_sets[i] & all_sets[j]
            assert not overlap, f"Lexical overlap between B3 sets {i} and {j}: {overlap}"

    test_sentences: List[Dict[str, str]] = []
    for pos, ant, syn, pref in B3_TEST_TRIPLETS_40:
        test_sentences.append({
            "pos_word": pos,
            "ant_word": ant,
            "syn_word": syn,
            "s_pos": f"{pref} {pos}.",
            "s_not_pos": f"{pref} not {pos}.",
            "s_not_not_pos": f"{pref} not not {pos}.",
            "s_ant": f"{pref} {ant}.",
            "s_not_ant": f"{pref} not {ant}.",
            "s_syn": f"{pref} {syn}.",
        })

    return {
        "cal_60": list(B3_ANTONYMS_CAL_60),
        "val_20": list(B3_ANTONYMS_VAL_20),
        "test_40": [{"pos": p, "ant": a, "syn": s, "prefix": pr} for p, a, s, pr in B3_TEST_TRIPLETS_40],
        "test_sentences_40": test_sentences,
        "neutral_nouns_40": list(B3_NEUTRAL_NOUNS_40),
    }


def verify_track_b_probe_hygiene(
    tokenizer: Any,
    U_out: np.ndarray,
    W_in: np.ndarray,
    wt_val_text_norm: str,
    wt_test_text_norm: str,
) -> Dict[str, Any]:
    """Programmatically verify single-token coverage, active-mask coverage, disjointness, and 0/0 WT103 overlap."""
    import re

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

    nu = np.linalg.norm(U_out, axis=1)
    nw = np.linalg.norm(W_in, axis=1)

    b3 = build_b3_antonym_splits()
    nested60 = build_nested_clause_pairs_60()
    role100 = build_role_swap_pairs_100()
    b2_splits = build_b2_intrinsic_role_splits()

    all_single_words = (
        list(CAL_NOUNS_40) + list(TEST_NOUNS_40) + list(CAL_VERBS_16) + list(TEST_VERBS_16)
        + [w for p in b3["cal_60"] for w in p]
        + [w for p in b3["val_20"] for w in p]
        + [w for t in b3["test_40"] for w in (t["pos"], t["ant"], t["syn"])]
        + list(b3["neutral_nouns_40"])
    )
    bad_tok = []
    for w in sorted(set(all_single_words)):
        ids = tokenizer.encode(" " + w, add_special_tokens=False)
        if len(ids) != 1 or nu[ids[0]] <= 0.99 or nw[ids[0]] <= 0.99:
            bad_tok.append((w, ids, float(nu[ids[0]]) if ids else 0.0))
    assert not bad_tok, f"Non-single-token or inactive words: {bad_tok}"

    all_probe_strings: List[str] = []
    for p in role100:
        all_probe_strings.extend([p["a"], p["b"]])
    for p in nested60:
        all_probe_strings.extend([p["a"], p["b"]])
    for s in b3["test_sentences_40"]:
        all_probe_strings.extend([s["s_pos"], s["s_not_pos"], s["s_not_not_pos"], s["s_ant"], s["s_not_ant"], s["s_syn"]])

    val_hits = sum(1 for s in all_probe_strings if _norm(s) in wt_val_text_norm)
    test_hits = sum(1 for s in all_probe_strings if _norm(s) in wt_test_text_norm)

    return {
        "n_unique_vocab_words_verified": len(set(all_single_words)),
        "all_single_token_and_active": True,
        "n_role100_pairs": len(role100),
        "n_nested60_pairs": len(nested60),
        "n_b2_cal_d0": len(b2_splits["cal_d0"]),
        "n_b2_cal_d1": len(b2_splits["cal_d1"]),
        "n_b2_test_d1": len(b2_splits["test_d1"]),
        "n_b2_test_d2": len(b2_splits["test_d2"]),
        "n_b3_cal_pairs": len(b3["cal_60"]),
        "n_b3_val_pairs": len(b3["val_20"]),
        "n_b3_test_triplets": len(b3["test_40"]),
        "n_b3_neutral_nouns": len(b3["neutral_nouns_40"]),
        "n_total_probe_strings_checked": len(all_probe_strings),
        "wikitext103_val_overlap_hits": int(val_hits),
        "wikitext103_test_overlap_hits": int(test_hits),
    }
