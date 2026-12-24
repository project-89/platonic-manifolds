"""
Tests for ZN-OTHELLO-02A (`zero_nn/othello_u9_engine.py` and
`experiments/zn_othello_benchmark/exp_zn_othello_02a_u9_plug.py`).

  1. Both frozen builds are pinned and any other build is refused.
  2. Every U9 switch does what the header says, shown on the compiled kernel itself:
     GATE_EACH turns the per-word gate ON, SITUATION and ROLE turn their reads OFF, and
     `horizon` bounds the look-ahead. Switches do not leak into each other.
  3. The U8 control is the harness's U8, and U8 and U9 are driven alike.
  4. Renaming the tokens changes nothing; zero interventions change nothing; no scores below 0.
  5. Every lived game belongs to a replica of its own: no game can change the score of another one.
     Roles stay silent until the current game has refreshed them. Capital, motion and gate counts
     are those of the living organism.
  6. Smoke and confirmatory streams are disjoint, test families are passable, the verdict rule
     cannot call a harmful frozen twin a win, and `-IB` == `-IBO` byte for byte.
"""

from __future__ import annotations

import ast
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.zn_othello_benchmark import exp_zn_othello_02a_u9_plug as bench  # noqa: E402
from zero_nn import othello_u9_engine as u9mod  # noqa: E402
from zero_nn.othello_harness import (  # noqa: E402
    DEFAULT_U8_BUILD_ID,
    DEFAULT_U8_ROOT,
    NUM_PLAYABLE,
    BornQMPSHankelEngine,
    LivingU8Config,
    LivingU8OthelloEngine,
    SymbolCipher,
    _load_frozen_u8_module,
    generate_othello_dataset,
)
from zero_nn.othello_u9_engine import (  # noqa: E402
    DEFAULT_U9_BUILD_ID,
    DEFAULT_U9_ROOT,
    U7_CUT_ARBITRATION,
    U7_CUT_GATE_EACH,
    U7_CUT_GATE_OPEN,
    U7_CUT_ROLE,
    U7_CUT_SITUATION,
    BornPlusCoreEngine,
    LivingU9Config,
    LivingU9OthelloEngine,
    MatchedU8Config,
    MatchedU8OthelloEngine,
    load_frozen_u9_module,
)

SOURCES = [
    REPO_ROOT / "zero_nn" / "othello_u9_engine.py",
    REPO_ROOT / "experiments" / "zn_othello_benchmark" / "exp_zn_othello_02a_u9_plug.py",
]


@pytest.fixture(scope="module")
def ds():
    return generate_othello_dataset(n_train=40, n_val=2, n_test=2, seed=4242)


@pytest.fixture(scope="module")
def train(ds):
    return [g.sym_moves for g in ds.train_games]


@pytest.fixture(scope="module")
def u9(train):
    e = LivingU9OthelloEngine(LivingU9Config(max_fit_games=2))
    e.fit_transcripts(train)
    yield e
    e.close()


@pytest.fixture(scope="module")
def u8(train):
    e = MatchedU8OthelloEngine(MatchedU8Config(max_fit_games=2))
    e.fit_transcripts(train)
    yield e
    e.close()


def _role_engine(train):
    e = LivingU9OthelloEngine(LivingU9Config(max_fit_games=1, role_slots=2, look_horizon=0))
    e.fit_transcripts(train)
    e.enter_live_context()
    return e


def _answers(engine, syms):
    engine.reset_game()
    out = []
    for s in syms:
        out.append(engine.predict_next_distribution()[0])
        engine.observe_move(s)
    return np.stack(out)


# --------------------------------------------------------------------------- #
# 1. Pinned builds
# --------------------------------------------------------------------------- #


def test_frozen_builds_are_pinned_and_fail_closed(monkeypatch) -> None:
    assert DEFAULT_U9_BUILD_ID == "c3cea33a1b8fcf2bcdff1f74417553c66dc56582d98f4bfa753e79e5be9a35b4"
    assert DEFAULT_U8_BUILD_ID == "c241008feff51e37a46a493592d1f425e8a7807290ab010a5528706171009334"
    assert load_frozen_u9_module()[2] == DEFAULT_U9_BUILD_ID
    assert _load_frozen_u8_module(DEFAULT_U8_ROOT)[2] == DEFAULT_U8_BUILD_ID

    with pytest.raises(ValueError, match="build_id mismatch"):
        load_frozen_u9_module(DEFAULT_U8_ROOT)  # the wrong frozen core
    with pytest.raises(ValueError, match="missing"):
        load_frozen_u9_module(REPO_ROOT)
    monkeypatch.setattr(u9mod, "DEFAULT_U9_BUILD_ID", "0" * 64)
    with pytest.raises(ValueError, match="build_id mismatch"):
        load_frozen_u9_module()


def test_binary_and_binding_match_the_frozen_manifest() -> None:
    manifest = json.loads((DEFAULT_U9_ROOT / "FROZEN_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["build_id"] == DEFAULT_U9_BUILD_ID and manifest["c_abi_exports"] == 72
    got = bench.frozen_core_provenance()["u9"]["sha256"]
    pinned = {**manifest["binaries_sha256"], **manifest["key_files_sha256"]}
    assert all(pinned[rel] == digest for rel, digest in got.items())


# --------------------------------------------------------------------------- #
# 2. Exact switch semantics
# --------------------------------------------------------------------------- #


def test_cut_bits_match_header_and_binding() -> None:
    mod, _, _ = load_frozen_u9_module()
    header = (DEFAULT_U9_ROOT / "include" / "coherence_core_u7.h").read_text(encoding="utf-8")
    for name, bit, shift in (
        ("ARBITRATION", U7_CUT_ARBITRATION, 20),
        ("GATE_OPEN", U7_CUT_GATE_OPEN, 21),
        ("SITUATION", U7_CUT_SITUATION, 22),
        ("ROLE", U7_CUT_ROLE, 23),
        ("GATE_EACH", U7_CUT_GATE_EACH, 24),
    ):
        assert bit == 1 << shift == getattr(mod, f"CC_U7_CUT_{name}")
        assert f"CC_U7_CUT_{name} = 1u << {shift}" in header
    # A plain question may cut the situation and the roles, but it knows no gate.
    assert mod.CC_U7_READ_CUT_MASK & (U7_CUT_SITUATION | U7_CUT_ROLE) == U7_CUT_SITUATION | U7_CUT_ROLE
    assert mod.CC_U7_READ_CUT_MASK & (U7_CUT_GATE_EACH | U7_CUT_GATE_OPEN | U7_CUT_ARBITRATION) == 0


def test_config_fields_map_to_single_bits(u9) -> None:
    assert (u9._read_mask(), u9._arbitration_mask()) == (0, U7_CUT_GATE_EACH)
    for changes, read, arb in (
        ({"situation": False}, U7_CUT_SITUATION, U7_CUT_SITUATION | U7_CUT_GATE_EACH),
        ({"speak_roles": False}, U7_CUT_ROLE, U7_CUT_ROLE | U7_CUT_GATE_EACH),
        ({"gate": "global"}, 0, 0),
        ({"gate": "open"}, 0, U7_CUT_GATE_OPEN),
        ({"gate": "shut"}, 0, U7_CUT_ARBITRATION),
        ({"look_horizon": 0}, 0, U7_CUT_GATE_EACH),
    ):
        v = u9.read_view("v", **changes)
        assert (v._read_mask(), v._arbitration_mask()) == (read, arb), changes


def test_kernel_refuses_gate_bits_on_plain_reads_and_two_gates_at_once(u9) -> None:
    mod = u9._u7
    q = u9._anchors[0].tolist()
    with pytest.raises(mod.U7Error):
        u9._org.step_predict_cut(q, read_cut_mask=U7_CUT_GATE_EACH)
    with pytest.raises(mod.U7Error):
        u9._org.project_living_arbitrated_consensus(
            [q], [1.0], prior_logp=[0.0] * NUM_PLAYABLE, cand_symbols=list(range(NUM_PLAYABLE)),
            read_cut_mask=U7_CUT_GATE_EACH | U7_CUT_GATE_OPEN,
        )


def test_gate_each_bit_turns_the_per_word_gate_on(train) -> None:
    """One word gets a bond, all others have none (strength 0) but are not equally likely to the living answer."""
    e = LivingU9OthelloEngine(LivingU9Config(max_fit_games=0, init_k_grid=0))
    e.fit_transcripts(train)
    org, a = e._org, e._anchors
    # Lessons in the archive speak for words 1 and 2; with every bond at 0 no gate may open for them.
    for leaf, w in enumerate((1, 1, 2), start=1):
        org.step_observe(lifetime=e._lifetime, leaf_id=leaf, key=a[0].tolist(), val=a[w].tolist())
    habit = np.random.default_rng(3).dirichlet(np.ones(NUM_PLAYABLE) * 5.0)

    def ask(o, mask):
        rep, _, _, p = o.project_living_arbitrated_consensus(
            [a[0].tolist()], [1.0], cand_symbols=list(range(NUM_PLAYABLE)),
            prior_logp=np.log(habit).tolist(), read_cut_mask=mask, return_probs=True,
        )
        return rep, np.asarray(p)

    assert ask(org, 0)[0].lambda_arb == ask(org, U7_CUT_GATE_EACH)[0].lambda_arb == 0.0
    assert ask(org, U7_CUT_GATE_OPEN)[0].lambda_arb > 0.0
    e.close()

    # Now one taught bond, 0 - 1, in an organism that has only that bond.
    mod, lib_path, bid = load_frozen_u9_module()
    c = e._build_u8_cfg(77, 0)
    c.e_cap = 1
    with u9mod.tempfile.TemporaryDirectory() as tmp:
        org = mod.OrganismU7.create(c, Path(tmp) / "c", expected_build_id=bid, lib_path=lib_path)
        for s in range(NUM_PLAYABLE):
            org.admit_site(s, a[s].tolist())
        org.add_edge(0, 1, 2_000_000_000, 0)
        for leaf, w in enumerate((1, 2, 1, 1), start=1):
            org.step_observe(lifetime=77, leaf_id=leaf, key=a[0].tolist(), val=a[w].tolist())
        rep_g, p_global = ask(org, 0)
        rep_e, p_each = ask(org, U7_CUT_GATE_EACH)
        _, p_shut = ask(org, U7_CUT_ARBITRATION)
        p_alone = np.asarray(org.project_living_arbitrated_consensus(
            [a[0].tolist()], [1.0], cand_symbols=list(range(NUM_PLAYABLE)), return_probs=True)[3])
        org.close()
    assert rep_g.lambda_arb > 0.0 and rep_e.lambda_arb > 0.0
    np.testing.assert_allclose(p_shut, habit, atol=1e-14)
    unbonded = np.arange(2, NUM_PLAYABLE)
    ratio = lambda p: p[unbonded] / habit[unbonded]  # noqa: E731
    # Bit set: words without a bond keep their habit exactly, relative to each other ...
    assert np.ptp(ratio(p_each)) / np.mean(ratio(p_each)) < 1e-6
    # ... and `lambda_arb` is the weight of the one bonded word, the largest, while all others get 0.
    shift = np.log(p_each / habit) - np.log(np.median(ratio(p_each)))
    pull = np.log(p_alone / habit)
    assert abs(shift[1] / pull[1] - rep_e.lambda_arb) < 1e-6 and np.max(np.abs(shift[unbonded])) < 1e-6
    assert "LARGEST" in u9mod.LIVE_SAY_MEANING["each"] and "LARGEST" not in u9mod.LIVE_SAY_MEANING["global"]
    # ... bit clear: the bond to word 1 opens the one gate for word 2 as well.
    assert ratio(p_global)[0] / np.median(ratio(p_global)) > 1.0 + 1e-3


def test_situation_switch_isolates_what_came_before() -> None:
    """`2` is followed by 3 after 0 and by 4 after 1. Only the situation read can tell which."""
    rng = np.random.default_rng(8)
    fit = [[y for _ in range(20) for y in ((0, 2, 3) if rng.integers(2) else (1, 2, 4))]]
    e = LivingU9OthelloEngine(LivingU9Config(max_fit_games=1, look_horizon=0, gate="global", beta=4.0))
    e.fit_transcripts(fit)
    cut = e.read_view("cut", situation=False)
    e.enter_live_context()
    lead, lead_cut = [], []
    for _ in range(3):
        for first, right, wrong in ((0, 3, 4), (1, 4, 3)):
            e.reset_game()
            cut.reset_game()
            for y in (first, 2):
                e.observe_move(y)
                cut.observe_move(y)
            p, pc = e.predict_next_distribution()[0], cut.predict_next_distribution()[0]
            lead.append(np.log(p[right] / p[wrong]))
            lead_cut.append(np.log(pc[right] / pc[wrong]))
            e.observe_move(right)
            cut.observe_move(right)
    e.close()
    assert min(lead) > 0.0
    assert min(lead_cut) < 0.0 < max(lead_cut)  # cut, the answer leans one way whatever came before
    assert np.mean(lead) > np.mean(lead_cut) + 0.5


def test_look_ahead_horizon_and_exact_zero_limit(train) -> None:
    fit = [[0, 1, 2] * 15]  # a ring 0 -> 1 -> 2 -> 0 -> ...
    e = LivingU9OthelloEngine(LivingU9Config(max_fit_games=1, look_horizon=4, coordination=12.0))
    e.fit_transcripts(fit + [[5, 6, 7, 8] * 6])
    a = e._anchors
    far = e.look_ahead_worth(a[0])
    views = {h: e.read_view(f"h{h}", look_horizon=h) for h in (0, 1, 2)}
    worth = {h: v.look_ahead_worth(a[0]) for h, v in views.items()}
    # Looking farther never finds less, and nothing is worth more than certain.
    assert np.all(worth[0] == 0.0)
    assert np.all(worth[1] <= worth[2]) and np.all(worth[2] <= far) and np.max(far) <= 1.0
    assert np.any(worth[1] > 0.0)

    out, way = e._org.look_ahead(a[0].tolist(), a[1].tolist(), horizon=0)
    assert (out.best, out.found, way) == (0, 0, [])
    # horizon = 0 is the plain read, bit for bit.
    q = a[0] / np.linalg.norm(a[0])  # the engine asks with a unit vector
    raw = np.asarray(e._org.step_predict_cut(q.tolist())[3][:NUM_PLAYABLE])
    assert np.array_equal(views[0].predict_from_state(a[0]), (raw / raw.sum())[e._slot_of])
    e.close()


def test_role_switch_and_first_sites_layout(train) -> None:
    e = _role_engine(train)
    cut = e.read_view("cut", speak_roles=False)
    differs = 0
    for y in train[1][:6]:
        differs += int(not np.array_equal(e.predict_next_distribution()[0], cut.predict_next_distribution()[0]))
        e.observe_move(y)
        cut.observe_move(y)
    assert differs > 0
    # Asked by its name, a role answers with whoever fills it; cut, it does not.
    filler = int(e._slot_of[train[1][5]])
    name = e._role_names[0].tolist()
    on = np.asarray(e._org.step_predict_cut(name, read_cut_mask=U7_CUT_SITUATION | (1 << 3))[3][2 : 2 + NUM_PLAYABLE])
    off = np.asarray(
        e._org.step_predict_cut(name, read_cut_mask=U7_CUT_SITUATION | (1 << 3) | U7_CUT_ROLE)[3][2 : 2 + NUM_PLAYABLE]
    )
    assert int(np.argmax(on - off)) == filler
    e.close()


def test_role_and_gate_switches_are_inert_where_they_must_be(u9, train) -> None:
    syms = train[3][:12]
    base = _answers(u9, syms)
    # No roles, no habit: neither switch may touch a plain read.
    for changes in ({"speak_roles": False}, {"gate": "global"}, {"gate": "shut"}):
        assert np.array_equal(base, _answers(u9.read_view("v", **changes), syms)), changes


def test_views_only_read(u9) -> None:
    before = u9._org.state_digest()
    v = u9.read_view("v", situation=False, look_horizon=2)
    v.enter_live_context()
    _answers(v, range(8))
    v.get_symbol_embeddings()
    v.close()
    assert u9._org.state_digest() == before
    with pytest.raises(ValueError):
        u9.read_view("v", eta=0.1)
    with pytest.raises(ValueError):
        v.adapt_feedback(chosen_sym=0, is_legal=True, actual_legal_sym=1)
    with pytest.raises(ValueError):
        v.fit_transcripts([[0, 1]])


# --------------------------------------------------------------------------- #
# 3. Matched controls
# --------------------------------------------------------------------------- #


def test_u8_control_is_the_harness_u8(train) -> None:
    plain = LivingU8OthelloEngine(LivingU8Config(max_fit_games=1))
    same = MatchedU8OthelloEngine(MatchedU8Config(max_fit_games=1, canonical_slots=False))
    for e in (plain, same):
        e.fit_transcripts(train)
    syms = train[2][:20]
    assert plain.fit_motion_l1 == same.fit_motion_l1
    assert np.array_equal(_answers(plain, syms), _answers(same, syms))  # the hold margin moves no probability
    plain.close()
    same.close()


def test_configs_are_matched_and_hold_margin_is_enforced(u8, u9) -> None:
    a, b = u8._build_u8_cfg(1, 0), u9._build_u8_cfg(1, 0)
    for f in ("eta", "coordination", "beta", "hold_margin", "alpha_ctx", "cold_cap", "sink_cap", "dim", "eta_a"):
        assert getattr(a, f) == getattr(b, f), f
    assert a.hold_margin == 0.01
    assert np.array_equal(u8._anchors, u9._anchors) and np.array_equal(u8._slot_of, u9._slot_of)
    with pytest.raises(ValueError, match="hold_margin"):
        MatchedU8OthelloEngine(MatchedU8Config(hold_margin=0.0))
    with pytest.raises(ValueError, match="hold_margin"):
        LivingU9OthelloEngine(LivingU9Config(hold_margin=0.001))


def test_frozen_organisms_do_not_move(train) -> None:
    for mode in ("frozen_birth", "frozen_post_train"):
        e = LivingU9OthelloEngine(LivingU9Config(max_fit_games=1, mode=mode, look_horizon=0))
        e.fit_transcripts(train)
        assert (e.fit_motion_l1 == 0) == (mode == "frozen_birth")
        before = e.predict_from_state(e._anchors[3])
        for y in train[1][:6]:
            e.adapt_feedback(chosen_sym=(y + 1) % NUM_PLAYABLE, is_legal=False, actual_legal_sym=y)
            e.observe_move(y)
        assert e.online_motion_l1 == 0 and np.array_equal(before, e.predict_from_state(e._anchors[3]))
        e.close()


def test_suite4_neighbors_differ_in_one_field(ds, train) -> None:
    born = BornQMPSHankelEngine(rank=8)
    born.fit_transcripts(train)
    cfg = {n: core.cfg for n, (_, core) in bench.suite4_arms(born, 1, anchor_seed=5).items() if core is not None}

    def differing(a: str, b: str):
        x, y = vars(cfg[a]), vars(cfg[b])
        return {k for k in x if x[k] != y[k]}

    assert differing("u9_living", "u9_cut_situation") == {"situation"}
    assert differing("u9_living", "u9_no_look_ahead") == {"look_horizon"}
    assert differing("u9_living", "u9_frozen_post_train") == {"mode"}
    assert differing("born64_plus_u9_living", "born64_plus_u9_global_gate") == {"gate"}
    assert differing("born64_plus_u9_living", "born64_plus_u9_open_gate") == {"gate"}
    assert differing("born64_plus_u9_living", "born64_plus_u9_frozen") == {"mode"}
    u8_cfg, u9_cfg = vars(cfg["born64_plus_u8_living"]), vars(cfg["born64_plus_u9_living"])
    assert all(u9_cfg[k] == v for k, v in u8_cfg.items())


# --------------------------------------------------------------------------- #
# 4. Invariance
# --------------------------------------------------------------------------- #


def test_renaming_tokens_changes_nothing(train) -> None:
    pi = np.random.default_rng(5).permutation(NUM_PLAYABLE)
    renamed = [[int(pi[y]) for y in g] for g in train]
    habit = np.random.default_rng(1).dirichlet(np.ones(NUM_PLAYABLE))
    habit_r = np.empty(NUM_PLAYABLE)
    habit_r[pi] = habit
    for make in (
        lambda: LivingU9OthelloEngine(LivingU9Config(max_fit_games=1)),
        lambda: MatchedU8OthelloEngine(MatchedU8Config(max_fit_games=1)),
    ):
        a, b = make(), make()
        a.fit_transcripts(train)
        b.fit_transcripts(renamed)
        a.reset_game()
        b.reset_game()
        for y in train[1][:15]:
            pa, pb = a.predict_next_distribution()[0], b.predict_next_distribution()[0]
            assert np.array_equal(pa, pb[pi])
            ga, gb = a.predict_arbitrated_with_prior(habit)[0], b.predict_arbitrated_with_prior(habit_r)[0]
            assert np.max(np.abs(ga - gb[pi])) <= 1e-12
            for e, s in ((a, y), (b, int(pi[y]))):
                e.adapt_feedback(chosen_sym=s, is_legal=True, actual_legal_sym=s)
                e.observe_move(s)
        a.close()
        b.close()


def test_zero_intervention_and_nonnegative_scores(u9, u8, train) -> None:
    for e in (u9, u8, u9.read_view("v", situation=False), u9.read_view("w", look_horizon=0)):
        direct = bench._DirectQueryAdapter(e, "d")
        direct.reset_game()
        for y in train[4][:25]:
            p, diag = direct.predict_next_distribution()
            state = direct.extract_state()
            q = direct.predict_from_state(state / np.linalg.norm(state))
            assert 0.5 * float(np.sum(np.abs(p - q))) <= 1e-12
            assert diag["raw_negative_count"] == 0 and np.all(p >= 0.0) and abs(float(p.sum()) - 1.0) <= 1e-12
            direct.observe_move(y)


def test_lived_tapes_predict_before_living(train, ds) -> None:
    """The recorded first answer of a game cannot depend on the moves that follow."""
    games = [ds.test_games[0]]
    swapped = [replace(games[0], sym_moves=tuple(reversed(games[0].sym_moves)))]
    first = []
    for g in (games, swapped):
        e = LivingU9OthelloEngine(LivingU9Config(max_fit_games=1, look_horizon=0))
        e.fit_transcripts(train)
        e.enter_live_context()
        v = e.read_view("v", situation=False)
        n = e._leaf_id
        tapes = bench.record_lived_tapes({"own": e, "view": v}, g)
        assert e._leaf_id - n == len(g[0].sym_moves)  # each move lived once, by the owner alone
        first.append(tapes["own"]._tape[0][0][0])
        e.close()
    assert np.array_equal(first[0], first[1])


# --------------------------------------------------------------------------- #
# 5. Independent lives, roles that respect game boundaries, diagnostics of the living organism
# --------------------------------------------------------------------------- #


_MAKERS = {
    "u9": lambda: LivingU9OthelloEngine(LivingU9Config(max_fit_games=1)),
    "u8": lambda: MatchedU8OthelloEngine(MatchedU8Config(max_fit_games=1)),
    "roles": lambda: LivingU9OthelloEngine(LivingU9Config(max_fit_games=1, role_slots=2, look_horizon=0)),
}


@pytest.mark.parametrize("core", sorted(_MAKERS))
def test_forked_replicas_are_lossless_and_cannot_feel_each_other(core, ds, train) -> None:
    owner, never_saved = _MAKERS[core](), _MAKERS[core]()
    for e in (owner, never_saved):
        e.fit_transcripts(train)
    habit = np.random.default_rng(2).dirichlet(np.ones(NUM_PLAYABLE))
    syms = ds.test_games[0].sym_moves[:20]

    def life(e):
        e.enter_live_context()
        e.reset_game()
        out = []
        for y in syms:
            out += [e.predict_next_distribution()[0], e.predict_arbitrated_with_prior(habit)[0]]
            e.observe_move(y)
        return np.stack(out)

    before, reads, books = owner._org.state_digest(), _answers(owner, syms), owner._org.books()[0]
    a, b, c = owner.fork(3)
    for e in (owner, a, b, c):
        assert e._org.state_digest() == before == never_saved._org.state_digest()
        assert np.array_equal(_answers(e, syms), reads)
    assert owner._org.books()[0] >= books
    # A whole life of a replica, lessons included, is the life of the organism that was never saved.
    lived = life(a)
    assert np.array_equal(lived, life(never_saved))
    assert a._org.state_digest() == never_saved._org.state_digest() != before
    assert a.online_motion_l1 == never_saved.online_motion_l1 > 0
    # What `a` lived changed neither its siblings nor the owner, and `b` lives the same life again.
    assert b._org.state_digest() == owner._org.state_digest() == before
    assert np.array_equal(lived, life(b)) and c._org.state_digest() == before
    for e in (a, b, c, owner, never_saved):
        e.close()


def test_only_a_living_owner_can_be_forked(u9, train) -> None:
    with pytest.raises(ValueError, match="not a view"):
        u9.read_view("v").fork(1)
    e = LivingU9OthelloEngine(LivingU9Config(max_fit_games=0, mode="frozen_birth"))
    e.fit_transcripts(train)
    with pytest.raises(ValueError, match="frozen"):
        e.fork(1)
    e.close()


def test_lived_scores_do_not_depend_on_the_games_before(ds, train) -> None:
    """The R1 witness: with one adapting organism a game's score moved when another game was played first."""
    first, other, game = ds.test_games[0], ds.val_games[0], ds.test_games[1]
    born = BornQMPSHankelEngine(rank=8)
    born.fit_transcripts(train)
    preset = replace(
        bench.PRESETS_02A["smoke"], fit_games=1, role_fit_games=1, s2_lived_games=2, role_lived_games=2
    )
    owners = bench.fit_core_engines(preset, train)
    before = {k: e._org.state_digest() for k, e in owners.items()}
    runs = [bench.run_suite2_lived(born, owners, games, preset) for games in ((first, game), (other, game))]
    alone = bench.run_suite2_lived(born, owners, (game,), preset)
    assert before == {k: e._org.state_digest() for k, e in owners.items()}
    for pick in (lambda r: r["models"], lambda r: r["role_binding"]["models"]):
        for arm in pick(alone):
            x, y, z = (pick(r)[arm]["per_game"] for r in (*runs, alone))
            for field in x:
                assert x[field][1] == y[field][1] == z[field][0], (arm, field)
    assert runs[0]["models"]["u9_living"]["per_game"]["legal_mass"][0] != (
        runs[1]["models"]["u9_living"]["per_game"]["legal_mass"][0]
    )
    # The control: one organism that lives both games in turn does carry the first into the second.
    chained = []
    for head in (first, other):
        (e,) = owners["u9_living"].fork(1)
        e.enter_live_context()
        chained.append(bench.record_lived_tapes({"e": e}, [head, game])["e"]._tape[1][0][0])
        e.close()
    assert not np.array_equal(chained[0], chained[1])
    for e in owners.values():
        e.close()


def test_roles_never_carry_over_a_game_boundary(ds, train) -> None:
    """The R1 witness: a move of the last game, still in its slot, is legal in the new game and got a boost."""
    new = ds.test_games[0]
    # Two games that end so that their move before last is a legal answer at ply 0, or at ply 1, of the new one.
    ends = {}
    for t in (0, 1):
        ends[t] = next(
            list(g.sym_moves[: n + 2])
            for g in (*ds.train_games, *ds.val_games)
            for n in range(len(g.sym_moves) - 1)
            if new.legal_sym_masks[t][g.sym_moves[n]] and not new.legal_sym_masks[t][g.sym_moves[n + 1]]
        )
    for t, old in ends.items():
        e = _role_engine(train)
        cut = e.read_view("cut", speak_roles=False)
        for x in (e, cut):
            x.reset_game()
        for y in old:
            e.observe_move(y)
            cut.observe_move(y)
        assert e.active_role_fillers() == (old[-1], old[-2])
        e.reset_game()
        cut.reset_game()
        for ply, y in enumerate(new.sym_moves[:12]):
            p, diag = e.predict_next_distribution()
            pc = cut.predict_next_distribution()[0]
            fillers = e.active_role_fillers()
            assert diag["active_role_fillers"] == fillers and cut.active_role_fillers() == ()
            if ply < 2:
                assert fillers == () and np.array_equal(p, pc)
            else:
                assert fillers == (new.sym_moves[ply - 1], new.sym_moves[ply - 2])
                assert not any(new.legal_sym_masks[ply][f] for f in fillers)
                assert not np.array_equal(p, pc)
            if ply == t == 1:
                # The kernel itself still holds the old filler: without the gate it would speak for a legal move.
                # (At ply 0 the question is the start of a game, which no role answers to.)
                raw = [
                    np.asarray(e._org.step_predict_cut(e._ctx.tolist(), read_cut_mask=m)[3][2 : 2 + NUM_PLAYABLE])
                    for m in (0, U7_CUT_ROLE)
                ]
                slot = int(e._slot_of[old[-2]])
                gain = raw[0] - raw[1]
                assert new.legal_sym_masks[ply][old[-2]] and int(np.argmax(gain)) == slot and gain[slot] > 1e-4
            e.observe_move(y)
            cut.observe_move(y)
        e.close()


def test_roles_stay_silent_when_moves_are_only_asked_about(train) -> None:
    e = LivingU9OthelloEngine(LivingU9Config(max_fit_games=1, role_slots=2, look_horizon=0))
    e.fit_transcripts(train)  # the slots now name moves of the last training game
    syms = train[1][:8]
    assert np.array_equal(_answers(e, syms), _answers(e.read_view("cut", speak_roles=False), syms))
    assert e.active_role_fillers() == ()
    e.close()


def test_capital_and_motion_follow_the_living_organism(train) -> None:
    for make in _MAKERS.values():
        e = make()
        e.fit_transcripts(train)
        view = e.read_view("v") if isinstance(e, LivingU9OthelloEngine) else bench._QuestionOnlyU8.of(e)
        core = e.diagnostics()["core"]
        e.enter_live_context()
        for y in train[1][:6]:
            e.observe_move(y)
            assert e.free_capital_final == e._org.free_capital()
        assert e.free_capital_final != e.free_capital_post_fit and e.online_motion_l1 > 0
        for d in (e.diagnostics(), view.diagnostics()):
            assert d[f"{core}_free_capital_final"] == view._owner._org.free_capital()
            assert d[f"{core}_free_capital_post_fit"] == e.free_capital_post_fit
            assert d[f"{core}_online_motion_l1"] == e.online_motion_l1
        e.close()
        assert view.diagnostics()[f"{core}_free_capital_final"] == e.free_capital_final


def test_gate_counts_belong_to_the_lived_reads_alone(ds, train) -> None:
    e = LivingU9OthelloEngine(LivingU9Config(max_fit_games=1, look_horizon=0))
    e.fit_transcripts(train)
    habit = np.full(NUM_PLAYABLE, 1.0 / NUM_PLAYABLE)
    for _ in range(5):
        e.predict_arbitrated_with_prior(habit)  # reads of an earlier suite
    games = [replace(g, sym_moves=g.sym_moves[:9]) for g in ds.test_games]
    arm = lambda r: {"gated": bench.UnigramHabitU9Engine(r, train, name="gated")}  # noqa: E731
    d = bench.record_independent_lives(e, arm, games)["gated"].diagnostics()
    assert d["n_lives"] == 2 and d["u9"]["gate_telemetry"]["n_arbitrated_reads"] == 2 * 9
    assert e.gate_telemetry()["n_arbitrated_reads"] == 5
    e.reset_gate_telemetry()
    assert e.gate_telemetry()["n_arbitrated_reads"] == 0
    e.close()


# --------------------------------------------------------------------------- #
# 6. Benchmark integrity
# --------------------------------------------------------------------------- #


def test_u9_root_can_be_moved_and_never_reaches_a_receipt() -> None:
    code = "from zero_nn import othello_u9_engine as m; print(m.DEFAULT_U9_ROOT == m.Path('some/where'))"
    env = {**os.environ, "COHERENCE_U9_FROZEN_ROOT": "some/where"}
    out = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert out.stdout.strip() == "True", out.stderr

    cores = bench.frozen_core_provenance()
    bench.verify_receipt_hygiene(json.dumps(cores))
    assert all(len(c["frozen_manifest_sha256"]) == 64 and len(c["build_id"]) == 64 for c in cores.values())
    for leak in (str(DEFAULT_U9_ROOT), str(DEFAULT_U8_ROOT), str(Path.home()), "/Volumes/" + "x"):
        with pytest.raises(ValueError):
            bench.verify_receipt_hygiene(json.dumps({"p": leak}))


def test_smoke_and_confirmatory_streams_are_disjoint() -> None:
    cipher = SymbolCipher.from_seed(20261224 + 9973)
    games = {
        mode: {
            g.sq_moves
            for i in range(p.s4_n_streams)
            for _, g in bench.generate_suite4_rule_shift_stream(
                cipher, n_phase1=p.s4_p1, n_phase2=p.s4_p2, n_phase3=p.s4_p3, seed=p.s4_seed_base + i * 1009
            )
        }
        for mode, p in bench.PRESETS_02A.items()
    }
    conf, smoke = bench.PRESETS_02A["confirmatory"], bench.PRESETS_02A["smoke"]
    assert conf.s4_seed_base == 20269999 and smoke.s4_seed_base == 20269999 + 200_000
    assert (conf.n_train, conf.n_val, conf.n_test, conf.s4_n_streams) == (2000, 150, 80, 8)
    assert (conf.fit_games, conf.s4_fit_games) == (12, 4)
    assert games["smoke"].isdisjoint(games["confirmatory"])


def test_holm_families_are_passable_with_8_streams() -> None:
    for fam in (bench.S4_PRIMARY, bench.S4_SECONDARY):
        assert len(fam) / 2**8 < 0.05 and len({k for k, *_ in fam}) == len(fam)


def test_verdict_rule() -> None:
    def tests(frozen: bool, gate: bool, static: bool):
        row = lambda ok: {"holm_passed": ok, "p_holm": 0.01 if ok else 0.9, "mean_diff": 0.1 if ok else 0.0}  # noqa: E731
        return {
            "S4_p3_gate_each_living_vs_frozen": row(frozen),
            "S4_p3_gate_each_vs_global": row(gate),
            "S4_p3_gate_each_vs_born64_static": row(static),
        }

    assert bench.bottleneck2_verdict(tests(True, True, True))["verdict"] == "CLEAN_WIN"
    assert bench.bottleneck2_verdict(tests(True, True, False))["verdict"] == "PARTIAL"
    assert bench.bottleneck2_verdict(tests(True, False, True))["verdict"] == "PARTIAL"
    assert bench.bottleneck2_verdict(tests(False, True, True))["verdict"] == "NULL"


def test_no_bare_asserts_no_forbidden_imports_no_paths() -> None:
    allowed = {"numpy", "zero_nn", "experiments"}
    bench.verify_zero_path_leaks(Path(__file__).read_text(encoding="utf-8"))
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        bench.verify_zero_path_leaks(text)
        tree = ast.parse(text, filename=path.name)
        assert not [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        roots = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        roots |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert roots - allowed <= set(sys.stdlib_module_names) | {"__future__"}
    # The engine never touches the evaluator's knowledge of the game.
    names = {n.id for n in ast.walk(ast.parse(SOURCES[0].read_text(encoding="utf-8"))) if isinstance(n, ast.Name)}
    assert not names & {"OthelloBoard", "OthelloGame", "SymbolCipher", "PLAYABLE_SQUARES", "SQUARE_TO_PLAYABLE"}


def test_smoke_ib_vs_ibo_byte_exact_parity(tmp_path: Path) -> None:
    blobs = []
    for flags in ("-IB", "-IBO"):
        out = tmp_path / f"smoke{flags}.json"
        res = subprocess.run(
            [sys.executable, flags, str(SOURCES[1]), "--mode", "smoke", "--deterministic-json", "--output", str(out)],
            cwd=str(REPO_ROOT), capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, f"{flags} failed:\n{res.stdout}\n{res.stderr}"
        blobs.append(out.read_bytes())
    assert blobs[0] == blobs[1]

    r = json.loads(blobs[0])
    bench.verify_receipt_hygiene(blobs[0].decode("utf-8"))
    assert r["all_structural_gates_passed"] is True, r["structural_gates"]
    for block in (r["suite2_depth_legality"]["static_read"], r["suite2_depth_legality"]["lived_context"]):
        for m in block["models"].values():
            b = m["bins"]["all_1_55"]
            for f in ("top1_legal", "legal_mass", "perplexity", "played_violation_mass"):
                assert f in b
            for f in ("unseen_top1_legal", "unseen_legal_mass", "unseen_perplexity"):
                assert f in b
    for cf in r["suite3_board_readout_and_counterfactual"]["counterfactual_square_flip"].values():
        assert cf["zero_intervention_max_tv"] <= 1e-12
        targ = np.asarray(cf["per_game_targeted"])
        assert np.array_equal(targ - np.asarray(cf["per_game_wrong_square"]), np.asarray(cf["per_game_vs_wrong"]))
        assert np.array_equal(targ - np.asarray(cf["per_game_random_dir"]), np.asarray(cf["per_game_vs_rand"]))
    s4 = r["suite4_rule_shift_adaptation"]
    assert set(s4["paired_tests"]) == {k for k, *_ in bench.S4_PRIMARY}
    assert s4["bottleneck2_verdict"] == bench.bottleneck2_verdict(s4["paired_tests"])
    lived = r["suite2_depth_legality"]["lived_context"]
    roles = lived["role_binding"]
    assert roles["n_filled_slots"] > 0 and roles["n_filled_slots_that_are_legal_next_moves"] == 0
    assert roles["n_plies_with_roles_silent"] == 2 * roles["n_games"]
    for arm, core in (("u9_living", "u9"), ("u8_living", "u8")):
        d = lived["models"][arm]["diagnostics"]
        assert d["n_lives"] == lived["n_games"] == len(d[f"{core}_free_capital_final_per_game"])
        assert all(c != d[f"{core}_free_capital_post_fit"] for c in d[f"{core}_free_capital_final_per_game"])
        assert d["gate_telemetry"]["n_arbitrated_reads"] == 0
