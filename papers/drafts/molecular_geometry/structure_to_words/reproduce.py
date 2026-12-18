"""Offline table replay from archived query ranks, decisions and permutation draws."""
import hashlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STUDIES = ("domain", "literature", "crosswidth", "minimal_pairs", "wording", "text_only")
L4, L5, L6, L7, L9, L10 = [ROOT / f"results/molecular_2d_{s}" for s in STUDIES]
L11 = ROOT / "results/molecular_2d_llm_positions"
L12 = ROOT / "results/molecular_2d_zeronn_true"
L13 = ROOT / "results/molecular_2d_composition_cancellation"
TOL = 1e-10
METHODS = ("chemistry", "general", "scrambled", "counts")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Digest mismatch for {path.name}")


def credit(margin):
    return (margin > TOL) + 0.5 * (abs(margin) <= TOL)


def draws(method):
    return ("",) if method == "counts" else ("a", "b")


def ranks(root, prefix, labels, method="chemistry", width="common_1024", arm=0, k=10):
    """Retain the draw × panel/direction × molecule axes until averaging."""
    cells = []
    for draw in draws(method):
        with np.load(root / "raw" / f"{prefix}{draw}_{method}.npz") as z:
            r = np.stack([z[f"{width}/{panel}"][arm] for panel in labels])
        cells.append(np.clip((k - r[..., 0]) / r[..., 1], 0, 1))
    return np.stack(cells)


def describe(delta, seed=891636):
    # One or two rows of distinct queries, after averaging any repeated measures.
    unit = np.atleast_2d(delta)
    rng = np.random.default_rng(seed)
    idx = rng.integers(unit.shape[1], size=(9999, *unit.shape))
    means = np.take_along_axis(unit[None], idx, axis=2).mean((1, 2))
    return [float(unit.mean()), *np.quantile(means, [0.025, 0.975]).tolist()]


def scaling():
    old = ("english_a", "english_b")
    fresh = ("fresh_a", "fresh_b")
    article = "literature_100"
    narrow = ranks(L5, article, fresh, width="common_256")
    wide = ranks(L5, article, fresh, width="common_2048")
    more = ranks(L5, article, fresh, width="ladder_1024")
    less = ranks(L5, "literature_10", fresh, width="ladder_1024")
    return {
        "earlier_discussions": {m: ranks(L4, "10", old, m).mean() for m in METHODS[:2]},
        "fresh_discussions": {m: ranks(L5, "discussion_10", fresh, m).mean() for m in METHODS[:2]},
        "fresh_articles": {m: ranks(L5, article, fresh, m).mean() for m in METHODS},
        "fresh_shuffled": ranks(L5, article, fresh, arm=2).mean(),
        "volume_gain": describe((more - less).mean(0), 891625),
        "width_gain": describe((wide - narrow).mean(0), 891625),
        "last_doubling": describe((ranks(L6, "100", old, width=4096)
                                    - ranks(L6, "100", old, width=2048)).mean(0)),
    }


def ncit_cluster():
    """Recenter similarity tables after dropping the largest connected component."""
    with np.load(L6 / "neighbors/ncit.npz") as z:
        fp, structure, text, scores = (z[k] for k in ("fp", "molecule", "text", "scores"))
    linked = fp >= 0.40
    for k in range(len(fp)):
        linked |= linked[:, k, None] & linked[k, None, :]
    outside = ~linked[linked.sum(1).argmax()]

    def centered(gram, mask):
        x = gram[mask][:, mask].copy()
        np.fill_diagonal(x, 0)
        row = x.sum(1) / (len(x) - 2)
        x -= row[:, None] + row[None, :] - row.sum() / (len(x) - 1)
        v = x[np.triu_indices(len(x), 1)]
        return v / np.sqrt((v * v).sum())

    def cka(methods, mask):
        u = centered(structure, mask)
        return np.mean([(u * centered(m, mask)).sum() for k in methods for m in text[k]])

    a = scores[[1, 4]]
    margins = np.diagonal(a, axis1=-2, axis2=-1)[..., None] - a
    hits = np.clip((10 - (margins < -TOL).sum(-1)) / (abs(margins) <= TOL).sum(-1), 0, 1)
    all_rows = np.ones_like(outside)
    return {
        "excluded": int((~outside).sum()),
        "full_cka": float(cka([1, 4], all_rows)),
        "full_counts_cka": float(cka([0], all_rows)),
        "outside_cka": float(cka([1, 4], outside)),
        "outside_top10_live_shuffled": hits[..., outside].mean((0, 1, 3)).tolist(),
    }


def editorial(panel):
    labels = [f"{panel}_from_{origin}" for origin in ("chebi", panel)]
    scores = {m: ranks(L6, "100", labels, m, 0 if m == "counts" else 4096) for m in METHODS}
    actual = scores["chemistry"]
    narrow = ranks(L6, "100", labels, width=2048)
    shuffled = ranks(L6, "100", labels, width=4096, arm=2)
    p = {}
    for method, hits in scores.items():
        trials = []
        for draw in draws(method):
            with np.load(L6 / "permutations" / f"100{draw}_{method}.npz") as z:
                trials.extend(z[label] for label in labels)
        values = np.mean(trials, axis=(0, 2))
        np.testing.assert_allclose(values[0], hits.mean())
        p[method] = (1 + int((values[1:] >= values[0]).sum())) / len(values)
    # Reuse archived directional SVD summaries, not the matrices used to fit the map.
    geometry = [json.loads((L6 / "raw" / f"100{draw}_chemistry.json").read_bytes())
                ["4096"][label] for draw in ("a", "b") for label in labels]
    with np.load(L6 / "neighbors" / f"{panel}.npz") as z:
        fp = z["fp"]
        rows = z["scores"][[1, 4]]  # chemistry A and B, live and permuted
    np.fill_diagonal(fp, -1)
    nearest = fp == fp.max(1, keepdims=True)
    win = credit(np.diagonal(rows, axis1=-2, axis2=-1)[..., None] - rows)
    return {
        "n": len(fp),
        "top10": {m: v.mean() for m, v in scores.items()},
        "fixed": ranks(L6, "100", labels, width=4096, arm=1).mean(),
        "shuffled": shuffled.mean(),
        "top1": ranks(L6, "100", labels, width=4096, k=1).mean(),
        "by_direction": actual.mean((0, 2)).tolist(),
        "transfer_gain": describe((actual - shuffled).mean((0, 1))),
        "width_gain": describe((actual - narrow).mean((0, 1))),
        "permutation_p": p,
        "average_rival": ((win[:, :, 0].sum(-1) - 0.5) / (len(fp) - 1)).mean(),
        "nearest_live_shuffled": (win * (nearest / nearest.sum(1, keepdims=True))).sum(-1)
                                 .mean(axis=(0, 1, 3)).tolist(),
        "rotation": {key: np.mean([r[key] for r in geometry])
                     for key in ("directional_fit", "directional_ceiling")},
    }


def pair_indices(group, seed=891702):
    rng = np.random.default_rng(seed)
    return np.hstack([rng.choice(np.flatnonzero(group == g).astype(np.int32),
                                size=(9999, int((group == g).sum()))) for g in np.unique(group)])


def atoms():
    with np.load(L7 / "raw/direct.npz") as z:
        group = z["group"]
        row = np.arange(len(group))
        direct = credit(z["scores"][:, row, group]).sum(1).tolist()
    idx = pair_indices(group)

    def ci(wins):
        means = wins.mean(0)[idx].mean(1)
        return [wins.mean(), *np.quantile(means, [0.025, 0.975]).tolist()]

    scores, trials, diagnostics = {}, [], {}
    for source in ("prose", "iupac"):
        for method in METHODS:
            samples = []
            for draw in draws(method):
                with np.load(L7 / "raw" / f"{source}_100{draw}_{method}.npz") as z:
                    samples.append(z["names_role"][0])
                    for field in ("names_pooled", "names_reverse_pool"):
                        np.testing.assert_allclose(z[field], 0, atol=TOL)
                    if source == "prose" and method == "chemistry":
                        trials.append(z["permutation_twice_credit"] * 0.5)
                        diagnostics.setdefault("single_shuffle", []).append(
                            credit(z["names_role"][2].sum(-1)).mean())
            a = np.stack(samples)
            if method == "chemistry":
                diagnostics[source + "_by_change"] = [
                    credit(a[:, group == g].sum(-1)).mean() for g in range(3)]
                diagnostics[source + "_F_Cl_singles"] = credit(a[:, group == 0]).mean((0, 1)).tolist()
            scores[f"{source}_{method}"] = {
                "assignment": ci(credit(a.sum(-1))),
                "single": credit(a).mean(),
                "both": (a > TOL).all(-1).mean(),
            }
    diagnostics["single_shuffle"] = np.mean(diagnostics["single_shuffle"])
    observed = scores["prose_chemistry"]["assignment"][0]
    null = np.mean(trials, axis=(0, 2))
    exceeded = int((null >= observed).sum())
    with np.load(L7 / "wording/margins.npz") as z:
        np.testing.assert_array_equal(group, z["group"])
        projected = credit(z["projected_prose"][row, group]).mean()
        original = credit(z["original"][:2].sum(-1))
        common = np.mean([credit(z[f"all_{w}"][:2].sum(-1))
                          for w in ("fluoro", "chloro", "bromo")], axis=0)
        changed = np.empty_like(original)
        for g, key in enumerate(("9-17", "9-35", "17-35")):
            changed[:, group == g] = credit(z[f"swap_{key}"][:2, group == g].sum(-1))
    np.testing.assert_allclose(original.mean(), scores["iupac_chemistry"]["assignment"][0])
    return {
        "diagnostics": diagnostics,
        "direct_live_fixed": direct, "posthoc_projected": projected,
        "roles": scores, "null_at_least_observed": exceeded,
        "permutation_p": (1 + exceeded) / (1 + len(null)),
        "common_spelling": common.mean(), "exchange": ci(changed),
        "right_to_wrong": int((original - changed == 1).sum()),
        "wrong_to_right": int((changed - original == 1).sum()),
    }


def positions():
    """Position supervision, within-element refits and paired decision changes."""
    src = ROOT / "results/molecular_2d_positions"
    for part in ("panel", "direct", "raw", "analysis"):
        folder = src / part
        for name, sha in json.loads((folder / "manifest.json").read_bytes()).items():
            checked(folder / name, sha)

    with np.load(src / "direct/raw.npz") as z:
        group = z["group"]
        direct = credit(z["scores"][:, np.arange(len(group)), group])
    idx = pair_indices(group)

    def summarize(wins):
        means = wins.mean(0)[idx].mean(1)
        return [wins.mean(), *np.quantile(means, [0.025, 0.975]).tolist()]

    def read(source="prose", answer="words", edit="original", method="chemistry", arm=0):
        with np.load(src / "raw" / f"{source}_{edit}.npz") as z:
            rows = []
            for draw in draws(method):
                key = f"100{draw}_{method}/{answer}"
                rows.append(z[key + "_role"][arm])
                np.testing.assert_allclose(z[key + "_pooled"], 0, atol=TOL)
            return np.stack(rows)

    def exchange(source):
        result = np.empty((2, len(group), 2))
        for g, edit in enumerate(("2-3", "2-4", "3-4")):
            cols = group == g
            result[:, cols] = read(source, edit=edit)[:, cols]
        return credit(result.sum(-1))

    table = {}
    for src_name in ("prose", "systematic"):
        for label in ("words", "digits"):
            individual = read(src_name, label)
            table[f"{src_name}_{label}"] = {
                "assignment": summarize(credit(individual.sum(-1))),
                "single": summarize(credit(individual).mean(-1)),
                "both": (individual > TOL).all(-1).mean(),
            }
    original = read()
    actual = credit(original.sum(-1))
    swaps = exchange("prose")
    controls = {m: credit(read(method=m).sum(-1)) for m in METHODS[1:]}
    controls.update(fixed=credit(read(arm=1).sum(-1)), shuffle=credit(read(arm=2).sum(-1)))
    with np.load(src / "raw/prose_original.npz") as z:
        trials = np.mean([z[f"100{d}_chemistry/null_twice_credit"] for d in "ab"],
                         axis=(0, 2)) / 2
    reversed_both = int((actual != swaps).all(0).sum())
    one_correct = int(((actual == 1) & ((original > TOL).sum(-1) == 1)).sum())
    post = json.loads((src / "transitions.json").read_bytes())
    np.testing.assert_equal(reversed_both, post["reversed_both_draws"])
    np.testing.assert_equal(one_correct, post["original_assignment_wins_when_one_correct"])
    return {
        "n": len(group),
        "structural_live_fixed": direct.sum(1).tolist(),
        "calibrations": table,
        "controls": {m: a.mean() for m, a in controls.items()},
        "contrast": {m: summarize(actual - a) for m, a in controls.items()},
        "null_mean": trials.mean(),
        "null_range": np.quantile(trials, [0.025, 0.975]).tolist(),
        "permutation_p": (1 + int((trials >= actual.mean()).sum())) / (len(trials) + 1),
        "mask": summarize(credit(read(edit="mask").sum(-1))),
        "exchange_words": summarize(swaps),
        "exchange_digits_to_words": exchange("systematic").mean(),
        "posthoc": {"won": int(actual.sum()), "only_one_correct": one_correct,
                    "reversed_both_draws": reversed_both},
    }


def wording():
    """Score each query before pooling partner, wording or article draw."""
    src = L9
    pairs = json.loads((src / "panel/pairs.json").read_bytes())
    groups = ("2-3", "2-4", "3-4")
    cells = [(g, atom) for g in groups for atom in ("Br", "Cl", "F")]
    cell = np.array([cells.index((p["group"], p["element"])) for p in pairs])
    if len({p["scaffold"] for p in pairs}) != len(pairs) or len(set(np.bincount(cell, minlength=9))) != 1:
        raise ValueError("Expected distinct scaffolds balanced by position contrast and element")
    with np.load(src / "raw/layout.npz") as z:
        np.testing.assert_array_equal(z["cell"], cell)
        np.testing.assert_array_equal(z["group"], cell // 3)
    idx = pair_indices(cell, seed=891901)
    order = [f"{w}{i}" for w in "ab" for i in range(1, 5)] + ["example", "familiar"]
    lock = json.loads((src / "raw/lock.json").read_bytes())
    np.testing.assert_equal(lock["order"], order)
    np.testing.assert_equal(lock["primary"], order[:8])
    np.testing.assert_equal(lock["views"], ["live", "fixed", "shuffle"])

    def read(key):
        with np.load(src / "raw" / (key + ".npz")) as z:
            return z["margins"]

    def ci(per_pair):
        samples = per_pair[idx].mean(axis=1)
        return [per_pair.mean(), *np.quantile(samples, [0.025, 0.975]).tolist()]

    def single(v):
        return credit(v).mean(axis=(1, 3))

    def metrics(v):
        # Correct answers differ by member. A shared strict choice makes one error.
        both = (v > TOL).all(axis=-1)
        neither = (v < -TOL).all(axis=-1)
        tie = (abs(v) <= TOL).any(axis=-1)
        return {"individual": credit(v).mean(), "assignment": credit(v.sum(-1)).mean(),
                "both": both.mean(), "neither": neither.mean(),
                "same": ((~tie) & (~both) & (~neither)).mean(), "any_tie": tie.mean()}

    def summarize(v):
        individual = single(v)
        forced = credit(v.sum(-1)).mean(axis=(0, 1))
        return {**metrics(v), "individual_ci": ci(individual.mean(0)), "assignment_ci": ci(forced),
                "by_draw": individual.mean(1).tolist()}

    # Axes are article draw, view, wording, scaffold and member.
    chem = np.stack([read(f"100{d}_chemistry") for d in "ab"])
    actual = chem[:, 0, :8]
    individual = single(actual)
    base = individual.mean(0)
    blocks = {"unfamiliar": actual, "writer_a": actual[:, :4], "writer_b": actual[:, 4:],
              "example": chem[:, 0, 8:9], "familiar": chem[:, 0, 9:]}
    controls = {"fixed": chem[:, 1, :8], "shuffle": chem[:, 2, :8],
                "counts": read("counts")[None, 0, :8],
                "random": np.stack([read(f"random_{i}")[0, :8] for i in range(8)])}
    for domain in ("general", "scrambled"):
        controls[domain] = np.stack([read(f"100{d}_{domain}")[0, :8] for d in "ab"])

    # Each null trial permutes the same reference alignment for both article draws.
    trials, cosines = [], []
    for d in "ab":
        with np.load(src / "raw" / f"100{d}_chemistry.npz") as z:
            trials.append(z["null_twice"].sum(axis=1))
            if not z["valid"][:, :8].all():
                raise ValueError("Missing wording directions")
            cosines.append(z["cosine"][:, :8])
    directions = {}
    for name, layer in zip(("full", "projected"), np.stack(cosines, axis=1), strict=True):
        directions[name] = {"n": int(layer.size), "mean": layer.mean(),
                            "range": [layer.min(), layer.max()]}
    # These are archived checks of restored vocabulary and the old readout.
    pack = json.loads((src / "pack/setup.json").read_bytes())
    tokens = {t for row in pack["token_ids"] for t in row}
    refits = json.loads((src / "familiar.json").read_bytes())["comparisons"]
    changes = sum(r["individual_credit_changes"] + r["assignment_credit_changes"]
                  for r in refits.values())
    totals = np.stack(trials).sum(axis=0)
    null = totals / (2 * actual.size)
    exceed = int((totals >= 2 * credit(actual).sum()).sum())
    return {
        "n": len(pairs),
        "direction_cosines": directions,
        "answer_tokens": len(tokens),
        "restored_decision_changes": changes,
        "wording": {k: summarize(v) for k, v in blocks.items()},
        "by_triplet": {k: metrics(actual[:, j:j+1]) for j, k in enumerate(order[:8])},
        "by_contrast": {g: metrics(actual[:, :, cell // 3 == j]) for j, g in enumerate(groups)},
        "controls": {k: metrics(v) for k, v in controls.items()},
        "gain": {k: ci(base - single(v).mean(0)) for k, v in controls.items()},
        "change_from_familiar": ci(base - single(blocks["familiar"]).mean(0)),
        "shuffle_gain_by_draw": (individual - single(controls["shuffle"])).mean(1).tolist(),
        "null_mean": null.mean(), "null_range": np.quantile(null, [0.025, 0.975]).tolist(),
        "null_at_least_observed": exceed, "permutation_p": (1 + exceed) / (1 + len(null)),
    }


def text_only():
    """Compare each label with every rival before averaging phrasings and tables."""
    raw = L10 / "raw"
    terms = ("ortho", "meta", "para")
    lock = json.loads((raw / "lock.json").read_bytes())
    assert lock["frames"] == [w + str(j) for w in "abc" for j in range(1, 6)]
    assert lock["terms"] == list(terms) and lock["tolerance"] == TOL

    def read(name):
        with np.load(raw / f"{name}.npz") as f:
            return dict(f)

    panels = {m: [read(f"100{d}_{m}") for d in "ab"] for m in METHODS[:3]}
    panels["counts"] = [read("counts")]
    panels["random"] = [read(f"random_{i}") for i in range(892000, 892032)]

    def comparisons(scores, mapping):
        # Directed correct-versus-rival margins under one global key.
        return np.stack([credit(scores[..., q, target] - scores[..., q, rival])
                         for q, target in enumerate(mapping)
                         for rival in mapping if rival != target], axis=-1)

    def rate(method, view):
        scores = np.stack([f[view] for f in panels[method]])
        assert np.isfinite(scores).all()
        trials = comparisons(scores, range(scores.shape[-1]))
        return trials.mean(), trials.mean((1, 2)).tolist()

    control = {m: rate(m, "primary") for m in panels}
    examples = {m: rate(m, "centroid")[0] for m in panels}
    diagnostic = {v: rate("chemistry", v) for v in
                  ("control", "bare", "centered", "centroid", "prior", "example", "binary")}
    s = np.stack([f["primary"] for f in panels["chemistry"]])
    direction = np.stack([f["primary_direction"] for f in panels["chemistry"]])
    assert s.shape == (2, 15, 3, 3) and np.isfinite(direction).all()
    keys = list(permutations(range(3)))
    a = comparisons(s, keys[0]).reshape(2, 3, 5, 3, 2)
    mappings = np.stack([comparisons(s, key).mean((1, 2)) for key in keys], -1)
    np.testing.assert_allclose(mappings.mean(1), 0.5)
    pooled = mappings.mean(0)
    top = s.max(-1, keepdims=True) - s <= TOL
    nearest = (top / top.sum(-1, keepdims=True)).trace(axis1=-2, axis2=-1) / 3
    totals = np.stack([sum(s[..., i, j] for i, j in enumerate(key)) for key in keys], -1)
    best = totals.max(-1, keepdims=True) - totals <= TOL
    return {
        "individual": {m: v[0] for m, v in control.items()},
        "wins": int((a == 1).sum()), "ties": int((a == 0.5).sum()), "comparisons": a.size,
        "examples": examples,
        "by_draw": {m: control[m][1] for m in METHODS[:3]},
        "diagnostic": {view: v[0] for view, v in diagnostic.items()},
        "diagnostic_by_draw": {view: v[1] for view, v in diagnostic.items()},
        "by_writer_per_draw": a.mean((2, 3, 4)).tolist(),
        "by_term": dict(zip(terms, a.mean((0, 1, 2, 4)).tolist())),
        "mapping_order": ["".join(terms[j][0] for j in key) for key in keys],
        "mapping_by_draw": mappings.tolist(), "mapping": pooled.tolist(),
        "rank": 1 + int((pooled > pooled[0]).sum()),
        "rank_by_draw": (1 + (mappings > mappings[:, :1]).sum(1)).tolist(),
        "at_least_observed": int((pooled >= pooled[0]).sum()),
        "nearest": nearest.mean(), "assignment": np.mean(best[..., 0] / best.sum(-1)),
        "direction": direction.mean(),
    }


def check_receipts(folder, optional_npz=False):
    for line in (folder / "receipts.sha256").read_text().splitlines():
        sha, path = line.split("  ", 1)
        target = folder / path
        if optional_npz and path.endswith(".npz") and not target.exists():
            continue
        checked(target, sha)


def triple(entry):
    return [float(entry["mean"]), float(entry["ci95"][0]), float(entry["ci95"][1])]


def llm_positions():
    """Frozen LLM depth audit, molecular alignment, and steering verdict summary (M2D-L11)."""
    check_receipts(L11, optional_npz=True)
    raw = json.loads((L11 / "summary.json").read_bytes())
    out = {}
    for model in ("qwen_7", "qwen_1.5"):
        m = raw[model]
        part_a = {}
        for readout in ("last_L7", "last_L14", "last_L21", "mean_L14", "mean_L21"):
            pa = m["part_a"][readout]
            part_a[readout] = {
                "raw": float(pa["primary_raw"]["individual_acc"]),
                "raw_rank": int(pa["primary_raw"]["identity_rank_inclusive"]),
                "centered": float(pa["primary_centered"]["individual_acc"]),
                "centered_rank": int(pa["primary_centered"]["identity_rank_inclusive"]),
                "centered_by_label": {k: float(v) for k, v in pa["primary_centered"]["by_label"].items()},
                "l9_centered": float(pa["l9_centered"]["individual_acc"]),
                "example_centered": float(pa["example_centered"]["individual_acc"]),
            }
        part_b = {}
        for readout in ("last_L7", "last_L14", "last_L21"):
            pb = m["part_b"][readout]
            arms = {}
            for arm in ("live", "fixed", "desc", "shuffle", "swap", "orig_order"):
                a = pb["arms"][arm]
                arms[arm] = {
                    "familiar_ind": float(a["familiar"]["individual"]["mean"]),
                    "familiar_ass": float(a["familiar"]["assigned"]["mean"]),
                    "l9_ind": triple(a["l9_unfamiliar"]["individual"]),
                    "l9_ass": float(a["l9_unfamiliar"]["assigned"]["mean"]),
                    "l10_ind": float(a["l10_unfamiliar"]["individual"]["mean"]),
                }
            entry = {
                "arms": arms,
                "text_cos_full_l9": float(pb["text_cos_full_l9_mean"]),
                "text_cos_proj_l9": float(pb["text_cos_proj_l9_mean"]),
            }
            if "perm_fam" in pb:
                entry["perm_p"] = {
                    "familiar": float(pb["perm_fam"]["p_one_sided"]),
                    "l9_unfamiliar": float(pb["perm_l9"]["p_one_sided"]),
                    "l10_unfamiliar": float(pb["perm_l10"]["p_one_sided"]),
                }
            part_b[readout] = entry
        part_c_note = {}
        for cut in ("cut14", "cut7"):
            pc = m["part_c"][cut]["arms"]
            part_c_note[cut] = {
                arm: {
                    "ind": float(pc[arm]["unfamiliar_pooled"]["prior_calibrated"]["individual"]["mean"]),
                    "ass": float(pc[arm]["unfamiliar_pooled"]["prior_calibrated"]["assigned"]["mean"]),
                }
                for arm in ("oracle_familiar", "live", "swap")
            }
        out[model] = {
            "commit": m["commit"],
            "gates": {k: bool(v) for k, v in m["gates"].items()},
            "part_a": part_a,
            "part_b": part_b,
            "part_c_note": part_c_note,
        }
    return out


def zeronn_true():
    """Pure-physics ZeroNN language manifold audit (M2D-L12)."""
    check_receipts(L12, optional_npz=True)
    raw = json.loads((L12 / "summary.json").read_bytes())
    pooled_arms = (
        "old_svd_bow",
        "cc_dirjw_sif",
        "cc_dirjw_frozen_bath",
        "cc_dirjw_ordered_causal",
        "cc_dirjw_ordered_uv",
        "cc_fiber_bundle",
        "cc_fiber_bundle_identity",
        "cc_fiber_bundle_permuted",
        "cc_procrustes_gauge_relax",
    )
    b1 = {}
    for arm in pooled_arms:
        r = raw["b1_chem_pooled"][arm]
        b1[arm] = {
            "cos_cat_dog": float(r["cos_cat_dog"]),
            "cos_fig1": float(r["cos_fig1"]),
            "fwd_ind": triple(r["fwd_ind"]),
            "fwd_ass": float(r["fwd_ass"]["mean"]),
            "rev_ind": triple(r["rev_ind"]),
            "rev_ass": float(r["rev_ass"]["mean"]),
        }
    for tag, alias in (
        ("baseline__weighted_counts", "weighted_counts"),
        ("1b_cc_ordered_uv_phase", "1b_cc_ordered_uv_phase"),
        ("1b_cc_ordered_causal", "1b_cc_ordered_causal"),
    ):
        r = raw["b1_per_tag"][tag]
        b1[alias] = {
            "cos_cat_dog": float(r["sanity"]["cos_cat_dog"]),
            "cos_fig1": float(r["sanity"]["cos_fig1_fluorine_chlorine"]),
            "fwd_ind": triple(r["fwd_live"]["individual"]),
            "fwd_ass": float(r["fwd_live"]["assigned"]["mean"]),
            "rev_ind": triple(r["rev_live"]["individual"]),
            "rev_ass": float(r["rev_live"]["assigned"]["mean"]),
        }

    b2 = {}
    for arm in pooled_arms:
        r = raw["b2_chem_pooled"][arm]
        entry = {
            "fam_ind": float(r["fam_ind"]["mean"]),
            "fam_ass": float(r["fam_ass"]["mean"]),
            "l9_ind": triple(r["l9_unfam_ind"]),
            "l9_swap_ind": float(r["l9_swap_ind"]["mean"]),
            "l9_desc_ind": float(r["l9_desc_ind"]["mean"]),
            "l9_by_group": {k: float(v) for k, v in r["l9_unfam_by_group"].items()},
        }
        if "perm_l9_pooled" in r:
            entry["p_perm_pooled"] = float(r["perm_l9_pooled"]["p_one_sided"])
        b2[arm] = entry
    for tag, alias in (
        ("baseline__weighted_counts", "weighted_counts"),
        ("1b_cc_ordered_uv_phase", "1b_cc_ordered_uv_phase"),
    ):
        a = raw["b2_per_tag"][tag]["arms"]
        b2[alias] = {
            "fam_ind": float(a["live"]["familiar"]["individual"]["mean"]),
            "fam_ass": float(a["live"]["familiar"]["assigned"]["mean"]),
            "l9_ind": triple(a["live"]["l9_unfamiliar"]["individual"]),
            "l9_swap_ind": float(a["swap"]["l9_unfamiliar"]["individual"]["mean"]),
            "l9_desc_ind": float(a["desc"]["l9_unfamiliar"]["individual"]["mean"]),
        }

    b3 = {}
    for arm in (
        "old_svd_bow",
        "cc_dirjw_sif",
        "cc_dirjw_ordered_uv",
        "cc_fiber_bundle",
        "cc_procrustes_gauge_relax",
    ):
        r = raw["b3_chem_pooled"][arm]
        b3[arm] = {
            "raw": float(r["primary_raw"]["individual_acc"]),
            "raw_rank": int(r["primary_raw"]["identity_rank_inclusive"]),
            "raw_by_label": {k: float(v) for k, v in r["primary_raw"]["by_label"].items()},
            "centered": float(r["primary_centered"]["individual_acc"]),
            "centered_rank": int(r["primary_centered"]["identity_rank_inclusive"]),
            "centered_by_label": {k: float(v) for k, v in r["primary_centered"]["by_label"].items()},
            "supervised": float(r["supervised"]["individual_acc"]),
        }
    for tag, alias in (
        ("baseline__weighted_counts", "weighted_counts"),
        ("1b_cc_sif_consensus", "1b_cc_sif_consensus"),
        ("100a_general__cc_fiber_bundle", "100a_general__cc_fiber_bundle"),
    ):
        r = raw["b3_per_tag"][tag]
        b3[alias] = {
            "raw": float(r["primary_raw"]["individual_acc"]),
            "raw_rank": int(r["primary_raw"]["identity_rank_inclusive"]),
            "raw_by_label": {k: float(v) for k, v in r["primary_raw"]["by_label"].items()},
            "centered": float(r["primary_centered"]["individual_acc"]),
            "centered_rank": int(r["primary_centered"]["identity_rank_inclusive"]),
            "centered_by_label": {k: float(v) for k, v in r["primary_centered"]["by_label"].items()},
            "supervised": float(r["supervised"]["individual_acc"]),
        }

    b4 = {
        k: {
            "d_ortho_meta": float(raw["mol_ring_metric"][k]["d_ortho_meta"]),
            "d_meta_para": float(raw["mol_ring_metric"][k]["d_meta_para"]),
            "d_ortho_para": float(raw["mol_ring_metric"][k]["d_ortho_para"]),
            "meta_strictly_between": bool(raw["mol_ring_metric"][k]["meta_strictly_between"]),
        }
        for k in ("l9_live_512d", "l9_fixed_512d", "l9_desc_std")
    }

    b5 = {}
    for draw in ("100a_chemistry", "100b_chemistry"):
        r = raw["b5_context"][draw]
        b5[draw] = {
            "ring_hits": {k: int(v["ring_hits"]) for k, v in r["counts"].items()},
            "clr_rel_motion_ring": float(r["clr_rel_motion_ring"]),
            "ring_frozen_acc": float(r["ring_frozen_insertion"]["individual_acc"]),
            "rand_frozen_mean_acc": float(r["rand_frozen_mean_acc"]),
            "rand_frozen_std_acc": float(r["rand_frozen_std_acc"]),
            "ring_clr_acc": float(r["ring_living_clr"]["individual_acc"]),
            "rand_clr_mean_acc": float(r["rand_clr_mean_acc"]),
            "rand_clr_std_acc": float(r["rand_clr_std_acc"]),
            "ring_metric_frozen_between": bool(r["ring_metric_frozen"]["meta_strictly_between"]),
            "ring_metric_clr_between": bool(r["ring_metric_clr"]["meta_strictly_between"]),
        }

    return {
        "commit": raw["commit"],
        "gates": {k: bool(v) for k, v in raw["gates"].items()},
        "b1_raw_order": b1,
        "b2_wording": b2,
        "b2_diffs": {k: triple(v) for k, v in raw["b2_chem_diffs"].items()},
        "b3_text_only": b3,
        "b4_ring_metric": b4,
        "b5_context_clr": b5,
    }


def composition_cancellation():
    """Composition cancellation, topological ring geometry, and clause-local gauge (M2D-L13)."""
    check_receipts(L13, optional_npz=True)
    raw = json.loads((L13 / "summary.json").read_bytes())
    topo_meta = json.loads((L13 / "topo_meta.json").read_bytes())
    bundle_lock = json.loads((L13 / "bundle_lock.json").read_bytes())

    def summarize_align_arm(v, include_l10=False, include_fam=False):
        l9 = v["l9_unfamiliar"]
        out = {
            "l9_ind": triple(l9["individual"]),
            "l9_ass": triple(l9["assigned"]),
            "l9_by_group_ind": {g: float(l9["by_group"][g]["individual"]) for g in ("2-3", "2-4", "3-4")},
        }
        if include_l10 and "l10_unfamiliar" in v:
            out["l10_ind"] = float(v["l10_unfamiliar"]["individual"]["mean"])
            out["l10_ass"] = float(v["l10_unfamiliar"]["assigned"]["mean"])
        if include_fam and "familiar" in v:
            out["fam_ind"] = float(v["familiar"]["individual"]["mean"])
            out["fam_ass"] = float(v["familiar"]["assigned"]["mean"])
        return out

    b4_raw = raw["zeronn"]["b4_v2_ring_metric"]
    b4 = {
        "pass": bool(b4_raw["pass"]),
        "checks": {k: bool(v) for k, v in b4_raw["checks"].items()},
        "metrics": {
            k: {
                mk: (bool(mv) if isinstance(mv, bool) else float(mv))
                for mk, mv in b4_raw["metrics"][k].items()
            }
            for k in ("topo_256d_live", "topo_256d_fixed", "morgan_512d_live", "desc_15d_std")
        },
        "direct_structural": {
            k: {
                "individual_acc": float(b4_raw["metrics"][k]["individual_acc"]),
                "paired_acc": float(b4_raw["metrics"][k]["paired_acc"]),
            }
            for k in (
                "direct_structural_topo_256d_live",
                "direct_structural_topo_256d_fixed",
                "direct_structural_morgan_512d_live",
            )
        },
    }

    b1_raw = raw["zeronn"]["b1_v2_clause_gauge"]
    b1 = {
        "gates": {
            "unsupervised_pass": bool(b1_raw["gates"]["gate_b1_v2_unsupervised_clause_local"]["pass"]),
            "explicit_signed_neg_pass": bool(b1_raw["gates"]["gate_b1_v2_explicit_signed_neg"]["pass"]),
            "signed_neg_vs_matched_permuted_fwd_ind": triple(
                b1_raw["gates"]["gate_b1_v2_explicit_signed_neg"]["diff_vs_matched_permuted"]["fwd_ind"]
            ),
            "signed_neg_vs_signed_bow_fwd_ind": triple(
                b1_raw["gates"]["gate_b1_v2_explicit_signed_neg"]["diff_vs_signed_bow"]["fwd_ind"]
            ),
        },
        "pooled_chem": {
            k: {
                "cos_cat_dog": float(v["cos_cat_dog_mean"]),
                "diff_cos": float(v["cos_fwd_vs_rev_diff_mean"]),
                "fwd_ind": float(v["forward"]["individual"]["mean"]),
                "fwd_ass": float(v["forward"]["assigned"]["mean"]),
                "rev_ind": float(v["reversed"]["individual"]["mean"]),
                "rev_ass": float(v["reversed"]["assigned"]["mean"]),
            }
            for k, v in b1_raw["pooled_chem"].items()
        },
    }

    b2_raw = raw["zeronn"]["b2_v2_composition"]
    b2_arm_keys = (
        "baseline_full_prose_32d__native",
        "matched_full_prose_whitened__native",
        "recipe_subtracted_prose__native",
        "stripped_pos_only_3__native",
        "pair_diff_l8_960__native",
        "pair_diff_l8_960__fixed_query__native",
        "pair_diff_l8_960__static_full__native",
        "pair_diff_l8_960__desc__native",
        "pair_diff_l8_960__swap__native",
        "pair_diff_l8_960__topo_live__native",
        "pair_diff_l8_960__topo_static_full__native",
    )
    b2_pooled = {}
    for lang in ("old_svd_bow", "cc_fiber_bundle", "cc_procrustes_gauge_relax"):
        arms_src = b2_raw["pooled_chem"][lang]["arms"]
        b2_pooled[lang] = {
            k: summarize_align_arm(arms_src[k], include_l10=True)
            for k in b2_arm_keys
            if k in arms_src
        }
    gr_pd = b2_pooled["cc_procrustes_gauge_relax"]["pair_diff_l8_960__native"]
    svd_pd = b2_pooled["old_svd_bow"]["pair_diff_l8_960__native"]
    b2 = {
        "gates": {
            k: {
                "pass": bool(v["pass"]),
                "p_perm_ind": float(v["p_perm"]["individual"]),
                "p_perm_ass": float(v["p_perm"]["assigned"]),
            }
            for k, v in b2_raw["gates"].items()
        },
        "same_arm_diff_gauge_relax_vs_old_svd": {
            "individual": float(gr_pd["l9_ind"][0] - svd_pd["l9_ind"][0]),
            "assigned": float(gr_pd["l9_ass"][0] - svd_pd["l9_ass"][0]),
        },
        "pooled_chem": b2_pooled,
        "atlas_1b": {
            k: summarize_align_arm(b2_raw["atlas_1b"]["arms"][k])
            for k in (
                "pair_diff_l8_960__native",
                "pair_diff_l8_960__swap__native",
                "pair_diff_l8_960__topo_live__native",
            )
        },
    }

    q7_l21 = raw["llm_models"]["qwen_7"]["alignment"]["L21"]
    q7_keys = (
        "baseline_full_prose_32d__native",
        "matched_full_prose_whitened__native",
        "recipe_subtracted_prose__native",
        "recipe_subtracted_prose__topo_live__native",
        "stripped_pos_prose_9__native",
        "stripped_pos_only_3__native",
        "stripped_pos_only_3__swap__native",
        "stripped_pos_only_3__topo_live__native",
        "pair_diff_l8_960__native",
        "pair_diff_l8_960__fixed_query__native",
        "pair_diff_l8_960__static_full__native",
        "pair_diff_l8_960__pure_proc__native",
        "pair_diff_l8_960__desc__native",
        "pair_diff_l8_960__swap__native",
        "pair_diff_l8_960__topo_live__native",
        "pair_diff_l8_960__topo_static_full__native",
        "oracle_familiar__native",
    )
    q15_l21 = raw["llm_models"]["qwen_1.5"]["alignment"]["L21"]
    llm_align = {
        "qwen_7_L21": {
            "gates": {
                k: {
                    "pass": bool(v["pass"]),
                    "p_perm_ind": float(v["p_perm"]["individual"]),
                    "p_perm_ass": float(v["p_perm"]["assigned"]),
                }
                for k, v in q7_l21["gates"].items()
            },
            "arms": {k: summarize_align_arm(q7_l21["arms"][k], include_fam=True) for k in q7_keys},
        },
        "qwen_1.5_L21": {
            "gates": {k: {"pass": bool(v["pass"])} for k, v in q15_l21["gates"].items()},
            "arms": {
                k: summarize_align_arm(q15_l21["arms"][k])
                for k in (
                    "baseline_full_prose_32d__native",
                    "pair_diff_l8_960__native",
                    "pair_diff_l8_960__topo_live__native",
                    "oracle_familiar__native",
                )
            },
        },
    }

    q7_c7 = raw["llm_models"]["qwen_7"]["steering"]["cut7"]
    q7_c14 = raw["llm_models"]["qwen_7"]["steering"]["cut14"]
    steering_note = {
        "qwen_7_cut7_gates": {k: bool(v["pass"]) for k, v in q7_c7["gates"].items()},
        "qwen_1.5_cut7_gates": {
            k: bool(v["pass"]) for k, v in raw["llm_models"]["qwen_1.5"]["steering"]["cut7"]["gates"].items()
        },
        "qwen_7_cut7_pair_diff": {
            "ind": float(q7_c7["arms"]["pair_diff_l8_960"]["unfamiliar_primary"]["prior_calibrated"]["individual"]["mean"]),
            "ass": float(q7_c7["arms"]["pair_diff_l8_960"]["unfamiliar_primary"]["prior_calibrated"]["assigned"]["mean"]),
            "same_choice": float(q7_c7["arms"]["pair_diff_l8_960"]["unfamiliar_primary"]["prior_calibrated"]["same_choice"]),
        },
        "qwen_7_cut14_pair_diff": {
            "ind": float(q7_c14["arms"]["pair_diff_l8_960"]["unfamiliar_primary"]["prior_calibrated"]["individual"]["mean"]),
            "ass": triple(q7_c14["arms"]["pair_diff_l8_960"]["unfamiliar_primary"]["prior_calibrated"]["assigned"]),
            "same_choice": float(q7_c14["arms"]["pair_diff_l8_960"]["unfamiliar_primary"]["prior_calibrated"]["same_choice"]),
            "swap_ass": float(q7_c14["arms"]["pair_diff_l8_960__swap"]["unfamiliar_primary"]["prior_calibrated"]["assigned"]["mean"]),
        },
    }

    return {
        "provenance": {
            "bundle_lock_commit": bundle_lock["commit"],
            "topo_dim": int(topo_meta["dim"]),
            "topo_capital_init": float(topo_meta["anchor_info"]["capital_init"]),
            "topo_capital_final": float(topo_meta["anchor_info"]["capital_final"]),
            "topo_monotone_gain": bool(topo_meta["anchor_info"]["monotone_gain"]),
            "topo_I_phi_final": float(topo_meta["anchor_info"]["I_phi_final"]),
            "topo_pr_final": float(topo_meta["anchor_info"]["pr_final"]),
            "topo_anchor_drift": float(topo_meta["anchor_drift"]),
            "topo_l8_clr_motion": float(topo_meta["l8_pair_clr_motion"]),
            "topo_l9_clr_motion": float(topo_meta["l9_pair_clr_motion"]),
        },
        "b4_v2_ring_metric": b4,
        "b1_v2_clause_gauge": b1,
        "b2_v2_zeronn": b2,
        "a_llm_alignment": llm_align,
        "c_steering_note": steering_note,
    }


def replay():
    for folder in (L4, L5, L6, L7, L9, L10):
        check_receipts(folder, optional_npz=False)
    panels = {k: editorial(k) for k in ("ncit", "wiki")}
    p = np.array([v for panel in panels.values() for v in panel["permutation_p"].values()])
    order = np.argsort(p)
    holm = np.minimum(1, np.maximum.accumulate(np.arange(len(p), 0, -1) * p[order]))
    return {"tier": "PRELIMINARY / EXPLORATORY", "scaling": scaling(), "editorial": panels,
            "ncit_cluster": ncit_cluster(), "positions": positions(), "wording": wording(),
            "text_only": text_only(),
            "holm_ncit_then_wiki": holm[np.argsort(order)].tolist(), "atoms": atoms(),
            "llm_positions": llm_positions(), "zeronn_true": zeronn_true(),
            "composition_cancellation": composition_cancellation()}


if __name__ == "__main__":
    manifest = HERE / "paper.json"
    if manifest.exists():
        for receipt in json.loads(manifest.read_bytes())["receipts"]:
            checked(ROOT / receipt["path"], receipt["sha256"])
    result = json.dumps(replay(), sort_keys=True, indent=2, allow_nan=False) + "\n"
    reference = HERE / "evidence.json"
    if reference.exists() and result != reference.read_text():
        raise ValueError("Result differs from the paper snapshot")
    print(result, end="")
