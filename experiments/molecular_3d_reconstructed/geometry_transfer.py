"""M3D-02. One molecular trajectory per split, matched additions at readout."""

import gzip
import json

import numpy as np
from scipy.sparse import csr_matrix

from experiments.molecular_2d_alignment.align import frame, project, rotate, score
from experiments.molecular_2d_alignment.language import unit
from experiments.molecular_2d_geometry import representations
from experiments.molecular_2d_scaling import sweep
from experiments.molecular_2d_zeronn import views
from experiments.zero_nn_e7_frontier.build_e7_frozen_artifacts import s0

from .adapter import ROOT, digest, require
from .coverage import v1
from .geometry_summary import POOLS

N, WIDTH = 768, 256
PRIMARY = ("live_2d", "live_graph", "live_space")
BASE = ROOT / "results/molecular_2d_scaling/raw"


def spelling_kernel(items):
    """Privileged character 3–5-gram control from M2D-01. No fitted weights."""
    vocab, i, j = {}, [], []
    for row, item in enumerate(items):
        for gram in sorted(set(s0.tokenize_subject_name_ngrams(item["subject"]))):
            i.append(row)
            j.append(vocab.setdefault(gram, len(vocab)))
    binary = csr_matrix((np.ones(len(i)), (i, j)))
    names = (binary @ binary.T).toarray()
    lengths = np.sqrt(names.diagonal())
    names /= np.outer(lengths, lengths)
    np.fill_diagonal(names, 0)
    return names


def inputs():
    meta = json.loads((BASE / "cohort.json").read_bytes())
    current, (kernel, desc) = views.molecular()
    require(all(meta[k] == v for k, v in current.items()), "M2D-01 cohort mismatch")
    items = json.loads(views.COHORT.read_bytes())["items"]
    names = spelling_kernel(items)
    with np.load(views.COHORT.parent / "r3d_v1_1_language_manifolds.npz", allow_pickle=False) as t:
        qwen = t["H_qwen_L14"].astype(float)
    with np.load(views.TEXT, allow_pickle=False) as t, np.load(views.SLICES, allow_pickle=False) as h:
        ids = t["ids"]
        require(np.array_equal(ids, h["ids"]), "Atlas token order")
        rows = [[np.searchsorted(ids, toks)] for toks in json.loads(str(t["names"]))]
        zeronn = views.pooled(rows, views.spectra(h["z_spec_d1024"]), h["p1"])
    targets = dict(qwen=qwen, zeronn=zeronn)
    for matrix in (names, *targets.values()):
        require(len(matrix) == 1011 and np.isfinite(matrix).all() and matrix.any(1).all(),
                "Missing target or name profile")
    return meta, dict(e7c=kernel, desc=desc), names, targets


def augment(z, queries, features, nuisance, tr, te, seed):
    """Only the reference rows determine residual maps and placebo donors."""
    rows = np.r_[tr, te]
    residuals = {}
    for name, block in features.items():
        model = v1.TrainOnly2DSizeResidualizer().fit(block[tr], nuisance[tr])
        residuals[name] = unit(model.transform(block[rows], nuisance[rows]))
    cycle = np.random.default_rng([seed, 302]).permutation(len(tr))
    residuals["sham"] = residuals["space"].copy()
    residuals["sham"][cycle] = residuals["space"][np.roll(cycle, 1)]
    sources = {}
    for mode in ("live", "fixed"):
        base = np.vstack((z, queries[mode]))
        sources[mode + "_2d"] = base
        for name, block in residuals.items():
            if mode == "live" or name in ("graph", "space"):
                sources[mode + "_" + name] = unit(np.hstack((16 * base, 7 * block)))
    for name in ("space", "graph"):
        sources["only_" + name] = residuals[name]
    for name, source in sources.items():
        require(np.allclose(np.linalg.norm(source, axis=1), 1., atol=1e-10, rtol=0.),
                f"Non-unit source {name}")
    return sources


def candidate_axes(centered, coefficients, correction=None):
    """First axes divided by FULL native radius, also after a chart-only subtraction."""
    squared = np.sum(centered**2, axis=1, keepdims=True)
    if correction is not None:
        squared += np.sum(correction * (correction - 2 * coefficients), axis=1, keepdims=True)
        coefficients = coefficients - correction
    require(np.all(squared > 0), "Undefined native candidate direction")
    return coefficients / np.sqrt(squared)


def transfer(sources, targets, tr, te, ij, seed):
    n = len(tr)
    charts, ranks = {}, {}
    for name, matrix in sources.items():
        width = 32 if name.startswith("only_") else WIDTH
        fit = project(matrix[:n], matrix[n:])
        ranks[name] = fit[2]
        require(fit[2] >= width, f"Short chart for {name}: {fit[2]}")
        charts[name] = frame(fit, width)
    scores = {name: {} for name in sources}
    perm = np.random.default_rng([seed, 303]).permutation(n)
    for target, matrix in targets.items():
        x = matrix[tr]
        fit = project(x, matrix[te])
        ranks[target] = fit[2]
        require(fit[2] >= WIDTH, f"Short target chart {target}")
        centered = matrix[te] - x.mean(0)
        radius = np.linalg.norm(x - x.mean(0), axis=1).mean()
        coeffs = fit[1][:, :WIDTH]
        c = frame(fit, WIDTH)[0]
        a, b = charts["spelling"]
        correction = radius * (b @ rotate(a, c))
        full = candidate_axes(centered, coeffs)
        residual = candidate_axes(centered, coeffs, correction)
        for name, (a, b) in charts.items():
            r = a.shape[1]
            ref = c if r == WIDTH else frame(fit, r)[0]
            pred = b @ rotate(a, ref)
            scores[name][target] = score(pred, full[:, :r], ij)
            if name in PRIMARY:
                scores[name][target + "_shuffle"] = score(b @ rotate(a, ref[perm]), full, ij)
                scores[name][target + "_residual"] = score(pred, residual, ij)
    return scores, ranks


def archived(name, sidecar, path):
    base = ROOT / "results" / ("molecular_2d_" + name)
    seals = {k: h for h, k in (s.split() for s in (base / sidecar).read_text().splitlines())}
    require(digest(base / path) == seals[path], f"Archived result changed {path}")
    data = (base / path).read_bytes()
    return json.loads(gzip.decompress(data) if path.endswith(".gz") else data)


def check_parity(old, scores, classes):
    def hits(cell):
        return np.clip((10 - np.asarray(cell["ahead"])) / cell["tied"], 0, 1)

    suffix = "f{}d{}.json".format(old["fold"], old["draw"])
    q = archived("alignment", "full.sha256", "full/" + suffix)
    z = archived("zeronn", "receipts.sha256", "raw/" + suffix + ".gz")
    require(q["test"] == old["test"] and z["seed"] == old["seed"], "Archived split differs")
    for key, cell in (("qwen", q["scores"]["256/direct/q14"]),
                      ("zeronn", z["name"]["scores"]["prefix1024/live"])):
        require(np.array_equal(hits(scores["live_2d"][key]), hits(cell)), f"2D hit mismatch {key}")
    arm = old["sizes"]["768"]["fits"]["256"]["arms"]["live"]
    require(all(arm[p] == classes["live_2d"][p] for p in POOLS), "Class vote mismatch")


def trial(data, fold, draw):
    meta, matrices, names, targets, features, nuisance = data
    old = json.loads((BASE / f"fold{fold}_draw{draw}.json").read_bytes())
    tr, te, seed = np.array(old["train"][:N]), np.array(old["test"]), old["seed"]
    y, g = np.asarray(meta["labels"]), np.asarray(meta["groups"])
    ij = sweep.pairs(y[te], g[te])
    require(np.column_stack((te[ij[0]], te[ij[1]])).tolist() == old["pairs"], "Pair order")
    dense = representations.kernel(matrices, "e7c", tr, te)
    kt, _, cross = representations.blocks(dense)
    z, queries, diagnostics = sweep.capital(kt, cross, WIDTH, seed)
    sources = augment(z, queries, features, nuisance, tr, te, seed)
    sources["raw_2d"] = dense
    classes = {}
    for name, source in sources.items():
        sim = dense[N:] if name == "raw_2d" else source[N:] @ source[:N].T
        classes[name] = {key: sweep.predict(sim[:, :m], y[tr[:m]]).tolist() for key, m in POOLS.items()}
    sources["spelling"] = names[np.ix_(np.r_[tr, te], tr)]
    scores, ranks = transfer(sources, targets, tr, te, ij, seed)
    check_parity(old, scores, classes)
    return dict(fold=fold, draw=draw, seed=seed, train=tr.tolist(), test=te.tolist(), pairs=old["pairs"],
                diagnostics=diagnostics, ranks=ranks, scores=scores, classes=classes,
                parity=dict(class_pools=True, qwen_top10=True, zeronn_top10=True))
