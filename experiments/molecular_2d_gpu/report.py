"""Offline Qwen ladder report, one draw per matched triple shared across models."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SEED, DRAWS, N = 891584, 10000, 21
SOURCES = ("live", "fixed", "fp", "zeronn", "random")
DECODE_ONLY = {"unpatched", "named"}
ARMS = {k + s for k in SOURCES for s in ("", "_shuffle", "_donor")} | DECODE_ONLY | {
    "native", "oracle", "name", "spelling", "shared"
}


def credit(scores, tol):
    """Split tied first places, then average the three donor roles within a set."""
    top = scores >= scores.max(axis=-1, keepdims=True) - tol
    weights = top / top.sum(axis=-1, keepdims=True)
    return np.diagonal(weights, axis1=-2, axis2=-1).mean(-1)


def load_scores(path):
    with np.load(path, allow_pickle=False) as d:
        arms = d["arms"].tolist()
        state, lp, lengths = d["scores"], d["token_logp"], d["lengths"]
    if len(arms) != len(ARMS) or set(arms) != ARMS:
        raise ValueError("Expected the I4 arm set exactly once")
    shape = (len(arms), N, 3, 3)
    if state.shape != shape or lp.ndim != 5 or lp.shape[:-1] != shape:
        raise ValueError("Expected one three-way score table per triple and arm")
    if (lengths.shape != (N, 3) or lengths.dtype.kind not in "iu" or
            lengths.min() < 1 or lengths.max() > lp.shape[-1]):
        raise ValueError("Invalid answer lengths")
    if not (np.isfinite(state).all() and np.isfinite(lp).all()):
        raise ValueError("Nonfinite scores")
    if np.any(lp * (np.arange(lp.shape[-1]) >= lengths[None, :, None, :, None])):
        raise ValueError("Nonzero padding")
    raw = lp.sum(axis=-1, dtype=float) / lengths[None, :, None, :]
    gain = raw - raw[arms.index("unpatched")]
    results = {}
    for endpoint, values in (("state", state), ("raw_name", raw), ("gain", gain)):
        by_arm = credit(values, 1e-10 if endpoint == "state" else 1e-6)
        results[endpoint] = {k: v for k, v in zip(arms, by_arm)
                             if endpoint != "state" or k not in DECODE_ONLY}
    return results, lengths


def interval(x, boot):
    low, high = np.quantile(x[boot].mean(axis=1), [.025, .975])
    return dict(mean=float(x.mean()), low=float(low), high=float(high))


def summarize(values, boot):
    arms = {k: interval(v, boot) for k, v in values.items()}
    for k in SOURCES:
        arms[k]["vs_control"] = {
            c: interval(values[k] - values[k + "_" + c], boot) for c in ("donor", "shuffle")
        }
    return dict(arms=arms, live_fixed=interval(values["live"] - values["fixed"], boot),
                live_fp=interval(values["live"] - values["fp"], boot),
                zeronn_random=interval(values["zeronn"] - values["random"], boot))


def report(directories):
    boot = np.random.default_rng(SEED).integers(N, size=(DRAWS, N))
    rows, models = {}, {}
    for folder in directories:
        folder = Path(folder)
        meta = json.loads((folder / "run.json").read_text())
        size = str(meta["size"])
        number = float(size)
        if not np.isfinite(number) or number <= 0 or number in rows:
            raise ValueError("Expected distinct positive Qwen sizes in billions")
        path = folder / "scores.npz"
        pin = hashlib.sha256(path.read_bytes()).hexdigest()
        if pin != meta["scores_sha256"]:
            raise ValueError("Score digest mismatch")
        values, lengths = load_scores(path)
        if not rows:
            bundle, reference_lengths = meta["bundle_sha256"], lengths
            backend = (meta["device"],meta["precision"],meta.get("gpu"),meta.get("versions"))
        if backend != (meta["device"],meta["precision"],meta.get("gpu"),meta.get("versions")):
            raise ValueError("Use a single recipient backend for size comparisons")
        if meta["bundle_sha256"] != bundle or not np.array_equal(reference_lengths, lengths):
            raise ValueError("Different bundles or candidate lengths")
        rows[number] = (size, values)
        models[size] = dict(cut=meta["cut"], device=meta["device"], commit=meta["commit"],
                            scores_sha256=pin,
                            **{k: summarize(v, boot) for k, v in values.items()})
    if not rows:
        raise ValueError("Need at least one model")
    contrast = None
    if len(rows) > 1:
        small, a = rows[min(rows)]
        large, b = rows[max(rows)]
        contrast = dict(smallest=small, largest=large)
        for endpoint in a:
            live = b[endpoint]["live"] - a[endpoint]["live"]
            donor = b[endpoint]["live_donor"] - a[endpoint]["live_donor"]
            contrast[endpoint] = dict(live=interval(live, boot),
                                      live_over_donor=interval(live - donor, boot))
    return dict(tier="PRELIMINARY / EXPLORATORY", bundle_sha256=bundle,
                triples=N, rows_per_model=3*N, seed=SEED, draws=DRAWS,
                scope="All roles, descriptive paired 95% percentile intervals over whole triples",
                models=models, largest_minus_smallest=contrast)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(report(args.directories), allow_nan=False, sort_keys=True, indent=2)
    if args.output:
        with args.output.open("x") as out:
            out.write(text + "\n")
    print(text)
