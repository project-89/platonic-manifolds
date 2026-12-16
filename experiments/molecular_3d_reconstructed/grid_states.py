"""M3D-10. Common-cadence observations of the past at exact archived centers."""

from hashlib import sha256
import json

import numpy as np
from scipy.spatial.distance import pdist

from .adapter import require
from .grid_drive import integrate_batch
from .insertion_trace import TEST, TRAIN
from .native_run import ARCHIVE, encode
from .transition_states import SOURCES

HORIZON = .60
WINDOW = 1.20
COUNTS = dict(R1=15, R2=7, R3=15, R4=11, R5=9, R6=13)
# Name, observation interval, lookback, integration mesh.
GRIDS = (("h30", .30, .30, .30), ("h60", .60, .60, .30), ("h120", 1.20, 1.20, .30),
         ("window30", .30, WINDOW, .30), ("window60", .60, WINDOW, .30),
         ("refine60", .60, .60, .15), ("refine120", 1.20, 1.20, .15),
         ("refine_window60", .60, WINDOW, .15))


def centers(s):
    require(s.ndim == 1 and len(s) >= 3 and np.all(np.diff(s) > 0), "Invalid archived grid")
    return np.flatnonzero((s-s[0] >= WINDOW) & (s[-1]-s >= WINDOW)).tolist()


def observations(rows):
    """No force or energy. Pair distances are rigid-motion invariant."""
    s = np.array([r["s_mw"] for r in rows])
    fields = np.array([[[r["r_"+ch], r[ch]["c_AB"], r[ch]["BW"], r[ch]["K_star"]]
                        for ch in ("break", "form")] for r in rows])
    pairs = np.array([pdist(r["xyz_bohr"]) for r in rows])
    require(fields.shape == (len(s), 2, 4) and pairs.shape[1] > 0
            and all(np.isfinite(v).all() for v in (fields, pairs, s)), "Bad observations")
    return s, fields, pairs


def history(data, i, d):
    """Current first, then strictly earlier observations in the chosen traversal."""
    s, fields, pairs = data
    require(0 < i < len(s)-1 and d in (1, -1), "Invalid approach")
    past = slice(i, None, -d)
    back = d * (s[i] - s[past])
    require(back[-1] >= WINDOW and np.all(np.diff(back) > 0), "Not enough prefix")
    return back, fields[past], pairs[past]


def knots(extent, step):
    require(0 < step <= extent, "Step outside history")
    grid = step * np.arange(int(extent/step)+1)
    return np.r_[grid[grid < extent - 1e-12], extent]


def interpolate(grid, data, positions):
    require(min(positions) >= grid[0] and max(positions) <= grid[-1], "Extrapolation")
    return np.column_stack([np.interp(positions, grid, col) for col in data.T])


def reconstruct(prefix, h, lag, mesh):
    """One centered observation and its driving alignment on a common integration mesh."""
    back, fields, pairs = prefix
    if h is None:
        h = lag = back[1]
        drive, fine = fields[:, :, 1], back
    else:
        coarse, fine = knots(back[-1], h), knots(back[-1], mesh)
        require(np.isin(coarse, fine).all() and lag in coarse, "Unnested grids")
        sampled = interpolate(back, fields[:, :, 1], coarse)
        drive = interpolate(coarse, sampled, fine)
    now = fields[0]
    previous = interpolate(back, fields.reshape(len(back), -1), [lag]).reshape(2, 4)
    rate = (pairs[0] - interpolate(back, pairs, [lag])[0])/lag
    record = np.zeros((2, 12))
    record[:, :4] = now
    record[:, 4] = np.sqrt(np.mean(pairs[0]**2))
    record[:, 5] = (now[:, 0]-previous[:, 0])/lag
    record[:, 6:9] = rate.mean(), np.sqrt(np.mean(rate**2)), h
    record[:, 9:11] = previous[:, [1, 3]]
    return record, -fine[::-1], drive[::-1], fields[-1, :, 3]


def target(s, values, i, d):
    """Outcome-only signed change over the common outgoing horizon."""
    require(d in (1, -1), "Bad traversal")
    side = slice(i, None, d)
    distance = d * (s[side] - s[i])
    future = interpolate(distance, values[side], [HORIZON])[0]
    return (future - values[i])/HORIZON


def build_states(prefixes):
    arms, grids = {}, {}
    starts = np.stack([p[1][-1, :, 3] for p in prefixes])
    for name, h, lag, mesh in (("native", None, None, None), *GRIDS):
        rows, grid, drive, k0 = zip(*(reconstruct(p, h, lag, mesh) for p in prefixes))
        x = np.stack(rows)
        x[:, :, 11] = integrate_batch(grid, drive, k0)
        require(np.isfinite(x).all() and np.array_equal(starts, k0), "Invalid path state")
        grids[name] = dict(interval=h, lag=lag, mesh=mesh, segments=[len(s)-1 for s in grid])
        arms[name] = x
    arms["native_blind"] = arms["native"].copy()
    for key, x in arms.items():
        if key != "native":
            x[:, :, 8] = 0.
    for name in ("h60", "h120"):
        for key, memory in (("frozen", starts), ("absent", 0.)):
            x = arms[name].copy()
            x[..., 11] = memory
            arms[key + name[1:]] = x
    # With previous observations matched, only the recomputed K can differ.
    common = arms["h120"]
    for key in ("window30", "window60", "refine_window60", "refine120"):
        require(np.array_equal(common[..., :11], arms[key][..., :11]), "Window drift")
    for name in ("h60", "h120", "window60"):
        fine = {"h60": "refine60", "h120": "refine120", "window60": "refine_window60"}[name]
        require(np.array_equal(arms[name][..., :11], arms[fine][..., :11]), "Mesh changed observation")
    return arms, grids


def dataset(parent):
    source = json.loads(ARCHIVE.read_bytes())["T2_reactions"]
    ids = TRAIN + TEST
    paths = {r["id"]: r for r in parent["paths"]}
    require(set(paths) == set(ids) and [k for k in paths if paths[k]["family"] == "substitution"]
            == TEST, "Split drift")
    tokens, hashes, selected, prefixes, native, targets = [], {}, {}, [], [], []
    for rid in ids:
        node = source
        for part in SOURCES[rid]:
            node = node[part]
        obs = observations(node["images"])
        s = obs[0]
        hashes[rid] = sha256(encode([v.tolist() for v in obs])).hexdigest()
        path = paths[rid]
        values = np.column_stack((path["force"], path["energy"]))
        selected[rid] = centers(s)
        require(np.array_equal(s, path["s"]) and len(selected[rid]) == COUNTS[rid]
                and np.diff(s).max() < HORIZON, "Archive coverage drift")
        for i in selected[rid]:
            for j, d in enumerate((1, -1)):
                tokens.append([rid, i, d])
                prefixes.append(history(obs, i, d))
                native.append(parent["states"][rid]["live"][i-1][j])
                targets.append(target(s, values, i, d))

    require(len(set(hashes.values())) == len(ids) and set(TRAIN).isdisjoint(TEST), "Path overlap")
    arms, grids = build_states(prefixes)
    residual = float(np.max(abs(arms["native"]-native)))
    require(residual < 1e-12 and np.isfinite(targets).all(), "Native reconstruction or labels")
    info = dict(ids=tokens, selected=selected, input_hashes=hashes, grids=grids,
                native_max_error=residual, targets=np.asarray(targets).tolist())
    return info, arms
