"""M3D-05. Prefix-only oriented molecular states on the six archived paths."""

import json

import numpy as np
from scipy.spatial.distance import pdist

from .adapter import RESULTS, require
from .native_atlas import SEED
from .native_paths import integrate
from .native_run import ARCHIVE
from .native_summary import IMAGES

SOURCES = {
    "R1": ("R1_H2_plus_D", "irc"),
    "R2": ("R2_Malonaldehyde", "irc"),
    "R3": ("R3_SN2_Cl_CH3Cl", "irc"),
    "R4": ("R4_Diels_Alder", "irc"),
    "R5": ("R5_Amide_Peptide_Surrogate", "ts1_irc"),
    "R6": ("R6_Asym_F_CH2FCl_Selectivity", "ChA_CCl_disp", "irc"),
}


def paths_and_states():
    """Join exact archived images to the previously verified state trajectories."""
    archive = json.loads(ARCHIVE.read_bytes())["T2_reactions"]
    sealed = json.loads((RESULTS / "native01/raw.json").read_bytes())["paths"]
    require([p["id"] for p in sealed] == list(SOURCES), "Native path order changed")
    paths, features = [], {}
    for p in sealed:
        rid = p["id"]
        node = archive
        for part in SOURCES[rid]:
            node = node[part]
        rows = node["images"]
        s = np.array([row["s_mw"] for row in rows])
        xyz = np.array([row["xyz_bohr"] for row in rows])
        static = np.array([[[r["r_" + ch], r[ch]["c_AB"], r[ch]["BW"], r[ch]["K_star"]]
                            for ch in ("break", "form")] for r in rows])
        require(len(rows) == IMAGES[rid] and np.array_equal(s, p["s"])
                and np.array_equal(static, p["static"])
                and [row["E"] for row in rows] == p["energy"], f"Image mismatch {rid}")

        # Labels and archived audit arrays never enter state construction.
        arms, carried = states(rid, s, xyz, static)
        forward = np.array([[r["K_break_living"], r["K_form_living"]] for r in rows])
        parity = dict(native=float(np.max(np.abs(carried - p["couplings"]["500"]))),
                      archive=float(np.max(np.abs(carried[0] - forward))))
        require(parity["native"] < 1e-12 and parity["archive"] < 1e-9, f"K mismatch {rid}")
        features[rid] = arms
        paths.append(dict(id=rid, family=p["family"], s=s.tolist(), energy=p["energy"],
                          force=[row["g_norm"] for row in rows], parity=parity))
    return paths, features


def incoming_traces(rid, direction, s, x):
    """All arrays are already in traversal order. Return K at every image and
    the one-step and older-prefix controls at interior images only.
    """
    c, star = x[:, :, 1], x[:, :, 3]
    carried = integrate(s, c, star[0], 500)
    one, shuffled = [], []
    for i in range(1, len(s) - 1):
        one.append(integrate(s[i-1:i+1], c[i-1:i+1], star[i-1], 500)[-1])
        # Keep endpoint and both ends of the final interval intact.
        prefix = c[:i+1].copy()
        rng = np.random.default_rng([SEED, int(rid[1:]), direction, i+1])
        prefix[1:-2] = rng.permutation(prefix[1:-2], axis=0)
        shuffled.append(integrate(s[:i+1], prefix, star[0], 500)[-1])
    require(np.array_equal(one[0], carried[1]), "First interval memory mismatch")
    return carried, np.array(one), np.array(shuffled)


def states(rid, s, xyz, x):
    """Index by interior image, direction, unordered channel, then field.

    Each direction is constructed independently before reindexing. No energy
    or force argument is available here. Only differences in s are used.
    """
    n = len(s)
    require(s.shape == (n,) and n >= 3 and np.all(np.diff(s) > 0)
            and xyz.ndim == 3 and xyz.shape[0] == n and xyz.shape[-1] == 3
            and xyz.shape[1] >= 2 and x.shape == (n, 2, 4)
            and all(np.isfinite(z).all() for z in (s, x, xyz)), "Invalid geometry")
    pairs = np.array([pdist(frame) for frame in xyz])
    rms = np.sqrt(np.mean(pairs ** 2, axis=1))
    live = np.zeros((n-2, 2, 2, 12))
    carried = np.empty((2, n, 2))
    one, shuffle = (np.empty(live.shape[:-1]) for _ in range(2))
    for direction, stride in enumerate((1, -1)):
        order = slice(None, None, stride)
        grid, fields = s[order], x[order]
        k, restart, permuted = incoming_traces(rid, direction, grid, fields)
        carried[direction, order] = k
        one[order, direction], shuffle[order, direction] = restart, permuted
        h = np.abs(np.diff(grid))[:-1]
        rate = np.diff(pairs[order], axis=0)[:-1] / h[:, None]
        a = live[order, direction]
        a[:, :, :4] = fields[1:-1]
        a[:, :, 4] = rms[1:-1][order, None]
        a[:, :, 5] = np.diff(fields[:, :, 0], axis=0)[:-1] / h[:, None]
        a[:, :, 6] = rate.mean(axis=1, keepdims=True)
        a[:, :, 7] = np.sqrt(np.mean(rate ** 2, axis=1, keepdims=True))
        a[:, :, 8] = h[:, None]
        a[:, :, 9:11] = fields[:-2, :, :][:, :, [1, 3]]
        a[:, :, -1] = k[1:-1]

    def replace(memory):
        value = live.copy()
        value[..., -1] = memory
        return value

    def keep(count):
        value = live.copy()
        value[..., count:] = 0.
        return value

    swapped = replace(live[:, :, ::-1, -1])
    require(np.array_equal(swapped[:, :, ::-1, -1], live[..., -1]), "Swap restoration failed")
    arms = dict(snapshot=keep(5), motion=keep(9), last=keep(11), one=replace(one),
                live=live, clamp=replace(one), frozen=replace(x[[0, -1], :, 3]),
                uniform=replace(3.), mean=replace(live[..., -1].mean(axis=2, keepdims=True)),
                swap=swapped, shuffle=replace(shuffle), previous=live[..., [0, 1, 2, 3, 9]].copy())
    require(all(np.isfinite(a).all() for a in arms.values()), "Nonfinite transition")
    return arms, carried
