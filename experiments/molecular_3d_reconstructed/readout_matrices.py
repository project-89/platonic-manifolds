"""M3D-04. Recover the M3D-03 similarities immediately before the ten-neighbor vote."""

import numpy as np
from scipy.special import i0e, i1e

from . import native_atlas as native
from .adapter import require
from .native_run import encode
from .native_summary import FAMILIES, METHODS


def _replay_arm(ref, query, seed, arm, archived):
    """Repeat native.solve up to the vote. The solver receives no labels."""
    kernel, cross, raw, scale = native.affinity(ref, query)
    z, bath = native.settle(kernel, dim=16, p=.5, steps=200, seed=seed, tol=1e-6)
    fixed = native.insert(cross, bath)
    edges = cross.copy()
    for i in range(8):
        state = fixed if i == 0 else native.insert(edges, bath)
        cosine = state @ z.T
        edges += (cosine * i1e(edges) / i0e(edges) - 2 * edges / 25) / 8
    live = native.insert(edges, bath)
    motion = np.linalg.norm(edges - cross, axis=1) / np.linalg.norm(cross, axis=1)
    require(bath.monotone_legal and np.isfinite(motion).all() and motion.min() > 0
            and np.min(edges) > 0, f"Invalid trajectory {arm}")
    diag = dict(scale=scale.tolist(), motion=motion.tolist(), pr=float(bath.pr),
                steps=int(bath.n_accepted_steps), converged=bool(bath.converged),
                stop=bath.stop_reason, gradient=float(bath.final_rel_grad),
                monotone=bool(bath.monotone_legal), capital=list(bath.capital_history))
    saved = arm in ("live", "swap")
    if saved:
        diag.update(anchors=z.tolist(), queries=live.tolist())
    require(encode(diag) == encode(archived), f"Diagnostic replay mismatch {seed} {arm}")

    # Use the recorded coordinates wherever M3D-03 retained them, after exact replay.
    if saved:
        z, live = np.array(archived["anchors"]), np.array(archived["queries"])
    return dict(atlas=live @ z.T, fixed=fixed @ z.T, direct=raw)


def replay_matrices(old, reverse=False):
    """Yield (original fold, test-by-train similarities, flat training targets).

    Both axes follow the archived ID lists, then interior image, then forward
    and reverse traversal. Verification reverses arm execution only.
    """
    paths = {p["id"]: p for p in old["paths"]}
    families = {rid: family for family, ids in FAMILIES.items() for rid in ids}
    require(len(paths) == len(old["paths"]) and paths.keys() == families.keys()
            and all(paths[rid]["family"] == family for rid, family in families.items())
            and tuple(f["family"] for f in old["folds"]) == native.FAMILIES,
            "Unexpected M3D-03 paths or fold order")

    features = {rid: native.states({k: p[k] for k in ("id", "s", "static", "couplings")})
                for rid, p in paths.items()}
    shuffle = {rid: x["shuffle"][..., -1].tolist() for rid, x in features.items()}
    require(encode(shuffle) == encode(old["shuffle"]), "Shuffle replay mismatch")

    def stack(ids, arm):
        return np.concatenate([features[rid][arm].reshape(-1, 2, 5) for rid in ids])

    for i, fold in enumerate(old["folds"]):
        family, train, test = fold["family"], fold["train"], fold["test"]
        require(fold["seed"] == native.SEED + i
                and train == [rid for rid in paths if families[rid] != family]
                and test == [rid for rid in paths if families[rid] == family],
                f"Family split, seed or row order mismatch {family}")
        diagnostics = fold["diagnostics"]
        require(set(diagnostics) == set(native.ARMS) and set(fold["predictions"]) == set(METHODS)
                and diagnostics["live"]["anchors"] == diagnostics["swap"]["anchors"],
                f"Incomplete grid or moved swap anchors {family}")
        y_train = np.concatenate([native.labels(paths[rid]).ravel() for rid in train])
        matrices = {}
        for arm in (reversed(native.ARMS) if reverse else native.ARMS):
            # Amendment 1 swaps query traces only. Keep the original live reference bath.
            ref = stack(train, "live" if arm == "swap" else arm)
            out = _replay_arm(ref, stack(test, arm), fold["seed"], arm, diagnostics[arm])
            for name, matrix in out.items():
                key = f"{arm}/{name}"
                vote = native.neighbors(matrix, y_train)
                expected = fold["predictions"][key]
                require(set(expected) == set(test)
                        and encode(vote.reshape(-1, 2).tolist()) ==
                        encode([pair for rid in test for pair in expected[rid]]),
                        f"Hard vote replay mismatch {family} {key}")
                matrices[key] = matrix
        yield fold, matrices, y_train
