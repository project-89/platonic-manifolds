"""Post hoc M3D-08 accounting for forecast size and signed agreement.

Use existing primary-map predictions only. No placement, new shuffle,
label fit or new decision. Write a supplemental JSON object to stdout.
"""

import gzip
import json
from hashlib import sha256

import numpy as np

from .adapter import require
from .insertion_run import FOLDER
from .native_run import TIER, check, encode
from .transition_summary import TARGETS


def account(raw):
    y = np.asarray(raw["targets"]).reshape(2, 19, 2, 2)
    floor = np.mean(((y[:, :, 0]-y[:, :, 1])/2)**2, axis=1)

    def terms(stage):
        pred = np.asarray(stage["pred"]).reshape(y.shape)
        def normalized(a):
            return a.mean((1, 2)) / floor
        base = normalized(y*y)
        size = normalized(pred*pred)
        agreement = normalized(2*pred*y)
        total = normalized((y-pred)**2)
        require(np.max(abs(base + size - agreement - total)) < 1e-12, "Accounting drift")
        rows = dict(zero=base, size=size, agreement=agreement, loss=total)
        return {name: {k: dict(R3=float(v[0, j]), R6=float(v[1, j]), family=float(v[:, j].mean()))
                       for k, v in rows.items()} for j, name in enumerate(TARGETS)}

    return {key: dict(initial=terms(arm["stages"][0]), final=terms(arm["stages"][-1]),
                      shuffled=terms(arm["controls"]["shuffled"])) for key, arm in raw["arms"].items()}


if __name__ == "__main__":
    check(FOLDER)
    data = (FOLDER / "d16_one.json.gz").read_bytes()
    out = dict(tier=TIER, post_hoc=True, source_sha256=sha256(data).hexdigest(),
               terms=account(json.loads(gzip.decompress(data))))
    print(encode(out).decode(), end="")
