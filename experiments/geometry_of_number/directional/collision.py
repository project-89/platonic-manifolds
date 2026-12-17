"""Post hoc only. Read four possible histories at one supplied site from their amplitudes."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ..living.run import encode, read
from ..living.study import require
from ..dimensions.study import PROBE

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2]/"results/geometry_of_number/directional"


def classify(value, centers):
    distances = np.abs(centers-value)
    winner = distances.argmin()
    if (distances == distances[winner]).sum() != 1:
        return -1, 0.
    # Nearest decision boundary is the nearest midpoint with any other class.
    other = np.delete(centers,winner)
    return int(winner), float(np.min(np.abs(value-(centers[winner]+other)/2)))


def inspect(root):
    design = read(root, "design")
    jobs = design["jobs"]
    table = design["table"]
    a,b,c = design["triangles"][0]
    require(table[a,b] == c, "supplied location")
    collision = np.flatnonzero(design["group"] == 4)
    require(len(collision) == 4 and np.all(jobs[collision,:2] == 0), "same cue")
    signs = list(product((1,-1),repeat=2))
    require(set(map(tuple,jobs[collision,2:])) == set(signs), "all signs")
    result = {"tier":"PRELIMINARY / EXPLORATORY", "timing":"post hoc", "waits":{}}
    for w in (0,32):
        record = read(root, f"live_{w}")
        pair = record["live_v"][collision,:,c]/np.sin(PROBE)**2
        require(np.array_equal(pair[:,0],pair[:,1]), "single physical read")
        # Form templates only from separate silent-slot histories. Each readout
        # uses the reset circulation law, with no two-write data in the centers.
        def lookup(early,late):
            hits = np.flatnonzero(np.all(jobs == [0,0,early,late],axis=1))
            require(len(hits)==1 and hits[0] >= len(design["group"]), "solitary index")
            return int(hits[0])

        def signal(early,late,checkpoint=15):
            k = record["K"][checkpoint,lookup(early,late)].reshape(table.shape)
            return float(k[a,b]-k[b,a]+k[b,c]-k[c,b]+k[c,a]-k[a,c])

        centers = np.array([signal(s,0)+signal(0,t)-signal(0,0) for s,t in signs])
        rows = []
        for index, value in zip(collision,pair[:,0]):
            winner, radius = classify(value,centers)
            label = tuple(int(i) for i in jobs[index,2:])
            prediction = signs[winner] if winner>=0 else None
            rows.append(dict(truth=label, observed=float(value), prediction=prediction,
                             hit=prediction==label, strict_radius=radius))
        baseline = record["K"][8,lookup(0,1)]
        require(np.ptp(baseline)==0., "uniform before second-only write")
        result["waits"][str(w)] = dict(labels=signs,centers=centers.tolist(),rows=rows,
            exact=sum(row["hit"] for row in rows),
            robust_at_001=sum(row["hit"] and row["strict_radius"]>.001 for row in rows),
            solitary_early=signal(1,0), solitary_late=signal(0,1),
            early_at_first_reset=signal(1,0,7), late_initial_strength=float(baseline[0]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    report = encode(inspect(RESULTS/"run"))
    dest = RESULTS/"collision.json"
    if args.write:
        dest.write_text(report)
    require(dest.read_text()==report, "collision report")
    print(report)
