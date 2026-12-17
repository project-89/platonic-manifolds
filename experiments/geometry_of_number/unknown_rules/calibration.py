"""Post-run exact combinatorial reference, separate from the locked verdict."""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[3] / "results/geometry_of_number/unknown_rules"
BUDGETS = [1, 4, 6, 8, 12, 16, 17]


def rank_laws(d):
    # n distinct rows, affine dimension r. Exactly 2**r - n unseen points
    # are in their affine span. Any other point increases rank by one.
    size = 2**d
    mass = {0: Fraction(1)}
    for n in range(1, size+1):
        yield mass
        if n == size:
            return
        nxt = Counter()
        for r, p in mass.items():
            keep = Fraction(2**r-n, size-n)
            if keep:
                nxt[r] += p*keep
            if keep < 1:
                nxt[r+1] += p*(1-keep)
        if sum(nxt.values()) != 1:
            raise ValueError("probability mass")
        mass = nxt


def small_check():
    # Enumerate subsets and directly count parity tests, including the empty one.
    for d in (2, 3):
        values = range(2**d)
        for n, law in enumerate(rank_laws(d), 1):
            hist = Counter()
            for subset in combinations(values, n):
                count = sum(all(((i & column).bit_count() % 2) ==
                                ((subset[0] & column).bit_count() % 2) for i in subset)
                            for column in values)
                hist[count] += 1
            if {k: Fraction(v, sum(hist.values())) for k, v in hist.items()} != {
                    2**(d-r): p for r, p in law.items()}:
                raise ValueError("small cube check")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    small_check()
    out = {"tier": "ALGEBRAIC IDENTITY", "timing": "post-run", "distributions": {}}
    for name, d in [("free", 6), ("tags", 5)]:
        out["distributions"][name] = {
            str(n): {str(2**(6-r)-1): str(p) for r, p in ranks.items()}
            for n, ranks in enumerate(rank_laws(d), 1) if n in BUDGETS}
    results = json.dumps(out, sort_keys=True, indent=2)+"\n"
    path = FOLDER/"calibration.json"
    if args.write:
        path.write_text(results)
    if results != path.read_text():
        raise ValueError("calibration")
    print("PASS exact rank reference, independently enumerated small cubes")


if __name__ == "__main__":
    main()
