"""Post hoc bound on what the sealed HCN fold can predict without changing the readout."""

from fractions import Fraction
import gzip
import json

from .adapter import digest, require
from .native_run import TIER, check, encode
from .response_run import FOLDER
from .response_sign import OUT


def diagnostic():
    check(FOLDER)
    check(OUT)
    summary = json.loads((FOLDER / "summary.json").read_bytes())["force"]
    maps = json.loads(gzip.decompress((FOLDER / "maps.json.gz").read_bytes()))["data"]["folds"]
    targets = {i: Fraction(y) for g in summary["groups"].values()
               for i, y in zip(g["ids"], g["target"], strict=True)}
    fold, cases = maps["HCN"], summary["groups"]["HCN"]
    y = [targets[i] for i in fold["train"]]
    n = len(y)
    mu = sum(y)/n
    ss = sum((v-mu)**2 for v in y)
    require(n == 15 and mu >= Fraction(8, 100) and ss <= Fraction(106, 1000), "Label premise failed")
    # Normalize the stored binary64 values exactly as rationals for the local theorem.
    squares, errors, votes = [], [], []
    for arm, block in fold["arms"].items():
        for method, rows in block["weights"].items():
            predicted = cases["predictions"][arm+"/"+method]
            for raw, p in zip(rows, predicted, strict=True):
                vals = list(map(Fraction, raw))
                w = [v/sum(vals) for v in vals]
                squares.append(sum(v*v for v in w))
                vote = sum(a*b for a, b in zip(w, y, strict=True))
                errors.append(abs(vote-Fraction(p)))
                votes.append(vote)
    require(max(squares) <= Fraction(100001, 1000000) and min(votes) >= Fraction(205, 10000)
            and max(errors) < Fraction(1, 10**12), "Readout premise or bound failed")
    # Cauchy gives a tighter descriptive bound for exactly ten effective votes.
    var = ss/n
    tested = json.loads((OUT/"summary.json").read_bytes())["rows"]
    return dict(tier=TIER, supplementary=True, manifest=digest(FOLDER/"receipts.sha256"),
                basis_manifest=digest(OUT/"receipts.sha256"), references=n, votes=len(votes),
                mean=float(mu), centered_sum_squares=float(ss), min_label=float(min(y)),
                max_weight_squares=float(max(squares)), max_vote_error=float(max(errors)),
                min_prediction=float(min(votes)), floor=0.0205,
                cauchy_at_ten=float(mu) - float(var * Fraction(n-10, 10))**.5,
                negative_requires_effective_below=float(n*var/(var+mu*mu)),
                negative_targets=[i for i in fold["test"] if targets[i] < 0],
                negative_in_both=[i for i in fold["test"] if targets[i] < 0 and i in tested
                                  and tested[i]["large"]["sign"] == -1])


if __name__ == "__main__":
    print(encode(diagnostic()).decode(), end="")
