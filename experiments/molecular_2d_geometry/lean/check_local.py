"""Kernel-check every molecular theorem, recording standard transitive axiom dependencies."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

from check_upstream import FOUNDATION, HERE, ROOT, check_pin, lean, require, sha


def check(foundation, source):
    body = source.read_text()
    names = ["Molecular2D." + n for n in re.findall(r"^theorem (\w+)", body, re.M)]
    require(bool(names), f"No molecular theorems in {source.name}")
    commands = body + "\n" + "".join(f"#print axioms {n}\n" for n in names)
    verified = lean(foundation, foundation, commands, set(names))
    return {"sha256": sha(source), "dependencies": verified}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--foundation", type=Path, default=ROOT.parent / "wt-foundation-rung23")
    ap.add_argument("--out", type=Path, help="Record to a new file instead of comparing")
    args = ap.parse_args()
    foundation = args.foundation.resolve()
    check_pin(foundation, FOUNDATION, ["Foundation", "Foundation.lean", "lean-toolchain",
                                      "lake-manifest.json", "AXIOM_ALLOWLIST.txt"])
    sources = sorted(p for p in HERE.glob("*.lean") if p.name != "Upstream.lean")
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = {p.name: workers.submit(check, foundation, p) for p in sources}
    proofs = {name: job.result() for name, job in jobs.items()}
    count = sum(len(p["dependencies"]) for p in proofs.values())
    result = dict(tier="PROVEN (Lean 4)", foundation=FOUNDATION, count=count,
                  toolchain=(foundation / "lean-toolchain").read_text().strip(), proofs=proofs)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        with args.out.open("x") as f:
            f.write(text)
    else:
        require((HERE / "local.json").read_text() == text, "Proof receipt changed")
    print(f"PASS {count} molecular declarations in {len(sources)} modules")


if __name__ == "__main__":
    main()
