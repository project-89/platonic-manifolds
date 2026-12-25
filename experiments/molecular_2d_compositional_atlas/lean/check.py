"""Kernel-check CompositionalAtlas.lean against a prebuilt Foundation checkout."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--foundation", type=Path, required=True, help="Path to prebuilt foundation checkout")
    ap.add_argument("--out", type=Path, help="Write a fresh receipt instead of checking receipt.json")
    args = ap.parse_args()

    fnd = args.foundation.resolve()
    src = HERE / "CompositionalAtlas.lean"
    body = src.read_text()
    names = ["Molecular2D." + n for n in re.findall(r"^theorem (\w+)", body, re.M)]
    if not names:
        raise RuntimeError("No theorems found in CompositionalAtlas.lean")

    cmd_src = body + "\n" + "".join(f"#print axioms {n}\n" for n in names)
    proc = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        input=cmd_src,
        text=True,
        capture_output=True,
        cwd=fnd,
        check=True,
    )
    deps: dict[str, list[str]] = {}
    for line in proc.stdout.splitlines():
        m = re.match(r"^'(\S+)' depends on axioms: \[(.*)\]$", line.strip())
        if m:
            deps[m.group(1)] = [a.strip() for a in m.group(2).split(",") if a.strip()]
        m2 = re.match(r"^'(\S+)' does not depend on any axioms$", line.strip())
        if m2:
            deps[m2.group(1)] = []
    if set(deps.keys()) != set(names):
        raise RuntimeError(f"Missing axiom outputs: {sorted(set(names) - set(deps.keys()))}")
    for k, ax in deps.items():
        if not set(ax) <= ALLOWED_AXIOMS:
            raise RuntimeError(f"Disallowed axioms in {k}: {ax}")

    fnd_commit = subprocess.check_output(["git", "-C", str(fnd), "rev-parse", "HEAD"], text=True).strip()
    record = {
        "tier": "PROVEN (Lean 4)",
        "foundation": fnd_commit,
        "toolchain": (fnd / "lean-toolchain").read_text().strip(),
        "proofs": {
            "sha256": sha256(src.read_bytes()).hexdigest(),
            "dependencies": deps,
        },
    }
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        saved = json.loads((HERE / "receipt.json").read_text())
        if saved["proofs"] != record["proofs"] or saved["tier"] != record["tier"]:
            raise RuntimeError("CompositionalAtlas.lean proof receipt mismatch")
    print(f"PASS {len(deps)} declarations in CompositionalAtlas.lean (0 sorry, standard axioms only)")


if __name__ == "__main__":
    main()
