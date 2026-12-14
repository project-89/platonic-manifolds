"""Check pinned upstream Lean proofs against their registries and receipts.

Run with Python 3.10+ and Lean from the pinned toolchains. Supply prebuilt
worktrees via --foundation, --core and --core-foundation if needed. No Lake
builds or network access. Default compares upstream.json, --write records it.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FOUNDATION = "6c11e65e3b7e018e47bd25559e6f657146140a76"
CORE = "fe6cf40cce1350e2a32bbe45a7728be5f73e0b25"
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, why):
    if not ok:
        raise SystemExit(why)


def check_pin(path, revision, sources):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True)
    require(head.strip() == revision, f"Expected {revision} in {path.name}")
    subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD", "--", *sources],
                   cwd=path, check=True)


def dependencies(log):
    pattern = r"'([.\w]+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)"
    return {name: [x.strip() for x in basis.split(",") if x.strip()]
            for name, basis in re.findall(pattern, log)}


def lean(cwd, foundation, source, names):
    # Resolve only local, already built dependencies. No outputs in upstream trees.
    paths = [foundation / ".lake/build/lib/lean"]
    paths.extend(sorted(foundation.glob(".lake/packages/*/.lake/build/lib/lean")))
    if cwd != foundation:
        paths.insert(0, cwd / "target/lean")
    env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, paths)))
    out = subprocess.run(["lean", "--stdin"], input=source, cwd=cwd, env=env, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    require(out.returncode == 0 and "warning:" not in out.stdout, out.stdout)
    found = dependencies(out.stdout)
    require(found.keys() == names, f"Missing or extra declarations: {names ^ found.keys()}")
    for name, axioms in found.items():
        require(set(axioms) <= ALLOWED, f"{name} uses unexpected axioms {axioms}")
    return found


def foundation_checks(f):
    source = HERE / "Upstream.lean"
    text = source.read_text()
    expected = set(re.findall(r"^#print axioms (\S+)", text, re.M))
    brief = (ROOT / "docs/PLATONIC_FOLLOW_UPS.md").read_text()
    cited = set(re.findall(r"^\| `([^\x60]+)` \| PROVEN", brief, re.M))
    require(len(cited) == 7 and cited <= {n.split(".", 2)[2] for n in expected},
            "Check the seven PLATONIC_FOLLOW_UPS citations")
    files = {}
    for module in re.findall(r"^import (\S+)", text, re.M):
        path = module.replace(".", "/") + ".lean"
        body = (f / path).read_text()
        namespace = re.search(r"^namespace (Foundation\.\S+)", body, re.M)[1]
        for name in re.findall(r"^theorem (\w+)", body, re.M):
            files[f"{namespace}.{name}"] = path

    # Read the four fixed fields in the pinned gen_views output.
    registry = f / "generated/registry.yaml"
    blocks = registry.read_text().split("  - decl: ")[1:]
    nodes = {block.splitlines()[0]: block for block in blocks}
    require(expected <= files.keys() & nodes.keys(), "Declaration absent in source or registry")
    found = lean(f, f, text, expected)
    proofs = {}
    for name, basis in found.items():
        node = nodes[name]
        require("    kind: proven\n" in node and "    sorry: false\n" in node
                and f"    axiom_basis: [{', '.join(basis)}]\n" in node, name)
        proofs.setdefault(files[name], {})[name] = basis
    return {"commit": FOUNDATION, "registry_sha256": sha(registry),
            "upstream_lean_sha256": sha(source), "brief_declarations": sorted(cited),
            "count": len(found), "proofs": proofs}


def core_checks(core, f, pin):
    architecture = json.loads((core / "architecture.json").read_text())
    receipts = ["reflection/verification.json", "reflection/d2/verification.json"]
    first, second = [json.loads((core / p).read_text()) for p in receipts]
    require(first["foundation"] == second["foundation"] == pin, "Core pin mismatch")
    archived = {"lean/Reflection.lean": {
        "sha256": first["proof_source_sha256"],
        "dependencies": dependencies("\n".join(first["reflection_dependencies"]))},
        **second["proofs"]}
    modules = ("AnchorRecovery", "HistoryAddress", "Reflection",
               "ChiralSurvival", "ProbeSeparation")
    files = {}
    for module in modules:
        group, ns = ("lag", "Lag") if module == "ChiralSurvival" else ("visits", "Visit")
        src = f"lean/{module}.lean"
        names = re.findall(r"^#print axioms (\w+)", (core / src).read_text(), re.M)
        require(set(names) == set(architecture[group]["proofs"][module]), src)
        files[src] = [f"Coherence.{ns}.{n}" for n in names]
    names = {n for group in files.values() for n in group}
    text = "".join(f"import {m}\n" for m in modules)
    text += "".join(f"#print axioms {n}\n" for n in sorted(names))
    found = lean(core, f, text, names)
    proofs = {}
    for src, declarations in files.items():
        entry = {"sha256": sha(core / src),
                 "dependencies": {n: found[n] for n in declarations}}
        if src in archived:
            require(entry == archived[src], f"Core receipt mismatch for {src}")
        proofs[src] = entry
    return {"commit": CORE, "foundation": pin,
            "architecture_sha256": sha(core / "architecture.json"),
            "receipt_sha256": {p: sha(core / p) for p in receipts},
            "receipt_matched_sources": sorted(archived),
            "count": sum(len(p["dependencies"]) for p in proofs.values()), "proofs": proofs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation", type=Path, default=ROOT.parent / "wt-foundation-rung23")
    parser.add_argument("--core", type=Path, default=ROOT.parent / "wt-organism-bridge")
    parser.add_argument("--core-foundation", type=Path, default=ROOT.parent / "foundation")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    f, core, cf = args.foundation.resolve(), args.core.resolve(), args.core_foundation.resolve()
    sources = ["Foundation", "Foundation.lean", "generated/registry.yaml",
               "lean-toolchain", "lake-manifest.json"]
    check_pin(f, FOUNDATION, sources)
    check_pin(core, CORE, ["lean", "foundation.rev", "lean-toolchain", "architecture.json",
                           "reflection/verification.json", "reflection/d2/verification.json"])
    pin = (core / "foundation.rev").read_text().strip()
    check_pin(cf, pin, sources)
    toolchains = {(path / "lean-toolchain").read_text().strip() for path in (f, cf, core)}
    require(len(toolchains) == 1, "Mismatched Lean toolchains")
    with ThreadPoolExecutor(max_workers=2) as workers:
        upstream = workers.submit(foundation_checks, f)
        checks = core_checks(core, cf, pin)
    result = {"tier": "PROVEN (Lean 4)", "toolchain": toolchains.pop(),
              "scope": "Axiom checks on prebuilt Foundation and Core imports with pinned source checks. "
                       "No molecular prediction or runtime equivalence claim.",
              "foundation": upstream.result(), "core": checks}
    data = json.dumps(result, indent=2, sort_keys=True) + "\n"
    target = HERE / "upstream.json"
    if args.write:
        target.write_text(data)
    else:
        require(target.read_text() == data, "Mismatch with upstream.json")
    print(f"PASS {result['foundation']['count']} Foundation and {checks['count']} Core declarations")


if __name__ == "__main__":
    main()
