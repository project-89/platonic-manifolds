"""Independent Lean 4 kernel checker and receipt verifier for NonAbelianSymmetryComposition.lean (Experiment NA-1)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "NonAbelianSymmetryComposition.lean"
RECEIPT = HERE / "receipt.json"
REQUIRED_FOUNDATION = "1edaddf749056dc3d69cccabc2cad818e8217ea9"
UPSTREAM_FILES = (
    "lean-toolchain",
    "lake-manifest.json",
    "Foundation/Rung0_Substrate/Bessel.lean",
    "Foundation/Rung0_Substrate/CLR.lean",
    "Foundation/Rung0_Substrate/SettledLattice.lean",
    "Foundation/Rung0_Substrate/JointCoherenceAscent.lean",
    "Foundation/Rung0_Substrate/CliffordMotherPrimitive.lean",
    "Foundation/Rung0_Substrate/MultiHopCompositionObstruction.lean",
)
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_foundation(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    candidates = (
        HERE.parents[3] / "foundation",
        HERE.parents[3].parent / "coherence-lattice" / "foundation",
        Path.cwd() / "foundation",
        Path.cwd().parent / "foundation",
    )
    for cand in candidates:
        if (cand / "lake-manifest.json").exists() and (cand / "Foundation").is_dir():
            return cand.resolve()
    raise RuntimeError("Could not locate Foundation checkout automatically; pass --foundation <path>")


def check_foundation(foundation: Path):
    head = subprocess.check_output(["git", "-C", str(foundation), "rev-parse", "HEAD"]).decode().strip()
    anc = subprocess.run(
        ["git", "-C", str(foundation), "merge-base", "--is-ancestor", REQUIRED_FOUNDATION, head],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if anc.returncode != 0:
        raise RuntimeError(f"Foundation HEAD {head} does not contain required pin {REQUIRED_FOUNDATION}")
    porcelain = subprocess.check_output(
        ["git", "-C", str(foundation), "status", "--porcelain", "--", *UPSTREAM_FILES]
    ).decode().strip()
    if porcelain:
        raise RuntimeError(f"Dirty upstream Foundation files:\n{porcelain}")
    upstream = {name: sha256(foundation / name) for name in UPSTREAM_FILES}
    manifest = json.loads((foundation / "lake-manifest.json").read_text())
    mathlib_rev = next(p["rev"] for p in manifest["packages"] if p["name"] == "mathlib")
    toolchain = (foundation / "lean-toolchain").read_text().strip()
    return upstream, mathlib_rev, toolchain


def extract_decls(src: str):
    return re.findall(r"^(?:theorem|lemma)\s+([A-Za-z0-9_']+)", src, flags=re.M)


def verify(foundation: Path):
    upstream, mathlib_rev, toolchain = check_foundation(foundation)
    src = PROOF.read_text()
    decls = extract_decls(src)
    if len(decls) != 8:
        raise RuntimeError(f"Expected 8 public theorems, found {len(decls)}: {decls}")
    probe = src + "\n" + "\n".join(
        f"#print axioms Platonic.NonAbelianSymmetryComposition.{d}" for d in decls
    ) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckNonAbelianSymmetryComposition.lean"
        tmp_lean.write_text(probe)
        res = subprocess.run(
            ["lake", "env", "lean", "-DwarningAsError=true", str(tmp_lean)],
            cwd=str(foundation),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Lean check failed (rc={res.returncode}):\n{res.stdout}")
        out = res.stdout
    deps = {}
    for m in re.finditer(r"'([^']+)' depends on axioms: \[([^\]]*)\]", out, flags=re.S):
        name = m.group(1)
        axioms = [a.strip() for a in m.group(2).split(",") if a.strip()]
        bad = set(axioms) - ALLOWED_AXIOMS
        if bad:
            raise RuntimeError(f"Disallowed axioms on {name}: {bad}")
        deps[name] = axioms
    for m in re.finditer(r"'([^']+)' does not depend on any axioms", out):
        deps[m.group(1)] = []
    expected = {f"Platonic.NonAbelianSymmetryComposition.{d}" for d in decls}
    if set(deps.keys()) != expected:
        raise RuntimeError(f"Missing or extra declarations: {expected.symmetric_difference(deps.keys())}")
    return dict(
        tier="PROVEN (Lean 4)",
        proof=PROOF.name,
        sha256=sha256(PROOF),
        required_foundation=REQUIRED_FOUNDATION,
        toolchain=toolchain,
        mathlib=mathlib_rev,
        upstream_sha256=upstream,
        scope=(
            "Exact Non-Abelian Symmetry Discovery, Zero-Shot Multi-Hop & G2 Factored Composition, "
            "Global O(r) Gauge Invariance, Polar Procrustes Rotor Optimality, Joint Non-Abelian "
            "Coherence Ascent (dF/dt >= 0), Living CliffordCLR Corrupted-Bond Expulsion vs Clean "
            "Survival, Welch/Coset-Collapse Barrier, and Q8 SO(3) Dimensional Obstruction on "
            "Foundation >= 1edaddf749056dc3d69cccabc2cad818e8217ea9 (8 public theorems, 0 sorry, "
            "standard axioms only; exact analytical laws under stated premises, distinct from "
            "floating-point discretization, random-start crystallization, and empirical accuracy "
            "tested separately in Experiment NA-1)."
        ),
        dependencies=dict(sorted(deps.items())),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--foundation", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    foundation = resolve_foundation(args.foundation)
    receipt = verify(foundation)
    if args.out is not None:
        args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        print(f"WROTE {args.out}")
    else:
        saved = json.loads(RECEIPT.read_text())
        if saved != receipt:
            raise RuntimeError("receipt.json does not match live Lean verification")
    print(f"VERIFIED {len(receipt['dependencies'])} declarations, 0 sorry, standard axioms only")


if __name__ == "__main__":
    main()
