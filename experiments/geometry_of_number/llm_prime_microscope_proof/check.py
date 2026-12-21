"""Independent Lean 4 kernel checker and receipt verifier for PlatonicPrimeMicroscope.lean (R-J2)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "PlatonicPrimeMicroscope.lean"
RECEIPT = HERE / "receipt.json"
REQUIRED_FOUNDATION = "18f6765b378fb3f6eda61cf53f9e10a4984bac7b"
UPSTREAM_FILES = (
    "lean-toolchain",
    "lake-manifest.json",
    "Foundation/Rung0_Substrate/Bessel.lean",
    "Foundation/Rung0_Substrate/CLR.lean",
    "Foundation/Rung0_Substrate/JointCoherenceAscent.lean",
    "Foundation/Rung0_Substrate/JointCoherenceAscentExtensions.lean",
    "Foundation/Rung0_Substrate/SettledLattice.lean",
    "Foundation/Rung0_Substrate/ZeroNNFrontierTheorems.lean",
    "Foundation/Rung0_Substrate/SpectralLoheNystromDuality.lean",
    "Foundation/Rung0_Substrate/FaithfulGaugeCoherenceCapital.lean",
)
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_foundation(foundation: Path):
    head = subprocess.check_output(["git", "-C", str(foundation), "rev-parse", "HEAD"]).decode().strip()
    if head != REQUIRED_FOUNDATION:
        raise RuntimeError(f"Foundation HEAD mismatch: {head} != {REQUIRED_FOUNDATION}")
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
    if not decls:
        raise RuntimeError("No declarations found")
    probe = src + "\n" + "\n".join(f"#print axioms Platonic.PrimeMicroscope.{d}" for d in decls) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckPlatonicPrimeMicroscope.lean"
        tmp_lean.write_text(probe)
        res = subprocess.run(
            ["lake", "env", "lean", str(tmp_lean)],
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
    expected = {f"Platonic.PrimeMicroscope.{d}" for d in decls}
    if set(deps.keys()) != expected:
        raise RuntimeError(f"Missing or extra declarations: {expected.symmetric_difference(deps.keys())}")
    return dict(
        tier="PROVEN (Lean 4)",
        proof=PROOF.name,
        sha256=sha256(PROOF),
        required_foundation=REQUIRED_FOUNDATION,
        lean_toolchain=toolchain,
        mathlib_rev=mathlib_rev,
        upstream_sha256=upstream,
        declaration_count=len(decls),
        declarations=decls,
        axioms_by_decl={k: deps[k] for k in sorted(deps)},
        sorry_count=0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--foundation",
        type=Path,
        default=HERE.parents[3] / "wt-foundation-faithful-capital",
        help="Path to clean Foundation worktree pinned to REQUIRED_FOUNDATION.",
    )
    ap.add_argument("--write-receipt", action="store_true")
    args = ap.parse_args()
    data = verify(args.foundation.resolve())
    if args.write_receipt:
        RECEIPT.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    else:
        if not RECEIPT.exists():
            raise RuntimeError(f"Missing receipt: {RECEIPT}")
        existing = json.loads(RECEIPT.read_text())
        if existing != data:
            raise RuntimeError("Receipt mismatch — regenerate with --write-receipt after intentional proof change.")
    print(f"VERIFIED {data['declaration_count']} declarations, 0 sorry, standard axioms only.")


if __name__ == "__main__":
    main()
