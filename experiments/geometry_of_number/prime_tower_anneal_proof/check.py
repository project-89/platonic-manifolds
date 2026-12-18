"""Independent Lean 4 kernel checker and receipt verifier for PrimeTowerAnneal.lean."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "PrimeTowerAnneal.lean"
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
    probe = src + "\n" + "\n".join(f"#print axioms Platonic.PrimeTowerAnneal.{d}" for d in decls) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckPrimeTowerAnneal.lean"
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
    expected = {f"Platonic.PrimeTowerAnneal.{d}" for d in decls}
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
            "Sufficient quadratic fiber destabilization bound (gamma_d * p_C > D_i(K)) via "
            "twisted graph Laplacian degree bound and cluster pairwise-difference identity "
            "(without claiming a converse stability criterion or full constrained Hessian); "
            "compact hot-to-cold basin-annealing open-system first law (dF/dt = D_auto + W_gd_dot), "
            "interval [0, T] positivity discharge under bounded nonnegative mobility schedules, and "
            "nondecreasing capital (MonotoneOn) with zero explicit cooling work on [T_cool, T]; "
            "non-compact 2D conformal SL(2, R) scale-width derivative, broad-scale long-range "
            "capture dominance (d^2 > sigma_c * sigma_h), scale-cooling open-system first law "
            "(dF_conf/dt = D_auto + W_sigma_dot), interval [0, T] positivity, and nondecreasing "
            "post-cooling capital (MonotoneOn) with zero explicit cooling work; explicit 4x4 "
            "Z_5 doubling matrix det = -1 and SO(4) x O^-(4) block direct-sum det = -1 obstruction, "
            "orthogonal parity-lift embeddings O(4) -> SO(5) and SO(4) x O(4) -> SO(9), product-sphere "
            "fiber squared-norm invariance, nonnegative projected site/block-gauge dissipation terms, "
            "and unit-sphere embedding identity oldNormSq = 1/2 & newNormSq = 1/2 -> normSq = 1."
        ),
        dependencies=dict(sorted(deps.items())),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--foundation", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rec = verify(args.foundation)
    encoded = json.dumps(rec, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        with args.out.open("x") as handle:
            handle.write(encoded)
    else:
        saved = RECEIPT.read_text()
        if saved != encoded:
            raise RuntimeError("Receipt mismatch against verified Lean kernel output")
    print(f"PASS {len(rec['dependencies'])} Lean 4 declarations verified (0 sorry, standard axioms only)")


if __name__ == "__main__":
    main()
