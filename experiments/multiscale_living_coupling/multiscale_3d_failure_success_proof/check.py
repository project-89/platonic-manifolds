"""Independent Lean 4 kernel checker and receipt verifier for MultiscaleFailureSuccessHandoff.lean (MS-4/MS-4B Failures -> MS-5 Success Design)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "MultiscaleFailureSuccessHandoff.lean"
RECEIPT = HERE / "receipt.json"
REQUIRED_FOUNDATION = "9e20029718ac767e61c6493925d8ace924d93462"
UPSTREAM_FILES = (
    "lean-toolchain",
    "lake-manifest.json",
    "Foundation/Rung0_Substrate/Bessel.lean",
    "Foundation/Rung0_Substrate/CLR.lean",
    "Foundation/Rung0_Substrate/JointCoherenceConvergence.lean",
    "Foundation/Rung0_Substrate/SettledLattice.lean",
    "Foundation/Rung0_Substrate/CliffordMotherPrimitive.lean",
    "Foundation/Rung2_Matter_3D/UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds.lean",
    "Foundation/Rung2_Matter_3D/AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff.lean",
)
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_foundation(foundation: Path):
    head = subprocess.check_output(["git", "-C", str(foundation), "rev-parse", "HEAD"]).decode().strip()
    anc = subprocess.run(
        ["git", "-C", str(foundation), "merge-base", "--is-ancestor", REQUIRED_FOUNDATION, head],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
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
    if not decls:
        raise RuntimeError("No declarations found")
    probe = src + "\n" + "\n".join(
        f"#print axioms Platonic.MultiscaleFailureSuccessHandoff.{d}" for d in decls
    ) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckMultiscaleFailureSuccessHandoff.lean"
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
    expected = {f"Platonic.MultiscaleFailureSuccessHandoff.{d}" for d in decls}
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
            "Analytical Failure-Obstruction & Success-Design Theorems on Foundation >= "
            "9e20029718ac767e61c6493925d8ace924d93462 (10 public theorems, 0 sorry, standard axioms only; "
            "exact analytical mechanisms under stated hypotheses, distinct from full nonlinear 3D PDE rollouts "
            "which require separate empirical verification): "
            "(1) Single-mode harmonic Velocity-Verlet exact shadow-Hamiltonian invariance and unnormalized "
            "absolute energy-drift obstruction (arbitrarily large 1-step drift for any fixed h, omega, epsilon); "
            "(2) Harmonic uniform all-time relative energy bound h^2*omega^2/(4 - h^2*omega^2) and sufficient "
            "step-size prescription for any relative tolerance epsilon_rel; "
            "(3) Exact L1-split/L0-merge predicate exclusion under pinned L0 support and quiet L1 blocks, plus "
            "an independent per-bond quadratic-energy gradient ceiling (distinct from simulator L2 transitions); "
            "(4) 1D unwrapped discrete-slope pigeonhole crossing plus exact momentum conservation and "
            "within-block variance kinetic-energy dissipation on mean-velocity merge; "
            "(5) Finite-horizon CLR healing impossibility under bounded rate, exact Foundation.Bessel "
            "stiffness bound log(I_0(K)) <= K^2/4, and double-rate exponential stiffness collapse under "
            "fast plasticity during misaligned unwinding; "
            "(6) Sufficient (non-maximal) two-sided admissible living-plasticity interval (eta_min, eta_max) "
            "under assumed two-phase differential inequalities; "
            "(7) Exact discrete causal light-cone indistinguishability for any local nearest-neighbor "
            "update across radius-D matched neighborhoods; "
            "(8) Parametric D-layer ring pure-gauge return field vs flat additive H^1 Wilson sheet (for "
            "2*D < L), exact agreement on symmetric ring ball of radius D - 1, and earliest possible "
            "causal influence bound (>= D steps; actual empirical onset ordering remains an empirical hypothesis); "
            "(9) Exact active-DOF counting identity, strict monotonicity, and compression cap inversion "
            "in terms of refined L0 block count m (mapping rewiring density p -> m(p) is empirical); "
            "(10) Direct Foundation CLR equality, strict log(I_0(K)) < K^2/4, survival wall 4/r, and "
            "explicit Module 92 Kirchhoff definition unfolding."
        ),
        dependencies=dict(sorted(deps.items())),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--foundation", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    receipt = verify(args.foundation)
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
