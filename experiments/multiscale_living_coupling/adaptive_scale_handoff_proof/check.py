"""Independent Lean 4 kernel checker and receipt verifier for AdaptiveScaleHandoff.lean (Experiment MS-1)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "AdaptiveScaleHandoff.lean"
RECEIPT = HERE / "receipt.json"
REQUIRED_FOUNDATION = "e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8"
UPSTREAM_FILES = (
    "lean-toolchain",
    "lake-manifest.json",
    "Foundation/Rung0_Substrate/Bessel.lean",
    "Foundation/Rung0_Substrate/CLR.lean",
    "Foundation/Rung0_Substrate/JointCoherenceAscent.lean",
    "Foundation/Rung0_Substrate/JointCoherenceConvergence.lean",
    "Foundation/Rung0_Substrate/SettledLattice.lean",
    "Foundation/Rung0_Substrate/CliffordMotherPrimitive.lean",
    "Foundation/Rung0_Substrate/MaxwellOrganogenesisAndScaleLaws.lean",
    "Foundation/Rung2_Matter_3D/UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds.lean",
    "Foundation/Rung2_Matter_3D/AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff.lean",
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
    probe = src + "\n" + "\n".join(f"#print axioms Platonic.AdaptiveScaleHandoff.{d}" for d in decls) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckAdaptiveScaleHandoff.lean"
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
    expected = {f"Platonic.AdaptiveScaleHandoff.{d}" for d in decls}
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
            "MS-1 (Bidirectional Living Adaptive Scale-Coupling, Kirchhoff Harmonic Lifting, "
            "Coordinate-Blind Intrinsic Organogenesis & the Locality-to-Expander Self-Diagnostic Horizon) "
            "formal proofs on Foundation e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8 (exact algebraic, "
            "topological, variational, and living-CLR scale-handoff laws under stated mathematical "
            "premises, distinct from empirical finite-lattice simulations): (1) exact Kirchhoff harmonic "
            "lift unique minimizer and rigid-seam shock excess ((b-1)/b)*(K/2)*Delta^2; (2) strict "
            "nonlinear XY cosine energy superiority of Kirchhoff lift over rigid-seam lift on "
            "0 < |Delta| <= pi/2; (3) exact discrete topological winding conservation under the "
            "angular trigger |d| < pi/b and -1 branch-cut escape threshold at pi + eps; (4) exact "
            "bidirectional merge internal energy defect 1 - R_S^2, unit-rotor merge MSE 2(1 - R_S), "
            "and zero-shock R_S = 1 equilibrium limit; (5) coordinate-blind permutation equivariance "
            "of intrinsic CLR clusters plus interleaved scramble collapse witness (R_coord = 0 vs "
            "R_intrinsic = 1); (6) living CliffordCLR adversarial cross-link exponential starvation "
            "and unique positive intra-domain equilibrium via Foundation Module 92; (7) small-world "
            "rewiring coherence horizon R_S = 1 - p and guaranteed zero-silent-failure self-diagnostic "
            "trigger; (8) Lipschitz adaptive split/merge hysteresis minimum dwell-time zero-chatter law; "
            "(9) direct Foundation Module 92 Kirchhoff conductance, intensive 3-term drift fidelity, and "
            "basin-retaining shadowing bridge; and (10) component J+M orthogonality, r_c = 4 threshold, "
            "and Maxwell equal-block coarse-graining timescale-hierarchy bridge."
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
