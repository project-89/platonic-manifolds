"""Independent Lean 4 kernel checker and receipt verifier for LargeEmergent2DSheet.lean (Experiment R-J18)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "LargeEmergent2DSheet.lean"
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
    "Foundation/Rung0_Substrate/MaxwellOrganogenesisAndScaleLaws.lean",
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
        raise RuntimeError("No public declarations found")
    probe = src + "\n" + "\n".join(f"#print axioms Platonic.LargeEmergent2DSheet.{d}" for d in decls) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckLargeEmergent2DSheet.lean"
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
    expected = {f"Platonic.LargeEmergent2DSheet.{d}" for d in decls}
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
            "R-J18 (Large Emergent Living 2D Sheets: Instantaneous Subcritical CLR Drift on "
            "Frustrated Plaquettes, Conformal 2D Scale Invariance, Noise-Unit Independence, "
            "Scalar Ranking Inversion & the O(1/L^2) Nonlocal Shortcut Bound) formal proofs on Foundation "
            "e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8 unifying Module 92 "
            "(AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff) and Rung-0 "
            "MaxwellOrganogenesisAndScaleLaws (exact algebraic, calculus, and ODE-envelope laws "
            "under stated premises, distinct from finite-size numerical simulations): "
            "(1) r_eff = 5 supercritical bulk equilibrium existence-uniqueness and cos(pi/4) = sqrt(2)/2 < 4/5 "
            "as well as cos(13/20) < 4/5; "
            "(2) unbroken deductive chain from any unwrapped frustrated plaquette (|d_i| <= pi, "
            "13/5 <= |circulation|, covering every simulated seam plaquette with 2*A0 >= 2.96) "
            "to instantaneously negative Foundation.CLR drift clrDrift eta 5 (cos d_i) k < 0 on at least "
            "one edge (sustained full-seam severing is measured numerically in Gates 2-4); "
            "(3) exact discrete gradient gauge A = d chi zero plaquette curl and zero-mismatch phase lift; "
            "(4) 2D homogeneous square-tile conformal scale invariance K* < G_hom^(2D)(b) <= 2*K* vs 1D O(1/b); "
            "(5) exact 2D spanning-seam Schur-to-Rigid gain (b-1)/(1+(b-2)*(K_s/K*)) for K_s in (0, K*) "
            "identical in absolute and relative units, composed with Module 92 logarithmic-time living "
            "decoupling under constant subcritical alignment c; "
            "(6) 2D fixed-absolute noise-unit equivalence sigma_abs/G_hom^(2D)(b) < sigma_abs/K* vs 1D linear blowup; "
            "(7) algebraic quotient and monotonicity identity for the continuum 2D slit-dipole ansatz "
            "definitions dG_schur = (pi/4)*(ell/L)^2*K* and dG_rigid = (ell/L^2)*K*; "
            "(8) scalar ranking-inversion lemma under hypotheses G_d0 < G_hom and G_fT < G_dT; "
            "(9) scalar mean-field identities c = 1/(1-alpha) and cosh(mu) = 1/(1-alpha) for "
            "g_s = (1-alpha)*K*, g_p = 2*alpha*K*, plus exact non-asymptotic O(1/L^2) bound "
            "0 < 1 - 1/cosh(u/L) <= u^2/(2*L^2); and "
            "(10) direct joint Foundation Module 92 + MaxwellOrganogenesisAndScaleLaws bridge."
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
    else:
        if RECEIPT.exists():
            stored = json.loads(RECEIPT.read_text())
            if stored != receipt:
                raise RuntimeError("Stored receipt.json does not match fresh Lean verification.")
    print(f"VERIFIED {len(receipt['dependencies'])} declarations, 0 sorry, standard axioms only.")


if __name__ == "__main__":
    main()
