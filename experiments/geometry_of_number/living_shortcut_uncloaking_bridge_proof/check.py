"""Independent Lean 4 kernel checker and receipt verifier for LivingShortcutUncloakingBridge.lean (Experiment R-J19)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "LivingShortcutUncloakingBridge.lean"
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
    probe = src + "\n" + "\n".join(
        f"#print axioms Platonic.LivingShortcutUncloakingBridge.{d}" for d in decls
    ) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckLivingShortcutUncloakingBridge.lean"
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
    expected = {f"Platonic.LivingShortcutUncloakingBridge.{d}" for d in decls}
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
            "R-J19 (Living-Shortcut Self-Uncloaking Bridge: Arbitrary-Graph JointCoherenceAscent, "
            "Two-Sided Timescale-Competition Separatrix, O(1) vs O(1/L^2) Tolerance Separation, "
            "Two-Block Spectral Cleavage & Three-Regime 2D Noise-Model SNR Laws) formal proofs on "
            "Foundation e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8 (exact algebraic, calculus, and "
            "mean-field ODE laws under stated premises, distinct from spatially inhomogeneous "
            "numerical simulations): "
            "(1) time-rescaled arbitrary-BondGraph JointCoherenceAscent with zero external work; "
            "(2) obtuse-phase (cos <= 0) CLR exponential decay upper bound exp(-(2*eta_K/r)*t); "
            "(3) universal CLR decay floor exp(-eta_K*(1/2 + 2/r)*t) via 0 < R0(K) < K/2; "
            "(4) conservative O(1) collective two-domain sufficient survival bound "
            "d_eff < (eta_K/eta_th)*(phi_0 - pi/2)/(r*K_0) guaranteeing phi(t) > pi/2 and "
            "exponential decay of K(t) for all t in [0, T]; "
            "(5) conservative O(eta_K/eta_th) opposite-world sufficient merger bound guaranteeing "
            "exists t_1 in [0, t_*] with phi(t_1) < phi_crit and K(t_1) >= K_0/2 (subsequent "
            "healing and mergers inside the analytic gap are measured numerically); "
            "(6) quadratic Omega(L^2) tolerance separation between O(1) d_living and O(1/L^2) "
            "frozen screening density 1 - 1/cosh(u/L); "
            "(7) subcritical decoy healing at r_eff = 5 for |Delta phi| <= 9/20 (0.45 rad) via "
            "cos(9/20) > 4/5; "
            "(8) two-block spectral cleavage Rayleigh quotient identity and Courant-Fischer "
            "lambda_2 <= (2/M)*sum_{cross} w_e <= 2*d_cross*eps bound; "
            "(9) exact algebraic SNR quotients for equal coarse readout (O(1) vs O(1/L)) and "
            "multiplicative per-bond noise (O(L) vs O(1)), plus exact Kirchhoff O(1/L) drop "
            "saturation under positive additive-noise clipping k_floor > 0; and "
            "(10) direct joint Foundation Module 92 + MaxwellOrganogenesisAndScaleLaws + "
            "JointCoherenceAscent bridge."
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
