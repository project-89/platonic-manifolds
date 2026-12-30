"""Independent Lean 4 kernel checker and receipt verifier for RecursiveMultilevelHandoff.lean (Experiment MS-3)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "RecursiveMultilevelHandoff.lean"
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
    probe = src + "\n" + "\n".join(f"#print axioms Platonic.RecursiveMultilevelHandoff.{d}" for d in decls) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckRecursiveMultilevelHandoff.lean"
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
    expected = {f"Platonic.RecursiveMultilevelHandoff.{d}" for d in decls}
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
            "MS-3 (Recursive Multi-Level Living Wave Hierarchy, Heterogeneous Media Interface Refraction, "
            "Compounding Kinetic-Injection Stability & Super-Block Compression) formal proofs on Foundation "
            "e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8 (exact analytical, variational, spectral, and "
            "living-CLR laws under stated mathematical premises, distinct from finite-lattice numerical "
            "simulations): (1) generalized multi-level heterogeneous Kirchhoff series conductance positivity, "
            "exact uniform linear-ramp flux invariance g_eff * (s_p + s_q)/2 = J across arbitrary L0/L1/L2 "
            "seams, L0-L0 microscopic reduction, and exact heterogeneous harmonic-mean flux continuity; "
            "(2) exact discrete Newton's 3rd law momentum conservation on arbitrary multi-level partition trees; "
            "(3) exact 2-stage recursive L2->L1->L0 momentum conservation and 3-term orthogonal Pythagorean "
            "kinetic-energy ladder proving strict compounding kinetic injection T_L2 < T_L1 < T_L0 vs exact "
            "recursive kinetic neutrality T_L0 = T_L2; (4) weighted heterogeneous discrete Kirchhoff variational "
            "uniqueness and strict global optimality for arbitrary positive stiffness profiles J; (5) exact "
            "recovery of piecewise-linear constant-flux refracted waves across 2-medium interfaces with exact "
            "closed-form positive unweighted harmonic penalty (m*n*(J_A - J_B)^2)/(2*(m+n)^2*(m*J_B+n*J_A))*Delta^2; "
            "(6) heterogeneous wave-speed contrast, Snell normal-bending refraction, and exact Fresnel energy-flux "
            "conservation R^2 + (Z_B/Z_A)*T^2 = 1; (7) heterogeneous multi-level living free-capital Lyapunov "
            "balance L'(t) = gamma sum m_c v_c^2 + eta sum w_e g_clr^2 >= 0 and undamped Hamiltonian limit; "
            "(8) 3-level adaptive tree mass conservation, [1/b^4, 1] active DOF compression bounds, and strict "
            "L1->L2 super-block compression gain; (9) heterogeneous living CliffordCLR interface bond-bruising "
            "law on both sides of a stiffness jump vs zero frozen drift; and (10) exact match of MS-3 "
            "multilevelConductance to Foundation Module 92 kirchhoffSeriesConductance plus intensive CLR fidelity "
            "and Rung-0 Maxwell timescale hierarchy bridge."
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
