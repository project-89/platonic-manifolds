"""Independent Lean 4 kernel checker and receipt verifier for Multiscale3DWaveHandoff.lean (Experiment MS-4)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "Multiscale3DWaveHandoff.lean"
RECEIPT = HERE / "receipt.json"
REQUIRED_FOUNDATION = "9e20029718ac767e61c6493925d8ace924d93462"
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
    probe = src + "\n" + "\n".join(f"#print axioms Platonic.Multiscale3DWaveHandoff.{d}" for d in decls) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckMultiscale3DWaveHandoff.lean"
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
    expected = {f"Platonic.Multiscale3DWaveHandoff.{d}" for d in decls}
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
            "MS-4 (3D Volumetric Multi-Level Living Wave Handoff, Equilibrium-Normalized Coarse-Interface "
            "Bond Projection, Spherical Acoustic Lens Focusing, & 3D Frustrated Seam Bridge) formal proofs "
            "on Foundation 9e20029718ac767e61c6493925d8ace924d93462 (exact analytical, variational, spectral, "
            "and living-CLR laws under stated mathematical premises, distinct from finite-lattice numerical "
            "simulations): (1) volumetric 3D face conductance positivity, exact uniform 3D plane-wave linear-"
            "ramp flux invariance G_face * (s_p + s_q)/2 = A * J, L0-L0 microscopic reduction, and exact "
            "heterogeneous harmonic-mean face flux continuity; (2) 3-level 3D octree exact mass conservation "
            "and [1/b^6, 1] volumetric active-DOF compression bounds ([1/4096, 1] at b = 4) plus strict "
            "b^3 - 1 >= 7 super-cube merge reduction; (3) exact 3D two-stage L2->L1->L0 momentum conservation "
            "and 3-term orthogonal kinetic-energy Pythagorean ladder proving compounding kinetic injection "
            "T_L2 < T_L1 < T_L0 vs exact 3D kinetic neutrality T_L0 = T_L2; (4) equilibrium-normalized coarse-"
            "interface bond projection K_fine(e) = alpha_c * K_eq(e) exact zero resting error, strict positive "
            "legacy scalar k_int squared error p_A p_B (K_A - K_B)^2 > 0 explaining MS-3's g3_lens_5200256 "
            "lens-rim failure, exact coupling-ratio scale invariance (exact resting wave-speed ratio at alpha = 1), "
            "and simultaneous two-sided CLR resting fixed point; (5) general weighted finite-graph 3D mean-constrained "
            "KKT Dirichlet-Kirchhoff variational Pythagorean identity (constant interior Lagrange multiplier lambda "
            "with zero-sum admissible perturbations) and strict global optimality; (6) 3D cubic lattice dispersion "
            "ceiling 12*J at (pi, pi, pi) and exact 3D critical damping hierarchy 4*sqrt(J) < 4*sqrt(2*J) < 4*sqrt(3*J); "
            "(7) 3D spherical inverse-square geometric focusing gain (R/r_f)^2 > R/r_f, Snell normal-bending refraction, "
            "and exact Fresnel energy-flux conservation; (8) 3D frustrated seam CLR tearing vs true zero-holonomy "
            "pure-gauge healing from pre-bruised bonds (plus O(1/L^2) distributed-twist bound above 4/r) and exact 3D "
            "cubic boundary-coordination deficit hierarchy 3 < 4 < 5 < 6 "
            "bridging Infinite Drumhead R-J17..R-J20; (9) 3D multi-level living inertial Lyapunov balance "
            "L'(t) = gamma sum m_c v_c^2 + eta sum w_e g_clr^2 >= 0 and undamped Hamiltonian limit; and "
            "(10) exact match of 3D strand conductance to Foundation Module 92 kirchhoffSeriesConductance, "
            "b*K_bar 3D face scaling, intensive CLR fidelity, and Rung-0 Maxwell timescale hierarchy bridge."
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
