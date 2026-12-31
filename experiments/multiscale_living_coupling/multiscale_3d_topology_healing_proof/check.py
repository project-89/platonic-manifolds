"""Independent Lean 4 kernel checker and receipt verifier for Multiscale3DTopologyHealingHandoff.lean (Experiment MS-4B)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "Multiscale3DTopologyHealingHandoff.lean"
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
        f"#print axioms Platonic.Multiscale3DTopologyHealingHandoff.{d}" for d in decls
    ) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckMultiscale3DTopologyHealingHandoff.lean"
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
    expected = {f"Platonic.Multiscale3DTopologyHealingHandoff.{d}" for d in decls}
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
            "MS-4B (3D Gauge Topology Controls at Matched Initial Seam Mismatch, Extended CLR Exponential "
            "Healing Horizon, Living-Lattice Transient Self-Pinning vs. Unwinding, & Full 3-Axis Gauge "
            "Lyapunov Balance) formal proofs on Foundation >= 9e20029718ac767e61c6493925d8ace924d93462 "
            "(exact pointwise, algebraic, topological, differential-inequality, and fixed-graph variational "
            "laws under their stated hypotheses, distinct from finite-timestep adaptive numerical rollouts): "
            "(1) 3D discrete Poincare lemma d^2 = 0 on commuting periodic shifts for arbitrary potentials "
            "(including discontinuous steps), telescoping cyclic difference sum = 0, and pointwise gauge-"
            "covariant torque/alignment/energy equivalence; (2) open-membrane boundary plaquette holonomy "
            "+-delta_0 != 0 ruling out real exactness, 4-edge oriented-sum Dirichlet bound delta_0^2 / 4 > 0, "
            "and flat-torus H^1(T^3) sheet (dA = 0, Wilson loop = delta_0) plus conditional cosine-loss bound "
            "for a uniform twist delta_0 / L; (3) conditional Gronwall exponential gap decay and crossing-"
            "time bound under an assumed differential inequality K'(t) >= lam*(K_inf - K(t)), plus pointwise "
            "alignment-lag penalty (1 - c)*eta*R_U1(K) > 0; (4) instantaneous CLR sign laws (sub-critical "
            "negative drift for cos(delta_0) <= 4/r, zero single-link sine torque and negative drift at "
            "delta_0 = pi vs 0 when frozen, and positive drift inside the survival cone; does not prove full "
            "PDE trajectory trapping or transition rates); (5) zero-phase local bond identity vs zero pure-"
            "gauge alignment energy at theta = chi and positive 4-edge plaquette frustration for oriented sum "
            "in (0, 2*pi); (6) pointwise fixed-graph 3-axis static-gauge living inertial Lyapunov derivative "
            "L_A'(t) >= 0 and Hamiltonian limit; (7) exact N-bond single-weak-link series-vs-arithmetic drop "
            "ratio N / (eps*(N - 1) + 1) in (1, N); and (8) direct Foundation clrDrift, positive-equilibrium "
            "survival wall (4/r = 8/13 at r = 6.5), sub-critical tearing, and Module 92 Kirchhoff series anchor."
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
