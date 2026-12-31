"""Independent Lean 4 kernel checker and receipt verifier for OppositeWorldFailureAnalysis.lean (R-J20 failure diagnosis)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "OppositeWorldFailureAnalysis.lean"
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
        f"#print axioms Platonic.OppositeWorldFailureAnalysis.{d}" for d in decls
    ) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckOppositeWorldFailureAnalysis.lean"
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
    expected = {f"Platonic.OppositeWorldFailureAnalysis.{d}" for d in decls}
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
            "Formal Lean 4 failure diagnosis of Experiment R-J20 on Foundation "
            "e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8 (exact algebraic, variational, ODE, "
            "and finite-group/probabilistic laws under stated premises, distinct from finite-size "
            "numerical simulations): "
            "(1) captured-vertex global Free-Capital deficit (omitting the other d_c - 1 dead clutter "
            "wires whose maintenance costs cancel up to O(eps d_c) alignment terms), local O(D) "
            "dead-bond trap in the exact K_s = 0 limit (0 first derivative and "
            "-(K*/D)||U'(0)||_F^2 < 0 second variation for ANY smooth O(D) curve with U'(0) != 0), "
            "and capture-basin positive-feedback drift; "
            "(2) static frozen-snapshot (K_s = K_c, pre-aligned neighbors) boundary-vs-bulk "
            "quadratic force-SNR handicap law (exact Frobenius cosine and exact O(D) polar-factor "
            "alignment for isotropic skew-tangent clutter; SNR = (d_s^2 / d_c)(K_s / K_c)^2 vs "
            "Foundation.CLR floor 16/(r^2 - 16) = 16/9 at r=5, exact 64/25 = 2.56x rim handicap "
            "consistent with rim-first detachment ordering, NOT a sharp dynamical pass/fail cutoff "
            "on R-J20 since 0/384 rim sites detached at 2x/3x and nonlinear polar projection exceeds "
            "Frobenius cosine on Haar clutter); "
            "(3) Rayleigh / Cauchy-Schwarz series-path lower bound on exact relaxed DC effective "
            "conductance (closing R-J20 Theorem 8(2)'s unit-drop restriction); "
            "(4) exact zero harmonic conductance dissipation of unpinned degree-1 detached leaves; "
            "(5) Abelian torus SO(2)^k linear 1/(2k) = 1/D trace concentration with explicit "
            "commuting orthogonal witness torusC4Mat over Fin k -> Fin 4 and exact 1/(2k) = 1/D^2 <-> 2k = D^2 law; "
            "(6) failure regimes of local 3-cycle holonomy (bipartite triangle-free blindness, "
            "small-angle scalar 3x noisy-triangle variance amplification, and orthogonal Frobenius "
            "holonomy triangle inequality); "
            "(7) continuous-time CLR ODE positive invariance of [K_hi, inf) under supplied c >= c_hi > 4/r "
            "vs subcritical exponential decay under c <= c_max < 4/r (no time-step or separatrix formalized); and "
            "(8) direct Foundation anchor bundling CliffordMotherPrimitive, U(1) JointCoherenceAscent, "
            "SettledLattice, MaxwellOrganogenesisAndScaleLaws, and Module 92."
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
