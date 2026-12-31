"""Independent Lean 4 kernel checker and receipt verifier for OppositeWorldExpanderDecloaking.lean (Experiment R-J20)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "OppositeWorldExpanderDecloaking.lean"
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
        f"#print axioms Platonic.OppositeWorldExpanderDecloaking.{d}" for d in decls
    ) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckOppositeWorldExpanderDecloaking.lean"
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
    expected = {f"Platonic.OppositeWorldExpanderDecloaking.{d}" for d in decls}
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
            "R-J20 (The Opposite World: Breaking the Dense Merger Wall & Non-Abelian Expander "
            "De-Cloaking) formal proofs on Foundation e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8 "
            "(exact algebraic, variational, calculus, and finite-group/probabilistic laws under "
            "stated premises, distinct from finite-size numerical simulations): "
            "(1) global synchronized maximum of unrepelled CLR freeCapital on any BondGraph; "
            "(2) exact autonomous joint Free-Capital ascent of degree-balanced living CLR with "
            "unchanged Foundation.CLR bond ODE; "
            "(3) exact second-variation identity at uniform synchronization governed by the "
            "normalized Laplacian L_sym (instability for R_sym < gamma/K*, stability for "
            "lambda_2(L_sym) > gamma/K*); "
            "(4) living vs frozen pruning energy advantage (< (1-4/r)K* + (1+4/r)eps vs 2K*, "
            "> 9x at r=5, eps <= K*/100) and conditional balanced-cut comparison corollary; "
            "(5) real SO(D) CliffordMotherPrimitive Cauchy-Schwarz bounds, local vertex gauge "
            "invariance, and exact joint Riemannian SO(D) + Foundation.CLR Free-Capital ascent; "
            "(6) Abelian U(1) pointwise clutter survival floor at r = 5 (cos(pi/6) = sqrt(3)/2 > 4/5); "
            "(7) Non-Abelian O(1/D^2) trace concentration & Chebyshev survival bound under an "
            "abstract isotropic matrix premise + explicit finite orthogonal group B_D subset O(D) "
            "witness with exact 1/D^2 second moment; "
            "(8) variational Dirichlet upper bound for evaporated-expander seam uncloaking and "
            "lower bound for frozen cross-seam bypasses for potentials with unit drop "
            "(|v(src) - v(dst)| = 1) across each bypass edge (not a general lower bound on "
            "relaxed effective conductance through multi-hop series paths); "
            "(9) pure frustrated-expander uniform exponential extinction bound (zero hallucination); "
            "and (10) direct joint Foundation CliffordMotherPrimitive + JointCoherenceAscent + "
            "MaxwellOrganogenesisAndScaleLaws + Module 92 bridge."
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
