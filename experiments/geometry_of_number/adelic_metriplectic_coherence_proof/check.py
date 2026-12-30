"""Independent Lean 4 kernel checker and receipt verifier for AdelicMetriplecticCoherence.lean (Experiment R-J13)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "AdelicMetriplecticCoherence.lean"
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
    probe = src + "\n" + "\n".join(f"#print axioms Platonic.AdelicMetriplecticCoherence.{d}" for d in decls) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckAdelicMetriplecticCoherence.lean"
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
    expected = {f"Platonic.AdelicMetriplecticCoherence.{d}" for d in decls}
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
            "R-J13 (Adelic Metriplectic Coherence Ascent) formal proofs on Foundation "
            "e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8: exact unitary shift-dilation Weyl algebra, "
            "Frobenius commutator norm squared 2q, and affine-normalizer characterization; "
            "zero-relChain Euler-criterion witness ladder (q in {3,7,23,71,311,479}) with honest "
            "scrambled-order q=11 composite-6 counterexample; Artin subgroup closure & Foundation "
            "CLR zero-drive starvation; Fin 4 Schur/Hadamard rank lift & scalar alias identities; "
            "Archimedean-modular carry-cocycle wrap separation & two-place CLR decoy starvation; "
            "general odd-q DFT unitarity & quadratic Gauss-chirp magnitude |G_q|^2 = q; "
            "single-generator (W = S_q M_2) Adelic Hamiltonian Hermiticity, diagonal reduction at K=0, "
            "transpose symmetry (H^T = H) at Phi=0, and basis-level transpose breaking (H^T != H) at "
            "K != 0, sin Phi != 0; J-sector norm/energy orthogonality, nonnegative quadratic CLR "
            "dissipation sum, and r_c = 4 threshold (coupled trajectory dF/dt = D_M audited numerically "
            "in Gate 1); consecutive gap-ratio bounds, scale invariance & picket-fence characterization; "
            "Maxwell coarse-graining bridge; and exact rational binomial-tail bounds."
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
        args.out.write_text(encoded)
    elif RECEIPT.exists():
        if RECEIPT.read_text() != encoded:
            raise RuntimeError("Receipt drift detected against verified Lean output")
    print(f"VERIFIED {len(rec['dependencies'])} declarations, 0 sorry, standard axioms only.")


if __name__ == "__main__":
    main()
