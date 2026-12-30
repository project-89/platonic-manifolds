"""Independent Lean 4 kernel checker and receipt verifier for SpectralBackactionScaling.lean (Experiment R-J15)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "SpectralBackactionScaling.lean"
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
    probe = src + "\n" + "\n".join(f"#print axioms Platonic.SpectralBackactionScaling.{d}" for d in decls) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckSpectralBackactionScaling.lean"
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
    expected = {f"Platonic.SpectralBackactionScaling.{d}" for d in decls}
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
            "R-J15 (Universal Finite-Size Chiral Scaling Collapse & Closed-Loop Spectral Back-Action) "
            "formal proofs on Foundation e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8 (conditional algebraic "
            "and analytical laws under stated premises, distinct from empirical finite-size matrix "
            "simulations): (1) harmonic set {1, 4, 7} disjointness from {2, 3, 5}-dilations (including "
            "negatives mod q for q >= 43) and smooth O(1/q^2) harmonic shift-commutator envelope; "
            "(2) conditional scalar energy-fraction model c_shift = rho, c_weyl = 1 - rho/3 showing "
            "Foundation CLR shift starvation, unique positive Weyl equilibrium, and negative-feedback "
            "monotonicity in E_int and E_0 (distinct from the full 6-channel live matrix commutator); "
            "(3) fixed-bandwidth two-level TRS-protected critical point (S_2'(0) = F_2'(0) = 0), "
            "strictly positive spontaneous symmetry-breaking curvature S_2''(0) > 0, Mexican-hat "
            "threshold F_2''(0) > 0 <-> mu < S_2''(0), and global chiral dominance S_2(phi) > S_2(0) "
            "for phi != 0 (adaptive-bandwidth full-spectrum gradient audited numerically in Gate 4); "
            "(4) intensive Spectral Form-Factor Distinguishability shift/permutation invariance, "
            "[-n, -1] bounds, and degeneracy characterization; (5) conditional Pandey-Mehta scaling "
            "invariance under assumed sparse-norm and spacing laws phi = lam / sqrt(q) vs bare "
            "(alpha = 0) early-saturation and linear (alpha = 1) undershoot drift (norm and spacing "
            "scaling tested empirically in Gate 2); (6) 3-octave curve-collapse dispersion "
            "nonnegativity, zero characterization, and gap lower bound; (7) full 3-generator Adelic "
            "Hamiltonian Hermiticity, diagonal reduction at K = 0, transpose symmetry at Phi = 0, and "
            "computational-basis transpose breaking at K != 0 and sin Phi_2 != 0 for common K and "
            "q >= 11; (8) Wigner-surmise short-gap density and GOE-Poisson CDF hierarchy; (9) component "
            "J+M orthogonality, r_c = 4 threshold, and R0-weighted quadratic dissipation nonnegativity "
            "(Gate 1 numerically audits the coupled ODE's clrDrift^2 / eta primitive balance); and "
            "(10) Maxwell coarse-graining bridge."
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
