"""Independent Lean 4 kernel checker and receipt verifier for WaveCrystalLogSieve.lean (Experiment R-J7)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "WaveCrystalLogSieve.lean"
RECEIPT = HERE / "receipt.json"
REQUIRED_FOUNDATION = "18f6765b378fb3f6eda61cf53f9e10a4984bac7b"
UPSTREAM_FILES = (
    "lean-toolchain",
    "lake-manifest.json",
    "Foundation/Rung0_Substrate/Bessel.lean",
    "Foundation/Rung0_Substrate/CLR.lean",
    "Foundation/Rung0_Substrate/JointCoherenceAscent.lean",
    "Foundation/Rung0_Substrate/JointCoherenceAscentExtensions.lean",
    "Foundation/Rung0_Substrate/SettledLattice.lean",
    "Foundation/Rung0_Substrate/ZeroNNFrontierTheorems.lean",
    "Foundation/Rung0_Substrate/FaithfulGaugeCoherenceCapital.lean",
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
    probe = src + "\n" + "\n".join(f"#print axioms Platonic.WaveCrystalLogSieve.{d}" for d in decls) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckWaveCrystalLogSieve.lean"
        tmp_lean.write_text(probe)
        res = subprocess.run(
            ["lake", "env", "lean", str(tmp_lean)],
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
    expected = {f"Platonic.WaveCrystalLogSieve.{d}" for d in decls}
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
            "R-J7 (Closed-Loop Wave-Crystal Co-Evolution & Logarithmic Dirichlet Scale-Wave Interference) "
            "formal proofs on Foundation 18f6765b378fb3f6eda61cf53f9e10a4984bac7b: SL(2, R) additive "
            "projective-warp gauge degeneracy (x(n) = c0 - c1 * exp(-eps * n), lam_k = -eps * k) and "
            "monochromatic wave back-action collapse (eps = 0); smooth C^inf dilation gate "
            "bounds and zero-transparency; direct closed-loop wave-phase ruler recovery without post-hoc Schur "
            "inversion; Frenkel-Kontorova / Tomlinson monomodal origin-pinning uniqueness (kappa_0 > A * kw^2); "
            "unified two-family (K_edge + K_wave) continuous-time autonomous MonotoneOn free-capital ascent; "
            "logarithmic multiplicative-to-additive isomorphism, single-cavity prime-power resonance iff n = p^k, "
            "and chi^(2) logarithmic sum-frequency prime silence; order-free permutation invariance and sigma = 2 "
            "Dirichlet contraction (< 1); complex multi-bounce Neumann and two-prime Euler-product cross-echo "
            "identities; exact D_max-smoothness multi-bounce horizon theorem with D_max = 53 hard-semiprime "
            "(2491 = 47 * 53) vs non-smooth (118 = 2 * 59) witnesses; and conservative n = 24 Holm bounds."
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
