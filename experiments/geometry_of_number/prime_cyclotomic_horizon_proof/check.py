"""Independent Lean 4 kernel checker and receipt verifier for PrimeCyclotomicHorizon.lean."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "PrimeCyclotomicHorizon.lean"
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
    "Foundation/Rung0_Substrate/SpectralLoheNystromDuality.lean",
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
    probe = src + "\n" + "\n".join(f"#print axioms Platonic.PrimeCyclotomicHorizon.{d}" for d in decls) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckPrimeCyclotomicHorizon.lean"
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
    expected = {f"Platonic.PrimeCyclotomicHorizon.{d}" for d in decls}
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
            "Multiplicative Ramanujan-cyclotomic tensor-product sphere realization on S^{phi(N)-1} "
            "for arbitrary squarefree composites N = prod p_j with exact Mobius-Euler / Ramanujan-sum "
            "Gram identity and prime-count-independent universal crowding ceiling <= 1/((p_0-1)(p_1-1)) <= 1/2 "
            "with exact CRT attainment (1/4 for Z_70, 1/8 for Z_105, 1/2 for Z_210); automatic "
            "orientation-free SO(phi(N)) Kronecker determinant theorem (det = +1 with zero parity axis "
            "whenever N has >= 2 distinct odd prime factors); 32D composite cyclotomic witness Z_30 + Z_70 "
            "for Z_210 achieving max_cos <= 3/7 < 1/2; verified beta = 12 horizon breakthrough on 4-prime "
            "primorial Z_210 (direct-sum 383/593 outside horizon vs pure Ramanujan 1/2 and composite 3/7 "
            "strictly inside, plus Z_70 1/4 and Z_105 1/8); Galois orbit-closure dimension lower bound "
            "and decidable Z_70 dichotomy (<= 12D under <x29, x11> vs 24D > 12D on 48/68 characters under "
            "<x3, x11>); zero-work isometric dimension lift SO(D_1) -> SO(D_1 + D_2) preserving "
            "Foundation.faithfulGaugeCapital identically; and conditional ideal-witness global quotient "
            "dominance plus autonomous zero-work [0, T] MonotoneOn ascent directly on Foundation "
            "18f6765b378fb3f6eda61cf53f9e10a4984bac7b."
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
