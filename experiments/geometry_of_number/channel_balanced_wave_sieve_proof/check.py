"""Independent Lean 4 kernel checker and receipt verifier for ChannelBalancedWaveSieve.lean (Experiment R-J9)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "ChannelBalancedWaveSieve.lean"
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
    probe = src + "\n" + "\n".join(f"#print axioms Platonic.ChannelBalancedWaveSieve.{d}" for d in decls) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckChannelBalancedWaveSieve.lean"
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
    expected = {f"Platonic.ChannelBalancedWaveSieve.{d}" for d in decls}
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
            "R-J9 (Channel-Balanced Wave-Crystal Scaling, Quadratic Lever-Arm Warp Capture, and Resonator-Anchored "
            "Two-Organ Medium Shift) formal proofs on Foundation 18f6765b378fb3f6eda61cf53f9e10a4984bac7b: "
            "channel-balanced coherence capital equalizing per-channel capacity N_o * w_o = N_bar and proving "
            "strict M-channel dominance over warped (M-1)-channel sparse-channel drop; channel-weighted 8-sector "
            "autonomous MonotoneOn free-capital ascent under unchanged shifted-nucleation CliffordCLR and state-"
            "damped origin mobility; quadratic lever-arm warp-capture scaling lam_cap(W) = lc0 * (W0/W)^2 rendering "
            "cumulative parabolic phase bow (1/8)|eps|W^2 invariant across crystal sizes W > 0 and strictly < 1/2 "
            "groove; wave-train-bracketed resonator-anchored medium-shift pull-in isolating active omega_2 from "
            "stale omega_1 while restoring unit Fabry-Perot Airy transmittance against wave-train detuning collapse; "
            "blind scale cancellation; D_max = 53 -> 67 horizon expansion & 3599/5041 witnesses; order-free sigma = 2 "
            "Dirichlet contraction; and n = 24 conservative Holm bounds."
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
