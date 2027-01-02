"""Independent Lean 4 kernel checker and receipt verifier for BitOscillatorFactoring.lean (R-J25)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "BitOscillatorFactoring.lean"
RECEIPT = HERE / "receipt.json"
REQUIRED_FOUNDATION = "73607b2f2ac580a25e2201ce3f4fbbdd2562142a"
PINNED_UPSTREAM_SHA256 = {
    "lean-toolchain": "33cbab0d3ba76bdf58d9f3638748f12cb9e3befb1336b223ddbd3567589a09e8",
    "lake-manifest.json": "3ea3c4e7ec2d24e7fa5858eba32f6556e8d4657bb16d5e93c033a802fcff985e",
    "Foundation/Rung0_Substrate/Bessel.lean": "5abee9f420f878f65e89d0b4a458a5ede786824276b9eb1a83efd5394eb68545",
    "Foundation/Rung0_Substrate/CLR.lean": "6fbb55bc2f49b3346031d7bf215599943df83824d04003c7ffbde4a56d0b67a4",
    "Foundation/Rung0_Substrate/JointCoherenceAscent.lean": "ed9322e2b95254d677de73320375c81e133310c6de3843d552af88bf6b6893d0",
    "Foundation/Rung0_Substrate/JointCoherenceConvergence.lean": "f8328e34a31ab094593dc3974aceb25ec38eba5336592d2173502b52a101682e",
    "Foundation/Rung0_Substrate/SettledLattice.lean": "f0441e08e1ba97ed7553ee4157581601bb979e922e74dfdde377366f0d7a5c47",
    "Foundation/Rung0_Substrate/CliffordMotherPrimitive.lean": "cee04f66f92b6a9dc05dd48fe0fab55a2a966717e37a353fe1c33f8071b6359c",
    "Foundation/Rung0_Substrate/MaxwellOrganogenesisAndScaleLaws.lean": "4f7fb03af40eb587af2acc5a6820ff1302af063f0577aec0f71d34d516ed1106",
    "Foundation/Rung2_Matter_3D/AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff.lean": "18015c4753615a2eaf68acd8f44ae6eb0aae368852ddd782ebef13ece89d114f",
}
UPSTREAM_FILES = tuple(PINNED_UPSTREAM_SHA256.keys())
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_foundation(foundation: Path):
    anc = subprocess.run(
        ["git", "-C", str(foundation), "merge-base", "--is-ancestor", REQUIRED_FOUNDATION, "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if anc.returncode != 0:
        head = subprocess.check_output(["git", "-C", str(foundation), "rev-parse", "HEAD"]).decode().strip()
        raise RuntimeError(f"Foundation HEAD {head} does not descend from pinned {REQUIRED_FOUNDATION}")
    porcelain = subprocess.check_output(
        ["git", "-C", str(foundation), "status", "--porcelain", "--", *UPSTREAM_FILES]
    ).decode().strip()
    if porcelain:
        raise RuntimeError(f"Dirty upstream Foundation files:\n{porcelain}")
    upstream = {}
    for name in UPSTREAM_FILES:
        digest = sha256(foundation / name)
        if digest != PINNED_UPSTREAM_SHA256[name]:
            raise RuntimeError(
                f"Upstream Foundation file digest changed: {name} ({digest} != {PINNED_UPSTREAM_SHA256[name]})"
            )
        upstream[name] = digest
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
        f"#print axioms Platonic.BitOscillatorFactoring.{d}" for d in decls
    ) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckBitOscillatorFactoring.lean"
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
    expected = {f"Platonic.BitOscillatorFactoring.{d}" for d in decls}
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
            "Formal Lean 4 spine for Experiment R-J25 (Compact O(log M) Carry-Coupled Bit-Oscillator "
            "Multiplication on Living Foundation.CLR + R-J23 Reset) anchored to Foundation "
            "73607b2f2ac580a25e2201ce3f4fbbdd2562142a and our R-J16..R-J24 trunk lineage: "
            "(1) exact carry-column telescoping identity, zero-residual nontrivial factorization "
            "equivalence (p*q = M, 1 < p, q < M), and non-tautological compact O(log M) oscillator "
            "count 4n - 5 < M for n >= 4; "
            "(2) exact converse constructing bounded recursive carries c_t <= n with c_{2n} = 0 and "
            "exact zero column residuals for every binary product M = p*q; "
            "(3) exact Z_2 factor-swap degeneracy (origin of domain-wall glassiness) and single-bit "
            "flip column-k frustration barrier |Delta_k| = 1; "
            "(4) smooth U(1) phase-to-bit map bitOfPhase(theta) = (1 - cos theta)/2, harmonic bit "
            "well curvature -4 and ridge height 2, and continuous-time autonomous Free Coherence "
            "Capital ascent (MonotoneOn on [0, T], K > 0); "
            "(5) autonomous half-bit/half-carry ridge softening paired with the honest clause-starvation "
            "obstruction (|Delta_t| >= sigma -> colAlign <= 0 -> CLR decay & Gronwall dead-bond trap) "
            "versus R-J23 uniform equilibrium reset K <- K*; and "
            "(6) direct Foundation + R-J24 compact-dimension lineage anchor. "
            "Zero claim of polynomial-time classical factorization or breaking cryptographic RSA."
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
