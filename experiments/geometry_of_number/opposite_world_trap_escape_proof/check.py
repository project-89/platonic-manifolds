"""Independent Lean 4 kernel checker and receipt verifier for OppositeWorldTrapEscape.lean (R-J21)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE / "OppositeWorldTrapEscape.lean"
RECEIPT = HERE / "receipt.json"
REQUIRED_FOUNDATION = "6d86e6164ef358d3e4145f704f972f19e81f1d16"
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
        f"#print axioms Platonic.OppositeWorldTrapEscape.{d}" for d in decls
    ) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lean = Path(tmp) / "CheckOppositeWorldTrapEscape.lean"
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
    expected = {f"Platonic.OppositeWorldTrapEscape.{d}" for d in decls}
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
            "Formal Lean 4 companion for Experiment R-J21 on Foundation "
            "6d86e6164ef358d3e4145f704f972f19e81f1d16 (exact algebraic, variational, ODE, and "
            "combinatorial laws under stated premises, distinct from finite-size simulations): "
            "(1) constant-floor No-Go: permanent floor 0 < eps < K*/d_s leaves the antipodal "
            "1-wire trap strictly locally stable on O(D), while any floor eps > 0 across P "
            "edge-disjoint cross-seam paths forces sum_p eps/l_p <= dirichletEnergy (re-cloaking "
            "G_eff/G_hom >= 1 at eps >= K*/5, P >= 16); "
            "(2) static, local, single-captor blind pulse design window for K <- max(K, beta K*) "
            "(NOT a sufficient global recovery capacity law; omits the other d_c - 1 pulsed clutter "
            "wires at the captured site): d_s * beta > 1 makes I_D dominate U_0 != I_D, destabilizes "
            "antipodal -I_D (other symmetric reflections not asserted), and gives nonzero skew "
            "gradient for non-symmetric U_0; paired with the static healthy-vertex Frobenius SNR "
            "proxy (d_s^2/d_c)/beta^2 > 16/(r^2 - 16), the two inequalities admit beta > 0 iff "
            "d_c < ((r^2 - 16)/16) d_s^4 (explicitly containing beta = 7/20 = 0.35 at r=5, d_s=5 "
            "for d_c in {32, 40, 48}); "
            "(3) rigid antipodal multi-site cluster trap instability whenever b_ext * beta > w_cap "
            "(omitting other pulsed clutter wires), exact post-pulse autonomous SO(D) + Foundation.CLR "
            "Free-Capital ascent dF_mat/dt >= 0 (zero floor), and exponential re-evaporation of "
            "subcritical pulsed bonds; "
            "(4) 3D NN cubic lattice parity 2-coloring proving zero pure buried triangles for even "
            "Ly, Lz, plus 8x8x4 single-wire leak lower bound G_eff/G_hom >= 7/128 taking "
            "G_hom = (32/7) K* as given; "
            "(5) small-angle scalar 1/d_s collective noise averaging (3 d_s ratio vs given 3 sigma^2) "
            "and exact exponential holonomy cubing law (exp(-sigma^2/2))^3 = exp(-3 sigma^2/2); and "
            "(6) interior-port unpinned-rim leaf shield plus direct Foundation anchor."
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
