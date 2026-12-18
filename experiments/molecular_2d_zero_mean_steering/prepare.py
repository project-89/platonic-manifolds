"""Prepare and seal the deterministic M2D-L14 zero-mean steering bundle from locked M2D-L13 inputs."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TIER = "PRELIMINARY / EXPLORATORY"

# Format A: Exact historical M2D-L11 / M2D-L13 steering prompts & continuations (1-variable ablation)
FORMAT_A_SUFFIX = "\nRelative ring geometry: the two substituents sit on"
FORMAT_A_NEUTRAL = (
    "A disubstituted benzene ring carries a halogen atom and one other substituent."
    + FORMAT_A_SUFFIX
)
FORMAT_A_CONTINUATIONS = {
    "unfamiliar_primary": [
        " adjacent carbons on the ring.",
        " carbons separated by one ring carbon.",
        " opposite carbons across the ring.",
    ],
    "unfamiliar_alt": [
        " neighboring ring carbons that share a bond.",
        " ring carbons with one carbon between them.",
        " ring carbons directly across from each other.",
    ],
    "familiar_control": [
        " the ortho sites.",
        " the meta sites.",
        " the para sites.",
    ],
}

# Format B: Structurally matched neutral/calibration prompts + all 8 locked M2D-L9 unfamiliar wording sets
FORMAT_B_SUFFIX = "\nRelative ring geometry:"
FORMAT_B_NEUTRAL = (
    "A disubstituted benzene ring carries a halogen atom and one other substituent."
    + FORMAT_B_SUFFIX
)
FORMAT_B_FAMILIAR_PROMPTS = [
    f"A disubstituted benzene ring carries a halogen atom and one other substituent; the halogen is at the {w} position.{FORMAT_B_SUFFIX}"
    for w in ("ortho", "meta", "para")
]

FORBIDDEN_UNFAMILIAR_RE = re.compile(r"\b(ortho|meta|para|1,2|1,3|1,4)\b", re.IGNORECASE)


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> tuple[str, bool]:
    commit = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    # Check dirtiness across all executable code, inputs, and experiment paths
    code_dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no", "experiments", "zero_nn", "results"],
            text=True,
        ).strip()
    )
    exp_dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "experiments/molecular_2d_zero_mean_steering"],
            text=True,
        ).strip()
    )
    return commit, (code_dirty or exp_dirty)


def verify_unfamiliar_text(text: str, label: str) -> None:
    m = FORBIDDEN_UNFAMILIAR_RE.search(text)
    if m is not None:
        raise ValueError(f"Forbidden familiar token {m.group(0)!r} found in {label}: {text!r}")


L9_ORDER = ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "example")
FAMILIAR_SENTS = (
    "The halogen is present at the ortho position.",
    "The halogen is present at the meta position.",
    "The halogen is present at the para position.",
)


def build_texts_payload(l9_prompts: dict) -> dict:
    missing = [k for k in L9_ORDER if k not in l9_prompts]
    if missing:
        raise ValueError(f"Missing L9 wording sets: {missing}")

    # Validate Format A unfamiliar continuations
    for key in ("unfamiliar_primary", "unfamiliar_alt"):
        for ci, s in enumerate(FORMAT_A_CONTINUATIONS[key]):
            verify_unfamiliar_text(s, f"format_a.{key}[{ci}]")

    # Format A calibration prompts (exact M2D-L13 oracle_familiar_prompts)
    format_a_cal = [s + FORMAT_A_SUFFIX for s in FAMILIAR_SENTS]

    # Format B continuations: exact 8 locked M2D-L9 unfamiliar sets + example + familiar, prefixed with " "
    format_b_conts: dict[str, list[str]] = {}
    for k in L9_ORDER:
        sents = [" " + s.strip() for s in l9_prompts[k]]
        if len(sents) != 3:
            raise ValueError(f"Expected 3 sentences in L9 set {k}")
        for ci, s in enumerate(sents):
            verify_unfamiliar_text(s, f"format_b.{k}[{ci}]")
        format_b_conts[k] = sents
    format_b_conts["familiar"] = [" " + s.strip() for s in FAMILIAR_SENTS]

    return {
        "format_a": {
            "neutral_prefix": FORMAT_A_NEUTRAL,
            "calibration_prompts": format_a_cal,
            "continuations": FORMAT_A_CONTINUATIONS,
            "set_order": ["unfamiliar_primary", "unfamiliar_alt", "familiar_control"],
        },
        "format_b": {
            "neutral_prefix": FORMAT_B_NEUTRAL,
            "calibration_prompts": FORMAT_B_FAMILIAR_PROMPTS,
            "continuations": format_b_conts,
            "primary_sets": list(L9_ORDER[:8]),
            "set_order": list(L9_ORDER) + ["familiar"],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("l13_bundle_dir", type=Path, help="Path to sealed M2D-L13 bundle directory")
    ap.add_argument("out_dir", type=Path, help="Output directory for sealed M2D-L14 bundle")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    commit, dirty = git_head()
    if dirty and not args.allow_dirty:
        raise SystemExit("ERROR: experiments/molecular_2d_zero_mean_steering has uncommitted changes. Commit first or pass --allow-dirty.")

    # Verify M2D-L13 bundle manifest integrity
    l13_dir = args.l13_bundle_dir.resolve()
    l13_manifest = json.loads((l13_dir / "manifest.json").read_bytes())
    for name, expected in l13_manifest.items():
        if digest(l13_dir / name) != expected:
            raise ValueError(f"M2D-L13 bundle integrity failure on {name}")
    l13_lock = json.loads((l13_dir / "lock.json").read_bytes())
    l13_mol_path = l13_dir / "molecular.npz"
    l13_mol_sha = digest(l13_mol_path)
    if l13_mol_sha != l13_lock["molecular_sha256"]:
        raise ValueError("M2D-L13 molecular.npz SHA mismatch vs lock.json")

    # Verify required molecular arrays and finiteness
    mol = dict(np.load(l13_mol_path))
    required_keys = (
        "ref_live", "ref_fixed", "ref_topo_live", "ref_topo_fixed", "ref_desc",
        "l8p_live", "l8p_fixed", "l8p_topo_live", "l8p_topo_fixed", "l8p_desc", "l8p_group", "l8p_elem",
        "q_live", "q_fixed", "q_topo_live", "q_topo_fixed", "q_desc", "l9_group", "l9_elem", "l9_cell",
    )
    for k in required_keys:
        if k not in mol:
            raise ValueError(f"Missing required key {k} in molecular.npz")
        if not np.all(np.isfinite(mol[k])):
            raise ValueError(f"Non-finite values in molecular.npz[{k}]")
    assert mol["l8p_group"].shape == (960,)
    assert mol["l9_group"].shape == (900,)
    assert mol["q_topo_live"].shape == (1800, 256)
    assert mol["q_live"].shape == (1800, 512)

    # Load locked L9 prompts directly from repo
    l9_prompts_path = ROOT / "experiments/molecular_2d_wording/prompts.json"
    l9_prompts = json.loads(l9_prompts_path.read_bytes())
    texts_payload = build_texts_payload(l9_prompts)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    # Copy exact molecular.npz bytes (bit-identical)
    out_mol_path = out_dir / "molecular.npz"
    out_mol_path.write_bytes(l13_mol_path.read_bytes())
    assert digest(out_mol_path) == l13_mol_sha

    with (out_dir / "texts.json").open("x") as f:
        json.dump(texts_payload, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    lock = {
        "tier": TIER,
        "experiment": "M2D-L14",
        "commit": commit,
        "dirty": dirty,
        "protocol_sha256": digest(HERE / "PROTOCOL.md"),
        "l13_bundle_manifest_sha256": digest(l13_dir / "manifest.json"),
        "l13_bundle_lock_sha256": digest(l13_dir / "lock.json"),
        "l9_prompts_sha256": digest(l9_prompts_path),
        "molecular_sha256": l13_mol_sha,
        "texts_sha256": digest(out_dir / "texts.json"),
        "model": l13_lock["models"]["7"],
        "n_refs": int(l13_lock["n_refs"]),
        "n_l8_pairs": int(l13_lock["n_l8_pairs"]),
        "n_l9_pairs": int(l13_lock["n_l9_pairs"]),
    }
    with (out_dir / "lock.json").open("x") as f:
        json.dump(lock, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    manifest = {p.name: digest(p) for p in sorted(out_dir.iterdir()) if p.is_file()}
    with (out_dir / "manifest.json").open("x") as f:
        json.dump(manifest, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    print(
        f"Prepared sealed M2D-L14 bundle at {out_dir}\n"
        f"  commit={commit[:10]} dirty={dirty}\n"
        f"  molecular_sha256={l13_mol_sha[:16]}...\n"
        f"  format_a continuations={sum(len(v) for v in texts_payload['format_a']['continuations'].values())}\n"
        f"  format_b continuations={sum(len(v) for v in texts_payload['format_b']['continuations'].values())}",
        flush=True,
    )


if __name__ == "__main__":
    main()
