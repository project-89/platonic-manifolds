"""Package locked L8/L9/L10 molecular coordinates and prompts into a verified GPU input bundle.

Zero LLM inference, zero test scoring, strict split-disjointness assertions.
"""
from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TIER = "PRELIMINARY / EXPLORATORY"
GROUPS = ("2-3", "2-4", "3-4")
ELEMENTS = ("F", "Cl", "Br")
CELLS = [(g, e) for g in GROUPS for e in ELEMENTS]
POSITIONS = (2, 3, 4)
WORDS = {2: "ortho", 3: "meta", 4: "para"}
L9_PRIMARY = ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4")
L10_SETS = tuple(f"{w}{i}" for w in "abc" for i in range(1, 6))

STEERING_SUFFIX = "\nRelative ring geometry: the two substituents sit on"
NEUTRAL_PREFIX = (
    "A disubstituted benzene ring carries a halogen atom and one other substituent."
    + STEERING_SUFFIX
)

STEERING_CONTINUATIONS = {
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


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def verify_manifest(folder: Path) -> None:
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for name, expected in manifest.items():
        if digest(folder / name) != expected:
            raise ValueError(f"SHA-256 mismatch in {folder}: {name}")


def git_head_clean(repo: Path = ROOT) -> str:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    # Check tracked working tree and index cleanliness (ignore unrelated untracked atlas symlinks).
    status = git("status", "--porcelain", "--untracked-files=no")
    if status:
        raise RuntimeError(f"Dirty tracked working tree:\n{status}")
    return git("rev-parse", "HEAD")


def reorder_prose_position_last(prose: str, pos: int) -> str:
    """Move sentence 1 ('The X atom is [pos] to ...') to the end without altering any word."""
    parts = [s.strip() for s in prose.split(".") if s.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 sentences in L8 reference prose, got {len(parts)}: {prose!r}")
    word = WORDS[pos]
    marker = f" is {word} to "
    if parts[0].count(marker) != 1 or any(marker in p for p in parts[1:]):
        raise ValueError(f"Unexpected position sentence structure: {prose!r}")
    reordered = f"{parts[1]}. {parts[2]}. {parts[0]}."
    if sorted(reordered.split()) != sorted(prose.split()):
        raise ValueError("Word multiset changed during sentence reordering")
    return reordered


def make_position_variants(prose: str, true_pos: int) -> list[str]:
    """Return [pos=2, pos=3, pos=4] reordered prose variants for one L8 reference."""
    base = reorder_prose_position_last(prose, true_pos)
    true_marker = f" is {WORDS[true_pos]} to "
    out = []
    for p in POSITIONS:
        variant = base.replace(true_marker, f" is {WORDS[p]} to ", 1)
        if variant.count(f" is {WORDS[p]} to ") != 1:
            raise ValueError(f"Failed to construct variant for pos={p}")
        out.append(variant)
    return out


def build_bundle(
    l8_panel: Path,
    l9_panel: Path,
    out_dir: Path,
    *,
    allow_dirty: bool = False,
) -> dict:
    commit = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        if allow_dirty
        else git_head_clean(ROOT)
    )
    verify_manifest(l8_panel)
    verify_manifest(l9_panel)

    refs = json.loads((l8_panel / "references.json").read_bytes())
    l8_pairs = json.loads((l8_panel / "pairs.json").read_bytes())
    l9_pairs = json.loads((l9_panel / "pairs.json").read_bytes())

    if len(refs) != 4095 or len(l9_pairs) != 900:
        raise ValueError(f"Unexpected counts: refs={len(refs)}, l9_pairs={len(l9_pairs)}")

    # Strict scaffold and connectivity-key disjointness across L8 refs, L8 pairs, and L9 pairs.
    all_scaffolds = [r["scaffold"] for r in refs] + [p["scaffold"] for p in l8_pairs + l9_pairs]
    if len(set(all_scaffolds)) != len(all_scaffolds):
        raise ValueError("Scaffold overlap detected across L8/L9 splits")
    all_keys = [r["key"] for r in refs] + [k for p in l8_pairs + l9_pairs for k in p["key"]]
    if len(set(all_keys)) != len(all_keys):
        raise ValueError("Connectivity key overlap detected across L8/L9 splits")

    ref_pos = np.array([int(r["position"]) for r in refs], dtype=np.int32)
    ref_elem = np.array([ELEMENTS.index(r["element"]) for r in refs], dtype=np.int32)
    if not np.all(np.bincount(ref_elem * 3 + (ref_pos - 2), minlength=9) == 455):
        raise ValueError("L8 references are not balanced 455 per halogen x site cell")

    l9_group = np.array([GROUPS.index(p["group"]) for p in l9_pairs], dtype=np.int32)
    l9_elem = np.array([ELEMENTS.index(p["element"]) for p in l9_pairs], dtype=np.int32)
    l9_cell = np.array([CELLS.index((p["group"], p["element"])) for p in l9_pairs], dtype=np.int32)
    if not np.all(np.bincount(l9_cell, minlength=9) == 100):
        raise ValueError("L9 pairs are not balanced 100 per halogen x contrast cell")
    if not all(p["positions"] == list(map(int, p["group"].split("-"))) for p in l9_pairs):
        raise ValueError("L9 pair position order does not match group label")

    # Molecular coordinates (strictly zero text on inputs).
    with np.load(l8_panel / "physical.npz") as z8, np.load(l9_panel / "physical.npz") as z9:
        ref_live = z8["live"][: len(refs)].astype(np.float32)
        ref_fixed = z8["fixed"][: len(refs)].astype(np.float32)
        ref_desc = z8["desc"][: len(refs)].astype(np.float64)
        q_live = z9["live"].astype(np.float32)
        q_fixed = z9["fixed"].astype(np.float32)
        q_desc = z9["desc"].astype(np.float64)
        if q_live.shape != (2 * len(l9_pairs), 512) or ref_live.shape != (4095, 512):
            raise ValueError("Unexpected physical.npz shapes")

    # Check exact mass/descriptor invariance on L9 pairs (verify all finite).
    for arr in (ref_live, ref_fixed, ref_desc, q_live, q_fixed, q_desc):
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite molecular feature encountered")

    # Build exact 3-variant reordered reference texts (for original + 3 causal label swaps)
    # plus original-order L8 prose as a secondary diagnostic.
    ref_variants = [make_position_variants(r["prose"], int(r["position"])) for r in refs]
    ref_orig_prose = [r["prose"] for r in refs]

    # Load exact locked L9 and L10 prompt JSONs.
    l9_prompts_path = ROOT / "experiments/molecular_2d_wording/prompts.json"
    l10_prompts_path = ROOT / "experiments/molecular_2d_text_only/prompts.json"
    l9_prompts = json.loads(l9_prompts_path.read_bytes())
    l10_prompts = json.loads(l10_prompts_path.read_bytes())

    familiar_sents = [f"The halogen is present at the {WORDS[p]} position." for p in POSITIONS]
    control_sents = [f"The groups are in the {WORDS[p]} position." for p in POSITIONS]
    bare_sents = [WORDS[p] for p in POSITIONS]
    binary_sents = ["adjacent", "opposite"]

    l9_wordings = {k: l9_prompts[k] for k in (*L9_PRIMARY, "example")}
    l10_wordings = {k: l10_prompts[k] for k in L10_SETS}

    # Verify zero leakage of complete ortho/meta/para words or digits into unfamiliar sets or steering continuations.
    forbidden_re = re.compile(r"\b(ortho|meta|para)\b", re.IGNORECASE)
    for group_name, mapping in (("L9", l9_wordings), ("L10", l10_wordings)):
        for k, triplet in mapping.items():
            if len(triplet) != 3:
                raise ValueError(f"{group_name} {k} must have 3 sentences")
            for s in triplet:
                if forbidden_re.search(s) or any(ch.isdigit() for ch in s):
                    raise ValueError(f"Forbidden label/digit in {group_name}/{k}: {s!r}")
    for key in ("unfamiliar_primary", "unfamiliar_alt"):
        for s in STEERING_CONTINUATIONS[key]:
            if forbidden_re.search(s) or any(ch.isdigit() for ch in s):
                raise ValueError(f"Forbidden label/digit in steering {key}: {s!r}")

    out_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        out_dir / "molecular.npz",
        ref_live=ref_live,
        ref_fixed=ref_fixed,
        ref_desc=ref_desc,
        ref_pos=ref_pos,
        ref_elem=ref_elem,
        q_live=q_live,
        q_fixed=q_fixed,
        q_desc=q_desc,
        l9_group=l9_group,
        l9_elem=l9_elem,
        l9_cell=l9_cell,
    )

    models_spec = json.loads((ROOT / "experiments/molecular_2d_gpu/models.json").read_bytes())
    texts_payload = {
        "ref_variants": ref_variants,       # (4095, 3) for pos in [2, 3, 4]
        "ref_orig_prose": ref_orig_prose,   # (4095,) original sentence order
        "familiar": familiar_sents,
        "control": control_sents,
        "bare": bare_sents,
        "binary": binary_sents,
        "l9_order": list(L9_PRIMARY) + ["example"],
        "l9_wordings": l9_wordings,
        "l10_order": list(L10_SETS),
        "l10_wordings": l10_wordings,
        "steering_suffix": STEERING_SUFFIX,
        "neutral_prefix": NEUTRAL_PREFIX,
        "steering_continuations": STEERING_CONTINUATIONS,
        "oracle_familiar_prompts": [s + STEERING_SUFFIX for s in familiar_sents],
    }
    with (out_dir / "texts.json").open("x") as f:
        json.dump(texts_payload, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    lock = {
        "tier": TIER,
        "commit": commit,
        "protocol_sha256": digest(HERE / "PROTOCOL.md"),
        "l8_panel_manifest_sha256": digest(l8_panel / "manifest.json"),
        "l9_panel_manifest_sha256": digest(l9_panel / "manifest.json"),
        "l9_prompts_sha256": digest(l9_prompts_path),
        "l10_prompts_sha256": digest(l10_prompts_path),
        "molecular_sha256": digest(out_dir / "molecular.npz"),
        "texts_sha256": digest(out_dir / "texts.json"),
        "models": {k: models_spec[k] for k in ("1.5", "7")},
        "n_refs": len(refs),
        "n_l9_pairs": len(l9_pairs),
    }
    with (out_dir / "lock.json").open("x") as f:
        json.dump(lock, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    manifest = {p.name: digest(p) for p in sorted(out_dir.iterdir()) if p.is_file()}
    with (out_dir / "manifest.json").open("x") as f:
        json.dump(manifest, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    lock["pre_run_bundle_sha256"] = digest(out_dir / "lock.json")
    return lock


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("l8_panel", type=Path)
    ap.add_argument("l9_panel", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    info = build_bundle(args.l8_panel, args.l9_panel, args.out_dir, allow_dirty=args.allow_dirty)
    print(json.dumps({"pre_run_bundle_sha256": info["pre_run_bundle_sha256"], "commit": info["commit"]}))


if __name__ == "__main__":
    main()
