"""Package locked L8/L9/L10 molecular arrays (512D + 256D topological) and composition-ablation prompts for M2D-L13A.

Zero LLM inference, zero test scoring, strict scaffold/connectivity disjointness and forbidden-word regex checks.
"""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_llm_positions.prepare import (
    CELLS,
    ELEMENTS,
    GROUPS,
    L9_PRIMARY,
    L10_SETS,
    NEUTRAL_PREFIX,
    POSITIONS,
    STEERING_CONTINUATIONS,
    STEERING_SUFFIX,
    WORDS,
    digest,
    git_head_clean,
    make_position_variants,
    verify_manifest,
)

TIER = "PRELIMINARY / EXPLORATORY"
ELEM_NAMES = {"F": "fluorine", "Cl": "chlorine", "Br": "bromine"}
FORBIDDEN_RE = re.compile(r"\b(ortho|meta|para)\b", re.IGNORECASE)


def extract_recipe_only(prose: str, pos: int) -> str:
    """Return Sentences 2-3 (whole-molecule composition counts) strictly without the position sentence."""
    parts = [s.strip() for s in prose.split(".") if s.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 sentences in L8 prose, got {len(parts)}: {prose!r}")
    word = WORDS[pos]
    marker = f" is {word} to "
    if parts[0].count(marker) != 1 or any(marker in p for p in parts[1:]):
        raise ValueError(f"Unexpected position sentence structure: {prose!r}")
    recipe = f"{parts[1]}. {parts[2]}."
    if FORBIDDEN_RE.search(recipe):
        raise ValueError(f"Position word leaked into recipe_only: {recipe!r}")
    return recipe


def build_bundle(
    l8_panel: Path,
    l9_panel: Path,
    topo_dir: Path,
    out_dir: Path,
    *,
    allow_dirty: bool = False,
) -> dict:
    commit = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        if allow_dirty
        else git_head_clean(ROOT)
    )
    for folder in (l8_panel, l9_panel, topo_dir):
        verify_manifest(folder)

    refs = json.loads((l8_panel / "references.json").read_bytes())
    l8_pairs = json.loads((l8_panel / "pairs.json").read_bytes())
    l9_pairs = json.loads((l9_panel / "pairs.json").read_bytes())

    if len(refs) != 4095 or len(l8_pairs) != 960 or len(l9_pairs) != 900:
        raise ValueError(f"Unexpected counts: refs={len(refs)}, l8_pairs={len(l8_pairs)}, l9_pairs={len(l9_pairs)}")

    # Strict disjointness across all 5,955 scaffolds and 7,815 connectivity keys
    all_scaffolds = [r["scaffold"] for r in refs] + [p["scaffold"] for p in l8_pairs + l9_pairs]
    if len(set(all_scaffolds)) != len(all_scaffolds):
        raise ValueError("Scaffold overlap across L8 refs / L8 pairs / L9 pairs")
    all_keys = [r["key"] for r in refs] + [k for p in l8_pairs + l9_pairs for k in p["key"]]
    if len(set(all_keys)) != len(all_keys):
        raise ValueError("Connectivity key overlap across L8 refs / L8 pairs / L9 pairs")

    ref_pos = np.array([int(r["position"]) for r in refs], dtype=np.int32)
    ref_elem = np.array([ELEMENTS.index(r["element"]) for r in refs], dtype=np.int32)
    if not np.all(np.bincount(ref_elem * 3 + (ref_pos - 2), minlength=9) == 455):
        raise ValueError("L8 references are not balanced 455 per halogen x site cell")

    l8p_group = np.array([GROUPS.index(p["group"]) for p in l8_pairs], dtype=np.int32)
    l8p_elem = np.array([ELEMENTS.index(p["element"]) for p in l8_pairs], dtype=np.int32)
    if not all(p["positions"] == list(map(int, p["group"].split("-"))) for p in l8_pairs):
        raise ValueError("L8 pair position order mismatch")

    l9_group = np.array([GROUPS.index(p["group"]) for p in l9_pairs], dtype=np.int32)
    l9_elem = np.array([ELEMENTS.index(p["element"]) for p in l9_pairs], dtype=np.int32)
    l9_cell = np.array([CELLS.index((p["group"], p["element"])) for p in l9_pairs], dtype=np.int32)
    if not np.all(np.bincount(l9_cell, minlength=9) == 100):
        raise ValueError("L9 pairs are not balanced 100 per halogen x contrast cell")
    if not all(p["positions"] == list(map(int, p["group"].split("-"))) for p in l9_pairs):
        raise ValueError("L9 pair position order mismatch")

    with np.load(l8_panel / "physical.npz") as z8, np.load(l9_panel / "physical.npz") as z9, np.load(
        topo_dir / "topo_manifold.npz"
    ) as zt:
        n_ref = len(refs)
        ref_live = z8["live"][:n_ref].astype(np.float32)
        ref_fixed = z8["fixed"][:n_ref].astype(np.float32)
        ref_desc = z8["desc"][:n_ref].astype(np.float64)
        l8p_live = z8["live"][n_ref:].astype(np.float32)
        l8p_fixed = z8["fixed"][n_ref:].astype(np.float32)
        l8p_desc = z8["desc"][n_ref:].astype(np.float64)

        q_live = z9["live"].astype(np.float32)
        q_fixed = z9["fixed"].astype(np.float32)
        q_desc = z9["desc"].astype(np.float64)

        ref_topo_live = zt["ref_live"].astype(np.float32)
        ref_topo_fixed = zt["ref_fixed"].astype(np.float32)
        l8p_topo_live = zt["l8_pair_live"].astype(np.float32)
        l8p_topo_fixed = zt["l8_pair_fixed"].astype(np.float32)
        q_topo_live = zt["l9_pair_live"].astype(np.float32)
        q_topo_fixed = zt["l9_pair_fixed"].astype(np.float32)

    all_arrays = (
        ref_live, ref_fixed, ref_desc,
        l8p_live, l8p_fixed, l8p_desc,
        q_live, q_fixed, q_desc,
        ref_topo_live, ref_topo_fixed,
        l8p_topo_live, l8p_topo_fixed,
        q_topo_live, q_topo_fixed,
    )
    for arr in all_arrays:
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite molecular array encountered")

    if l8p_live.shape != (2 * len(l8_pairs), 512) or q_live.shape != (2 * len(l9_pairs), 512):
        raise ValueError("Unexpected 512D physical.npz shapes")
    if l8p_topo_live.shape != (2 * len(l8_pairs), 256) or q_topo_live.shape != (2 * len(l9_pairs), 256):
        raise ValueError("Unexpected 256D topo_manifold.npz shapes")

    # Build prompt sets for composition ablation ladder:
    # 1. Reordered full 3-sentence L8 prose (3 position variants per ref for exact label swaps)
    ref_variants = [make_position_variants(r["prose"], int(r["position"])) for r in refs]
    # 2. Recipe-only Sentences 2-3 (zero position word!) for contextual recipe subtraction
    ref_recipe_only = [extract_recipe_only(r["prose"], int(r["position"])) for r in refs]
    # 3. Stripped position-only 9 element x site sentences (Sentence 1 alone, zero carbon/ring/bond counts!)
    stripped_pos_9 = [
        f"The {ELEM_NAMES[e]} atom is {WORDS[p]} to the other substituent on a benzene ring."
        for e in ELEMENTS
        for p in POSITIONS
    ]
    # 4. Pure position-only 3 familiar sentences (matching oracle_familiar!)
    familiar_sents = [f"The halogen is present at the {WORDS[p]} position." for p in POSITIONS]
    control_sents = [f"The groups are in the {WORDS[p]} position." for p in POSITIONS]
    bare_sents = [WORDS[p] for p in POSITIONS]
    binary_sents = ["adjacent", "opposite"]

    l9_prompts_path = ROOT / "experiments/molecular_2d_wording/prompts.json"
    l10_prompts_path = ROOT / "experiments/molecular_2d_text_only/prompts.json"
    l9_prompts = json.loads(l9_prompts_path.read_bytes())
    l10_prompts = json.loads(l10_prompts_path.read_bytes())
    l9_wordings = {k: l9_prompts[k] for k in (*L9_PRIMARY, "example")}
    l10_wordings = {k: l10_prompts[k] for k in L10_SETS}

    # Verify zero leakage of complete ortho/meta/para words or digits into unfamiliar sets & continuations
    for group_name, mapping in (("L9", l9_wordings), ("L10", l10_wordings)):
        for k, triplet in mapping.items():
            if len(triplet) != 3:
                raise ValueError(f"{group_name}/{k} must have 3 sentences")
            for s in triplet:
                if FORBIDDEN_RE.search(s) or any(ch.isdigit() for ch in s):
                    raise ValueError(f"Forbidden label/digit in {group_name}/{k}: {s!r}")
    for key in ("unfamiliar_primary", "unfamiliar_alt"):
        for s in STEERING_CONTINUATIONS[key]:
            if FORBIDDEN_RE.search(s) or any(ch.isdigit() for ch in s):
                raise ValueError(f"Forbidden label/digit in steering/{key}: {s!r}")

    out_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        out_dir / "molecular.npz",
        ref_live=ref_live,
        ref_fixed=ref_fixed,
        ref_desc=ref_desc,
        ref_pos=ref_pos,
        ref_elem=ref_elem,
        l8p_live=l8p_live,
        l8p_fixed=l8p_fixed,
        l8p_desc=l8p_desc,
        l8p_group=l8p_group,
        l8p_elem=l8p_elem,
        q_live=q_live,
        q_fixed=q_fixed,
        q_desc=q_desc,
        l9_group=l9_group,
        l9_elem=l9_elem,
        l9_cell=l9_cell,
        ref_topo_live=ref_topo_live,
        ref_topo_fixed=ref_topo_fixed,
        l8p_topo_live=l8p_topo_live,
        l8p_topo_fixed=l8p_topo_fixed,
        q_topo_live=q_topo_live,
        q_topo_fixed=q_topo_fixed,
    )

    models_spec = json.loads((ROOT / "experiments/molecular_2d_gpu/models.json").read_bytes())
    texts_payload = {
        "ref_variants": ref_variants,           # (4095, 3)
        "ref_recipe_only": ref_recipe_only,     # (4095,)
        "stripped_pos_9": stripped_pos_9,       # (9,) ordered elem * 3 + (pos - 2)
        "familiar": familiar_sents,             # (3,)
        "control": control_sents,               # (3,)
        "bare": bare_sents,                     # (3,)
        "binary": binary_sents,                 # (2,)
        "l9_order": list(L9_PRIMARY) + ["example"],
        "l9_wordings": l9_wordings,
        "l10_order": list(L10_SETS),
        "l10_wordings": l10_wordings,
        "steering_suffix": STEERING_SUFFIX,
        "neutral_prefix": NEUTRAL_PREFIX,
        "steering_continuations": STEERING_CONTINUATIONS,
        "oracle_familiar_prompts": [s + STEERING_SUFFIX for s in familiar_sents],
        "stripped_pos_9_steer_prompts": [s + STEERING_SUFFIX for s in stripped_pos_9],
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
        "topo_manifest_sha256": digest(topo_dir / "manifest.json"),
        "l9_prompts_sha256": digest(l9_prompts_path),
        "l10_prompts_sha256": digest(l10_prompts_path),
        "molecular_sha256": digest(out_dir / "molecular.npz"),
        "texts_sha256": digest(out_dir / "texts.json"),
        "models": {k: models_spec[k] for k in ("1.5", "7")},
        "n_refs": len(refs),
        "n_l8_pairs": len(l8_pairs),
        "n_l9_pairs": len(l9_pairs),
    }
    with (out_dir / "lock.json").open("x") as f:
        json.dump(lock, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")
    manifest = {p.name: digest(p) for p in sorted(out_dir.iterdir()) if p.is_file()}
    with (out_dir / "manifest.json").open("x") as f:
        json.dump(manifest, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")
    return lock


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("l8_panel", type=Path)
    ap.add_argument("l9_panel", type=Path)
    ap.add_argument("topo_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    lock = build_bundle(args.l8_panel, args.l9_panel, args.topo_dir, args.out_dir, allow_dirty=args.allow_dirty)
    print(f"Prepared verified M2D-L13A GPU bundle at {args.out_dir} (commit {lock['commit'][:10]})")


if __name__ == "__main__":
    main()
