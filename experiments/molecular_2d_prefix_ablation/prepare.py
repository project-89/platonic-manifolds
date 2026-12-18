"""Prepare and seal the deterministic M2D-L15 prefix-ablation bundle from sealed M2D-L14 inputs."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TIER = "PRELIMINARY / EXPLORATORY"

# Shared base prompt (exact M2D-L14 Format B neutral & familiar calibration prompts)
BASE_SUFFIX = "\nRelative ring geometry:"
P_BASE = (
    "A disubstituted benzene ring carries a halogen atom and one other substituent."
    + BASE_SUFFIX
)
FAM_BASE = [
    f"A disubstituted benzene ring carries a halogen atom and one other substituent; the halogen is at the {w} position.{BASE_SUFFIX}"
    for w in ("ortho", "meta", "para")
]

# Block 1: Exact 10-token neutral shared stem (Qwen2.5-7B verified) and 4 token-0 branching sets
BLOCK1_STEM = " in this aromatic ring, the two groups sit on"
BLOCK1_K_VALUES = (0, 1, 3, 6, 10)
# Exact character prefixes corresponding to 10 - K tokens in Qwen2.5-7B tokenizer (re-verified at runtime)
BLOCK1_STEM_PREFIX_BY_K = {
    0: " in this aromatic ring, the two groups sit on",
    1: " in this aromatic ring, the two groups sit",
    3: " in this aromatic ring, the two",
    6: " in this aromatic ring",
    10: "",
}
BLOCK1_CONTINUATIONS = {
    "d_prim": [
        " adjacent carbons on the ring.",
        " carbons separated by one ring carbon.",
        " opposite carbons across the ring.",
    ],
    "d_alt": [
        " neighboring carbons that share a ring bond.",
        " alternate carbons with one carbon between them.",
        " directly opposite carbons across the ring.",
    ],
    "d_num": [
        " consecutive ring corners joined by one bond.",
        " non-adjacent ring corners separated by two bonds.",
        " antipodal ring corners separated by three bonds.",
    ],
    "d_fam": [
        " ortho ring sites.",
        " meta ring sites.",
        " para ring sites.",
    ],
}
BLOCK1_PRIMARY_SETS = ("d_prim", "d_alt", "d_num")
BLOCK1_SET_ORDER = ("d_prim", "d_alt", "d_num", "d_fam")

# Block 2 & Block 3: Exact locked M2D-L9 sets + familiar control
L9_ORDER = ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "example")
FAMILIAR_SENTS = (
    "The halogen is present at the ortho position.",
    "The halogen is present at the meta position.",
    "The halogen is present at the para position.",
)

# Exact longest common token stems for Block 3 (verified bit-exact against Qwen2.5-7B tokenizer)
BLOCK3_STEMS = {
    "a1": " The two groups occupy",
    "a2": " The ring carbons bearing the groups",
    "a3": " The shortest path between the attachment sites follows",
    "a4": " The substituents",
    "b1": " The two groups attach to ring carbons that",
    "b2": " The shortest path along the ring between the attachment sites spans",
    "b3": " The groups occupy",
    "b4": "",
    "example": " The groups are",
    "familiar": " The halogen is present at the",
}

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
    code_dirty = bool(
        subprocess.check_output(
            [
                "git",
                "-C",
                str(ROOT),
                "status",
                "--porcelain",
                "--untracked-files=no",
                "experiments",
                "zero_nn",
                "results",
            ],
            text=True,
        ).strip()
    )
    exp_dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "experiments/molecular_2d_prefix_ablation"],
            text=True,
        ).strip()
    )
    return commit, (code_dirty or exp_dirty)


def verify_unfamiliar_text(text: str, label: str) -> None:
    m = FORBIDDEN_UNFAMILIAR_RE.search(text)
    if m is not None:
        raise ValueError(f"Forbidden familiar token {m.group(0)!r} found in {label}: {text!r}")


def build_texts_payload(l9_prompts: dict) -> dict:
    missing = [k for k in L9_ORDER if k not in l9_prompts]
    if missing:
        raise ValueError(f"Missing L9 wording sets: {missing}")

    # Validate Block 1 unfamiliar continuations and stem prefixes
    verify_unfamiliar_text(BLOCK1_STEM, "block1.stem")
    for k in BLOCK1_K_VALUES:
        sub = BLOCK1_STEM_PREFIX_BY_K[k]
        if not BLOCK1_STEM.startswith(sub):
            raise ValueError(f"Block 1 stem prefix mismatch for K={k}: {sub!r}")
    for key in BLOCK1_PRIMARY_SETS:
        for ci, s in enumerate(BLOCK1_CONTINUATIONS[key]):
            verify_unfamiliar_text(s, f"block1.{key}[{ci}]")

    block1_cal_by_k = {
        str(k): [fb + BLOCK1_STEM_PREFIX_BY_K[k] for fb in FAM_BASE]
        for k in BLOCK1_K_VALUES
    }

    # Block 2 (exact M2D-L14 Format B) and Block 3 (branch-aligned exact M2D-L9 sentences)
    format_b_conts: dict[str, list[str]] = {}
    block3_sets: dict[str, dict] = {}
    all_l9_and_fam = list(L9_ORDER) + ["familiar"]

    for name in all_l9_and_fam:
        raw_sents = list(FAMILIAR_SENTS) if name == "familiar" else list(l9_prompts[name])
        if len(raw_sents) != 3:
            raise ValueError(f"Expected 3 sentences in set {name}")
        full_conts = [" " + s.strip() for s in raw_sents]
        if name != "familiar":
            for ci, s in enumerate(full_conts):
                verify_unfamiliar_text(s, f"format_b.{name}[{ci}]")
        format_b_conts[name] = full_conts

        stem = BLOCK3_STEMS[name]
        tails = []
        for ci, fc in enumerate(full_conts):
            if not fc.startswith(stem):
                raise ValueError(f"Block 3 stem mismatch on {name}[{ci}]: {fc!r} does not start with {stem!r}")
            tail = fc[len(stem):]
            if not tail:
                raise ValueError(f"Empty tail after stem on {name}[{ci}]")
            tails.append(tail)
        block3_sets[name] = {
            "stem": stem,
            "neutral_prefix": P_BASE + stem,
            "calibration_prompts": [fb + stem for fb in FAM_BASE],
            "tails": tails,
            "full_continuations": full_conts,
        }

    return {
        "base_neutral_prefix": P_BASE,
        "base_calibration_prompts": list(FAM_BASE),
        "block1_decay": {
            "base_prefix": P_BASE,
            "shared_stem": BLOCK1_STEM,
            "full_prefix": P_BASE + BLOCK1_STEM,
            "k_values": list(BLOCK1_K_VALUES),
            "stem_prefix_by_k": {str(k): BLOCK1_STEM_PREFIX_BY_K[k] for k in BLOCK1_K_VALUES},
            "calibration_prompts_by_k": block1_cal_by_k,
            "continuations": BLOCK1_CONTINUATIONS,
            "primary_sets": list(BLOCK1_PRIMARY_SETS),
            "set_order": list(BLOCK1_SET_ORDER),
        },
        "block2_format_b": {
            "neutral_prefix": P_BASE,
            "calibration_prompts": list(FAM_BASE),
            "continuations": format_b_conts,
            "primary_sets": list(L9_ORDER[:8]),
            "set_order": all_l9_and_fam,
        },
        "block3_branch": {
            "base_prefix": P_BASE,
            "primary_sets": list(L9_ORDER[:8]),
            "set_order": all_l9_and_fam,
            "sets": block3_sets,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src_bundle_dir", type=Path, help="Path to sealed M2D-L14 (or M2D-L13) bundle directory")
    ap.add_argument("out_dir", type=Path, help="Output directory for sealed M2D-L15 bundle")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    commit, dirty = git_head()
    if dirty and not args.allow_dirty:
        raise SystemExit(
            "ERROR: tracked code or experiments/molecular_2d_prefix_ablation has uncommitted changes. "
            "Commit first or pass --allow-dirty."
        )

    src_dir = args.src_bundle_dir.resolve()
    src_manifest = json.loads((src_dir / "manifest.json").read_bytes())
    for name, expected in src_manifest.items():
        if digest(src_dir / name) != expected:
            raise ValueError(f"Source bundle integrity failure on {name}")
    src_lock = json.loads((src_dir / "lock.json").read_bytes())
    src_mol_path = src_dir / "molecular.npz"
    src_mol_sha = digest(src_mol_path)
    if src_mol_sha != src_lock["molecular_sha256"]:
        raise ValueError("Source molecular.npz SHA mismatch vs lock.json")

    model_spec = src_lock["model"] if "model" in src_lock else src_lock["models"]["7"]

    mol = dict(np.load(src_mol_path))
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

    l9_prompts_path = ROOT / "experiments/molecular_2d_wording/prompts.json"
    l9_prompts = json.loads(l9_prompts_path.read_bytes())
    texts_payload = build_texts_payload(l9_prompts)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    out_mol_path = out_dir / "molecular.npz"
    out_mol_path.write_bytes(src_mol_path.read_bytes())
    assert digest(out_mol_path) == src_mol_sha

    with (out_dir / "texts.json").open("x") as f:
        json.dump(texts_payload, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    lock = {
        "tier": TIER,
        "experiment": "M2D-L15",
        "commit": commit,
        "dirty": dirty,
        "protocol_sha256": digest(HERE / "PROTOCOL.md"),
        "source_bundle_manifest_sha256": digest(src_dir / "manifest.json"),
        "source_bundle_lock_sha256": digest(src_dir / "lock.json"),
        "l9_prompts_sha256": digest(l9_prompts_path),
        "molecular_sha256": src_mol_sha,
        "texts_sha256": digest(out_dir / "texts.json"),
        "model": model_spec,
        "n_refs": int(src_lock["n_refs"]),
        "n_l8_pairs": int(src_lock["n_l8_pairs"]),
        "n_l9_pairs": int(src_lock["n_l9_pairs"]),
    }
    with (out_dir / "lock.json").open("x") as f:
        json.dump(lock, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    manifest = {p.name: digest(p) for p in sorted(out_dir.iterdir()) if p.is_file()}
    with (out_dir / "manifest.json").open("x") as f:
        json.dump(manifest, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    print(
        f"Prepared sealed M2D-L15 bundle at {out_dir}\n"
        f"  commit={commit[:10]} dirty={dirty}\n"
        f"  molecular_sha256={src_mol_sha[:16]}...\n"
        f"  block1 continuations={sum(len(v) for v in texts_payload['block1_decay']['continuations'].values())}\n"
        f"  block2/3 continuations={sum(len(v) for v in texts_payload['block2_format_b']['continuations'].values())}",
        flush=True,
    )


if __name__ == "__main__":
    main()
