"""Prepare and seal the M2D-L19A bundle (chat texts, pinned Instruct checkpoints, & verified L16_FRESH live+static arrays).

Usage:
  uv run --no-project --python 3.11 --with numpy==2.4.6 \
    python -B experiments/molecular_2d_free_gen/prepare.py \
      <l18_bundle_dir> <l17_bundle_dir> <out_dir>
"""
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

PINNED_SOURCE_SHA256 = {
    "molecular_l18.npz": "76b8b2bd0356ba9b176a56302cbab7432815db787593fd4c912e80e2a588784c",
    "texts.json": "443cae00a216257e6b334c9abd8f048e5e2acd85321533bdadcf794977f30009",
    "molecular_l17.npz": "dfa748264209352ca4f9941e2e421244c355832a3196dcfd1f07c92e35815d92",
}

SHARED_L16_KEYS = (
    "ref_topo_live",
    "l8p_topo_live",
    "q16_topo_live",
    "ref_desc",
    "l8p_desc",
    "q16_desc",
    "l8p_group",
    "l16_group",
    "l16_cell",
)

STATIC_L16_KEYS = (
    "ref_topo_static_e2e",
    "l8p_topo_static_e2e",
    "q16_topo_static_e2e",
)

INSTRUCT_MODELS = {
    "qwen": {
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "layers": 28,
        "hidden": 3584,
        "primary_cut": 21,
        "secondary_cut": 18,
        "weight_bytes": 15231271888,
        "files": {
            "config.json": "7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c",
            "generation_config.json": "3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f",
            "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
            "model-00001-of-00004.safetensors": "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7",
            "model-00002-of-00004.safetensors": "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185",
            "model-00003-of-00004.safetensors": "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",
            "model-00004-of-00004.safetensors": "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd",
            "model.safetensors.index.json": "624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028",
            "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
            "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
            "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
        },
    },
    "olmo2": {
        "repo": "allenai/OLMo-2-1124-7B-Instruct",
        "revision": "470b1fba1ae01581f270116362ee4aa1b97f4c84",
        "layers": 32,
        "hidden": 4096,
        "primary_cut": 24,
        "secondary_cut": 20,
        "weight_bytes": 14597276128,
        "files": {
            "config.json": "ff8cc8709a229515676797ab6f343a09391041c9a8fbbc78bfec5be4c2e3664e",
            "generation_config.json": "73e7f06e4ea172c6edeb1a44cab4a603e76962a85ea7ef3245769ba46ca23a30",
            "merges.txt": "b6fe424e334903f7fb84d3a106d9730455f4744b9fe3c21ee136d97a00e72502",
            "model-00001-of-00003.safetensors": "05ae91e1171f1f1753b23df3a5a6740d89da377932b33a1661bb7485d6ec530e",
            "model-00002-of-00003.safetensors": "0d41b81fe0d7e4c1d673a77beded5ee77080e39d6a6940b523e82f61eaa1dcbd",
            "model-00003-of-00003.safetensors": "51d701cc400703094ae4b6434b067ee8810056170ce4703e93b2f5b2cb93a51d",
            "model.safetensors.index.json": "e3ade1329e38dc608cf6588a7a5d52df2d4d0eb0042d8cdc690a5e349c0963fd",
            "special_tokens_map.json": "78afb564e81264029b25f9caf24bda2521d5bdaeff5cd3fdbc01d3da2e8ce2f2",
            "tokenizer.json": "73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca",
            "tokenizer_config.json": "50c412c57d832057a3d5db42064c741f751e570f7c8788f037bfb0d2dd6e5f49",
            "vocab.json": "9e14712c91b37c7aab74b1306baa46ac342d620637a4b44523cdc3aec7d24195",
        },
    },
}

SYSTEM_PROMPT = "You are a concise organic chemistry assistant."

CAL_NEUTRAL_USER = (
    "Write one concise declarative chemistry sentence describing the relative ring geometry "
    "of the two substituents on a disubstituted benzene ring carrying a halogen atom and one other substituent."
)

CAL_FAMILIAR_USERS = [
    (
        "Write one concise declarative chemistry sentence describing the relative ring geometry "
        "of the two substituents on a disubstituted benzene ring carrying a halogen atom and one other substituent; "
        f"the halogen is at the {w} position."
    )
    for w in ("ortho", "meta", "para")
]

FREE_GEN_PROMPTS = {
    "gen_spatial_open": {
        "user": (
            "Write one concise declarative chemistry sentence stating a single concrete relative spacing "
            "of the two substituents around a planar disubstituted benzene ring carrying a halogen atom "
            "and one other substituent. Commit to one specific ring arrangement directly without hedging, "
            "listing alternatives, or asking for more information."
        ),
        "lead_in": "Here, the two substituents on the benzene ring are",
        "wording_blind": True,
    },
    "gen_term_direct": {
        "user": (
            "Complete a single-sentence chemistry note for a disubstituted benzene ring carrying a halogen "
            "atom and one other substituent by naming exactly one ring-position isomer (ortho, meta, or para). "
            "State only the chosen isomer in one short declarative sentence without mentioning the other isomers, "
            "hedging, or asking for more information."
        ),
        "lead_in": "For this disubstituted benzene, the halogen and the other substituent are in the",
        "wording_blind": False,
    },
}

FORBIDDEN_ATLAS_WORDS = re.compile(
    r"\b(ortho|meta|para|1,2|1,3|1,4|adjacent|opposite|neighboring|neighbor|flank|between|separated|"
    r"equal|single|one|two|three|no|occupy|follows|attach|spans|corners|arc|arcs|shortest|path|"
    r"bearing|share|bond|bonds|divide|unsubstituted|direct|directly|cis|trans|180|120|60)\b",
    re.IGNORECASE,
)

FORBIDDEN_OPEN_SPATIAL_WORDS = re.compile(
    r"\b(ortho|meta|para|1\s*,\s*2|1\s*,\s*3|1\s*,\s*4|adjacent|opposite|neighbo(?:u)?ring|neighbor|"
    r"consecutive|alternating|cis|trans|180|120|60|across|separated|intervening|flank)\b",
    re.IGNORECASE,
)


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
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
            ["git", "-C", str(ROOT), "status", "--porcelain", "experiments/molecular_2d_free_gen"],
            text=True,
        ).strip()
    )
    return commit, (code_dirty or exp_dirty)


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z]+", s.lower())


def _ngrams(ws: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(ws[i : i + n]) for i in range(max(0, len(ws) - n + 1))}


def verify_texts_disjoint_and_blind(texts_l19a: dict) -> dict:
    """Verify zero forbidden spatial words and zero 2-gram/3-gram overlap of generic clauses with all test prompts."""
    clauses = texts_l19a["calibration"]["generic_atlas_clauses"]
    if len(clauses) != 8:
        raise ValueError(f"Expected 8 generic calibration clauses, got {len(clauses)}")

    # 1. Zero spatial-answer terms in system, neutral calibration prompt, and wording-blind free-gen prompt
    blind_fields = {
        "system_prompt": texts_l19a["system_prompt"],
        "cal_neutral_user": texts_l19a["calibration"]["neutral_user"],
        "gen_spatial_open.user": texts_l19a["free_gen_prompts"]["gen_spatial_open"]["user"],
        "gen_spatial_open.lead_in": texts_l19a["free_gen_prompts"]["gen_spatial_open"]["lead_in"],
    }
    for fname, fval in blind_fields.items():
        m = FORBIDDEN_OPEN_SPATIAL_WORDS.search(fval)
        if m:
            raise ValueError(f"Forbidden spatial term {m.group(0)!r} found in wording-blind field {fname!r}")

    # 2. Gather all forced-choice test continuations (excluding 'familiar') + all free-gen lead-ins
    fc = texts_l19a["forced_choice"]
    test_strings: list[str] = []
    for sname in fc["set_order"]:
        if sname == "familiar":
            continue
        test_strings.extend(fc["continuations"][sname])
    for fg_cfg in texts_l19a["free_gen_prompts"].values():
        test_strings.append(fg_cfg["lead_in"])

    test_2g = set().union(*(_ngrams(_words(s), 2) for s in test_strings))
    test_3g = set().union(*(_ngrams(_words(s), 3) for s in test_strings))

    for idx, clause in enumerate(clauses):
        if clause.startswith(" "):
            raise ValueError(f"Chat calibration clause {idx} must not have a leading space: {clause!r}")
        m = FORBIDDEN_ATLAS_WORDS.search(clause)
        if m:
            raise ValueError(f"Forbidden word {m.group(0)!r} in generic clause {idx}: {clause!r}")
        ws = _words(clause)
        ov2 = _ngrams(ws, 2) & test_2g
        ov3 = _ngrams(ws, 3) & test_3g
        if ov2 or ov3:
            raise ValueError(f"Lexical overlap in generic clause {idx}: 2g={ov2}, 3g={ov3}")

    return {
        "n_clauses": len(clauses),
        "n_test_strings_checked": len(test_strings),
        "max_2gram_overlap": 0,
        "max_3gram_overlap": 0,
        "wording_blind_fields_clean": True,
    }


def build_texts_l19a(l18_texts: dict) -> dict:
    hal = l18_texts["halogen"]
    clauses = [c.lstrip(" ") for c in hal["generic_atlas_clauses"]]
    conts = {k: [s.lstrip(" ") for s in v] for k, v in hal["continuations"].items()}
    payload = {
        "experiment": "M2D-L19A",
        "system_prompt": SYSTEM_PROMPT,
        "calibration": {
            "neutral_user": CAL_NEUTRAL_USER,
            "familiar_users": list(CAL_FAMILIAR_USERS),
            "generic_atlas_clauses": clauses,
        },
        "forced_choice": {
            "set_order": list(hal["set_order"]),
            "continuations": conts,
        },
        "free_gen_prompts": FREE_GEN_PROMPTS,
    }
    verify_texts_disjoint_and_blind(payload)
    return payload


def verify_and_assemble_molecular_arrays(l18_mol: dict[str, np.ndarray], l17_mol: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict]:
    """Assert bit-exact agreement on shared L16_FRESH arrays, finiteness, and split balance; merge static_e2e."""
    out: dict[str, np.ndarray] = {}
    for k in SHARED_L16_KEYS:
        if k not in l18_mol or k not in l17_mol:
            raise KeyError(f"Missing required L16_FRESH key {k!r}")
        if not np.array_equal(l18_mol[k], l17_mol[k]):
            raise ValueError(f"Shared L16_FRESH array mismatch between molecular_l18.npz and molecular_l17.npz: {k}")
        out[k] = l18_mol[k]

    if "l16_free_gen_pair_idx" not in l18_mol:
        raise KeyError("Missing 'l16_free_gen_pair_idx' in molecular_l18.npz")
    fg_idx = l18_mol["l16_free_gen_pair_idx"].astype(np.int32)
    out["l16_free_gen_pair_idx"] = fg_idx

    for k in STATIC_L16_KEYS:
        if k not in l17_mol:
            raise KeyError(f"Missing required static control key {k!r} in molecular_l17.npz")
        out[k] = l17_mol[k]

    for k, arr in out.items():
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in molecular array {k!r}")

    # Schema & split invariants
    n_ref = int(out["ref_topo_live"].shape[0])
    n_cal_pairs = int(out["l8p_group"].shape[0])
    n_test_pairs = int(out["l16_group"].shape[0])
    if out["ref_topo_static_e2e"].shape != out["ref_topo_live"].shape:
        raise ValueError("ref_topo_static_e2e shape mismatch")
    if out["l8p_topo_live"].shape != (2 * n_cal_pairs, out["ref_topo_live"].shape[1]):
        raise ValueError("l8p_topo_live shape mismatch")
    if out["l8p_topo_static_e2e"].shape != out["l8p_topo_live"].shape:
        raise ValueError("l8p_topo_static_e2e shape mismatch")
    if out["q16_topo_live"].shape != (2 * n_test_pairs, out["ref_topo_live"].shape[1]):
        raise ValueError("q16_topo_live shape mismatch")
    if out["q16_topo_static_e2e"].shape != out["q16_topo_live"].shape:
        raise ValueError("q16_topo_static_e2e shape mismatch")
    if out["l16_cell"].shape != (n_test_pairs,):
        raise ValueError("l16_cell shape mismatch")

    if len(np.unique(fg_idx)) != len(fg_idx):
        raise ValueError("Duplicate pair indices in l16_free_gen_pair_idx")
    if int(fg_idx.min()) < 0 or int(fg_idx.max()) >= n_test_pairs:
        raise ValueError("Out-of-range pair index in l16_free_gen_pair_idx")
    fg_cells = out["l16_cell"][fg_idx]
    uniq_cells, cell_counts = np.unique(fg_cells, return_counts=True)
    if len(uniq_cells) != 9 or len(set(cell_counts.tolist())) != 1:
        raise ValueError(f"Unbalanced free_gen strata: cells={uniq_cells.tolist()}, counts={cell_counts.tolist()}")

    stats = {
        "n_ref": n_ref,
        "n_cal_pairs": n_cal_pairs,
        "n_test_pairs": n_test_pairs,
        "n_free_gen_pairs": int(len(fg_idx)),
        "free_gen_per_cell": int(cell_counts[0]),
        "dim_topo": int(out["ref_topo_live"].shape[1]),
        "dim_desc": int(out["ref_desc"].shape[1]),
    }
    return out, stats


def seal_bundle(
    l18_bundle_dir: Path,
    l17_bundle_dir: Path,
    out_dir: Path,
    *,
    commit: str,
    dirty: bool,
    verify_pinned_source_shas: bool = True,
) -> dict:
    l18_mol_path = l18_bundle_dir / "molecular_l18.npz"
    l18_texts_path = l18_bundle_dir / "texts.json"
    l17_mol_path = l17_bundle_dir / "molecular_l17.npz"

    l18_mol_sha = digest(l18_mol_path)
    l18_texts_sha = digest(l18_texts_path)
    l17_mol_sha = digest(l17_mol_path)

    if verify_pinned_source_shas:
        if l18_mol_sha != PINNED_SOURCE_SHA256["molecular_l18.npz"]:
            raise ValueError(f"molecular_l18.npz SHA mismatch: {l18_mol_sha}")
        if l18_texts_sha != PINNED_SOURCE_SHA256["texts.json"]:
            raise ValueError(f"texts.json SHA mismatch: {l18_texts_sha}")
        if l17_mol_sha != PINNED_SOURCE_SHA256["molecular_l17.npz"]:
            raise ValueError(f"molecular_l17.npz SHA mismatch: {l17_mol_sha}")

    l18_texts = json.loads(l18_texts_path.read_bytes())
    texts_l19a = build_texts_l19a(l18_texts)
    disjoint_info = verify_texts_disjoint_and_blind(texts_l19a)

    l18_mol = dict(np.load(l18_mol_path))
    l17_mol = dict(np.load(l17_mol_path))
    mol_l19a, mol_stats = verify_and_assemble_molecular_arrays(l18_mol, l17_mol)

    out_dir.mkdir(parents=True, exist_ok=True)
    mol_out_path = out_dir / "molecular_l19a.npz"
    np.savez_compressed(mol_out_path, **mol_l19a)

    texts_out_path = out_dir / "texts_l19a.json"
    texts_out_path.write_text(json.dumps(texts_l19a, sort_keys=True, indent=2) + "\n")

    lock = {
        "experiment": "M2D-L19A",
        "tier": TIER,
        "prior_panel_reuse_note": (
            "Reuses sealed L16_FRESH molecular panel (900 pairs, 180 stratified free_gen pairs) "
            "from M2D-L17/M2D-L18 for apples-to-apples base-vs-Instruct comparison; classified PRELIMINARY / EXPLORATORY."
        ),
        "commit": commit,
        "dirty": dirty,
        "protocol_sha256": digest(HERE / "PROTOCOL.md"),
        "prepare_sha256": digest(HERE / "prepare.py"),
        "run_gpu_sha256": digest(HERE / "run_gpu.py"),
        "analyze_sha256": digest(HERE / "analyze.py"),
        "source_molecular_l18_sha256": l18_mol_sha,
        "source_texts_l18_sha256": l18_texts_sha,
        "source_molecular_l17_sha256": l17_mol_sha,
        "molecular_l19a_sha256": digest(mol_out_path),
        "texts_l19a_sha256": digest(texts_out_path),
        "molecular_stats": mol_stats,
        "lexical_disjointness": disjoint_info,
        "models": INSTRUCT_MODELS,
    }
    lock_out_path = out_dir / "lock_l19a.json"
    lock_out_path.write_text(json.dumps(lock, sort_keys=True, indent=2) + "\n")

    manifest = {
        "molecular_l19a.npz": digest(mol_out_path),
        "texts_l19a.json": digest(texts_out_path),
        "lock_l19a.json": digest(lock_out_path),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return lock


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("l18_bundle_dir", type=Path)
    ap.add_argument("l17_bundle_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    commit, dirty = git_head()
    if dirty and not args.allow_dirty:
        raise SystemExit(
            "ERROR: tracked code or experiments/molecular_2d_free_gen has uncommitted changes. "
            "Commit first or pass --allow-dirty."
        )

    lock = seal_bundle(
        args.l18_bundle_dir.resolve(),
        args.l17_bundle_dir.resolve(),
        args.out_dir.resolve(),
        commit=commit,
        dirty=dirty,
        verify_pinned_source_shas=True,
    )
    print(f"[M2D-L19A prepare] SEALED bundle at {args.out_dir.resolve()}", flush=True)
    print(f"  molecular_l19a.npz sha256: {lock['molecular_l19a_sha256']}", flush=True)
    print(f"  texts_l19a.json    sha256: {lock['texts_l19a_sha256']}", flush=True)
    print(f"  molecular_stats:           {lock['molecular_stats']}", flush=True)


if __name__ == "__main__":
    main()
