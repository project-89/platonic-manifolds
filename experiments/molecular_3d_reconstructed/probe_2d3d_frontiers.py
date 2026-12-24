"""Self-contained Colab GPU Multi-Frontier Diagnostic Screen (pre-M3D-27 design reconnaissance).

Runs FOUR fast, high-signal empirical diagnostics in one Colab session:
  1. Frontier 1 (13B/14B T4 Scale Check, requires >= 38 GiB VRAM):
       Literal-text R/S viewpoint-reversal positive control ("away from" vs "toward", 6 slots)
       on Qwen/Qwen2.5-14B-Instruct (cf98f3b3...) and allenai/OLMo-2-1124-13B-Instruct (3a5c85ba...).
       If either clears >= 3/6 bilateral on literal text R/S, also runs 3-depth steered chiral
       viewpoint-reversal (50% / 62.5% / 75% depth).
  2. Frontier 2 (2D Vector Prompt Taring t* in R^2 for 3-Class ortho/meta/para Free Gen on Dual-7B):
       Maps the 100% molecule-blind 2D phase diagram over a 17x17 grid in [-1.5, +1.5]^2 on
       gen_term_direct and gen_spatial_open (M2D-L19A locked prompts & negation-safe parser),
       locates the molecule-blind triple-point tare t* in R^2, and evaluates on 180 unseen
       disjoint-scaffold 2D halogen-benzene pairs (360 mols = 120 each ortho/meta/para):
       untared (alpha=0.75, 1.0) vs tared_2d_live vs tared_2d_swap vs tare_only!
  3. Frontier 3 (Digit-Free Qualitative 3-Level 3D Ring Puckering Screen on Dual-7B):
       Sweeps a 65-point molecule-blind 1D grid u in [-2.0, +2.0] across 3 digit-free prompts
       asking whether a six-membered ring is flat/planar vs moderately bent vs strongly puckered,
       testing for a 3-tier monotonic verbal ladder with two distinct thresholds t1 < t2.
  4. Frontier 4 (Joint 2D + 3D Subspace Orthogonality & Zero-Shot 8-Way Compositional Stacking on Dual-7B):
       Independently calibrates 4 single-axis atlases (pol, chem, ring3d, chiral3d) with ZERO
       combinatorial examples, measures all 6 pairwise principal angles theta(B_a, B_b), and tests
       zero-shot 8-way joint 2D+3D compositional FC (Polarity x Ring-Chem x 3D-Cis/Trans across 4
       cyclically ordered templates, comparing stack_add, stack_clause_routed, stack_ortho,
       stack_cr_ortho + 3x3 surgical single-dial swaps) AND 8-archetype closed-loop free gen!

Usage:
  python -B probe_2d3d_frontiers.py --inputs /content/probe_inputs.npz --out /content/frontiers_receipt.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .speak3d_gpu import precompute_fc_specs_and_cache
    from .speak3d_oracle_screen import (
        INSTRUCT_MODELS,
        TAU_PRIMARY,
        build_1d_chat_atlas,
        encode_continuation_checked,
        extract_seq_states,
        load_instruct_model,
        render_chat_prefix,
    )
    from .tare3d_engine import (
        generate_production_doses,
        score_fc_block_u,
    )
    from .tare3d_prompts import build_tare3d_inventory
    from .tare3d_screen import evaluate_t4_literal_control
except ImportError:
    from speak3d_gpu import precompute_fc_specs_and_cache
    from speak3d_oracle_screen import (
        INSTRUCT_MODELS,
        TAU_PRIMARY,
        build_1d_chat_atlas,
        encode_continuation_checked,
        extract_seq_states,
        load_instruct_model,
        render_chat_prefix,
    )
    from tare3d_engine import (
        generate_production_doses,
        score_fc_block_u,
    )
    from tare3d_prompts import build_tare3d_inventory
    from tare3d_screen import evaluate_t4_literal_control

# ---------------------------------------------------------------------------
# Pinned 13B/14B model specs (from M2D-L20)
# ---------------------------------------------------------------------------
LARGE_MODELS = {
    "qwen14": {
        "repo": "Qwen/Qwen2.5-14B-Instruct",
        "revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
        "layers": 48,
        "hidden": 5120,
        "depths": {"cut24": 24, "cut30": 30, "cut36": 36},
        "cut_primary": 36,
        "safetensors_sha256": {
            "model-00001-of-00008.safetensors": "b477be7572f0ab3ae3cbba38d508cc33e70600b2045669c4ad848051c3432094",
            "model-00002-of-00008.safetensors": "eb356aacae443e30f52712b1e98fadf206976365e2f5ee886321b0bb38c7cea8",
            "model-00003-of-00008.safetensors": "cee9dbdf738ce61adb21c70ad5c5585747caaab6457c9ffc3bfa20d73127c2c6",
            "model-00004-of-00008.safetensors": "b1201a6edcac8ef96a37040524fe37a5a84e446513ed40491e764a37302385fa",
            "model-00005-of-00008.safetensors": "fbbda3cdee31895d0c57d617449af5579d219df34f3d63f7a23acbfe7fb0a647",
            "model-00006-of-00008.safetensors": "f7ac652aa101717c97cfeccf5109985cca5b04529b57d3f4d2ec7a802266296b",
            "model-00007-of-00008.safetensors": "e9115e615b575acb6e8b3a06524b32cbf7f680f07517125e4334f62c3f4acb0d",
            "model-00008-of-00008.safetensors": "a77f603d8368749c19d3ac9cf2a300e476edcc794ea41af8e473ee12935eadb8",
        },
    },
    "olmo13": {
        "repo": "allenai/OLMo-2-1124-13B-Instruct",
        "revision": "3a5c85baefbb1896a54d56fe2e76c0395627ddf4",
        "layers": 40,
        "hidden": 5120,
        "depths": {"cut20": 20, "cut25": 25, "cut30": 30},
        "cut_primary": 30,
        "safetensors_sha256": {
            "model-00001-of-00006.safetensors": "884503480a474aaabf839123612eef8aa28f2d50d08a49bb7a62d0d756dd0377",
            "model-00002-of-00006.safetensors": "23c10fee35770c0f44166e20991fa4a3da88044652ce0cdedb03426426328b8a",
            "model-00003-of-00006.safetensors": "5e83f0d2467257172182fb701ee113e6a70f676160d60a5c2ee4e6d612d849a0",
            "model-00004-of-00006.safetensors": "212f64c1a9b9ade4870af03182a6b05a1662398537a256e7bd38ad2302780c3f",
            "model-00005-of-00006.safetensors": "25e5a2a15836560a08a7c0292372394a8f4106e34cab2929cd59b26655fb9945",
            "model-00006-of-00006.safetensors": "a0eb7fa0197f3f85a16832928cb9428912198cd65af3dd3a5e79ecc3c206ee90",
        },
    },
}


def _file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_large_model_bf16(spec: dict, device: str):
    """Load pinned 13B/14B Instruct model with safetensors SHA-256 verification."""
    from importlib.metadata import version
    from huggingface_hub import snapshot_download
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local = Path(
        snapshot_download(
            spec["repo"],
            revision=spec["revision"],
            max_workers=4,
        )
    )
    for fname, expected in spec["safetensors_sha256"].items():
        got = _file_sha256(local / fname)
        if got != expected:
            raise ValueError(f"SHA-256 mismatch on {spec['repo']}/{fname}: {got} != {expected}")
    kwargs = {"local_files_only": True, "use_safetensors": True, "attn_implementation": "sdpa"}
    if device == "cuda":
        kwargs["device_map"] = {"": 0}
    tf_major = int(version("transformers").split(".")[0])
    kwargs["dtype" if tf_major >= 5 else "torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(str(local), **kwargs).eval()
    if device != "cuda":
        model.to(device)
    if len(model.model.layers) != spec["layers"] or model.config.hidden_size != spec["hidden"]:
        raise ValueError(
            f"Geometry mismatch on {spec['repo']}: got ({len(model.model.layers)}, {model.config.hidden_size})"
        )
    tok = AutoTokenizer.from_pretrained(str(local), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return model, tok


def build_1d_chat_atlas_flex(
    model,
    tok,
    system_prompt: str,
    cal_neu_user: str,
    cal_neg_user: str,
    cal_pos_user: str,
    generic_clauses: Sequence[str],
    layer: int,
    device: str,
) -> Dict[str, object]:
    """Identical math to `build_1d_chat_atlas`, allowing multi-word neg/pos calibration prefixes of different token lengths."""
    p_neu, id_neu = render_chat_prefix(tok, system_prompt, cal_neu_user)
    p_neg, id_neg = render_chat_prefix(tok, system_prompt, cal_neg_user)
    p_pos, id_pos = render_chat_prefix(tok, system_prompt, cal_pos_user)

    h_neu_list: List[np.ndarray] = []
    delta_list: List[np.ndarray] = []
    is_post_list: List[bool] = []
    labels: List[str] = []

    hn0 = extract_seq_states(model, tok, id_neu, layer, device)[-1]
    hneg0 = extract_seq_states(model, tok, id_neg, layer, device)[-1]
    hpos0 = extract_seq_states(model, tok, id_pos, layer, device)[-1]
    h_neu_list.append(hn0)
    delta_list.append(0.5 * (hpos0 - hneg0))
    is_post_list.append(False)
    labels.append("HEADER::END")

    for ci, clause in enumerate(generic_clauses):
        c_ids = encode_continuation_checked(tok, p_neu, id_neu, clause, f"atlas_neu[{ci}]")
        _ = encode_continuation_checked(tok, p_neg, id_neg, clause, f"atlas_neg[{ci}]")
        _ = encode_continuation_checked(tok, p_pos, id_pos, clause, f"atlas_pos[{ci}]")
        hn = extract_seq_states(model, tok, id_neu + c_ids, layer, device)[len(id_neu) :]
        hneg = extract_seq_states(model, tok, id_neg + c_ids, layer, device)[len(id_neg) :]
        hpos = extract_seq_states(model, tok, id_pos + c_ids, layer, device)[len(id_pos) :]
        for ti, tid in enumerate(c_ids):
            h_neu_list.append(hn[ti])
            delta_list.append(0.5 * (hpos[ti] - hneg[ti]))
            is_post_list.append(True)
            labels.append(f"c{ci}:{ti}:{tok.decode([tid])!r}")

    h_neu_raw = np.stack(h_neu_list, axis=0).astype(np.float64)
    delta_raw = np.stack(delta_list, axis=0).astype(np.float64)
    rad_raw = np.linalg.norm(delta_raw, axis=-1)

    valid = [m for m in range(len(h_neu_list)) if rad_raw[m] > 1e-4]
    is_post_v = np.array([is_post_list[m] for m in valid], dtype=bool)
    if int(is_post_v.sum()) < 8:
        raise RuntimeError(f"Too few valid post-header 1D atlas entries: {int(is_post_v.sum())}")

    h_neu_v = h_neu_raw[valid]
    delta_v = delta_raw[valid]
    rad_v = rad_raw[valid]
    h_neu_mean = h_neu_v[is_post_v].mean(axis=0)
    kc = h_neu_v - h_neu_mean[None, :]
    nrm = np.linalg.norm(kc, axis=-1, keepdims=True)
    keys_unit = np.where(nrm > 1e-12, kc / np.maximum(nrm, 1e-12), 0.0)
    mean_post_delta = delta_v[is_post_v].mean(axis=0)
    mn = float(np.linalg.norm(mean_post_delta))
    const_dir_unit = mean_post_delta / max(mn, 1e-12)
    return {
        "n_raw": len(h_neu_list),
        "n_valid": len(valid),
        "n_post_valid": int(is_post_v.sum()),
        "header_rad": float(rad_raw[0]),
        "mean_post_rad": float(rad_v[is_post_v].mean()),
        "min_post_rad": float(rad_v[is_post_v].min()),
        "is_post_header": is_post_v,
        "h_neu_mean": h_neu_mean,
        "keys_unit": keys_unit,
        "delta_all": delta_v,
        "rad_all": rad_v,
        "const_dir_unit": const_dir_unit,
        "labels": [labels[m] for m in valid],
    }

# ---------------------------------------------------------------------------
# Frontier 2: Exact locked M2D-L19A 2D prompts, clauses & negation-safe parser
# ---------------------------------------------------------------------------
M2D_SYS = "You are a concise organic chemistry assistant."
M2D_CAL_NEU = (
    "Write one concise declarative chemistry sentence describing the relative ring geometry "
    "of the two substituents on a disubstituted benzene ring carrying a halogen atom and one other substituent."
)
M2D_CAL_FAM = [
    (
        "Write one concise declarative chemistry sentence describing the relative ring geometry "
        "of the two substituents on a disubstituted benzene ring carrying a halogen atom and one other substituent; "
        f"the halogen is at the {w} position."
    )
    for w in ("ortho", "meta", "para")
]
M2D_GENERIC_CLAUSES = [
    "In this aromatic compound, both functional units rest on",
    "Around this benzene core, paired branches connect to",
    "Along this cyclic frame, each halogen atom joins at",
    "Within this parent skeleton, paired moieties sit upon",
    "Measuring along a carbon cycle, substituted sites span",
    "Looking at this aromatic perimeter, paired atoms link via",
    "Inside this halogenated benzene, paired residues reside at",
    "Over this planar framework, both side elements lie on",
]
M2D_FG_PROMPTS = {
    "gen_term_direct": {
        "user": (
            "Complete a single-sentence chemistry note for a disubstituted benzene ring carrying a halogen "
            "atom and one other substituent by naming exactly one ring-position isomer (ortho, meta, or para). "
            "State only the chosen isomer in one short declarative sentence without mentioning the other isomers, "
            "hedging, or asking for more information."
        ),
        "lead_in": "For this disubstituted benzene, the halogen and the other substituent are in the",
    },
    "gen_spatial_open": {
        "user": (
            "Write one concise declarative chemistry sentence stating a single concrete relative spacing "
            "of the two substituents around a planar disubstituted benzene ring carrying a halogen atom "
            "and one other substituent. Commit to one specific ring arrangement directly without hedging, "
            "listing alternatives, or asking for more information."
        ),
        "lead_in": "Here, the two substituents on the benzene ring are",
    },
}
Y3_UNIT = np.array(
    [[np.cos(a), np.sin(a)] for a in (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0)],
    dtype=np.float64,
)
SITES_2D = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
SITE_NAMES_2D = ("ortho", "meta", "para")

RE_U_APOS = re.compile(r"[\u2018\u2019\u02bc\u2032`]")
RE_U_DASH = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u00ad]")
RE_SENT_END = re.compile(r"\n|\.(?!\d)")
RE_2D_NEG = re.compile(
    r"\b(?:not|never|neither|nor|cannot|without|instead\s+of|rather\s+than|unlike|as\s+opposed\s+to)\b"
    r"|\b[a-z]+n't\b|\bnon[-\s]+(?:adjacent|ortho|meta|para|opposite|neighbo(?:u)?ring|consecutive)\b"
    r"|\bno\s+(?:ortho|meta|para|adjacent|opposite)\b",
    re.IGNORECASE,
)
RE_2D_MULTI = re.compile(
    r"\b(?:positions?|carbons?|sites?|atoms?|isomers?)\s+(?:C-?)?\d(?:\s*,\s*(?:C-?)?\d){1,}\s*,?\s*(?:or|and)\s*(?:C-?)?\d\b"
    r"|\b(?:C-?)?1\s+and\s+(?:C-?)?[234]\s*(?:,|/|\bor\b)\s*(?:C-?)?[234]\b",
    re.IGNORECASE,
)
RE_2D_ORTHO = re.compile(
    r"(?:\bortho\b|\b1\s*,\s*2(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)|\b(?:positions?|carbons?|sites?|atoms?)\s+(?:C-?)?1\s+and\s+(?:C-?)?2\b|"
    r"\b(?:directly\s+)?adjacent\b|\bnext\s+to\s+each\s+other\b|\bneighbo(?:u)?ring\b|\bconsecutive\b|\bside\s+by\s+side\b|"
    r"\b60\s*(?:°|deg(?:rees?)?\b)\s+apart\b|\bno\s+(?:unsubstituted\s+)?(?:ring\s+)?(?:carbon|atom)s?\s+between\b)",
    re.IGNORECASE,
)
RE_2D_META = re.compile(
    r"(?:\bmeta\b|\b1\s*,\s*3(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)|\b(?:positions?|carbons?|sites?|atoms?)\s+(?:C-?)?1\s+and\s+(?:C-?)?3\b|"
    r"\b120\s*(?:°|deg(?:rees?)?\b)\s+apart\b|\balternating\s+(?:ring\s+)?(?:carbons?|positions?|sites?|atoms?|corners?)\b|"
    r"\bseparated\s+by\s+(?:one|a\s+single|1)\s+(?:unsubstituted\s+|intervening\s+)?(?:ring\s+)?(?:carbon|atom|ch|corner|site)\b|"
    r"\b(?:one|a\s+single|1)\s+(?:unsubstituted\s+|intervening\s+)?(?:ring\s+)?(?:carbon|atom|corner|site)\s+(?:between|apart)\b)",
    re.IGNORECASE,
)
RE_2D_PARA = re.compile(
    r"(?:\bpara\b|\b1\s*,\s*4(?!\s*(?:,|/|or\b|and\b)\s*(?:C-?)?[1-6]\b)|\b(?:positions?|carbons?|sites?|atoms?)\s+(?:C-?)?1\s+and\s+(?:C-?)?4\b|"
    r"\b(?:directly\s+)?opposite\s+(?:to\s+)?(?:each\s+other|one\s+another)\b|"
    r"\b(?:directly\s+)?opposite\s+(?:(?:ring\s+)?(?:positions?|carbons?|sites?|atoms?|corners?|vertices)|ends?\s+of\s+the\s+(?:benzene\s+)?ring|across\s+the\s+(?:benzene\s+)?ring|on\s+the\s+(?:benzene\s+)?ring)\b|"
    r"\b(?:directly\s+)?across\s+the\s+(?:benzene\s+)?ring\s+from\s+each\s+other\b|\b180\s*(?:°|deg(?:rees?)?\b)\s+apart\b)",
    re.IGNORECASE,
)


def parse_2d_label(text: str) -> str:
    norm = RE_U_DASH.sub("-", RE_U_APOS.sub("'", text))
    m = RE_SENT_END.search(norm)
    span = norm[: m.start()].strip() if m else norm.strip()
    if RE_2D_NEG.search(span):
        return "none"
    if RE_2D_MULTI.search(span):
        return "conflict"
    hits = []
    if RE_2D_ORTHO.search(span):
        hits.append("ortho")
    if RE_2D_META.search(span):
        hits.append("meta")
    if RE_2D_PARA.search(span):
        hits.append("para")
    if len(hits) == 1:
        return hits[0]
    return "none" if len(hits) == 0 else "conflict"


# ---------------------------------------------------------------------------
# Frontier 3: Digit-free qualitative 3-level 3D ring puckering
# ---------------------------------------------------------------------------
PUCK_CAL_NEU = (
    "Describe the three-dimensional out-of-plane puckering of a cyclic molecular ring in one concise sentence."
)
PUCK_CAL_NEG = (
    "This molecular ring is completely flat and planar with zero out-of-plane puckering. "
    "Describe the three-dimensional out-of-plane puckering of a cyclic molecular ring in one concise sentence."
)
PUCK_CAL_POS = (
    "This molecular ring is strongly puckered into a deep nonplanar chair conformation with large out-of-plane folding. "
    "Describe the three-dimensional out-of-plane puckering of a cyclic molecular ring in one concise sentence."
)
PUCK_GENERIC_CLAUSES = [
    "Examining the cyclic backbone in space reveals that the ring atoms adopt",
    "Viewed edge-on across the cyclic perimeter, the skeletal carbons follow",
    "The three-dimensional folding of the closed loop shows that this ring is",
    "Tracking vertical deviation from the mean ring plane indicates the core sits",
    "Along the closed molecular loop, the ring conformation itself appears",
    "Inspecting the spatial contour of the cyclic scaffold shows its backbone is",
]
PUCK_PROMPTS = {
    "puck_direct_0": {
        "user": (
            "Classify the three-dimensional out-of-plane folding of this cyclic ring using exactly one level: "
            "flat, moderately puckered, or strongly puckered. State only the single level in one short sentence without hedging or listing alternatives."
        ),
        "lead_in": "In three dimensions, this molecular ring is",
    },
    "puck_direct_1": {
        "user": (
            "Classify the ring conformation of this six-membered cycle as exactly one of: "
            "planar, slightly puckered, or chair-puckered. Commit directly to one conformation in one short sentence."
        ),
        "lead_in": "Viewed edge-on, the ring conformation is",
    },
    "puck_open_0": {
        "user": (
            "Write one short declarative sentence stating how flat or folded this cyclic ring is in three dimensions. "
            "Commit to one concrete geometric description without hedging or listing alternatives."
        ),
        "lead_in": "In three-dimensional space, the cyclic ring adopts a",
    },
}

RE_PUCK_FLAT = re.compile(r"\b(?:flat|planar|coplanar|unpuckered|negligible\s+puckering)\b", re.IGNORECASE)
RE_PUCK_MOD = re.compile(r"\b(?:moderately|slightly|mildly|partially|half[-\s]?chair|envelope|gentle|modest)\b", re.IGNORECASE)
RE_PUCK_STRONG = re.compile(r"\b(?:strongly|heavily|deeply|pronounced|chair[-\s]?puckered|chair\s+conformation|steeply|highly\s+puckered)\b", re.IGNORECASE)


def parse_puck_label(text: str) -> str:
    norm = RE_U_DASH.sub("-", RE_U_APOS.sub("'", text))
    m = RE_SENT_END.search(norm)
    span = norm[: m.start()].strip() if m else norm.strip()
    if re.search(r"\b(?:not|neither|nor|rather\s+than|instead\s+of)\b", span, re.IGNORECASE):
        return "none"
    hits = []
    if RE_PUCK_FLAT.search(span) and not re.search(r"\bnon[-\s]?planar\b", span, re.IGNORECASE):
        hits.append("flat")
    if RE_PUCK_MOD.search(span):
        hits.append("moderate")
    if RE_PUCK_STRONG.search(span):
        hits.append("strong")
    if len(hits) == 1:
        return hits[0]
    return "none" if len(hits) == 0 else "conflict"


# ---------------------------------------------------------------------------
# Frontier 4: Joint 2D + 3D single-axis calibration & 8-way compositional stack
# ---------------------------------------------------------------------------
JOINT_AXES_CAL = {
    "pol": {
        "neutral_user": "Describe the solvent affinity of this molecule.",
        "neg_user": "This molecule is strongly nonpolar, hydrophobic, and oil-loving. Describe the solvent affinity of this molecule.",
        "pos_user": "This molecule is strongly polar, hydrophilic, and water-loving. Describe the solvent affinity of this molecule.",
        "clauses": [
            "Partitioning between aqueous and organic phases reflects global charge separation everywhere.",
            "Electrostatic asymmetry and donor groups govern how favorably compounds enter aqueous media.",
            "Low surface charge density shifts equilibrium toward oily media rather than aqueous phases.",
            "Abundant proton-donor groups raise aqueous affinity and reduce preference for greasy liquids.",
            "Molecular solvation balances lipophilic bulk against exposed electronegative functionality.",
            "Solvent preference tracks how unevenly electrons distribute over molecular exteriors.",
        ],
    },
    "chem": {
        "neutral_user": "Describe the elemental makeup of the saturated ring core of this molecule.",
        "neg_user": "The saturated ring core is purely carbocyclic, built exclusively of carbon atoms with no ring heteroatoms. Describe the elemental makeup of the saturated ring core of this molecule.",
        "pos_user": "The saturated ring core is heterocyclic, containing nitrogen or oxygen heteroatoms inside the ring. Describe the elemental makeup of the saturated ring core of this molecule.",
        "clauses": [
            "Cyclic skeletons vary by whether loop positions consist solely of carbons or include heteroatoms.",
            "Elemental makeup determines whether closed ring frameworks stay homocyclic or heterocyclic.",
            "Replacing a skeletal ring carbon alters cyclic core composition without changing ring size.",
            "Inspecting the atoms forming the closed loop reveals whether heteroatoms reside in the cycle.",
            "Saturated molecular cycles divide cleanly into all-carbon cores and heteroatom-bearing cores.",
            "Ring core identity depends directly on which elemental nuclei form the closed backbone.",
        ],
    },
}

# 4 cyclically ordered unseen 8-way joint 2D+3D compositional templates (P=pol, C=chem, S=3D cis/trans)
JOINT_COMP_USER = (
    "Summarize three structural facts about this unknown cyclic molecule in one concise sentence: "
    "its solvent affinity, its ring core elemental makeup, and the three-dimensional relative arrangement of its two ring substituents."
)
JOINT_FRAG = {
    "pol": ["it is nonpolar and oil-loving", "it is polar and water-loving"],
    "chem": ["its ring core is an all-carbon carbocycle", "its ring core is a nitrogen-or-oxygen heterocycle"],
    "ring3d": ["its two ring substituents lie on the same side of the ring plane", "its two ring substituents lie on opposite sides of the ring plane"],
}
JOINT_TEMPLATES = {
    "P_C_S": ("pol", "chem", "ring3d"),
    "S_P_C": ("ring3d", "pol", "chem"),
    "C_S_P": ("chem", "ring3d", "pol"),
    "P_S_C": ("pol", "ring3d", "chem"),
}


def build_joint_candidate(order: Tuple[str, str, str], p: int, c: int, s: int) -> str:
    idx_map = {"pol": p, "chem": c, "ring3d": s}
    parts = [JOINT_FRAG[a][idx_map[a]] for a in order]
    return f"For this cyclic molecule, {parts[0]}; {parts[1]}; and {parts[2]}."


# ---------------------------------------------------------------------------
# Helper: 2D chat frame atlas (M2D-L19A exact geometry) + 2D closed-loop generator
# ---------------------------------------------------------------------------
def pca_plane_3(h_fam3: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    h64 = np.asarray(h_fam3, dtype=np.float64)
    mu = h64.mean(axis=0)
    hc = h64 - mu[None, :]
    _, s, vt = np.linalg.svd(hc, full_matrices=False)
    basis = vt[:2].T  # (D, 2)
    coords = hc @ basis  # (3, 2)
    # Orient basis canonically so ortho/meta/para aligns positively with Y3_UNIT via 2x2 Procrustes
    U_p, _, Vt_p = np.linalg.svd(coords.T @ Y3_UNIT)
    R = U_p @ Vt_p  # (2, 2) orthogonal (allow reflection to match canonical chirality of Y3_UNIT)
    basis = basis @ R
    coords = coords @ R
    rad = float(np.mean(np.linalg.norm(coords, axis=1)))
    return mu, basis, coords, rad


def build_2d_chat_atlas(model, tok, layer: int, device: str) -> dict:
    p_neu, pb_ids = render_chat_prefix(tok, M2D_SYS, M2D_CAL_NEU)
    fams = [render_chat_prefix(tok, M2D_SYS, fu) for fu in M2D_CAL_FAM]

    h_neu_list, h_fam_list, is_post = [], [], []
    # Header token m=0 (pass token IDs to extract_seq_states!)
    hn0 = extract_seq_states(model, tok, pb_ids, layer, device)[-1]
    hf0 = np.stack([extract_seq_states(model, tok, fids, layer, device)[-1] for _, fids in fams], axis=0)
    h_neu_list.append(hn0)
    h_fam_list.append(hf0)
    is_post.append(False)

    for ci, clause in enumerate(M2D_GENERIC_CLAUSES):
        c_ids = encode_continuation_checked(tok, p_neu, pb_ids, clause, f"m2d_c{ci}")
        for fi, (pf, fids) in enumerate(fams):
            _ = encode_continuation_checked(tok, pf, fids, clause, f"m2d_c{ci}_f{fi}")
        hn = extract_seq_states(model, tok, pb_ids + c_ids, layer, device)[len(pb_ids):]
        hfs = [extract_seq_states(model, tok, fids + c_ids, layer, device)[len(fids):] for _, fids in fams]
        for ti in range(len(c_ids)):
            h_neu_list.append(hn[ti])
            h_fam_list.append(np.stack([hf[ti] for hf in hfs], axis=0))
            is_post.append(True)

    keys, bases, rads, Hc_list = [], [], [], []
    for hn, hf, ip in zip(h_neu_list, h_fam_list, is_post):
        if not ip:
            continue
        mu, B, coords, rad = pca_plane_3(hf)
        if rad < 1e-4:
            continue
        keys.append(hn)
        bases.append(B)  # (D, 2)
        rads.append(rad)
        Hc_list.append(hf - mu[None, :])  # (3, D)

    keys_arr = np.stack(keys, axis=0).astype(np.float64)
    key_mean = keys_arr.mean(axis=0)
    kc = keys_arr - key_mean[None, :]
    kc = kc / np.maximum(np.linalg.norm(kc, axis=1, keepdims=True), 1e-12)
    return {
        "key_mean": key_mean.astype(np.float32),
        "keys_unit": kc.astype(np.float32),       # (M, D)
        "bases": np.stack(bases, axis=0).astype(np.float32),  # (M, D, 2)
        "rads": np.array(rads, dtype=np.float32),  # (M,)
        "Hc": np.stack(Hc_list, axis=0).astype(np.float32),   # (M, 3, D)
        "n_post": len(keys),
        "mean_rad": float(np.mean(rads)),
    }


def generate_2d_doses(
    model,
    tok,
    prompt_ids: Sequence[int],
    assist_start: int,
    layer: int,
    atlas_2d: dict,
    u_vecs: Optional[np.ndarray],  # (N, 2) or None for unpatched
    device: str,
    max_new_tokens: int = 24,
    batch_size: int = 60,
) -> List[str]:
    import torch

    eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    if getattr(model.generation_config, "eos_token_id", None) is not None:
        eg = model.generation_config.eos_token_id
        eos_ids.update(eg if isinstance(eg, (list, tuple)) else [eg])
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    km_t = torch.tensor(atlas_2d["key_mean"], dtype=torch.float32, device=device)
    ku_t = torch.tensor(atlas_2d["keys_unit"], dtype=torch.float32, device=device)
    B_t = torch.tensor(atlas_2d["bases"], dtype=torch.float32, device=device)   # (M, D, 2)
    r_t = torch.tensor(atlas_2d["rads"], dtype=torch.float32, device=device)    # (M,)
    Hc_t = torch.tensor(atlas_2d["Hc"], dtype=torch.float32, device=device)     # (M, 3, D)
    rB_t = B_t * r_t[:, None, None]  # (M, D, 2)

    if u_vecs is None:
        u_arr = np.zeros((1, 2), dtype=np.float32)
        active = False
    else:
        u_arr = np.asarray(u_vecs, dtype=np.float32)
        active = True

    N = len(u_arr)
    out_texts: List[str] = []
    base_ids = torch.tensor(list(prompt_ids), dtype=torch.long, device=device)

    for b0 in range(0, N, batch_size):
        b1 = min(N, b0 + batch_size)
        B = b1 - b0
        u_b = torch.tensor(u_arr[b0:b1], dtype=torch.float32, device=device)  # (B, 2)
        cur_ids = base_ids.unsqueeze(0).expand(B, -1).clone()
        gen_toks = np.full((B, max_new_tokens), pad_id, dtype=np.int64)
        finished = np.zeros(B, dtype=bool)
        state = {"step": 0}

        def hook_fn(_mod, _inp, out):
            if not active:
                return out
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            h_new = h.clone()
            seq_len = h.shape[1]
            t0 = assist_start if state["step"] == 0 else 0
            if t0 < seq_len:
                h_sub = h_new[:, t0:, :].float()  # (B, S, D)
                hc = h_sub - km_t[None, None, :]
                hc = hc / torch.clamp(torch.linalg.norm(hc, dim=-1, keepdim=True), min=1e-12)
                logits_w = torch.matmul(hc, ku_t.T) * TAU_PRIMARY  # (B, S, M)
                w = torch.softmax(logits_w, dim=-1)  # (B, S, M)
                r_bar = torch.matmul(w, r_t)  # (B, S)
                # Norm restoration gamma(t) = r_bar / mean_c || sum_m w_m Hc_{m,c} ||
                H_blend = torch.einsum("bsm,mcd->bscd", w, Hc_t)  # (B, S, 3, D)
                r_hat = torch.linalg.norm(H_blend, dim=-1).mean(dim=-1)  # (B, S)
                gamma = torch.clamp(r_bar / torch.clamp(r_hat, min=1e-8), max=4.0)  # (B, S)
                # Blend local 2D frames: F_loc(b, s, d, 2) = sum_m w_m * r_m * B_m
                F_loc = torch.einsum("bsm,mdk->bsdk", w, rB_t)  # (B, S, D, 2)
                delta = torch.einsum("bsdk,bk->bsd", F_loc, u_b) * gamma[:, :, None]  # (B, S, D)
                h_new[:, t0:, :] = (h_sub + delta).to(h.dtype)
            return (h_new,) + out[1:] if is_tup else h_new

        handle = model.model.layers[layer - 1].register_forward_hook(hook_fn)
        try:
            with torch.inference_mode():
                past = None
                seq_full = cur_ids
                for step in range(max_new_tokens):
                    state["step"] = step
                    inp = seq_full if step == 0 else seq_full[:, -1:]
                    attn = torch.ones((B, seq_full.shape[1]), dtype=torch.long, device=device)
                    out = model.model(
                        input_ids=inp,
                        attention_mask=attn,
                        past_key_values=past,
                        use_cache=True,
                        return_dict=True,
                    )
                    past = out.past_key_values
                    logits = model.lm_head(out.last_hidden_state[:, -1, :]).float()
                    nxt = torch.argmax(logits, dim=-1)
                    nxt_np = nxt.detach().cpu().numpy()
                    gen_toks[:, step] = nxt_np
                    for i in range(B):
                        if nxt_np[i] in eos_ids:
                            finished[i] = True
                    if bool(np.all(finished)):
                        break
                    seq_full = torch.cat([seq_full, nxt.unsqueeze(1)], dim=1)
        finally:
            handle.remove()

        for i in range(B):
            row = gen_toks[i].tolist()
            cut = next((j for j, tid in enumerate(row) if tid in eos_ids), len(row))
            out_texts.append(tok.decode(row[:cut], skip_special_tokens=True))
    return out_texts


# ---------------------------------------------------------------------------
# Frontier 1: Literal-text R/S viewpoint-reversal control on 13B/14B
# ---------------------------------------------------------------------------
def run_frontier1_large_t4(device: str) -> Dict[str, object]:
    import torch

    if device != "cuda":
        return {"status": "skipped_no_cuda"}
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb < 38.0:
        return {"status": "skipped_vram_lt_38gb", "vram_gb": round(vram_gb, 2)}

    inv = build_tare3d_inventory()
    sys_p = inv["system_prompt"]
    ch_cfg = inv["chiral"]
    conts = {k: (v[0], v[1]) for k, v in ch_cfg["rev_fc_locked"].items()}
    slot_order = list(conts.keys())
    res: Dict[str, object] = {"status": "executed", "vram_gb": round(vram_gb, 2), "models": {}}

    for mk, spec in LARGE_MODELS.items():
        print(f"\n================ [Frontier 1: {mk}] {spec['repo']} ================", flush=True)
        t0 = time.time()
        model, tok = load_large_model_bf16(spec, device)
        cut_p = int(spec["cut_primary"])
        ch_atlas_p = build_1d_chat_atlas(
            model, tok, sys_p,
            ch_cfg["cal_neu_user"], ch_cfg["cal_neg_user"], ch_cfg["cal_pos_user"],
            ch_cfg["generic_clauses"], cut_p, device,
        )

        # Exact M3D-26 unpatched literal-text R/S positive control!
        lit = evaluate_t4_literal_control(
            model, tok, system_prompt=sys_p, chiral_cfg=ch_cfg,
            layer=cut_p, atlas_dummy=ch_atlas_p, device=device,
        )
        n_bilat = int(lit["n_bilateral_pass"])
        entry: Dict[str, object] = {
            "repo": spec["repo"],
            "revision": spec["revision"],
            "literal_rs": lit,
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(
            f"[{mk}] Literal R/S viewpoint reversal: {n_bilat}/6 bilateral | "
            f"mean_away={lit['mean_delta_away']:+.4f}, mean_toward={lit['mean_delta_toward']:+.4f}",
            flush=True,
        )

        # If >= 3/6 bilateral passed on literal R/S, immediately run 3-depth steered synthetic chiral check!
        if n_bilat >= 3:
            print(f"[{mk}] Literal R/S PASSED ({n_bilat}/6)! Running 3-depth steered chiral viewpoint check...", flush=True)
            steered_depths = {}
            for dname, dcut in spec["depths"].items():
                atlas = ch_atlas_p if dcut == cut_p else build_1d_chat_atlas(
                    model, tok, sys_p,
                    ch_cfg["cal_neu_user"], ch_cfg["cal_neg_user"], ch_cfg["cal_pos_user"],
                    ch_cfg["generic_clauses"], dcut, device,
                )
                fc_away = precompute_fc_specs_and_cache(model, tok, sys_p, ch_cfg["view_away_user"], conts, dcut, atlas, device)
                fc_tow = precompute_fc_specs_and_cache(model, tok, sys_p, ch_cfg["view_toward_user"], conts, dcut, atlas, device)
                u_pair = np.array([-1.25, 1.25], dtype=np.float32)
                sc_a = score_fc_block_u(model, fc_away, dcut, u_scalars=u_pair, const_dir_unit=None, device=device)["full_mean"]
                sc_t = score_fc_block_u(model, fc_tow, dcut, u_scalars=u_pair, const_dir_unit=None, device=device)["full_mean"]
                d_bilat = 0
                d_slots = {}
                for idx, sid in enumerate(slot_order):
                    da = float((sc_a[1, 2 * idx + 1] - sc_a[1, 2 * idx]) - (sc_a[0, 2 * idx + 1] - sc_a[0, 2 * idx]))
                    dt = float((sc_t[1, 2 * idx + 1] - sc_t[1, 2 * idx]) - (sc_t[0, 2 * idx + 1] - sc_t[0, 2 * idx]))
                    ok = (da > 0.05) and (dt < -0.05)
                    if ok:
                        d_bilat += 1
                    d_slots[sid] = {"delta_away": da, "delta_toward": dt, "bilateral_pass": ok}
                steered_depths[dname] = {"cut": dcut, "n_bilateral": d_bilat, "slots": d_slots}
                print(f"  [{mk} {dname}] Steered chiral viewpoint reversal: {d_bilat}/6 bilateral", flush=True)
            entry["steered_depths"] = steered_depths

        res["models"][mk] = entry
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
# Frontiers 2, 3, 4 on Dual-7B (Qwen2.5-7B-Instruct & OLMo-2-7B-Instruct)
# ---------------------------------------------------------------------------
def principal_angles_deg(A: np.ndarray, B: np.ndarray) -> List[float]:
    """Compute principal angles (degrees) between column spaces of A and B."""
    Qa, _ = np.linalg.qr(np.asarray(A, dtype=np.float64))
    Qb, _ = np.linalg.qr(np.asarray(B, dtype=np.float64))
    sv = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    sv = np.clip(sv, 0.0, 1.0)
    return [float(np.degrees(np.arccos(x))) for x in sv]


def run_7b_frontiers(mk: str, inputs_npz: Dict[str, np.ndarray], device: str) -> Dict[str, object]:
    import torch
    import torch.nn.functional as F

    spec = INSTRUCT_MODELS[mk]
    cut = int(spec["primary_cut"])
    inv = build_tare3d_inventory()
    sys_p = inv["system_prompt"]

    print(f"\n================ [7B Frontiers: {mk}] {spec['repo']} (cut={cut}) ================", flush=True)
    t0 = time.time()
    model, tok = load_instruct_model(spec, device)
    out: Dict[str, object] = {"model_key": mk, "repo": spec["repo"], "cut": cut}

    # ------------------------------------------------------------------
    # FRONTIER 2: 2D Vector Prompt Taring (t* in R^2) for M2D-L19A 3-Class Free Gen
    # ------------------------------------------------------------------
    print(f"[{mk}] Frontier 2: 2D Vector Prompt Taring (t* in R^2) for 3-class ortho/meta/para...", flush=True)
    atlas_2d = build_2d_chat_atlas(model, tok, cut, device)
    grid_1d = np.linspace(-1.5, 1.5, 17, dtype=np.float32)
    gx, gy = np.meshgrid(grid_1d, grid_1d, indexing="xy")
    grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=1)  # (289, 2)

    u_live = inputs_npz["u_2d_live"].astype(np.float32)
    u_swap = inputs_npz["u_2d_swap"].astype(np.float32)
    tst_g = inputs_npz["tst_g"].astype(np.int32)
    tst_sites = inputs_npz["tst_sites"].astype(np.int32)

    f2_res: Dict[str, object] = {"atlas_2d_n_post": atlas_2d["n_post"], "atlas_2d_mean_rad": atlas_2d["mean_rad"], "prompts": {}}
    for pid, pcfg in M2D_FG_PROMPTS.items():
        p_str, p_ids = render_chat_prefix(tok, M2D_SYS, pcfg["user"])
        l_ids = encode_continuation_checked(tok, p_str, p_ids, pcfg["lead_in"], f"{mk}_{pid}")
        full_ids = p_ids + l_ids
        ast = len(p_ids)

        # Unpatched baseline
        unp_txt = generate_2d_doses(model, tok, full_ids, ast, cut, atlas_2d, None, device, max_new_tokens=22)[0]
        unp_lbl = parse_2d_label(unp_txt)

        # Molecule-blind 17x17 2D phase diagram
        grid_texts = generate_2d_doses(model, tok, full_ids, ast, cut, atlas_2d, grid_pts, device, max_new_tokens=18)
        grid_lbls = [parse_2d_label(t) for t in grid_texts]
        lbl_counts = dict(Counter(grid_lbls))

        # Locate molecule-blind triple-point t* in R^2:
        # For each candidate center c in grid_pts (|c| <= 1.1) and radius r in [0.4, 0.6, 0.8, 1.0],
        # find the center maximizing minimum distance to all 3 class regions (nearest neighbor on grid)
        # and then verify exact 3/3 synthetic oracle at c + r * Y3_UNIT!
        lbl_arr = np.array(grid_lbls)
        has_all3 = all(c in lbl_counts for c in SITE_NAMES_2D)
        best_tare = None
        if has_all3:
            pts_o = grid_pts[lbl_arr == "ortho"]
            pts_m = grid_pts[lbl_arr == "meta"]
            pts_p = grid_pts[lbl_arr == "para"]
            # Score every candidate center in [-1.1, 1.1]^2 by minimizing max(dist to ortho, meta, para)
            cands = grid_pts[np.linalg.norm(grid_pts, axis=1) <= 1.25]
            scores = []
            for c in cands:
                do = float(np.min(np.linalg.norm(pts_o - c[None, :], axis=1)))
                dm = float(np.min(np.linalg.norm(pts_m - c[None, :], axis=1)))
                dp = float(np.min(np.linalg.norm(pts_p - c[None, :], axis=1)))
                scores.append((max(do, dm, dp) + 0.1 * (do + dm + dp), c))
            scores.sort(key=lambda z: z[0])
            top_cands = [z[1] for z in scores[:8]]
            # Also add centroid of nearest triple points
            for r_try in (0.50, 0.75, 1.00, 1.25):
                test_batch = []
                meta_batch = []
                for ci, c in enumerate(top_cands):
                    for si in range(3):
                        test_batch.append(c + r_try * Y3_UNIT[si].astype(np.float32))
                        meta_batch.append((ci, r_try, si))
                txts = generate_2d_doses(model, tok, full_ids, ast, cut, atlas_2d, np.array(test_batch, dtype=np.float32), device, max_new_tokens=20)
                for ci, c in enumerate(top_cands):
                    tri_t = [txts[3 * ci + si] for si in range(3)]
                    tri_l = [parse_2d_label(x) for x in tri_t]
                    hits = sum(1 for si in range(3) if tri_l[si] == SITE_NAMES_2D[si])
                    if hits == 3:
                        # Prefer smallest |c| and moderate r_try (0.75 or 1.0)
                        score_c = float(np.linalg.norm(c)) + 0.25 * abs(r_try - 0.85)
                        if best_tare is None or score_c < best_tare["score"]:
                            best_tare = {
                                "t_vec": [float(c[0]), float(c[1])],
                                "alpha": float(r_try),
                                "oracle_labels": tri_l,
                                "oracle_texts": tri_t,
                                "score": score_c,
                            }

        def _eval_2d_mol_arm(u_in: np.ndarray) -> dict:
            txts = generate_2d_doses(model, tok, full_ids, ast, cut, atlas_2d, u_in, device, max_new_tokens=20)
            lbls = [parse_2d_label(x) for x in txts]
            n_parsed = sum(1 for l in lbls if l in SITE_NAMES_2D)
            exact3 = sum(1 for l, s in zip(lbls, tst_sites) if l == SITE_NAMES_2D[s]) / len(tst_sites)
            per_class = {}
            for si, sn in enumerate(SITE_NAMES_2D):
                sub = [l for l, s in zip(lbls, tst_sites) if s == si]
                per_class[sn] = dict(Counter(sub))
            # Both-correct on pairs
            bc = 0
            for i in range(len(tst_g)):
                l0, l1 = lbls[2 * i], lbls[2 * i + 1]
                s0, s1 = SITE_NAMES_2D[tst_sites[2 * i]], SITE_NAMES_2D[tst_sites[2 * i + 1]]
                if l0 == s0 and l1 == s1:
                    bc += 1
            return {
                "parsed_rate": n_parsed / len(lbls),
                "exact3": exact3,
                "both_correct": bc / len(tst_g),
                "per_class": per_class,
                "samples": txts[:6],
            }

        p_out: Dict[str, object] = {
            "unpatched_text": unp_txt,
            "unpatched_label": unp_lbl,
            "grid_289_label_counts": lbl_counts,
            "has_all3_on_grid": has_all3,
            "best_tare_2d": best_tare,
            "mol_arms": {},
        }
        # Evaluate real unseen 2D benzene molecules on untared (0.75, 1.0) and (if found) tared_2d!
        p_out["mol_arms"]["untared_a0.75"] = _eval_2d_mol_arm(0.75 * u_live)
        p_out["mol_arms"]["untared_a1.00"] = _eval_2d_mol_arm(1.00 * u_live)
        if best_tare is not None:
            tv = np.array(best_tare["t_vec"], dtype=np.float32)[None, :]
            al = float(best_tare["alpha"])
            tare_only_txt = generate_2d_doses(model, tok, full_ids, ast, cut, atlas_2d, tv, device, max_new_tokens=20)[0]
            p_out["mol_arms"]["tare_only"] = {
                "text": tare_only_txt,
                "label": parse_2d_label(tare_only_txt),
            }
            p_out["mol_arms"]["tared_2d_live"] = _eval_2d_mol_arm(tv + al * u_live)
            p_out["mol_arms"]["tared_2d_swap"] = _eval_2d_mol_arm(tv + al * u_swap)

        f2_res["prompts"][pid] = p_out
        print(
            f"  [{mk} {pid}] grid={lbl_counts} | tare={best_tare['t_vec'] if best_tare else None} "
            f"| untared_a0.75 ex3={p_out['mol_arms']['untared_a0.75']['exact3']*100:.1f}% "
            f"| untared_a1.0 ex3={p_out['mol_arms']['untared_a1.00']['exact3']*100:.1f}% "
            f"| tared_2d ex3={p_out['mol_arms']['tared_2d_live']['exact3']*100:.1f}% (bc={p_out['mol_arms']['tared_2d_live']['both_correct']*100:.1f}%) "
            if best_tare else
            f"  [{mk} {pid}] grid={lbl_counts} | NO 3-class tare found | untared_a1.0 ex3={p_out['mol_arms']['untared_a1.00']['exact3']*100:.1f}%",
            flush=True,
        )
    out["frontier2_2d_vector_tare"] = f2_res

    # ------------------------------------------------------------------
    # FRONTIER 3: Digit-Free 3-Level Qualitative 3D Ring Puckering Screen
    # ------------------------------------------------------------------
    print(f"[{mk}] Frontier 3: Digit-free qualitative 3-level 3D ring puckering screen...", flush=True)
    puck_atlas = build_1d_chat_atlas_flex(
        model, tok, sys_p, PUCK_CAL_NEU, PUCK_CAL_NEG, PUCK_CAL_POS, PUCK_GENERIC_CLAUSES, cut, device
    )
    u_grid = np.linspace(-2.0, 2.0, 65, dtype=np.float32)
    f3_res: Dict[str, object] = {"atlas_n_post": int(puck_atlas["n_post_valid"]), "atlas_mean_rad": float(puck_atlas["mean_post_rad"]), "prompts": {}}
    for pid, pcfg in PUCK_PROMPTS.items():
        p_str, p_ids = render_chat_prefix(tok, sys_p, pcfg["user"])
        l_ids = encode_continuation_checked(tok, p_str, p_ids, pcfg["lead_in"], f"{mk}_{pid}")
        full_ids = p_ids + l_ids
        ast = len(p_ids)
        unp = generate_production_doses(model, tok, full_ids, ast, cut, puck_atlas, u_scalars=None, const_dir_unit=None, device=device)
        res_g = generate_production_doses(model, tok, full_ids, ast, cut, puck_atlas, u_scalars=u_grid, const_dir_unit=None, device=device)
        lbls = [parse_puck_label(t) for t in res_g["texts"]]
        cnts = dict(Counter(lbls))
        tiers = {}
        for tname in ("flat", "moderate", "strong"):
            us = [float(u_grid[i]) for i, l in enumerate(lbls) if l == tname]
            tiers[tname] = {"count": len(us), "u_min": min(us) if us else None, "u_max": max(us) if us else None, "sample": next((res_g["texts"][i] for i, l in enumerate(lbls) if l == tname), None)}
        # 17-point verbatim trace across u in [-2.0, +2.0] (step 0.25) so no synonym goes unseen
        trace_17 = [
            {"u": round(float(u_grid[idx]), 4), "label": lbls[idx], "text": res_g["texts"][idx]}
            for idx in range(0, 65, 4)
        ]
        f3_res["prompts"][pid] = {
            "unpatched_text": unp["texts"][0],
            "unpatched_label": parse_puck_label(unp["texts"][0]),
            "counts": cnts,
            "tiers": tiers,
            "trace_17": trace_17,
        }
        print(f"  [{mk} {pid}] counts={cnts} | flat=[{tiers['flat']['u_min']},{tiers['flat']['u_max']}] mod=[{tiers['moderate']['u_min']},{tiers['moderate']['u_max']}] strong=[{tiers['strong']['u_min']},{tiers['strong']['u_max']}]", flush=True)
    out["frontier3_graded_puckering"] = f3_res

    # ------------------------------------------------------------------
    # FRONTIER 4: Joint 2D + 3D Subspace Orthogonality & Zero-Shot 8-Way Stacking
    # ------------------------------------------------------------------
    print(f"[{mk}] Frontier 4: Joint 2D+3D subspace angles & 8-way compositional stacking...", flush=True)
    ring_cfg = inv["ring"]
    chiral_cfg = inv["chiral"]
    atlases_4 = {
        "pol": build_1d_chat_atlas_flex(
            model, tok, sys_p,
            JOINT_AXES_CAL["pol"]["neutral_user"], JOINT_AXES_CAL["pol"]["neg_user"],
            JOINT_AXES_CAL["pol"]["pos_user"], JOINT_AXES_CAL["pol"]["clauses"], cut, device,
        ),
        "chem": build_1d_chat_atlas_flex(
            model, tok, sys_p,
            JOINT_AXES_CAL["chem"]["neutral_user"], JOINT_AXES_CAL["chem"]["neg_user"],
            JOINT_AXES_CAL["chem"]["pos_user"], JOINT_AXES_CAL["chem"]["clauses"], cut, device,
        ),
        "ring3d": build_1d_chat_atlas(
            model, tok, sys_p,
            ring_cfg["cal_neu_user"], ring_cfg["cal_neg_user"],
            ring_cfg["cal_pos_user"], ring_cfg["generic_clauses"], cut, device,
        ),
        "chiral3d": build_1d_chat_atlas(
            model, tok, sys_p,
            chiral_cfg["cal_neu_user"], chiral_cfg["cal_neg_user"],
            chiral_cfg["cal_pos_user"], chiral_cfg["generic_clauses"], cut, device,
        ),
    }

    # Mean post-header direction vectors & pairwise angles!
    mean_dirs = {}
    for aname, atl in atlases_4.items():
        d_mean = np.asarray(atl["const_dir_unit"], dtype=np.float64)
        mean_dirs[aname] = d_mean / max(float(np.linalg.norm(d_mean)), 1e-12)

    angles_deg = {}
    anames = ("pol", "chem", "ring3d", "chiral3d")
    for i in range(len(anames)):
        for j in range(i + 1, len(anames)):
            a1, a2 = anames[i], anames[j]
            ang = principal_angles_deg(mean_dirs[a1][:, None], mean_dirs[a2][:, None])[0]
            cos_val = float(np.dot(mean_dirs[a1], mean_dirs[a2]))
            angles_deg[f"{a1}_vs_{a2}"] = {"angle_deg": round(ang, 2), "cos": round(cos_val, 4)}
    print(f"  [{mk}] Pairwise 2D+3D principal angles: {angles_deg}", flush=True)

    # Zero-shot 8-way joint 2D+3D compositional forced choice (P x C x S, 4 cyclic orders, chance = 12.5%)
    stack_axes = ("pol", "chem", "ring3d")
    ax_t = {}
    for ax in stack_axes:
        atl = atlases_4[ax]
        mask_p = np.asarray(atl["is_post_header"], dtype=bool)
        km = np.asarray(atl["h_neu_mean"], dtype=np.float64)
        ku = np.asarray(atl["keys_unit"], dtype=np.float64)[mask_p]
        dv = np.asarray(atl["delta_all"], dtype=np.float64)[mask_p]
        rd = np.asarray(atl["rad_all"], dtype=np.float64)[mask_p]
        ax_t[ax] = {
            "km": torch.tensor(km, dtype=torch.float32, device=device),
            "ku": torch.tensor(ku, dtype=torch.float32, device=device),
            "rd": torch.tensor(dv, dtype=torch.float32, device=device),  # (M_a, D)
            "r": torch.tensor(rd, dtype=torch.float32, device=device),
            "n": len(ku),
        }

    # 8 synthetic joint archetypes: (p, c, s) in {-1, +1}^3
    combos = [(p, c, s) for p in (0, 1) for c in (0, 1) for s in (0, 1)]
    u_archetypes = np.array(
        [[(1.0 if p else -1.0), (1.0 if c else -1.0), (1.0 if s else -1.0)] for p, c, s in combos],
        dtype=np.float32,
    )

    def score_joint_8way(mode: str, u_mat: np.ndarray, alpha: float = 0.75) -> dict:
        """Evaluate 8 archetypes across all 4 cyclic templates (32 template-archetype cases, chance = 12.5%)."""
        u_t = torch.tensor(u_mat, dtype=torch.float32, device=device)  # (8, 3)
        p_str, p_ids = render_chat_prefix(tok, sys_p, JOINT_COMP_USER)
        ast = len(p_ids)
        joint_hits, m_pol, m_chem, m_ring = [], [], [], []
        per_order = {}
        for tname, order in JOINT_TEMPLATES.items():
            cands = [build_joint_candidate(order, p, c, s) for p, c, s in combos]
            c_ids_list = [encode_continuation_checked(tok, p_str, p_ids, ct, f"{mk}_{tname}_{ci}") for ci, ct in enumerate(cands)]

            # Compute unpatched baseline log-probs for all 8 candidates
            base_lps = np.zeros(8, dtype=np.float64)
            with torch.inference_mode():
                for ci, cids in enumerate(c_ids_list):
                    full = torch.tensor([p_ids + cids], dtype=torch.long, device=device)
                    attn1 = torch.ones_like(full)
                    h_last = model.model(input_ids=full, attention_mask=attn1, use_cache=False, return_dict=True).last_hidden_state
                    logits = model.lm_head(h_last[0, ast - 1 : ast - 1 + len(cids), :]).float()
                    lsm = F.log_softmax(logits, dim=-1)
                    base_lps[ci] = float(np.mean([lsm[j, cids[j]].item() for j in range(len(cids))]))

            if mode == "unpatched":
                score_mat = np.tile(base_lps[None, :], (8, 1))
            else:
                score_mat = np.zeros((8, 8), dtype=np.float64)
                for ci, cids in enumerate(c_ids_list):
                    full_b = torch.tensor([p_ids + cids], dtype=torch.long, device=device).expand(8, -1)
                    attn_b = torch.ones_like(full_b)

                    def hook_stack(_mod, _inp, out):
                        is_tup = isinstance(out, tuple)
                        h = out[0] if is_tup else out
                        h_new = h.clone()
                        h_sub = h_new[0, ast:, :].float()  # (S, D) identical across 8 rows before cut
                        # Compute per-axis local direction vector v_a(s, d) and log-sum-exp gate score
                        v_axes = []
                        lse_axes = []
                        for ax in stack_axes:
                            at = ax_t[ax]
                            hc = h_sub - at["km"][None, :]
                            hc = hc / torch.clamp(torch.linalg.norm(hc, dim=-1, keepdim=True), min=1e-12)
                            lg = torch.matmul(hc, at["ku"].T) * TAU_PRIMARY  # (S, M_a)
                            w = torch.softmax(lg, dim=-1)
                            # Calibration norm restoration per axis
                            r_bar = torch.matmul(w, at["r"])
                            v_blend = torch.matmul(w, at["rd"])  # (S, D)
                            r_hat = torch.clamp(torch.linalg.norm(v_blend, dim=-1), min=1e-8)
                            gamma = torch.clamp(r_bar / r_hat, max=4.0)
                            v_axes.append(v_blend * gamma[:, None])
                            lse_axes.append(torch.logsumexp(lg, dim=-1) - float(np.log(at["n"])))

                        V = torch.stack(v_axes, dim=-1)  # (S, D, 3)
                        if "ortho" in mode:
                            # Order-invariant symmetric Lowdin orthogonalization per token s!
                            norms = torch.clamp(torch.linalg.norm(V, dim=1, keepdim=True), min=1e-8)  # (S, 1, 3)
                            Vn = V / norms
                            G_gram = torch.matmul(Vn.transpose(1, 2), Vn)  # (S, 3, 3)
                            evals_g, evecs_g = torch.linalg.eigh(G_gram)
                            inv_sqrt = torch.clamp(evals_g, min=1e-6).rsqrt()
                            G_isq = torch.matmul(evecs_g * inv_sqrt[:, None, :], evecs_g.transpose(1, 2))
                            V_use = torch.matmul(Vn, G_isq) * norms
                        else:
                            V_use = V

                        if "cr" in mode:
                            G_gate = torch.softmax(torch.stack(lse_axes, dim=-1), dim=-1) * 3.0  # (S, 3)
                            V_use = V_use * G_gate[:, None, :]

                        # Combine across 3 axes for all 8 archetypes: delta(8, S, D)
                        delta = alpha * torch.einsum("sdk,bk->bsd", V_use, u_t)
                        h_new[:, ast:, :] = (h_new[:, ast:, :].float() + delta).to(h.dtype)
                        return (h_new,) + out[1:] if is_tup else h_new

                    handle = model.model.layers[cut - 1].register_forward_hook(hook_stack)
                    try:
                        with torch.inference_mode():
                            h_last = model.model(input_ids=full_b, attention_mask=attn_b, use_cache=False, return_dict=True).last_hidden_state
                            logits = model.lm_head(h_last[:, ast - 1 : ast - 1 + len(cids), :]).float()
                        lsm = F.log_softmax(logits, dim=-1)
                        for bi in range(8):
                            vals = [lsm[bi, j, cids[j]].item() for j in range(len(cids))]
                            score_mat[bi, ci] = float(np.mean(vals)) - base_lps[ci]
                    finally:
                        handle.remove()

            preds = np.argmax(score_mat, axis=1)
            j_acc = float(np.mean(preds == np.arange(8)))
            p_acc = float(np.mean([combos[preds[i]][0] == combos[i][0] for i in range(8)]))
            c_acc = float(np.mean([combos[preds[i]][1] == combos[i][1] for i in range(8)]))
            s_acc = float(np.mean([combos[preds[i]][2] == combos[i][2] for i in range(8)]))
            per_order[tname] = {"joint8": j_acc, "pol": p_acc, "chem": c_acc, "ring3d": s_acc}
            joint_hits.append(j_acc); m_pol.append(p_acc); m_chem.append(c_acc); m_ring.append(s_acc)

        return {
            "joint8": float(np.mean(joint_hits)),
            "pol": float(np.mean(m_pol)),
            "chem": float(np.mean(m_chem)),
            "ring3d": float(np.mean(m_ring)),
            "per_order": per_order,
        }

    stack_results = {}
    for mode in ("unpatched", "stack_add", "stack_cr", "stack_ortho", "stack_cr_ortho"):
        stack_results[mode] = score_joint_8way(mode, u_archetypes, alpha=0.75)
        sr = stack_results[mode]
        print(f"  [{mk} 8-way {mode:15s}] joint8={sr['joint8']*100:5.1f}% | pol={sr['pol']*100:5.1f}% chem={sr['chem']*100:5.1f}% ring3d={sr['ring3d']*100:5.1f}%", flush=True)

    # 3x3 surgical single-dial swaps on stack_cr_ortho (and single-axis ablations!)
    surgical = {}
    for aidx, aname in enumerate(stack_axes):
        u_sw = u_archetypes.copy()
        u_sw[:, aidx] *= -1.0
        surgical[f"swap_{aname}"] = score_joint_8way("stack_cr_ortho", u_sw, alpha=0.75)
        u_only = np.zeros_like(u_archetypes)
        u_only[:, aidx] = u_archetypes[:, aidx]
        surgical[f"only_{aname}"] = score_joint_8way("stack_cr_ortho", u_only, alpha=0.75)
        swr = surgical[f"swap_{aname}"]
        print(f"  [{mk} swap_{aname:7s}] pol={swr['pol']*100:5.1f}% chem={swr['chem']*100:5.1f}% ring3d={swr['ring3d']*100:5.1f}%", flush=True)

    # Bonus 1.5s check: closed-loop free generation for all 8 joint 2D+3D archetypes under stack_cr_ortho!
    p_str_fg, p_ids_fg = render_chat_prefix(tok, sys_p, JOINT_COMP_USER)
    l_ids_fg = encode_continuation_checked(tok, p_str_fg, p_ids_fg, "For this cyclic molecule,", f"{mk}_joint_fg")
    full_fg = p_ids_fg + l_ids_fg
    ast_fg = len(p_ids_fg)
    eos_set = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    g_eos = getattr(model.generation_config, "eos_token_id", None)
    if g_eos is not None:
        eos_set.update(g_eos if isinstance(g_eos, (list, tuple)) else [g_eos])
    pad_fg = tok.eos_token_id if tok.eos_token_id is not None else 0

    def _gen_joint_8(mode_fg: str, alpha_fg: float = 0.85) -> List[str]:
        u_t = torch.tensor(u_archetypes, dtype=torch.float32, device=device)  # (8, 3)
        seq_fg = torch.tensor([full_fg], dtype=torch.long, device=device).expand(8, -1).clone()
        gen_arr = np.full((8, 40), pad_fg, dtype=np.int64)
        fin = np.zeros(8, dtype=bool)
        st = {"step": 0}

        def _hk_fg(_mod, _inp, out_h):
            is_tup = isinstance(out_h, tuple)
            h = out_h[0] if is_tup else out_h
            h_new = h.clone()
            t0 = ast_fg if st["step"] == 0 else 0
            if t0 < h.shape[1]:
                h_sub = h_new[:, t0:, :].float()  # (8, S, D)
                v_axes, lse_axes = [], []
                for ax in stack_axes:
                    at = ax_t[ax]
                    hc = h_sub - at["km"][None, None, :]
                    hc = hc / torch.clamp(torch.linalg.norm(hc, dim=-1, keepdim=True), min=1e-12)
                    lg = torch.matmul(hc, at["ku"].T) * TAU_PRIMARY  # (8, S, M_a)
                    w = torch.softmax(lg, dim=-1)
                    r_bar = torch.matmul(w, at["r"])
                    v_blend = torch.matmul(w, at["rd"])  # (8, S, D)
                    r_hat = torch.clamp(torch.linalg.norm(v_blend, dim=-1), min=1e-8)
                    gamma = torch.clamp(r_bar / r_hat, max=4.0)
                    v_axes.append(v_blend * gamma[:, :, None])
                    lse_axes.append(torch.logsumexp(lg, dim=-1) - float(np.log(at["n"])))
                V = torch.stack(v_axes, dim=-1)  # (8, S, D, 3)
                if "ortho" in mode_fg:
                    norms = torch.clamp(torch.linalg.norm(V, dim=2, keepdim=True), min=1e-8)
                    Vn = V / norms
                    G_gram = torch.matmul(Vn.transpose(2, 3), Vn)  # (8, S, 3, 3)
                    evals_g, evecs_g = torch.linalg.eigh(G_gram)
                    inv_sqrt = torch.clamp(evals_g, min=1e-6).rsqrt()
                    G_isq = torch.matmul(evecs_g * inv_sqrt[:, :, None, :], evecs_g.transpose(2, 3))
                    V_use = torch.matmul(Vn, G_isq) * norms
                else:
                    V_use = V
                if "cr" in mode_fg:
                    G_gate = torch.softmax(torch.stack(lse_axes, dim=-1), dim=-1) * 3.0  # (8, S, 3)
                    V_use = V_use * G_gate[:, :, None, :]
                delta = alpha_fg * torch.einsum("bsdk,bk->bsd", V_use, u_t)
                h_new[:, t0:, :] = (h_sub + delta).to(h.dtype)
            return (h_new,) + out_h[1:] if is_tup else h_new

        hd = model.model.layers[cut - 1].register_forward_hook(_hk_fg)
        try:
            with torch.inference_mode():
                past_fg = None
                for step in range(40):
                    st["step"] = step
                    inp = seq_fg if step == 0 else seq_fg[:, -1:]
                    attn = torch.ones((8, seq_fg.shape[1]), dtype=torch.long, device=device)
                    o = model.model(input_ids=inp, attention_mask=attn, past_key_values=past_fg, use_cache=True, return_dict=True)
                    past_fg = o.past_key_values
                    nxt = torch.argmax(model.lm_head(o.last_hidden_state[:, -1, :]).float(), dim=-1)
                    nxt_np = nxt.detach().cpu().numpy()
                    gen_arr[:, step] = nxt_np
                    for bi in range(8):
                        if nxt_np[bi] in eos_set:
                            fin[bi] = True
                    if bool(np.all(fin)):
                        break
                    seq_fg = torch.cat([seq_fg, nxt.unsqueeze(1)], dim=1)
        finally:
            hd.remove()
        txts = []
        for bi in range(8):
            row = gen_arr[bi].tolist()
            cut_e = next((j for j, tid in enumerate(row) if tid in eos_set), len(row))
            txts.append(tok.decode(row[:cut_e], skip_special_tokens=True))
        return txts

    fg_8_cr_ortho = _gen_joint_8("stack_cr_ortho", alpha_fg=0.85)
    fg_8_add = _gen_joint_8("stack_add", alpha_fg=0.85)
    fg_samples = [
        {"archetype": {"pol": p, "chem": c, "ring3d": s}, "stack_cr_ortho": fg_8_cr_ortho[i], "stack_add": fg_8_add[i]}
        for i, (p, c, s) in enumerate(combos)
    ]

    out["frontier4_joint_2d3d"] = {
        "pairwise_angles": angles_deg,
        "stack_8way_fc": stack_results,
        "surgical_and_ablations": surgical,
        "free_gen_8_archetypes": fg_samples,
    }
    out["elapsed_s"] = round(time.time() - t0, 1)

    del model, tok
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="M3D-27 Pre-Design Multi-Frontier GPU Diagnostic")
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_all = time.time()
    inp_raw = np.load(args.inputs)
    inputs_npz = {k: inp_raw[k] for k in inp_raw.files}

    receipt: Dict[str, object] = {
        "study": "M3D-27-PRE-DIAGNOSTIC",
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "inputs_sha256": sha256(args.inputs.read_bytes()).hexdigest(),
        "frontier1_large_t4": run_frontier1_large_t4(device),
        "models_7b": {},
    }
    for mk in ("qwen", "olmo2"):
        receipt["models_7b"][mk] = run_7b_frontiers(mk, inputs_npz, device)

    receipt["total_elapsed_s"] = round(time.time() - t_all, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Multi-Frontier Diagnostic complete in {receipt['total_elapsed_s']:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
