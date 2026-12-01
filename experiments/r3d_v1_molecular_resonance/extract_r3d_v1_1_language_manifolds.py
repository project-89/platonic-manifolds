#!/usr/bin/env python3
"""
Extract Clean Language Manifolds for R3D v1.1 Deduplicated Cohort (N=1,011)
===========================================================================
Runs Qwen2.5-1.5B (L10/28 & L14/28) and BiomedBERT (bare drug name + scrambled-
name negative control) directly on `cache/r3d_v1_1_cohort_dataset.json`, saves
`cache/r3d_v1_1_language_manifolds.npz`, and locks `lang_npz_sha256` inside
`cache/r3d_v1_1_provenance.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_TOKEN_PATH", "/dev/null")
sys.modules["torchvision"] = None  # type: ignore[assignment]

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract_r3d_v1_language_manifolds import (
    extract_biomedbert,
    extract_qwen25,
    scramble_drug_name,
)

CACHE_DIR = HERE / "cache"


def main() -> None:
    t0 = time.time()
    cohort = json.loads((CACHE_DIR / "r3d_v1_1_cohort_dataset.json").read_text())
    items = cohort["items"]
    names = [it["subject"] for it in items]
    prompts = [it["primary_prompt"] for it in items]
    scrambled = [scramble_drug_name(nm, seed=20261127 + i) for i, nm in enumerate(names)]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[R3D v1.1 Lang] Extracting {len(items)} drugs on device={device}...", flush=True)

    qwen = extract_qwen25(prompts, device=device)
    H_biob = extract_biomedbert(names, device=device, tag="bare_name")
    H_biob_scram = extract_biomedbert(scrambled, device=device, tag="scrambled_name_ctrl")

    out_npz = CACHE_DIR / "r3d_v1_1_language_manifolds.npz"
    np.savez_compressed(
        out_npz,
        H_qwen_L10=qwen["H_qwen_L10"],
        H_qwen_L14=qwen["H_qwen_L14"],
        H_biomedbert_bare=H_biob,
        H_biomedbert_scrambled=H_biob_scram,
    )
    sha = hashlib.sha256(out_npz.read_bytes()).hexdigest()

    prov_path = CACHE_DIR / "r3d_v1_1_provenance.json"
    prov = json.loads(prov_path.read_text())
    prov["lang_npz_sha256"] = sha
    prov_path.write_text(json.dumps(prov, indent=2) + "\n")
    print(f"[R3D v1.1 Lang] Saved -> {out_npz.name} (sha256={sha[:16]}, {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
