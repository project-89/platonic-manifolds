"""Strictly DEV-only check of explicit primality prompt ('Is {n} a prime number? Answer:')
and native Yes/No logit readout on falcon3_7b_base across D = 3, 4, 5, 6."""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.llm_operator_bridge.extract_extra import CONFIRMATORY_SIX_MODELS
from experiments.geometry_of_number.llm_prime_microscope.extract import resolve_model_source
from experiments.geometry_of_number.llm_prime_scale_dev.scout_dev_scales_v2 import (
    auroc_exact,
    build_dev_dataset,
    build_surface_basis,
    cv_auroc,
    divisor_cluster_delta,
    is_prime,
)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ns, meta = build_dev_dataset()
    spec = [m for m in CONFIRMATORY_SIX_MODELS if m["tag"] == "falcon3_7b_base"][0]
    hf_cache = os.environ.get("HF_HOME", "")
    src, _ = resolve_model_source(spec["repo"], spec["revision"], hf_cache, local_only=True)
    device = "mps"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
    yes_id = tok.encode(" Yes", add_special_tokens=False)[-1]
    no_id = tok.encode(" No", add_special_tokens=False)[-1]
    print(f"Token IDs: ' Yes'={yes_id} ({tok.decode([yes_id])!r}), ' No'={no_id} ({tok.decode([no_id])!r})")

    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16, local_files_only=True)
    model.to(device)
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    hidden = int(model.config.hidden_size)

    tmpl = "Is {n} a prime number? Answer:"
    encoded = [tok.encode(tmpl.format(n=n), add_special_tokens=True) for n in ns]
    H = np.zeros((n_layers + 1, len(ns), hidden), dtype=np.float32)
    logit_diff = np.zeros(len(ns), dtype=np.float64)

    by_len: Dict[int, List[int]] = {}
    for i, ids in enumerate(encoded):
        by_len.setdefault(len(ids), []).append(i)

    with torch.no_grad():
        for _, idxs in sorted(by_len.items()):
            for s in range(0, len(idxs), 32):
                chunk = idxs[s : s + 32]
                x = torch.tensor([encoded[i] for i in chunk], dtype=torch.long, device=device)
                out = model(input_ids=x, output_hidden_states=True, use_cache=False)
                logits = out.logits[:, -1, :].float()
                ld = (logits[:, yes_id] - logits[:, no_id]).cpu().numpy()
                for ci, orig in enumerate(chunk):
                    logit_diff[orig] = float(ld[ci])
                for l in range(n_layers + 1):
                    vals = out.hidden_states[l][:, -1, :].float().cpu().numpy()
                    for ci, orig in enumerate(chunk):
                        H[l, orig] = vals[ci]
    print(f"Extracted p_prime_q in {time.time() - t0:.2f}s")
    del model
    gc.collect()
    torch.mps.empty_cache()

    print("\n=== FALCON3 p_prime_q ('Is {n} a prime number? Answer:') DEV RESULTS ===")
    for D in (3, 4, 5, 6):
        mD = meta["digits"] == D
        nD = meta["integers"][mD]
        clsD = meta["cls"][mD]
        ldD = logit_diff[mD]
        idx_ps = np.where(np.isin(clsD, ["P_obscure", "C_small"]))[0]
        idx_ph = np.where(np.isin(clsD, ["P_obscure", "C_hard"]))[0]
        idx_sh = np.where(np.isin(clsD, ["C_small", "C_hard"]))[0]
        y_ps = (clsD[idx_ps] == "P_obscure").astype(int)
        y_ph = (clsD[idx_ph] == "P_obscure").astype(int)
        y_sh = (clsD[idx_sh] == "C_hard").astype(int)

        a_ps_log = auroc_exact(y_ps, ldD[idx_ps])
        a_ph_log = auroc_exact(y_ph, ldD[idx_ph]) if len(idx_ph) >= 6 else float("nan")
        a_sh_log = auroc_exact(y_sh, ldD[idx_sh]) if len(idx_sh) >= 6 else float("nan")
        print(f"\nD={D} Logit('Yes'-'No') AUROC: P/sm={a_ps_log:.3f}  P/hd={a_ph_log:.3f}  hd/sm={a_sh_log:.3f}")
        if D == 4:
            for lo, hi in ((1000, 2500), (2500, 5000), (5000, 7500), (7500, 10000)):
                mb = (nD >= lo) & (nD < hi) & np.isin(clsD, ["P_obscure", "C_small", "C_hard"])
                yb = (clsD[mb] == "P_obscure").astype(int)
                print(f"    D=4 [{lo}..{hi}): Logit AUROC={auroc_exact(yb, ldD[mb]):.3f}")

        QD = build_surface_basis(nD, D, include_last2=(D >= 4))
        idx_comp = np.where(np.isin(clsD, ["C_small", "C_hard"]))[0]
        QD_comp = build_surface_basis(nD[idx_comp], D, include_last2=(D >= 4)) if len(idx_comp) >= 80 else None
        for l in (0, 14, 20, 24, 28):
            XD = H[l, mD].astype(np.float64)
            c_ps = cv_auroc(XD[idx_ps], QD[idx_ps], y_ps, "centroid")
            c_ph = cv_auroc(XD[idx_ph], QD[idx_ph], y_ph, "centroid") if len(idx_ph) >= 12 else float("nan")
            c_sh = cv_auroc(XD[idx_sh], QD[idx_sh], y_sh, "centroid") if len(idx_sh) >= 12 else float("nan")
            m7 = divisor_cluster_delta(XD[idx_comp], QD_comp, nD[idx_comp], 7) if QD_comp is not None else float("nan")
            m11 = divisor_cluster_delta(XD[idx_comp], QD_comp, nD[idx_comp], 11) if QD_comp is not None else float("nan")
            print(f"    L={l:2d}: cent P/sm={c_ps:.3f} P/hd={c_ph:.3f} hd/sm={c_sh:.3f} | comp-only m7={m7:+.3f} m11={m11:+.3f}")

    m_fam = np.isin(meta["cls"], ["P_famous", "C_famous_near"])
    nf = meta["integers"][m_fam]
    yf = (meta["cls"][m_fam] == "P_famous").astype(int)
    ldf = logit_diff[m_fam]
    print(f"\nDEV Famous vs Near Logit AUROC (N={len(nf)}, P={yf.sum()}): {auroc_exact(yf, ldf):.3f}")
    top_p = sorted([(float(ldf[i]), int(nf[i])) for i in range(len(nf)) if yf[i] == 1], reverse=True)
    top_c = sorted([(float(ldf[i]), int(nf[i])) for i in range(len(nf)) if yf[i] == 0], reverse=True)
    print("  Top 8 P_famous logits:", [(n, round(s, 2)) for s, n in top_p[:8]])
    print("  Top 6 C_near   logits:", [(n, round(s, 2)) for s, n in top_c[:6]])


if __name__ == "__main__":
    main()
