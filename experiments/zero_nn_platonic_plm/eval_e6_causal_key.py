#!/usr/bin/env python3
"""
E6 Part 3 (GPU Causal Evaluation on platonic-gpu warm cache):
  Inject 100% ZERO-NEURAL-NETWORK analytical PLM / Coupling-Laplacian manifolds
  directly into live 7B-9B generative LLMs via ONE closed-form Orthogonal Procrustes
  rotation fit strictly on train_shared!

Reuses the exact audited hook verification, tokenization, deranged pair builder,
shell projection, and greedy generation evaluator from run_platonic_centroid_causal.py.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-script-dir", default="/content")
    ap.add_argument("--cache-dir", default="/content/platonic_centroid_cache")
    ap.add_argument("--manifolds-npz", default="/content/zero_nn_manifolds_v2.npz")
    ap.add_argument("--entity-ids", default="/content/e6_entity_ids.json")
    ap.add_argument("--out-json", default="/content/e6_causal_key_results.json")
    ap.add_argument(
        "--recipients",
        nargs="+",
        default=["llama3_8b", "gemma2_9b", "mistral_7b", "qwen25_7b", "falcon3_7b"],
    )
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--shell-mode", default="centered_shell")
    args = ap.parse_args()

    sys.path.insert(0, args.study_script_dir)
    import torch
    import run_platonic_centroid_causal as study  # type: ignore

    cache = Path(args.cache_dir)
    ds = json.load(open(cache / "clean_dataset.json"))
    pg = json.load(open(cache / "power_gate.json"))
    items = ds["items"]
    canon_layers = pg["canonical_layers"]

    id_info = json.load(open(args.entity_ids))
    znn = np.load(args.manifolds_npz)
    eval_ids = znn["eval_ids"].tolist()
    id_to_pos = {eid: p for p, eid in enumerate(eval_ids)}

    tr_ids = id_info["train_shared"]
    va_ids = id_info["val_shared"]
    te_ids = id_info["test_shared"]

    tr_pos = np.array([id_to_pos[i] for i in tr_ids], dtype=np.int64)
    va_pos = np.array([id_to_pos[i] for i in va_ids], dtype=np.int64)

    # Exact same collision-free deranged test pairs as E1-E5
    val_pairs = study.build_swap_pairs(items, va_ids, seed=42)
    test_pairs = study.build_swap_pairs(items, te_ids, seed=42)
    print(f"E6 Causal Eval: train={len(tr_ids)} val_pairs={len(val_pairs)} test_pairs={len(test_pairs)}", flush=True)

    # Exact zero-NN manifold keys to evaluate causally (v2: includes Nematic Liquid-Crystal Lohe ODE + Strict Inductive Nyström)
    manifold_keys = [
        "Z_lohe_nematic_g10p0_randinit",
        "Z_lohe_nematic_g4p0_randinit",
        "Z_lohe_nematic_g1p5_randinit",
        "Z_fused_strict_spec_t0",
        "Z_fused_strict_spec_t05",
        "Z_fused_strict_spec_t1",
        "Z_inductive_nystrom_t0",
        "Z_inductive_nystrom_t05",
        "Z_fused_plm_torus",
        "Z_wd_strict_spec",
        "Z_wiki_red_spec",
        "Z_fused_unredacted_spec_t0",
        "Z_random_null",
    ]
    D_grid = [32, 64, 96, 128, 192, 256]

    model_repos = dict(study.CORE_LLMS)
    all_results: Dict[str, Any] = {
        "shell_mode": args.shell_mode,
        "n_train": len(tr_ids),
        "n_val_pairs": len(val_pairs),
        "n_test_pairs": len(test_pairs),
        "recipients": {},
    }

    t0 = time.time()
    for recip in args.recipients:
        ell = int(canon_layers[recip])
        repo = model_repos[recip]
        print(f"\n================ E6 CAUSAL RECIPIENT: {recip} ({repo}, L{ell}) ================", flush=True)

        H_B = np.load(cache / f"llm_{recip}" / f"H_layer_{ell}.npy").astype(np.float64)
        base_ok = np.load(cache / f"llm_{recip}" / "base_correct.npy").astype(bool)

        model, tokenizer = study._load_causal_lm(repo)
        study._resolve_generate_kwargs(model, tokenizer)

        # Pre-tokenize all items once for this recipient
        seqs: List[List[int]] = []
        subj_idxs: List[int] = []
        for it in items:
            p_ids, si = study.locate_subject_last_token(tokenizer, it["primary_template"], it["subject"])
            seqs.append(p_ids)
            subj_idxs.append(si)

        # Verify hooks identically to E1-E5
        study.verify_hook_mechanics(
            model, tokenizer, seqs, subj_idxs, ell, recip
        )

        # Prepare val/test swap arrays
        val_base_ids = [a for a, _ in val_pairs]
        val_donor_ids = [b for _, b in val_pairs]
        val_donor_pos = np.array([id_to_pos[b] for b in val_donor_ids], dtype=np.int64)
        val_targets = [items[b]["object"] for b in val_donor_ids]
        val_origs = [items[a]["object"] for a in val_base_ids]

        te_base_ids = [a for a, _ in test_pairs]
        te_donor_ids = [b for _, b in test_pairs]
        te_donor_pos = np.array([id_to_pos[b] for b in te_donor_ids], dtype=np.int64)
        te_targets = [items[b]["object"] for b in te_donor_ids]
        te_origs = [items[a]["object"] for a in te_base_ids]

        # Recipient's dark-memory test items (missed by recip, known by >=3 others, split == test)
        dm_ids = [
            eid for eid in id_info["per_model_dm"].get(recip, [])
            if items[eid]["split"] == "test" and not base_ok[eid]
        ]
        dm_pos = np.array([id_to_pos[i] for i in dm_ids], dtype=np.int64)
        dm_targets = [items[i]["object"] for i in dm_ids]
        dm_origs = [None for _ in dm_ids]

        recip_res: Dict[str, Any] = {
            "layer": ell,
            "n_dm_test": len(dm_ids),
            "manifolds": {},
        }

        for mkey in manifold_keys:
            Z = znn[mkey].astype(np.float64)
            # Tune D strictly on val_pairs (zero test leakage!)
            best_D = D_grid[0]
            best_val_acc = -1.0
            for d in D_grid:
                if d > min(Z.shape[1], len(tr_ids) - 1):
                    continue
                mp_v = study.fit_procrustes_map(Z[tr_pos], H_B[tr_ids], D=d)
                vecs_v = mp_v.transform(Z[val_donor_pos], mode=args.shell_mode)
                hits_v = study.run_batched_causal_swaps(
                    model, tokenizer, seqs, subj_idxs, ell,
                    val_base_ids, val_targets, val_origs, vecs_v,
                    batch_size=args.batch_size,
                )
                acc_v = float(hits_v.mean())
                if acc_v > best_val_acc:
                    best_val_acc = acc_v
                    best_D = d

            # Fit once on train_shared with best_D and evaluate on test_pairs
            mp = study.fit_procrustes_map(Z[tr_pos], H_B[tr_ids], D=best_D)
            vecs_te = mp.transform(Z[te_donor_pos], mode=args.shell_mode)
            hits_te = study.run_batched_causal_swaps(
                model, tokenizer, seqs, subj_idxs, ell,
                te_base_ids, te_targets, te_origs, vecs_te,
                batch_size=args.batch_size,
            )

            # Matched shuffled-donor null (same Procrustes map, shuffled donor vectors!)
            rng = np.random.default_rng(777)
            perm = rng.permutation(len(te_donor_pos))
            hits_shuf = study.run_batched_causal_swaps(
                model, tokenizer, seqs, subj_idxs, ell,
                te_base_ids, te_targets, te_origs, vecs_te[perm],
                batch_size=args.batch_size,
            )

            # Also test global_s shell mode for direct comparison
            vecs_te_g = mp.transform(Z[te_donor_pos], mode="global_s")
            hits_te_g = study.run_batched_causal_swaps(
                model, tokenizer, seqs, subj_idxs, ell,
                te_base_ids, te_targets, te_origs, vecs_te_g,
                batch_size=args.batch_size,
            )

            # Dark-memory unlocking (inject Z[i] mapped into B on item i where B failed!)
            dm_acc = None
            dm_shuf_acc = None
            dm_hits_list: List[int] = []
            dm_shuf_list: List[int] = []
            if len(dm_ids) > 0:
                vecs_dm = mp.transform(Z[dm_pos], mode=args.shell_mode)
                hits_dm = study.run_batched_causal_swaps(
                    model, tokenizer, seqs, subj_idxs, ell,
                    dm_ids, dm_targets, dm_origs, vecs_dm,
                    batch_size=args.batch_size,
                )
                perm_dm = np.random.default_rng(888).permutation(len(dm_pos))
                hits_dm_shuf = study.run_batched_causal_swaps(
                    model, tokenizer, seqs, subj_idxs, ell,
                    dm_ids, dm_targets, dm_origs, vecs_dm[perm_dm],
                    batch_size=args.batch_size,
                )
                dm_acc = float(hits_dm.mean())
                dm_shuf_acc = float(hits_dm_shuf.mean())
                dm_hits_list = [int(x) for x in hits_dm.tolist()]
                dm_shuf_list = [int(x) for x in hits_dm_shuf.tolist()]

            mcn = study.exact_mcnemar_p(hits_te, hits_shuf)
            recip_res["manifolds"][mkey] = {
                "best_D_val": best_D,
                "val_acc": round(best_val_acc, 4),
                "test_acc": round(float(hits_te.mean()), 4),
                "test_acc_global_s": round(float(hits_te_g.mean()), 4),
                "shuf_acc": round(float(hits_shuf.mean()), 4),
                "mcnemar_p_vs_shuf": mcn["p_two_sided"],
                "mcnemar_a_only": mcn["a_only"],
                "mcnemar_b_only": mcn["b_only"],
                "dm_test_acc": round(dm_acc, 4) if dm_acc is not None else None,
                "dm_shuf_acc": round(dm_shuf_acc, 4) if dm_shuf_acc is not None else None,
                "test_hits": [int(x) for x in hits_te.tolist()],
                "shuf_hits": [int(x) for x in hits_shuf.tolist()],
                "dm_hits": dm_hits_list,
                "dm_shuf_hits": dm_shuf_list,
            }
            print(
                f"  [{recip} | {mkey:<30}] D*={best_D:>3} val={best_val_acc:.3f} "
                f"test={hits_te.mean():.3f} (global_s={hits_te_g.mean():.3f}) "
                f"shuf={hits_shuf.mean():.3f} p={mcn['p_two_sided']:.2e} "
                f"dm={dm_acc if dm_acc is not None else -1:.3f} (shuf={dm_shuf_acc if dm_shuf_acc is not None else -1:.3f})",
                flush=True,
            )

        all_results["recipients"][recip] = recip_res
        # Atomic incremental save after each recipient
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(all_results, f, indent=2)
        Path(tmp).replace(args.out_json)

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        study._maybe_cleanup_hf_cache(repo)

    all_results["elapsed_s"] = round(time.time() - t0, 1)
    with open(args.out_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n=== E6 CAUSAL EVALUATION COMPLETE in {all_results['elapsed_s']}s -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
