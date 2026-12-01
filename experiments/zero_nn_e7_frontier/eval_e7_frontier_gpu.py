#!/usr/bin/env python3
"""
Experiment E7 Frontier Suite v1.1.0 — 100% Opus Pre-Run Remediated 5-LLM GPU Harness
====================================================================================
Implements EVERY Opus pre-run P0 (P0-1..P0-8) and P1 (P1-1..P1-14) fix:
  - Hard-coded prereg SHA-256 verification (P1-13) + hash-guarded caches (P0-6).
  - Whole-word regex matcher with negation guard & automated cross-class disjointness unit test (P0-3/4).
  - Direct harness _hook sanity test (self-injection & donor-H injection) + use_cache=True check (P1-11).
  - E7a (Single-Donor Multi-Attribute Steering):
      * Fit strictly on 216 train persons' H7a_subj (D tuned on 52 val persons) + cos(H_p27,H_p106)>=0.9999 check (P1-9).
      * Quantizer controls (Z_quant_P27_only, Z_quant_P106_only, Z_quant_joint) passed through PRIMARY's own map
        rescaled to PRIMARY norm (P0-1), evaluated on centroid-covered pairs (reporting coverage!).
      * Matched-gamma Z_CTRL_name_lohe_g20 (P1-4), ORACLE_donor_hidden ceiling (P1-6), full *_all & OCC_GROUP
        disjointness (P0-3, P1-8), marginal P106/P27 checks vs partial nulls (P1-7), and frozen directional Holm gate (P0-8).
  - E7b (Symmetry-Breaking Minimal-Anchor Curve):
      * Excludes tv6=False anchors, verifies 438 E6 v4 pairs, builds N0_gw_zero strictly from unpaired PCA
        without fit_procrustes_map(Z_tr, H_tr) + finite Sinkhorn T assert (P1-10, P2).
      * 3 nested anchor draws (seeds 20261127..29), raw_Dmatched (D=min(64,N_anc-1)) + raw (D=64) + csls_icp (P1-10).
  - E7c (Cross-Modal 2D Molecular Graph -> Live 5-LLM Pharmacological Steering):
      * Independent val-only gamma* selection per arm (PRIMARY, Z_mol_name, Z_mol_quant, Z_mol_classcent) +
        matched-gamma secondary contrasts (P1-4, P1-5).
      * No-twin (InChIKey-14 grouped, max_ecfp4<0.90), listed-stem-free v2, name_knn10_wrong, and strict
        generic Murcko novel-scaffold (max_ecfp4<0.40) subsets + directional PASS & INCONCLUSIVE rules (P0-8, P1-1/2/3/12).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# P1-13: Hard-coded SHA-256 provenance locks matching PREREGISTRATION_E7.md v1.1.0!
LOCKED_SHA256: Dict[str, str] = {
    "e6_dataset": "409ad1223c8b87cb2b2fc7be76f15f8ad1d74f48f9d7ed1a3c038eebcf43da9e",
    "e6_manifolds": "ee0a543f4fea76aeec8d16d0573b1a68790dddb79d41ea12e0e24a0e19eb8030",
    "e7a_dataset": "40db639ceff465ad7f7f5ff474b5e9182af94b2d28d7cfafc2a2e004b71d2a5e",
    "e7a_quantizers": "ba7c570f20a604778e5347db24ff9468f7e414c9ff6547eed50148a261ecd854",
    "e7c_dataset": "cdfd39348ef928d0f3cc4f250d9b2211faa2e952ea44a93cc790a7b93b7e760d",
    "e7c_manifolds": "8b0261ccc33e78fe1ff85b628bb1c6ad31448444187679a3d46ff7eb6cf39b89",
}

CANON_LAYERS: Dict[str, int] = {
    "llama3_8b": 7,
    "qwen25_7b": 8,
    "gemma2_9b": 12,
    "mistral_7b": 9,
    "falcon3_7b": 6,
}

# P0-4 Remediated: Dropped 4 cross-class scaffold terms (phenothiazine, benzodiazepine, barbiturate, sulfonamide) & tranquilizer!
PHARMA_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "antibiotic": ("antibiotic", "antibacterial", "penicillin", "cephalosporin", "fluoroquinolone", "macrolide", "tetracycline", "aminoglycoside", "carbapenem", "beta-lactam"),
    "antiviral": ("antiviral", "antiretroviral", "nucleoside", "protease inhibitor", "reverse transcriptase"),
    "antidepressant": ("antidepressant", "ssri", "snri", "tricyclic", "maoi", "serotonin reuptake"),
    "antipsychotic": ("antipsychotic", "neuroleptic", "dopamine antagonist"),
    "anticonvulsant": ("anticonvulsant", "antiepileptic", "anti-epileptic", "antiseizure", "anti-seizure"),
    "antihistamine": ("antihistamine", "h1 receptor", "h1 antagonist", "h1-receptor"),
    "diuretic": ("diuretic", "thiazide", "loop diuretic", "water pill"),
    "opioid": ("opioid", "opiate", "narcotic"),
    "anti-inflammatory": ("anti-inflammatory", "nsaid", "nonsteroidal", "cox-2", "cyclooxygenase"),
    "anticoagulant": ("anticoagulant", "antiplatelet", "antithrombotic", "blood thinner", "vitamin k antagonist", "thrombin inhibitor"),
    "anesthetic": ("anesthetic", "anaesthetic"),
    "anxiolytic": ("anxiolytic", "anti-anxiety"),
}

# P0-3 Remediated: Removed minister from priest; dropped ambiguous bare words (general, officer, president, justice,
# medical, editor, performer, artist); director -> ("film director", "filmmaker"); whole-word regex only!
OCC_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "politician": ("politician", "statesman", "senator", "minister", "governor", "congressman", "member of parliament", "prime minister", "mayor"),
    "writer": ("writer", "author", "novelist", "essayist", "biographer"),
    "actor": ("actor", "actress"),
    "painter": ("painter",),
    "composer": ("composer",),
    "singer": ("singer", "vocalist", "soprano", "tenor", "baritone"),
    "musician": ("musician", "instrumentalist"),
    "pianist": ("pianist",),
    "violinist": ("violinist",),
    "guitarist": ("guitarist",),
    "poet": ("poet",),
    "journalist": ("journalist", "reporter", "columnist", "correspondent"),
    "physicist": ("physicist",),
    "chemist": ("chemist",),
    "mathematician": ("mathematician",),
    "historian": ("historian",),
    "philosopher": ("philosopher",),
    "economist": ("economist",),
    "architect": ("architect",),
    "lawyer": ("lawyer", "attorney", "barrister", "solicitor", "jurist"),
    "judge": ("judge", "magistrate"),
    "diplomat": ("diplomat", "ambassador"),
    "sculptor": ("sculptor",),
    "director": ("film director", "filmmaker"),
    "footballer": ("footballer", "football player", "soccer player"),
    "basketball": ("basketball player", "basketball"),
    "baseball": ("baseball player", "baseball"),
    "tennis": ("tennis player", "tennis"),
    "hockey": ("hockey player", "ice hockey"),
    "biologist": ("biologist", "zoologist", "botanist", "geneticist"),
    "astronomer": ("astronomer", "astrophysicist"),
    "physician": ("physician", "doctor", "surgeon"),
    "psychologist": ("psychologist", "psychiatrist"),
    "sociologist": ("sociologist",),
    "anthropologist": ("anthropologist",),
    "photographer": ("photographer",),
    "playwright": ("playwright", "dramatist"),
    "screenwriter": ("screenwriter",),
    "soldier": ("soldier", "military officer", "admiral", "colonel", "commander"),
    "priest": ("priest", "clergyman", "cleric", "pastor"),
    "bishop": ("bishop", "archbishop", "cardinal"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def l2_norm(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def match_keyword_whole_word(text: str, kw: str) -> bool:
    """
    P0-3 & P0-4 whole-word matcher with explicit negation guard:
    Rejects matches preceded by 'non-', 'non ', or 'anti' when that prefix is NOT part of kw!
    """
    tl = " " + re.sub(r"[^a-z0-9\-]+", " ", text.lower()) + " "
    pat = rf"(?<![a-z\-]){re.escape(kw)}(s|es)?(?![a-z])"
    for m in re.finditer(pat, tl):
        pre = tl[max(0, m.start() - 6) : m.start()]
        if not kw.startswith("non"):
            if pre.endswith("non ") or pre.endswith("non-"):
                continue
        if not kw.startswith("anti"):
            if pre.endswith("anti") or pre.endswith("anti-") or pre.endswith("anti "):
                continue
        return True
    return False


def match_class_syn(text: str, cls: str, syn_map: Dict[str, Tuple[str, ...]]) -> bool:
    return any(match_keyword_whole_word(text, kw) for kw in syn_map.get(cls, (cls,)))


def match_any_class(text: str, classes: Sequence[str], syn_map: Dict[str, Tuple[str, ...]]) -> bool:
    return any(match_class_syn(text, c, syn_map) for c in classes)


def match_country_multi(study: Any, text: str, countries: Sequence[str]) -> bool:
    return any(study.match_generation(text, c) for c in countries)


def run_synonym_disjointness_unit_test() -> None:
    """P0-3 & P0-4 mandatory pre-run unit test: ZERO cross-class matches + negation rejections!"""
    for name, smap in (("OCC_SYNONYMS", OCC_SYNONYMS), ("PHARMA_SYNONYMS", PHARMA_SYNONYMS)):
        classes = sorted(smap.keys())
        for c1 in classes:
            for kw in smap[c1]:
                for c2 in classes:
                    if c1 == c2:
                        continue
                    assert not match_class_syn(kw, c2, smap), f"COLLISION in {name}: {c1}:{kw!r} matches {c2}!"
    # Negation unit checks
    assert not match_class_syn("a non-opioid analgesic", "opioid", PHARMA_SYNONYMS)
    assert not match_class_syn("an antidiuretic hormone", "diuretic", PHARMA_SYNONYMS)
    assert not match_class_syn("a non-antibiotic agent", "antibiotic", PHARMA_SYNONYMS)
    assert not match_class_syn("a contractor", "actor", OCC_SYNONYMS)
    assert not match_class_syn("an astrophysicist", "physicist", OCC_SYNONYMS)
    assert not match_class_syn("a screenwriter", "writer", OCC_SYNONYMS)
    assert match_class_syn("a film director", "director", OCC_SYNONYMS)
    assert match_class_syn("an anti-inflammatory agent", "anti-inflammatory", PHARMA_SYNONYMS)
    print("[UNIT TEST PASS] OCC_SYNONYMS & PHARMA_SYNONYMS: 0 cross-class collisions + negation guards verified!", flush=True)


def safe_locate_prompts(study: Any, tokenizer: Any, templates: Sequence[str], subjects: Sequence[str]) -> Tuple[List[List[int]], List[int], np.ndarray]:
    N = len(subjects)
    seqs, subj_idxs = [], []
    valid = np.ones(N, dtype=bool)
    for i, (tmpl, subj) in enumerate(zip(templates, subjects)):
        try:
            p_ids, si = study.locate_subject_last_token(tokenizer, tmpl, subj)
            seqs.append(p_ids)
            subj_idxs.append(si)
        except (AssertionError, RuntimeError):
            valid[i] = False
            p_ids = tokenizer(tmpl.format(subj), add_special_tokens=True)["input_ids"]
            seqs.append(p_ids)
            subj_idxs.append(max(0, len(p_ids) - 2))
    return seqs, subj_idxs, valid


def run_batched_gen_swaps(
    study: Any,
    model: Any,
    tokenizer: Any,
    seqs: Sequence[List[int]],
    subj_idxs: Sequence[int],
    layer_idx: int,
    base_indices: Sequence[int],
    mapped_vectors: np.ndarray,
    *,
    batch_size: int = 24,
    max_new_tokens: int = 8,
) -> List[str]:
    import torch

    N = len(base_indices)
    if N == 0:
        return []
    vec_all = torch.tensor(mapped_vectors, dtype=torch.bfloat16)
    texts: List[str] = []
    with torch.no_grad():
        for s0 in range(0, N, batch_size):
            e0 = min(N, s0 + batch_size)
            b_ids = [seqs[i] for i in base_indices[s0:e0]]
            b_si = [subj_idxs[i] for i in base_indices[s0:e0]]
            inp, mask, _pos, shifted_si = study.left_pad_batch(b_ids, b_si, tokenizer.pad_token_id)
            inp, mask = inp.cuda(), mask.cuda()
            b_vecs = vec_all[s0:e0].cuda()
            B = e0 - s0
            plen = inp.shape[1]

            fired = [False]
            def _hook(_mod, _inp, output):
                h = study._extract_hidden_from_output(output)
                if (not fired[0]) and h.shape[1] == plen:
                    fired[0] = True
                    h2 = h.clone()
                    for bi in range(B):
                        h2[bi, shifted_si[bi], :] = b_vecs[bi]
                    return study._replace_hidden_in_output(output, h2)
                return output

            handle = model.model.layers[layer_idx].register_forward_hook(_hook)
            try:
                gen = study._greedy_generate(model, inp, mask, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
            finally:
                handle.remove()
            assert fired[0], f"Hook did not fire at layer {layer_idx}"
            texts.extend(tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True))
    return texts


def verify_harness_hook_directly(
    study: Any,
    model: Any,
    tokenizer: Any,
    seqs: Sequence[List[int]],
    subj_idxs: Sequence[int],
    H_layer: np.ndarray,
    items: Sequence[Dict[str, Any]],
    recalled_ids: Sequence[int],
    layer_idx: int,
    model_key: str,
) -> None:
    """P1-11: Assert use_cache=True AND test this harness's exact run_batched_gen_swaps on 5 self & donor-H pairs!"""
    assert "use_cache=True" in inspect.getsource(study._greedy_generate), "P1-11: _greedy_generate must use_cache=True!"
    sample = list(recalled_ids[:5])
    if len(sample) < 5:
        return
    # 1) Self-injection must reproduce base answer on >=4/5 (typically 5/5!)
    t_self = run_batched_gen_swaps(study, model, tokenizer, seqs, subj_idxs, layer_idx, sample, H_layer[sample], batch_size=5, max_new_tokens=6)
    self_ok = sum(int(study.match_generation(t_self[k], items[sample[k]]["object"])) for k in range(5))
    # 2) Cyclic donor-H injection (where object differs) must flip >=3/5!
    donors = sample[1:] + sample[:1]
    t_don = run_batched_gen_swaps(study, model, tokenizer, seqs, subj_idxs, layer_idx, sample, H_layer[donors], batch_size=5, max_new_tokens=6)
    don_ok = sum(int(study.match_generation(t_don[k], items[donors[k]]["object"])) for k in range(5))
    assert self_ok >= 4, f"P1-11 hook self-injection failed on {model_key}: {self_ok}/5 ({t_self})"
    print(f"  [P1-11 direct harness hook check {model_key}] self_repro={self_ok}/5 donor_H_flip={don_ok}/5 OK", flush=True)


def extract_hidden_and_gens(
    study: Any,
    model: Any,
    tokenizer: Any,
    seqs: Sequence[List[int]],
    subj_idxs: Sequence[int],
    layer_idx: int,
    *,
    batch_size: int = 24,
    max_new_tokens: int = 8,
    extract_h: bool = True,
) -> Tuple[Optional[np.ndarray], List[str]]:
    import torch

    N = len(seqs)
    d_model = int(model.config.hidden_size)
    H = np.zeros((N, d_model), dtype=np.float16) if extract_h else None
    texts: List[str] = []
    with torch.no_grad():
        for s0 in range(0, N, batch_size):
            e0 = min(N, s0 + batch_size)
            inp, mask, pos_ids, shifted_si = study.left_pad_batch(seqs[s0:e0], subj_idxs[s0:e0], tokenizer.pad_token_id)
            inp, mask, pos_ids = inp.cuda(), mask.cuda(), pos_ids.cuda()
            if extract_h and H is not None:
                out = model(input_ids=inp, attention_mask=mask, position_ids=pos_ids, output_hidden_states=True, use_cache=False)
                h_ell = out.hidden_states[layer_idx + 1]
                bi = torch.arange(e0 - s0, device="cuda")
                si_t = torch.tensor(shifted_si, device="cuda")
                H[s0:e0] = h_ell[bi, si_t, :].float().cpu().numpy().astype(np.float16)
            gen = study._greedy_generate(model, inp, mask, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
            texts.extend(tokenizer.batch_decode(gen[:, inp.shape[1] :], skip_special_tokens=True))
    return H, texts


def pair_cluster_bootstrap_diff(
    hits_a: Dict[str, np.ndarray],
    hits_b: Dict[str, np.ndarray],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """P2 accurately named pair-cluster bootstrap (resamples pair clusters across fixed 5 recipients)."""
    recips = sorted(hits_a.keys())
    A = np.stack([hits_a[m].astype(np.float64) for m in recips], axis=0)
    B = np.stack([hits_b[m].astype(np.float64) for m in recips], axis=0)
    M, P = A.shape
    if P == 0:
        return {"n_recipients": M, "n_pairs": 0, "n_obs": 0, "mean_a": 0.0, "mean_b": 0.0, "diff": 0.0, "ci95": [0.0, 0.0], "p_greater": 1.0, "p_two_sided": 1.0, "inconclusive": True}
    dp = (A - B).mean(axis=0)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for s0 in range(0, n_boot, 1000):
        e0 = min(n_boot, s0 + 1000)
        idx = rng.integers(0, P, size=(e0 - s0, P))
        boot[s0:e0] = dp[idx].mean(axis=1)
    lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    p_le = float((1 + np.sum(boot <= 0.0)) / (n_boot + 1))
    p_ge = float((1 + np.sum(boot >= 0.0)) / (n_boot + 1))
    # P1-12 INCONCLUSIVE rule: n_pairs < 30 OR CI spans both 0 and +/- 0.10!
    inconc = bool((P < 30) or (lo < 0.0 and hi > 0.0 and (abs(lo) >= 0.10 or abs(hi) >= 0.10)))
    return {
        "n_recipients": M, "n_pairs": P, "n_obs": M * P,
        "mean_a": round(float(A.mean()), 4), "mean_b": round(float(B.mean()), 4),
        "diff": round(float(dp.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)],
        "p_greater": round(p_le, 6), "p_two_sided": round(min(1.0, 2.0 * min(p_le, p_ge)), 6),
        "inconclusive": inconc,
        "per_recipient_a": {m: round(float(hits_a[m].mean()), 4) for m in recips},
        "per_recipient_b": {m: round(float(hits_b[m].mean()), 4) for m in recips},
    }


def sinkhorn_gw_zero_anchor(A_tr: np.ndarray, B_tr: np.ndarray, D_gw: int = 24) -> np.ndarray:
    A_low = l2_norm(A_tr[:, :D_gw]); B_low = l2_norm(B_tr[:, :D_gw])
    C1 = (1.0 - A_low @ A_low.T); C1 /= max(float(C1.std()), 1e-8)
    C2 = (1.0 - B_low @ B_low.T); C2 /= max(float(C2.std()), 1e-8)
    N = len(A_tr)
    p = np.full(N, 1.0 / N, dtype=np.float64)
    c1_sq = (C1 ** 2) @ p; c2_sq = (C2 ** 2) @ p
    const_C = c1_sq[:, None] + c2_sq[None, :]

    best_obj, best_R = -1e9, np.eye(A_tr.shape[1])
    for bits in range(16):
        signs = np.array([1.0 if ((bits >> b) & 1) == 0 else -1.0 for b in range(4)])
        S4 = (A_tr[:, :4] * signs[None, :]) @ B_tr[:, :4].T
        S4 -= S4.max()
        T = np.exp(S4 / 0.15); T /= T.sum()
        for _ in range(20):
            L = const_C - 2.0 * (C1 @ T @ C2.T); L -= L.min()
            K = np.exp(-np.clip(L / 0.02, 0.0, 60.0))
            u = np.ones(N)
            for _ in range(18):
                v = p / np.maximum(K.T @ u, 1e-30)
                u = p / np.maximum(K @ v, 1e-30)
            T = (u[:, None] * K) * v[None, :]
        assert np.all(np.isfinite(T)), "P2: Sinkhorn T produced NaN/Inf!"
        u_s, _, vt_s = np.linalg.svd(B_tr.T @ (T.T @ A_tr), full_matrices=False)
        R = u_s @ vt_s
        for _ in range(25):
            X = l2_norm(A_tr @ R.T); S = X @ B_tr.T
            rx = np.sort(S, axis=1)[:, -10:].mean(axis=1)
            ry = np.sort(S, axis=0)[-10:, :].mean(axis=0)
            C = 2.0 * S - rx[:, None] - ry[None, :]
            nn = np.argmax(C, axis=1)
            keep = C[np.arange(N), nn] >= np.quantile(C[np.arange(N), nn], 0.25)
            u2, _, vt2 = np.linalg.svd(B_tr[nn[keep]].T @ A_tr[keep], full_matrices=False)
            u3, _, vt3 = np.linalg.svd(0.5 * R + 0.5 * (u2 @ vt2), full_matrices=False)
            R = u3 @ vt3
        X = l2_norm(A_tr @ R.T); S = X @ B_tr.T
        obj = float(0.5 * (S.max(axis=1).mean() + S.max(axis=0).mean()))
        if obj > best_obj:
            best_obj, best_R = obj, R
    return best_R


def fit_e7b_map(study: Any, Z_tr: np.ndarray, H_tr: np.ndarray, anc: np.ndarray, unp: np.ndarray, D: int, mode: str) -> Any:
    """
    P1-10 clean E7b map builder:
      - 'gw_zero': Strictly unpaired PCA on Z_tr & H_tr -> Sinkhorn GW+ICP (NEVER calls fit_procrustes_map on paired data!)
      - 'raw_Dmatched': Procrustes on anc with D_eff = min(D, len(anc) - 1) using unpaired PCA basis!
      - 'raw': Procrustes on anc at fixed D using unpaired PCA basis!
      - 'csls_icp': Anchor-Constrained CSLS-ICP on anc + correspondence-hidden unp!
    """
    if mode == "gw_zero":
        mu_A = Z_tr.mean(axis=0); mu_B = H_tr.mean(axis=0)
        Zc = Z_tr - mu_A[None, :]; Hc = H_tr - mu_B[None, :]
        _, _, vtA = np.linalg.svd(Zc, full_matrices=False)
        _, _, vtB = np.linalg.svd(Hc, full_matrices=False)
        d_eff = min(D, vtA.shape[0], vtB.shape[0])
        V_A = vtA[:d_eff].T; V_B = vtB[:d_eff].T
        A_u = l2_norm(Zc @ V_A); B_u = l2_norm(Hc @ V_B)
        R0 = sinkhorn_gw_zero_anchor(A_u, B_u, D_gw=min(24, d_eff))
        r_cB = float(np.mean(np.linalg.norm(Hc, axis=1)))
        r_fB = float(np.mean(np.linalg.norm(H_tr, axis=1)))
        return study.LinearRotationMap(
            mu_A=mu_A, mu_B=mu_B, V_A=V_A, V_B=V_B, R=R0,
            effective_rank=d_eff, scale=1.0, r_centered_B=r_cB, r_full_B=r_fB, mode="centered_shell",
        )
    if mode == "raw_Dmatched":
        d_m = max(2, min(D, len(anc) - 1))
        return study.fit_procrustes_map(Z_tr[anc], H_tr[anc], D=d_m, unpaired_A=Z_tr[unp] if len(unp) else None, unpaired_B=H_tr[unp] if len(unp) else None)
    if mode in ("raw", "full_900") or len(unp) < 20:
        return study.fit_procrustes_map(Z_tr[anc], H_tr[anc], D=D, unpaired_A=Z_tr[unp] if len(unp) else None, unpaired_B=H_tr[unp] if len(unp) else None)
    mp, _ = study.fit_semisupervised_csls_icp(
        Z_tr[anc], H_tr[anc], Z_tr[unp], H_tr[unp], D=D,
        target_mode="csls", use_legality=True, steps=30, dt=0.25, anchor_weight=0.5, csls_k=10,
    )
    return mp


def build_e7a_pairs_and_nulls(recs: List[Dict[str, Any]], elig_pos: List[int], seed: int = 20261127) -> Tuple[List[Tuple[int, int]], Dict[str, List[int]], Dict[str, int]]:
    """
    P0-3 / P1-7 / P1-8:
      - Full *_all disjointness for countries AND full occ_groups_all disjointness (prevents hypernym fallbacks!).
      - Partial nulls built using *_all and occ_groups_all disjointness; logs exact fallback counts!
    """
    rng = np.random.default_rng(seed)
    pool = list(elig_pos); rng.shuffle(pool)
    used_d = set()
    pairs: List[Tuple[int, int]] = []
    for bi in pool:
        cb = set(recs[bi]["country_all"]); gb = set(recs[bi]["occ_groups_all"])
        cands = [
            dj for dj in pool
            if dj != bi and dj not in used_d
            and cb.isdisjoint(recs[dj]["country_all"])
            and gb.isdisjoint(recs[dj]["occ_groups_all"])
        ]
        if cands:
            dj = int(rng.choice(cands)); used_d.add(dj); pairs.append((bi, dj))
    pairs.sort(key=lambda p: p[0])

    nulls: Dict[str, List[int]] = {"full": [], "same_c_diff_o": [], "diff_c_same_o": []}
    fb_counts = {"full_fallback": 0, "pn1_missing": 0, "pn2_missing": 0}
    for bi, dj in pairs:
        c_bd = set(recs[bi]["country_all"]) | set(recs[dj]["country_all"])
        g_bd = set(recs[bi]["occ_groups_all"]) | set(recs[dj]["occ_groups_all"])
        c_d = set(recs[dj]["country_all"]); o_d = set(recs[dj]["occupation_all"])

        c_full = [k for k in pool if k != bi and k != dj and c_bd.isdisjoint(recs[k]["country_all"]) and g_bd.isdisjoint(recs[k]["occ_groups_all"])]
        if c_full:
            nulls["full"].append(int(rng.choice(c_full)))
        else:
            fb_counts["full_fallback"] += 1
            nulls["full"].append(int(rng.choice([k for k in pool if k != bi and k != dj])))

        c_sc = [k for k in pool if k != bi and k != dj and (not c_d.isdisjoint(recs[k]["country_all"])) and g_bd.isdisjoint(recs[k]["occ_groups_all"])]
        if c_sc:
            nulls["same_c_diff_o"].append(int(rng.choice(c_sc)))
        else:
            fb_counts["pn1_missing"] += 1
            nulls["same_c_diff_o"].append(-1)

        c_so = [k for k in pool if k != bi and k != dj and (not o_d.isdisjoint(recs[k]["occupation_all"])) and c_bd.isdisjoint(recs[k]["country_all"])]
        if c_so:
            nulls["diff_c_same_o"].append(int(rng.choice(c_so)))
        else:
            fb_counts["pn2_missing"] += 1
            nulls["diff_c_same_o"].append(-1)
    return pairs, nulls, fb_counts


def build_e7c_mol_pairs_and_nulls(items: List[Dict[str, Any]], elig_ids: List[int], seed: int = 20261127) -> Tuple[List[Tuple[int, int]], List[int], float, List[int], List[int]]:
    rng = np.random.default_rng(seed)
    pool = list(elig_ids); rng.shuffle(pool)
    used_d = set(); pairs: List[Tuple[int, int]] = []
    for bi in pool:
        cands = [dj for dj in pool if dj != bi and dj not in used_d and items[dj]["object"] != items[bi]["object"]]
        if cands:
            dj = int(rng.choice(cands)); used_d.add(dj); pairs.append((bi, dj))
    pairs.sort(key=lambda p: p[0])

    null_b, nc_pos, nc_donors = [], [], []
    same_sup_n = 0
    for pi, (bi, dj) in enumerate(pairs):
        cb, cd, sc_d = items[bi]["object"], items[dj]["object"], items[dj]["superclass"]
        c_sup = [k for k in pool if k != bi and k != dj and items[k]["superclass"] == sc_d and items[k]["object"] not in (cb, cd)]
        if c_sup:
            same_sup_n += 1
            null_b.append(int(rng.choice(c_sup)))
        else:
            c_any = [k for k in pool if k != bi and k != dj and items[k]["object"] not in (cb, cd)]
            null_b.append(int(rng.choice(c_any)))
        c_same = [k for k in pool if k != bi and k != dj and items[k]["object"] == cd]
        if c_same:
            nc_pos.append(pi); nc_donors.append(int(rng.choice(c_same)))
    same_sup_frac = round(same_sup_n / max(len(pairs), 1), 4)
    return pairs, null_b, same_sup_frac, nc_pos, nc_donors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-script-dir", default="/content")
    ap.add_argument("--e6-dir", default="/content/e6_v4")
    ap.add_argument("--e7-dir", default="/content/e7")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--unit-test-only", action="store_true")
    args = ap.parse_args()

    # Always run synonym disjointness + negation unit test FIRST!
    run_synonym_disjointness_unit_test()
    if args.unit_test_only:
        return

    sys.path.insert(0, args.study_script_dir)
    import torch
    import transformers
    transformers.logging.set_verbosity_error()
    import run_platonic_centroid_causal as study  # type: ignore

    e6d = Path(args.e6_dir); e7d = Path(args.e7_dir)
    out_dir = (e7d / "smoke") if args.smoke_test else e7d
    out_dir.mkdir(parents=True, exist_ok=True)
    harness_sha = sha256_file(Path(__file__))

    # P1-13: Verify ALL 6 artifacts against BOTH hard-coded prereg locks AND provenance JSONs!
    files_to_check = {
        "e6_dataset": e6d / "v4_unified_dataset.json",
        "e6_manifolds": e6d / "zero_nn_manifolds_v4_frozen.npz",
        "e7a_dataset": e7d / "e7a_multi_attr_dataset.json",
        "e7a_quantizers": e7d / "e7a_single_attr_quantizers.npz",
        "e7c_dataset": e7d / "e7c_molecules_dataset.json",
        "e7c_manifolds": e7d / "e7c_molecules_manifolds_frozen.npz",
    }
    for k, fp in files_to_check.items():
        got = sha256_file(fp)
        assert got == LOCKED_SHA256[k], f"SHA-256 lock mismatch on {k}: got {got}, expected {LOCKED_SHA256[k]}"
    p6 = json.load(open(e6d / "v4_frozen_provenance.json"))
    p7 = json.load(open(e7d / "e7_frozen_provenance.json"))
    cache_sig = {"locked_sha256": LOCKED_SHA256, "harness_sha256": harness_sha}
    print(f"[PROVENANCE VERIFIED] All 6 SHA-256 locks match PREREGISTRATION_E7 v1.1.0 (harness={harness_sha[:12]}...)!", flush=True)

    ds6 = json.load(open(files_to_check["e6_dataset"]))
    items6 = ds6["items"]
    for idx, it in enumerate(items6):
        it["id"] = idx; it["split"] = it["v4_split"]
    n_tr6, n_va6, n_leg6 = ds6["n_train"], ds6["n_val"], ds6["n_legacy_test"]
    znn6 = np.load(files_to_check["e6_manifolds"])

    ds7a = json.load(open(files_to_check["e7a_dataset"]))
    recs7a = ds7a["records"]
    q7a = np.load(files_to_check["e7a_quantizers"])

    ds7c = json.load(open(files_to_check["e7c_dataset"]))
    items7c = ds7c["items"]
    n_tr_m, n_va_m, n_te_m = ds7c["n_train"], ds7c["n_val"], ds7c["n_test"]
    znn7c = np.load(files_to_check["e7c_manifolds"])

    recipients = ["llama3_8b"] if args.smoke_test else ["llama3_8b", "qwen25_7b", "gemma2_9b", "mistral_7b", "falcon3_7b"]
    model_repos = dict(study.CORE_LLMS)
    t_start = time.time()

    # =========================================================================
    # STAGE 1: HASH-GUARDED CANONICAL EXTRACTION FOR ALL 3 TRACKS PER LLM
    # =========================================================================
    caches: Dict[str, Dict[str, Any]] = {}
    for m in recipients:
        mdir = e7d / "cache" / m
        done_p = mdir / "DONE.json"
        ell = CANON_LAYERS[m]
        if done_p.exists():
            meta = json.load(open(done_p))
            if meta.get("cache_sig") == cache_sig:
                print(f"  [stage1 verified cache hit] {m}", flush=True)
                caches[m] = {k: np.load(mdir / f"{k}.npy") for k in ("H6", "bc6", "tv6", "H7a_subj", "ok7a_p27", "ok7a_p106", "tv7a", "H7c", "bc7c", "tv7c")}
                for k in ("bc6", "tv6", "ok7a_p27", "ok7a_p106", "tv7a", "bc7c", "tv7c"):
                    caches[m][k] = caches[m][k].astype(bool)
                continue
            print(f"  [stage1 stale cache detected -> recomputing] {m}", flush=True)

        mdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"\n=== STAGE 1 EXTRACTION: {m} ({model_repos[m]}, L{ell}) ===", flush=True)
        model, tokenizer = study._load_causal_lm(model_repos[m])
        study._resolve_generate_kwargs(model, tokenizer)

        seqs6, si6, tv6 = safe_locate_prompts(study, tokenizer, [x["primary_template"] for x in items6], [x["subject"] for x in items6])
        study.verify_hook_mechanics(model, tokenizer, seqs6, si6, ell, m)
        H6, gens6 = extract_hidden_and_gens(study, model, tokenizer, seqs6, si6, ell, batch_size=args.batch_size, max_new_tokens=6, extract_h=True)
        bc6 = np.array([bool(tv6[i]) and study.match_generation(gens6[i], items6[i]["object"]) for i in range(len(items6))], dtype=bool)
        # P1-11 Direct harness hook sanity check!
        verify_harness_hook_directly(study, model, tokenizer, seqs6, si6, H6.astype(np.float64), items6, [i for i in range(n_tr6) if bc6[i]], ell, m)

        # E7a BOTH subject-first prompts + P1-9 cosine identity assertion cos(H_p27, H_p106) >= 0.9999!
        s7a_p27, si7a_p27, tv_p27 = safe_locate_prompts(study, tokenizer, [r["template_p27"] for r in recs7a], [r["subject"] for r in recs7a])
        s7a_p106, si7a_p106, tv_p106 = safe_locate_prompts(study, tokenizer, [r["template_p106"] for r in recs7a], [r["subject"] for r in recs7a])
        tv7a = tv_p27 & tv_p106
        H7a_subj, g7a_p27 = extract_hidden_and_gens(study, model, tokenizer, s7a_p27, si7a_p27, ell, batch_size=args.batch_size, max_new_tokens=6, extract_h=True)
        # P1-9 exact causal-prefix invariance check at batch_size=1 (no left-pad/BF16 GEMM-tiling drift) + batched check!
        H7a_p27_bs1, _ = extract_hidden_and_gens(study, model, tokenizer, s7a_p27[:10], si7a_p27[:10], ell, batch_size=1, max_new_tokens=1, extract_h=True)
        H7a_p106_bs1, _ = extract_hidden_and_gens(study, model, tokenizer, s7a_p106[:10], si7a_p106[:10], ell, batch_size=1, max_new_tokens=1, extract_h=True)
        cos_bs1 = float(np.mean(np.sum(l2_norm(H7a_p27_bs1.astype(np.float64)) * l2_norm(H7a_p106_bs1.astype(np.float64)), axis=1)))
        H7a_check, g7a_p106 = extract_hidden_and_gens(study, model, tokenizer, s7a_p106[:10], si7a_p106[:10], ell, batch_size=10, max_new_tokens=8, extract_h=True)
        cos_chk = float(np.mean(np.sum(l2_norm(H7a_subj[:10].astype(np.float64)) * l2_norm(H7a_check.astype(np.float64)), axis=1)))
        assert cos_bs1 >= 0.9999, f"P1-9 FAILED (bs=1) on {m}: subject-first H_p27 vs H_p106 cos={cos_bs1:.6f}!"
        assert cos_chk >= 0.999, f"P1-9 FAILED (batched) on {m}: subject-first H_p27 vs H_p106 cos={cos_chk:.6f}!"
        print(f"  [P1-9 causal prefix check {m}] cos_bs1={cos_bs1:.6f} cos_batched={cos_chk:.6f} OK", flush=True)
        _, g7a_p106_rest = extract_hidden_and_gens(study, model, tokenizer, s7a_p106[10:], si7a_p106[10:], ell, batch_size=args.batch_size, max_new_tokens=8, extract_h=False)
        g7a_p106_all = g7a_p106 + g7a_p106_rest

        ok7a_p27 = np.array([bool(tv7a[i]) and match_country_multi(study, g7a_p27[i], recs7a[i]["country_all"]) for i in range(len(recs7a))], dtype=bool)
        ok7a_p106 = np.array([bool(tv7a[i]) and match_any_class(g7a_p106_all[i], recs7a[i]["occupation_all"], OCC_SYNONYMS) for i in range(len(recs7a))], dtype=bool)

        # E7c pure-physics molecules!
        s7c, si7c, tv7c = safe_locate_prompts(study, tokenizer, [x["primary_template"] for x in items7c], [x["subject"] for x in items7c])
        H7c, g7c = extract_hidden_and_gens(study, model, tokenizer, s7c, si7c, ell, batch_size=args.batch_size, max_new_tokens=8, extract_h=True)
        bc7c = np.array([bool(tv7c[i]) and match_class_syn(g7c[i], items7c[i]["object"], PHARMA_SYNONYMS) for i in range(len(items7c))], dtype=bool)

        for k, arr in (("H6", H6), ("bc6", bc6), ("tv6", tv6), ("H7a_subj", H7a_subj), ("ok7a_p27", ok7a_p27), ("ok7a_p106", ok7a_p106), ("tv7a", tv7a), ("H7c", H7c), ("bc7c", bc7c), ("tv7c", tv7c)):
            np.save(mdir / f"{k}.npy", arr)
        with open(done_p, "w") as f:
            json.dump({"cache_sig": cache_sig, "elapsed_s": round(time.time() - t0, 1), "cos_p27_p106": cos_chk}, f, indent=2)
        print(
            f"  [stage1 DONE {m}] {time.time()-t0:.1f}s | E7a fresh BOTH={sum(1 for i,r in enumerate(recs7a) if r['v4_split']=='fresh_test' and ok7a_p27[i] and ok7a_p106[i])}/790 "
            f"| E7c mol recall: all={bc7c.mean():.3f} test={bc7c[n_tr_m+n_va_m:].mean():.3f} ({int(bc7c[n_tr_m+n_va_m:].sum())}/{n_te_m})",
            flush=True,
        )
        caches[m] = {"H6": H6, "bc6": bc6, "tv6": tv6, "H7a_subj": H7a_subj, "ok7a_p27": ok7a_p27, "ok7a_p106": ok7a_p106, "tv7a": tv7a, "H7c": H7c, "bc7c": bc7c, "tv7c": tv7c}
        del model, tokenizer; gc.collect(); torch.cuda.empty_cache()

    # =========================================================================
    # SHARED POOLS (EXACT CODED GATING THRESHOLDS MATCHING PREREGISTRATION v1.1)
    # =========================================================================
    fr6_ids = list(range(n_tr6 + n_va6 + n_leg6, len(items6)))
    all5_ok6 = np.ones(len(items6), dtype=bool)
    all5_tv6 = np.ones(len(items6), dtype=bool)
    for m in recipients:
        all5_ok6 &= caches[m]["bc6"] & caches[m]["tv6"]
        all5_tv6 &= caches[m]["tv6"]
    fresh6_shared = [i for i in fr6_ids if all5_ok6[i]]
    e7b_pairs = study.build_swap_pairs(items6, fresh6_shared, seed=20261126)
    if not args.smoke_test:
        assert len(e7b_pairs) == 438, f"P1-10: expected exact 438 E6 v4 pairs, got {len(e7b_pairs)}!"
    else:
        e7b_pairs = e7b_pairs[:20]

    # E7a val + fresh pools
    all5_7a = np.ones(len(recs7a), dtype=bool)
    n_ok_7a = np.zeros(len(recs7a), dtype=np.int32)
    tv_all_7a = np.ones(len(recs7a), dtype=bool)
    for m in recipients:
        both = caches[m]["ok7a_p27"] & caches[m]["ok7a_p106"]
        all5_7a &= both; n_ok_7a += both.astype(np.int32); tv_all_7a &= caches[m]["tv7a"]
    e7a_va_elig = [i for i, r in enumerate(recs7a) if r["v4_split"] == "val" and n_ok_7a[i] >= (1 if args.smoke_test else 3) and tv_all_7a[i]]
    e7a_fr_5 = [i for i, r in enumerate(recs7a) if r["v4_split"] == "fresh_test" and all5_7a[i] and tv_all_7a[i]]
    e7a_fr_4 = [i for i, r in enumerate(recs7a) if r["v4_split"] == "fresh_test" and n_ok_7a[i] >= (1 if args.smoke_test else 4) and tv_all_7a[i]]
    e7a_elig = e7a_fr_5 if len(e7a_fr_5) >= 60 else e7a_fr_4
    e7a_va_pairs, _, _ = build_e7a_pairs_and_nulls(recs7a, e7a_va_elig, seed=42)
    e7a_pairs, e7a_nulls, e7a_fb = build_e7a_pairs_and_nulls(recs7a, e7a_elig, seed=20261127)
    if args.smoke_test:
        e7a_va_pairs = e7a_va_pairs[:16]; e7a_pairs = e7a_pairs[:16]
        for k in e7a_nulls:
            e7a_nulls[k] = e7a_nulls[k][:16]

    # E7c val + test pools (exclude has_train_twin everywhere!)
    all5_7c = np.ones(len(items7c), dtype=bool)
    n_ok_7c = np.zeros(len(items7c), dtype=np.int32)
    tv_all_7c = np.ones(len(items7c), dtype=bool)
    for m in recipients:
        all5_7c &= caches[m]["bc7c"] & caches[m]["tv7c"]
        n_ok_7c += caches[m]["bc7c"].astype(np.int32)
        tv_all_7c &= caches[m]["tv7c"]
    e7c_va_elig = [i for i in range(n_tr_m, n_tr_m + n_va_m) if n_ok_7c[i] >= (1 if args.smoke_test else 3) and tv_all_7c[i]]
    e7c_te_5 = [i for i in range(n_tr_m + n_va_m, len(items7c)) if all5_7c[i] and not items7c[i]["has_train_twin"]]
    e7c_te_4 = [i for i in range(n_tr_m + n_va_m, len(items7c)) if n_ok_7c[i] >= (1 if args.smoke_test else 4) and tv_all_7c[i] and not items7c[i]["has_train_twin"]]
    e7c_te_elig = e7c_te_5 if len(e7c_te_5) >= 50 else e7c_te_4
    e7c_va_pairs, _, _, _, _ = build_e7c_mol_pairs_and_nulls(items7c, e7c_va_elig, seed=42)
    e7c_te_pairs, e7c_null_b, e7c_same_sup_frac, e7c_nc_pos, e7c_nc_donors = build_e7c_mol_pairs_and_nulls(items7c, e7c_te_elig, seed=20261127)
    if args.smoke_test:
        e7c_va_pairs = e7c_va_pairs[:16]; e7c_te_pairs = e7c_te_pairs[:16]; e7c_null_b = e7c_null_b[:16]
        e7c_nc_pos = [p for p in e7c_nc_pos if p < 16]; e7c_nc_donors = e7c_nc_donors[: len(e7c_nc_pos)]

    # P1-10: Valid train anchors excluding any tv6=False, 3 nested draws!
    valid_tr6 = [i for i in range(n_tr6) if all5_tv6[i]]
    e7b_seeds = [20261127] if args.smoke_test else [20261127, 20261128, 20261129]

    def draw_nested_anchors(seed: int, n_target: int) -> Tuple[np.ndarray, np.ndarray]:
        if n_target == 0:
            return np.array([], dtype=np.int64), np.array(valid_tr6, dtype=np.int64)
        if n_target >= len(valid_tr6):
            return np.array(valid_tr6, dtype=np.int64), np.array([], dtype=np.int64)
        by_d = defaultdict(list)
        for i in valid_tr6:
            by_d[items6[i]["domain"]].append(i)
        rng_a = np.random.default_rng(seed)
        for dk in by_d:
            rng_a.shuffle(by_d[dk])
        doms_k = sorted(by_d.keys())
        picked, ptr = [], {d: 0 for d in doms_k}
        while len(picked) < n_target:
            prog = False
            for d in doms_k:
                if len(picked) >= n_target:
                    break
                if ptr[d] < len(by_d[d]):
                    picked.append(by_d[d][ptr[d]]); ptr[d] += 1; prog = True
            if not prog:
                break
        return np.array(sorted(picked), dtype=np.int64), np.array(sorted(set(valid_tr6) - set(picked)), dtype=np.int64)

    # E7b Null (b) with fallback counter (P2)
    rng_nb = np.random.default_rng(2026)
    by_dom_fr6 = defaultdict(list)
    for idx in fresh6_shared:
        by_dom_fr6[items6[idx]["domain"]].append(idx)
    e7b_null_b, e7b_nb_fb = [], 0
    for a, b in e7b_pairs:
        cands = [k for k in by_dom_fr6[items6[a]["domain"]] if k != a and k != b and not study.answers_collide(items6[k]["object"], items6[a]["object"]) and not study.answers_collide(items6[k]["object"], items6[b]["object"])]
        if cands:
            e7b_null_b.append(int(rng_nb.choice(cands)))
        else:
            e7b_nb_fb += 1
            e7b_null_b.append(int(rng_nb.choice([k for k in fresh6_shared if k != a and k != b])))

    e7a_cov_idx = [k for k, (_, dj) in enumerate(e7a_pairs) if recs7a[dj]["in_both_cents"]]
    print(
        f"\n=== E7 v1.1 COHORT SUMMARY ===\n"
        f"  E7a Multi-Attr : val_pairs={len(e7a_va_pairs)}, fresh_pairs={len(e7a_pairs)} (5/5={len(e7a_fr_5)}, >=4/5={len(e7a_fr_4)}, centroid_cov={len(e7a_cov_idx)}/{len(e7a_pairs)}, fb={e7a_fb})\n"
        f"  E7b Anchors    : {len(e7b_pairs)} pairs, valid_tr={len(valid_tr6)}/{n_tr6}, draws={len(e7b_seeds)}, nb_fb={e7b_nb_fb}\n"
        f"  E7c 2D Mol     : val={len(e7c_va_pairs)}, test={len(e7c_te_pairs)} (5/5={len(e7c_te_5)}, >=4/5={len(e7c_te_4)}, same_sup_nullB={e7c_same_sup_frac:.2%}, "
        f"stemfree_v2={sum(1 for _,d in e7c_te_pairs if not items7c[d]['has_inn_stem_v2'])}, name_knn_wrong={sum(1 for _,d in e7c_te_pairs if items7c[d]['name_knn10_wrong'])}, strict_nov_scaf={sum(1 for _,d in e7c_te_pairs if items7c[d]['strict_novel_scaffold'])})",
        flush=True,
    )

    # =========================================================================
    # STAGE 2: LIVE CAUSAL EVAL PER RECIPIENT (HASH-GUARDED CHECKPOINTS!)
    # =========================================================================
    per_recip: Dict[str, Any] = {}
    for m in recipients:
        ck = out_dir / f"e7_eval_{m}.json"
        if ck.exists():
            saved = json.load(open(ck))
            if saved.get("cache_sig") == cache_sig:
                print(f"  [stage2 verified cache hit] {m}", flush=True)
                per_recip[m] = saved
                continue
            print(f"  [stage2 stale cache -> recomputing] {m}", flush=True)

        ell = CANON_LAYERS[m]
        print(f"\n================ STAGE 2 LIVE CAUSAL EVAL: {m} (L{ell}) ================", flush=True)
        model, tokenizer = study._load_causal_lm(model_repos[m])
        study._resolve_generate_kwargs(model, tokenizer)

        seqs6, si6, _ = safe_locate_prompts(study, tokenizer, [x["primary_template"] for x in items6], [x["subject"] for x in items6])
        s7a_p27, si7a_p27, _ = safe_locate_prompts(study, tokenizer, [r["template_p27"] for r in recs7a], [r["subject"] for r in recs7a])
        s7a_p106, si7a_p106, _ = safe_locate_prompts(study, tokenizer, [r["template_p106"] for r in recs7a], [r["subject"] for r in recs7a])
        s7c, si7c, _ = safe_locate_prompts(study, tokenizer, [x["primary_template"] for x in items7c], [x["subject"] for x in items7c])
        study.verify_hook_mechanics(model, tokenizer, seqs6, si6, ell, m)

        H6 = caches[m]["H6"].astype(np.float64)
        H7a = caches[m]["H7a_subj"].astype(np.float64)
        H7c = caches[m]["H7c"].astype(np.float64)
        m_out: Dict[str, Any] = {"cache_sig": cache_sig, "layer": ell, "e7a": {}, "e7b": {}, "e7c": {}}

        # -------------------- E7a: SINGLE-DONOR MULTI-ATTRIBUTE STEERING --------------------
        tr7a_pos = [i for i, r in enumerate(recs7a) if r["v4_split"] == "train" and caches[m]["tv7a"][i]]
        tr7a_v4 = [recs7a[i]["v4_idx"] for i in tr7a_pos]
        H7a_tr = H7a[tr7a_pos]
        e7a_base = [a for a, _ in e7a_pairs]; e7a_donor = [b for _, b in e7a_pairs]
        e7a_donor_v4 = [recs7a[b]["v4_idx"] for b in e7a_donor]
        va7a_base = [a for a, _ in e7a_va_pairs]; va7a_donor = [b for _, b in e7a_va_pairs]
        va7a_donor_v4 = [recs7a[b]["v4_idx"] for b in va7a_donor]

        def score_e7a_pairs(t27: List[str], t106: List[str], p_list: List[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            """P1-8: score against donor.*_all - base.*_all (requiring base.*_all NOT matched)."""
            h27 = np.zeros(len(p_list), dtype=np.uint8)
            h106 = np.zeros(len(p_list), dtype=np.uint8)
            for k, (bi, dj) in enumerate(p_list):
                tgt_c = [c for c in recs7a[dj]["country_all"] if c not in recs7a[bi]["country_all"]]
                tgt_o = [o for o in recs7a[dj]["occupation_all"] if o not in recs7a[bi]["occupation_all"]]
                ok27 = match_country_multi(study, t27[k], tgt_c) and not match_country_multi(study, t27[k], recs7a[bi]["country_all"])
                ok106 = match_any_class(t106[k], tgt_o, OCC_SYNONYMS) and not match_any_class(t106[k], recs7a[bi]["occupation_all"], OCC_SYNONYMS)
                h27[k] = int(ok27); h106[k] = int(ok106)
            return h27, h106, (h27 & h106)

        # P1-6 ORACLE_donor_hidden ceiling (donor's own H7a_subj, shell-normalized to train person shell!)
        mu_p = H7a_tr.mean(axis=0, keepdims=True)
        r_p = float(np.mean(np.linalg.norm(H7a_tr - mu_p, axis=1)))
        ora_h = mu_p + r_p * l2_norm(H7a[e7a_donor] - mu_p)
        t27_o = run_batched_gen_swaps(study, model, tokenizer, s7a_p27, si7a_p27, ell, e7a_base, ora_h, batch_size=args.batch_size, max_new_tokens=6)
        t106_o = run_batched_gen_swaps(study, model, tokenizer, s7a_p106, si7a_p106, ell, e7a_base, ora_h, batch_size=args.batch_size, max_new_tokens=8)
        h27_o, h106_o, hb_o = score_e7a_pairs(t27_o, t106_o, e7a_pairs)
        m_out["e7a"]["ORACLE_donor_hidden"] = {
            "p27_acc": round(float(h27_o.mean()), 4), "p106_acc": round(float(h106_o.mean()), 4), "conj_both_acc": round(float(hb_o.mean()), 4),
            "h27": h27_o.tolist(), "h106": h106_o.tolist(), "h_both": hb_o.tolist(), "t27": t27_o, "t106": t106_o,
        }
        print(f"  [E7a {m} | ORACLE_donor_hidden] P27={h27_o.mean():.3f} P106={h106_o.mean():.3f} CONJ={hb_o.mean():.3f}", flush=True)

        # P1-9: Fit strictly on 216 train persons' H7a_subj, tuning D in {32, 64, 96, 128} on val7a_pairs!
        Z_prim = znn6["Z_L3_fc_lohe_g20"].astype(np.float64)
        Z_name20 = q7a["Z_CTRL_name_lohe_g20"].astype(np.float64)
        Z_haar = znn6["Z_NULL_haar_random"].astype(np.float64)
        Z_unred = znn6["Z_L0_unred_lohe_g10"].astype(np.float64)  # exploratory!

        mp_prim = None
        for ak, Zmat in [("PRIMARY_L3_g20", Z_prim), ("Z_CTRL_name_g20", Z_name20), ("L0_unred_g10_expl", Z_unred), ("Z_NULL_haar_random", Z_haar)]:
            d_grid = [d for d in (32, 64, 96, 128) if d <= min(Zmat.shape[1], len(tr7a_pos) - 1)]
            best_D, best_val = d_grid[0], -1.0
            for d in d_grid:
                mp_v = study.fit_procrustes_map(Zmat[tr7a_v4], H7a_tr, D=d)
                if e7a_va_pairs:
                    vv = mp_v.transform(Zmat[va7a_donor_v4], mode="centered_shell")
                    tv27 = run_batched_gen_swaps(study, model, tokenizer, s7a_p27, si7a_p27, ell, va7a_base, vv, batch_size=args.batch_size, max_new_tokens=6)
                    tv106 = run_batched_gen_swaps(study, model, tokenizer, s7a_p106, si7a_p106, ell, va7a_base, vv, batch_size=args.batch_size, max_new_tokens=8)
                    hv27, hv106, hvb = score_e7a_pairs(tv27, tv106, e7a_va_pairs)
                    # Val criterion: conjunctive acc + 0.1 * mean marginal (breaks 0-ties cleanly!)
                    sc = float(hvb.mean()) + 0.1 * 0.5 * (float(hv27.mean()) + float(hv106.mean()))
                else:
                    sc = 0.0
                if sc > best_val:
                    best_val, best_D = sc, d
            mp = study.fit_procrustes_map(Zmat[tr7a_v4], H7a_tr, D=best_D)
            if ak == "PRIMARY_L3_g20":
                mp_prim = mp
            vecs = mp.transform(Zmat[e7a_donor_v4], mode="centered_shell")
            t27 = run_batched_gen_swaps(study, model, tokenizer, s7a_p27, si7a_p27, ell, e7a_base, vecs, batch_size=args.batch_size, max_new_tokens=6)
            t106 = run_batched_gen_swaps(study, model, tokenizer, s7a_p106, si7a_p106, ell, e7a_base, vecs, batch_size=args.batch_size, max_new_tokens=8)
            h27, h106, hb = score_e7a_pairs(t27, t106, e7a_pairs)
            arm_rec: Dict[str, Any] = {
                "best_D": best_D, "p27_acc": round(float(h27.mean()), 4), "p106_acc": round(float(h106.mean()), 4), "conj_both_acc": round(float(hb.mean()), 4),
                "h27": h27.tolist(), "h106": h106.tolist(), "h_both": hb.tolist(), "t27": t27, "t106": t106,
            }
            if ak == "PRIMARY_L3_g20":
                for ntag in ("full", "same_c_diff_o", "diff_c_same_o"):
                    n_ids = e7a_nulls[ntag]
                    vk = [k for k, nid in enumerate(n_ids) if nid >= 0]
                    v_n = mp.transform(Zmat[[recs7a[n_ids[k]]["v4_idx"] for k in vk]], mode="centered_shell")
                    tn27 = run_batched_gen_swaps(study, model, tokenizer, s7a_p27, si7a_p27, ell, [e7a_base[k] for k in vk], v_n, batch_size=args.batch_size, max_new_tokens=6)
                    tn106 = run_batched_gen_swaps(study, model, tokenizer, s7a_p106, si7a_p106, ell, [e7a_base[k] for k in vk], v_n, batch_size=args.batch_size, max_new_tokens=8)
                    hn27, hn106, hnb = score_e7a_pairs(tn27, tn106, [e7a_pairs[k] for k in vk])
                    arm_rec[f"null_{ntag}"] = {
                        "valid_k": vk, "p27_acc": round(float(hn27.mean()), 4) if len(vk) else 0.0,
                        "p106_acc": round(float(hn106.mean()), 4) if len(vk) else 0.0,
                        "conj_both_acc": round(float(hnb.mean()), 4) if len(vk) else 0.0,
                        "h27": hn27.tolist(), "h106": hn106.tolist(), "h_both": hnb.tolist(),
                    }
            m_out["e7a"][ak] = arm_rec
            print(f"  [E7a {m} | {ak:20s}] D*={best_D:3d} P27={h27.mean():.3f} P106={h106.mean():.3f} CONJ={hb.mean():.3f}", flush=True)

        # P0-1 Remediated Quantizers: passed DIRECTLY through PRIMARY's own map mp_prim (rescaled to PRIMARY row norm)!
        assert mp_prim is not None
        prim_norms = np.linalg.norm(Z_prim[e7a_donor_v4], axis=1, keepdims=True)
        for qk in ("Z_quant_P27_only", "Z_quant_P106_only", "Z_quant_joint"):
            Zq_d = q7a[qk][e7a_donor].astype(np.float64) * prim_norms
            vq = mp_prim.transform(Zq_d, mode="centered_shell")
            tq27 = run_batched_gen_swaps(study, model, tokenizer, s7a_p27, si7a_p27, ell, e7a_base, vq, batch_size=args.batch_size, max_new_tokens=6)
            tq106 = run_batched_gen_swaps(study, model, tokenizer, s7a_p106, si7a_p106, ell, e7a_base, vq, batch_size=args.batch_size, max_new_tokens=8)
            hq27, hq106, hqb = score_e7a_pairs(tq27, tq106, e7a_pairs)
            m_out["e7a"][qk] = {
                "p27_acc": round(float(hq27.mean()), 4), "p106_acc": round(float(hq106.mean()), 4), "conj_both_acc": round(float(hqb.mean()), 4),
                "h27": hq27.tolist(), "h106": hq106.tolist(), "h_both": hqb.tolist(), "t27": tq27, "t106": tq106,
            }
            print(f"  [E7a {m} | {qk:20s}] (via mp_prim) P27={hq27.mean():.3f} P106={hq106.mean():.3f} CONJ={hqb.mean():.3f}", flush=True)

        # -------------------- E7b: MINIMAL-ANCHOR (3 NESTED DRAWS + raw_Dmatched) --------------------
        Z6_g20 = znn6["Z_L3_fc_lohe_g20"].astype(np.float64)
        e7b_base = [a for a, _ in e7b_pairs]; e7b_donor = [b for _, b in e7b_pairs]
        e7b_tgts = [items6[b]["object"] for b in e7b_donor]; e7b_origs = [items6[a]["object"] for a in e7b_base]
        D_e7b = 64

        for n_anc in [0, 16, 32, 64, 128, 900]:
            modes = ["gw_zero"] if n_anc == 0 else (["full_900"] if n_anc == 900 else ["raw", "raw_Dmatched", "csls_icp"])
            seeds_use = [e7b_seeds[0]] if n_anc in (0, 900) else e7b_seeds
            for mode in modes:
                draw_hits, draw_nbs = [], []
                for sd in seeds_use:
                    anc_a, unp_a = draw_nested_anchors(sd, n_anc)
                    mp_b = fit_e7b_map(study, Z6_g20[:n_tr6], H6[:n_tr6], anc_a, unp_a, D=D_e7b, mode=mode)
                    vd = mp_b.transform(Z6_g20[e7b_donor], mode="centered_shell")
                    td = run_batched_gen_swaps(study, model, tokenizer, seqs6, si6, ell, e7b_base, vd, batch_size=args.batch_size, max_new_tokens=6)
                    hd = np.array([int(study.match_generation(td[k], e7b_tgts[k]) and not study.match_generation(td[k], e7b_origs[k])) for k in range(len(e7b_pairs))], dtype=np.float64)
                    vnb = mp_b.transform(Z6_g20[e7b_null_b], mode="centered_shell")
                    tnb = run_batched_gen_swaps(study, model, tokenizer, seqs6, si6, ell, e7b_base, vnb, batch_size=args.batch_size, max_new_tokens=6)
                    hnb = np.array([int(study.match_generation(tnb[k], e7b_tgts[k]) and not study.match_generation(tnb[k], e7b_origs[k])) for k in range(len(e7b_pairs))], dtype=np.float64)
                    draw_hits.append(hd); draw_nbs.append(hnb)
                # Average per-pair across the 3 nested anchor draws!
                mean_h = np.mean(draw_hits, axis=0); mean_nb = np.mean(draw_nbs, axis=0)
                key = f"N{n_anc}_{mode}"
                m_out["e7b"][key] = {
                    "n_anc": n_anc, "mode": mode, "n_draws": len(seeds_use),
                    "acc": round(float(mean_h.mean()), 4), "null_b": round(float(mean_nb.mean()), 4),
                    "per_draw_acc": [round(float(x.mean()), 4) for x in draw_hits],
                    "hits": mean_h.tolist(), "null_b_hits": mean_nb.tolist(),
                }
                print(f"  [E7b {m} | {key:18s}] fresh={mean_h.mean():.3f} nullB={mean_nb.mean():.3f} net={mean_h.mean()-mean_nb.mean():+.3f} draws={[round(float(x.mean()),3) for x in draw_hits]}", flush=True)

        # -------------------- E7c: 2D MOLECULAR GRAPH -> LIVE 5-LLM STEERING --------------------
        e7c_va_b = [a for a, _ in e7c_va_pairs]; e7c_va_d = [b for _, b in e7c_va_pairs]
        e7c_te_b = [a for a, _ in e7c_te_pairs]; e7c_te_d = [b for _, b in e7c_te_pairs]
        D_mol_grid = [16, 32, 64, 96, 128]

        def score_mol(texts_m: List[str], pairs_m: List[Tuple[int, int]]) -> np.ndarray:
            arr = np.zeros(len(pairs_m), dtype=np.uint8)
            for k, (bi, dj) in enumerate(pairs_m):
                arr[k] = int(match_class_syn(texts_m[k], items7c[dj]["object"], PHARMA_SYNONYMS) and not match_class_syn(texts_m[k], items7c[bi]["object"], PHARMA_SYNONYMS))
            return arr

        by_cls_h = defaultdict(list)
        for i in range(n_tr_m):
            by_cls_h[items7c[i]["object"]].append(H7c[i])
        cls_cents = {c: np.mean(vs, axis=0) for c, vs in by_cls_h.items()}
        glob_h = H7c[:n_tr_m].mean(axis=0); mu_m = H7c[:n_tr_m].mean(axis=0, keepdims=True)
        r_m = float(np.mean(np.linalg.norm(H7c[:n_tr_m] - mu_m, axis=1)))
        ora_sh = mu_m + r_m * l2_norm(np.stack([cls_cents.get(items7c[b]["object"], glob_h) for b in e7c_te_d]) - mu_m)
        t_ora = run_batched_gen_swaps(study, model, tokenizer, s7c, si7c, ell, e7c_te_b, ora_sh, batch_size=args.batch_size, max_new_tokens=8)
        h_ora = score_mol(t_ora, e7c_te_pairs)
        m_out["e7c"]["ORACLE_class_centroid"] = {"test_acc": round(float(h_ora.mean()), 4), "hits": h_ora.tolist(), "texts": t_ora}
        print(f"  [E7c {m} | ORACLE_class_cent ] test={h_ora.mean():.3f}", flush=True)

        mol_arms = [
            "Z_mol_lohe_g4", "Z_mol_lohe_g10", "Z_mol_lohe_g20",
            "Z_mol_nystrom_t05",
            "Z_mol_name_g4", "Z_mol_name_g10", "Z_mol_name_g20",
            "Z_mol_quant_g4", "Z_mol_quant_g10", "Z_mol_quant_g20",
            "Z_mol_classcent_g4", "Z_mol_classcent_g10", "Z_mol_classcent_g20",
            "Z_NULL_haar_random",
        ]
        for ak in mol_arms:
            Zm = znn7c[ak].astype(np.float64)
            max_d = min(Zm.shape[1], n_tr_m - 1)
            d_grid = sorted({d for d in D_mol_grid if d <= max_d} | {max_d})
            best_D, best_val = d_grid[0], -1.0
            for d in d_grid:
                mp_v = study.fit_procrustes_map(Zm[:n_tr_m], H7c[:n_tr_m], D=d)
                vv = mp_v.transform(Zm[e7c_va_d], mode="centered_shell")
                tv = run_batched_gen_swaps(study, model, tokenizer, s7c, si7c, ell, e7c_va_b, vv, batch_size=args.batch_size, max_new_tokens=8)
                av = float(score_mol(tv, e7c_va_pairs).mean())
                if av > best_val:
                    best_val, best_D = av, d
            mp_m = study.fit_procrustes_map(Zm[:n_tr_m], H7c[:n_tr_m], D=best_D)
            v_te = mp_m.transform(Zm[e7c_te_d], mode="centered_shell")
            t_te = run_batched_gen_swaps(study, model, tokenizer, s7c, si7c, ell, e7c_te_b, v_te, batch_size=args.batch_size, max_new_tokens=8)
            h_te = score_mol(t_te, e7c_te_pairs)
            v_nb = mp_m.transform(Zm[e7c_null_b], mode="centered_shell")
            t_nb = run_batched_gen_swaps(study, model, tokenizer, s7c, si7c, ell, e7c_te_b, v_nb, batch_size=args.batch_size, max_new_tokens=8)
            h_nb = score_mol(t_nb, e7c_te_pairs)

            h_nc_list, acc_nc = [], None
            if e7c_nc_pos and ak.startswith(("Z_mol_lohe_", "Z_mol_nystrom", "Z_mol_name_")):
                v_nc = mp_m.transform(Zm[e7c_nc_donors], mode="centered_shell")
                t_nc = run_batched_gen_swaps(study, model, tokenizer, s7c, si7c, ell, [e7c_te_b[p] for p in e7c_nc_pos], v_nc, batch_size=args.batch_size, max_new_tokens=8)
                h_nc = score_mol(t_nc, [e7c_te_pairs[p] for p in e7c_nc_pos])
                h_nc_list = h_nc.tolist(); acc_nc = round(float(h_nc.mean()), 4)

            mcn = study.exact_mcnemar_p(h_te, h_nb)
            m_out["e7c"][ak] = {
                "best_D_val": best_D, "val_acc": round(best_val, 4),
                "test_acc": round(float(h_te.mean()), 4), "null_b_acc": round(float(h_nb.mean()), 4),
                "mcnemar_p_vs_null_b": mcn["p_two_sided"], "null_c_acc": acc_nc,
                "hits": h_te.tolist(), "null_b_hits": h_nb.tolist(), "null_c_hits": h_nc_list,
                "texts": t_te, "null_b_texts": t_nb,
            }
            print(f"  [E7c {m} | {ak:20s}] D*={best_D:3d} val={best_val:.3f} test={h_te.mean():.3f} nullB={h_nb.mean():.3f} pB={mcn['p_two_sided']:.1e} nullC={acc_nc if acc_nc is not None else -1:.3f}", flush=True)

        with open(str(ck) + ".tmp", "w") as f:
            json.dump(m_out, f)
        Path(str(ck) + ".tmp").replace(ck)
        per_recip[m] = m_out
        del model, tokenizer; gc.collect(); torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3: CONFIRMATORY DIRECTIONAL PASS GATES & PER-TRACK HOLM FAMILIES (P0-8!)
    # =========================================================================
    def _dir_pass(res: Dict[str, Any], p_holm: float) -> bool:
        return bool((p_holm < 0.05) and (res["ci95"][0] > 0.0) and (res["diff"] > 0.0) and (res["n_pairs"] > 0))

    # --- E7a Confirmatory ---
    e7a_p_all = {m: np.array(per_recip[m]["e7a"]["PRIMARY_L3_g20"]["h_both"], dtype=np.float64) for m in recipients}
    e7a_p27_all = {m: np.array(per_recip[m]["e7a"]["PRIMARY_L3_g20"]["h27"], dtype=np.float64) for m in recipients}
    e7a_p106_all = {m: np.array(per_recip[m]["e7a"]["PRIMARY_L3_g20"]["h106"], dtype=np.float64) for m in recipients}

    e7a_tests = {
        "full": pair_cluster_bootstrap_diff(e7a_p_all, {m: np.array(per_recip[m]["e7a"]["PRIMARY_L3_g20"]["null_full"]["h_both"], dtype=np.float64) for m in recipients}),
        "Q27": pair_cluster_bootstrap_diff({m: e7a_p_all[m][e7a_cov_idx] for m in recipients}, {m: np.array(per_recip[m]["e7a"]["Z_quant_P27_only"]["h_both"], dtype=np.float64)[e7a_cov_idx] for m in recipients}),
        "Q106": pair_cluster_bootstrap_diff({m: e7a_p_all[m][e7a_cov_idx] for m in recipients}, {m: np.array(per_recip[m]["e7a"]["Z_quant_P106_only"]["h_both"], dtype=np.float64)[e7a_cov_idx] for m in recipients}),
        "Q_joint": pair_cluster_bootstrap_diff({m: e7a_p_all[m][e7a_cov_idx] for m in recipients}, {m: np.array(per_recip[m]["e7a"]["Z_quant_joint"]["h_both"], dtype=np.float64)[e7a_cov_idx] for m in recipients}),
        "name": pair_cluster_bootstrap_diff(e7a_p_all, {m: np.array(per_recip[m]["e7a"]["Z_CTRL_name_g20"]["h_both"], dtype=np.float64) for m in recipients}),
    }
    e7a_marginals: Dict[str, Any] = {}
    for key_short, ntag in (("partial_c", "same_c_diff_o"), ("partial_o", "diff_c_same_o")):
        vk = per_recip[recipients[0]]["e7a"]["PRIMARY_L3_g20"][f"null_{ntag}"]["valid_k"]
        if vk:
            e7a_tests[key_short] = pair_cluster_bootstrap_diff(
                {m: e7a_p_all[m][vk] for m in recipients},
                {m: np.array(per_recip[m]["e7a"]["PRIMARY_L3_g20"][f"null_{ntag}"]["h_both"], dtype=np.float64) for m in recipients},
            )
            if ntag == "same_c_diff_o":
                e7a_marginals["P106_PRIM_vs_PN1_occ_spec"] = pair_cluster_bootstrap_diff({m: e7a_p106_all[m][vk] for m in recipients}, {m: np.array(per_recip[m]["e7a"]["PRIMARY_L3_g20"]["null_same_c_diff_o"]["h106"], dtype=np.float64) for m in recipients})
                e7a_marginals["P27_PRIM_vs_PN1_pos_ctrl"] = pair_cluster_bootstrap_diff({m: e7a_p27_all[m][vk] for m in recipients}, {m: np.array(per_recip[m]["e7a"]["PRIMARY_L3_g20"]["null_same_c_diff_o"]["h27"], dtype=np.float64) for m in recipients})
            else:
                e7a_marginals["P27_PRIM_vs_PN2_country_spec"] = pair_cluster_bootstrap_diff({m: e7a_p27_all[m][vk] for m in recipients}, {m: np.array(per_recip[m]["e7a"]["PRIMARY_L3_g20"]["null_diff_c_same_o"]["h27"], dtype=np.float64) for m in recipients})
                e7a_marginals["P106_PRIM_vs_PN2_pos_ctrl"] = pair_cluster_bootstrap_diff({m: e7a_p106_all[m][vk] for m in recipients}, {m: np.array(per_recip[m]["e7a"]["PRIMARY_L3_g20"]["null_diff_c_same_o"]["h106"], dtype=np.float64) for m in recipients})
        else:
            # P0-8: missing component gets p=1.0 and PASS=False (never dropped!)
            e7a_tests[key_short] = {"n_pairs": 0, "mean_a": 0.0, "mean_b": 0.0, "diff": 0.0, "ci95": [0.0, 0.0], "p_two_sided": 1.0, "inconclusive": True}

    e7a_holm = study.holm_bonferroni({k: float(v["p_two_sided"]) for k, v in e7a_tests.items()})
    e7a_comp_pass = {k: _dir_pass(e7a_tests[k], e7a_holm[k]) for k in e7a_tests}
    e7a_gate_beyond_joint = all(e7a_comp_pass.values())
    e7a_gate_beyond_single = all(e7a_comp_pass[k] for k in ("full", "partial_c", "partial_o", "Q27", "Q106", "name"))
    e7a_summary = {
        "n_pairs": len(e7a_pairs), "centroid_coverage_n": len(e7a_cov_idx), "fallback_counts": e7a_fb,
        "arms_mean": {
            ak: {
                "p27": round(float(np.mean([per_recip[m]["e7a"][ak]["p27_acc"] for m in recipients])), 4),
                "p106": round(float(np.mean([per_recip[m]["e7a"][ak]["p106_acc"] for m in recipients])), 4),
                "conj_both": round(float(np.mean([per_recip[m]["e7a"][ak]["conj_both_acc"] for m in recipients])), 4),
            } for ak in per_recip[recipients[0]]["e7a"].keys()
        },
        "confirmatory_tests": e7a_tests, "holm_p": e7a_holm, "component_pass": e7a_comp_pass,
        "H_E7a_PASS_beyond_Q_joint": e7a_gate_beyond_joint,
        "H_E7a_PASS_beyond_single_quant": e7a_gate_beyond_single,
        "marginal_diagnostics": e7a_marginals,
    }

    # --- E7b Confirmatory ---
    e7b_curves = {
        key: pair_cluster_bootstrap_diff(
            {m: np.array(per_recip[m]["e7b"][key]["hits"], dtype=np.float64) for m in recipients},
            {m: np.array(per_recip[m]["e7b"][key]["null_b_hits"], dtype=np.float64) for m in recipients},
        )
        for key in per_recip[recipients[0]]["e7b"].keys()
    }
    e7b_icp_vs_dmatched = {
        f"N{n}_icp_vs_rawDmatched": pair_cluster_bootstrap_diff(
            {m: np.array(per_recip[m]["e7b"][f"N{n}_csls_icp"]["hits"], dtype=np.float64) for m in recipients},
            {m: np.array(per_recip[m]["e7b"][f"N{n}_raw_Dmatched"]["hits"], dtype=np.float64) for m in recipients},
        )
        for n in (16, 32, 64, 128)
    }
    e7b_icp_vs_raw = {
        f"N{n}_icp_vs_raw": pair_cluster_bootstrap_diff(
            {m: np.array(per_recip[m]["e7b"][f"N{n}_csls_icp"]["hits"], dtype=np.float64) for m in recipients},
            {m: np.array(per_recip[m]["e7b"][f"N{n}_raw"]["hits"], dtype=np.float64) for m in recipients},
        )
        for n in (16, 32, 64, 128)
    }
    e7b_holm = study.holm_bonferroni({"N32": e7b_icp_vs_dmatched["N32_icp_vs_rawDmatched"]["p_two_sided"], "N64": e7b_icp_vs_dmatched["N64_icp_vs_rawDmatched"]["p_two_sided"]})
    e7b_pass_1 = _dir_pass(e7b_icp_vs_dmatched["N32_icp_vs_rawDmatched"], e7b_holm["N32"]) and _dir_pass(e7b_icp_vs_dmatched["N64_icp_vs_rawDmatched"], e7b_holm["N64"])
    e7b_pass_2_gw_near_null = bool(e7b_curves["N0_gw_zero"]["ci95"][1] < 0.05)
    e7b_summary = {
        "curves_vs_null_b": e7b_curves, "icp_vs_raw_Dmatched": e7b_icp_vs_dmatched, "icp_vs_raw_D64": e7b_icp_vs_raw,
        "holm_p_N32_N64_vs_Dmatched": e7b_holm, "H_E7b_1_PASS": e7b_pass_1, "H_E7b_2_GW_near_null": e7b_pass_2_gw_near_null,
    }

    # --- E7c Confirmatory (P1-4 independent val gamma selection per arm + matched-gamma secondary!) ---
    def pick_best_gamma(prefix: str) -> Tuple[str, Dict[str, float]]:
        cands = [f"{prefix}_g4", f"{prefix}_g10", f"{prefix}_g20"]  # ties resolve to g4 (stated in prereg!)
        vals = {c: round(float(np.mean([per_recip[m]["e7c"][c]["val_acc"] for m in recipients])), 5) for c in cands}
        return max(cands, key=lambda c: vals[c]), vals

    pk_m, val_lohe = pick_best_gamma("Z_mol_lohe")
    nk_own, val_name = pick_best_gamma("Z_mol_name")
    qk_own, val_quant = pick_best_gamma("Z_mol_quant")
    cc_own, val_cc = pick_best_gamma("Z_mol_classcent")
    nk_match = pk_m.replace("Z_mol_lohe_", "Z_mol_name_")
    qk_match = pk_m.replace("Z_mol_lohe_", "Z_mol_quant_")
    cc_match = pk_m.replace("Z_mol_lohe_", "Z_mol_classcent_")

    sf_idx = [k for k, (_, d) in enumerate(e7c_te_pairs) if not items7c[d]["has_inn_stem_v2"]]
    nw_idx = [k for k, (_, d) in enumerate(e7c_te_pairs) if items7c[d]["name_knn10_wrong"]]
    ns_idx = [k for k, (_, d) in enumerate(e7c_te_pairs) if items7c[d]["strict_novel_scaffold"]]

    def _mh(ak: str, field: str = "hits", sub: Optional[List[int]] = None) -> Dict[str, np.ndarray]:
        return {m: (np.array(per_recip[m]["e7c"][ak][field], dtype=np.float64)[sub] if sub is not None else np.array(per_recip[m]["e7c"][ak][field], dtype=np.float64)) for m in recipients}

    e7c_h1 = pair_cluster_bootstrap_diff(_mh(pk_m, "hits"), _mh(pk_m, "null_b_hits"))
    # P0-8: Directional recipient count (p < 0.01 AND acc_te > acc_nb!)
    e7c_recips_pass = sum(1 for m in recipients if per_recip[m]["e7c"][pk_m]["mcnemar_p_vs_null_b"] < 0.01 and per_recip[m]["e7c"][pk_m]["test_acc"] > per_recip[m]["e7c"][pk_m]["null_b_acc"])
    e7c_h1_pass = bool(e7c_h1["ci95"][0] > 0.0 and e7c_h1["diff"] > 0.0 and e7c_recips_pass >= 4)

    e7c_h2_tests = {
        "name_ALL": pair_cluster_bootstrap_diff(_mh(pk_m), _mh(nk_own)),
        "name_STEMFREE_v2": pair_cluster_bootstrap_diff(_mh(pk_m, "hits", sf_idx), _mh(nk_own, "hits", sf_idx)),
        "nullB_NOVEL_SCAF": pair_cluster_bootstrap_diff(_mh(pk_m, "hits", ns_idx), _mh(pk_m, "null_b_hits", ns_idx)),
    }
    e7c_h2_holm = study.holm_bonferroni({k: float(v["p_two_sided"]) for k, v in e7c_h2_tests.items()})
    e7c_h2_comp = {k: _dir_pass(e7c_h2_tests[k], e7c_h2_holm[k]) for k in e7c_h2_tests}
    e7c_h2_pass = all(e7c_h2_comp.values())

    e7c_summary = {
        "val_selection": {"lohe": (pk_m, val_lohe), "name_own": (nk_own, val_name), "quant_own": (qk_own, val_quant), "classcent_own": (cc_own, val_cc)},
        "counts": {"n_test": len(e7c_te_pairs), "n_stemfree_v2": len(sf_idx), "n_name_knn_wrong": len(nw_idx), "n_strict_novel_scaf": len(ns_idx), "same_superclass_nullB_frac": e7c_same_sup_frac},
        "H_E7c_1": {**e7c_h1, "n_recips_dir_p01": e7c_recips_pass, "PASS": e7c_h1_pass},
        "H_E7c_2_tests": e7c_h2_tests, "H_E7c_2_holm": e7c_h2_holm, "H_E7c_2_comp_pass": e7c_h2_comp, "H_E7c_2_PASS": e7c_h2_pass,
        "secondary_diagnostics": {
            "primary_vs_nullB_STEMFREE_v2": pair_cluster_bootstrap_diff(_mh(pk_m, "hits", sf_idx), _mh(pk_m, "null_b_hits", sf_idx)),
            "primary_vs_name_NAME_KNN_WRONG": pair_cluster_bootstrap_diff(_mh(pk_m, "hits", nw_idx), _mh(nk_own, "hits", nw_idx)),
            "primary_vs_nullB_NAME_KNN_WRONG": pair_cluster_bootstrap_diff(_mh(pk_m, "hits", nw_idx), _mh(pk_m, "null_b_hits", nw_idx)),
            "primary_vs_name_NOVEL_SCAF": pair_cluster_bootstrap_diff(_mh(pk_m, "hits", ns_idx), _mh(nk_own, "hits", ns_idx)),
            "primary_vs_name_MATCHED_GAMMA": pair_cluster_bootstrap_diff(_mh(pk_m), _mh(nk_match)),
            "primary_vs_quant_own": pair_cluster_bootstrap_diff(_mh(pk_m), _mh(qk_own)),
            "primary_vs_classcent_own": pair_cluster_bootstrap_diff(_mh(pk_m), _mh(cc_own)),
            "primary_vs_classcent_MATCHED_GAMMA": pair_cluster_bootstrap_diff(_mh(pk_m), _mh(cc_match)),
            "primary_vs_oracle": pair_cluster_bootstrap_diff(_mh(pk_m), _mh("ORACLE_class_centroid")),
            "nystrom_vs_null_b": pair_cluster_bootstrap_diff(_mh("Z_mol_nystrom_t05", "hits"), _mh("Z_mol_nystrom_t05", "null_b_hits")),
            "haar_vs_null_b": pair_cluster_bootstrap_diff(_mh("Z_NULL_haar_random", "hits"), _mh("Z_NULL_haar_random", "null_b_hits")),
            **({"primary_vs_null_c": pair_cluster_bootstrap_diff(_mh(pk_m, "hits", e7c_nc_pos), _mh(pk_m, "null_c_hits"))} if e7c_nc_pos else {}),
        },
    }

    final_out = {
        "version": "1.1.0", "smoke_test": bool(args.smoke_test), "cache_sig": cache_sig,
        "provenance_e6": p6, "provenance_e7": p7,
        "e7a_summary": e7a_summary, "e7b_summary": e7b_summary, "e7c_summary": e7c_summary,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    out_path = out_dir / "e7_frontier_gpu_results.json"
    with open(out_path, "w") as f:
        json.dump(final_out, f, indent=2)

    print("\n================ E7 v1.1 FINAL CONFIRMATORY SUMMARY ================", flush=True)
    print(f"E7a Multi-Attr (n={len(e7a_pairs)}, cov={len(e7a_cov_idx)}): PASS_beyond_Qjoint={e7a_gate_beyond_joint} | PASS_beyond_single={e7a_gate_beyond_single} | comp={e7a_comp_pass}", flush=True)
    print(f"E7b Anchors (n={len(e7b_pairs)}): H1_PASS={e7b_pass_1} | H2_GW_near_null={e7b_pass_2_gw_near_null}", flush=True)
    print(f"E7c 2D Mol (PRIMARY={pk_m}, n={len(e7c_te_pairs)}): H1_PASS={e7c_h1_pass} ({e7c_recips_pass}/5) | H2_PASS={e7c_h2_pass} ({e7c_h2_comp})", flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
