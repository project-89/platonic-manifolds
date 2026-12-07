"""
Pilot D — Live `E7c`-Style Causal Steering of `Qwen3-4B-4bit` (Apple Silicon MLX GPU)
Using a 100% Pure-Physics Zero-NN Coherence Capital EEG Manifold (`paired_eeg_lang.npz`).

Exact `E7c` / Paper 2 §4 Recipe Adapted to 32-Channel Human Reading EEG:
  1. Take all `203` high-count content words (>= 15 EEG trials each, ZERO stopwords!).
  2. Strict 5-fold word-disjoint CV (zero word overlap between train and held-out test words!).
  3. Inside each fold:
     - Build the unsupervised Zero-NN Coherence Capital EEG Manifold `Z_EEG` strictly on train
       words (`solve_coherence_capital_lohe`), and insert unseen held-out test words with exact
       0.0 drift (`insert_online_coherence_capital`).
     - Fit ONE closed-form centered-shell PCA + Orthogonal Procrustes rotation `R in O(d*)`
       (zero gradient descent, zero neural adapter!) mapping `Z_EEG_train -> H_LLM_train`
       at mid-layer `L = 12` (`subject_last_token` of `{word}`!).
     - Also run the strict lexical-residualized arm (`RESID [word_length, log_freq, pos]`)!
  4. Live Causal Steering into `Qwen3-4B-4bit`:
     For every unseen held-out word `donor` paired with a different-topic `base` word:
       Prompt: `"The word {base} is closely associated with"`
       Patch `subject_last_token` of `{base}` at layer `L = 12` with the shell-norm-matched
       rotated vector and run layers `12..35` live on MLX GPU!
     Arms compared on the EXACT same 203 unseen test pairs:
       - `SHAM_ZERO` (unsteered base word)
       - `ORACLE_DONOR_HIDDEN` (positive control: real LLM hidden state of donor word)
       - `ZERO_NN_EEG` (Zero-NN Coherence Capital EEG -> closed-form Procrustes R -> LLM!)
       - `ZERO_NN_EEG_RESID` (same, after train-only linear residualization of [len, freq, pos]!)
       - `SHUFFLED_EEG_NULL` (real rotated EEG vector from a wrong held-out donor — strictest
          on-manifold negative control!)
       - `NORM_MATCHED_RANDOM` (isotropic Gaussian vector matched to exact shell norm!)
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import mlx.core as mx
import mlx_lm
import numpy as np
from scipy import stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import (  # noqa: E402
    EPS,
    PurePhysics50KAtlas,
    ZeroNNCoherenceCapitalEEGManifold,
)
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS, k_means_spherical  # noqa: E402
from zero_nn.procrustes import fit_rigid_procrustes  # noqa: E402

from eeg_zero_nn_physics import WF_PAIRED  # noqa: E402
OUT_JSON = _THIS_DIR / "results_pilot_d_live_eeg_steering.json"

PREFIX_STR = "The word "
SUFFIX_STR = " is closely associated with"


def get_lm_head_logits(model, h: mx.array) -> mx.array:
    h_n = model.model.norm(h)
    if getattr(model.args, "tie_word_embeddings", False):
        return model.model.embed_tokens.as_linear(h_n)
    return model.lm_head(h_n)


def extract_mid_layer_hidden(model, tok, word: str, layer_idx: int) -> Tuple[np.ndarray, int, List[int]]:
    """
    Runs layers 0..layer_idx-1 on `PREFIX_STR + word + SUFFIX_STR` and extracts the hidden
    vector at the exact `subject_last_token` of `{word}`!
    """
    pref_ids = tok.encode(PREFIX_STR, add_special_tokens=True)
    pref_word_ids = tok.encode(PREFIX_STR + word, add_special_tokens=True)
    full_ids = tok.encode(PREFIX_STR + word + SUFFIX_STR, add_special_tokens=True)
    subj_idx = len(pref_word_ids) - 1
    assert 0 <= subj_idx < len(full_ids), f"Bad subj_idx for {word}"
    assert full_ids[: len(pref_word_ids)] == pref_word_ids, f"BPE merge mismatch for {word}"

    x = mx.array([full_ids])
    h = model.model.embed_tokens(x)
    mask = mlx_lm.models.base.create_attention_mask(h, None)
    for i in range(layer_idx):
        h = model.model.layers[i](h, mask, None)
    vec = np.asarray(h[0, subj_idx].astype(mx.float32)).astype(np.float64)
    return vec, subj_idx, full_ids


def run_steered_forward(
    model,
    full_ids: List[int],
    subj_idx: int,
    layer_idx: int,
    patch_vec: np.ndarray | None,
) -> np.ndarray:
    """
    Runs full forward pass on `full_ids`, optionally patching hidden state `h[0, subj_idx]`
    immediately BEFORE layer `layer_idx`, and returns final next-token log-probabilities (V,).
    """
    x = mx.array([full_ids])
    h = model.model.embed_tokens(x)
    mask = mlx_lm.models.base.create_attention_mask(h, None)
    for i in range(layer_idx):
        h = model.model.layers[i](h, mask, None)
    if patch_vec is not None:
        pv = mx.array(patch_vec.astype(np.float32)).astype(h.dtype)
        # Replace exact subject_last_token slice cleanly
        parts = []
        if subj_idx > 0:
            parts.append(h[:, :subj_idx, :])
        parts.append(pv.reshape(1, 1, -1))
        if subj_idx + 1 < h.shape[1]:
            parts.append(h[:, subj_idx + 1 :, :])
        h = mx.concatenate(parts, axis=1)
    for i in range(layer_idx, len(model.model.layers)):
        h = model.model.layers[i](h, mask, None)
    logits = get_lm_head_logits(model, h)[0, -1].astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return np.asarray(logp, dtype=np.float64)


def generate_steered_completion(
    model,
    tok,
    full_ids: List[int],
    subj_idx: int,
    layer_idx: int,
    patch_vec: np.ndarray | None,
    max_tokens: int = 8,
) -> str:
    """Greedy generation (8 tokens) with the exact mid-layer patch applied at subj_idx!"""
    cur_ids = list(full_ids)
    gen_ids: List[int] = []
    for _ in range(max_tokens):
        logp = run_steered_forward(model, cur_ids, subj_idx, layer_idx, patch_vec)
        nxt = int(np.argmax(logp))
        gen_ids.append(nxt)
        cur_ids.append(nxt)
    return tok.decode(gen_ids).replace("\n", " ").strip()


def shell_project_back(
    Z_hat_proj: np.ndarray,
    chart,
    mean_shell_norm: float,
) -> np.ndarray:
    """
    Exact `E7c` centered-shell lift back into LLM hidden space R^{D_llm}:
      h_hat = h_mu + r_proj * normalize(Z_hat_proj @ Ph.T)
    so every patched vector sits on the exact same hypersphere shell as real LLM activations!
    """
    delta = Z_hat_proj @ chart.Ph.T
    delta_n = delta / (np.linalg.norm(delta, axis=1, keepdims=True) + EPS)
    return chart.h_mu[None, :] + mean_shell_norm * delta_n


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT D] Live E7c-Style 32-Ch Zero-NN EEG -> Qwen3-4B-4bit Causal Steering ===")
    atlas = PurePhysics50KAtlas()
    d = np.load(WF_PAIRED, allow_pickle=True)
    X_eeg_all = np.asarray(d["X_eeg"], dtype=np.float64)
    texts = [str(t).strip().lower() for t in d["texts"]]

    # Collect high-count CONTENT words (>= 15 trials, zero stopwords, present in CC_dirJW_50K)
    word_to_idx: Dict[str, List[int]] = defaultdict(list)
    for i, w in enumerate(texts):
        word_to_idx[w].append(i)

    words: List[str] = []
    X_list, Zcc_list, nuis_list = [], [], []
    for w, idxs in sorted(word_to_idx.items()):
        if len(idxs) < 15 or w in CLOSED_CLASS_STOPWORDS or len(w) < 3:
            continue
        vc = atlas.embed_word(w)
        if vc is None:
            continue
        words.append(w)
        X_list.append(np.mean(X_eeg_all[idxs], axis=0))
        Zcc_list.append(vc)
        nuis_list.append([float(len(w)), float(np.log1p(len(idxs))), float(np.mean(idxs)) / len(texts)])

    N_w = len(words)
    X_w = np.stack(X_list, axis=0)      # (203, 64)
    Z_cc = np.stack(Zcc_list, axis=0)   # (203, 256)
    Nuis = np.stack(nuis_list, axis=0)  # (203, 3)
    print(f"  Cohort: N={N_w} content words (>= 15 EEG trials each, zero stopwords)")

    # Unsupervised K=8 semantic clusters on pure-physics `CC_dirJW_50K` (zero LLM labels!)
    K_cls = 8
    cls_labels, _ = k_means_spherical(Z_cc, k=K_cls, n_iters=30, seed=42)

    # Load Qwen3-4B-4bit once on Apple Silicon MLX GPU
    model, tok = mlx_lm.load("mlx-community/Qwen3-4B-4bit")
    layer_idx = 12  # Early-middle semantic layer (12 / 36)
    print(f"  Extracting Qwen3-4B-4bit layer-{layer_idx} activations at subject_last_token for {N_w} words...")

    H_llm = np.zeros((N_w, model.args.hidden_size), dtype=np.float64)
    subj_indices: List[int] = []
    full_ids_list: List[List[int]] = []
    word_first_tok_id: List[int] = []
    for i, w in enumerate(words):
        hv, si, fids = extract_mid_layer_hidden(model, tok, w, layer_idx)
        H_llm[i] = hv
        subj_indices.append(si)
        full_ids_list.append(fids)
        # First token of " " + w in Qwen3 vocab (for scoring direct & neighbor next-token logp!)
        t_ids = tok.encode(" " + w, add_special_tokens=False)
        word_first_tok_id.append(int(t_ids[0]))

    # Precompute pure-physics `CC_dirJW_50K` top-10 semantic neighbors for every word (for neighbor log-odds!)
    S_cc = Z_cc @ Z_cc.T
    np.fill_diagonal(S_cc, -1e9)
    cc_top10_neighbors = [np.argsort(-S_cc[i])[:10].tolist() for i in range(N_w)]
    # Also per-cluster canonical token sets (unique Qwen3 first tokens of words in each cluster)
    cls_tok_sets = [
        sorted(set(word_first_tok_id[j] for j in range(N_w) if cls_labels[j] == c))
        for c in range(K_cls)
    ]

    # Precompute strictly word-disjoint 5-fold out-of-fold Procrustes-rotated EEG -> LLM vectors!
    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(N_w), 5)

    H_hat_eeg = np.zeros_like(H_llm)
    H_hat_eeg_resid = np.zeros_like(H_llm)
    H_hat_oracle_full = np.zeros_like(H_llm)
    H_hat_oracle_pca20 = np.zeros_like(H_llm)
    H_hat_random = np.zeros_like(H_llm)

    offline_eeg_llm_cos, offline_resid_llm_cos = [], []

    for fi in range(5):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])

        # (A) Raw Zero-NN Coherence Capital EEG Manifold -> Qwen3-4B Procrustes
        man = ZeroNNCoherenceCapitalEEGManifold(dim=32, p=0.5, max_kappa=6.0, n_steps=120, seed=42 + fi).fit(X_w[tr])
        Z_tr = man.Z_ref_
        Z_te, _ = man.transform(X_w[te], n_steps=80)

        d_proj = 20
        chart = fit_rigid_procrustes(Z_tr, H_llm[tr], d_proj=d_proj)
        # Centered shell radius from train LLM activations
        r_shell = float(np.mean(np.linalg.norm(H_llm[tr] - chart.h_mu[None, :], axis=1)))
        Z_te_p = chart.transform_source(Z_te)
        H_hat_eeg[te] = shell_project_back(Z_te_p, chart, r_shell)

        # Offline cosine diagnostic in PCA space
        Ht_p = chart.project_target(H_llm[te])
        z_n = Z_te_p / (np.linalg.norm(Z_te_p, axis=1, keepdims=True) + EPS)
        h_n = Ht_p / (np.linalg.norm(Ht_p, axis=1, keepdims=True) + EPS)
        offline_eeg_llm_cos.extend(np.sum(z_n * h_n, axis=1).tolist())

        # Oracle donor hidden states (both full 2560D and 20D PCA-shell ceilings!)
        H_hat_oracle_full[te] = H_llm[te]
        H_hat_oracle_pca20[te] = shell_project_back(Ht_p, chart, r_shell)

        # Norm-matched isotropic Gaussian random vector on the EXACT same shell
        g_rand = rng.standard_normal((len(te), d_proj))
        H_hat_random[te] = shell_project_back(g_rand, chart, r_shell)

        # (B) Strict Lexical-Residualized Arm (`RESID [word_length, log_freq, stream_pos]`)
        n_mu = Nuis[tr].mean(axis=0)
        n_sd = Nuis[tr].std(axis=0) + 1e-8
        N_tr = np.hstack([(Nuis[tr] - n_mu) / n_sd, np.ones((len(tr), 1))])
        N_te = np.hstack([(Nuis[te] - n_mu) / n_sd, np.ones((len(te), 1))])
        Bx, _, _, _ = np.linalg.lstsq(N_tr, X_w[tr], rcond=None)
        Bh, _, _, _ = np.linalg.lstsq(N_tr, H_llm[tr], rcond=None)
        X_tr_r = X_w[tr] - N_tr @ Bx
        X_te_r = X_w[te] - N_te @ Bx
        H_tr_r = H_llm[tr] - N_tr @ Bh
        H_te_r = H_llm[te] - N_te @ Bh

        man_r = ZeroNNCoherenceCapitalEEGManifold(dim=32, p=0.5, max_kappa=6.0, n_steps=120, seed=142 + fi).fit(X_tr_r)
        Z_tr_r = man_r.Z_ref_
        Z_te_r, _ = man_r.transform(X_te_r, n_steps=80)
        chart_r = fit_rigid_procrustes(Z_tr_r, H_tr_r, d_proj=d_proj)
        Z_te_rp = chart_r.transform_source(Z_te_r)
        # Re-add strictly global train mean `chart.h_mu` + rotated residual delta on exact shell radius
        H_hat_eeg_resid[te] = shell_project_back(Z_te_rp, chart_r, r_shell) - chart_r.h_mu[None, :] + chart.h_mu[None, :]

        Ht_rp = chart_r.project_target(H_te_r)
        zr_n = Z_te_rp / (np.linalg.norm(Z_te_rp, axis=1, keepdims=True) + EPS)
        hr_n = Ht_rp / (np.linalg.norm(Ht_rp, axis=1, keepdims=True) + EPS)
        offline_resid_llm_cos.extend(np.sum(zr_n * hr_n, axis=1).tolist())

    print(
        f"  Offline OOF EEG->Qwen3-4B cosine: RAW={np.mean(offline_eeg_llm_cos):+.4f} "
        f"| RESID[len,f,pos]={np.mean(offline_resid_llm_cos):+.4f}"
    )

    # Assign each donor word a deterministic different-cluster base word + a wrong-donor shuffled EEG word
    rng_pair = np.random.default_rng(2026)
    base_idx = np.zeros(N_w, dtype=int)
    shuf_donor_idx = np.zeros(N_w, dtype=int)
    for i in range(N_w):
        diff_cls = np.where(cls_labels != cls_labels[i])[0]
        base_idx[i] = int(rng_pair.choice(diff_cls))
        shuf_donor_idx[i] = int(rng_pair.choice(diff_cls))

    # Run LIVE causal steering across ALL 203 unseen held-out word pairs x 6 arms!
    print(f"  Running live Qwen3-4B-4bit causal steering across {N_w} unseen pairs x 6 arms on GPU...")
    arm_names = [
        "SHAM_ZERO",
        "ORACLE_FULL_2560D",
        "ORACLE_PCA20_SHELL",
        "ZERO_NN_EEG",
        "ZERO_NN_EEG_RESID",
        "SHUFFLED_EEG_NULL",
        "NORM_MATCHED_RANDOM",
    ]
    nbr_logp: Dict[str, List[float]] = {a: [] for a in arm_names}
    cls_logodds: Dict[str, List[float]] = {a: [] for a in arm_names}
    cls_correct: Dict[str, List[int]] = {a: [] for a in arm_names}
    donor_vs_base_margin: Dict[str, List[float]] = {a: [] for a in arm_names}

    t_steer = time.perf_counter()
    for i in range(N_w):
        bi = int(base_idx[i])
        si = int(shuf_donor_idx[i])
        fids = full_ids_list[bi]
        s_pos = subj_indices[bi]
        c_donor = int(cls_labels[i])
        c_base = int(cls_labels[bi])
        # Target tokens: donor's top-10 CC_dirJW_50K semantic neighbors (excluding base word itself)
        nbr_toks = sorted(set(word_first_tok_id[j] for j in cc_top10_neighbors[i] if j != bi))
        base_nbr_toks = sorted(set(word_first_tok_id[j] for j in cc_top10_neighbors[bi] if j != i))

        patches = {
            "SHAM_ZERO": None,
            "ORACLE_FULL_2560D": H_hat_oracle_full[i],
            "ORACLE_PCA20_SHELL": H_hat_oracle_pca20[i],
            "ZERO_NN_EEG": H_hat_eeg[i],
            "ZERO_NN_EEG_RESID": H_hat_eeg_resid[i],
            "SHUFFLED_EEG_NULL": H_hat_eeg[si],
            "NORM_MATCHED_RANDOM": H_hat_random[i],
        }
        for a in arm_names:
            lp = run_steered_forward(model, fids, s_pos, layer_idx, patches[a])
            # Metric 1: Mean log-prob on donor's pure-physics CC_dirJW_50K semantic neighborhood!
            d_score = float(np.mean(lp[nbr_toks]))
            b_score = float(np.mean(lp[base_nbr_toks]))
            nbr_logp[a].append(d_score)
            donor_vs_base_margin[a].append(d_score - b_score)

            # Metric 2: 8-cluster topic readout log-odds & top-1 cluster accuracy!
            c_scores = np.array([float(np.mean(lp[cls_tok_sets[c]])) for c in range(K_cls)])
            other_mean = float(np.mean([c_scores[c] for c in range(K_cls) if c != c_donor]))
            cls_logodds[a].append(float(c_scores[c_donor] - other_mean))
            cls_correct[a].append(int(int(np.argmax(c_scores)) == c_donor))

    steer_s = time.perf_counter() - t_steer
    print(f"  Completed {N_w * len(arm_names)} live Qwen3-4B-4bit GPU forward passes in {steer_s:.1f}s!")

    # Statistical summary + paired Wilcoxon contrasts vs SHUFFLED_EEG_NULL & NORM_MATCHED_RANDOM
    summary: Dict[str, Dict[str, float]] = {}
    for a in arm_names:
        summary[a] = {
            "mean_donor_nbr_logp": float(np.mean(nbr_logp[a])),
            "mean_donor_vs_base_margin": float(np.mean(donor_vs_base_margin[a])),
            "mean_8cls_logodds": float(np.mean(cls_logodds[a])),
            "acc_8cls": float(np.mean(cls_correct[a])),
        }
        print(
            f"  [{a:20s}] Nbr_logp={summary[a]['mean_donor_nbr_logp']:+.4f} | "
            f"Donor-Base={summary[a]['mean_donor_vs_base_margin']:+.4f} | "
            f"8-Cls_LO={summary[a]['mean_8cls_logodds']:+.4f} | 8-Cls_Acc={summary[a]['acc_8cls']:.1%}"
        )

    contrasts = {}
    for test_arm in ("ORACLE_FULL_2560D", "ORACLE_PCA20_SHELL", "ZERO_NN_EEG", "ZERO_NN_EEG_RESID"):
        for ctrl_arm in ("SHUFFLED_EEG_NULL", "NORM_MATCHED_RANDOM", "SHAM_ZERO"):
            d_nbr = np.array(nbr_logp[test_arm]) - np.array(nbr_logp[ctrl_arm])
            d_cls = np.array(cls_logodds[test_arm]) - np.array(cls_logodds[ctrl_arm])
            p_nbr = float(stats.wilcoxon(d_nbr, alternative="greater").pvalue)
            p_cls = float(stats.wilcoxon(d_cls, alternative="greater").pvalue)
            key = f"{test_arm}_vs_{ctrl_arm}"
            contrasts[key] = {
                "delta_nbr_logp": float(np.mean(d_nbr)),
                "win_rate_nbr": float(np.mean(d_nbr > 0)),
                "wilcoxon_p_nbr": p_nbr,
                "delta_8cls_logodds": float(np.mean(d_cls)),
                "win_rate_8cls": float(np.mean(d_cls > 0)),
                "wilcoxon_p_8cls": p_cls,
            }
            print(
                f"  CONTRAST {key:42s}: "
                f"Δnbr={np.mean(d_nbr):+.4f} (win={np.mean(d_nbr>0):.1%}, p={p_nbr:.4g}) | "
                f"Δ8cls={np.mean(d_cls):+.4f} (win={np.mean(d_cls>0):.1%}, p={p_cls:.4g})"
            )

    # Qualitative live completions on top 6 examples (showing SHAM vs ORACLE vs ZERO_NN_EEG vs SHUFFLED)
    d_eeg_vs_shuf = np.array(nbr_logp["ZERO_NN_EEG"]) - np.array(nbr_logp["SHUFFLED_EEG_NULL"])
    top_ex_idx = np.argsort(-d_eeg_vs_shuf)[:6].tolist()
    examples = []
    print("\n  --- [Live Qualitative Steered Completions from Qwen3-4B-4bit] ---")
    for idx in top_ex_idx:
        bi = int(base_idx[idx])
        si = int(shuf_donor_idx[idx])
        fids = full_ids_list[bi]
        s_pos = subj_indices[bi]
        ex = {
            "base_word": words[bi],
            "donor_eeg_word": words[idx],
            "delta_nbr_vs_shuf": float(d_eeg_vs_shuf[idx]),
            "SHAM": generate_steered_completion(model, tok, fids, s_pos, layer_idx, None, max_tokens=8),
            "ORACLE": generate_steered_completion(model, tok, fids, s_pos, layer_idx, H_hat_oracle_full[idx], max_tokens=8),
            "ORACLE_PCA20": generate_steered_completion(model, tok, fids, s_pos, layer_idx, H_hat_oracle_pca20[idx], max_tokens=8),
            "ZERO_NN_EEG": generate_steered_completion(model, tok, fids, s_pos, layer_idx, H_hat_eeg[idx], max_tokens=8),
            "ZERO_NN_EEG_RESID": generate_steered_completion(model, tok, fids, s_pos, layer_idx, H_hat_eeg_resid[idx], max_tokens=8),
            "SHUFFLED_EEG": generate_steered_completion(model, tok, fids, s_pos, layer_idx, H_hat_eeg[si], max_tokens=8),
        }
        examples.append(ex)
        print(
            f"  Base='{ex['base_word']}' + EEG('{ex['donor_eeg_word']}') [Δ={ex['delta_nbr_vs_shuf']:+.3f}]:\n"
            f"    SHAM             : {ex['SHAM']}\n"
            f"    ORACLE_FULL      : {ex['ORACLE']}\n"
            f"    ORACLE_PCA20     : {ex['ORACLE_PCA20']}\n"
            f"    ZERO_NN_EEG      : {ex['ZERO_NN_EEG']}\n"
            f"    ZERO_NN_EEG_RESID: {ex['ZERO_NN_EEG_RESID']}\n"
            f"    SHUFFLED_EEG     : {ex['SHUFFLED_EEG']}"
        )

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "mlx-community/Qwen3-4B-4bit",
        "layer_idx": layer_idx,
        "n_content_words": N_w,
        "offline_eeg_llm_cos": float(np.mean(offline_eeg_llm_cos)),
        "offline_resid_llm_cos": float(np.mean(offline_resid_llm_cos)),
        "summary": summary,
        "contrasts": contrasts,
        "qualitative_examples": examples,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot D completed in {out['elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
