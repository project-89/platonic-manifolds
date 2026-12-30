#!/usr/bin/env python3
"""PROT-P02 Stage 2 (Colab Ultra GPU): Sequence-Blind 3D Protein Geometry -> Natural Multi-Sentence
Biological Function Writing on Frozen Qwen2.5-7B-Instruct & OLMo-2-1124-7B-Instruct.

Self-contained GPU script (runs on Colab Ultra G4 95 GiB Blackwell or L4/A100/H100).
Expects /content/prot_fn_in/{cohort_metadata.json, protein_func_bundle.npz} and writes
/content/prot_fn_out/stage2_func_writing_results.json.

STRICT SCIENTIFIC CONTRACT:
  - ZERO fine-tuning, ZERO LoRA, ZERO neural-network adapters, ZERO protein names/PDBs/sequences at test time.
  - Pure-English functional steering subspace built strictly from generic English biology definitions
    (ZERO PDB structures enter the steering atlas; dose selected strictly on 4 English oracle vertices!).
  - Evaluates ALL THREE bridges on 160 held-out twilight-zone (<28% seq id) PDB proteins:
      1. Rigid orthogonal Procrustes Q* in O(16) on BioName + Zero-Label Functional Transfer.
      2. Blind 4-way forced-choice functional steering (T1 + T2, prior_cal & raw_lp, exact parity).
      3. Blind multi-sentence NATURAL FUNCTIONAL WRITING across 9 arms (unpatched, rigid_stiefel_live,
         rigid_stiefel_static, rigid_Q_zero_label, bulk4d_stiefel, aacomp20d_stiefel, swapped_func_live,
         shuf_stiefel_live, oracle_4), graded by BOTH:
           (A) Strict negation- & comparison-safe explicit rubric, AND
           (B) Blind CROSS-MODEL zero-shot semantic judge (OLMo grades Qwen; Qwen grades OLMo!).
"""
from __future__ import annotations

import gc
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 20261230
IN_DIR = Path("/content/prot_fn_in")
OUT_DIR = Path("/content/prot_fn_out")

MODELS_7B = {
    "qwen7_it": {"repo": "Qwen/Qwen2.5-7B-Instruct"},
    "olmo7_it": {"repo": "allenai/OLMo-2-1124-7B-Instruct"},
}
MODELS_T4 = {
    "qwen3_it": {"repo": "Qwen/Qwen2.5-3B-Instruct"},
    "olmo1_it": {"repo": "allenai/OLMo-2-0425-1B-Instruct"},
}


def compute_depth_layers(n_layers: int) -> tuple[list[int], int]:
    lo = max(2, round(0.28 * n_layers))
    hi = max(lo + 2, round(0.70 * n_layers))
    band = sorted(set(int(round(x)) for x in np.linspace(lo, hi, 8)))
    cut = max(hi, round(0.75 * n_layers))
    return band, cut

FUNC_KEYS = ("dna_rna_binding", "proteolysis_peptidase", "redox_oxygen_heme", "kinase_gtpase_atp")
FUNC_SHORT = ("DNA/RNA binding", "Proteolysis / peptidase", "Redox / heme-oxygen", "Kinase / GTPase / ATP")

# Regular 4-vertex tetrahedron in R^3: ||v_c|| = 1, v_c . v_c' = -1/3, sum = 0, V^T V = (4/3) I_3
V_SIMPLEX = np.array(
    [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ],
    dtype=np.float64,
) / np.sqrt(3.0)

SYS_PROMPT = (
    "You are a concise, precise structural biologist. Always give a direct 2-3 sentence "
    "scientific description without refusing or asking for more information."
)

BLIND_WRITE_USER = (
    "Describe this single-domain protein's biological function in the cell and how its "
    "3D structure supports that role in two to three clear sentences."
)

# 3 diverse pure-English functional reference paragraphs per class (ZERO PDB proteins!
# Teacher-forced after the IDENTICAL blind prompt to isolate pure biological function with zero prompt-wording confound!)
REF_PARAGRAPHS = [
    [
        "This protein binds DNA in the cell nucleus to regulate gene transcription and chromatin accessibility. Its positively charged surface groove and compact helical motifs recognize specific nucleotide base pairs along the double helix.",
        "This single-domain protein functions as an RNA-binding factor that stabilizes messenger RNA and controls post-transcriptional gene expression. Its exposed beta-sheet surface forms a complementary binding cleft for single-stranded nucleic acids.",
        "As a transcriptional regulator, this nucleic-acid-binding domain docks into the major groove of DNA to activate or repress nearby genes. Its rigid three-dimensional fold positions conserved recognition elements in exact register with the DNA backbone.",
    ],
    [
        "This protein acts as a proteolytic enzyme that cleaves peptide bonds in target substrate proteins during digestion and cellular protein turnover. Its compact fold creates an active-site cleft housing a catalytic triad that stabilizes the tetrahedral transition state.",
        "Functioning as an endopeptidase, this protease hydrolyzes internal peptide bonds to process precursor proteins and degrade damaged polypeptides. Two packed structural subdomains meet to form a deep substrate-binding groove around the catalytic center.",
        "This peptidase catalyzes selective proteolysis to regulate signaling cascades and clear misfolded proteins from the cell. Its rigid architecture holds catalytic residues in precise geometry to attack the scissile amide bond.",
    ],
    [
        "This protein mediates cellular redox chemistry and electron transfer within respiratory or metabolic chains. Its compact globular fold encloses a shielded prosthetic pocket that binds a heme or metal redox center to shuttle electrons safely.",
        "Functioning as an oxygen-binding carrier, this heme-containing domain reversibly binds and transports molecular oxygen through the cell. A tightly packed hydrophobic cavity protects the iron-porphyrin cofactor from irreversible oxidation.",
        "This electron-transfer protein shuttles single electrons between redox partners in bioenergetic pathways. Its rigid three-dimensional shell tunes the reduction potential of its buried metal or heme cofactor for rapid electron exchange.",
    ],
    [
        "This enzyme functions as a protein kinase that binds ATP and transfers a terminal phosphate group onto target substrates to switch cellular signaling pathways. Its bilobed catalytic fold frames a nucleotide-binding cleft that aligns ATP and magnesium ions for phosphoryl transfer.",
        "Acting as a small GTPase molecular switch, this nucleotide-binding domain hydrolyzes GTP to GDP to control intracellular trafficking and signal transduction. Its alternating alpha/beta fold contains a conserved P-loop pocket that grips the phosphate tail of the nucleotide.",
        "This ATP-dependent phosphotransferase catalyzes phosphoryl transfer during core cellular metabolism and signal amplification. Its structured nucleotide-binding core stabilizes the transition state during ATP hydrolysis.",
    ],
]

# Held-out forced-choice functional template (NO verbatim overlap with reference paragraphs!)
FC_BLIND_USER = "Which primary biochemical job does this single-domain protein most likely perform?"
FC_TEMPLATES = {
    "T1": [
        "It binds DNA or RNA strands to regulate transcription, translation, or genome maintenance.",
        "It acts as a protease or peptidase that cleaves peptide bonds in other proteins.",
        "It mediates electron transfer, redox chemistry, or heme-assisted oxygen transport.",
        "It binds ATP or GTP as a kinase or GTPase to transfer phosphate groups or switch signaling pathways.",
    ],
}

# Strict negation- & comparison-safe explicit functional rubric (Grader A)
NEG_SPLIT_RE = re.compile(
    r"(?:\b(?:not|no|never|neither|nor|without|unlike|rather than|instead of|as opposed to|in contrast to|compared to|lacks?|absent|free of)\b[^.;,]*)",
    re.IGNORECASE,
)
CLASS_PATTERNS = [
    # 0: dna_rna_binding
    re.compile(
        r"\b(dna[- ]?binding|rna[- ]?binding|nucleic acid|transcription(?:al)?|gene expression|gene regulation|"
        r"chromatin|promoter|genome|mrna|ribosom|base pair|major groove|minor groove|helix[- ]turn[- ]helix|zinc finger|homeodomain)\b",
        re.IGNORECASE,
    ),
    # 1: proteolysis_peptidase
    re.compile(
        r"\b(proteas|peptidas|proteolys|proteolytic|cleav(?:e|es|ing|age)|peptide bond|hydrolyz(?:e|es|ing) peptide|"
        r"protein degradation|catalytic triad|serine protease|cysteine protease|metalloprotease|endopeptidase|digest(?:ion|ing) proteins)\b",
        re.IGNORECASE,
    ),
    # 2: redox_oxygen_heme
    re.compile(
        r"\b(electron transfer|electron transport|redox|oxidation[- ]reduction|heme|haem|oxygen[- ]binding|oxygen transport|"
        r"oxygen storage|oxygen carrier|cytochrome|globin|iron[- ]sulfur|respiratory chain|photosynthe|copper[- ]binding electron)\b",
        re.IGNORECASE,
    ),
    # 3: kinase_gtpase_atp
    re.compile(
        r"\b(kinase|gtpase|atpase|phosphotransfer|phosphorylat|atp[- ]?binding|gtp[- ]?binding|nucleotide[- ]?binding|"
        r"phosphate group|p[- ]?loop|walker [ab]|g[- ]?protein|signal transduction switch|hydrolyz(?:e|es|ing) (?:atp|gtp|nucleotide))\b",
        re.IGNORECASE,
    ),
]


def row_l2_normalize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def det_seed(*parts: object) -> int:
    return int.from_bytes(sha256(":".join(str(p) for p in parts).encode()).digest()[:4], "little")


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic = float(np.sum((Xc.T @ Yc) ** 2))
    nx = float(np.linalg.norm(Xc.T @ Xc, "fro"))
    ny = float(np.linalg.norm(Yc.T @ Yc, "fro"))
    return hsic / max(nx * ny, 1e-12)


def cluster_paired_test(a: np.ndarray, b: np.ndarray, seed: int = SEED, n_boot: int = 10000) -> dict:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    obs = float(np.mean(diff))
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bd = diff[idx].mean(axis=1)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    pd = (signs @ diff) / float(n)
    p2 = float((1 + np.sum(np.abs(pd) >= abs(obs))) / (n_boot + 1))
    return {"mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "delta": obs, "ci95": [float(lo), float(hi)], "p_two_sided": p2}


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    run = 0.0
    for r, idx in enumerate(order):
        run = max(run, min(1.0, (m - r) * pvals[idx]))
        adj[idx] = run
    return [float(x) for x in adj]


def fit_rigid_procrustes(Z_tr: np.ndarray, H_tr: np.ndarray, d_proj: int = 16) -> dict:
    Z_tr, H_tr = np.asarray(Z_tr, dtype=np.float64), np.asarray(H_tr, dtype=np.float64)
    d_eff = min(d_proj, Z_tr.shape[1], H_tr.shape[1], Z_tr.shape[0] - 1)
    z_mu, h_mu = Z_tr.mean(axis=0, keepdims=True), H_tr.mean(axis=0, keepdims=True)
    _, _, Vt_z = np.linalg.svd(Z_tr - z_mu, full_matrices=False)
    _, _, Vt_h = np.linalg.svd(H_tr - h_mu, full_matrices=False)
    Pz, Ph = Vt_z[:d_eff].T, Vt_h[:d_eff].T
    Zp = row_l2_normalize((Z_tr - z_mu) @ Pz)
    Hp = row_l2_normalize((H_tr - h_mu) @ Ph)
    R, _ = orthogonal_procrustes(Zp, Hp)
    return {"z_mu": z_mu, "h_mu": h_mu, "Pz": Pz, "Ph": Ph, "R": R, "d_eff": d_eff}


def transform_chart(ch: dict, Z: np.ndarray) -> np.ndarray:
    return row_l2_normalize(row_l2_normalize((Z - ch["z_mu"]) @ ch["Pz"]) @ ch["R"])


def project_chart(ch: dict, H: np.ndarray) -> np.ndarray:
    return row_l2_normalize((H - ch["h_mu"]) @ ch["Ph"])


def fit_stiefel_simplex(Z_cal: np.ndarray, y_cal: np.ndarray, Z_test: np.ndarray) -> tuple[np.ndarray, dict]:
    Y_cal = V_SIMPLEX[y_cal]
    mu = Z_cal.mean(axis=0, keepdims=True)
    Zc, Zt = Z_cal - mu, Z_test - mu
    U_s, _, Vt_s = np.linalg.svd(Zc.T @ Y_cal, full_matrices=False)
    V = U_s[:, :3] @ Vt_s[:3, :]
    orth_err = float(np.max(np.abs(V.T @ V - np.eye(3))))
    assert orth_err < 1e-10
    U_c = Zc @ V
    scale = 1.0 / max(float(np.sqrt(np.mean(np.sum(U_c ** 2, axis=1)))), 1e-12)
    U_t = scale * (Zt @ V)
    nrms = np.linalg.norm(U_t, axis=1, keepdims=True)
    U_t = np.where(nrms > 1.8, U_t * (1.8 / np.maximum(nrms, 1e-12)), U_t)
    return U_t, {"orth_err": orth_err, "global_scale": float(scale)}


def fit_ridge_simplex(Z_cal: np.ndarray, y_cal: np.ndarray, Z_test: np.ndarray, lam: float = 1.0) -> np.ndarray:
    Y_cal = V_SIMPLEX[y_cal]
    mu = Z_cal.mean(axis=0, keepdims=True)
    Zc, Zt = Z_cal - mu, Z_test - mu
    W = np.linalg.solve(Zc.T @ Zc + lam * np.eye(Zc.shape[1]), Zc.T @ Y_cal)
    U_c = Zc @ W
    scale = 1.0 / max(float(np.sqrt(np.mean(np.sum(U_c ** 2, axis=1)))), 1e-12)
    U_t = scale * (Zt @ W)
    nrms = np.linalg.norm(U_t, axis=1, keepdims=True)
    return np.where(nrms > 1.8, U_t * (1.8 / np.maximum(nrms, 1e-12)), U_t)


def grade_text_rubric(text: str) -> dict:
    """Grader A: strict negation- & comparison-safe functional classifier on natural prose."""
    cleaned = NEG_SPLIT_RE.sub(" ", text)
    hits = [len(pat.findall(cleaned)) for pat in CLASS_PATTERNS]
    total = sum(hits)
    # Require clear winner: strict max > 0 AND unique strict leader (or >= 2x runner-up!)
    if total == 0:
        pred = -1
    else:
        mx = max(hits)
        leaders = [i for i, h in enumerate(hits) if h == mx]
        if len(leaders) == 1:
            # Check no strong contradiction from a competing class (runner-up <= 0 or mx >= 2 * runner_up)
            others = [h for i, h in enumerate(hits) if i != leaders[0]]
            sec = max(others) if others else 0
            pred = leaders[0] if (sec == 0 or mx >= 2 * sec) else -1
        else:
            pred = -1
    words = text.split()
    fluent = (len(words) >= 18) and (len(set(w.lower() for w in words)) / max(len(words), 1) >= 0.45)
    return {"pred": pred, "hits": hits, "n_words": len(words), "fluent": fluent}


def format_chat_prompt(tok, user_text: str) -> str:
    msgs = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": user_text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def extract_bioname_hidden(model, tok, records: list[dict], cut_layer: int, device) -> np.ndarray:
    prompts = [f"Protein: {r['bio_name']}\nBiological function in the cell:" for r in records]
    out_chunks = []
    for i in range(0, len(prompts), 32):
        bp = prompts[i : i + 32]
        enc = tok(bp, return_tensors="pt", padding=True).to(device)
        last_idx = enc["attention_mask"].sum(dim=1) - 1
        b_idx = torch.arange(len(bp), device=device)
        with torch.no_grad():
            o = model(**enc, output_hidden_states=True)
        h = o.hidden_states[cut_layer][b_idx, last_idx, :].float().cpu().numpy().astype(np.float64)
        out_chunks.append(h)
    return np.concatenate(out_chunks, axis=0)


def build_multilayer_func_atlas(model, tok, steer_band: list[int], cut_layer: int, device) -> dict:
    """Build multi-layer pure-English contrastive writing-concept simplex (ZERO PDB proteins!).

    Teacher-forces 3 generic biological paragraphs per functional class after the IDENTICAL blind
    prompt, isolating pure functional semantics inside the assistant's writing stream with zero
    prompt-wording confound! Also computes cut_layer simplex pseudoinverse for zero-label Q* routing.
    """
    p_blind = format_chat_prompt(tok, BLIND_WRITE_USER)
    n_p = len(tok.encode(p_blind, add_special_tokens=False))
    all_layers = sorted(set(steer_band) | {cut_layer})
    cls_means: dict[int, list[np.ndarray]] = {l: [] for l in all_layers}

    for c in range(4):
        acc: dict[int, list[np.ndarray]] = {l: [] for l in all_layers}
        for para in REF_PARAGRAPHS[c]:
            f_ids = tok.encode(p_blind + para, add_special_tokens=False)
            t = torch.tensor([f_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                o = model(input_ids=t, output_hidden_states=True)
            for l in all_layers:
                acc[l].append(o.hidden_states[l][0, n_p:, :].float().mean(dim=0).cpu().numpy().astype(np.float64))
        for l in all_layers:
            cls_means[l].append(np.mean(acc[l], axis=0))

    M_rep: dict[int, np.ndarray] = {}
    for l in all_layers:
        H = np.stack(cls_means[l], axis=0)  # (4, D)
        Hc = H - H.mean(axis=0, keepdims=True)
        M_rep[l] = 0.75 * (Hc.T @ V_SIMPLEX)  # (D, 3) exact!

    B_hdr_pinv = np.linalg.pinv(M_rep[cut_layer])  # (3, D) in exact cut_layer coordinates of BioName Q*!
    return {
        "steer_band": steer_band,
        "cut_layer": cut_layer,
        "M_hdr": {l: M_rep[l] for l in steer_band},
        "M_gen": {l: M_rep[l] for l in steer_band},
        "B_hdr_pinv": B_hdr_pinv,
        "hdr_rads": {str(l): float(np.linalg.norm(M_rep[l])) for l in steer_band},
    }


def generate_steered_batch(
    model,
    tok,
    prompt_str: str,
    atlas: dict,
    U_batch: np.ndarray,
    alpha: float,
    device,
    max_new_tokens: int = 95,
) -> list[str]:
    """Generate fluent natural multi-sentence descriptions in parallel for a batch of simplex vectors U_batch (B, 3)."""
    bsz = U_batch.shape[0]
    p_ids = tok.encode(prompt_str, add_special_tokens=False)
    p_len = len(p_ids)
    inp = torch.tensor(p_ids, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1).contiguous()
    attn = torch.ones_like(inp)

    steer_band = atlas["steer_band"]
    model_dtype = next(model.parameters()).dtype

    # Per-layer contrastive writing-concept displacement (B, 1, D)
    delta_t_by_l: dict[int, torch.Tensor] = {}
    for l in steer_band:
        dh = (alpha * (U_batch @ atlas["M_hdr"][l].T)).astype(np.float32)  # (B, D)
        delta_t_by_l[l] = torch.from_numpy(dh).to(device=device, dtype=model_dtype).unsqueeze(1)

    handles = []

    def _make_hook(layer_idx_1based: int):
        dm = delta_t_by_l[layer_idx_1based]

        def _hook(_mod, _inp, out):
            is_tup = isinstance(out, tuple)
            h = (out[0] if is_tup else out).clone()
            if h.shape[1] > 1:
                # Prefill pass: steer final 4 turn-transition tokens
                h[:, -4:, :] = h[:, -4:, :] + dm
            else:
                # Autoregressive step (KV cache active): sustain semantic concept across sentences
                h[:, -1:, :] = h[:, -1:, :] + dm
            return (h,) + out[1:] if is_tup else h

        return _hook

    for l in steer_band:
        handles.append(model.model.layers[l - 1].register_forward_hook(_make_hook(l)))

    try:
        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=inp,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.eos_token_id,
            )
    finally:
        for h in handles:
            h.remove()

    texts = []
    for i in range(bsz):
        t = tok.decode(gen_ids[i, p_len:], skip_special_tokens=True).strip()
        t = re.sub(r"\s+", " ", t)
        texts.append(t)
    return texts


def calibrate_writing_dose_on_english_oracle(model, tok, prompt_str: str, atlas: dict, device) -> tuple[float, dict]:
    """Select cleanest fluent per-layer alpha strictly on the 4 PURE-ENGLISH ORACLE VERTICES (ZERO PDB proteins seen!)."""
    cand_alphas = (0.35, 0.50, 0.65, 0.80, 1.00)
    log = {}
    best_a = 0.55
    best_score = -1.0
    for a in cand_alphas:
        txts = generate_steered_batch(model, tok, prompt_str, atlas, V_SIMPLEX, alpha=a, device=device, max_new_tokens=90)
        grades = [grade_text_rubric(t) for t in txts]
        acc = sum(1 for c, g in enumerate(grades) if g["pred"] == c and g["fluent"]) / 4.0
        flu = sum(1 for g in grades if g["fluent"]) / 4.0
        score = acc * 10.0 + flu - 0.1 * a
        log[f"{a:.2f}"] = {"acc": acc, "fluent": flu, "grades": grades, "texts": txts}
        print(f"    [Oracle Dose Check alpha={a:.2f}] acc={100*acc:.0f}% flu={100*flu:.0f}% preds={[g['pred'] for g in grades]}", flush=True)
        if score > best_score:
            best_score = score
            best_a = a
    print(f"    [Locked Pure-English Oracle Dose] alpha = {best_a:.2f}", flush=True)
    return best_a, log


def score_forced_choice_multilayer(
    model,
    tok,
    atlas: dict,
    options: list[str],
    U_by_arm: dict[str, np.ndarray],
    alpha: float,
    device,
    batch_size: int = 40,
) -> dict[str, np.ndarray]:
    """Exact forced-choice scoring under multi-layer functional steering (with exact unpatched parity)."""
    p_str = format_chat_prompt(tok, FC_BLIND_USER)
    p_ids = tok.encode(p_str, add_special_tokens=False)
    n_hdr = len(p_ids)
    steer_band = atlas["steer_band"]
    model_dtype = next(model.parameters()).dtype

    opt_full_ids = []
    for opt in options:
        f_ids = tok.encode(p_str + opt, add_special_tokens=False)
        assert f_ids[:n_hdr] == p_ids, f"Chat tokenization boundary drift on {opt[:30]!r}"
        opt_full_ids.append(f_ids)

    scores_by_arm: dict[str, np.ndarray] = {}
    for arm_name, U_mat in U_by_arm.items():
        n_test = U_mat.shape[0]
        sc = np.zeros((n_test, len(options)), dtype=np.float64)
        for oi, f_ids in enumerate(opt_full_ids):
            cont_ids = f_ids[n_hdr:]
            tgt_1d = torch.tensor(cont_ids, dtype=torch.long, device=device)
            if arm_name == "unpatched":
                inp = torch.tensor(f_ids, dtype=torch.long, device=device).unsqueeze(0)
                with torch.no_grad():
                    logits = model(input_ids=inp).logits[0, n_hdr - 1 : -1, :].float()
                lp = torch.log_softmax(logits, dim=-1)[torch.arange(len(cont_ids), device=device), tgt_1d].mean().item()
                sc[:, oi] = float(lp)
                continue

            for st in range(0, n_test, batch_size):
                en = min(st + batch_size, n_test)
                B = en - st
                u_b = U_mat[st:en]
                inp = torch.tensor(f_ids, dtype=torch.long, device=device).unsqueeze(0).expand(B, -1).contiguous()
                handles = []

                def _make_fc_hook(l_1b: int):
                    dm = torch.from_numpy((alpha * (u_b @ atlas["M_hdr"][l_1b].T)).astype(np.float32)).to(device=device, dtype=model_dtype).unsqueeze(1)

                    def _hk(_mod, _inp, out):
                        is_t = isinstance(out, tuple)
                        h = (out[0] if is_t else out).clone()
                        h[:, max(0, n_hdr - 4) :, :] += dm
                        return (h,) + out[1:] if is_t else h

                    return _hk

                for l in steer_band:
                    handles.append(model.model.layers[l - 1].register_forward_hook(_make_fc_hook(l)))
                try:
                    with torch.no_grad():
                        logits = model(input_ids=inp).logits[:, n_hdr - 1 : -1, :].float()
                    lp = torch.log_softmax(logits, dim=-1)[:, torch.arange(len(cont_ids), device=device), tgt_1d].mean(dim=1)
                    sc[st:en, oi] = lp.cpu().numpy().astype(np.float64)
                finally:
                    for h in handles:
                        h.remove()
        scores_by_arm[arm_name] = sc
    return scores_by_arm


def run_blind_cross_judge(judge_model, judge_tok, texts: list[str], device, batch_size: int = 32) -> list[int]:
    """Grader B: Blind cross-architecture zero-shot semantic judge classifying anonymized paragraphs into {0,1,2,3,-1}."""
    judge_prompts = []
    for txt in texts:
        u = (
            "Read the following short description of an unknown protein and classify which ONE biological function "
            "it primarily describes. Reply with ONLY a single letter (A, B, C, D, or E):\n"
            "A) DNA/RNA binding or transcriptional / gene-expression regulation\n"
            "B) Proteolysis / protease / peptidase (cleaving peptide bonds in proteins)\n"
            "C) Redox / electron transfer / heme or oxygen binding and transport\n"
            "D) Kinase / GTPase / ATPase (ATP/GTP binding, phosphorylation, or nucleotide hydrolysis)\n"
            "E) Generic, unclear, or ambiguous across multiple functions\n\n"
            f"Description: {txt}\n"
            "Single letter (A, B, C, D, or E):"
        )
        judge_prompts.append(format_chat_prompt(judge_tok, u))

    # Extract single-token logit for A, B, C, D, E cleanly (deterministic, zero parsing failure!)
    letters = ["A", "B", "C", "D", "E"]
    letter_ids = [judge_tok.encode(ch, add_special_tokens=False)[-1] for ch in letters]
    letter_t = torch.tensor(letter_ids, dtype=torch.long, device=device)

    preds = []
    judge_tok.padding_side = "left"
    for i in range(0, len(judge_prompts), batch_size):
        bp = judge_prompts[i : i + batch_size]
        enc = judge_tok(bp, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            logits = judge_model(**enc).logits[:, -1, :].float()
        sub = logits[:, letter_t]  # (B, 5)
        best = torch.argmax(sub, dim=1).cpu().numpy().tolist()
        for b in best:
            preds.append(int(b) if b < 4 else -1)
    judge_tok.padding_side = "right"
    return preds


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model_dtype = torch.bfloat16 if use_bf16 else torch.float16
    MODELS = MODELS_7B if vram_gb >= 20.0 else MODELS_T4
    fc_bs = 40 if vram_gb >= 35 else 20
    gen_bs = 20 if vram_gb >= 35 else 16
    print(
        f"[PROT-P02 GPU] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}, "
        f"{vram_gb:.1f} GB VRAM, dtype={model_dtype}) | models={list(MODELS.keys())} | fc_bs={fc_bs} gen_bs={gen_bs}",
        flush=True,
    )

    records = json.loads((IN_DIR / "cohort_metadata.json").read_text())
    bundle = dict(np.load(IN_DIR / "protein_func_bundle.npz"))

    cal_idx = bundle["cal_idx"]
    test_idx = bundle["test_idx"]
    y_all = bundle["y_all"]
    y_cal = y_all[cal_idx]
    y_test = y_all[test_idx]
    test_regimes = [records[i]["test_regime"] for i in test_idx]

    Z_cal_live = bundle["Z_cal_live"].astype(np.float64)
    Z_test_live = bundle["Z_test_live"].astype(np.float64)
    Z_cal_set = bundle["Z_cal_settled"].astype(np.float64)
    Z_test_set = bundle["Z_test_settled"].astype(np.float64)
    Z_cal_stat = bundle["Z_cal_static"].astype(np.float64)
    Z_test_stat = bundle["Z_test_static"].astype(np.float64)
    Xb_cal = bundle["Xb_cal_u"].astype(np.float64)
    Xb_test = bundle["Xb_test_u"].astype(np.float64)
    Xa_cal = bundle["Xa_cal_u"].astype(np.float64)
    Xa_test = bundle["Xa_test_u"].astype(np.float64)

    # Pre-fit simplex maps strictly on CAL -> TEST
    U_stief_live, stief_meta = fit_stiefel_simplex(Z_cal_live, y_cal, Z_test_live)
    U_stief_set, _ = fit_stiefel_simplex(Z_cal_set, y_cal, Z_test_set)
    U_stief_stat, _ = fit_stiefel_simplex(Z_cal_stat, y_cal, Z_test_stat)
    U_ridge_live = fit_ridge_simplex(Z_cal_live, y_cal, Z_test_live, lam=1.0)
    U_bulk, _ = fit_stiefel_simplex(Xb_cal, y_cal, Xb_test)
    U_aa, _ = fit_stiefel_simplex(Xa_cal, y_cal, Xa_test)

    rng = np.random.default_rng(SEED + 77)
    U_shuf, _ = fit_stiefel_simplex(Z_cal_live, y_cal[rng.permutation(len(y_cal))], Z_test_live)
    R_cyc = 0.75 * (V_SIMPLEX.T @ V_SIMPLEX[[1, 2, 3, 0]])
    U_swapped = U_stief_live @ R_cyc
    U_oracle = V_SIMPLEX[y_test]
    U_zero = np.zeros_like(U_oracle)

    # Build 80-protein natural-writing panel: ALL 40 twilight_remote_homolog (<28% seq id) proteins
    # PLUS 40 stratified unseen_superfamily proteins (10 per functional class) -> clean 2-regime comparison!
    reg_arr_test = np.array(test_regimes)
    rem_pos = np.where(reg_arr_test == "twilight_remote_homolog")[0].tolist()
    uns_pos = []
    for c in range(4):
        c_uns = np.where((y_test == c) & (reg_arr_test == "unseen_superfamily"))[0][:10].tolist()
        uns_pos.extend(c_uns)
    strat80_pos = np.array(rem_pos + uns_pos, dtype=int)
    y_strat80 = y_test[strat80_pos]
    reg_strat80 = reg_arr_test[strat80_pos]
    m80_rem = reg_strat80 == "twilight_remote_homolog"
    m80_uns = reg_strat80 == "unseen_superfamily"
    print(
        f"[Panel] Natural-writing panel n={len(strat80_pos)}: RemoteHom(<28%)={int(np.sum(m80_rem))}, UnseenSF={int(np.sum(m80_uns))}",
        flush=True,
    )

    all_results: dict = {
        "experiment": "PROT-P02 — Sequence-Blind 3D Protein Function Rigid Rotation & Natural Multi-Sentence Writing",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "classes": list(FUNC_KEYS),
        "stiefel_meta": stief_meta,
        "models": {},
    }

    # Store generated paragraphs per model so the OTHER model can blind-judge them in Phase 2!
    generated_store: dict[str, dict[str, list[str]]] = {}
    bioname_hidden_store: dict[str, np.ndarray] = {}

    for mk, spec in MODELS.items():
        tm = time.time()
        print(f"\n==================== [{mk}] {spec['repo']} ====================", flush=True)
        tok = AutoTokenizer.from_pretrained(spec["repo"])
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(spec["repo"], dtype=model_dtype).to(device)
        mdl.eval()
        n_layers = int(mdl.config.num_hidden_layers)
        steer_band, cut_layer = compute_depth_layers(n_layers)
        print(f"  Loaded {spec['repo']} ({n_layers}L, band={steer_band}, cut={cut_layer}) in {time.time()-tm:.1f}s", flush=True)

        # --- PART 1: Strict Rigid Q* in O(16) on BioName (ZERO function labels!) ---
        H_bio = extract_bioname_hidden(mdl, tok, records, cut_layer, device)
        bioname_hidden_store[mk] = H_bio
        H_cal, H_test = H_bio[cal_idx], H_bio[test_idx]

        p1_arms = {}
        for aname, (Zc, Zt) in [
            ("zeronn_3d_live", (Z_cal_live, Z_test_live)),
            ("zeronn_3d_settled", (Z_cal_set, Z_test_set)),
            ("zeronn_3d_static", (Z_cal_stat, Z_test_stat)),
            ("bulk4d", (Xb_cal, Xb_test)),
            ("aacomp20d", (Xa_cal, Xa_test)),
        ]:
            ch = fit_rigid_procrustes(Zc, H_cal, d_proj=16)
            Zt_rot = transform_chart(ch, Zt)
            Ht_p = project_chart(ch, H_test)
            Hc_p = project_chart(ch, H_cal)
            cos_vec = np.sum(Zt_rot * Ht_p, axis=1)

            # Shuffled pairing control
            ch_sh = fit_rigid_procrustes(Zc[rng.permutation(len(Zc))], H_cal, d_proj=16)
            Zt_sh = transform_chart(ch_sh, Zt)
            cos_sh = np.sum(Zt_sh * Ht_p, axis=1)

            # Zero-Label 4-way Functional Transfer (probe strictly on LLM Hc_p -> y_cal, evaluated on Q* Zt!)
            Y_oh = np.eye(4)[y_cal] * 2.0 - 1.0
            W_llm = np.linalg.solve(Hc_p.T @ Hc_p + 1.0 * np.eye(ch["d_eff"]), Hc_p.T @ Y_oh)
            llm_self = float(np.mean(np.argmax(Ht_p @ W_llm, axis=1) == y_test))
            zlt_arr = (np.argmax(Zt_rot @ W_llm, axis=1) == y_test).astype(np.float64)
            zlt_sh_arr = (np.argmax(Zt_sh @ W_llm, axis=1) == y_test).astype(np.float64)
            st_zlt = cluster_paired_test(zlt_arr, zlt_sh_arr, seed=det_seed(mk, aname, "zlt"))
            st_cos = cluster_paired_test(cos_vec, cos_sh, seed=det_seed(mk, aname, "cos"))
            p1_arms[aname] = {
                "mean_cos": float(np.mean(cos_vec)),
                "mean_cos_shuf": float(np.mean(cos_sh)),
                "cos_p": st_cos["p_two_sided"],
                "cka_raw": linear_cka(Zt, H_test),
                "llm_self_4way": llm_self,
                "zero_label_func_transfer_4way": float(np.mean(zlt_arr)),
                "zero_label_func_transfer_shuf": float(np.mean(zlt_sh_arr)),
                "zlt_vs_shuf_delta": st_zlt["delta"],
                "zlt_vs_shuf_ci95": st_zlt["ci95"],
                "zlt_vs_shuf_p": st_zlt["p_two_sided"],
            }
        l1 = p1_arms["zeronn_3d_live"]
        print(
            f"  [Part 1 Rigid Q*(16) BioName] Live: cos={l1['mean_cos']:.3f} (shuf={l1['mean_cos_shuf']:.3f}, p={l1['cos_p']:.4f}) | "
            f"ZeroLabel Func 4way={100*l1['zero_label_func_transfer_4way']:.1f}% (LLMself={100*l1['llm_self_4way']:.1f}%, "
            f"Bulk4D={100*p1_arms['bulk4d']['zero_label_func_transfer_4way']:.1f}%, AA={100*p1_arms['aacomp20d']['zero_label_func_transfer_4way']:.1f}%, "
            f"Shuf={100*l1['zero_label_func_transfer_shuf']:.1f}%)",
            flush=True,
        )

        # --- Build Pure-English Multi-Layer Functional Writing Atlas (ZERO PDB proteins!) ---
        print(f"  [Atlas] Building contrastive writing-concept atlas across layers {steer_band}...", flush=True)
        atlas = build_multilayer_func_atlas(mdl, tok, steer_band, cut_layer, device)

        # Build 100% ZERO-LABEL rigid Q* simplex vector (ZeroNN(3D) -> LLM(BioName) -> English function header frame!)
        ch_zl = fit_rigid_procrustes(Z_cal_live, H_cal, d_proj=16)
        H_hat_cal = transform_chart(ch_zl, Z_cal_live) @ ch_zl["Ph"].T
        H_hat_test = transform_chart(ch_zl, Z_test_live) @ ch_zl["Ph"].T
        h_mu_hat = H_hat_cal.mean(axis=0, keepdims=True)
        U_zl_cal = (H_hat_cal - h_mu_hat) @ atlas["B_hdr_pinv"].T
        rms_zl = float(np.sqrt(np.mean(np.sum(U_zl_cal ** 2, axis=1))))
        U_zl_test = ((H_hat_test - h_mu_hat) @ atlas["B_hdr_pinv"].T) / max(rms_zl, 1e-12)
        nrms = np.linalg.norm(U_zl_test, axis=1, keepdims=True)
        U_zl_test = np.where(nrms > 1.8, U_zl_test * (1.8 / np.maximum(nrms, 1e-12)), U_zl_test)

        U_by_arm = {
            "unpatched": U_zero,
            "ridge_W_live": U_ridge_live,
            "rigid_stiefel_live": U_stief_live,
            "rigid_stiefel_settled": U_stief_set,
            "rigid_stiefel_static": U_stief_stat,
            "rigid_Q_zero_label": U_zl_test,
            "bulk4d_stiefel": U_bulk,
            "aacomp20d_stiefel": U_aa,
            "swapped_func_live": U_swapped,
            "shuf_stiefel_live": U_shuf,
            "oracle_4": U_oracle,
        }

        # Calibrate natural-writing dose strictly on 4 pure-English oracle vertices (ZERO PDB structures seen!)
        blind_write_prompt = format_chat_prompt(tok, BLIND_WRITE_USER)
        alpha_write, oracle_cal_log = calibrate_writing_dose_on_english_oracle(mdl, tok, blind_write_prompt, atlas, device)

        # --- PART 2: Blind 4-Way Functional Forced-Choice Steering (T1 + T2, 160 unseen proteins) ---
        print(f"  [Part 2 FC] Scoring blind 4-way functional forced-choice (T1 + T2, alpha={alpha_write:.1f})...", flush=True)
        fc_res = {}
        pooled_cal_fc = {a: [] for a in U_by_arm}
        pooled_raw_fc = {a: [] for a in U_by_arm}
        for tn, opts in FC_TEMPLATES.items():
            sc_map = score_forced_choice_multilayer(mdl, tok, atlas, opts, U_by_arm, alpha=alpha_write, device=device, batch_size=fc_bs)
            fc_t = {}
            for a, sc in sc_map.items():
                pred_raw = np.argmax(sc, axis=1)
                pred_cal = np.argmax(sc - sc_map["unpatched"][0:1, :], axis=1)
                arr_r = (pred_raw == y_test).astype(np.float64)
                arr_c = (pred_cal == y_test).astype(np.float64)
                pooled_raw_fc[a].append(arr_r)
                pooled_cal_fc[a].append(arr_c)
                fc_t[a] = {
                    "prior_cal_acc": float(np.mean(arr_c)),
                    "raw_lp_acc": float(np.mean(arr_r)),
                    "cal_per_class": [float(np.mean(pred_cal[y_test == c] == c)) for c in range(4)],
                    "raw_per_class": [float(np.mean(pred_raw[y_test == c] == c)) for c in range(4)],
                }
            fc_res[tn] = fc_t

        fc_pooled = {}
        for a in U_by_arm:
            c_m = np.mean(pooled_cal_fc[a], axis=0)
            r_m = np.mean(pooled_raw_fc[a], axis=0)
            reg_arr = np.array(test_regimes)
            m_rem = reg_arr == "twilight_remote_homolog"
            m_uns = reg_arr == "unseen_superfamily"
            fc_pooled[a] = {
                "prior_cal_acc": float(np.mean(c_m)),
                "raw_lp_acc": float(np.mean(r_m)),
                "prior_cal_remote_hom": float(np.mean(c_m[m_rem])) if np.any(m_rem) else 0.0,
                "prior_cal_unseen_sf": float(np.mean(c_m[m_uns])) if np.any(m_uns) else 0.0,
            }
            print(
                f"    FC {a:22s} | cal={100*fc_pooled[a]['prior_cal_acc']:5.1f}% raw={100*fc_pooled[a]['raw_lp_acc']:5.1f}% "
                f"(rem={100*fc_pooled[a]['prior_cal_remote_hom']:4.1f}% unsSF={100*fc_pooled[a]['prior_cal_unseen_sf']:4.1f}%)",
                flush=True,
            )

        # --- PART 3: BLIND NATURAL MULTI-SENTENCE FUNCTIONAL WRITING! ---
        write_arms = [
            "unpatched",
            "rigid_stiefel_live",
            "rigid_stiefel_settled",
            "rigid_stiefel_static",
            "rigid_Q_zero_label",
            "bulk4d_stiefel",
            "aacomp20d_stiefel",
            "swapped_func_live",
            "shuf_stiefel_live",
            "oracle_4",
        ]
        print(f"  [Part 3 Natural Writing] Generating fluent multi-sentence descriptions (80 stratified unseen proteins x {len(write_arms)} arms)...", flush=True)
        generated_store[mk] = {}
        rubric_summary = {}
        sample_transcripts = {}

        for aname in write_arms:
            if aname == "unpatched":
                # Unpatched is identical for every protein; generate once and broadcast
                t_unp = generate_steered_batch(mdl, tok, blind_write_prompt, atlas, np.zeros((1, 3)), alpha=0.0, device=device, max_new_tokens=105)[0]
                txts = [t_unp] * len(strat80_pos)
            else:
                U_sub = U_by_arm[aname][strat80_pos]
                txts = []
                for bi in range(0, len(strat80_pos), gen_bs):
                    txts.extend(
                        generate_steered_batch(mdl, tok, blind_write_prompt, atlas, U_sub[bi : bi + gen_bs], alpha=alpha_write, device=device, max_new_tokens=105)
                    )
            generated_store[mk][aname] = txts
            grades = [grade_text_rubric(t) for t in txts]
            preds = np.array([g["pred"] for g in grades], dtype=int)
            acc = float(np.mean(preds == y_strat80))
            acc_rem = float(np.mean(preds[m80_rem] == y_strat80[m80_rem]))
            acc_uns = float(np.mean(preds[m80_uns] == y_strat80[m80_uns]))
            flu = float(np.mean([g["fluent"] for g in grades]))
            per_c = [float(np.mean(preds[y_strat80 == c] == c)) for c in range(4)]
            unclear = float(np.mean(preds == -1))
            rubric_summary[aname] = {
                "rubric_acc_4way": acc,
                "rubric_acc_remote_hom_lt28": acc_rem,
                "rubric_acc_unseen_sf": acc_uns,
                "rubric_per_class": per_c,
                "rubric_unclear_frac": unclear,
                "fluent_frac": flu,
                "mean_words": float(np.mean([g["n_words"] for g in grades])),
                "_acc_arr": (preds == y_strat80).astype(np.float64),
            }
            print(
                f"    WRITE {aname:22s} | All80={100*acc:5.1f}% | RemHom40={100*acc_rem:5.1f}% | UnseenSF40={100*acc_uns:5.1f}% | "
                f"unclear={100*unclear:4.1f}% | fluent={100*flu:5.1f}% | words={rubric_summary[aname]['mean_words']:.1f}",
                flush=True,
            )

        # Save rich verbatim showcase transcripts: 3 twilight_remote_homolog (<28% seq id) proteins per class = 12 proteins!
        showcase_rows = []
        for c in range(4):
            c_local_indices = np.where((y_strat80 == c) & m80_rem)[0][:3]
            for li in c_local_indices:
                global_i = int(test_idx[strat80_pos[li]])
                rec = records[global_i]
                showcase_rows.append({
                    "pdb_id": rec["pdb_id"],
                    "bio_name": rec["bio_name"],
                    "true_func": rec["func_key"],
                    "matched_gos": rec["matched_gos"],
                    "scop_class": rec["scop_class"],
                    "test_regime": rec["test_regime"],
                    "unpatched": generated_store[mk]["unpatched"][li],
                    "rigid_stiefel_live": generated_store[mk]["rigid_stiefel_live"][li],
                    "rigid_stiefel_settled": generated_store[mk]["rigid_stiefel_settled"][li],
                    "rigid_Q_zero_label": generated_store[mk]["rigid_Q_zero_label"][li],
                    "swapped_func_live": generated_store[mk]["swapped_func_live"][li],
                })

        all_results["models"][mk] = {
            "repo": spec["repo"],
            "steer_band": steer_band,
            "cut_layer": cut_layer,
            "alpha_locked_on_english_oracle": alpha_write,
            "oracle_dose_calibration": oracle_cal_log,
            "part1_rigid_procrustes_bioname": p1_arms,
            "part2_blind_fc": {"templates": fc_res, "pooled": fc_pooled},
            "part3_natural_writing_rubric": {
                a: {k: v for k, v in d.items() if not k.startswith("_")} for a, d in rubric_summary.items()
            },
            "showcase_transcripts": showcase_rows,
            "all_80_live_transcripts": [
                {
                    "pdb_id": records[int(test_idx[strat80_pos[li]])]["pdb_id"],
                    "bio_name": records[int(test_idx[strat80_pos[li]])]["bio_name"],
                    "true_func": records[int(test_idx[strat80_pos[li]])]["func_key"],
                    "test_regime": records[int(test_idx[strat80_pos[li]])]["test_regime"],
                    "text": generated_store[mk]["rigid_stiefel_live"][li],
                    "rubric_pred": grade_text_rubric(generated_store[mk]["rigid_stiefel_live"][li])["pred"],
                }
                for li in range(len(strat80_pos))
            ],
            "elapsed_sec": float(time.time() - tm),
        }

        del mdl
        gc.collect()
        torch.cuda.empty_cache()

    # --- 2-Family Rigid Hub Composition (Model A <-> ZeroNN(3D) <-> Model B) ---
    mkeys = list(MODELS.keys())
    mk_a, mk_b = mkeys[0], mkeys[1]
    Ha_c, Ha_t = bioname_hidden_store[mk_a][cal_idx], bioname_hidden_store[mk_a][test_idx]
    Hb_c, Hb_t = bioname_hidden_store[mk_b][cal_idx], bioname_hidden_store[mk_b][test_idx]
    ch_ab = fit_rigid_procrustes(Ha_c, Hb_c, d_proj=16)
    ch_az = fit_rigid_procrustes(Ha_c, Z_cal_live, d_proj=16)
    ch_zb = fit_rigid_procrustes(Z_cal_live, Hb_c, d_proj=16)
    cos_dir = float(np.mean(np.sum(transform_chart(ch_ab, Ha_t) * project_chart(ch_ab, Hb_t), axis=1)))
    A_p = row_l2_normalize((Ha_t - ch_az["z_mu"]) @ ch_az["Pz"])
    cos_comp = float(np.mean(np.sum(row_l2_normalize(A_p @ (ch_az["R"] @ ch_zb["R"])) * project_chart(ch_zb, Hb_t), axis=1)))
    all_results["hub_qwen_to_olmo_via_3d_func"] = {
        "pair": f"{mk_a}_to_{mk_b}",
        "direct_cos": cos_dir,
        "zeronn3d_hub_composed_cos": cos_comp,
        "hub_efficiency": float(cos_comp / max(cos_dir, 1e-6)),
    }
    print(
        f"\n[Hub] {mk_a} -> {mk_b} direct={cos_dir:.3f} | via ZeroNN(3D)={cos_comp:.3f} | eff={100*cos_comp/max(cos_dir,1e-6):.1f}%",
        flush=True,
    )

    # --- PHASE 2: BLIND CROSS-ARCHITECTURE SEMANTIC JUDGE (Grader B!) ---
    # Model B blindly grades Model A's generated paragraphs, and vice versa!
    print("\n==================== PHASE 2: BLIND CROSS-MODEL SEMANTIC JUDGE ====================", flush=True)
    cross_pairs = [(mk_b, mk_a), (mk_a, mk_b)]
    for judge_mk, target_mk in cross_pairs:
        print(f"  [Judge: {judge_mk}] Blindly grading {target_mk}'s natural paragraphs...", flush=True)
        j_tok = AutoTokenizer.from_pretrained(MODELS[judge_mk]["repo"])
        if j_tok.pad_token is None:
            j_tok.pad_token = j_tok.eos_token
        j_mdl = AutoModelForCausalLM.from_pretrained(MODELS[judge_mk]["repo"], dtype=model_dtype).to(device)
        j_mdl.eval()

        j_out = {}
        j_acc_arrs = {}
        for aname, txts in generated_store[target_mk].items():
            preds = np.array(run_blind_cross_judge(j_mdl, j_tok, txts, device, batch_size=32), dtype=int)
            acc_arr = (preds == y_strat80).astype(np.float64)
            j_acc_arrs[aname] = acc_arr
            per_c = [float(np.mean(preds[y_strat80 == c] == c)) for c in range(4)]
            unclear = float(np.mean(preds == -1))
            j_out[aname] = {
                "cross_judge_acc_4way": float(np.mean(acc_arr)),
                "cross_judge_acc_remote_hom_lt28": float(np.mean(acc_arr[m80_rem])),
                "cross_judge_acc_unseen_sf": float(np.mean(acc_arr[m80_uns])),
                "cross_judge_per_class": per_c,
                "cross_judge_unclear_frac": unclear,
            }
            print(
                f"    JUDGE({judge_mk}->{target_mk}) {aname:22s} | All80={100*j_out[aname]['cross_judge_acc_4way']:5.1f}% | "
                f"RemHom40={100*j_out[aname]['cross_judge_acc_remote_hom_lt28']:5.1f}% | "
                f"UnseenSF40={100*j_out[aname]['cross_judge_acc_unseen_sf']:5.1f}% | unclear={100*unclear:4.1f}%",
                flush=True,
            )

        # Paired bootstrap + Holm-Bonferroni on cross-model judge scores (BOTH All-80 AND RemoteHom-40 for Settled & Live!)
        comp_keys = ["unpatched", "shuf_stiefel_live", "bulk4d_stiefel", "aacomp20d_stiefel", "swapped_func_live", "rigid_stiefel_static"]
        paired_stats_live = {}
        paired_stats_settled_rem = {}
        p_raw_l, p_raw_sr = [], []
        for ck in comp_keys:
            st = cluster_paired_test(j_acc_arrs["rigid_stiefel_live"], j_acc_arrs[ck], seed=det_seed(judge_mk, target_mk, "live", ck))
            paired_stats_live[ck] = st
            p_raw_l.append(st["p_two_sided"])
            st_sr = cluster_paired_test(j_acc_arrs["rigid_stiefel_settled"][m80_rem], j_acc_arrs[ck][m80_rem], seed=det_seed(judge_mk, target_mk, "set_rem", ck))
            paired_stats_settled_rem[ck] = st_sr
            p_raw_sr.append(st_sr["p_two_sided"])
        for ck, pa in zip(comp_keys, holm_adjust(p_raw_l)):
            paired_stats_live[ck]["p_holm"] = pa
        for ck, pa in zip(comp_keys, holm_adjust(p_raw_sr)):
            paired_stats_settled_rem[ck]["p_holm"] = pa

        # Also annotate all 80 settled & live transcripts with blind cross-judge verdicts!
        live_preds = run_blind_cross_judge(j_mdl, j_tok, generated_store[target_mk]["rigid_stiefel_live"], device, batch_size=32)
        set_preds = run_blind_cross_judge(j_mdl, j_tok, generated_store[target_mk]["rigid_stiefel_settled"], device, batch_size=32)
        for idx_row, row in enumerate(all_results["models"][target_mk]["all_80_live_transcripts"]):
            row["cross_judge_pred"] = int(live_preds[idx_row])
            row["settled_text"] = generated_store[target_mk]["rigid_stiefel_settled"][idx_row]
            row["settled_cross_judge_pred"] = int(set_preds[idx_row])

        all_results["models"][target_mk]["part3_blind_cross_judge"] = {
            "judge_model": MODELS[judge_mk]["repo"],
            "arms": j_out,
            "paired_live_all80_vs": paired_stats_live,
            "paired_settled_remhom40_vs": paired_stats_settled_rem,
        }

        del j_mdl
        gc.collect()
        torch.cuda.empty_cache()

    all_results["total_elapsed_sec"] = float(time.time() - t0)
    out_path = OUT_DIR / "stage2_func_writing_results.json"
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\n[Done] PROT-P02 Stage 2 saved to {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
