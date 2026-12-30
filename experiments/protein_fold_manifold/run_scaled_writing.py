#!/usr/bin/env python3
"""PROT-P04 Stage 2 (Scaled Calibration Pool -> Blind Natural Multi-Sentence Biological Writing):

Directly compares SMALL calibration (N_cal = 160, PROT-P03 baseline) vs. SCALED calibration
(N_cal = N_max ~ 2,000+ strictly sealed single-domain PDB crystal structures) on the EXACT SAME
120 locked held-out <28%-seq-id PDB test proteins (40 RemHom + 80 balanced UnseenSF, 20/class):

  1. Does scaling N_cal eliminate the small-graph smoothing penalty on the ZeroNN Coherence-Capital
     Living Lattice (Live Bessel CLR dK/dt != 0 vs Settled vs Static dK/dt = 0)?
  2. Does pure-geometry non-parametric spherical kernel readout (NW15 on the Living Lattice — zero
     trained weights!) unlock multi-modal convergent-fold functional writing on UnseenSF?
  3. Does scaling lift ALL FOUR biological jobs (including Class 3 kinase/GTPase/ATP!) across
     multiple frozen Instruct LLM architectures (Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct,
     OLMo-2-1124-7B-Instruct) with BOTH strict negation-safe rubric grading (Grader A) AND
     blind anonymized zero-shot semantic judging (Grader B, cross-model when >=2 models run!)?

STRICT SCIENTIFIC CONTRACT:
  - ZERO neural networks in the substrate, ZERO residue names, ZERO HETATM ligands/metals,
    ZERO amino-acid sequence letters in the 3D physics features!
  - Every steered arm is normalized identically onto the unit simplex sphere S^2 (||u|| == 1.0)
    matching exact pure-English oracle radius, injected with identical locked alpha dose!
"""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 20261230
IN_DIR = Path("/content/prot_p04_in")
OUT_DIR = Path("/content/prot_p04_out")

FUNC_KEYS = ("dna_rna_binding", "proteolysis_peptidase", "redox_oxygen_heme", "kinase_gtpase_atp")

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

NEG_SPLIT_RE = re.compile(
    r"(?:\b(?:not|no|never|neither|nor|without|unlike|rather than|instead of|as opposed to|in contrast to|compared to|lacks?|absent|free of)\b[^.;,]*)",
    re.IGNORECASE,
)
CLASS_PATTERNS = [
    re.compile(
        r"\b(dna[- ]?binding|rna[- ]?binding|nucleic acid|transcription(?:al)?|gene expression|gene regulation|"
        r"chromatin|promoter|genome|mrna|ribosom|base pair|major groove|minor groove|helix[- ]turn[- ]helix|zinc finger|homeodomain)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(proteas|peptidas|proteolys|proteolytic|cleav(?:e|es|ing|age)|peptide bond|hydrolyz(?:e|es|ing) peptide|"
        r"protein degradation|catalytic triad|serine protease|cysteine protease|metalloprotease|endopeptidase|digest(?:ion|ing) proteins)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(electron transfer|electron transport|redox|oxidation[- ]reduction|oxidoreductas|heme|haem|oxygen[- ]binding|oxygen transport|"
        r"oxygen storage|oxygen carrier|cytochrome|globin|iron[- ]sulfur|respiratory chain|photosynthe|copper[- ]binding electron)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(kinase|gtpase|atpase|phosphotransfer|phosphorylat|atp[- ]?binding|gtp[- ]?binding|nucleotide[- ]?binding|"
        r"phosphate group|p[- ]?loop|walker [ab]|g[- ]?protein|signal transduction switch|hydrolyz(?:e|es|ing) (?:atp|gtp|nucleotide))\b",
        re.IGNORECASE,
    ),
]


def det_seed(*parts: object) -> int:
    return int.from_bytes(sha256(":".join(str(p) for p in parts).encode()).digest()[:4], "little")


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


def fit_stiefel_unit_simplex(Z_cal: np.ndarray, y_cal: np.ndarray, Z_test: np.ndarray) -> tuple[np.ndarray, dict]:
    """Strict zero-stretch Stiefel isometry V in St(3, D) (V^T V = I_3) projected onto unit simplex S^2."""
    Y_cal = V_SIMPLEX[y_cal]
    mu = Z_cal.mean(axis=0, keepdims=True)
    Zc, Zt = Z_cal - mu, Z_test - mu
    U_s, _, Vt_s = np.linalg.svd(Zc.T @ Y_cal, full_matrices=False)
    V = U_s[:, :3] @ Vt_s[:3, :]
    orth_err = float(np.max(np.abs(V.T @ V - np.eye(3))))
    assert orth_err < 1e-10
    U_t = Zt @ V
    U_t = U_t / np.maximum(np.linalg.norm(U_t, axis=1, keepdims=True), 1e-12)
    return U_t, {"orth_err": orth_err, "unit_sphere_norm": True}


def fit_ridge_unit_simplex_cv5(
    Z_cal: np.ndarray,
    y_cal: np.ndarray,
    Z_test: np.ndarray,
    lams: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
) -> tuple[np.ndarray, float, float]:
    """Ridge -> unit simplex S^2 with regularization chosen STRICTLY by 5-fold CV on CAL (zero test peeking!)."""
    n = len(y_cal)
    Y_oh = np.eye(4)[y_cal] * 2.0 - 1.0
    best_lam, best_cv = 3.0, -1.0
    for lam in lams:
        cor = 0
        for fold in range(5):
            va = np.arange(n) % 5 == fold
            tr = ~va
            mu = Z_cal[tr].mean(axis=0)
            Xtr, Xva = Z_cal[tr] - mu, Z_cal[va] - mu
            W = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Z_cal.shape[1]), Xtr.T @ Y_oh[tr])
            cor += int(np.sum(np.argmax(Xva @ W, axis=1) == y_cal[va]))
        acc = float(cor) / float(n)
        if acc > best_cv:
            best_cv, best_lam = acc, lam
    Y_cal = V_SIMPLEX[y_cal]
    mu = Z_cal.mean(axis=0, keepdims=True)
    Zc, Zt = Z_cal - mu, Z_test - mu
    W = np.linalg.solve(Zc.T @ Zc + best_lam * np.eye(Zc.shape[1]), Zc.T @ Y_cal)
    U_t = Zt @ W
    U_t = U_t / np.maximum(np.linalg.norm(U_t, axis=1, keepdims=True), 1e-12)
    return U_t, float(best_lam), float(best_cv)


def fit_spherical_nw_simplex(Z_cal: np.ndarray, y_cal: np.ndarray, Z_test: np.ndarray, k: int = 15, tau: float = 0.08) -> np.ndarray:
    """Pure-geometry non-parametric Nadaraya-Watson readout on the living sphere (ZERO trained weights!)."""
    S = Z_test @ Z_cal.T
    k_use = min(k, Z_cal.shape[0])
    top_k = np.argsort(-S, axis=1)[:, :k_use]
    U_t = np.zeros((Z_test.shape[0], 3), dtype=np.float64)
    for i in range(Z_test.shape[0]):
        nb = top_k[i]
        sims = S[i, nb]
        w = np.exp((sims - sims.max()) / tau)
        w /= max(float(w.sum()), 1e-12)
        u = w @ V_SIMPLEX[y_cal[nb]]
        nrm = float(np.linalg.norm(u))
        U_t[i] = u / max(nrm, 1e-12)
    return U_t


def grade_text_rubric(text: str) -> dict:
    cleaned = NEG_SPLIT_RE.sub(" ", text)
    hits = [len(pat.findall(cleaned)) for pat in CLASS_PATTERNS]
    if sum(hits) == 0:
        pred = -1
    else:
        mx = max(hits)
        leaders = [i for i, h in enumerate(hits) if h == mx]
        if len(leaders) == 1:
            sec = max((h for i, h in enumerate(hits) if i != leaders[0]), default=0)
            pred = leaders[0] if (sec == 0 or mx >= 2 * sec) else -1
        else:
            pred = -1
    words = text.split()
    fluent = (len(words) >= 18) and (len(set(w.lower() for w in words)) / max(len(words), 1) >= 0.45)
    return {"pred": pred, "hits": hits, "n_words": len(words), "fluent": fluent}


def format_chat_prompt(tok, user_text: str) -> str:
    msgs = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": user_text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def compute_depth_layers(n_layers: int) -> list[int]:
    lo = max(2, round(0.28 * n_layers))
    hi = max(lo + 2, round(0.70 * n_layers))
    return sorted(set(int(round(x)) for x in np.linspace(lo, hi, 8)))


def build_writing_concept_atlas(model, tok, steer_band: list[int], device) -> dict:
    p_blind = format_chat_prompt(tok, BLIND_WRITE_USER)
    n_p = len(tok.encode(p_blind, add_special_tokens=False))
    cls_means: dict[int, list[np.ndarray]] = {l: [] for l in steer_band}
    for c in range(4):
        acc: dict[int, list[np.ndarray]] = {l: [] for l in steer_band}
        for para in REF_PARAGRAPHS[c]:
            f_ids = tok.encode(p_blind + para, add_special_tokens=False)
            with torch.no_grad():
                o = model(input_ids=torch.tensor([f_ids], device=device), output_hidden_states=True)
            for l in steer_band:
                acc[l].append(o.hidden_states[l][0, n_p:, :].float().mean(dim=0).cpu().numpy().astype(np.float64))
        for l in steer_band:
            cls_means[l].append(np.mean(acc[l], axis=0))
    M_rep = {}
    for l in steer_band:
        H = np.stack(cls_means[l], axis=0)
        Hc = H - H.mean(axis=0, keepdims=True)
        M_rep[l] = 0.75 * (Hc.T @ V_SIMPLEX)
    return {"steer_band": steer_band, "M_rep": M_rep}


def generate_steered_batch(model, tok, prompt_str: str, atlas: dict, U_batch: np.ndarray, alpha: float, device, max_new_tokens: int = 90) -> list[str]:
    bsz = U_batch.shape[0]
    p_ids = tok.encode(prompt_str, add_special_tokens=False)
    p_len = len(p_ids)
    inp = torch.tensor(p_ids, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1).contiguous()
    attn = torch.ones_like(inp)
    model_dtype = next(model.parameters()).dtype
    steer_band = atlas["steer_band"]

    delta_by_l = {
        l: torch.from_numpy((alpha * (U_batch @ atlas["M_rep"][l].T)).astype(np.float32)).to(device=device, dtype=model_dtype).unsqueeze(1)
        for l in steer_band
    }
    handles = []

    def _make_hk(dm):
        def _hk(_m, _i, out):
            is_t = isinstance(out, tuple)
            h = (out[0] if is_t else out).clone()
            if h.shape[1] > 1:
                h[:, -4:, :] += dm
            else:
                h[:, -1:, :] += dm
            return (h,) + out[1:] if is_t else h
        return _hk

    for l in steer_band:
        handles.append(model.model.layers[l - 1].register_forward_hook(_make_hk(delta_by_l[l])))

    try:
        with torch.no_grad():
            gen = model.generate(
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

    return [re.sub(r"\s+", " ", tok.decode(gen[i, p_len:], skip_special_tokens=True).strip()) for i in range(bsz)]


def calibrate_oracle_alpha(model, tok, prompt_str: str, atlas: dict, device) -> tuple[float, dict]:
    cands = (0.45, 0.60, 0.75, 0.90)
    log = {}
    best_a, best_s = 0.60, -1.0
    for a in cands:
        txts = generate_steered_batch(model, tok, prompt_str, atlas, V_SIMPLEX, alpha=a, device=device, max_new_tokens=90)
        gs = [grade_text_rubric(t) for t in txts]
        acc = sum(1 for c, g in enumerate(gs) if g["pred"] == c and g["fluent"]) / 4.0
        flu = sum(1 for g in gs if g["fluent"]) / 4.0
        sc = acc * 10.0 + flu - 0.1 * a
        log[f"{a:.2f}"] = {"acc": acc, "fluent": flu, "preds": [g["pred"] for g in gs], "texts": txts}
        print(f"  [Oracle alpha={a:.2f}] acc={100*acc:.0f}% flu={100*flu:.0f}% preds={[g['pred'] for g in gs]}", flush=True)
        if sc > best_s:
            best_s, best_a = sc, a
    print(f"  [Locked Pure-English Oracle Dose] alpha = {best_a:.2f}", flush=True)
    return best_a, log


def run_blind_judge(model, tok, texts: list[str], device, batch_size: int = 24) -> list[int]:
    prompts = []
    for txt in texts:
        u = (
            "Read this short biological description of a protein and classify which ONE primary function "
            "it describes. Reply with ONLY one letter (A, B, C, D, or E):\n"
            "A) DNA/RNA binding or gene-expression regulation\n"
            "B) Proteolysis / protease / peptidase (cleaving peptide bonds)\n"
            "C) Redox / electron transfer / heme or oxygen transport\n"
            "D) Kinase / GTPase / ATPase (ATP/GTP binding, phosphorylation, or nucleotide hydrolysis)\n"
            "E) Generic, unclear, or ambiguous\n\n"
            f"Description: {txt}\nLetter:"
        )
        prompts.append(format_chat_prompt(tok, u))
    letters = ["A", "B", "C", "D", "E"]
    l_ids = torch.tensor([tok.encode(ch, add_special_tokens=False)[-1] for ch in letters], dtype=torch.long, device=device)
    preds = []
    tok.padding_side = "left"
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i : i + batch_size], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        best = torch.argmax(logits[:, l_ids], dim=1).cpu().numpy().tolist()
        preds.extend([int(b) if b < 4 else -1 for b in best])
    tok.padding_side = "right"
    return preds


def build_arms_from_bundle(b: dict, y_cal: np.ndarray, y_test: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    y_cal_160 = b["y_cal_160"].astype(int)
    cv_log: dict[str, dict] = {}

    def _rd(name: str, Zc: np.ndarray, yc: np.ndarray, Zt: np.ndarray) -> np.ndarray:
        u, lam, cv = fit_ridge_unit_simplex_cv5(Zc.astype(np.float64), yc, Zt.astype(np.float64))
        cv_log[name] = {"cv5_lam": lam, "cv5_cal_acc": cv}
        return u

    # Small N_cal = 160 baselines
    U_s160_bb_st, _ = fit_stiefel_unit_simplex(b["Xbb_cal_160"].astype(np.float64), y_cal_160, b["Xbb_test_160"].astype(np.float64))
    U_s160_un_st, _ = fit_stiefel_unit_simplex(b["Xuni_cal_160"].astype(np.float64), y_cal_160, b["Xuni_test_160"].astype(np.float64))
    U_s160_un_rd = _rd("small160_uni_raw_ridge", b["Xuni_cal_160"], y_cal_160, b["Xuni_test_160"])
    U_s160_set_st, _ = fit_stiefel_unit_simplex(b["Z_un_cal_set_160"].astype(np.float64), y_cal_160, b["Z_un_test_set_160"].astype(np.float64))

    # Scaled N_cal = N_max living-lattice ZeroNN spheres + raw physics + controls!
    U_sc_set_st, st_meta = fit_stiefel_unit_simplex(b["Z_un_cal_set"].astype(np.float64), y_cal, b["Z_un_test_set"].astype(np.float64))
    U_sc_live_st, _ = fit_stiefel_unit_simplex(b["Z_un_cal_live"].astype(np.float64), y_cal, b["Z_un_test_live"].astype(np.float64))
    U_sc_stat_st, _ = fit_stiefel_unit_simplex(b["Z_un_cal_stat"].astype(np.float64), y_cal, b["Z_un_test_stat"].astype(np.float64))

    U_sc_set_rd = _rd("scaled_uni_set_ridge", b["Z_un_cal_set"], y_cal, b["Z_un_test_set"])
    U_sc_live_rd = _rd("scaled_uni_live_ridge", b["Z_un_cal_live"], y_cal, b["Z_un_test_live"])
    U_sc_stat_rd = _rd("scaled_uni_stat_ridge", b["Z_un_cal_stat"], y_cal, b["Z_un_test_stat"])
    U_sc_dual_live_rd = _rd("scaled_dual_live_ridge", b["Z_dual_cal_live"], y_cal, b["Z_dual_test_live"])
    U_sc_live_nw15 = fit_spherical_nw_simplex(b["Z_un_cal_live"].astype(np.float64), y_cal, b["Z_un_test_live"].astype(np.float64), k=15, tau=0.08)

    U_sc_raw_st, _ = fit_stiefel_unit_simplex(b["Xuni_cal"].astype(np.float64), y_cal, b["Xuni_test"].astype(np.float64))
    U_sc_raw_rd = _rd("scaled_uni_raw_ridge", b["Xuni_cal"], y_cal, b["Xuni_test"])
    U_sc_bb_rd = _rd("scaled_bb_only_ridge", b["Xbb_cal"], y_cal, b["Xbb_test"])
    U_sc_ph_rd = _rd("scaled_phys_only_ridge", b["Xph_cal"], y_cal, b["Xph_test"])
    U_sc_el_rd = _rd("scaled_elem5d_ridge", b["Xel_cal"], y_cal, b["Xel_test"])
    U_sc_bk_rd = _rd("scaled_bulk4d_ridge", b["Xbk_cal"], y_cal, b["Xbk_test"])
    U_sc_aa_rd = _rd("scaled_aacomp20d_ridge", b["Xaa_cal"], y_cal, b["Xaa_test"])

    rng = np.random.default_rng(SEED + 99)
    U_shuf = _rd("shuf_scaled", b["Z_un_cal_live"], y_cal[rng.permutation(len(y_cal))], b["Z_un_test_live"])
    R_cyc = 0.75 * (V_SIMPLEX.T @ V_SIMPLEX[[1, 2, 3, 0]])
    U_swapped = U_sc_live_rd @ R_cyc
    U_oracle = V_SIMPLEX[y_test]

    arms = {
        "unpatched": np.zeros_like(U_oracle),
        "small160_bb_stief": U_s160_bb_st,
        "small160_uni_raw_stief": U_s160_un_st,
        "small160_uni_raw_ridge": U_s160_un_rd,
        "small160_uni_set_stief": U_s160_set_st,
        "scaled_uni_set_stief": U_sc_set_st,
        "scaled_uni_live_stief": U_sc_live_st,
        "scaled_uni_stat_stief": U_sc_stat_st,
        "scaled_uni_set_ridge": U_sc_set_rd,
        "scaled_uni_live_ridge": U_sc_live_rd,
        "scaled_uni_stat_ridge": U_sc_stat_rd,
        "scaled_dual_live_ridge": U_sc_dual_live_rd,
        "scaled_uni_live_nw15": U_sc_live_nw15,
        "scaled_uni_raw_stief": U_sc_raw_st,
        "scaled_uni_raw_ridge": U_sc_raw_rd,
        "scaled_bb_only_ridge": U_sc_bb_rd,
        "scaled_phys_only_ridge": U_sc_ph_rd,
        "scaled_elem5d_ridge": U_sc_el_rd,
        "scaled_bulk4d_ridge": U_sc_bk_rd,
        "scaled_aacomp20d_ridge": U_sc_aa_rd,
        "swapped_scaled": U_swapped,
        "shuf_scaled": U_shuf,
        "oracle_4": U_oracle,
    }
    st_meta["cv5_ridge_log"] = cv_log
    return arms, st_meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="Run locally on MPS/CPU using repo paths")
    ap.add_argument("--models", type=str, default="", help="Comma-separated HF model repos")
    args = ap.parse_args()

    t0 = time.time()
    if args.local:
        root_dir = Path(__file__).resolve().parents[2]
        in_dir = root_dir / "results" / "protein_scaled_manifold"
        out_dir = in_dir
    else:
        in_dir = IN_DIR
        out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        dev_name = f"{torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB)"
        default_models = (
            ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "allenai/OLMo-2-1124-7B-Instruct"]
            if vram_gb >= 20.0
            else ["Qwen/Qwen2.5-3B-Instruct"]
        )
        gen_bs = 40 if vram_gb >= 35.0 else 24
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        model_dtype = torch.bfloat16
        dev_name = "Apple Silicon MPS (64 GB unified)"
        default_models = ["Qwen/Qwen2.5-3B-Instruct"]
        gen_bs = 24
    else:
        device = torch.device("cpu")
        model_dtype = torch.float32
        dev_name = "CPU"
        default_models = ["Qwen/Qwen2.5-3B-Instruct"]
        gen_bs = 12

    model_list = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else default_models
    print(f"[PROT-P04 Stage 2] Device: {dev_name}, dtype={model_dtype} | models={model_list} | gen_bs={gen_bs}", flush=True)

    meta = json.loads((in_dir / "scaled_cohort_metadata.json").read_text())
    test_recs = meta["test_records"]
    seal_audit = meta["seal_audit"]
    b = dict(np.load(in_dir / "scaled_physfield_bundle.npz"))
    y_cal = b["y_cal"].astype(int)
    y_test = b["y_test"].astype(int)
    reg_test = np.array([r["test_regime"] for r in test_recs])

    # Exact same 120-protein held-out panel as PROT-P03 (ALL 40 RemHom + 80 balanced UnseenSF, 20/class!)
    rem_pos = np.where(reg_test == "twilight_remote_homolog")[0].tolist()
    uns_pos = []
    for c in range(4):
        uns_pos.extend(np.where((y_test == c) & (reg_test == "unseen_superfamily"))[0][:20].tolist())
    panel_pos = np.array(rem_pos + uns_pos, dtype=int)
    y_panel = y_test[panel_pos]
    m_rem = np.arange(len(panel_pos)) < len(rem_pos)
    m_uns = ~m_rem
    print(f"[Panel] N_cal={len(y_cal)} -> Locked TEST panel n={len(panel_pos)} (RemHom={int(m_rem.sum())}, UnseenSF={int(m_uns.sum())})", flush=True)

    arms, stief_meta = build_arms_from_bundle(b, y_cal, y_test)

    # First pass: generate & rubric-grade + self-judge per model (keeping generated texts for cross-model judging!)
    per_model_results = {}
    all_model_texts: dict[str, dict[str, list[str]]] = {}

    for repo in model_list:
        tm = time.time()
        print(f"\n==================== LOADING {repo} ====================", flush=True)
        tok = AutoTokenizer.from_pretrained(repo)
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(repo, dtype=model_dtype).to(device)
        mdl.eval()
        steer_band = compute_depth_layers(int(mdl.config.num_hidden_layers))
        print(f"[Model] {repo} ({mdl.config.num_hidden_layers}L, band={steer_band})", flush=True)

        atlas = build_writing_concept_atlas(mdl, tok, steer_band, device)
        prompt_str = format_chat_prompt(tok, BLIND_WRITE_USER)
        alpha, oracle_log = calibrate_oracle_alpha(mdl, tok, prompt_str, atlas, device)

        arm_texts: dict[str, list[str]] = {}
        rubric_res: dict[str, dict] = {}
        judge_res: dict[str, dict] = {}
        rub_arrs: dict[str, np.ndarray] = {}
        jdg_arrs: dict[str, np.ndarray] = {}

        for aname, U_full in arms.items():
            if aname == "unpatched":
                t0_txt = generate_steered_batch(mdl, tok, prompt_str, atlas, np.zeros((1, 3)), alpha=0.0, device=device, max_new_tokens=90)[0]
                txts = [t0_txt] * len(panel_pos)
            else:
                U_sub = U_full[panel_pos]
                txts = []
                for bi in range(0, len(panel_pos), gen_bs):
                    txts.extend(generate_steered_batch(mdl, tok, prompt_str, atlas, U_sub[bi : bi + gen_bs], alpha=alpha, device=device, max_new_tokens=90))
            arm_texts[aname] = txts

            gs = [grade_text_rubric(t) for t in txts]
            p_rub = np.array([g["pred"] for g in gs], dtype=int)
            a_rub = (p_rub == y_panel).astype(np.float64)
            rub_arrs[aname] = a_rub
            rubric_res[aname] = {
                "all120_acc": float(np.mean(a_rub)),
                "remhom40_acc": float(np.mean(a_rub[m_rem])),
                "unseensf80_acc": float(np.mean(a_rub[m_uns])),
                "unseensf_per_class": [float(np.mean(p_rub[m_uns & (y_panel == c)] == c)) for c in range(4)],
                "remhom_per_class": [float(np.mean(p_rub[m_rem & (y_panel == c)] == c)) for c in range(4)],
                "all120_per_class": [float(np.mean(p_rub[y_panel == c] == c)) for c in range(4)],
                "unclear_frac": float(np.mean(p_rub == -1)),
                "fluent_frac": float(np.mean([g["fluent"] for g in gs])),
            }

            p_jdg = np.array(run_blind_judge(mdl, tok, txts, device, batch_size=24), dtype=int)
            a_jdg = (p_jdg == y_panel).astype(np.float64)
            jdg_arrs[aname] = a_jdg
            judge_res[aname] = {
                "all120_acc": float(np.mean(a_jdg)),
                "remhom40_acc": float(np.mean(a_jdg[m_rem])),
                "unseensf80_acc": float(np.mean(a_jdg[m_uns])),
                "unseensf_per_class": [float(np.mean(p_jdg[m_uns & (y_panel == c)] == c)) for c in range(4)],
                "remhom_per_class": [float(np.mean(p_jdg[m_rem & (y_panel == c)] == c)) for c in range(4)],
                "all120_per_class": [float(np.mean(p_jdg[y_panel == c] == c)) for c in range(4)],
                "unclear_frac": float(np.mean(p_jdg == -1)),
            }

            rr, jr = rubric_res[aname], judge_res[aname]
            upc = "/".join(f"{100*x:.0f}" for x in rr["unseensf_per_class"])
            rpc = "/".join(f"{100*x:.0f}" for x in rr["remhom_per_class"])
            print(
                f"  {aname:23s} | RUB All={100*rr['all120_acc']:4.1f}% Rem={100*rr['remhom40_acc']:4.1f}% [{rpc}] Uns={100*rr['unseensf80_acc']:4.1f}% [{upc}] | "
                f"JDG All={100*jr['all120_acc']:4.1f}% Rem={100*jr['remhom40_acc']:4.1f}% Uns={100*jr['unseensf80_acc']:4.1f}% | flu={100*rr['fluent_frac']:4.0f}%",
                flush=True,
            )

        # Paired Holm-Bonferroni tests comparing SCALED arms vs SMALL-160 and vs ALL controls!
        comp_keys = [
            "small160_bb_stief",
            "small160_uni_raw_stief",
            "small160_uni_set_stief",
            "scaled_bb_only_ridge",
            "scaled_elem5d_ridge",
            "scaled_bulk4d_ridge",
            "scaled_aacomp20d_ridge",
            "swapped_scaled",
            "shuf_scaled",
            "unpatched",
        ]
        paired_out = {}
        for primary_arm in (
            "scaled_uni_live_ridge",
            "scaled_uni_set_ridge",
            "scaled_uni_live_stief",
            "scaled_uni_raw_ridge",
            "scaled_uni_live_nw15",
            "scaled_dual_live_ridge",
        ):
            paired_out[primary_arm] = {}
            for split_tag, mask in [("all120", np.ones(len(panel_pos), dtype=bool)), ("unseensf80", m_uns), ("remhom40", m_rem)]:
                stats_r, stats_j = {}, {}
                pr, pj = [], []
                for ck in comp_keys:
                    sr = cluster_paired_test(rub_arrs[primary_arm][mask], rub_arrs[ck][mask], seed=det_seed(repo, primary_arm, split_tag, "rub", ck))
                    sj = cluster_paired_test(jdg_arrs[primary_arm][mask], jdg_arrs[ck][mask], seed=det_seed(repo, primary_arm, split_tag, "jdg", ck))
                    stats_r[ck], stats_j[ck] = sr, sj
                    pr.append(sr["p_two_sided"])
                    pj.append(sj["p_two_sided"])
                for ck, pa in zip(comp_keys, holm_adjust(pr)):
                    stats_r[ck]["p_holm"] = pa
                for ck, pa in zip(comp_keys, holm_adjust(pj)):
                    stats_j[ck]["p_holm"] = pa
                paired_out[primary_arm][split_tag] = {"rubric": stats_r, "judge": stats_j}

        # Showcase proteins where Small-160 Settled Sphere MISSED and Scaled Living-Lattice Sphere SUCCEEDED!
        scale_flips = []
        for li in range(len(panel_pos)):
            rec = test_recs[int(panel_pos[li])]
            yt = int(y_panel[li])
            p_s160 = grade_text_rubric(arm_texts["small160_uni_set_stief"][li])["pred"]
            p_sliv = grade_text_rubric(arm_texts["scaled_uni_live_ridge"][li])["pred"]
            p_snw = grade_text_rubric(arm_texts["scaled_uni_live_nw15"][li])["pred"]
            if p_s160 != yt and (p_sliv == yt or p_snw == yt):
                scale_flips.append({
                    "pdb_id": rec["pdb_id"],
                    "bio_name": rec["bio_name"],
                    "true_func": rec["func_key"],
                    "regime": rec["test_regime"],
                    "scop_class": rec["scop_class"],
                    "superfamily_id": rec["superfamily_id"],
                    "small160_pred": p_s160,
                    "scaled_live_ridge_pred": p_sliv,
                    "scaled_live_nw15_pred": p_snw,
                    "small160_text": arm_texts["small160_uni_set_stief"][li],
                    "scaled_live_ridge_text": arm_texts["scaled_uni_live_ridge"][li],
                    "scaled_live_nw15_text": arm_texts["scaled_uni_live_nw15"][li],
                    "swapped_text": arm_texts["swapped_scaled"][li],
                })
        print(f"  [Scaling Flips ({repo})] {len(scale_flips)} proteins flipped from MISS (N_cal=160 sphere) -> HIT (Scaled N_cal={len(y_cal)} Living Sphere)!", flush=True)
        for row in scale_flips[:6]:
            print(f"    [{row['regime']:23s} | {row['true_func']:21s}] {row['pdb_id']} ({row['bio_name'][:38]})")
            print(f"      S160 (miss={row['small160_pred']}): {row['small160_text'][:140]}")
            win_t = row["scaled_live_ridge_text"] if row["scaled_live_ridge_pred"] == FUNC_KEYS.index(row["true_func"]) else row["scaled_live_nw15_text"]
            print(f"      SCALED LIVE: {win_t[:160]}")

        all_model_texts[repo] = arm_texts
        per_model_results[repo] = {
            "model_repo": repo,
            "steer_band": steer_band,
            "alpha_locked": alpha,
            "oracle_calibration": oracle_log,
            "rubric_results": rubric_res,
            "judge_results": judge_res,
            "paired_tests": paired_out,
            "scaling_flips": scale_flips,
            "elapsed_sec": float(time.time() - tm),
        }

        del mdl, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # Cross-model blind judging if >=2 distinct models ran (e.g. Qwen2.5-7B judges OLMo-2-7B & vice versa!)
    cross_judge = {}
    if len(model_list) >= 2:
        # Use strongest Qwen model to judge non-Qwen models, and non-Qwen model to judge Qwen models!
        qwen_judge = next((m for m in reversed(model_list) if "Qwen" in m), model_list[0])
        other_judge = next((m for m in model_list if m != qwen_judge), None)
        judge_pairs = []
        for target_m in model_list:
            jm = other_judge if target_m == qwen_judge else qwen_judge
            if jm and jm != target_m:
                judge_pairs.append((jm, target_m))
        by_judge: dict[str, list[str]] = {}
        for jm, tm in judge_pairs:
            by_judge.setdefault(jm, []).append(tm)
        for jm, targets in by_judge.items():
            print(f"\n[Cross-Judge] Loading {jm} to blind-judge anonymized outputs of {targets}...", flush=True)
            tok = AutoTokenizer.from_pretrained(jm)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mdl = AutoModelForCausalLM.from_pretrained(jm, dtype=model_dtype).to(device)
            mdl.eval()
            for tm in targets:
                cj_arm = {}
                for aname, txts in all_model_texts[tm].items():
                    pj = np.array(run_blind_judge(mdl, tok, txts, device, batch_size=24), dtype=int)
                    aj = (pj == y_panel).astype(np.float64)
                    cj_arm[aname] = {
                        "all120_acc": float(np.mean(aj)),
                        "remhom40_acc": float(np.mean(aj[m_rem])),
                        "unseensf80_acc": float(np.mean(aj[m_uns])),
                        "unseensf_per_class": [float(np.mean(pj[m_uns & (y_panel == c)] == c)) for c in range(4)],
                        "unclear_frac": float(np.mean(pj == -1)),
                    }
                cross_judge[f"{jm}_judging_{tm}"] = cj_arm
                r_liv = cj_arm["scaled_uni_live_ridge"]
                r_raw = cj_arm["scaled_uni_raw_ridge"]
                print(
                    f"  Cross-Judge {jm} -> {tm}: LiveSphere All={100*r_liv['all120_acc']:.1f}% Rem={100*r_liv['remhom40_acc']:.1f}% Uns={100*r_liv['unseensf80_acc']:.1f}% | "
                    f"Raw All={100*r_raw['all120_acc']:.1f}% Uns={100*r_raw['unseensf80_acc']:.1f}%",
                    flush=True,
                )
            del mdl, tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    out_payload = {
        "experiment": "PROT-P04 Stage 2 — Scaled Calibration Pool Blind Natural Biological Writing",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "device": dev_name,
        "seal_audit": seal_audit,
        "stiefel_meta": stief_meta,
        "panel_counts": {"total": len(panel_pos), "remhom": int(m_rem.sum()), "unseensf": int(m_uns.sum())},
        "models": per_model_results,
        "cross_model_judge": cross_judge,
        "elapsed_sec": float(time.time() - t0),
    }
    out_path = out_dir / "stage2_scaled_writing_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\n[Done] PROT-P04 Stage 2 saved to {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
