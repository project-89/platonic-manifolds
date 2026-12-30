#!/usr/bin/env python3
"""PROT-P03 Stage 2 (Fast GPU Natural Writing): Does Pure-Physics 3D Surface Electrostatics,
Hydrophobicity & Cleft Chemistry Unlock Blind Natural Functional Writing on UNRELATED FOLDS (UnseenSF)?

Directly compares head-to-head on frozen Qwen/Qwen2.5-3B-Instruct (or Qwen2.5-7B-Instruct on >=20GB GPU)
across 120 held-out <28%-seq-id PDB proteins (40 RemHom + 80 balanced UnseenSF, 20/class):
  1. unpatched                : Blind default (zero protein input)
  2. backbone_only_settled    : PROT-P02 bare C-alpha backbone baseline (no side-chain physics)
  3. elem_comp_5d_nonspatial  : Global {C_hyd, Polar, Cat_N, Ani_O, S} counts ONLY (zero 3D layout!)
  4. physfield3d_only_raw     : Pure 3D Debye-Huckel electrostatics + hydrophobic + cleft + ring fields (ZERO backbone torsion!)
  5. unified3d_raw            : Pure-physics 527D unit-sphere (Backbone + 3D Electrostatic/Hydrophobic/Cleft fields)
  6. unified3d_settled        : ZeroNN Coherence-Capital settled sphere (k=35)
  7. unified3d_live           : ZeroNN Coherence-Capital + Live Bessel CLR (dK/dt != 0)
  8. unified3d_static         : Static spectral baseline (dK/dt = 0)
  9. bulk4d_stiefel           : Size/Rg/compactness control
 10. aacomp20d_stiefel        : 20D amino-acid frequency control (zero 3D positions)
 11. swapped_unified_live     : Cyclic wrong-job swap (must invert sharply!)
 12. shuf_unified             : Label-shuffled negative control
 13. oracle_4                 : Pure-English oracle ceiling

Every non-zero arm maps strictly via zero-stretch Stiefel isometry V in St(3, D) (V^T V = I_3,
all singular values == 1.0) normalized identically onto the unit simplex sphere S^2 (||u|| == 1.0,
matching exact pure-English oracle radius) so all 4 biological jobs speak at uniform strength.
Includes BOTH strict negation-safe rubric grading (Grader A) AND blind zero-shot semantic judging
by Qwen itself (on anonymized paragraphs stripped of all labels/arm IDs) + paired Holm-Bonferroni CIs!
"""
from __future__ import annotations

import gc
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 20261231
IN_DIR = Path("/content/prot_p03_in")
OUT_DIR = Path("/content/prot_p03_out")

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
        r"\b(electron transfer|electron transport|redox|oxidation[- ]reduction|heme|haem|oxygen[- ]binding|oxygen transport|"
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
    """Strict Stiefel isometry V in St(3, D) (V^T V = I_3, all svals == 1.0) projected onto unit simplex S^2!"""
    Y_cal = V_SIMPLEX[y_cal]
    mu = Z_cal.mean(axis=0, keepdims=True)
    Zc, Zt = Z_cal - mu, Z_test - mu
    U_s, _, Vt_s = np.linalg.svd(Zc.T @ Y_cal, full_matrices=False)
    V = U_s[:, :3] @ Vt_s[:3, :]
    orth_err = float(np.max(np.abs(V.T @ V - np.eye(3))))
    assert orth_err < 1e-10
    U_t = Zt @ V
    # Identical unit-sphere normalization onto S^2 (||u|| == 1.0, matching exact oracle vertex radius!)
    U_t = U_t / np.maximum(np.linalg.norm(U_t, axis=1, keepdims=True), 1e-12)
    return U_t, {"orth_err": orth_err, "unit_sphere_norm": True}


def fit_ridge_unit_simplex(Z_cal: np.ndarray, y_cal: np.ndarray, Z_test: np.ndarray, lam: float = 1.0) -> np.ndarray:
    Y_cal = V_SIMPLEX[y_cal]
    mu = Z_cal.mean(axis=0, keepdims=True)
    Zc, Zt = Z_cal - mu, Z_test - mu
    W = np.linalg.solve(Zc.T @ Zc + lam * np.eye(Zc.shape[1]), Zc.T @ Y_cal)
    U_t = Zt @ W
    return U_t / np.maximum(np.linalg.norm(U_t, axis=1, keepdims=True), 1e-12)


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


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="Run locally on MPS/CPU using repo paths")
    ap.add_argument("--model", type=str, default="", help="Override HF model repo")
    args = ap.parse_args()

    t0 = time.time()
    if args.local:
        root_dir = Path(__file__).resolve().parents[2]
        in_func = root_dir / "results" / "protein_func_manifold"
        in_phys = root_dir / "results" / "protein_physfield_manifold"
        out_dir = in_phys
    else:
        in_func = IN_DIR
        in_phys = IN_DIR
        out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        dev_name = f"{torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB)"
        repo = args.model or ("Qwen/Qwen2.5-7B-Instruct" if vram_gb >= 20.0 else "Qwen/Qwen2.5-3B-Instruct")
        gen_bs = 24 if vram_gb >= 35.0 else 20
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        model_dtype = torch.bfloat16
        dev_name = "Apple Silicon MPS (64 GB unified)"
        repo = args.model or "Qwen/Qwen2.5-3B-Instruct"
        gen_bs = 24
    else:
        device = torch.device("cpu")
        model_dtype = torch.float32
        dev_name = "CPU"
        repo = args.model or "Qwen/Qwen2.5-3B-Instruct"
        gen_bs = 12

    print(f"[PROT-P03] Device: {dev_name}, dtype={model_dtype} | model={repo} | gen_bs={gen_bs}", flush=True)

    records = json.loads((in_func / "cohort_metadata.json").read_text())
    b_p02 = dict(np.load(in_func / "protein_func_bundle.npz"))
    b_p03 = dict(np.load(in_phys / "protein_physfield_bundle.npz"))

    cal_idx = b_p03["cal_idx"]
    test_idx = b_p03["test_idx"]
    y_all = b_p03["y_all"]
    y_cal, y_test = y_all[cal_idx], y_all[test_idx]
    reg_test = np.array([records[i]["test_regime"] for i in test_idx])

    # Evaluate on 120 held-out <28%-seq-id test proteins: ALL 40 RemHom + 80 balanced UnseenSF (20/class)!
    rem_pos = np.where(reg_test == "twilight_remote_homolog")[0].tolist()
    uns_pos = []
    for c in range(4):
        uns_pos.extend(np.where((y_test == c) & (reg_test == "unseen_superfamily"))[0][:20].tolist())
    panel_pos = np.array(rem_pos + uns_pos, dtype=int)
    y_panel = y_test[panel_pos]
    m_rem = np.arange(len(panel_pos)) < len(rem_pos)
    m_uns = ~m_rem
    print(f"[Panel] n={len(panel_pos)} held-out proteins: RemHom(<28%)={int(m_rem.sum())}, UnseenSF={int(m_uns.sum())} (20/class)", flush=True)

    # Fit strict zero-stretch Stiefel isometries (all unit-normalized identically onto S^2!)
    U_bb_p02, _ = fit_stiefel_unit_simplex(b_p02["Z_cal_settled"].astype(np.float64), y_cal, b_p02["Z_test_settled"].astype(np.float64))
    U_elem5, _ = fit_stiefel_unit_simplex(b_p03["Xel_cal_u"].astype(np.float64), y_cal, b_p03["Xel_test_u"].astype(np.float64))
    U_phys_raw, _ = fit_stiefel_unit_simplex(b_p03["Xph_cal_u"].astype(np.float64), y_cal, b_p03["Xph_test_u"].astype(np.float64))
    U_phys_set, _ = fit_stiefel_unit_simplex(b_p03["Z_ph_cal_settled"].astype(np.float64), y_cal, b_p03["Z_ph_test_settled"].astype(np.float64))
    U_uni_raw_stief, stief_meta = fit_stiefel_unit_simplex(b_p03["X3_cal_u"].astype(np.float64), y_cal, b_p03["X3_test_u"].astype(np.float64))
    U_uni_raw_ridge = fit_ridge_unit_simplex(b_p03["X3_cal_u"].astype(np.float64), y_cal, b_p03["X3_test_u"].astype(np.float64), lam=1.0)
    U_uni_set, _ = fit_stiefel_unit_simplex(b_p03["Z_dense_un_cal_set"].astype(np.float64), y_cal, b_p03["Z_dense_un_test_set"].astype(np.float64))
    U_uni_live, _ = fit_stiefel_unit_simplex(b_p03["Z_dense_un_cal_live"].astype(np.float64), y_cal, b_p03["Z_dense_un_test_live"].astype(np.float64))
    U_dual_stat, _ = fit_stiefel_unit_simplex(b_p03["Z_cal_static"].astype(np.float64), y_cal, b_p03["Z_test_static"].astype(np.float64))
    U_bulk, _ = fit_stiefel_unit_simplex(b_p03["Xb_cal_u"].astype(np.float64), y_cal, b_p03["Xb_test_u"].astype(np.float64))
    U_aa, _ = fit_stiefel_unit_simplex(b_p03["Xa_cal_u"].astype(np.float64), y_cal, b_p03["Xa_test_u"].astype(np.float64))

    rng = np.random.default_rng(SEED + 55)
    U_shuf, _ = fit_stiefel_unit_simplex(b_p03["X3_cal_u"].astype(np.float64), y_cal[rng.permutation(len(y_cal))], b_p03["X3_test_u"].astype(np.float64))
    R_cyc = 0.75 * (V_SIMPLEX.T @ V_SIMPLEX[[1, 2, 3, 0]])
    U_swapped = U_uni_raw_stief @ R_cyc
    U_oracle = V_SIMPLEX[y_test]

    arms = {
        "unpatched": np.zeros_like(U_oracle),
        "backbone_only_p02": U_bb_p02,
        "elem_comp_5d": U_elem5,
        "physfield3d_only_raw": U_phys_raw,
        "physfield3d_settled": U_phys_set,
        "unified3d_raw_stiefel": U_uni_raw_stief,
        "unified3d_raw_ridge": U_uni_raw_ridge,
        "unified3d_settled": U_uni_set,
        "unified3d_live": U_uni_live,
        "dual3d_static": U_dual_stat,
        "bulk4d_stiefel": U_bulk,
        "aacomp20d_stiefel": U_aa,
        "swapped_unified": U_swapped,
        "shuf_unified": U_shuf,
        "oracle_4": U_oracle,
    }

    tok = AutoTokenizer.from_pretrained(repo)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(repo, dtype=model_dtype).to(device)
    mdl.eval()
    steer_band = compute_depth_layers(int(mdl.config.num_hidden_layers))
    print(f"[Model] Loaded {repo} ({mdl.config.num_hidden_layers}L, band={steer_band})", flush=True)

    atlas = build_writing_concept_atlas(mdl, tok, steer_band, device)
    prompt_str = format_chat_prompt(tok, BLIND_WRITE_USER)
    alpha, oracle_log = calibrate_oracle_alpha(mdl, tok, prompt_str, atlas, device)

    arm_texts: dict[str, list[str]] = {}
    rubric_res: dict[str, dict] = {}
    judge_res: dict[str, dict] = {}
    rub_arrs: dict[str, np.ndarray] = {}
    jdg_arrs: dict[str, np.ndarray] = {}

    print(f"\n=== GENERATING & GRADING NATURAL MULTI-SENTENCE PROSE (n=120: 40 RemHom + 80 UnseenSF) ===", flush=True)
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

        # Grader A: Strict negation-safe rubric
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
            "unclear_frac": float(np.mean(p_rub == -1)),
            "fluent_frac": float(np.mean([g["fluent"] for g in gs])),
        }

        # Grader B: Blind zero-shot semantic judge (anonymized paragraphs!)
        p_jdg = np.array(run_blind_judge(mdl, tok, txts, device, batch_size=24), dtype=int)
        a_jdg = (p_jdg == y_panel).astype(np.float64)
        jdg_arrs[aname] = a_jdg
        judge_res[aname] = {
            "all120_acc": float(np.mean(a_jdg)),
            "remhom40_acc": float(np.mean(a_jdg[m_rem])),
            "unseensf80_acc": float(np.mean(a_jdg[m_uns])),
            "unseensf_per_class": [float(np.mean(p_jdg[m_uns & (y_panel == c)] == c)) for c in range(4)],
            "unclear_frac": float(np.mean(p_jdg == -1)),
        }

        rr = rubric_res[aname]
        jr = judge_res[aname]
        upc = "/".join(f"{100*x:.0f}" for x in rr["unseensf_per_class"])
        print(
            f"  {aname:22s} | RUB: All={100*rr['all120_acc']:4.1f}% Rem40={100*rr['remhom40_acc']:4.1f}% Uns80={100*rr['unseensf80_acc']:4.1f}% [{upc}] | "
            f"JDG: All={100*jr['all120_acc']:4.1f}% Rem40={100*jr['remhom40_acc']:4.1f}% Uns80={100*jr['unseensf80_acc']:4.1f}% | flu={100*rr['fluent_frac']:4.0f}%",
            flush=True,
        )

    # Paired Holm-Bonferroni tests on UnseenSF80 AND All120: unified3d_raw_stiefel & unified3d_raw_ridge vs controls!
    comp_keys = ["backbone_only_p02", "elem_comp_5d", "bulk4d_stiefel", "aacomp20d_stiefel", "swapped_unified", "shuf_unified", "unpatched"]
    paired_out = {}
    for primary_arm in ("unified3d_raw_stiefel", "unified3d_raw_ridge", "physfield3d_only_raw"):
        paired_out[primary_arm] = {}
        for split_tag, mask in [("unseensf80", m_uns), ("all120", np.ones(len(panel_pos), dtype=bool)), ("remhom40", m_rem)]:
            stats_r, stats_j = {}, {}
            pr, pj = [], []
            for ck in comp_keys:
                sr = cluster_paired_test(rub_arrs[primary_arm][mask], rub_arrs[ck][mask], seed=det_seed(primary_arm, split_tag, "rub", ck))
                sj = cluster_paired_test(jdg_arrs[primary_arm][mask], jdg_arrs[ck][mask], seed=det_seed(primary_arm, split_tag, "jdg", ck))
                stats_r[ck], stats_j[ck] = sr, sj
                pr.append(sr["p_two_sided"])
                pj.append(sj["p_two_sided"])
            for ck, pa in zip(comp_keys, holm_adjust(pr)):
                stats_r[ck]["p_holm"] = pa
            for ck, pa in zip(comp_keys, holm_adjust(pj)):
                stats_j[ck]["p_holm"] = pa
            paired_out[primary_arm][split_tag] = {"rubric": stats_r, "judge": stats_j}

    # Showcase UnseenSF transcripts where BackboneOnly MISSED (or failed) and Unified3D (with pure-physics electrostatics!) SUCCEEDED!
    unseen_flips = []
    for li in range(len(rem_pos), len(panel_pos)):
        gi = int(test_idx[panel_pos[li]])
        rec = records[gi]
        y_true = int(y_panel[li])
        bb_pred = grade_text_rubric(arm_texts["backbone_only_p02"][li])["pred"]
        un_pred = grade_text_rubric(arm_texts["unified3d_raw_stiefel"][li])["pred"]
        rd_pred = grade_text_rubric(arm_texts["unified3d_raw_ridge"][li])["pred"]
        if bb_pred != y_true and (un_pred == y_true or rd_pred == y_true):
            unseen_flips.append({
                "pdb_id": rec["pdb_id"],
                "bio_name": rec["bio_name"],
                "true_func": rec["func_key"],
                "scop_class": rec["scop_class"],
                "superfamily_name": rec["superfamily_name"],
                "backbone_only_pred": bb_pred,
                "unified_stiefel_pred": un_pred,
                "unified_ridge_pred": rd_pred,
                "backbone_only_text": arm_texts["backbone_only_p02"][li],
                "unified_stiefel_text": arm_texts["unified3d_raw_stiefel"][li],
                "unified_ridge_text": arm_texts["unified3d_raw_ridge"][li],
                "swapped_text": arm_texts["swapped_unified"][li],
            })

    print(f"\n[UnseenSF Flips] Found {len(unseen_flips)} completely unrelated-fold proteins where BackboneOnly MISSED and Pure-Physics 3D Fields SUCCEEDED!", flush=True)
    for row in unseen_flips[:8]:
        print(f"  [FLIP {row['true_func']:22s}] {row['pdb_id']} ({row['bio_name'][:42]} | {row['scop_class']})")
        print(f"    BB-ONLY (miss={row['backbone_only_pred']}): {row['backbone_only_text'][:160]}")
        best_txt = row["unified_stiefel_text"] if row["unified_stiefel_pred"] == FUNC_KEYS.index(row["true_func"]) else row["unified_ridge_text"]
        print(f"    +PHYS3D (HIT!): {best_txt[:180]}")

    out_payload = {
        "experiment": "PROT-P03 Stage 2 — Pure-Physics 3D Surface Electrostatics/Hydrophobicity/Cleft Natural Writing on UnseenSF & RemHom",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "model_repo": repo,
        "steer_band": steer_band,
        "alpha_locked": alpha,
        "oracle_calibration": oracle_log,
        "stiefel_meta": stief_meta,
        "panel_counts": {"total": len(panel_pos), "remhom": int(m_rem.sum()), "unseensf": int(m_uns.sum())},
        "rubric_results": rubric_res,
        "judge_results": judge_res,
        "paired_tests": paired_out,
        "unseen_sf_flips": unseen_flips,
        "elapsed_sec": float(time.time() - t0),
    }
    out_path = out_dir / "stage2_physfield_writing_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\n[Done] PROT-P03 Stage 2 saved to {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
