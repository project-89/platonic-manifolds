#!/usr/bin/env python3
"""
Reusable Pure-NumPy Quarantined Static Fluency Verbalizer for `Qwen/Qwen2.5-0.5B`
coupled strictly through Lean `Edge 23` 128-Fiber Vertical Gauge Conservation (`qwen25_numpy_adapter.py`).

Core Philosophy & Epistemic Boundary:
  - "No AI, No Neural Networks in the Brain Prior / Coupler / Oscillator / Sync / Diffusion / CLR Latch."
  - `FrozenQwen25ManifoldAdapter` is strictly a **frozen static (`dK/dt = 0`) invariant-manifold
    fluency verbalizer** loaded offline from `model.safetensors` (`BF16 -> float32` in pure NumPy)
    with **ZERO `torch`**, **ZERO `transformers`**, **ZERO fine-tuning/gradients**, **ZERO bare `assert`**,
    and **ZERO workstation paths/usernames**.
  - Pure-Physics `Edge 23` 128-Fiber Coupling (ZERO NN training, ZERO test leakage):
      * Maps `Qwen2.5`'s exact space-prefixed lowercase English open-class tokens (`Ġword`) directly
        onto `Wave 14A`'s pure-physics 50K spectral atlas (`E_tok_r16`, 16D Wiener-weighted semantic
        manifold) and `Wave 14A`'s exact 128 vertical syntactic fibers (`layout_128`).
      * Every `Qwen2.5` token outside that mapped open-class set stays strictly in frozen Fiber 0
        (zero steering torque, pointwise `q(v) == p(v)`), mathematically guaranteeing
        `max_skeleton_kl < 1e-12` and `max_fiber_marginal_err < 1e-12` identically to `Edge 23`.
  - Apples-to-apples decoding parity with `FrozenGPT2ManifoldAdapter` and `Wave14AFiberGaugeBrainVoice`:
      * Exact `k7.solve_fiber_gauge_kl_budget_batched` (`budget_mode="open_scaled"`);
      * Per-row z-scored & `[-4.0, 4.5]`-clipped open-class semantic energies;
      * `Edge 20b/c` Strike Depression (`strike_u=0.65, strike_alpha=0.12`);
      * `beam_width=2` length-normalized least-action search, `markup_ban`, repeat/period guards,
        `k6._HANGING_END_WORDS` cleanup, and strictly winning-trajectory telemetry.
  - Designed for direct reuse by `Pilot K10c` AND `muse_studio/`.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import run_pilot_k6_wave14a_asymmetric_brain_language as k6
import run_pilot_k7_fiber_gauge_fluent_brain_voice as k7


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[QWEN25_NUMPY_ADAPTER FAIL-CLOSED] {msg}")


def _unit_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def _bytes_to_unicode() -> Dict[int, str]:
    """Exact GPT-2 / Qwen2 ByteLevel BPE byte-to-unicode bijection."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def resolve_qwen25_snapshot_dir(
    model_dir: Optional[Path] = None,
    repo_slug: str = "models--Qwen--Qwen2.5-0.5B",
) -> Path:
    """
    Locate a cached local offline `Qwen/Qwen2.5-0.5B` snapshot directory containing
    `config.json`, `tokenizer.json`, and `model.safetensors` without hardcoding host paths.
    """
    if model_dir is not None:
        p = Path(model_dir)
        _check(
            (p / "config.json").is_file()
            and (p / "tokenizer.json").is_file()
            and (p / "model.safetensors").is_file(),
            "Specified Qwen2.5 model_dir is missing config.json, tokenizer.json, or model.safetensors",
        )
        return p

    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    snap_root = hf_home / "hub" / repo_slug / "snapshots"
    snaps = (
        sorted(
            [
                p
                for p in snap_root.iterdir()
                if p.is_dir()
                and (p / "config.json").is_file()
                and (p / "tokenizer.json").is_file()
                and (p / "model.safetensors").is_file()
            ]
        )
        if snap_root.exists()
        else []
    )
    _check(
        len(snaps) > 0,
        f"Local offline HuggingFace cache snapshot for {repo_slug} not found!",
    )
    return snaps[-1]


def load_safetensors_bf16_as_f32_numpy(path: Path) -> Dict[str, np.ndarray]:
    """
    Pure-NumPy safetensors reader supporting `BF16`, `F16`, and `F32` tensors with
    ZERO `torch`, ZERO `transformers`, and ZERO `ml_dtypes` dependencies.
    Converts `BF16` via exact IEEE-754 bit-shift: `(u16.astype(uint32) << 16).view(float32)`.
    """
    with open(path, "rb") as f:
        hdr_len_bytes = f.read(8)
        _check(len(hdr_len_bytes) == 8, "Truncated safetensors header length")
        header_len = struct.unpack("<Q", hdr_len_bytes)[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len

        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            mv = memoryview(mm)
            tensors: Dict[str, np.ndarray] = {}
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                dtype_s = str(meta["dtype"])
                shape = tuple(int(d) for d in meta["shape"])
                off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                raw = mv[data_start + off0 : data_start + off1]
                try:
                    if dtype_s == "BF16":
                        u16 = np.frombuffer(raw, dtype="<u2")
                        arr = (u16.astype("<u4") << np.uint32(16)).view("<f4").reshape(shape)
                        del u16
                    elif dtype_s == "F32":
                        arr = np.frombuffer(raw, dtype="<f4").copy().reshape(shape)
                    elif dtype_s == "F16":
                        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
                    else:
                        raise ValueError(f"Unsupported safetensors dtype {dtype_s!r} for tensor {name!r}")
                finally:
                    raw.release()
                tensors[name] = np.ascontiguousarray(arr, dtype=np.float32)
            return tensors
        finally:
            try:
                mv.release()
            except Exception:
                pass
            mm.close()


class FrozenQwen25ManifoldAdapter:
    """
    QUARANTINED STATIC FLUENCY HARNESS (`dK/dt = 0`, frozen `Qwen2.5-0.5B` base prior verbalizer).
    - Exact pure-NumPy KV-cached Qwen2 forward pass (`RMSNorm`, `RoPE` with exact `rope_theta`,
      `GQA` 14 Q-heads / 2 KV-heads with `q/k/v` biases and bias-free `o_proj`, `SwiGLU`,
      tied `lm_head = embed_tokens`).
    - Pure-Physics `Edge 23` 128-Fiber Mapping onto `Wave 14A`'s 16D Wiener-weighted semantic
      atlas (`E_tok_r16`) and 128 vertical syntactic fibers (`layout_128`).
    - Exact apples-to-apples decoding parity with `FrozenGPT2ManifoldAdapter` and
      `Wave14AFiberGaugeBrainVoice`.
    """

    def __init__(
        self,
        eng: k6.Wave14APurePhysicsEngine,
        E_tok_r16: np.ndarray,
        layout_128: k7.MultiFiberLayout,
        *,
        strike_u: float = 0.65,
        strike_alpha: float = 0.12,
        model_dir: Optional[Path] = None,
        use_bos_priming: bool = True,
    ) -> None:
        self.eng = eng
        self.strike_u = float(strike_u)
        self.strike_alpha = float(strike_alpha)
        self.use_bos_priming = bool(use_bos_priming)

        snap_dir = resolve_qwen25_snapshot_dir(model_dir=model_dir)
        cfg = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))

        self.model_arch = str((cfg.get("architectures") or ["Qwen2ForCausalLM"])[0])
        self.hidden_size = int(cfg["hidden_size"])
        self.intermediate_size = int(cfg["intermediate_size"])
        self.n_layers = int(cfg["num_hidden_layers"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv_heads = int(cfg["num_key_value_heads"])
        _check(
            self.hidden_size % self.n_heads == 0 and self.n_heads % self.n_kv_heads == 0,
            f"Invalid Qwen2 GQA head config: hidden={self.hidden_size}, H={self.n_heads}, KV={self.n_kv_heads}",
        )
        self.head_dim = self.hidden_size // self.n_heads
        self.n_kv_groups = self.n_heads // self.n_kv_heads
        self.rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(cfg.get("rope_theta", 1000000.0))
        self.v_size = int(cfg["vocab_size"])
        self.bos_id = int(cfg.get("bos_token_id", 151643))
        self.eos_id = int(cfg.get("eos_token_id", 151643))
        self.tie_word_embeddings = bool(cfg.get("tie_word_embeddings", True))

        # Precompute exact RoPE cos/sin table (NeoX half-split convention) up to 2048 positions
        self._rope_max_pos = 2048
        inv_freq = 1.0 / (
            self.rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float64) / float(self.head_dim))
        )
        pos_grid = np.arange(self._rope_max_pos, dtype=np.float64)
        freqs = np.outer(pos_grid, inv_freq)  # (max_pos, head_dim // 2)
        self._rope_cos = np.ascontiguousarray(np.cos(freqs), dtype=np.float32)
        self._rope_sin = np.ascontiguousarray(np.sin(freqs), dtype=np.float32)

        # Load tokenizer tables cleanly in pure Python + optional Rust `tokenizers` encoder for arbitrary text
        self._tokenizer_json_path = snap_dir / "tokenizer.json"
        self._init_tokenizer_and_hygiene_masks(self._tokenizer_json_path)

        # Build exact pure-physics Edge 23 128-fiber vocabulary map (ZERO NN training, ZERO test leakage!)
        self._init_edge23_fiber_mapping(eng, E_tok_r16, layout_128)

        # Load frozen BF16 safetensors directly into contiguous float32 NumPy arrays
        weights = load_safetensors_bf16_as_f32_numpy(snap_dir / "model.safetensors")
        self.embed_tokens = weights.pop("model.embed_tokens.weight")
        _check(
            self.embed_tokens.shape == (self.v_size, self.hidden_size),
            f"Unexpected embed_tokens shape: {self.embed_tokens.shape}",
        )
        if self.tie_word_embeddings or ("lm_head.weight" not in weights):
            self.lm_head_weight = self.embed_tokens
        else:
            self.lm_head_weight = weights.pop("lm_head.weight")
        self.norm_w = weights.pop("model.norm.weight")

        # Keep linear weights in native (out_features, in_features) contiguous row-major layout;
        # BLAS `x @ W.T` uses native transB='T' with zero redundant transpose memory overhead!
        self.layers: List[Tuple[np.ndarray, ...]] = []
        for l in range(self.n_layers):
            p = f"model.layers.{l}"
            self.layers.append(
                (
                    weights.pop(f"{p}.input_layernorm.weight"),
                    weights.pop(f"{p}.self_attn.q_proj.weight"),
                    weights.pop(f"{p}.self_attn.q_proj.bias"),
                    weights.pop(f"{p}.self_attn.k_proj.weight"),
                    weights.pop(f"{p}.self_attn.k_proj.bias"),
                    weights.pop(f"{p}.self_attn.v_proj.weight"),
                    weights.pop(f"{p}.self_attn.v_proj.bias"),
                    weights.pop(f"{p}.self_attn.o_proj.weight"),
                    weights.pop(f"{p}.post_attention_layernorm.weight"),
                    weights.pop(f"{p}.mlp.gate_proj.weight"),
                    weights.pop(f"{p}.mlp.up_proj.weight"),
                    weights.pop(f"{p}.mlp.down_proj.weight"),
                )
            )
        _check(len(weights) == 0, f"Unconsumed tensors in Qwen2.5 safetensors: {sorted(weights.keys())[:8]}")

        # Lazy Rust tokenizer handle ONLY for encoding arbitrary verification text (zero torch/transformers!)
        self._hf_tok: Any = None

    def _init_tokenizer_and_hygiene_masks(self, tokenizer_json_path: Path) -> None:
        tdata = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        vocab: Dict[str, int] = dict(tdata["model"]["vocab"])
        added = tdata.get("added_tokens", [])

        b2u = _bytes_to_unicode()
        self._u2b: Dict[str, int] = {v: k for k, v in b2u.items()}

        self.id2str: List[str] = [""] * self.v_size
        self.id2raw_bytes: List[bytes] = [b""] * self.v_size
        self.special_ids: set[int] = set()
        self.n_base_vocab = len(vocab)

        for a in added:
            aid = int(a["id"])
            if 0 <= aid < self.v_size:
                self.id2str[aid] = str(a["content"])
                self.id2raw_bytes[aid] = str(a["content"]).encode("utf-8")
                self.special_ids.add(aid)

        self.str2id: Dict[str, int] = {}
        for tok_s, tid_raw in vocab.items():
            tid = int(tid_raw)
            if 0 <= tid < self.v_size:
                raw_b = bytes(self._u2b[ch] for ch in tok_s)
                s = raw_b.decode("utf-8", errors="replace")
                self.id2str[tid] = s
                self.id2raw_bytes[tid] = raw_b
                if s not in self.str2id:
                    self.str2id[s] = tid

        # Exact parity with `k6.Wave14APurePhysicsEngine` `markup_ban`, `is_punct`, `is_nonspace_subword`!
        _ban_chars = (
            "\n", "\r", "\t", "@", "=", "[", "]", "<", ">", "|", "_", '"', "`",
            "(", ")", ";", ":", "!", "?", "–", "—", "/", "\\", "*", "#", "$", "%", "^", "~",
        )
        self.markup_ban = np.zeros(self.v_size, dtype=bool)
        self.is_punct = np.zeros(self.v_size, dtype=bool)
        self.is_nonspace_subword = np.zeros(self.v_size, dtype=bool)
        self.is_newline_tok = np.zeros(self.v_size, dtype=bool)

        for tid in range(self.v_size):
            if tid >= self.n_base_vocab or tid in self.special_ids or tid == self.eos_id or tid == self.bos_id:
                self.markup_ban[tid] = True
                continue
            s = self.id2str[tid]
            st = s.strip().lower()
            if "\n" in s or "\r" in s or "\t" in s:
                self.is_newline_tok[tid] = True
                self.markup_ban[tid] = True
            elif (
                (not st)
                or ("\ufffd" in s)
                or any(ord(c) < 32 or ord(c) == 127 for c in s)
                or (not s.isascii())
                or any(ch in s for ch in _ban_chars)
                or ("''" in s)
                or (st in k6._k3_mod.PROFANITY_BAN)
                or (s.startswith(" ") and st in k6._ORPHAN_SPACE_FRAGS)
            ):
                self.markup_ban[tid] = True
            if (st and all(not c.isalnum() for c in st)) or st in (".", ",", "'", "-"):
                self.is_punct[tid] = True
            if (not s.startswith(" ")) and (not self.is_punct[tid]):
                self.is_nonspace_subword[tid] = True

        self.period_id = int(self.str2id["."])
        self.space_period_id = int(self.str2id.get(" .", self.period_id))
        self.space_id = int(self.str2id[" "])
        self.unspaced_starters = [
            int(self.str2id[s]) for s in ("The", "It", "We", "My", "I", "He", "She", "They")
        ]

    def _init_edge23_fiber_mapping(
        self,
        eng: k6.Wave14APurePhysicsEngine,
        E_tok_r16: np.ndarray,
        layout_128: k7.MultiFiberLayout,
    ) -> None:
        """
        Pure-Physics `Edge 23` 128-Fiber Vocabulary Map (ZERO NN training, ZERO test leakage):
        Maps every clean ASCII space-prefixed English open-class token `Ġword` in Qwen2.5's
        vocabulary that matches an open-class token in `Wave 14A`'s 50K spectral atlas (`layout_128`)
        directly onto `eng`'s exact 16D Wiener-weighted semantic vector `E_tok_r16` and exact
        `Wave 14A` vertical syntactic fiber ID (`cid128`).
        Every unmapped Qwen token stays strictly in frozen Fiber 0 (`q(v) == p(v)` pointwise).
        """
        g_open_ids = layout_128.open_ids_sorted
        g_fib_labels = layout_128.unique_open_fibers[layout_128.fib_inv]
        str_to_wave14a: Dict[str, Tuple[int, int]] = {}
        for g_tid, fib_lab in zip(g_open_ids, g_fib_labels):
            s_g = eng.tok.id2str[int(g_tid)]
            str_to_wave14a[s_g] = (int(g_tid), int(fib_lab))

        q_open_ids_l: List[int] = []
        q_open_fibs_l: List[int] = []
        q_open_vecs_l: List[np.ndarray] = []

        self.clean_open_word = np.zeros(self.v_size, dtype=bool)
        for qid in range(self.n_base_vocab):
            if self.markup_ban[qid] or self.is_punct[qid]:
                continue
            hit = str_to_wave14a.get(self.id2str[qid])
            if hit is not None:
                g_tid, fib_lab = hit
                self.clean_open_word[qid] = True
                q_open_ids_l.append(qid)
                q_open_fibs_l.append(fib_lab)
                q_open_vecs_l.append(E_tok_r16[g_tid])

        _check(len(q_open_ids_l) > 10000, f"Unexpectedly low Qwen2.5 <-> Wave14A fiber overlap: {len(q_open_ids_l)}")

        q_open_ids_arr = np.asarray(q_open_ids_l, dtype=np.int32)
        q_open_fibs_arr = np.asarray(q_open_fibs_l, dtype=np.int32)
        self.layout = k7.MultiFiberLayout(
            "fiber128_qwen25_wave14a_mapped",
            self.v_size,
            q_open_ids_arr,
            q_open_fibs_arr,
        )
        self.clean_open_ids = q_open_ids_arr
        self.closed_zero_tax_mask = ~self.clean_open_word

        # Compact open-only semantic matrix `(M_open, r_dim)` for fast steering energy computation
        self.E_open_f32 = np.ascontiguousarray(np.stack(q_open_vecs_l, axis=0), dtype=np.float32)
        self.fiber_mapping_stats: Dict[str, Any] = {
            "qwen_vocab_size": int(self.v_size),
            "qwen_base_bpe_vocab": int(self.n_base_vocab),
            "qwen_valid_ascii_prose_tokens": int(np.sum(~self.markup_ban)),
            "wave14a_clean_open_tokens": int(len(g_open_ids)),
            "qwen_mapped_open_tokens": int(len(q_open_ids_l)),
            "wave14a_open_overlap_frac": round(float(len(q_open_ids_l)) / max(float(len(g_open_ids)), 1.0), 4),
            "n_active_open_fibers": int(self.layout.n_open_fibers),
            "n_total_fibers_incl_frozen_skeleton": int(self.layout.n_total_fibers),
        }

    def encode_text(self, text: str) -> List[int]:
        """Encode arbitrary text using Rust `tokenizers` directly from `tokenizer.json` (zero torch/transformers)."""
        if self._hf_tok is None:
            from tokenizers import Tokenizer
            self._hf_tok = Tokenizer.from_file(str(self._tokenizer_json_path))
        return [int(x) for x in self._hf_tok.encode(text, add_special_tokens=False).ids]

    def decode_ids(self, token_ids: Sequence[int]) -> str:
        """Pure-Python exact ByteLevel BPE UTF-8 decoder."""
        raw = b"".join(self.id2raw_bytes[int(tid)] for tid in token_ids if 0 <= int(tid) < self.v_size)
        return raw.decode("utf-8", errors="replace")

    def _rms_norm(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        ms = np.mean(x * x, axis=-1, keepdims=True)
        return (x / np.sqrt(ms + np.float32(self.rms_norm_eps))) * w

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        xc = np.clip(x, np.float32(-60.0), np.float32(60.0))
        return x / (np.float32(1.0) + np.exp(-xc))

    def _apply_rope_step(self, x: np.ndarray, pos: int) -> np.ndarray:
        """Apply NeoX half-split RoPE at scalar position `pos` to `x: (B, n_h, head_dim)`."""
        half = self.head_dim // 2
        c = self._rope_cos[pos][None, None, :]
        s = self._rope_sin[pos][None, None, :]
        x1 = x[..., :half]
        x2 = x[..., half:]
        return np.concatenate((x1 * c - x2 * s, x2 * c + x1 * s), axis=-1)

    def _apply_rope_seq(self, x: np.ndarray, seq_len: int) -> np.ndarray:
        """Apply NeoX half-split RoPE across positions `0..seq_len-1` to `x: (B, n_h, T, head_dim)`."""
        half = self.head_dim // 2
        c = self._rope_cos[:seq_len][None, None, :, :]
        s = self._rope_sin[:seq_len][None, None, :, :]
        x1 = x[..., :half]
        x2 = x[..., half:]
        return np.concatenate((x1 * c - x2 * s, x2 * c + x1 * s), axis=-1)

    def step_kv(
        self,
        tok_ids: np.ndarray,
        pos: int,
        k_cache: List[np.ndarray],
        v_cache: List[np.ndarray],
    ) -> np.ndarray:
        """
        Exact single-token KV-cached pure-NumPy Qwen2.5 forward pass.
        `k_cache[l], v_cache[l]` have shape `(B, n_kv_heads, max_pos, head_dim)` float32.
        Returns float64 logits of shape `(B, vocab_size)`.
        """
        _check(0 <= pos < self._rope_max_pos, f"Position {pos} out of RoPE table range")
        B = int(len(tok_ids))
        x = self.embed_tokens[tok_ids].copy()  # (B, hidden_size)
        inv_s = np.float32(1.0 / math.sqrt(self.head_dim))

        for l, (
            in_ln_w, q_w, q_b, k_w, k_b, v_w, v_b, o_w,
            post_ln_w, gate_w, up_w, down_w,
        ) in enumerate(self.layers):
            h = self._rms_norm(x, in_ln_w)
            q = (h @ q_w.T + q_b).reshape(B, self.n_heads, self.head_dim)
            k = (h @ k_w.T + k_b).reshape(B, self.n_kv_heads, self.head_dim)
            v = (h @ v_w.T + v_b).reshape(B, self.n_kv_heads, self.head_dim)

            q = self._apply_rope_step(q, pos)
            k = self._apply_rope_step(k, pos)

            k_cache[l][:, :, pos, :] = k
            v_cache[l][:, :, pos, :] = v

            # Exact GQA attention without duplicating K/V memory (`14 = 2 * 7`)
            q_g = q.reshape(B, self.n_kv_heads, self.n_kv_groups, self.head_dim)
            k_h = k_cache[l][:, :, : pos + 1, :]  # (B, n_kv, S, D)
            v_h = v_cache[l][:, :, : pos + 1, :]  # (B, n_kv, S, D)
            att = np.einsum("bgrd,bgsd->bgrs", q_g, k_h) * inv_s
            att -= np.max(att, axis=-1, keepdims=True)
            att = np.exp(att)
            att /= np.sum(att, axis=-1, keepdims=True)
            ctx = np.einsum("bgrs,bgsd->bgrd", att, v_h).reshape(B, self.hidden_size)
            x = x + (ctx @ o_w.T)

            h2 = self._rms_norm(x, post_ln_w)
            mlp = (self._silu(h2 @ gate_w.T) * (h2 @ up_w.T)) @ down_w.T
            x = x + mlp

        h_final = self._rms_norm(x, self.norm_w)
        return (h_final @ self.lm_head_weight.T).astype(np.float64)

    def forward_full(self, token_ids_2d: np.ndarray) -> np.ndarray:
        """
        Full-sequence causal prefill forward pass (`token_ids_2d: (B, T)`) returning `(B, T, V)` float64
        logits — used for exact KV-cache numerical self-consistency verification and base PPL auditing.
        """
        ids = np.asarray(token_ids_2d, dtype=np.int64)
        _check(ids.ndim == 2, f"Expected 2D token_ids, got shape {ids.shape}")
        B, T = ids.shape
        _check(T <= self._rope_max_pos, f"Sequence length {T} exceeds RoPE cache {self._rope_max_pos}")

        x = self.embed_tokens[ids].copy()  # (B, T, H)
        inv_s = np.float32(1.0 / math.sqrt(self.head_dim))
        causal_mask = np.triu(np.full((T, T), np.float32(-1e9), dtype=np.float32), k=1)

        for (
            in_ln_w, q_w, q_b, k_w, k_b, v_w, v_b, o_w,
            post_ln_w, gate_w, up_w, down_w,
        ) in self.layers:
            h = self._rms_norm(x, in_ln_w)
            q = (h @ q_w.T + q_b).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = (h @ k_w.T + k_b).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = (h @ v_w.T + v_b).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

            q = self._apply_rope_seq(q, T)
            k = self._apply_rope_seq(k, T)

            q_g = q.reshape(B, self.n_kv_heads, self.n_kv_groups, T, self.head_dim)
            att = np.einsum("bgrtd,bgsd->bgrts", q_g, k) * inv_s + causal_mask[None, None, None, :, :]
            att -= np.max(att, axis=-1, keepdims=True)
            att = np.exp(att)
            att /= np.sum(att, axis=-1, keepdims=True)
            ctx = (
                np.einsum("bgrts,bgsd->bgrtd", att, v)
                .reshape(B, self.n_heads, T, self.head_dim)
                .transpose(0, 2, 1, 3)
                .reshape(B, T, self.hidden_size)
            )
            x = x + (ctx @ o_w.T)

            h2 = self._rms_norm(x, post_ln_w)
            mlp = (self._silu(h2 @ gate_w.T) * (h2 @ up_w.T)) @ down_w.T
            x = x + mlp

        h_final = self._rms_norm(x, self.norm_w)
        return (h_final @ self.lm_head_weight.T).astype(np.float64)

    def compute_text_ppl(
        self, text: str, *, prepend_bos: bool = False, skip_first_bos_target: bool = False
    ) -> Dict[str, float]:
        """Compute exact unconditional next-token NLL and PPL on clean English prose."""
        ids = self.encode_text(text)
        if prepend_bos:
            ids = [self.bos_id] + ids
        _check(len(ids) >= 2, "Need at least 2 tokens to compute next-token PPL")
        logits = self.forward_full(np.asarray([ids[:-1]], dtype=np.int64))[0]  # (T-1, V)
        targets = np.asarray(ids[1:], dtype=np.int64)
        lmax = np.max(logits, axis=1, keepdims=True)
        lse = lmax[:, 0] + np.log(np.sum(np.exp(logits - lmax), axis=1))
        nlls = lse - logits[np.arange(len(targets)), targets]
        if prepend_bos and skip_first_bos_target and len(nlls) > 1:
            nlls = nlls[1:]
            targets = targets[1:]
        mean_nll = float(np.mean(nlls))
        return {
            "n_predicted_tokens": int(len(targets)),
            "mean_nll": round(mean_nll, 4),
            "ppl": round(float(math.exp(min(mean_nll, 20.0))), 2),
        }

    def verify_numerical_self_consistency(
        self,
        sample_texts: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """
        Fail-closed verification of pure-NumPy Qwen2.5 forward pass:
          1. Exact KV-cached step-by-step logits match full-sequence prefill logits to `< 1e-4`;
          2. Base unconditional English prose PPL is sensible (`< 25.0 PPL`).
        """
        probe_text = (
            "The morning sun rose quietly over the valley as the train moved steadily along the river. "
            "She opened her notebook, looked out the window, and thought about the long road ahead."
        )
        ids = self.encode_text(probe_text)[:24]
        T = len(ids)

        # Verify batched (B=2) KV-cached step_kv against full causal prefill (matching real GEMM path!)
        batch_ids = np.asarray([ids, ids], dtype=np.int64)
        full_logits = self.forward_full(batch_ids)[0]  # (T, V)
        k_c = [np.zeros((2, self.n_kv_heads, T, self.head_dim), dtype=np.float32) for _ in range(self.n_layers)]
        v_c = [np.zeros((2, self.n_kv_heads, T, self.head_dim), dtype=np.float32) for _ in range(self.n_layers)]
        kv_logits = np.zeros_like(full_logits)
        for pos in range(T):
            kv_logits[pos] = self.step_kv(np.asarray([ids[pos], ids[pos]], dtype=np.int64), pos, k_c, v_c)[0]

        max_kv_diff = float(np.max(np.abs(kv_logits - full_logits)))
        mean_kv_diff = float(np.mean(np.abs(kv_logits - full_logits)))
        # Softmax probability parity
        def _sm(lg: np.ndarray) -> np.ndarray:
            m = np.max(lg, axis=-1, keepdims=True)
            e = np.exp(np.clip(lg - m, -60.0, 0.0))
            return e / np.sum(e, axis=-1, keepdims=True)
        max_prob_diff = float(np.max(np.abs(_sm(kv_logits) - _sm(full_logits))))
        _check(
            max_kv_diff < 1e-4,
            f"KV-cache vs full-prefill numerical mismatch too high: max_diff={max_kv_diff:.3e}",
        )

        texts = list(sample_texts) if sample_texts is not None else [
            (
                "When I was young, my family moved from a small coastal town to a busy apartment in the city. "
                "Every Sunday afternoon my father would sit at the kitchen table, drink a cup of dark coffee, "
                "and tell stories about the people he knew growing up."
            ),
            (
                "The researchers carefully measured the temperature and pressure inside the chamber before "
                "recording the final spectrum. After repeating the experiment three times, they confirmed that "
                "the resonance frequency remained stable across every trial."
            ),
        ]
        ppl_no_bos = [self.compute_text_ppl(t, prepend_bos=False) for t in texts]
        ppl_with_bos = [
            self.compute_text_ppl(t, prepend_bos=True, skip_first_bos_target=True) for t in texts
        ]
        mean_nll_nb = float(np.mean([x["mean_nll"] for x in ppl_no_bos]))
        mean_nll_wb = float(np.mean([x["mean_nll"] for x in ppl_with_bos]))
        base_ppl_nb = float(math.exp(mean_nll_nb))
        base_ppl_wb = float(math.exp(mean_nll_wb))
        _check(
            base_ppl_nb < 25.0 and base_ppl_wb < 25.0,
            f"Base Qwen2.5 English prose PPL unexpectedly high: no_bos={base_ppl_nb:.2f}, with_bos={base_ppl_wb:.2f}",
        )

        return {
            "passed": True,
            "kv_cache_vs_full_prefill_max_abs_err": float(f"{max_kv_diff:.3e}"),
            "kv_cache_vs_full_prefill_mean_abs_err": float(f"{mean_kv_diff:.3e}"),
            "kv_cache_vs_full_prefill_max_prob_err": float(f"{max_prob_diff:.3e}"),
            "probe_seq_len": int(T),
            "english_prose_base_ppl_native_no_bos": round(base_ppl_nb, 2),
            "english_prose_base_ppl_with_bos": round(base_ppl_wb, 2),
            "per_passage_ppl_native_no_bos": [x["ppl"] for x in ppl_no_bos],
            "per_passage_ppl_with_bos": [x["ppl"] for x in ppl_with_bos],
            "fiber_mapping": self.fiber_mapping_stats,
        }

    def render_segments_batched(
        self,
        seg_meta: List[Dict[str, Any]],
        z_vecs_16: Optional[List[np.ndarray]],
        *,
        kappa: float = 2.0,
        beam_width: int = 2,
        use_brain: bool = True,
        n_sentences: int = 2,
        max_sent_toks: int = 13,
        seed_base: int = 10950,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Apples-to-apples batched Edge 23 128-fiber beam renderer matching `FrozenGPT2ManifoldAdapter`
        and `Wave14AFiberGaugeBrainVoice`:
          - Identical starter sequence (`(seed_base + b * 7 + s_idx * 3) % 8`);
          - Identical per-segment z-scoring & `[-4.0, 4.5]` clipping on open-class energies;
          - Identical `Edge 20b/c` Strike Depression (`strike_u = 0.65, strike_alpha = 0.12`);
          - Identical `k7.solve_fiber_gauge_kl_budget_batched` (`budget_mode = "open_scaled"`);
          - Identical `beam_width = 2`, `-8.0` repeat/early-period guards, closing boost,
            `k6._HANGING_END_WORDS` cleanup, and strictly winning-trajectory telemetry.
        """
        B = len(seg_meta)
        V = self.v_size
        period_id = self.period_id
        space_period_id = self.space_period_id
        open_ids = self.clean_open_ids
        n_open = int(open_ids.size)

        # Precompute per-segment z-scored & clipped open-class semantic energies `(B, V)`
        E_base_seg = np.zeros((B, V), dtype=np.float64)
        if use_brain and z_vecs_16 is not None and kappa > 1e-8:
            Z_mat = _unit_rows(np.stack([np.asarray(z, dtype=np.float64) for z in z_vecs_16], axis=0)).astype(np.float32)
            open_e = (Z_mat @ self.E_open_f32.T).astype(np.float64)  # (B, n_open)
            mu_e = np.mean(open_e, axis=1, keepdims=True)
            sd_e = np.std(open_e, axis=1, keepdims=True) + 1e-6
            E_base_seg[:, open_ids] = np.clip((open_e - mu_e) / sd_e, -4.0, 4.5)

        # Compact open-class Strike Depression state `(B, n_open)` (exact parity with full-V strike!)
        seg_strike_open = np.ones((B, n_open), dtype=np.float32)
        qid_to_open_pos = np.full(V, -1, dtype=np.int32)
        qid_to_open_pos[open_ids] = np.arange(n_open, dtype=np.int32)

        out_ids_all: List[List[int]] = [[] for _ in range(B)]
        nll_sums = np.zeros(B, dtype=np.float64)
        n_tok_cnt = np.zeros(B, dtype=np.int32)

        # Exact winning-trajectory telemetry accumulators (strictly emitted path slots!)
        win_max_marg = 0.0
        win_max_skel = 0.0
        win_kl: List[float] = []
        win_ce: List[float] = []
        win_hq: List[float] = []
        seg_win_ce: List[List[float]] = [[] for _ in range(B)]
        seg_win_kl: List[List[float]] = [[] for _ in range(B)]
        seg_win_hq: List[List[float]] = [[] for _ in range(B)]
        seg_win_skel: List[float] = [0.0 for _ in range(B)]
        seg_win_marg: List[float] = [0.0 for _ in range(B)]

        pos_offset = 1 if self.use_bos_priming else 0
        max_pos = max_sent_toks + pos_offset + 2

        for s_idx in range(n_sentences):
            start_toks = [
                self.unspaced_starters[(seed_base + b * 7 + s_idx * 3) % len(self.unspaced_starters)]
                for b in range(B)
            ]
            k_prev = [
                np.zeros((B, self.n_kv_heads, max_pos, self.head_dim), dtype=np.float32)
                for _ in range(self.n_layers)
            ]
            v_prev = [
                np.zeros((B, self.n_kv_heads, max_pos, self.head_dim), dtype=np.float32)
                for _ in range(self.n_layers)
            ]
            if self.use_bos_priming:
                _ = self.step_kv(np.full(B, self.bos_id, dtype=np.int64), 0, k_prev, v_prev)

            beams_by_seg: List[List[Dict[str, Any]]] = [
                [
                    {
                        "seg": b,
                        "kv_row": b,
                        "score": 0.0,
                        "nll_sum": 0.0,
                        "n_tok": 0,
                        "toks": [start_toks[b]],
                        "strike_open": seg_strike_open[b].copy(),
                        "path_tel": [],
                    }
                ]
                for b in range(B)
            ]
            finished_by_seg: List[List[Dict[str, Any]]] = [[] for _ in range(B)]

            for step in range(1, max_sent_toks):
                flat_beams: List[Dict[str, Any]] = []
                seg_offsets: List[Tuple[int, int, int]] = []
                cur = 0
                for b in range(B):
                    bl = beams_by_seg[b]
                    if bl:
                        seg_offsets.append((b, cur, cur + len(bl)))
                        flat_beams.extend(bl)
                        cur += len(bl)
                if not flat_beams:
                    break

                parent_rows = np.asarray([bm["kv_row"] for bm in flat_beams], dtype=np.int64)
                k_act = [kc[parent_rows].copy() for kc in k_prev]
                v_act = [vc[parent_rows].copy() for vc in v_prev]
                cur_ids = np.asarray([bm["toks"][-1] for bm in flat_beams], dtype=np.int64)

                logits = self.step_kv(cur_ids, step - 1 + pos_offset, k_act, v_act)
                logits -= np.max(logits, axis=1, keepdims=True)
                p_base = np.exp(np.clip(logits, -60.0, 0.0))
                p_base /= np.maximum(np.sum(p_base, axis=1, keepdims=True), 1e-300)

                invalid = (self.markup_ban | self.is_nonspace_subword) if step == 1 else self.markup_ban
                p_clean = np.where(invalid[None, :], 0.0, p_base)
                p_clean /= np.maximum(np.sum(p_clean, axis=1, keepdims=True), 1e-300)

                if use_brain and kappa > 1e-8:
                    seg_idx_arr = np.asarray([bm["seg"] for bm in flat_beams], dtype=np.int32)
                    strike_act = np.stack([bm["strike_open"] for bm in flat_beams], axis=0).astype(np.float64)
                    e_brain = np.zeros((len(flat_beams), V), dtype=np.float64)
                    e_open_act = E_base_seg[seg_idx_arr][:, open_ids]
                    e_brain[:, open_ids] = np.where(e_open_act > 0.0, e_open_act * strike_act, e_open_act)
                    q_dist, diag = k7.solve_fiber_gauge_kl_budget_batched(
                        p_clean, e_brain, self.layout, float(kappa), budget_mode="open_scaled"
                    )
                else:
                    q_dist, diag = k7.solve_fiber_gauge_kl_budget_batched(
                        p_clean, np.zeros_like(p_clean), self.layout, 0.0, budget_mode="open_scaled"
                    )

                log_q = np.log(np.maximum(q_dist, 1e-30))
                log_q[:, invalid] = -1e9
                log_q[:, self.is_newline_tok] = -1e9

                next_beams_by_seg: List[List[Dict[str, Any]]] = [[] for _ in range(B)]
                k_cand = max(beam_width * 2, 4) if beam_width > 1 else 1

                for b, i0, i1 in seg_offsets:
                    cand_active: List[Tuple[float, int, int, float]] = []
                    cand_done: List[Tuple[float, int, int, float]] = []

                    for loc_i in range(i0, i1):
                        bm = flat_beams[loc_i]
                        sc_row = log_q[loc_i].copy()
                        prev_tok = int(bm["toks"][-1])
                        sc_row[prev_tok] -= 8.0
                        if step < 7:
                            sc_row[period_id] -= 8.0
                            sc_row[space_period_id] -= 8.0
                        elif step >= max_sent_toks - 3:
                            p_per = float(p_clean[loc_i, period_id])
                            sc_row[period_id] += 2.2 * (1.0 if p_per > 0.03 else 0.25)

                        if beam_width == 1:
                            top_ids = [int(np.argmax(sc_row))]
                        else:
                            part_idx = np.argpartition(sc_row, -k_cand)[-k_cand:]
                            top_ids = [int(t) for t in part_idx[np.argsort(-sc_row[part_idx])]]

                        base_sc = float(bm["score"])
                        for tid in top_ids:
                            ns = base_sc + float(sc_row[tid])
                            step_nll = -float(math.log(max(float(p_base[loc_i, tid]), 1e-12)))
                            if tid in (period_id, space_period_id) and step >= 7:
                                cand_done.append((ns, loc_i, tid, step_nll))
                            else:
                                cand_active.append((ns, loc_i, tid, step_nll))

                    def _slot_tel(loc_i: int) -> Tuple[float, float, float, float]:
                        return (
                            float(diag["marg_err"][loc_i]),
                            float(diag["skel_kl"][loc_i]),
                            float(diag["kl_real"][loc_i]),
                            float(diag["CE_qp"][loc_i]),
                        )

                    cand_done.sort(key=lambda x: -x[0])
                    for ns, loc_i, tid, step_nll in cand_done[:beam_width]:
                        parent = flat_beams[loc_i]
                        str_c = parent["strike_open"].copy()
                        if use_brain:
                            str_c = np.float32(1.0 - self.strike_alpha) * str_c + np.float32(self.strike_alpha)
                        finished_by_seg[b].append(
                            {
                                "seg": b,
                                "score": ns,
                                "norm_score": ns / float(step),
                                "nll_sum": parent["nll_sum"] + step_nll,
                                "n_tok": parent["n_tok"] + 1,
                                "toks": parent["toks"] + [tid],
                                "strike_open": str_c,
                                "path_tel": parent["path_tel"] + [_slot_tel(loc_i)],
                            }
                        )

                    if beam_width == 1 and finished_by_seg[b]:
                        next_beams_by_seg[b] = []
                        continue

                    cand_active.sort(key=lambda x: -x[0])
                    for ns, loc_i, tid, step_nll in cand_active[:beam_width]:
                        parent = flat_beams[loc_i]
                        str_c = parent["strike_open"].copy()
                        if use_brain:
                            str_c = np.float32(1.0 - self.strike_alpha) * str_c + np.float32(self.strike_alpha)
                            opos = int(qid_to_open_pos[tid])
                            if opos >= 0:
                                str_c[opos] *= np.float32(1.0 - self.strike_u)
                        next_beams_by_seg[b].append(
                            {
                                "seg": b,
                                "kv_row": loc_i,
                                "score": ns,
                                "nll_sum": parent["nll_sum"] + step_nll,
                                "n_tok": parent["n_tok"] + 1,
                                "toks": parent["toks"] + [tid],
                                "strike_open": str_c,
                                "path_tel": parent["path_tel"] + [_slot_tel(loc_i)],
                            }
                        )

                beams_by_seg = next_beams_by_seg
                k_prev, v_prev = k_act, v_act

            for b in range(B):
                if finished_by_seg[b]:
                    best_bm = max(finished_by_seg[b], key=lambda x: x["norm_score"])
                    s_id = list(best_bm["toks"])
                else:
                    best_bm = max(beams_by_seg[b], key=lambda x: x["score"] / float(max(x["n_tok"], 1)))
                    s_id = list(best_bm["toks"])
                    if s_id and s_id[-1] not in (period_id, space_period_id):
                        while len(s_id) > 4:
                            last_s = self.id2str[int(s_id[-1])].strip().lower()
                            if last_s in k6._HANGING_END_WORDS or last_s in (",", "-", "'"):
                                s_id.pop()
                            else:
                                break
                        s_id.append(period_id)

                seg_strike_open[b] = best_bm["strike_open"]
                if s_idx > 0:
                    out_ids_all[b].append(self.space_id)
                out_ids_all[b].extend(s_id)
                nll_sums[b] += best_bm["nll_sum"]
                n_tok_cnt[b] += best_bm["n_tok"]
                for m_e, sk_e, kl_e, ce_e in best_bm["path_tel"]:
                    hq_e = max(0.0, ce_e - kl_e)
                    win_max_marg = max(win_max_marg, m_e)
                    win_max_skel = max(win_max_skel, sk_e)
                    win_kl.append(kl_e)
                    win_ce.append(ce_e)
                    win_hq.append(hq_e)
                    seg_win_ce[b].append(ce_e)
                    seg_win_kl[b].append(kl_e)
                    seg_win_hq[b].append(hq_e)
                    seg_win_skel[b] = max(seg_win_skel[b], sk_e)
                    seg_win_marg[b] = max(seg_win_marg[b], m_e)

        records = []
        for b in range(B):
            txt = self.decode_ids(out_ids_all[b]).strip()
            txt = re.sub(r"\s+", " ", txt)
            gen_nll_b = round(float(nll_sums[b] / max(int(n_tok_cnt[b]), 1)), 4)
            n_sl = len(seg_win_ce[b])
            records.append(
                {
                    "story": seg_meta[b]["story"],
                    "seg_idx": int(seg_meta[b]["seg_idx"]),
                    "gt_text": seg_meta[b]["gt_text"],
                    "hyp_text": txt,
                    "w14a_gen_nll": gen_nll_b,
                    "adapter_self_gen_nll": gen_nll_b,
                    "seg_n_slots": int(n_sl),
                    "seg_sum_ce": float(np.sum(seg_win_ce[b])) if n_sl else 0.0,
                    "seg_sum_hq": float(np.sum(seg_win_hq[b])) if n_sl else 0.0,
                    "seg_sum_kl": float(np.sum(seg_win_kl[b])) if n_sl else 0.0,
                    "seg_mean_ce": float(np.mean(seg_win_ce[b])) if n_sl else 0.0,
                    "seg_mean_hq": float(np.mean(seg_win_hq[b])) if n_sl else 0.0,
                    "seg_mean_kl": float(np.mean(seg_win_kl[b])) if n_sl else 0.0,
                    "seg_max_skel": float(seg_win_skel[b]),
                    "seg_max_marg": float(seg_win_marg[b]),
                }
            )
        mean_ce = float(np.mean(win_ce)) if win_ce else 0.0
        mean_hq = float(np.mean(win_hq)) if win_hq else 0.0
        mean_kl = float(np.mean(win_kl)) if win_kl else 0.0
        kap_eff = float(kappa) if use_brain else 0.0
        exp_ce_ppl = float(math.exp(min(mean_ce, 20.0)))
        aligned_hq_ppl = float(math.exp(min(mean_hq, 20.0)))
        exact_unif_ceil = float(math.exp(min(mean_hq + kap_eff, 20.0)))
        tel = {
            "expected_ce_ppl": round(exp_ce_ppl, 2),
            "aligned_entropy_ppl": round(aligned_hq_ppl, 2),
            "edge23d_exact_hq_uniform_ceiling": round(exact_unif_ceil, 2),
            "edge23d_exact_hq_ceiling_holds": bool(
                (mean_ce <= mean_hq + kap_eff + 1e-6)
                and ((max(win_kl) if win_kl else 0.0) <= kap_eff + 1e-6)
            ),
            "kappa_budget": kap_eff,
            "mean_slot_kl": round(mean_kl, 4),
            "n_winning_slots": int(len(win_ce)),
            "max_skeleton_kl": float(f"{win_max_skel:.3e}"),
            "max_fiber_marginal_err": float(f"{win_max_marg:.3e}"),
            "edge23d_uniform_ceiling_holds": bool(
                (max(win_kl) if win_kl else 0.0) <= kap_eff + 1e-6
            ),
        }
        return records, tel
