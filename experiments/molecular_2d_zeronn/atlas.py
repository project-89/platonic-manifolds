"""Pack selected atlas rows. Offline input preparation only, no molecular scoring."""
import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import scipy
from scipy.sparse import csr_matrix

from experiments import build_platonic_atlas_v2 as atlas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOKENS = ROOT / "experiments/molecular_2d_alignment/language.npz"
SIZE = 50257
COUNT_SHA = "311f12f620bf4b49b8c62a2de0d4a3f617c48a40528bca4a0cc3be4344321e20"


def sha(f):
    with f.open("rb") as inp:
        return file_digest(inp, "sha256").hexdigest()


def write(path, data):
    with path.open("x") as out:
        json.dump(data, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


def pack(u, s, vt, dim):
    # Same packing as the builder, with matched prefixes from one decomposition.
    k = dim // 2
    scale = np.sqrt(s[:k] / s[0])
    left = atlas.norm_rows(u[:, :k] * scale)
    right = atlas.norm_rows(vt[:k].T * scale)
    return (np.hstack((left, right)) / math.sqrt(2.)).astype(np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("highdim", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    out = args.out

    def git(*cmd):
        return subprocess.check_output(["git", *cmd], text=True, cwd=ROOT).strip()

    if git("status", "--porcelain") or out.resolve().is_relative_to(ROOT):
        raise SystemExit("Run inside a clean snapshot with fresh output elsewhere")
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((ROOT/"atlases/atlas_v2_1b_multidomain/manifest.json").read_bytes())
    if sha(TOKENS) != "c29277a6867107a18df2bbb01336d55239b32e485f9dff959c75ae2b856e0679":
        raise ValueError("Vocabulary changed")
    expected = meta["files"]["atlas_highdim_v2.npz"]["sha256"]
    write(out/"lock.json", dict(commit=git("rev-parse", "HEAD"), highdim=expected,
                               checkpoint=COUNT_SHA, token_slice=sha(TOKENS)))
    if sha(args.highdim) != expected or sha(args.checkpoint) != COUNT_SHA:
        raise ValueError("Archived inputs changed")
    with np.load(TOKENS) as t, np.load(args.highdim) as z:
        ids = t["ids"]
        if str(z["train_sha256"]) != meta["stream_sha256"] or not np.array_equal(
                t["1b_freq"], z["p1"][ids]):
            raise ValueError("1B token stream mismatch")
        selected = {k: z[k][ids] for k in ("u1_pmi", "w1_pmi", "u2_pmi", "w2_pmi")}
    print("Verified inputs and 1B rows", flush=True)
    with np.load(args.checkpoint) as z:
        prefix = json.loads(str(z["meta_json"]))
        if prefix["all_done"] or prefix["total_tokens"] != 9200205696:
            raise ValueError("Unexpected checkpoint")
        freq = z["unigram"]
        p1 = (freq + 0.5) / (float(freq.sum()) + 0.5 * SIZE)
        counts = csr_matrix((z["win5_data"], z["win5_indices"], z["win5_indptr"]),
                            shape=(SIZE, SIZE))
    raw = counts.nnz
    print(f"Window-5 entries {raw}", flush=True)
    m = atlas.build_shifted_ppmi_win5(counts, shift_k=5.)
    del counts
    print(f"Shifted PMI entries {m.nnz}", flush=True)
    u, s, vt = atlas._rand_svd_linop(lambda x: m @ x, lambda x: m.T @ x,
                                    SIZE, SIZE, rank=512, n_iter=4, seed=42, dtype=np.float32)
    full = dict(train_sha256=prefix["stream_sha"], p1=p1)
    for d in (768, 1024):
        name = f"z_spec_d{d}"
        full[name] = pack(u, s, vt, d)
        selected[name] = full[name][ids]
    selected.update(ids=ids, p1=p1[ids])
    if any(not np.isfinite(v).all() for v in selected.values()):
        raise ValueError("Nonfinite text view")
    with (out/"spectral_prefix.npz").open("xb") as f:
        np.savez(f, **full)
    with (out/"atlas_rows.npz").open("xb") as f:
        np.savez_compressed(f, **selected)
    write(out/"origin.json", dict(tier="PRELIMINARY / EXPLORATORY", prefix=prefix,
          numpy=np.__version__, scipy=scipy.__version__, raw_nnz=int(raw), ppmi_nnz=int(m.nnz),
          pre_run_bundle_sha256=sha(out/"lock.json"), subset_sha256=sha(out/"atlas_rows.npz"),
          full_sha256=sha(out/"spectral_prefix.npz"), n_tokens_used=len(ids),
          zero_rows={k:int(sum(~v.any(1))) for k, v in selected.items() if v.ndim == 2}))


if __name__ == "__main__":
    main()
