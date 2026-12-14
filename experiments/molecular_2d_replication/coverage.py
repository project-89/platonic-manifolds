"""Post-run diagnostic for repeated local fingerprints. No new fits or threshold selection."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_matrix.prepare import save
from experiments.molecular_2d_matrix.graph import verify
from .prepare import SETS,TIER


def main(root,out):
    verify(root/"raw")
    verify(root/"analysis")
    rows=json.loads((root/"panel/selection.json").read_bytes())["rows"]
    result={}
    with (np.load(root/"raw/molecules.npz") as d,np.load(root/"analysis/jackknife.npz") as jack,
          np.load(root/"raw/language.npz") as lang):
        for name in SETS:
            ids=d[name]
            peak=d["peak"][ids]
            high=peak.reshape(-1,2).max(1)
            drops=[]
            for idx in np.flatnonzero(high==1):
                omit={k:v[idx].tolist() for k,v in jack.items() if "_"+name in k}
                drops.append(dict(pair=int(idx),ids=[rows[i]["id"] for i in ids[2*idx:2*idx+2]],
                                  gains=omit))
            result[name]=dict(molecules=len(ids),matrix_or_l3a_ge_40=int((peak>=.4).sum()),
                pairs_both_below_40=int((high<.4).sum()),exact_fingerprint_pair_omissions=drops,
                median_tokens={a:float(np.median(lang[name+a+"_lengths"])) for a in "sf"})
        unique=len(set(map(bytes,d["fp"])))
    save(out,dict(tier=TIER,scope="Post hoc description of matrix and L3A proximity only",
                  lexical_counts="GPT-2 tokenizer",unique_test_ecfp4=unique,panels=result))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
