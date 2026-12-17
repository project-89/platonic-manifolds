"""Restore omitted vocabulary from the original L6 draws, checking the whole table hash."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from experiments.molecular_2d_crosswidth.build import GRID, l5, train, tag
from experiments.molecular_2d_positions.score import L6, SOURCES
from experiments.molecular_2d_positions.panel import TIER, clean, digest, save, seal, verify


def main(src, tok, out, workers):
    stamp = clean()
    verify(src)
    assert digest(src/"manifest.json")==digest(L6/"text/manifest.json")
    assert digest(tok)==SOURCES["gpt2_tokenizer.json"]
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,corpus=digest(src/"manifest.json"),
                              tokenizer=digest(tok),original=digest(L6/"banks/manifest.json")))
    l5.compile_window(out/"window.so")
    boundary = l5.word_starts(tok)
    # The historical export restricted the rows *saved* after fitting.
    # Request all rows, leaving the fitting algorithm and random seed unchanged.
    vocab = np.arange(l5.VOCAB)
    with ProcessPoolExecutor(workers) as pool:
        jobs = {tag(r,d):pool.submit(train,src,vocab,out,boundary,r,d) for r,d in GRID}
        for key, job in jobs.items():
            current = job.result()
            prior = json.loads((L6/"banks"/(key+".json")).read_bytes())
            for field in ("tokens","articles","ids","full_code","nnz"):
                if current[field]!=prior[field]:
                    raise ValueError((key,field))
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
                                verified=list(jobs)))
    seal(out)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
