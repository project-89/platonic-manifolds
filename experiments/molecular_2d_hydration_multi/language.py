"""I5L. Crossed descriptions of two properties. No names, structures or outcomes."""
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from experiments.molecular_2d_hydration_language.prepare import (
    ATLAS, TOKENIZER, QWEN, TIER, clean, save, digest, count_table, dictionaries, pool, old)

HERE = old.ROOT/"results/molecular_2d_hydration_multi"


def texts():
    frames = [
        ("Hydration is {h} favorable. The melting point is {b}.",
         "highly moderately slightly", "low moderate high"),
        ("The melting point falls in the {b} range. The free energy drop on hydration is {h}.",
         "large medium small", "lower middle upper"),
        ("The free energy of hydration is {h} negative. The melting point is in the {b} group.",
         "very fairly barely", "bottom central top"),
        ("The melting temperature lies in the {b} band. Transfer from gas to water brings a {h} reduction in free energy.",
         "substantial modest minor", "lowest intermediate highest"),
        ("Moving from gas into water is {h} favorable. The solid melts at a comparatively {b} temperature.",
         "extremely markedly mildly", "cool mild warm"),
        ("Melting requires a temperature in the {b} group on an ascending scale. The free energy benefit of hydration is {h}.",
         "considerable limited tiny", "first second last")]
    return dict(tier=TIER,rows=[dict(family=family,cell=3*i+j,text=frame.format(h=h,b=b))
        for family,(frame,hydration,melting) in zip("ABCDEF",frames)
        for i,h in enumerate(hydration.split()) for j,b in enumerate(melting.split())])


def check_tokens(path,phrases,prefix):
    tok = Tokenizer.from_file(str(path))
    changes, lengths = [], []
    for i in range(0,54,9):
        seqs = [tok.encode(prefix+" "+s,add_special_tokens=False).ids for s in phrases[i:i+9]]
        if len(set(map(len,seqs)))!=1 or len(set(map(tuple,seqs)))!=9:
            raise ValueError((i,list(map(len,seqs))))
        lengths.append(len(seqs[0]))
        changes.append({t for col in zip(*seqs) if len(set(col))>1 for t in col})
    if set.union(*changes[:3]) & set.union(*changes[3:]):
        raise ValueError("A varying token was reused")
    return dict(lengths=lengths,changing_tokens=[sorted(c) for c in changes])


def prepare(base,qwen,dest):
    stamp = clean()
    if (digest(base/"spectral_prefix.npz")!=ATLAS or digest(base/"gpt2_tokenizer.json")!=TOKENIZER
            or digest(qwen/"tokenizer.json")!=QWEN or json.loads((HERE/"texts.json").read_bytes())!=texts()):
        raise ValueError("Input pin")
    phrases = [r["text"] for r in texts()["rows"]]
    dest.mkdir()
    save(dest/"language_pre.json",dict(tier=TIER,commit=stamp,panel=digest(HERE/"texts.json"),
         atlas=ATLAS,tokenizer=TOKENIZER,qwen=QWEN,
         gpt2_tokens=check_tokens(base/"gpt2_tokenizer.json",phrases,""),
         qwen_tokens=check_tokens(qwen/"tokenizer.json",phrases,"Properties:")))
    counts,lens,vocab,p,vectors = count_table(base,phrases)
    counts = counts[-54:]
    used = np.unique(counts.indices)
    data = dict(counts=counts[:,used].toarray(),lengths=lens,vocabulary=vocab[used])
    for key,dictionary in dictionaries(vocab,p,vectors):
        if dictionary is not None:
            data[key] = pool(counts,dictionary)
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite language input")
    np.savez_compressed(dest/"language.npz",**data)
    save(dest/"language.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"language_pre.json"),
         output=digest(dest/"language.npz")))
    print(digest(dest/"language.npz"))


if __name__=="__main__":
    prepare(*map(Path,sys.argv[1:]))
