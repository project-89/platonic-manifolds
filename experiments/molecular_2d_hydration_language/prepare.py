"""I5K: independent evaluation phrasings. Never read test labels during pooling."""
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from experiments.molecular_2d_hydration_residual.panel import TIER, digest, save, clean, old
from experiments.molecular_2d_hydration_matched.panel import texts as cd
from experiments.molecular_2d_subspace.study import count_table, dictionaries, pool

HERE = old.ROOT/"results/molecular_2d_hydration_language"
ATLAS = "45115d02c6e72e24f6fce5c851a5b49e9d4b8c67e828e4fcc9926b265ef5c404"
TOKENIZER = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
QWEN = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"


def texts():
    scales = [
        ("The free energy benefit of hydration is {}.", ("enormous","considerable","moderate","minor","absent")),
        ("Returning the molecule from water to the gas phase requires a {} increase in free energy.",
         ("massive","sizable","limited","tiny")),
        ("The free energy of hydration is {} negative.", ("exceptionally","markedly","mildly","barely","not")),
        ("The reduction in free energy on transfer from gas to water is {}.",
         ("huge","substantial","intermediate","slight","absent"))]
    rows = []
    for c,(frame,levels) in zip("EFGH",scales):
        seq = [frame.format(v) for v in levels]
        if c=="F":
            seq.append("Returning the molecule from water to the gas phase requires no increase in free energy.")
        rows.extend(dict(family=c,band=i,text=s) for i,s in enumerate(seq))
    return dict(tier=TIER,rows=rows)


def wording_check(path,phrases,prefix):
    tok = Tokenizer.from_file(str(path))
    blocks = [[tok.encode(prefix+" "+v,add_special_tokens=False).ids for v in phrases[h:h+4]]
              for h in range(0,40,5)]
    lengths,changes = [],[]
    for block in blocks:
        if len(set(map(len,block)))!=1:
            raise ValueError(block)
        lengths.append(len(block[0]))
        changes.append({t for ts in zip(*block) if len(set(ts))>1 for t in ts})
    if set.union(*changes[:4]) & set.union(*changes[4:]):
        raise ValueError("A varying token also varied during fitting")
    return dict(lengths=lengths,changing_tokens=[sorted(v) for v in changes])


def prepare(base,qwen,dest):
    stamp = clean()
    if (digest(base/"spectral_prefix.npz")!=ATLAS or digest(base/"gpt2_tokenizer.json")!=TOKENIZER
            or digest(qwen/"tokenizer.json")!=QWEN or json.loads((HERE/"texts.json").read_bytes())!=texts()):
        raise ValueError("Input pin")
    phrases = [r["text"] for r in old.texts()["rows"]+cd()["rows"]+texts()["rows"]]
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=stamp,panel=digest(HERE/"texts.json"),
         atlas=ATLAS,tokenizer=TOKENIZER,qwen=QWEN,
         gpt2_tokens=wording_check(base/"gpt2_tokenizer.json",phrases,""),
         qwen_tokens=wording_check(qwen/"tokenizer.json",phrases,"Properties:")))
    counts,lens,vocab,p,vectors = count_table(base,phrases)
    counts = counts[-40:]
    used = np.unique(counts.indices)
    data = dict(counts=counts[:,used].toarray(),lengths=lens,vocabulary=vocab[used])
    for key,dictionary in dictionaries(vocab,p,vectors):
        if dictionary is not None:
            data[key] = pool(counts,dictionary)
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite language input")
    # The first 20 must agree with the actual fitting languages of I5J.
    from experiments.molecular_2d_hydration_families import measure as i
    for index,folder in enumerate((i.old.HERE,i.prev.HERE)):
        with np.load(folder/"features.npz") as z:
            for key in ("atlas",*(f"gaussian{k}" for k in range(8))):
                np.testing.assert_allclose(data[key][index*10:(index+1)*10],z[key],rtol=0,atol=1e-12)
    np.savez_compressed(dest/"language.npz",**data)
    save(dest/"language.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
         output=digest(dest/"language.npz")))
    print(digest(dest/"language.npz"))


if __name__=="__main__":
    prepare(*map(Path,sys.argv[1:]))
