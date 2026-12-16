"""I5O. Represent measurements as independent sentences without fitting a map."""
from decimal import Decimal, ROUND_HALF_EVEN
from itertools import chain
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_hydration_balance import panel as prior
from experiments.molecular_2d_hydration_balance.panel import TIER, clean, digest, save
from experiments.molecular_2d_hydration_language.prepare import ATLAS, TOKENIZER
from experiments.molecular_2d_subspace.study import count_table, dictionaries, pool

HERE = prior.HERE.with_name("molecular_2d_hydration_continuous")
PIN = "6a6066f0b8db4f30c4bdf8b57946e47730919da45501a3a51c939c53fc9c2e40"
AXES = ("mp","dg")
FORMATS = ("native_digits","converted_digits","native_words","converted_words")
ARMS = ["atlas","counts",*(f"gaussian{i}" for i in range(8)),*(f"permute{i}" for i in range(8))]
LOW = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()


def integer(n):
    if not 0<=n<1000:
        raise ValueError(n)
    if n<20:
        return LOW[n]
    if n<100:
        return TENS[n//10]+(" "+LOW[n%10] if n%10 else "")
    return LOW[n//100]+" hundred"+(" "+integer(n%100) if n%100 else "")


def spell(value):
    whole,part = value.lstrip("-").split(".")
    return (("minus " if value.startswith("-") else "")+integer(int(whole))
            +" point "+" ".join(LOW[int(x)] for x in part))


def quantities(axis,number):
    # Two decimal places in native units. Convert that same printed quantity exactly.
    native = Decimal(str(number)).quantize(Decimal(".01"),rounding=ROUND_HALF_EVEN)
    if axis=="mp":
        converted = native+Decimal("273.15")
    elif axis=="dg":
        converted = native*Decimal("4.184")
    else:
        raise KeyError(axis)
    return format(native,"f"),format(converted,"f")


def phrases(axis,number):
    native,converted = quantities(axis,number)
    if axis=="mp":
        frame = "The melting point is {} {}."
        units = ["degrees Celsius","kelvin"]
    else:
        frame = "The free energy of hydration is {} {}."
        units = ["kilocalories per mole","kilojoules per mole"]
    return [frame.format(value,unit) for value,unit in
            zip([native,converted,spell(native),spell(converted)],units*2)]


def membership():
    body = prior.panel()
    gap = prior.sensitivity(body)
    def used(two_tasks):
        return set(chain.from_iterable(chain.from_iterable(two_tasks.values())))
    direct = used(body["pairs"]["direct"])
    indirect = used(body["pairs"]["indirect"])
    eligible = {i for i,r in enumerate(body["rows"]) if r["group"]=="direct"}
    unused = eligible-direct-used(gap["direct_gap"])
    samples = dict(direct=sorted(direct),unused=sorted(unused),indirect=sorted(indirect))
    if [len(s) for s in samples.values()]!=[50,18,160]:
        raise ValueError("Panel size")
    keys = [body["rows"][i]["ik14"] for s in samples.values() for i in s]
    if len(set(keys))!=len(keys):
        raise ValueError("Duplicate molecule")
    return body["rows"],samples


def check_prior():
    path = prior.HERE/"receipts.sha256"
    if digest(path)!=PIN:
        raise ValueError("I5M seal")
    for line in path.read_text().splitlines():
        key,f = line.split(maxsplit=1)
        if digest(prior.HERE/f)!=key:
            raise ValueError(f)


def texts():
    rows,samples = membership()
    table = []
    for group,ids in samples.items():
        for i in ids:
            row = rows[i]
            table.append(dict(group=group,index=i,ik14=row["ik14"],bands=row["bands"],
                              **{axis:dict(value=row[axis],texts=phrases(axis,row[axis])) for axis in AXES}))
    return dict(tier=TIER,formats=list(FORMATS),rows=table)


def prepare(base,dest):
    stamp = clean()
    check_prior()
    if digest(base/"spectral_prefix.npz")!=ATLAS or digest(base/"gpt2_tokenizer.json")!=TOKENIZER:
        raise ValueError("Language input pin")
    table = texts()
    dest.mkdir()
    save(dest/"texts.json",table)
    save(dest/"pre.json",dict(tier=TIER,commit=stamp,prior=PIN,texts=digest(dest/"texts.json"),
        atlas=ATLAS,tokenizer=TOKENIZER))
    sentences = [text for row in table["rows"] for axis in AXES for text in row[axis]["texts"]]
    counts,lens,vocab,p,vectors = count_table(base,sentences)
    counts = counts[-len(sentences):]
    cols = np.unique(counts.indices)
    data = dict(lengths=lens,vocabulary=vocab[cols],counts=counts[:,cols].toarray())
    # Only the words actually used are needed to replay every phrase kernel.
    for key,book in dictionaries(vocab,p,vectors):
        if book is not None:
            data[key] = book[cols]
            if key=="atlas":
                np.testing.assert_allclose(pool(counts,book),pool(counts[:,cols],data[key]),
                                           atol=1e-12,rtol=0)
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Nonfinite inputs")
    np.savez_compressed(dest/"inputs.npz",**data)
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
         inputs=digest(dest/"inputs.npz"),sentences=len(sentences),tokens=len(cols)))
    print(digest(dest/"inputs.npz"),len(sentences),len(cols))


if __name__=="__main__":
    prepare(*map(Path,sys.argv[1:]))
