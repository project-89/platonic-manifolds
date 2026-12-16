"""Freeze journal-based draws. Only the overlap screen can read target wording."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import ahocorasick
import numpy as np
import tiktoken
from tiktoken_ext.openai_public import r50k_pat_str
from tokenizers import Tokenizer

from experiments.molecular_2d_domain.corpus import TIER, blacklist
from experiments.molecular_2d_matrix.prepare import SOURCES, digest, save, clean
from experiments.molecular_2d_matrix.graph import verify
from .acquire import PINS
from .panel import OLD

BUDGET = 100_000_000
GROUPS = ("chemistry","general")
KEYS = [c+"_"+r for c in GROUPS for r in "ab"]
WORDS = re.compile(r"[^a-z0-9]+")
REMOVE = re.compile(r"https?://\S+|\{#[^}]*\}|\[?@\w[\w:.\-]*\]?|[=_\-]{4,}")
GAPS = re.compile(r"\s+")
ENC = DENY = None


def codec(file):
    # Recover the original GPT-2 bytes from the pinned ByteLevel vocabulary.
    vocab = json.loads(file.read_bytes())["model"]["vocab"]
    printable = list(range(33,127))+list(range(161,173))+list(range(174,256))
    rest = [v for v in range(256) if v not in printable]
    byte = dict(zip(map(chr,printable+list(range(256,256+len(rest)))),printable+rest))
    ranks = {bytes(byte[c] for c in s):i for s,i in vocab.items() if i<50256}
    return tiktoken.Encoding("pinned-gpt2",pat_str=r50k_pat_str,mergeable_ranks=ranks,special_tokens={})


def init(tok,texts):
    global ENC,DENY
    ENC = codec(tok)
    DENY = ahocorasick.Automaton()
    for grams in blacklist(texts).values():
        for gram in grams:
            DENY.add_word(" "+" ".join(gram)+" ",True)
    DENY.make_automaton()


def blocked(s):
    return next(DENY.iter(" "+s+" "),None) is not None


def prepare(chunk):
    articles = []
    removed = 0
    for line in chunk:
        cat,row = line.split(b"\t",1)
        r = json.loads(row)
        passages,normalized = [],[]
        for par in r["text"].split("\n\n"):
            if len(par)<40:
                continue
            par = GAPS.sub(" ",REMOVE.sub(" ",par)).strip()
            if len(par)<40:
                continue
            canonical = WORDS.sub(" ",par.lower()).strip()
            if not canonical or blocked(canonical):
                removed += 1
                continue
            passages.append(par)
            normalized.append(canonical)
        full = " ".join(normalized)
        if len(full)<1500 or blocked(full):
            continue
        key = sha256(full.encode()).hexdigest()
        ids = np.asarray(ENC.encode_ordinary(" "+" ".join(passages)),dtype=np.uint16)
        journal = re.split(r" \d{4}|;",r["metadata"]["journal"])[0].strip()
        articles.append((cat.decode(),r["id"],journal,key,ids))
    return articles,removed


def batches(files):
    for path in files:
        with gzip.open(path/"pool.gz","rb") as f:
            while group:=f.readlines(2**20):
                yield group


def main(old,panel,tok,sources,out):
    stamp = clean()
    if digest(tok)!=SOURCES["gpt2_tokenizer.json"] or digest(old/"manifest.json")!=digest(OLD/"panels/manifest.json"):
        raise ValueError("Historical input")
    verify(old)
    verify(panel)
    files = sorted([p.parent for p in sources.glob("*/source.json")])
    pins = {}
    for path in files:
        record = json.loads((path/"source.json").read_bytes())
        if record["digest"]!=PINS[record["index"]]:
            raise ValueError("Source pin")
        pins[path.name] = digest(path/"pool.gz")
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,sources=pins,panel=digest(panel/"manifest.json"),
         prior=digest(old/"manifest.json"),tokenizer=digest(tok)))
    text = json.loads((old/"texts.json").read_bytes())
    targets = text["prose"]+text["query"][:512]+text["chebi"]+text["ncit"]+[
        json.loads(r)[2] for r in (panel/"queries.jsonl").read_text().splitlines()]
    enc = codec(tok)
    probe = [" "+s for s in targets]
    assert all(a.ids==enc.encode_ordinary(t) for a,t in zip(
        Tokenizer.from_file(str(tok)).encode_batch(probe,add_special_tokens=False),probe))
    used,seen,articles = set(),set(),{k:[] for k in KEYS}
    total = Counter()
    with ProcessPoolExecutor(3,initializer=init,initargs=(tok,targets)) as pool:
        # Bounded batches avoid buffering full corpora as process arguments.
        it = iter(batches(files))
        from itertools import islice
        while part:=list(islice(it,96)):
            for batch,drop in pool.map(prepare,part):
                total["excluded_paragraphs"] += drop
                for cat,pmc,venue,key,ids in batch:
                    if pmc in used or key in seen:
                        total["duplicates"]+=1
                        continue
                    used.add(pmc)
                    seen.add(key)
                    arm = cat+"_"+"ab"[int(key[:2],16)%2]
                    priority = sha256(("L5/"+pmc).encode()).hexdigest()
                    articles[arm].append((priority,pmc,venue,key,ids))
                    total[arm] += len(ids)
            print(dict(total),flush=True)
    stats = {}
    for arm,items in articles.items():
        left = BUDGET
        chosen,rows,venues = [],[],Counter()
        for _,pmc,venue,key,ids in sorted(items):
            ids = ids[:left]
            chosen.append(ids)
            rows.append([pmc,key,len(ids)])
            venues[venue] += len(ids)
            left -= len(ids)
            if not left:
                break
        if left:
            raise ValueError((arm,left,total))
        data = np.concatenate(chosen)
        ends = np.cumsum([len(a) for a in chosen])
        np.savez(out/(arm+".npz"),token=data,end=ends)
        save(out/(arm+".json"),rows)
        stats[arm] = dict(articles=len(rows),tokens=len(data),top_journals=venues.most_common(12))
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),available=total,arms=stats))
    save(out/"manifest.json",{f.name:digest(f) for f in sorted(out.iterdir())})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
