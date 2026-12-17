"""Acquire exact-key ChEBI and Wikipedia leads. No language scores or labels selected."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from rdkit import Chem
from experiments.molecular_2d_matrix.prepare import ROOT, components, save, digest
from experiments.molecular_2d_literature.panel import past
from experiments.molecular_2d_multiview.prepare import chebi_definitions, TIER

REV = "12b2c61d0143b0ac0b52f8facbdda18d6d2aa98b"
URL = f"https://raw.githubusercontent.com/cheminfo/wikipedia/{REV}/public/smiles.txt"
PIN = "0c3e36a15438602d52b2b5c9e2713372aec44118e8fa03bca54fc532b82597f7"
UA = "Project89MoleculeStudy/1.0 (https://github.com/project-89/platonic-manifolds) Python"
API = "https://en.wikipedia.org/w/api.php"


def lines(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def emit(p,rows):
    with p.open("x") as f:
        for r in rows:
            print(json.dumps(r,sort_keys=True,ensure_ascii=False),file=f)


def prepare(dest,mx,sub,mv,asp,rep,lit,cross):
    dest.mkdir(exist_ok=True)
    raw = dest/"smiles.txt"
    if not raw.exists():
        with urlopen(Request(URL,headers={"User-Agent":UA}),timeout=30) as response:
            with raw.open("xb") as f:
                f.write(response.read())
    if digest(raw)!=PIN:
        raise ValueError("Unexpected SMILES list")
    print("SMILES verified",flush=True)
    titles = defaultdict(list)
    for line in raw.read_text().splitlines():
        if "\t" in line:
            name,sm = line.split("\t")[:2]
            titles[name].append(sm)
    sdf = mv/"pinned/chebi_3_stars.sdf.gz"
    if digest(sdf)!=json.loads((ROOT/"results/molecular_2d_multiview/chebi.json").read_bytes())["sha256"]:
        raise ValueError("ChEBI release")
    chebi = chebi_definitions(sdf)
    print("Definitions parsed",flush=True)
    keys,scaffolds,_,_,_,_ = past(mx,sub,mv,asp,rep)
    for r in lines(lit/"panel/queries.jsonl"):
        keys.add(r[3])
        scaffolds.add(r[4])
    fit = {Chem.MolToInchiKey(Chem.MolFromSmiles(r["smiles"])):r["a_source"]
           for r in lines(asp/"panel.jsonl") if r["split"]=="fit"}
    assert len(fit)==138
    print("History",len(keys),flush=True)
    for r in lines(cross/"pairs.jsonl"):
        keys.add(r["key"])
        scaffolds.add(r["scaffold"])
    rows = []
    reject = Counter()
    for name,strings in sorted(titles.items()):
        if len(strings)!=1 or "|" in name:
            reject["ambiguous_title"]+=1
            continue
        sm = strings[0]
        if not sm or "." in sm:
            continue
        mol = Chem.MolFromSmiles(sm)
        if mol is None or not 6<=mol.GetNumHeavyAtoms()<=50:
            continue
        ik = Chem.MolToInchiKey(mol)
        if not ik or len(chebi.get(ik,()))!=1:
            continue
        chebi_id,label,definition = chebi[ik][0]
        key,scaf,_ = components(mol)
        if fit.get(ik)==chebi_id:
            role="fit"
        elif key in keys or scaf and scaf in scaffolds:
            continue
        else:
            role="fresh_multi" if scaf else "fresh_simple"
        rows.append(dict(title=name,ik=ik,key=key,smiles=sm,chebi_id=chebi_id,label=label,
                         definition=definition,scaffold=scaf,multiring=bool(scaf),
                         fresh=role!="fit",role=role))
    ambiguity = Counter(r["ik"] for r in rows)
    rows = [r for r in rows if ambiguity[r["ik"]]==1]
    reject["multiple_titles_for_key"]=sum(v for v in ambiguity.values() if v>1)
    emit(dest/"candidates.jsonl",rows)
    counts = Counter(r["role"] for r in rows)
    save(dest/"inventory.json",dict(tier=TIER,url=URL,smiles_sha256=PIN,chebi_sha256=digest(sdf),
        chebi="ChEBI release 258 / CC BY 4.0",chebi_url="https://www.ebi.ac.uk/chebi/downloads",
        wikipedia="English Wikipedia contributors / CC BY-SA 4.0, subject to page-specific credits",
        wiki_license="https://creativecommons.org/licenses/by-sa/4.0/",
        chebi_license="https://creativecommons.org/licenses/by/4.0/",n_titles=len(titles),
        candidates=digest(dest/"candidates.jsonl"),counts=counts,exclusions=reject,
        historic=digests(lit,cross)))
    print(counts,flush=True)


def digests(lit,cross):
    return dict(l5=digest(lit/"panel/queries.jsonl"),l6=digest(cross/"pairs.jsonl"))


def request(raw,name,titles):
    url = API+"?"+urlencode(dict(action="query",format="json",formatversion=2,
      prop="extracts|revisions|info|pageprops",rvprop="ids|timestamp",ppprop="disambiguation",
      exintro=1,explaintext=1,exlimit=len(titles),maxlag=10,titles="|".join(titles)))
    for i in range(5):
        f=raw/f"{name}-{i}.json"
        if not f.exists():
            time.sleep(0.5)
            try:
                with urlopen(Request(url,headers={"User-Agent":UA}),timeout=22) as response:
                    body=response.read()
            except HTTPError as e:
                body=e.read()
                time.sleep(max(2**i,int(e.headers.get("Retry-After",1) or 1)))
            except OSError as e:
                print("Network",name,i,type(e).__name__,flush=True)
                time.sleep(2**i)
                continue
            with f.open("xb") as out:
                out.write(body)
        try:
            data=json.loads(f.read_bytes())
        except ValueError:
            continue
        if not data.get("query",{}).get("pages") or "continue" in data:
            print("API",name,i,data.get("error",{}).get("code"),data.get("continue"),flush=True)
            time.sleep(2**i)
            continue
        return data["query"],f.name,dict(url=url,sha256=digest(f))
    raise RuntimeError("No complete API reply for "+name)


def materialize(group,reply,file,sha,seen):
    normalized={v["from"]:v["to"] for v in reply.get("normalized",[])}
    pages={v.get("title"):v for v in reply["pages"]}
    for r in group:
        title=normalized.get(r["title"],r["title"])
        p=pages.get(title,{})
        if not p or "missing" in p or "invalid" in p:
            yield "missing",r
        elif "redirect" in p or "disambiguation" in p.get("pageprops",{}):
            yield "redirect_or_ambiguous",r
        elif not p.get("extract","").strip() or not p.get("revisions"):
            yield "empty",r
        elif p["pageid"] in seen or p["ns"]!=0:
            yield "duplicate_or_nonarticle",r
        else:
            revision=p["revisions"][0]
            if revision["revid"]!=p["lastrevid"]:
                yield "unstable_revision",r
                continue
            seen.add(p["pageid"])
            rev=revision["revid"]
            row=dict(r,page_title=title,pageid=p["pageid"],revid=rev,timestamp=revision["timestamp"],
                lead=p["extract"],url=f"https://en.wikipedia.org/w/index.php?oldid={rev}",
                author="English Wikipedia contributors",license="CC BY-SA 4.0",
                chebi_url="https://www.ebi.ac.uk/chebi/searchId.do?chebiId="+r["chebi_id"],
                chebi_license="CC BY 4.0",batch=file,sha256=sha)
            yield "retained",row


def fetch(dest):
    raw=dest/"raw"
    raw.mkdir(exist_ok=True)
    if digest(dest/"candidates.jsonl")!=json.loads((dest/"inventory.json").read_text())["candidates"]:
        raise ValueError("Candidate hash")
    selected=lines(dest/"candidates.jsonl")
    batches,rows,rejected,seen = {},[],[],set()
    for role,fname in (("fresh_multi","multi"),("fit","fit"),("fresh_simple","simple")):
        candidates=[r for r in selected if r["role"]==role]
        new=[]
        for i in range(0,len(candidates),20):
            group=candidates[i:i+20]
            response,file,receipt=request(raw,f"{fname}-{i:04}",[r["title"] for r in group])
            batches[file]=receipt
            for status,r in materialize(group,response,file,receipt["sha256"],seen):
                if status=="retained":
                    new.append(r)
                else:
                    rejected.append(dict(title=r["title"],status=status,batch=file))
            print(fname,i,len(new),flush=True)
        tranche=dest/(fname+".jsonl")
        if not tranche.exists():
            emit(tranche,new)
        elif lines(tranche)!=new:
            raise ValueError("Changed tranche")
        rows.extend(new)
    emit(dest/"pairs.jsonl",rows)
    save(dest/"sources.json",dict(tier=TIER,inventory=digest(dest/"inventory.json"),batches=batches,
        rejected=rejected,retained=Counter(r["role"] for r in rows),user_agent=UA,
        pairs=digest(dest/"pairs.jsonl"),raw={p.name:digest(p) for p in sorted(raw.glob("*.json"))}))
    save(dest/"manifest.json",{f.name:digest(f) for f in sorted(dest.iterdir())
        if f.suffix in (".json",".jsonl",".txt") and f.is_file()})
    print("Finished",Counter(r["role"] for r in rows),Counter(r["status"] for r in rejected),flush=True)


if __name__=="__main__":
    dict(prepare=prepare,fetch=fetch)[sys.argv[1]](*map(Path,sys.argv[2:]))
