"""Fetch only the missing PubChem structures for the previously pinned NCIt annotations."""
from pathlib import Path
import json
import sys

from experiments.molecular_2d_matrix.prepare import digest, save
from experiments.molecular_2d_multiview.acquire import get, BASE, PROPS
from experiments.molecular_2d_multiview.prepare import HERE


def missing(src):
    ids=set()
    if digest(src/"sources.json")!=digest(HERE/"sources.json"):
        raise ValueError("Unpinned annotations")
    covered=set()
    for f,spec in json.loads((src/"sources.json").read_bytes()).items():
        if digest(src/f)!=spec["sha256"]:
            raise ValueError(f)
        doc=json.loads((src/f).read_bytes())
        if f.startswith("nci-"):
            for x in doc["Annotations"]["Annotation"]:
                cids=x.get("LinkedRecords",{}).get("CID",[])
                if len(cids)==1:
                    ids.add(cids[0])
        if f.startswith("property-"):
            covered.update(row["CID"] for row in doc["PropertyTable"]["Properties"])
    return sorted(ids-covered)


def main(src,out):
    ids=missing(src)
    out.mkdir(exist_ok=True)
    log={}
    for i in range(0,len(ids),120):
        chunk=ids[i:i+120]
        url=BASE+"pug/compound/cid/"+",".join(map(str,chunk))+"/property/"+PROPS+"/JSON"
        rows=get(out,"extra-%04d"%i,url,"PropertyTable",log)["Properties"]
        if sorted(x["CID"] for x in rows)!=chunk:
            raise ValueError("Incomplete PubChem response")
        print(i,len(rows),flush=True)
    save(out/"extra.json",log)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
