"""Download public PubChem annotations and property records. Keep retries separately."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/"
NCI = BASE+"pug_view/annotations/heading/Record%20Description/JSON?heading_type=Compound&source=NCI%20Thesaurus%20(NCIt)&page="
CHEBI = BASE+"pug/substance/sourceall/ChEBI/cids/JSON?list_return=flat"
PROPS = ("SMILES,IUPACName,InChIKey,MolecularWeight,XLogP,TPSA,HBondDonorCount,"
         "HBondAcceptorCount,RotatableBondCount,HeavyAtomCount,ExactMass,Complexity,Title")


def get(root,name,url,key,log):
    path = root/(name+".json")
    for i in range(6):
        if not path.exists():
            time.sleep(.5+2**i-1)
            subprocess.run(["curl","-g","-sSL","--max-time","90","-o",str(path),url],check=False)
        try:
            raw=path.read_bytes()
            doc=json.loads(raw)
            record=doc[key]
            log[path.name]=dict(url=url,sha256=sha256(raw).hexdigest())
            return record
        except (FileNotFoundError,ValueError,KeyError):
            if path.exists():
                path.rename(root/(name+f".failed-{time.time_ns()}"))
    raise RuntimeError(name)


def acquire(root):
    root.mkdir(exist_ok=True)
    log={}
    ids=set(get(root,"chebi-cids",CHEBI,"IdentifierList",log)["CID"])
    nci=set()
    for page in range(1,18):
        block=get(root,f"nci-{page:02}",NCI+str(page),"Annotations",log)
        if block["Page"]!=page or block["TotalPages"]!=17:
            raise ValueError("Changed NCIt export")
        for item in block["Annotation"]:
            if item["SourceName"]!="NCI Thesaurus (NCIt)":
                raise ValueError("Source mismatch")
            linked=item.get("LinkedRecords",{}).get("CID",[])
            if len(linked)==1:
                nci.add(linked[0])
        print(page,len(nci),len(nci&ids),flush=True)
    keep=sorted(nci&ids)
    for start in range(0,len(keep),120):
        chunk=keep[start:start+120]
        url=BASE+"pug/compound/cid/"+",".join(map(str,chunk))+"/"
        props=get(root,f"property-{start:05}",url+"property/"+PROPS+"/JSON","PropertyTable",log)
        desc=get(root,f"words-{start:05}",url+"description/JSON","InformationList",log)
        print(start,len(props["Properties"]),sum(r.get("DescriptionSourceName")=="ChEBI" for r in desc["Information"]),flush=True)
    with (root/"sources.json").open("x") as f:
        json.dump(log,f,sort_keys=True,indent=1)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dest",type=Path)
    acquire(p.parse_args().dest)
