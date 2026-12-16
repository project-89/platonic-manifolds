"""Stream pinned Common Pile PMC files, retaining the selected full articles locally."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import zlib

REV = "648b8cfc93953ca0663a9c96a8d842a91b98fb64"
PINS = {
    15:"05fca9479208d9c1c68ed21b8637f5bd55502a85fa9e24d72aa592d567d652cc",
    14:"6cbed91775366df40f9959fb16c888f4d87a2d26055370d0b7a6da43b3175cd3",
    13:"278c18b170c75cf724d34703cf64dde9256da703a069a24c4ed661ace190a1f9",
    12:"b88e3a29361fc4ebd7765cef4c0ec64d46b43382726392493634e8bfe65cc456",
}
# Select by publication venue, never by an evaluation term in article text.
CHEM = re.compile(r"\b(?:ACS|RSC|Chem\w*|Crystallogr\w*|Molecules|Organometallics|Catal\w*|"
                  r"Electrochem\w*|Langmuir|Dalton|Nanoscale|Macromolecules|Polym\w*|"
                  r"Carbohydr\w*|Pharmaceutics|Pharmaceuticals|Org Lett)\b",re.I)
ADJACENT = re.compile(r"chem|drug|pharm|biomol|material|catal|mol |nano|spectro|cryst",re.I)


def chunks(stream,h):
    buf = b""
    dec = zlib.decompressobj(31)
    while block:=stream.read(1024**2):
        h.update(block)
        while block:
            if dec.eof:
                dec = zlib.decompressobj(31)
            lines = (buf+dec.decompress(block)).split(b"\n")
            buf = lines.pop()
            yield from lines
            block = dec.unused_data
    if not dec.eof:
        raise ValueError("Incomplete download")
    if buf:
        yield buf


def main(i,folder):
    h = sha256()
    counts = Counter()
    venues = Counter()
    folder.mkdir()
    with (folder/"pool.gz").open("xb") as file, gzip.GzipFile(
            filename="",fileobj=file,mode="wb",compresslevel=2,mtime=0) as out:
        for n,line in enumerate(chunks(sys.stdin.buffer,h),1):
            if n%50000==0:
                print(i,n,counts,flush=True)
            if not line:
                continue
            r = json.loads(line)
            venue = re.split(r" \d{4}|;",r["metadata"].get("journal") or "")[0].strip()
            if not venue or len(r["text"])<3000:
                continue
            if CHEM.search(venue):
                category = "chemistry"
            elif not ADJACENT.search(venue) and sha256(r["id"].encode()).digest()[0]<21:
                category = "general"
            else:
                continue
            counts[category]+=1
            counts[category+"_chars"]+=len(r["text"])
            venues[category+"|"+venue]+=1
            out.write(category.encode()+b"\t"+line+b"\n")
    if h.hexdigest()!=PINS[i]:
        raise ValueError((i,h.hexdigest()))
    with (folder/"source.json").open("x") as out:
        json.dump(dict(revision=REV,index=i,digest=h.hexdigest(),rows=n,counts=counts,
                       venues=venues.most_common(80)),out,sort_keys=True,indent=1)
    print(i,"complete",counts)


if __name__=="__main__":
    main(int(sys.argv[1]),Path(sys.argv[2]))
