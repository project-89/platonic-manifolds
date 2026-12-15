"""Verify the complete Qwen shard on stdin and retain only the block-seven MLP."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT/"experiments/molecular_2d_gpu/models.json").read_bytes())["7"]
FIRST = "model-00001-of-00004.safetensors"
SECOND = "model-00002-of-00004.safetensors"
SUBSET = "block7-mlp.safetensors"
KEYS = {f"model.layers.6.mlp.{key}_proj.weight" for key in ("down","gate","up")}


def extract(src, dest):
    dest.mkdir(parents=True, exist_ok=True)
    output = dest/SUBSET
    pin = output.with_suffix(".json")
    if output.exists() or pin.exists():
        raise FileExistsError("Use a fresh destination for the MLP subset")
    original, subset = sha256(), sha256()
    size = src.read(8)
    n, = struct.unpack("<Q",size)
    if n > 100_000_000:
        raise ValueError("Unexpected safetensors header")
    raw = src.read(n)
    original.update(size)
    original.update(raw)
    header = json.loads(raw)
    spans = sorted((*header[k]["data_offsets"],k) for k in KEYS)
    table = {}
    total = 0
    for a,b,key in spans:
        if header[key]["dtype"]!="BF16" or b-a!=2*3584*18944:
            raise ValueError("Unexpected MLP tensor")
        table[key] = dict(dtype="BF16", shape=header[key]["shape"],
                          data_offsets=[total,total+b-a])
        total += b-a
    meta = json.dumps(table,separators=(",",":"),sort_keys=True).encode()
    meta += b" "*(-len(meta)%8)
    prefix = struct.pack("<Q",len(meta)) + meta
    with NamedTemporaryFile(dir=dest,prefix="block7-",suffix=".part",delete=False) as part:
        part.write(prefix)
        subset.update(prefix)
        pos = 0
        while block := src.read(4*1024*1024):
            original.update(block)
            end = pos+len(block)
            for a,b,_ in spans:
                if a < end and b > pos:
                    piece = memoryview(block)[max(0,a-pos):min(len(block),b-pos)]
                    part.write(piece)
                    subset.update(piece)
            pos = end
        if original.hexdigest()!=SPEC["files"][SECOND] or part.tell()!=len(prefix)+total:
            raise ValueError("Full shard SHA-256 or subset size mismatch")
    Path(part.name).rename(output)
    receipt = dict(revision=SPEC["revision"],source=SECOND,source_sha256=original.hexdigest(),
                   subset=SUBSET,sha256=subset.hexdigest(),keys=sorted(KEYS))
    with pin.open("x") as f:
        json.dump(receipt,f,sort_keys=True,indent=1)
        f.write("\n")
    print(SUBSET,subset.hexdigest())


if __name__ == "__main__":
    extract(sys.stdin.buffer, Path(sys.argv[1]))
