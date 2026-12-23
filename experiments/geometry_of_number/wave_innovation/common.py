"""Shared interface to the frozen R-J5b simulator, ledgers and probe layout."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/"results/geometry_of_number/wave_innovation"
PRIOR = HERE.parent/"wave_locality"
original_path = sys.path.copy()
sys.path.insert(0,str(PRIOR))
import device as d
import observers as p
import decision as old_scores
from diagnostics import verify_source
# The predecessor inserts two further directories containing common module names.
sys.path[:] = original_path

PRACTICE, DEV, TEST = (tuple(range(start,start+count)) for start,count in
                       [(531000,24),(532000,48),(533000,128)])
SITE_P, SITE_D, SITE_T = 3, 1, 7
SIDES = ("shared","instant")


@dataclass(frozen=True)
class Config:
    scale: float = .45
    tau: float = 6.
    drag: float = .12
    k: float = 1.


def code(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def arrays(data):
    buf = BytesIO()
    np.savez(buf,**dict(sorted(data.items())))
    return buf.getvalue()


def sha(b):
    return sha256(b).hexdigest()


def hashes(folder,names):
    return "".join(f"{sha((folder/name).read_bytes())}  {name}\n"
                   for name in sorted(names)).encode()


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT).decode().strip()
