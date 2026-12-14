"""Rebuild the 1,011 ordered mechanism targets from archived ChEMBL pages.

Run `python mechanisms.py DIR` with the R3D v2 cache containing chembl_mech_*.json
to verify the checked-in file. Add `--write` to create it in an empty location.
The original API pages remain unchanged and are only needed for this check.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
COHORT = "experiments/r3d_v1_molecular_resonance/cache/r3d_v1_1_cohort_dataset.json"
COHORT_SHA256 = "71a15d6d08e61e86a8336e682f56ea49eb66ba15d6a6bf287da0dc13c30c2654"
PAGES = {
    "chembl_mech_0.json": "a08ea830c067cebfa33db3619a63de6afa15f1e0f00c532b319297ed74656dbb",
    "chembl_mech_1000.json": "34e4f463051827837fc566d79811e269a6805737ee14ffbc338138fc97af1758",
    "chembl_mech_2000.json": "2a5dfe26f1950d0c38a3be63288365c160c99216126f07e33f77b4a5ad88c4db",
    "chembl_mech_3000.json": "a085444e11212caa1e8a5bfd3c4c776b599b6fdeee741a0c03e1f4aa2aa05bea",
    "chembl_mech_4000.json": "fe9d03dbcf322ecf81cda8e478298a3a6bea0f7e87ed9387519446365b162dd1",
    "chembl_mech_5000.json": "7d1b6f5123693118b8dc1f756c3a964f541176eda4652df324abeddd5fca579b",
    "chembl_mech_6000.json": "0e2f939bc8b5699efc807614fb037887dd797cbd493aa5292ef8affb2b7f1a8a",
    "chembl_mech_7000.json": "c9658ae92723cbeb51636cd65bdde909fe737c5c8b894c0c11a17cfaf4fe0126",
}


def read_locked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Source mismatch for {path.name}")
    return json.loads(data)


def derive(cache):
    items = read_locked(HERE.parents[1] / COHORT, COHORT_SHA256)["items"]
    if [x["id"] for x in items] != list(range(1011)):
        raise ValueError("Unexpected cohort order")
    ids = [x["chembl_id"] for x in items]
    allowed = set(ids)
    # Use the same public vocabulary on every row, including embedded matches
    # such as glucosamine in acetylglucosamine. Never mask just the paired name.
    names = sorted({x["subject"] for x in items}, key=lambda x: (-len(x), x))
    mask = re.compile("|".join(map(re.escape, names)), re.IGNORECASE)
    grouped = defaultdict(set)
    masked, unknown = set(), set()
    for filename, digest in PAGES.items():
        for row in read_locked(cache / filename, digest)["mechanisms"]:
            parent = row["parent_molecule_chembl_id"]
            if parent not in allowed:
                continue
            text = (row["mechanism_of_action"] or "").strip()
            if not text or text.casefold() == "unknown":
                unknown.add(parent)
                continue
            clean = mask.sub("[masked]", text)
            if clean != text:
                masked.add(parent)
            grouped[parent].add(clean)
    phrases = [sorted(grouped[cid]) for cid in ids]
    covered = {cid for cid in ids if grouped[cid]}
    return {
        "source": "Data from the ChEMBL Database. Archived R3D v2 mechanism pages.",
        "terms": "https://chembl.gitbook.io/chembl-interface-documentation/about",
        "endpoint": "https://www.ebi.ac.uk/chembl/api/data/mechanism.json",
        "cohort": COHORT,
        "cohort_sha256": COHORT_SHA256,
        "page_sha256": PAGES,
        "notes": [
            "Index by cohort item id, joining chembl_id only to parent_molecule_chembl_id.",
            "Use mechanism_of_action only. Empty lists indicate missing or Unknown text.",
            "Replace every cohort subject string case-insensitively with [masked], then deduplicate and sort.",
            "Masking may remove receptor names. Other aliases may remain.",
            "Curated mechanisms can encode target identity and pharmacological class.",
            "Many molecules share descriptions. Their mechanism language cannot uniquely identify each drug.",
        ],
        "coverage": {
            "rows": len(items),
            "covered": len(covered),
            "unknown_only": len(unknown - covered),
            "unmatched": len(allowed - covered - unknown),
            "rows_masked": len(masked),
            "distinct_nonempty_sets": len({tuple(p) for p in phrases if p}),
        },
        "phrases": phrases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = derive(args.cache)
    raw = (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode()
    output = HERE / "mechanisms.json"
    if args.write:
        with output.open("xb") as handle:
            handle.write(raw)
    if raw != output.read_bytes():
        raise ValueError("Derived file differs from mechanisms.json")
    print(result["coverage"], sha256(raw).hexdigest())
