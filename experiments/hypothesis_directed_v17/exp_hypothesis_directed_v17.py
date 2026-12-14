"""
ZeroNN `v17` Prospective Benchmark — Hypothesis-Directed Internal Sensing Instrument
(`experiments/hypothesis_directed_v17/exp_hypothesis_directed_v17.py`).

Core Philosophy:
  "No AI, No Neural Networks — All Physics, Math & Geometry — Always a Living Lattice (dK/dt != 0)."

Strict Disjointness & Custody (Post-R1 Hardened):
  - Brand-new seed bands (`970xxx` dry-run; `971xxx`, `972xxx`, `973xxx` confirmatory),
    programmatically verified 100% disjoint from BOTH locked `v15` and locked `v16` seeds.
  - Brand-new 4-domain natural prose corpus (`optics`, `ceramics`, `forestry`, `metallurgy`),
    shared neutral `chronicle` bridges, and orthogonal unseen OOV `heraldry` passages, with
    EXPLICITLY DISJOINT `V17_DRY_*` and `V17_CONF_*` eval/bridge/OOV sentence pools
    programmatically verified for 0 sentence overlap across dry/conf/train/v15/v16.
  - Truly frozen static controls (`LivingSensorConfig(living_k=False, living_a=False)`) with
    matched `P_hist` and fast/slow traces, verified `||dK||_F == 0.0, ||dA||_F == 0.0` across
    formation, consolidation, cache capture, and live 4-step probing; plus `chiral_off`
    (`living_k=True, living_a=False`) diagnostic ablation.
  - Equal-multiplicity exact temporal reversal (`[u,u,u,v,v,v]` vs `[v,v,v,u,u,u]`, `||dP_hist|| <= 1e-13`)
    and middle-only shuffled null preserving identical `prefix` and `bridge`.
  - Nonvacuous deterministic bounded-error `ProbeSeparation.lean` audit in Family 3 (`H6`),
    cleanly distinguished from empirical combined cache+test Gaussian RMS scales in Families 1–2.
"""

from __future__ import annotations

import os

for _env_key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_key] = "1"

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zero_nn.hypothesis_directed_sensor import (
    CachedHypothesisProfile,
    HypothesisDirectedSensor,
    HypothesisSensorConfig,
    align_profile_via_calibration_axes,
    build_standard_probe_bank,
    capture_cached_hypothesis_profile,
    disambiguate_hypotheses_directed,
    disambiguate_hypotheses_quiet_matched,
    disambiguate_hypotheses_uniform_matched,
    measure_external_contrasts,
    measure_external_quiet_observable,
    select_and_disambiguate_from_bank,
    select_hypothesis_directed_probes,
    verify_anchor_recovery_lean_bound,
    verify_chiral_survival_lean_bounds,
    verify_probe_separation_lean_bounds,
)
from zero_nn.living_perturbation_sensor import LivingSensorConfig, LivingZeroNNPerturbationSensor

SCRIPT_PATH = Path(__file__).resolve()
DIRECTED_MODULE_PATH = ROOT / "zero_nn" / "hypothesis_directed_sensor.py"
READER_MODULE_PATH = ROOT / "zero_nn" / "active_geometric_reader.py"
SENSOR_MODULE_PATH = ROOT / "zero_nn" / "living_perturbation_sensor.py"
TEST_MODULE_PATH = ROOT / "tests" / "test_hypothesis_directed_sensor.py"
PREREG_PATH = SCRIPT_PATH.parent / "PREREGISTRATION_HYPOTHESIS_DIRECTED_V17.md"
RECEIPTS_DIR = SCRIPT_PATH.parent / "receipts"

V15_DRIVER_PATH = ROOT / "experiments" / "living_zeronn_perturbation" / "exp_living_zeronn_perturbation_sensor.py"
V16_DRIVER_PATH = ROOT / "experiments" / "active_geometric_reader_v16" / "exp_active_geometric_reader_v16.py"

CORE_TRACKED_FILES: dict[str, Path] = {
    "directed_module": DIRECTED_MODULE_PATH,
    "reader_module": READER_MODULE_PATH,
    "sensor_module": SENSOR_MODULE_PATH,
    "test_module": TEST_MODULE_PATH,
    "preregistration": PREREG_PATH,
    "driver": SCRIPT_PATH,
}

# Reserved seed sets from locked v15 and locked v16 (100% disjoint from v17 970xxx-973xxx)
V15_RESERVED_SEEDS: frozenset[int] = frozenset(
    list(range(1000, 1006))
    + [2000, 2001, 2100, 2101, 2200, 2201]
    + list(range(73100, 73124))
    + list(range(74100, 74124))
    + list(range(74200, 74224))
    + list(range(74300, 74316))
)
V16_RESERVED_SEEDS: frozenset[int] = frozenset(
    [860100, 860101, 860200, 860201, 860300, 860301]
    + list(range(861000, 861020))
    + list(range(862000, 862020))
    + list(range(863000, 863016))
)

DRY_F1_SEEDS: tuple[int, ...] = (970100, 970101)
DRY_F2_SEEDS: tuple[int, ...] = (970200, 970201)
DRY_F3_SEEDS: tuple[int, ...] = (970300, 970301)

CONF_F1_SEEDS: tuple[int, ...] = tuple(range(971000, 971024))  # 24 worlds x 2 hypotheses = 48 trials
CONF_F2_SEEDS: tuple[int, ...] = tuple(range(972000, 972020))  # 20 worlds x 4 visits = 80 trials
CONF_F3_SEEDS: tuple[int, ...] = tuple(range(973000, 973016))  # 16 worlds

DOMAINS: tuple[str, ...] = ("optics", "ceramics", "forestry", "metallurgy")
ORDERS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),
    (0, 2, 1, 3),
    (0, 3, 1, 2),
    (1, 0, 3, 2),
)
VISIT_IDS: tuple[str, ...] = ("visit_0", "visit_1", "visit_2", "visit_3")

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "had", "has", "have",
    "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "their", "them",
    "they", "this", "through", "to", "was", "were", "when", "where", "which", "while",
    "with", "within", "without", "over", "under", "across", "near", "after", "before",
    "during", "between", "around", "along", "toward", "upon", "each", "every", "some",
    "more", "most", "both", "than", "then", "still", "very", "also", "only", "just",
    "above", "below", "beside", "beneath", "inside", "onto", "amid", "among",
})

# ---------------------------------------------------------------------------
# Brand-New Disjoint v17 Prose Corpus (Explicitly Split Dry vs Confirmatory!)
# ---------------------------------------------------------------------------

V17_TRAIN_PROSE_DOCS: dict[str, tuple[str, ...]] = {
    "optics": (
        "Crown glass lenses converge parallel rays toward a crisp focal plane behind the brass aperture.",
        "Flint glass prisms disperse collimated sunlight into violet and crimson spectral bands across the bench.",
        "Silvered parabolic mirrors eliminate chromatic aberration along the long refractive optical tube.",
        "Fine diffraction gratings split monochromatic laser beams into evenly spaced interference fringes.",
        "Achromatic doublet lenses align red and blue wavelengths cleanly at the eyepiece reticle.",
        "Polarizing calcite rhombs separate incident light into ordinary and extraordinary refracted paths.",
        "Anti-reflective magnesium fluoride coatings suppress stray glare across the curved meniscus lens.",
        "Micrometer vernier stages shift the slit collimator steadily along the optical bench rail.",
        "Convex condenser optics focus bright lantern light onto the narrow glass condenser diaphragm.",
        "Interferometer beamsplitters recombine phase-shifted wave fronts into concentric circular rings.",
        "Total internal reflection traps bright rays cleanly inside the beveled glass pentaprism housing.",
        "Fused silica windows transmit ultraviolet radiation without clouding the precision spectrometer slit.",
        "Iris shutter leaves narrow smoothly to deepen focus across the glass focal plate.",
        "Spherical concave reflectors collimate stray lamp rays through the blackened optical baffle.",
        "Glass prisms, parabolic mirrors, diffraction gratings, and doublet lenses calibrate the focal spectrometer.",
        "Refractive apertures, interference fringes, calcite polarizers, and collimated beams define the optical bench.",
    ),
    "ceramics": (
        "Wet stoneware clay centers smoothly on the spinning potter wheel beneath steady wet palms.",
        "Translucent porcelain bowls emerge vitrified from the wood-fired kiln after high reduction heat.",
        "Celadon ash glaze pools pale jade green inside the carved fluting of the stoneware vessel.",
        "Bisque earthenware pitchers absorb brushed cobalt slip cleanly prior to the final glaze firing.",
        "Pyrometric witness cones bend gradually inside the peephole as the brick downdraft kiln climbs.",
        "Coiled terracotta amphora walls dry slowly on cedar racks before burnishing with smooth agate.",
        "Kaolin porcelain slurry pours evenly into plaster slip-casting molds along the studio table.",
        "Kiln shelves dusted with alumina wash prevent dripping iron tenmoku glaze from fusing fast.",
        "Trimmed foot rings lift the leather-hard stoneware teapot cleanly off the damp bat surface.",
        "Salt vapor thrown into the firebox forms textured orange-peel silica glass across stoneware jugs.",
        "Raku bowls lifted glowing from the kiln darken rapidly inside smoldering sawdust reduction bins.",
        "Grog tempered refractory firebrick insulates the arched kiln crown against steep thermal shock.",
        "Sgraffito needles incise crisp botanical patterns through black engobe slip into pale clay.",
        "Ball clay and feldspar fluxes balance shrinkage across wide wheel-thrown earthenware platters.",
        "Stoneware vessels, porcelain bowls, celadon glaze, and bisque earthenware fire inside the reduction kiln.",
        "Potter wheel trimming, slip-casting molds, terracotta coils, and witness cones guide ceramic firing.",
    ),
    "forestry": (
        "Tall Douglas fir canopies filter pale morning mist across the mossy old-growth timber watershed.",
        "Selective thinning harvests crowded spruce poles while preserving mature seed trees along the ridge.",
        "Band sawmills slice seasoned cedar logs into straight vertical-grain siding planks and rafters.",
        "Heartwood oak rings record wet spring growth cycles beneath the rough furrowed outer bark.",
        "Silviculture crews plant bare-root larch seedlings along terraced firebreak clearings each autumn.",
        "Skidder trails follow contour contours gently so runoff spares the damp hemlock creek bed.",
        "Kiln-dried maple lumber stacks evenly on narrow stickers inside the ventilated drying shed.",
        "Resinous pine sapwood bleeds amber pitch wherever windstorms snap high conifer limbs.",
        "Cruising foresters measure breast-height trunk girth with steel tapes across the timber plot.",
        "Coppice willow shoots sprout vigorously from cut stumps beside the marshy alder bottomland.",
        "Prescribed understory burns clear dense dry duff beneath fire-resistant ponderosa pine trunks.",
        "Peavey hooks roll debarked hemlock logs down the timber chute toward the millpond boom.",
        "Shaded understory ferns carpet rich humus beneath towering beech and birch timber stands.",
        "Increment borers extract slender wood cores to verify conifer stand age and radial vigor.",
        "Douglas fir canopies, seasoned cedar logs, heartwood oak rings, and spruce timber shape silviculture.",
        "Sawmill rafters, conifer seedlings, hemlock stands, and ponderosa pine ridges anchor managed forestry.",
    ),
    "metallurgy": (
        "White-hot iron blooms soften inside the charcoal forge before heavy sledgehammers draw out bars.",
        "Blast furnaces smelt roasted hematite ore with limestone flux into molten pig iron channels.",
        "Graphite crucibles pour liquid bronze alloy steadily into rammed green-sand casting flasks.",
        "Quenched high-carbon steel blades harden rapidly in warm oil before straw-gold oven tempering.",
        "Martensite crystal grains refine evenly whenever forged tool steel undergoes controlled annealing.",
        "Anvil horn fullers taper glowing wrought iron tongs cleanly without splitting the weld seam.",
        "Bessemer converters blow brisk air jets through molten iron to burn off excess carbon slag.",
        "Brass ingots solidify cleanly inside cast-iron chill molds beside the glowing foundry hearth.",
        "Rolling mill cylinders flatten red-hot copper billets into thin conductive sheet stock.",
        "Fluxed borax powder dissolves dark iron oxide scale during forge-welding of folded steel.",
        "Nickel chromium alloys resist blistering corrosion inside high-temperature turbine exhaust ducts.",
        "Case-hardened iron gears absorb carbon slowly inside sealed bone-char carburizing boxes.",
        "Cupola furnaces melt scrap cast iron smoothly for pouring heavy lathe bed frames.",
        "Metallographic acid etches reveal pearlitic lamellar bands beneath the polished steel surface.",
        "Charcoal forges, graphite crucibles, quenched tool steel, and bronze alloys anchor foundry metallurgy.",
        "Molten pig iron, limestone flux, annealed martensite, and copper billets flow through smelting mills.",
    ),
}

# Dedicated neutral chronicle training docs (ensures dry & conf bridge tokens live in train diffusion space)
V17_TRAIN_BRIDGE_DOCS: tuple[str, ...] = (
    "Scriptorium clerks bind parchment folios with linen thread and mark each shelf index neatly.",
    "Archive manuscripts carry dated margin notes, wooden bookmark ribbons, and a careful colophon.",
    "Catalog cabinets store bound volumes, dry vellum leaves, and numbered folio signatures safely.",
    "Quiet library desks align inked entry slips beside stitched book covers and brass paperweights.",
)

# Dedicated DRY-RUN evaluation passages (100% disjoint from confirmatory!)
V17_DRY_EVAL_PROSE_DOCS: dict[str, tuple[str, ...]] = {
    "optics": (
        "Concave reflectors guide collimated laser rays neatly across the blackened optical bench.",
        "Fused silica windows and beveled pentaprisms keep violet spectral bands crisp at the reticle.",
    ),
    "ceramics": (
        "Glazed earthenware platters and coiled terracotta walls dry beside the brick downdraft kiln.",
        "Kaolin porcelain slurry fills plaster molds while tenmoku glaze pools across stoneware bowls.",
    ),
    "forestry": (
        "Tall beech stands and mossy hemlock creeks border seasoned cedar planks near the millpond.",
        "Increment borers check oak heartwood rings while larch seedlings grow along firebreak ridges.",
    ),
    "metallurgy": (
        "Cast-iron molds cool molten bronze alloys while cupola furnaces feed the heavy foundry hearth.",
        "Wrought iron tongs turn red-hot copper billets beside annealed steel blades in the forge.",
    ),
}

# Dedicated CONFIRMATORY evaluation passages (100% disjoint from dry-run!)
V17_CONF_EVAL_PROSE_DOCS: dict[str, tuple[str, ...]] = {
    "optics": (
        "Precision glass prisms and silvered parabolic mirrors align collimated rays on the focal bench.",
        "Diffraction gratings reveal sharp interference fringes behind the narrow brass spectrometer slit.",
        "Achromatic doublet lenses focus refractive wavelengths cleanly through the calcite polarizer.",
        "Coated meniscus optics suppress stray glare across the interferometer beamsplitter path.",
    ),
    "ceramics": (
        "Wheel-thrown stoneware bowls carry pooled celadon glaze through the hot wood-fired kiln.",
        "Vitrified porcelain vessels and bisque earthenware pitchers cool steadily beside bent witness cones.",
        "Trimmed foot rings and carved sgraffito slip decorate the leather-hard terracotta clay.",
        "Refractory kiln shelves support glazed stoneware jugs throughout smoky reduction firing.",
    ),
    "forestry": (
        "Mature Douglas fir stands and seasoned cedar logs supply straight planks to the ridge sawmill.",
        "Foresters measure oak heartwood vigor and plant conifer seedlings across thinned watershed plots.",
        "Prescribed understory burns protect towering ponderosa pine trunks and shaded hemlock creeks.",
        "Debarked spruce timber and kiln-dried maple lumber stack neatly beside the ventilated shed.",
    ),
    "metallurgy": (
        "Glowing iron blooms leave the charcoal forge to receive oil quenching and controlled tempering.",
        "Graphite crucibles cast molten bronze alloys beside blast furnaces smelting hematite ore.",
        "Annealed tool steel refines fine martensite grains after borax flux clears dark oxide scale.",
        "Rolling mills flatten hot copper billets and brass ingots across the busy foundry floor.",
    ),
}

V17_DRY_BRIDGE_PROSE: tuple[str, ...] = (
    "Careful clerks align numbered vellum folios beneath brass paperweights on the quiet library desk.",
    "Inked margin notes accompany stitched archive volumes resting safely inside the shelf cabinet.",
)

V17_CONF_BRIDGE_PROSE: tuple[str, ...] = (
    "Archivists number each bound parchment folio in pale ink along the neat outer margin.",
    "Stitched linen signatures hold every dated scriptorium entry squarely inside the oak cover.",
    "A wooden bookmark ribbon rests quietly between the preface index and the final colophon.",
    "Clerks inspect the catalog shelf slips calmly before sealing the dry manuscript cabinet.",
)

V17_DRY_OOV_PROSE: tuple[str, ...] = (
    "A quartered surcoat bears an ermine fess beside a sable chevronel and gilded coronet.",
    "Tournament heralds raise an azure gonfalon trimmed with crimson tassels and silver mullets.",
)

V17_CONF_OOV_PROSE: tuple[str, ...] = (
    "A crimson escutcheon displays a rampant golden lion beneath an azure chief chevron.",
    "Heralds blazon tinctures of argent and sable across the quartered tournament pennant.",
    "Woven velvet mantling frames the crested helm above the embossed Latin scroll motto.",
    "Ermine furs and trefoil ordinaries divide the ceremonial shield along a diagonal bend.",
)


# ---------------------------------------------------------------------------
# Pure Utility Helpers (Zero Bare `assert`, Identical Under `-O`)
# ---------------------------------------------------------------------------


def _check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _rel_path(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve()))


def _git_info() -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        return subprocess.check_output(args, cwd=ROOT, text=True).strip()

    head = _run(["git", "rev-parse", "HEAD"])
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    status = _run(["git", "status", "--porcelain"])
    return {
        "head": head,
        "branch": branch,
        "is_clean": len(status) == 0,
        "dirty_entries": [line for line in status.splitlines() if line.strip()],
    }


def _compute_pre_run_bundle() -> dict[str, Any]:
    file_hashes: dict[str, str] = {}
    rel_paths: dict[str, str] = {}
    for key in sorted(CORE_TRACKED_FILES.keys()):
        p = CORE_TRACKED_FILES[key]
        _check(p.exists(), f"Missing tracked source file: {key}")
        file_hashes[key] = _sha256_file(p)
        rel_paths[key] = _rel_path(p)
    bundle_sha = _sha256_bytes(_canonical_json_bytes({"file_hashes": file_hashes, "paths": rel_paths}))
    return {
        "file_hashes": file_hashes,
        "relative_paths": rel_paths,
        "pre_run_bundle_sha256": bundle_sha,
    }


def _haar_orthogonal(dim: int, seed: int, *, det_sign: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((dim, dim))
    Q, R = np.linalg.qr(G)
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    Q = Q * signs
    if float(np.linalg.det(Q)) * float(det_sign) < 0.0:
        Q[:, -1] *= -1.0
    return np.ascontiguousarray(Q, dtype=np.float64)


def _tokenize_content(text: str) -> list[str]:
    toks = re.findall(r"[a-z]+", text.lower())
    return [w for w in toks if len(w) >= 3 and w not in _STOPWORDS]


def _norm_sents(sents: Sequence[str]) -> set[str]:
    return {re.sub(r"\s+", " ", s.strip().lower()) for s in sents}


def _verify_disjointness_audit() -> dict[str, Any]:
    """Programmatically verify 0 seed overlap and 0 sentence overlap across dry/conf/train/v15/v16."""
    all_v17_seed_lists = {
        "dry_f1": DRY_F1_SEEDS,
        "dry_f2": DRY_F2_SEEDS,
        "dry_f3": DRY_F3_SEEDS,
        "conf_f1": CONF_F1_SEEDS,
        "conf_f2": CONF_F2_SEEDS,
        "conf_f3": CONF_F3_SEEDS,
    }
    seen_seeds: set[int] = set()
    for name, seq in all_v17_seed_lists.items():
        s = set(seq)
        _check(len(s) == len(seq), f"Duplicate seed inside {name}")
        _check(len(seen_seeds & s) == 0, f"Cross-family seed overlap in {name}")
        _check(len(V15_RESERVED_SEEDS & s) == 0, f"v15 seed overlap in {name}")
        _check(len(V16_RESERVED_SEEDS & s) == 0, f"v16 seed overlap in {name}")
        seen_seeds |= s

    train_s = _norm_sents([s for dom in DOMAINS for s in V17_TRAIN_PROSE_DOCS[dom]] + list(V17_TRAIN_BRIDGE_DOCS))
    dry_eval_s = _norm_sents([s for dom in DOMAINS for s in V17_DRY_EVAL_PROSE_DOCS[dom]])
    conf_eval_s = _norm_sents([s for dom in DOMAINS for s in V17_CONF_EVAL_PROSE_DOCS[dom]])
    dry_br_s = _norm_sents(V17_DRY_BRIDGE_PROSE)
    conf_br_s = _norm_sents(V17_CONF_BRIDGE_PROSE)
    dry_oov_s = _norm_sents(V17_DRY_OOV_PROSE)
    conf_oov_s = _norm_sents(V17_CONF_OOV_PROSE)

    pools = {
        "train": train_s,
        "dry_eval": dry_eval_s,
        "conf_eval": conf_eval_s,
        "dry_bridge": dry_br_s,
        "conf_bridge": conf_br_s,
        "dry_oov": dry_oov_s,
        "conf_oov": conf_oov_s,
    }
    all_raw_list = (
        [s for dom in DOMAINS for s in V17_TRAIN_PROSE_DOCS[dom]]
        + list(V17_TRAIN_BRIDGE_DOCS)
        + [s for dom in DOMAINS for s in V17_DRY_EVAL_PROSE_DOCS[dom]]
        + [s for dom in DOMAINS for s in V17_CONF_EVAL_PROSE_DOCS[dom]]
        + list(V17_DRY_BRIDGE_PROSE)
        + list(V17_CONF_BRIDGE_PROSE)
        + list(V17_DRY_OOV_PROSE)
        + list(V17_CONF_OOV_PROSE)
    )
    all_union: set[str] = set()
    for pname, pset in pools.items():
        _check(len(all_union & pset) == 0, f"Sentence overlap involving v17 pool '{pname}'")
        all_union |= pset
    _check(len(all_union) == len(all_raw_list), "Duplicate sentence inside a v17 corpus pool")

    dry_conf_eval_ov = len(dry_eval_s & conf_eval_s)
    dry_conf_br_ov = len(dry_br_s & conf_br_s)
    dry_conf_oov_ov = len(dry_oov_s & conf_oov_s)
    _check(dry_conf_eval_ov == 0 and dry_conf_br_ov == 0 and dry_conf_oov_ov == 0, "Dry/conf sentence overlap detected")

    v15_text = V15_DRIVER_PATH.read_text(encoding="utf-8").lower() if V15_DRIVER_PATH.exists() else ""
    v16_text = V16_DRIVER_PATH.read_text(encoding="utf-8").lower() if V16_DRIVER_PATH.exists() else ""
    v15_hits = sum(1 for s in all_union if s in v15_text)
    v16_hits = sum(1 for s in all_union if s in v16_text)
    _check(v15_hits == 0, f"Found {v15_hits} v17 sentences inside v15 driver")
    _check(v16_hits == 0, f"Found {v16_hits} v17 sentences inside v16 driver")

    return {
        "total_v17_unique_seeds": len(seen_seeds),
        "v15_seed_overlap": 0,
        "v16_seed_overlap": 0,
        "internal_seed_overlap": 0,
        "total_v17_unique_sentences": len(all_union),
        "dry_conf_eval_overlap": dry_conf_eval_ov,
        "dry_conf_bridge_overlap": dry_conf_br_ov,
        "dry_conf_oov_overlap": dry_conf_oov_ov,
        "v15_sentence_overlap": v15_hits,
        "v16_sentence_overlap": v16_hits,
        "all_disjoint": True,
    }


def _build_v17_prose_spectral_geometry(dim: int = 12) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """
    Pure t=5 spectral diffusion geometry on `V17_TRAIN_PROSE_DOCS + V17_TRAIN_BRIDGE_DOCS` (zero NN).
    Maps in-distribution words onto S^{dim-2} (axis dim-1 = 0) and unseen OOV `heraldry` words
    strictly onto orthogonal axis `e_{dim-1}` (exact 0 inner product with all training words).
    """
    sem_dim = dim - 1
    train_docs = [doc for dom in DOMAINS for doc in V17_TRAIN_PROSE_DOCS[dom]] + list(V17_TRAIN_BRIDGE_DOCS)
    doc_tokens = [_tokenize_content(d) for d in train_docs]
    vocab = sorted({w for toks in doc_tokens for w in toks})
    w2i = {w: idx for idx, w in enumerate(vocab)}
    V = len(vocab)

    cooc = np.zeros((V, V), dtype=np.float64)
    for toks in doc_tokens:
        for i, wi in enumerate(toks):
            ii = w2i[wi]
            for j in range(max(0, i - 8), min(len(toks), i + 9)):
                if i == j:
                    continue
                jj = w2i[toks[j]]
                cooc[ii, jj] += 1.0 + 0.5 / float(abs(i - j))
    cooc = 0.5 * (cooc + cooc.T)
    deg = np.sum(cooc, axis=1)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    norm_adj = (inv_sqrt[:, None] * cooc) * inv_sqrt[None, :]
    evals, evecs = np.linalg.eigh(norm_adj)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]

    d_eff = min(sem_dim, int(np.sum(evals > 1e-6)))
    vals = np.maximum(evals[:d_eff], 1e-12) ** 5
    weighted = evecs[:, :d_eff] * vals[None, :]
    for col in range(d_eff):
        pivot = int(np.argmax(np.abs(weighted[:, col])))
        if weighted[pivot, col] < 0.0:
            weighted[:, col] *= -1.0
    norms = np.linalg.norm(weighted, axis=1, keepdims=True)
    _check(float(np.min(norms)) > 1e-10, "Degenerate word embedding norm in v17 spectral geometry")
    unit_sem = weighted / norms

    full_emb = np.zeros((V, dim), dtype=np.float64)
    full_emb[:, :d_eff] = unit_sem
    word_vecs = {w: full_emb[w2i[w]].copy() for w in vocab}

    dom_stats: dict[str, Any] = {}
    for dom in DOMAINS:
        dtoks = sorted({w for p in V17_TRAIN_PROSE_DOCS[dom] for w in _tokenize_content(p)})
        M_d = np.stack([word_vecs[w] for w in dtoks])
        G_d = M_d @ M_d.T
        off = G_d[~np.eye(len(dtoks), dtype=bool)]
        dom_stats[dom] = {"n_words": len(dtoks), "within_cos_mean": round(float(np.mean(off)), 4)}
        _check(float(np.mean(off)) > 0.30, f"Domain '{dom}' spectral coherence too low: {float(np.mean(off)):.4f}")

    # Verify all dry AND confirmatory eval/bridge passages have >= 3 active in-vocab tokens
    for pool_name, pool_dict in (("dry_eval", V17_DRY_EVAL_PROSE_DOCS), ("conf_eval", V17_CONF_EVAL_PROSE_DOCS)):
        for dom in DOMAINS:
            for s in pool_dict[dom]:
                toks = [w for w in _tokenize_content(s) if w in word_vecs]
                _check(len(toks) >= 3, f"{pool_name} '{dom}' has too few in-vocab tokens: {toks}")
    for b_name, b_seq in (("dry_bridge", V17_DRY_BRIDGE_PROSE), ("conf_bridge", V17_CONF_BRIDGE_PROSE)):
        for s in b_seq:
            toks = [w for w in _tokenize_content(s) if w in word_vecs]
            _check(len(toks) >= 3, f"{b_name} has too few in-vocab tokens: {toks}")

    all_oov_sents = list(V17_DRY_OOV_PROSE) + list(V17_CONF_OOV_PROSE)
    oov_vocab = sorted({w for s in all_oov_sents for w in _tokenize_content(s) if w not in word_vecs})
    _check(len(oov_vocab) >= 15, "Too few unseen OOV heraldry words")
    e_oov = np.zeros(dim, dtype=np.float64)
    e_oov[dim - 1] = 1.0
    oov_vecs = {w: e_oov.copy() for w in oov_vocab}
    for s in all_oov_sents:
        toks = [w for w in _tokenize_content(s) if w in oov_vecs]
        _check(len(toks) >= 4, f"OOV sentence has too few unseen tokens: {toks}")

    meta = {
        "vocab_size": V,
        "oov_vocab_size": len(oov_vocab),
        "spectral_dim": dim,
        "semantic_subspace_dim": sem_dim,
        "oov_axis_index": dim - 1,
        "max_oov_train_cosine": float(np.max(np.abs(full_emb @ e_oov))),
        "domain_stats": dom_stats,
        "embedding_matrix_sha256": _sha256_bytes(np.ascontiguousarray(full_emb, dtype=np.float64).tobytes()),
    }
    return word_vecs, oov_vecs, meta


def _sentence_to_unit_stream(text: str, word_vecs: Mapping[str, np.ndarray]) -> list[np.ndarray]:
    vecs = [word_vecs[w] for w in _tokenize_content(text) if w in word_vecs]
    _check(len(vecs) >= 1, f"Empty mapped stream for sentence: {text}")
    return vecs


def _make_birth_world(seed: int, *, N: int = 24, D: int = 12) -> tuple[LivingZeroNNPerturbationSensor, float]:
    rng = np.random.default_rng(seed)
    Z0_raw = rng.standard_normal((N, D))
    Z0_raw /= np.linalg.norm(Z0_raw, axis=1, keepdims=True)
    birth_sensor = LivingZeroNNPerturbationSensor.from_anchor_embeddings(
        Z0_raw,
        dormant_scale=0.02,
        config=LivingSensorConfig(),
        settle_birth=True,
        birth_steps=1000,
        birth_tol=1e-6,
        require_converged=True,
    )
    resid = float(birth_sensor.endogenous_equilibrium_residual())
    _check(resid <= 1e-6, f"Birth anchor solve did not converge for seed={seed}: resid={resid:.3e}")
    return birth_sensor, resid


def _spawn_configured(
    birth_sensor: LivingZeroNNPerturbationSensor,
    *,
    living_k: bool,
    living_a: bool,
) -> LivingZeroNNPerturbationSensor:
    """Spawn a clean copy at the exact birth equilibrium with explicit `(living_k, living_a)` config."""
    return LivingZeroNNPerturbationSensor(
        birth_sensor.Z.copy(),
        birth_sensor.K.copy(),
        config=LivingSensorConfig(living_k=living_k, living_a=living_a),
    )


# ---------------------------------------------------------------------------
# Exact Two-Sided Wilcoxon Signed-Rank & Holm-Bonferroni (Pure Python/NumPy)
# ---------------------------------------------------------------------------


def _exact_wilcoxon_signed_rank_two_sided(diffs: Sequence[float]) -> dict[str, Any]:
    arr = [float(x) for x in diffs]
    n = len(arr)
    nz = [x for x in arr if abs(x) > 1e-15]
    m = len(nz)
    mean_d = float(np.mean(arr)) if n > 0 else 0.0
    med_d = float(np.median(arr)) if n > 0 else 0.0
    if m == 0:
        return {
            "n": n,
            "m_nonzero": 0,
            "w_plus": 0.0,
            "w_max": 0.0,
            "p_two_sided": 1.0,
            "mean_diff": mean_d,
            "median_diff": med_d,
            "favorable_direction": False,
        }

    indexed = sorted([(abs(x), i, x > 0.0) for i, x in enumerate(nz)], key=lambda t: t[0])
    ranks = [0.0] * m
    pos_flags = [False] * m
    i = 0
    while i < m:
        j = i
        while j + 1 < m and abs(indexed[j + 1][0] - indexed[i][0]) <= 1e-15:
            j += 1
        avg_rank = 0.5 * float((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[k] = avg_rank
            pos_flags[k] = indexed[k][2]
        i = j + 1

    r2 = [int(round(2.0 * r)) for r in ranks]
    w_plus_2 = sum(r2[k] for k in range(m) if pos_flags[k])
    w_max_2 = sum(r2)
    w_obs_2 = min(w_plus_2, w_max_2 - w_plus_2)

    dp: dict[int, int] = {0: 1}
    for rv in r2:
        nxt: dict[int, int] = {}
        for s_val, cnt in dp.items():
            nxt[s_val] = nxt.get(s_val, 0) + cnt
            nxt[s_val + rv] = nxt.get(s_val + rv, 0) + cnt
        dp = nxt

    tail = sum(cnt for s_val, cnt in dp.items() if s_val <= w_obs_2)
    total = 1 << m
    p_two = min(1.0, float(2 * tail) / float(total))
    return {
        "n": n,
        "m_nonzero": m,
        "w_plus": float(w_plus_2) / 2.0,
        "w_max": float(w_max_2) / 2.0,
        "p_two_sided": float(p_two),
        "mean_diff": mean_d,
        "median_diff": med_d,
        "favorable_direction": bool(mean_d > 0.0 and (float(w_plus_2) > 0.5 * float(w_max_2))),
    }


def _apply_holm_bonferroni(contrasts: dict[str, dict[str, Any]], *, alpha: float = 0.01) -> dict[str, dict[str, Any]]:
    keys = sorted(contrasts.keys())
    k_total = len(keys)
    ordered = sorted(keys, key=lambda k: (contrasts[k]["p_two_sided"], k))
    out: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for rank_idx, key in enumerate(ordered):
        mult = k_total - rank_idx
        p_adj = min(1.0, float(contrasts[key]["p_two_sided"]) * float(mult))
        running_max = max(running_max, p_adj)
        rec = dict(contrasts[key])
        rec["p_holm"] = float(running_max)
        rec["passes_holm"] = bool(rec["favorable_direction"] and running_max < alpha)
        out[key] = rec
    return {k: out[k] for k in keys}


# ---------------------------------------------------------------------------
# Family 1: Equal-Count Localized Temporal-Reversal Pairs + Heteroscedastic
# ---------------------------------------------------------------------------


def _build_f1_world_pair(
    seed: int,
    *,
    N: int = 24,
    D: int = 12,
    steps_per_item: int = 6,
    settle_steps: int = 40,
) -> dict[str, Any]:
    """
    Construct a consolidated resting living pair `(s_i, s_j)` sharing:
      - identical birth equilibrium,
      - identical 4-item `prefix` in a random 10D Haar subspace,
      - identical 4-item trailing `bridge` in the same 10D Haar subspace,
      - exact equal-multiplicity reversed localized block (`3 u_loc, 3 v_loc`):
          `H_i: [u, u, u, v, v, v]` vs `H_j: [v, v, v, u, u, u]`
        giving `||P_hist_i - P_hist_j||_F <= 1e-13` (zero count/precision confound!),
      - `settle_steps = 40` quiet consolidation steps.

    Controls:
      - Truly frozen static twins (`living_k=False, living_a=False`) with matched `P_hist` and traces;
      - Chiral-off diagnostic twins (`living_k=True, living_a=False`);
      - Physical middle-only shuffled null keeping `prefix` and `bridge` bit-exact and permuting
        ONLY the 6-item `(3u, 3v)` middle block.
    """
    birth_sensor, resid = _make_birth_world(seed, N=N, D=D)
    Q_frame = _haar_orthogonal(D, seed * 17 + 11, det_sign=1)
    rng = np.random.default_rng(seed * 17 + 29)

    U_shared = Q_frame[:, : D - 2]
    u_loc = Q_frame[:, D - 2].copy()
    v_loc = Q_frame[:, D - 1].copy()

    def _rand_shared() -> np.ndarray:
        c = rng.standard_normal(D - 2)
        v = U_shared @ c
        return v / np.linalg.norm(v)

    prefix = [_rand_shared() for _ in range(4)]
    bridge = [_rand_shared() for _ in range(4)]
    mid_i = [u_loc, u_loc, u_loc, v_loc, v_loc, v_loc]
    mid_j = [v_loc, v_loc, v_loc, u_loc, u_loc, u_loc]
    seq_i = prefix + mid_i + bridge
    seq_j = prefix + mid_j + bridge

    def _run_stream(seq: list[np.ndarray], *, living_k: bool, living_a: bool) -> LivingZeroNNPerturbationSensor:
        s = _spawn_configured(birth_sensor, living_k=living_k, living_a=living_a)
        for item in seq:
            for _ in range(steps_per_item):
                s.stream_step(item, dt=0.1, update_p_hist=True, update_couplings=True)
        for _ in range(settle_steps):
            s.stream_step(None, dt=0.1, update_p_hist=False, update_couplings=True)
        return s

    s_i = _run_stream(seq_i, living_k=True, living_a=True)
    s_j = _run_stream(seq_j, living_k=True, living_a=True)
    s_i_static = _run_stream(seq_i, living_k=False, living_a=False)
    s_j_static = _run_stream(seq_j, living_k=False, living_a=False)
    s_i_chiral_off = _run_stream(seq_i, living_k=True, living_a=False)
    s_j_chiral_off = _run_stream(seq_j, living_k=True, living_a=False)

    # Verify truly frozen static invariants (`||K - K_birth|| == 0, ||A|| == 0`) AND exact equal P_hist
    static_k_drift = max(
        float(np.linalg.norm(s_i_static.K - birth_sensor.K)),
        float(np.linalg.norm(s_j_static.K - birth_sensor.K)),
    )
    static_a_drift = max(float(np.linalg.norm(s_i_static.A)), float(np.linalg.norm(s_j_static.A)))
    p_hist_diff = float(np.linalg.norm(s_i.P_hist - s_j.P_hist))
    _check(static_k_drift == 0.0 and static_a_drift == 0.0, "Static twin violated frozen K/A invariant")
    _check(p_hist_diff <= 1e-13, f"Equal-count temporal reversal had non-zero P_hist diff: {p_hist_diff:.3e}")

    # Physical middle-only temporal-order permutation null (exact same prefix, exact same bridge,
    # exact same 3u+3v multiset -> exact same P_hist!)
    rng_shuf = np.random.default_rng(seed * 17 + 43)
    shuf_mid_i = [mid_i[k] for k in rng_shuf.permutation(len(mid_i))]
    shuf_mid_j = [mid_j[k] for k in rng_shuf.permutation(len(mid_j))]
    s_i_shuf = _run_stream(prefix + shuf_mid_i + bridge, living_k=True, living_a=True)
    s_j_shuf = _run_stream(prefix + shuf_mid_j + bridge, living_k=True, living_a=True)

    return {
        "seed": seed,
        "birth_resid": resid,
        "s_i": s_i,
        "s_j": s_j,
        "s_i_static": s_i_static,
        "s_j_static": s_j_static,
        "s_i_chiral_off": s_i_chiral_off,
        "s_j_chiral_off": s_j_chiral_off,
        "s_i_shuf": s_i_shuf,
        "s_j_shuf": s_j_shuf,
        "p_hist_diff_fro": p_hist_diff,
        "static_k_drift": static_k_drift,
        "static_a_drift": static_a_drift,
        "k_diff_fro": float(np.linalg.norm(s_i.K - s_j.K)),
        "a_diff_fro": float(np.linalg.norm(s_i.A - s_j.A)),
    }


def _eval_binary_accuracy(
    sensor_i: LivingZeroNNPerturbationSensor,
    sensor_j: LivingZeroNNPerturbationSensor,
    fn_eval,
) -> tuple[float, int, float, int]:
    r_i = fn_eval(sensor_i, 0)
    r_j = fn_eval(sensor_j, 1)
    h_i = 1 if (not r_i.abstained and r_i.selected_hypothesis_id == "H_i") else 0
    h_j = 1 if (not r_j.abstained and r_j.selected_hypothesis_id == "H_j") else 0
    return 0.5 * float(h_i + h_j), int(h_i + h_j), 0.5 * float(r_i.decision_margin + r_j.decision_margin), int(r_i.simulated_steps)


def run_family_1_world(seed: int) -> dict[str, Any]:
    w = _build_f1_world_pair(seed)
    s_i, s_j = w["s_i"], w["s_j"]
    s_i_st, s_j_st = w["s_i_static"], w["s_j_static"]
    s_i_co, s_j_co = w["s_i_chiral_off"], w["s_j_chiral_off"]
    s_i_sh, s_j_sh = w["s_i_shuf"], w["s_j_shuf"]

    cfg_m1 = HypothesisSensorConfig(probe_dt=0.1, probe_steps=1, quiet_steps=1)
    cfg_m4 = HypothesisSensorConfig(probe_dt=0.1, probe_steps=4, quiet_steps=1)
    bank = build_standard_probe_bank(s_i.D)
    n_bank = bank.shape[0]
    all_bank_idxs = tuple(range(n_bank))

    rng_uni = np.random.default_rng(seed * 31 + 7)
    uni_perm = [int(x) for x in rng_uni.permutation(n_bank)]
    uni_b1 = (uni_perm[0],)

    # Disjoint per-regime RNG namespaces (`seed * 100000 + regime_id * 10000 + offset`)
    regimes: tuple[tuple[str, int, float, float], ...] = (
        ("clean", 1, 0.0, 0.0),
        ("sym_8e3", 2, 8e-3, 8e-3),
        ("online_25e3", 3, 2e-3, 2.5e-2),
    )
    by_noise: dict[str, Any] = {}

    for label, reg_id, sigma_c, sigma_t in regimes:
        base_seed = seed * 100000 + reg_id * 10000
        # Honest noisy cached profiles with combined cache+test empirical RMS scale
        p_i_m1 = capture_cached_hypothesis_profile(
            s_i, "H_i", config=cfg_m1, measurement_noise_std=sigma_c, expected_test_noise_std=sigma_t,
            noise_rng=np.random.default_rng(base_seed + 1),
        )
        p_j_m1 = capture_cached_hypothesis_profile(
            s_j, "H_j", config=cfg_m1, measurement_noise_std=sigma_c, expected_test_noise_std=sigma_t,
            noise_rng=np.random.default_rng(base_seed + 2),
        )
        sel_m1 = select_hypothesis_directed_probes(p_i_m1, p_j_m1, n_probes=1, config=cfg_m1)

        p_i_m4 = capture_cached_hypothesis_profile(
            s_i, "H_i", config=cfg_m4, measurement_noise_std=sigma_c, expected_test_noise_std=sigma_t,
            noise_rng=np.random.default_rng(base_seed + 3),
        )
        p_j_m4 = capture_cached_hypothesis_profile(
            s_j, "H_j", config=cfg_m4, measurement_noise_std=sigma_c, expected_test_noise_std=sigma_t,
            noise_rng=np.random.default_rng(base_seed + 4),
        )
        sel_m4 = select_hypothesis_directed_probes(p_i_m4, p_j_m4, n_probes=1, config=cfg_m4)

        # --- m=1 (2 clone steps vs 27 full) ---
        acc_dir_m1, _, _, st_dir_m1 = _eval_binary_accuracy(
            s_i, s_j,
            lambda sens, t: disambiguate_hypotheses_directed(
                sens, p_i_m1, p_j_m1, n_probes=1, config=cfg_m1,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 100 + t),
            ),
        )
        acc_qui_2, _, _, st_qui_2 = _eval_binary_accuracy(
            s_i, s_j,
            lambda sens, t: disambiguate_hypotheses_quiet_matched(
                sens, p_i_m1, p_j_m1, target_steps=st_dir_m1, config=cfg_m1,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 110 + t),
            ),
        )
        acc_uni_m1, _, _, st_uni_m1 = _eval_binary_accuracy(
            s_i, s_j,
            lambda sens, t: disambiguate_hypotheses_uniform_matched(
                sens, p_i_m1, p_j_m1, probe_indices=uni_b1, config=cfg_m1,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 120 + t),
            ),
        )
        acc_full_m1, _, _, st_full_m1 = _eval_binary_accuracy(
            s_i, s_j,
            lambda sens, t: disambiguate_hypotheses_uniform_matched(
                sens, p_i_m1, p_j_m1, probe_indices=all_bank_idxs, config=cfg_m1,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 130 + t),
            ),
        )

        # --- m=4 (8 clone steps vs 108 full = 13.5x speedup) ---
        acc_dir_m4, _, _, st_dir_m4 = _eval_binary_accuracy(
            s_i, s_j,
            lambda sens, t: disambiguate_hypotheses_directed(
                sens, p_i_m4, p_j_m4, n_probes=1, config=cfg_m4,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 200 + t),
            ),
        )
        acc_qui_8, _, _, st_qui_8 = _eval_binary_accuracy(
            s_i, s_j,
            lambda sens, t: disambiguate_hypotheses_quiet_matched(
                sens, p_i_m4, p_j_m4, target_steps=st_dir_m4, config=cfg_m4,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 210 + t),
            ),
        )
        acc_uni_m4, _, _, st_uni_m4 = _eval_binary_accuracy(
            s_i, s_j,
            lambda sens, t: disambiguate_hypotheses_uniform_matched(
                sens, p_i_m4, p_j_m4, probe_indices=uni_b1, config=cfg_m4,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 220 + t),
            ),
        )
        acc_full_m4, _, _, st_full_m4 = _eval_binary_accuracy(
            s_i, s_j,
            lambda sens, t: disambiguate_hypotheses_uniform_matched(
                sens, p_i_m4, p_j_m4, probe_indices=all_bank_idxs, config=cfg_m4,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 230 + t),
            ),
        )
        acc_shuf_m4, _, _, st_shuf_m4 = _eval_binary_accuracy(
            s_i_sh, s_j_sh,
            lambda sens, t: disambiguate_hypotheses_directed(
                sens, p_i_m4, p_j_m4, n_probes=1, config=cfg_m4,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 240 + t),
            ),
        )

        # Truly frozen static control (`living_k=False, living_a=False`) at m=4
        p_i_st_m4 = capture_cached_hypothesis_profile(
            s_i_st, "H_i", config=cfg_m4, measurement_noise_std=sigma_c, expected_test_noise_std=sigma_t,
            noise_rng=np.random.default_rng(base_seed + 250),
        )
        p_j_st_m4 = capture_cached_hypothesis_profile(
            s_j_st, "H_j", config=cfg_m4, measurement_noise_std=sigma_c, expected_test_noise_std=sigma_t,
            noise_rng=np.random.default_rng(base_seed + 251),
        )
        acc_stat_m4, _, _, st_stat_m4 = _eval_binary_accuracy(
            s_i_st, s_j_st,
            lambda sens, t: disambiguate_hypotheses_directed(
                sens, p_i_st_m4, p_j_st_m4, n_probes=1, config=cfg_m4,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 260 + t),
            ),
        )

        # Chiral-off diagnostic (`living_k=True, living_a=False`) at m=4
        p_i_co_m4 = capture_cached_hypothesis_profile(
            s_i_co, "H_i", config=cfg_m4, measurement_noise_std=sigma_c, expected_test_noise_std=sigma_t,
            noise_rng=np.random.default_rng(base_seed + 270),
        )
        p_j_co_m4 = capture_cached_hypothesis_profile(
            s_j_co, "H_j", config=cfg_m4, measurement_noise_std=sigma_c, expected_test_noise_std=sigma_t,
            noise_rng=np.random.default_rng(base_seed + 271),
        )
        acc_chiral_off_m4, _, _, _ = _eval_binary_accuracy(
            s_i_co, s_j_co,
            lambda sens, t: disambiguate_hypotheses_directed(
                sens, p_i_co_m4, p_j_co_m4, n_probes=1, config=cfg_m4,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 280 + t),
            ),
        )

        rec: dict[str, Any] = {
            "sigma_cache": sigma_c,
            "sigma_test": sigma_t,
            "radius_semantics": p_i_m4.radius_semantics,
            "quiet_gap": sel_m4.quiet_gap,
            "quiet_combined_rms_scale": sel_m4.quiet_combined_radius,
            "directed_m1_best_gap": sel_m1.best_gap,
            "directed_m4_best_gap": sel_m4.best_gap,
            "directed_b1_m1_acc": acc_dir_m1,
            "directed_b1_m1_steps": st_dir_m1,
            "quiet_matched_2steps_acc": acc_qui_2,
            "quiet_matched_2steps_steps": st_qui_2,
            "uniform_matched_b1_m1_acc": acc_uni_m1,
            "uniform_matched_b1_m1_steps": st_uni_m1,
            "uniform_full_26_m1_acc": acc_full_m1,
            "uniform_full_26_m1_steps": st_full_m1,
            "directed_b1_m4_acc": acc_dir_m4,
            "directed_b1_m4_steps": st_dir_m4,
            "quiet_matched_8steps_acc": acc_qui_8,
            "quiet_matched_8steps_steps": st_qui_8,
            "uniform_matched_b1_m4_acc": acc_uni_m4,
            "uniform_matched_b1_m4_steps": st_uni_m4,
            "uniform_full_26_m4_acc": acc_full_m4,
            "uniform_full_26_m4_steps": st_full_m4,
            "static_dK0_directed_b1_m4_acc": acc_stat_m4,
            "static_dK0_directed_b1_m4_steps": st_stat_m4,
            "chiral_off_directed_b1_m4_acc": acc_chiral_off_m4,
            "shuffled_history_null_b1_m4_acc": acc_shuf_m4,
            "shuffled_history_null_b1_m4_steps": st_shuf_m4,
        }

        # Family 1b at online_25e3 (m=4): Heteroscedastic per-probe channel corruption on q_raw_max!
        if label == "online_25e3":
            sigma_corrupt = 0.20
            q_bad = int(np.argmax(sel_m4.all_probe_gaps))
            # Combined cache+test empirical RMS scale on corrupted channel (both cache & test suffer sigma_corrupt)
            rad_corrupt = math.sqrt(2.0 * float(s_i.N * s_i.D) * (sigma_corrupt**2 + sigma_corrupt**2))

            c_i_bad, _, _ = measure_external_contrasts(
                s_i, bank[q_bad : q_bad + 1], dt=cfg_m4.probe_dt, probe_steps=cfg_m4.probe_steps,
                measurement_noise_std=sigma_corrupt, noise_rng=np.random.default_rng(base_seed + 501),
            )
            c_j_bad, _, _ = measure_external_contrasts(
                s_j, bank[q_bad : q_bad + 1], dt=cfg_m4.probe_dt, probe_steps=cfg_m4.probe_steps,
                measurement_noise_std=sigma_corrupt, noise_rng=np.random.default_rng(base_seed + 502),
            )
            c_i_het = p_i_m4.cached_contrasts.copy()
            c_j_het = p_j_m4.cached_contrasts.copy()
            c_i_het[q_bad] = c_i_bad[0]
            c_j_het[q_bad] = c_j_bad[0]
            r_i_het = p_i_m4.contrast_radii.copy()
            r_j_het = p_j_m4.contrast_radii.copy()
            r_i_het[q_bad] = rad_corrupt
            r_j_het[q_bad] = rad_corrupt

            p_i_het = CachedHypothesisProfile(**{**p_i_m4.__dict__, "cached_contrasts": c_i_het, "contrast_radii": r_i_het})
            p_j_het = CachedHypothesisProfile(**{**p_j_m4.__dict__, "cached_contrasts": c_j_het, "contrast_radii": r_j_het})
            sel_het = select_hypothesis_directed_probes(p_i_het, p_j_het, n_probes=1, config=cfg_m4)
            q_raw_after = int(np.argmax(sel_het.all_probe_gaps))

            def _eval_het_probe(sens: LivingZeroNNPerturbationSensor, probe_idx: int, t: int) -> Any:
                eff_sigma = sigma_corrupt if probe_idx == q_bad else sigma_t
                return disambiguate_hypotheses_uniform_matched(
                    sens, p_i_het, p_j_het, probe_indices=(probe_idx,), config=cfg_m4,
                    measurement_noise_std=eff_sigma,
                    noise_rng=np.random.default_rng(base_seed + 520 + 10 * t + (1 if probe_idx == q_bad else 2)),
                )

            acc_het_lean, _, _, _ = _eval_binary_accuracy(s_i, s_j, lambda sens, t: _eval_het_probe(sens, sel_het.best_probe_index, t))
            acc_het_raw, _, _, _ = _eval_binary_accuracy(s_i, s_j, lambda sens, t: _eval_het_probe(sens, q_raw_after, t))
            rec["het_corrupted_probe_idx"] = q_bad
            rec["het_lean_selected_idx"] = int(sel_het.best_probe_index)
            rec["het_raw_selected_idx"] = q_raw_after
            rec["het_lean_avoided_corrupt"] = bool(sel_het.best_probe_index != q_bad)
            rec["het_lean_net_margin_acc"] = acc_het_lean
            rec["het_raw_gap_acc"] = acc_het_raw

        by_noise[label] = rec

    return {
        "seed": seed,
        "birth_resid": w["birth_resid"],
        "p_hist_diff_fro": w["p_hist_diff_fro"],
        "static_k_drift": w["static_k_drift"],
        "static_a_drift": w["static_a_drift"],
        "k_diff_fro": w["k_diff_fro"],
        "a_diff_fro": w["a_diff_fro"],
        "uniform_probe_idx": uni_b1[0],
        "by_noise": by_noise,
    }


# ---------------------------------------------------------------------------
# Family 2: Disjoint Consolidated 4-Visit Prose — Pairwise & Shortlist
# ---------------------------------------------------------------------------


def run_family_2_world(
    seed: int,
    word_vecs: Mapping[str, np.ndarray],
    *,
    mode: str,
    settle_steps: int = 40,
) -> dict[str, Any]:
    eval_pool = V17_DRY_EVAL_PROSE_DOCS if mode == "dry_run" else V17_CONF_EVAL_PROSE_DOCS
    bridge_pool = V17_DRY_BRIDGE_PROSE if mode == "dry_run" else V17_CONF_BRIDGE_PROSE

    birth_sensor, resid = _make_birth_world(seed, N=24, D=12)
    rng_doc = np.random.default_rng(seed * 23 + 5)

    dom_streams = {
        dom: _sentence_to_unit_stream(
            eval_pool[dom][int(rng_doc.integers(0, len(eval_pool[dom])))],
            word_vecs,
        )
        for dom in DOMAINS
    }
    bridge_stream = _sentence_to_unit_stream(
        bridge_pool[int(rng_doc.integers(0, len(bridge_pool)))],
        word_vecs,
    )

    def _run_visit(
        order: tuple[int, int, int, int],
        *,
        living_k: bool,
        living_a: bool,
        permute_order: bool,
        p_seed: int,
    ) -> LivingZeroNNPerturbationSensor:
        s = _spawn_configured(birth_sensor, living_k=living_k, living_a=living_a)
        toks: list[np.ndarray] = []
        for idx in order:
            toks.extend(dom_streams[DOMAINS[idx]])
        if permute_order:
            rng_p = np.random.default_rng(p_seed)
            toks = [toks[k] for k in rng_p.permutation(len(toks))]
        toks.extend(bridge_stream)
        for v in toks:
            for _ in range(2):
                s.stream_step(v, dt=0.1, update_p_hist=True, update_couplings=True)
        for _ in range(settle_steps):
            s.stream_step(None, dt=0.1, update_p_hist=False, update_couplings=True)
        return s

    living_visits: dict[str, LivingZeroNNPerturbationSensor] = {}
    static_visits: dict[str, LivingZeroNNPerturbationSensor] = {}
    chiral_off_visits: dict[str, LivingZeroNNPerturbationSensor] = {}
    perm_visits: dict[str, LivingZeroNNPerturbationSensor] = {}
    for k, (vid, order) in enumerate(zip(VISIT_IDS, ORDERS)):
        living_visits[vid] = _run_visit(order, living_k=True, living_a=True, permute_order=False, p_seed=0)
        static_visits[vid] = _run_visit(order, living_k=False, living_a=False, permute_order=False, p_seed=0)
        chiral_off_visits[vid] = _run_visit(order, living_k=True, living_a=False, permute_order=False, p_seed=0)
        perm_visits[vid] = _run_visit(order, living_k=True, living_a=True, permute_order=True, p_seed=seed * 53 + 100 + k)

    static_k_drift = max(float(np.linalg.norm(static_visits[vid].K - birth_sensor.K)) for vid in VISIT_IDS)
    static_a_drift = max(float(np.linalg.norm(static_visits[vid].A)) for vid in VISIT_IDS)
    _check(static_k_drift == 0.0 and static_a_drift == 0.0, "F2 static visit violated frozen K/A invariant")

    cfg_m1 = HypothesisSensorConfig(probe_dt=0.1, probe_steps=1, quiet_steps=1, quiet_ambiguity_margin_floor=10.0)
    cfg_m4 = HypothesisSensorConfig(probe_dt=0.1, probe_steps=4, quiet_steps=1, quiet_ambiguity_margin_floor=10.0)
    n_bank = build_standard_probe_bank(12).shape[0]
    rng_uni = np.random.default_rng(seed * 37 + 13)
    uni_probe_idx = int(rng_uni.integers(0, n_bank))

    by_noise: dict[str, Any] = {}
    # Strictly disjoint per-regime RNG namespaces (`seed * 100000 + reg_id * 10000 + offset`)
    f2_regimes: tuple[tuple[str, int, float, float], ...] = (
        ("clean", 1, 0.0, 0.0),
        ("sym_10e3", 2, 1.0e-2, 1.0e-2),
        ("online_55e3", 3, 2.0e-3, 5.5e-2),
    )
    for label, reg_id, sigma_c, sigma_t in f2_regimes:
        base_seed = seed * 100000 + reg_id * 10000
        profs_m1 = {
            vid: capture_cached_hypothesis_profile(
                living_visits[vid], vid, config=cfg_m1, measurement_noise_std=sigma_c, expected_test_noise_std=sigma_t,
                noise_rng=np.random.default_rng(base_seed + 10 + k),
            )
            for k, vid in enumerate(VISIT_IDS)
        }
        profs_m4 = {
            vid: capture_cached_hypothesis_profile(
                living_visits[vid], vid, config=cfg_m4, measurement_noise_std=sigma_c, expected_test_noise_std=sigma_t,
                noise_rng=np.random.default_rng(base_seed + 20 + k),
            )
            for k, vid in enumerate(VISIT_IDS)
        }
        profs_st_m4 = {
            vid: capture_cached_hypothesis_profile(
                static_visits[vid], vid, config=cfg_m4, measurement_noise_std=sigma_c, expected_test_noise_std=sigma_t,
                noise_rng=np.random.default_rng(base_seed + 30 + k),
            )
            for k, vid in enumerate(VISIT_IDS)
        }
        profs_co_m4 = {
            vid: capture_cached_hypothesis_profile(
                chiral_off_visits[vid], vid, config=cfg_m4, measurement_noise_std=sigma_c, expected_test_noise_std=sigma_t,
                noise_rng=np.random.default_rng(base_seed + 40 + k),
            )
            for k, vid in enumerate(VISIT_IDS)
        }

        hits = {
            "quiet_shortlist_only": 0,
            "quiet_top2_recall": 0,
            "shortlist_plus_directed_b1_m1": 0,
            "shortlist_plus_directed_b1_m4": 0,
            "shortlist_plus_uniform_matched_b1_m4": 0,
            "shortlist_plus_quiet_matched_9steps": 0,
            "full_27step_active_m1_reference": 0,
            "pair_directed_b1_m4": 0,
            "pair_quiet_matched_8steps": 0,
            "pair_uniform_matched_b1_m4": 0,
            "pair_static_dK0_directed_b1_m4": 0,
            "pair_chiral_off_directed_b1_m4": 0,
            "pair_permuted_prose_null_m4": 0,
        }
        steps_rec: dict[str, int] = {}

        for k, vid in enumerate(VISIT_IDS):
            sens = living_visits[vid]
            r_dir_m1 = select_and_disambiguate_from_bank(
                sens, profs_m1, n_probes=1, config=cfg_m1, always_disambiguate_top2=True,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 100 + k),
            )
            r_dir_m4 = select_and_disambiguate_from_bank(
                sens, profs_m4, n_probes=1, config=cfg_m4, always_disambiguate_top2=True,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 120 + k),
            )
            if r_dir_m4.quiet_top_id == vid:
                hits["quiet_shortlist_only"] += 1
            if vid in (r_dir_m4.quiet_top_id, r_dir_m4.quiet_rival_id):
                hits["quiet_top2_recall"] += 1
            if not r_dir_m1.abstained and r_dir_m1.selected_hypothesis_id == vid:
                hits["shortlist_plus_directed_b1_m1"] += 1
            if not r_dir_m4.abstained and r_dir_m4.selected_hypothesis_id == vid:
                hits["shortlist_plus_directed_b1_m4"] += 1
            steps_rec["shortlist_plus_directed_b1_m1"] = r_dir_m1.total_simulated_steps
            steps_rec["shortlist_plus_directed_b1_m4"] = r_dir_m4.total_simulated_steps

            p_top_m4, p_riv_m4 = profs_m4[r_dir_m4.quiet_top_id], profs_m4[r_dir_m4.quiet_rival_id]
            r_uni_m4 = disambiguate_hypotheses_uniform_matched(
                sens, p_top_m4, p_riv_m4, probe_indices=(uni_probe_idx,), config=cfg_m4,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 140 + k),
            )
            if not r_uni_m4.abstained and r_uni_m4.selected_hypothesis_id == vid:
                hits["shortlist_plus_uniform_matched_b1_m4"] += 1
            steps_rec["shortlist_plus_uniform_matched_b1_m4"] = 1 + r_uni_m4.simulated_steps

            q9_obs, q9_steps, _ = measure_external_quiet_observable(
                sens, dt=0.1, quiet_steps=1, n_repeats=9,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 160 + k),
            )
            q9_best = min(VISIT_IDS, key=lambda h: (float(np.linalg.norm(q9_obs - profs_m4[h].quiet_observable)), h))
            if q9_best == vid:
                hits["shortlist_plus_quiet_matched_9steps"] += 1
            steps_rec["shortlist_plus_quiet_matched_9steps"] = q9_steps

            c_all, c_steps, _ = measure_external_contrasts(
                sens, build_standard_probe_bank(12), dt=0.1, probe_steps=1, n_repeats=1,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 180 + k),
            )
            f27_best = min(VISIT_IDS, key=lambda h: (float(np.linalg.norm(c_all - profs_m1[h].cached_contrasts)), h))
            if f27_best == vid:
                hits["full_27step_active_m1_reference"] += 1
            steps_rec["full_27step_active_m1_reference"] = c_steps

            other_ids = [h for h in VISIT_IDS if h != vid]
            closest_rival = min(
                other_ids,
                key=lambda h: (float(np.linalg.norm(profs_m4[vid].quiet_observable - profs_m4[h].quiet_observable)), h),
            )
            rp_dir = disambiguate_hypotheses_directed(
                sens, profs_m4[vid], profs_m4[closest_rival], n_probes=1, config=cfg_m4,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 200 + k),
            )
            rp_qui = disambiguate_hypotheses_quiet_matched(
                sens, profs_m4[vid], profs_m4[closest_rival], target_steps=rp_dir.simulated_steps, config=cfg_m4,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 220 + k),
            )
            rp_uni = disambiguate_hypotheses_uniform_matched(
                sens, profs_m4[vid], profs_m4[closest_rival], probe_indices=(uni_probe_idx,), config=cfg_m4,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 240 + k),
            )
            rp_st = disambiguate_hypotheses_directed(
                static_visits[vid], profs_st_m4[vid], profs_st_m4[closest_rival], n_probes=1, config=cfg_m4,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 260 + k),
            )
            rp_co = disambiguate_hypotheses_directed(
                chiral_off_visits[vid], profs_co_m4[vid], profs_co_m4[closest_rival], n_probes=1, config=cfg_m4,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 270 + k),
            )
            rp_perm = disambiguate_hypotheses_directed(
                perm_visits[vid], profs_m4[vid], profs_m4[closest_rival], n_probes=1, config=cfg_m4,
                measurement_noise_std=sigma_t, noise_rng=np.random.default_rng(base_seed + 280 + k),
            )
            if not rp_dir.abstained and rp_dir.selected_hypothesis_id == vid:
                hits["pair_directed_b1_m4"] += 1
            if not rp_qui.abstained and rp_qui.selected_hypothesis_id == vid:
                hits["pair_quiet_matched_8steps"] += 1
            if not rp_uni.abstained and rp_uni.selected_hypothesis_id == vid:
                hits["pair_uniform_matched_b1_m4"] += 1
            if not rp_st.abstained and rp_st.selected_hypothesis_id == vid:
                hits["pair_static_dK0_directed_b1_m4"] += 1
            if not rp_co.abstained and rp_co.selected_hypothesis_id == vid:
                hits["pair_chiral_off_directed_b1_m4"] += 1
            if not rp_perm.abstained and rp_perm.selected_hypothesis_id == vid:
                hits["pair_permuted_prose_null_m4"] += 1
            steps_rec["pair_directed_b1_m4"] = rp_dir.simulated_steps
            steps_rec["pair_quiet_matched_8steps"] = rp_qui.simulated_steps
            steps_rec["pair_uniform_matched_b1_m4"] = rp_uni.simulated_steps

        n_v = float(len(VISIT_IDS))
        by_noise[label] = {
            "sigma_cache": sigma_c,
            "sigma_test": sigma_t,
            "radius_semantics": profs_m4[VISIT_IDS[0]].radius_semantics,
            **{f"{k}_acc": float(v) / n_v for k, v in hits.items()},
            "steps": steps_rec,
        }

    return {
        "seed": seed,
        "birth_resid": resid,
        "static_k_drift": static_k_drift,
        "static_a_drift": static_a_drift,
        "uniform_probe_idx": uni_probe_idx,
        "by_noise": by_noise,
    }


# ---------------------------------------------------------------------------
# Family 3: Mandatory Invariants, Reflection Covariance, OOV & Nonvacuous Lean 4
# ---------------------------------------------------------------------------


def run_family_3_world(
    seed: int,
    oov_vecs: Mapping[str, np.ndarray],
    *,
    mode: str,
) -> dict[str, Any]:
    oov_pool = V17_DRY_OOV_PROSE if mode == "dry_run" else V17_CONF_OOV_PROSE
    w = _build_f1_world_pair(seed)
    s_i, s_j = w["s_i"], w["s_j"]
    d_i_before = s_i.state_digest()
    d_j_before = s_j.state_digest()

    cfg = HypothesisSensorConfig(probe_dt=0.1, probe_steps=1, quiet_steps=1)
    cfg_m4 = HypothesisSensorConfig(probe_dt=0.1, probe_steps=4, quiet_steps=1)
    wrapper = HypothesisDirectedSensor(cfg)
    p_i = wrapper.capture_profile(s_i, "H_i")
    p_j = wrapper.capture_profile(s_j, "H_j")
    sel_orig = wrapper.select_probes(p_i, p_j, n_probes=2)
    res_orig = wrapper.disambiguate_pair(s_i, p_i, p_j, n_probes=1)

    # 1. Exact O(D) proper rotation (det=+1) AND full Haar improper reflection (det=-1) covariance
    cov_errs: dict[str, float] = {}
    align_errs: dict[str, float] = {}
    cov_idx_match = True
    cov_choice_match = True
    for tag, det_sign, q_seed in (("proper_rot", 1, seed * 41 + 1), ("haar_refl", -1, seed * 41 + 2)):
        Q = _haar_orthogonal(s_i.D, q_seed, det_sign=det_sign)
        s_i_r = s_i.clone()
        s_j_r = s_j.clone()
        s_i_r.apply_orthogonal_frame(Q)
        s_j_r.apply_orthogonal_frame(Q)
        bank_r = build_standard_probe_bank(s_i.D, frame=Q)
        p_i_r = capture_cached_hypothesis_profile(
            s_i_r, "H_i", probe_bank=bank_r, probe_bank_is_precommitted_fixed=True, config=cfg
        )
        p_j_r = capture_cached_hypothesis_profile(
            s_j_r, "H_j", probe_bank=bank_r, probe_bank_is_precommitted_fixed=True, config=cfg
        )
        sel_r = select_hypothesis_directed_probes(p_i_r, p_j_r, n_probes=2, config=cfg)
        res_r = disambiguate_hypotheses_directed(s_i_r, p_i_r, p_j_r, n_probes=1, config=cfg)

        if sel_r.selected_probe_indices != sel_orig.selected_probe_indices:
            cov_idx_match = False
        if res_r.selected_hypothesis_id != res_orig.selected_hypothesis_id:
            cov_choice_match = False
        err_probe = float(np.max(np.abs(sel_r.best_probe - sel_orig.best_probe @ Q.T)))
        err_margin = abs(sel_r.best_margin - sel_orig.best_margin)
        err_dist = max(abs(res_r.dist_to_i - res_orig.dist_to_i), abs(res_r.dist_to_j - res_orig.dist_to_j))
        cov_errs[tag] = max(err_probe, err_margin, err_dist)

        pub_src = np.vstack([np.eye(s_i.D), -np.eye(s_i.D)])
        pub_tgt = pub_src @ Q.T
        p_i_al = align_profile_via_calibration_axes(p_i, pub_src, pub_tgt)
        align_errs[tag] = float(np.max(np.abs(p_i_al.cached_contrasts - p_i_r.cached_contrasts)))

    # 2. Fail-closed OOV heraldry abstention under require_ball_membership=True (using split-dedicated OOV pool!)
    bank = build_standard_probe_bank(s_i.D)
    s_oov, _ = _make_birth_world(seed + 50000, N=24, D=12)
    oov_sent = oov_pool[seed % len(oov_pool)]
    for v in _sentence_to_unit_stream(oov_sent, oov_vecs):
        for _ in range(2):
            s_oov.stream_step(v, dt=0.1, update_p_hist=True, update_couplings=True)
    cfg_ball = HypothesisSensorConfig(probe_dt=0.1, probe_steps=1, quiet_steps=1, require_ball_membership=True)
    tight_r = np.full(bank.shape[0], 1e-3)
    p_i_t = CachedHypothesisProfile(**{**p_i.__dict__, "contrast_radii": tight_r, "radius_semantics": "deterministic_bounded_error"})
    p_j_t = CachedHypothesisProfile(**{**p_j.__dict__, "contrast_radii": tight_r, "radius_semantics": "deterministic_bounded_error"})
    res_oov = disambiguate_hypotheses_directed(s_oov, p_i_t, p_j_t, n_probes=1, config=cfg_ball)
    oov_abstained_ok = bool(res_oov.abstained and res_oov.abstain_reason == "OUTSIDE_BOTH_CERTIFIED_BALLS")

    # 3. Direct Nonvacuous Triple Lean 4 Bounds Audit
    # 3a. AnchorRecovery.lean (single-step direct contrasts)
    all_c_i, _, _ = measure_external_contrasts(s_i, bank, dt=0.1, probe_steps=1)
    anc_audit = verify_anchor_recovery_lean_bound(s_i.Z, bank, all_c_i)

    # 3b. ProbeSeparation.lean (nonvacuous deterministic bounded-error positive + contact-boundary + witness + ideal tangent)
    p_i_m4 = capture_cached_hypothesis_profile(s_i, "H_i", config=cfg_m4)
    p_j_m4 = capture_cached_hypothesis_profile(s_j, "H_j", config=cfg_m4)
    sel_clean_m4 = select_hypothesis_directed_probes(p_i_m4, p_j_m4, n_probes=1, config=cfg_m4)

    # Admissible positive quiet-ambiguous bounded radii:
    #   r_q = 0.60 * quiet_gap => quiet_gap <= 1.20 * quiet_gap (quiet overlap holds NONVACUOUSLY!)
    #   eps_a = 0.25 * best_gap_m4 => best_gap_m4 > 0.50 * best_gap_m4 (active separation holds NONVACUOUSLY!)
    r_q_pos = 0.60 * max(sel_clean_m4.quiet_gap, 1e-6)
    eps_a_pos = 0.25 * sel_clean_m4.best_gap
    p_i_pos = CachedHypothesisProfile(**{
        **p_i_m4.__dict__,
        "quiet_radius": r_q_pos,
        "contrast_radii": np.full(bank.shape[0], eps_a_pos, dtype=np.float64),
        "radius_semantics": "deterministic_bounded_error",
    })
    p_j_pos = CachedHypothesisProfile(**{
        **p_j_m4.__dict__,
        "quiet_radius": r_q_pos,
        "contrast_radii": np.full(bank.shape[0], eps_a_pos, dtype=np.float64),
        "radius_semantics": "deterministic_bounded_error",
    })
    cfg_zero_tol = HypothesisSensorConfig(probe_dt=0.1, probe_steps=4, quiet_steps=1, min_certified_margin=0.0)
    sel_pos = select_hypothesis_directed_probes(p_i_pos, p_j_pos, n_probes=1, config=cfg_zero_tol)
    sep_pos_audit = verify_probe_separation_lean_bounds(
        p_i_pos, p_j_pos, sel_pos, z_true_i=s_i.Z, z_true_j=s_j.Z, beta_in=float(s_i.config.beta_in), min_certified_margin=0.0
    )

    # Construct explicit deterministic worst-case quiet midpoint & bounded active contrast perturbations:
    q_mid = 0.5 * (p_i_pos.quiet_observable + p_j_pos.quiet_observable)
    quiet_midpoint_in_both = bool(
        float(np.linalg.norm(q_mid - p_i_pos.quiet_observable)) <= r_q_pos
        and float(np.linalg.norm(q_mid - p_j_pos.quiet_observable)) <= r_q_pos
    )
    rng_bnd = np.random.default_rng(seed * 41 + 55)
    e_raw_i = rng_bnd.standard_normal(p_i_pos.cached_contrasts[sel_pos.best_probe_index].shape)
    e_raw_j = rng_bnd.standard_normal(p_j_pos.cached_contrasts[sel_pos.best_probe_index].shape)
    e_bnd_i = (0.99 * eps_a_pos / float(np.linalg.norm(e_raw_i))) * e_raw_i
    e_bnd_j = (0.99 * eps_a_pos / float(np.linalg.norm(e_raw_j))) * e_raw_j
    obs_ci = p_i_pos.cached_contrasts[sel_pos.best_probe_index] + e_bnd_i
    obs_cj = p_j_pos.cached_contrasts[sel_pos.best_probe_index] + e_bnd_j
    bounded_active_resolves_both = bool(
        float(np.linalg.norm(obs_ci - p_i_pos.cached_contrasts[sel_pos.best_probe_index])) <= eps_a_pos
        and float(np.linalg.norm(obs_ci - p_j_pos.cached_contrasts[sel_pos.best_probe_index])) > eps_a_pos
        and float(np.linalg.norm(obs_cj - p_j_pos.cached_contrasts[sel_pos.best_probe_index])) <= eps_a_pos
        and float(np.linalg.norm(obs_cj - p_i_pos.cached_contrasts[sel_pos.best_probe_index])) > eps_a_pos
    )

    # Exact contact-boundary negative case: eps_i = eps_j = 0.5 * best_gap_m4 => margin == 0 => MUST fail certification!
    eps_contact = 0.50 * sel_clean_m4.best_gap
    p_i_contact = CachedHypothesisProfile(**{
        **p_i_pos.__dict__,
        "contrast_radii": np.full(bank.shape[0], eps_contact, dtype=np.float64),
    })
    p_j_contact = CachedHypothesisProfile(**{
        **p_j_pos.__dict__,
        "contrast_radii": np.full(bank.shape[0], eps_contact, dtype=np.float64),
    })
    sel_contact = select_hypothesis_directed_probes(p_i_contact, p_j_contact, n_probes=1, config=cfg_zero_tol)
    sep_contact_audit = verify_probe_separation_lean_bounds(p_i_contact, p_j_contact, sel_contact, min_certified_margin=0.0)
    cfg_cert = HypothesisSensorConfig(probe_dt=0.1, probe_steps=4, quiet_steps=1, min_certified_margin=0.0, require_certified_margin=True)
    res_contact = disambiguate_hypotheses_directed(s_i, p_i_contact, p_j_contact, n_probes=1, config=cfg_cert)
    uncert_ok = bool(res_contact.abstained and res_contact.abstain_reason == "UNCERTIFIED_PROBE_MARGIN" and res_contact.simulated_steps == 0)

    probe_sep_full_ok = bool(
        sep_pos_audit["probe_no_decision_consistent"]
        and sep_pos_audit["probe_resolves_premise_quiet_overlap"]
        and sep_pos_audit["probe_resolves_premise_active_margin"]
        and sep_pos_audit["probe_resolves_evaluated"]
        and sep_pos_audit["probe_resolution_iff_consistent"]
        and quiet_midpoint_in_both
        and bounded_active_resolves_both
        and sep_contact_audit["probe_no_decision_consistent"]
        and (not sep_contact_audit["probe_resolves_evaluated"])
        and sep_contact_audit["probe_resolution_iff_consistent"]
        and sep_pos_audit["ideal_tangent_illuminated_all_satisfied"]
        and float(sep_pos_audit["ideal_tangent_max_violation"]) == 0.0
    )

    # 3c. ChiralSurvival.lean (with Haar improper reflection det=-1 + random site permutation)
    Q_chi = _haar_orthogonal(s_i.D, seed * 41 + 9, det_sign=-1)
    perm_chi = [int(x) for x in np.random.default_rng(seed * 41 + 10).permutation(s_i.N)]
    chi_audit = verify_chiral_survival_lean_bounds(
        s_i, s_j, frame_Q=Q_chi, site_perm=perm_chi, bond_pert_eps=1e-3, pose_pert_delta=1e-3, seed=seed * 41 + 11
    )

    zero_parent_mutation = bool(s_i.state_digest() == d_i_before and s_j.state_digest() == d_j_before)

    return {
        "seed": seed,
        "birth_resid": w["birth_resid"],
        "zero_parent_mutation": zero_parent_mutation,
        "uses_private_state": bool(sel_orig.uses_private_state),
        "proper_rot_cov_err": cov_errs["proper_rot"],
        "haar_refl_cov_err": cov_errs["haar_refl"],
        "max_cov_err": max(cov_errs.values()),
        "cov_index_and_choice_exact": bool(cov_idx_match and cov_choice_match),
        "proper_rot_align_err": align_errs["proper_rot"],
        "haar_refl_align_err": align_errs["haar_refl"],
        "max_align_err": max(align_errs.values()),
        "uncertified_margin_abstain_ok": uncert_ok,
        "oov_heraldry_abstain_ok": oov_abstained_ok,
        "lean_anchor_all_satisfied": bool(anc_audit["all_satisfied"]),
        "lean_anchor_pairs_checked": int(anc_audit["n_pairs_checked"]),
        "lean_anchor_max_violation": float(anc_audit["max_violation"]),
        "lean_probe_sep_positive_resolves": bool(sep_pos_audit["probe_resolves_evaluated"]),
        "lean_probe_sep_contact_rejected": bool(not sep_contact_audit["probe_resolves_evaluated"]),
        "lean_probe_sep_quiet_midpoint_witness": quiet_midpoint_in_both,
        "lean_probe_sep_bounded_active_certified": bounded_active_resolves_both,
        "lean_probe_sep_all_satisfied": probe_sep_full_ok,
        "lean_probe_sep_ideal_tangent_sites_checked": int(sep_pos_audit["ideal_tangent_illuminated_sites_checked"]),
        "lean_probe_sep_ideal_tangent_max_violation": float(sep_pos_audit["ideal_tangent_max_violation"]),
        "lean_chiral_all_satisfied": bool(chi_audit["all_chiral_lean_bounds_satisfied"]),
        "lean_chiral_skew_err": float(chi_audit["chiral_skew_max_err"]),
        "lean_chiral_cov_err": float(chi_audit["chiral_covariant_max_err"]),
        "lean_chiral_max_violation": float(chi_audit["chiral_field_bound_max_violation"]),
    }


# ---------------------------------------------------------------------------
# Summary Aggregation, Exact Wilcoxon/Holm Contrasts & Verdict Evaluator
# ---------------------------------------------------------------------------


def compute_summaries_and_verdicts(
    f1_worlds: Sequence[Mapping[str, Any]],
    f2_worlds: Sequence[Mapping[str, Any]],
    f3_worlds: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    alpha_holm: float = 0.01,
) -> dict[str, Any]:
    _check(mode in ("dry_run", "confirmatory"), f"Invalid mode: {mode}")

    # --- Family 1 summaries ---
    f1_summary: dict[str, Any] = {
        "n_worlds": len(f1_worlds),
        "max_p_hist_diff_fro": float(max(float(w["p_hist_diff_fro"]) for w in f1_worlds)),
        "max_static_k_drift": float(max(float(w["static_k_drift"]) for w in f1_worlds)),
        "max_static_a_drift": float(max(float(w["static_a_drift"]) for w in f1_worlds)),
        "by_noise": {},
    }
    for label in ("clean", "sym_8e3", "online_25e3"):
        rows = [w["by_noise"][label] for w in f1_worlds]
        keys_mean = [
            "quiet_gap",
            "quiet_combined_rms_scale",
            "directed_m1_best_gap",
            "directed_m4_best_gap",
            "directed_b1_m1_acc",
            "quiet_matched_2steps_acc",
            "uniform_matched_b1_m1_acc",
            "uniform_full_26_m1_acc",
            "directed_b1_m4_acc",
            "quiet_matched_8steps_acc",
            "uniform_matched_b1_m4_acc",
            "uniform_full_26_m4_acc",
            "static_dK0_directed_b1_m4_acc",
            "chiral_off_directed_b1_m4_acc",
            "shuffled_history_null_b1_m4_acc",
        ]
        s_dict: dict[str, Any] = {
            f"mean_{k}": float(np.mean([float(r[k]) for r in rows])) for k in keys_mean
        }
        s_dict["radius_semantics"] = str(rows[0]["radius_semantics"])
        s_dict["steps_directed_b1_m1"] = int(rows[0]["directed_b1_m1_steps"])
        s_dict["steps_full_26_m1"] = int(rows[0]["uniform_full_26_m1_steps"])
        s_dict["steps_directed_b1_m4"] = int(rows[0]["directed_b1_m4_steps"])
        s_dict["steps_full_26_m4"] = int(rows[0]["uniform_full_26_m4_steps"])
        if label == "online_25e3":
            s_dict["mean_het_lean_net_margin_acc"] = float(np.mean([float(r["het_lean_net_margin_acc"]) for r in rows]))
            s_dict["mean_het_raw_gap_acc"] = float(np.mean([float(r["het_raw_gap_acc"]) for r in rows]))
            s_dict["frac_het_lean_avoided_corrupt"] = float(np.mean([1.0 if r["het_lean_avoided_corrupt"] else 0.0 for r in rows]))
        f1_summary["by_noise"][label] = s_dict

    # --- Family 2 summaries ---
    f2_summary: dict[str, Any] = {
        "n_worlds": len(f2_worlds),
        "max_static_k_drift": float(max(float(w["static_k_drift"]) for w in f2_worlds)),
        "max_static_a_drift": float(max(float(w["static_a_drift"]) for w in f2_worlds)),
        "by_noise": {},
    }
    f2_acc_keys = [
        "quiet_shortlist_only_acc",
        "quiet_top2_recall_acc",
        "shortlist_plus_directed_b1_m1_acc",
        "shortlist_plus_directed_b1_m4_acc",
        "shortlist_plus_uniform_matched_b1_m4_acc",
        "shortlist_plus_quiet_matched_9steps_acc",
        "full_27step_active_m1_reference_acc",
        "pair_directed_b1_m4_acc",
        "pair_quiet_matched_8steps_acc",
        "pair_uniform_matched_b1_m4_acc",
        "pair_static_dK0_directed_b1_m4_acc",
        "pair_chiral_off_directed_b1_m4_acc",
        "pair_permuted_prose_null_m4_acc",
    ]
    for label in ("clean", "sym_10e3", "online_55e3"):
        rows = [w["by_noise"][label] for w in f2_worlds]
        f2_summary["by_noise"][label] = {
            "radius_semantics": str(rows[0]["radius_semantics"]),
            **{f"mean_{k}": float(np.mean([float(r[k]) for r in rows])) for k in f2_acc_keys},
            "steps": dict(rows[0]["steps"]),
        }

    # --- Family 3 summaries ---
    f3_summary: dict[str, Any] = {
        "n_worlds": len(f3_worlds),
        "all_zero_parent_mutation": bool(all(w["zero_parent_mutation"] for w in f3_worlds)),
        "all_zero_private_state": bool(all(not w["uses_private_state"] for w in f3_worlds)),
        "all_cov_exact": bool(all(w["cov_index_and_choice_exact"] and float(w["max_cov_err"]) <= 1e-12 for w in f3_worlds)),
        "max_cov_err": float(max(float(w["max_cov_err"]) for w in f3_worlds)),
        "all_align_exact": bool(all(float(w["max_align_err"]) <= 1e-12 for w in f3_worlds)),
        "max_align_err": float(max(float(w["max_align_err"]) for w in f3_worlds)),
        "all_uncertified_abstain_ok": bool(all(w["uncertified_margin_abstain_ok"] for w in f3_worlds)),
        "all_oov_abstain_ok": bool(all(w["oov_heraldry_abstain_ok"] for w in f3_worlds)),
        "all_lean_anchor_satisfied": bool(all(w["lean_anchor_all_satisfied"] and float(w["lean_anchor_max_violation"]) == 0.0 for w in f3_worlds)),
        "total_lean_anchor_pairs_checked": int(sum(int(w["lean_anchor_pairs_checked"]) for w in f3_worlds)),
        "max_lean_anchor_violation": float(max(float(w["lean_anchor_max_violation"]) for w in f3_worlds)),
        "all_lean_probe_sep_satisfied": bool(
            all(w["lean_probe_sep_all_satisfied"] and float(w["lean_probe_sep_ideal_tangent_max_violation"]) == 0.0 for w in f3_worlds)
        ),
        "total_lean_probe_sep_ideal_tangent_sites_checked": int(
            sum(int(w["lean_probe_sep_ideal_tangent_sites_checked"]) for w in f3_worlds)
        ),
        "max_lean_probe_sep_ideal_tangent_violation": float(
            max(float(w["lean_probe_sep_ideal_tangent_max_violation"]) for w in f3_worlds)
        ),
        "all_lean_chiral_satisfied": bool(all(w["lean_chiral_all_satisfied"] and float(w["lean_chiral_max_violation"]) == 0.0 for w in f3_worlds)),
        "max_lean_chiral_skew_err": float(max(float(w["lean_chiral_skew_err"]) for w in f3_worlds)),
        "max_lean_chiral_cov_err": float(max(float(w["lean_chiral_cov_err"]) for w in f3_worlds)),
        "max_lean_chiral_violation": float(max(float(w["lean_chiral_max_violation"]) for w in f3_worlds)),
    }

    # --- Primary Paired Wilcoxon Contrasts (12 confirmatory tests, Holm-Bonferroni corrected) ---
    f1_sym = [w["by_noise"]["sym_8e3"] for w in f1_worlds]
    f1_onl = [w["by_noise"]["online_25e3"] for w in f1_worlds]
    f2_sym = [w["by_noise"]["sym_10e3"] for w in f2_worlds]
    f2_onl = [w["by_noise"]["online_55e3"] for w in f2_worlds]

    raw_contrasts: dict[str, dict[str, Any]] = {
        "C01_f1_sym8e3_dir_m4_vs_quiet_8": _exact_wilcoxon_signed_rank_two_sided(
            [r["directed_b1_m4_acc"] - r["quiet_matched_8steps_acc"] for r in f1_sym]
        ),
        "C02_f1_sym8e3_dir_m4_vs_unif_m4": _exact_wilcoxon_signed_rank_two_sided(
            [r["directed_b1_m4_acc"] - r["uniform_matched_b1_m4_acc"] for r in f1_sym]
        ),
        "C03_f1_onl25e3_dir_m4_vs_quiet_8": _exact_wilcoxon_signed_rank_two_sided(
            [r["directed_b1_m4_acc"] - r["quiet_matched_8steps_acc"] for r in f1_onl]
        ),
        "C04_f1_onl25e3_dir_m4_vs_unif_m4": _exact_wilcoxon_signed_rank_two_sided(
            [r["directed_b1_m4_acc"] - r["uniform_matched_b1_m4_acc"] for r in f1_onl]
        ),
        "C05_f1b_onl25e3_het_lean_vs_raw_gap": _exact_wilcoxon_signed_rank_two_sided(
            [r["het_lean_net_margin_acc"] - r["het_raw_gap_acc"] for r in f1_onl]
        ),
        "C06_f1_onl25e3_living_m4_vs_static_m4": _exact_wilcoxon_signed_rank_two_sided(
            [r["directed_b1_m4_acc"] - r["static_dK0_directed_b1_m4_acc"] for r in f1_onl]
        ),
        "C07_f1_onl25e3_dir_m4_vs_shuffled_null": _exact_wilcoxon_signed_rank_two_sided(
            [r["directed_b1_m4_acc"] - r["shuffled_history_null_b1_m4_acc"] for r in f1_onl]
        ),
        "C08_f2_sym10e3_pair_dir_m4_vs_quiet_8": _exact_wilcoxon_signed_rank_two_sided(
            [r["pair_directed_b1_m4_acc"] - r["pair_quiet_matched_8steps_acc"] for r in f2_sym]
        ),
        "C09_f2_sym10e3_pair_living_m4_vs_static_m4": _exact_wilcoxon_signed_rank_two_sided(
            [r["pair_directed_b1_m4_acc"] - r["pair_static_dK0_directed_b1_m4_acc"] for r in f2_sym]
        ),
        "C10_f2_sym10e3_pair_dir_m4_vs_permuted_prose": _exact_wilcoxon_signed_rank_two_sided(
            [r["pair_directed_b1_m4_acc"] - r["pair_permuted_prose_null_m4_acc"] for r in f2_sym]
        ),
        "C11_f2_sym10e3_bank_dir_m4_vs_quiet_shortlist": _exact_wilcoxon_signed_rank_two_sided(
            [r["shortlist_plus_directed_b1_m4_acc"] - r["quiet_shortlist_only_acc"] for r in f2_sym]
        ),
        "C12_f2_onl55e3_pair_dir_m4_vs_unif_m4": _exact_wilcoxon_signed_rank_two_sided(
            [r["pair_directed_b1_m4_acc"] - r["pair_uniform_matched_b1_m4_acc"] for r in f2_onl]
        ),
    }

    h5_val = bool(
        f3_summary["all_zero_parent_mutation"]
        and f3_summary["all_zero_private_state"]
        and f3_summary["all_cov_exact"]
        and f3_summary["all_align_exact"]
        and f3_summary["all_uncertified_abstain_ok"]
        and f3_summary["all_oov_abstain_ok"]
    )
    h6_val = bool(
        f3_summary["all_lean_anchor_satisfied"]
        and f3_summary["all_lean_probe_sep_satisfied"]
        and f3_summary["all_lean_chiral_satisfied"]
    )

    if mode == "dry_run":
        holm_contrasts: dict[str, Any] = {
            k: {**v, "p_holm": None, "passes_holm": "NOT_EVALUATED"} for k, v in raw_contrasts.items()
        }
        hypotheses: dict[str, Any] = {
            "H1_localized_directed_beats_quiet_and_uniform": "NOT_EVALUATED",
            "H2_heteroscedastic_noise_aware_margin_beats_raw_gap": "NOT_EVALUATED",
            "H3_living_and_equal_count_temporal_order_causality": "NOT_EVALUATED",
            "H4_disjoint_prose_directed_and_living_propagation": "NOT_EVALUATED",
            "H5_exact_od_reflection_zero_mutation_oov_abstain": h5_val,
            "H6_nonvacuous_triple_lean4_bounds_satisfied": h6_val,
        }
        n_holm_pass: int | str = "NOT_EVALUATED"
        n_hyp_pass: int | str = "NOT_EVALUATED"
    else:
        holm_contrasts = _apply_holm_bonferroni(raw_contrasts, alpha=alpha_holm)
        s1_sym = f1_summary["by_noise"]["sym_8e3"]
        s1_onl = f1_summary["by_noise"]["online_25e3"]
        h1 = bool(
            s1_sym["mean_directed_b1_m4_acc"] >= 0.85
            and s1_onl["mean_directed_b1_m4_acc"] >= 0.85
            and holm_contrasts["C01_f1_sym8e3_dir_m4_vs_quiet_8"]["passes_holm"]
            and holm_contrasts["C02_f1_sym8e3_dir_m4_vs_unif_m4"]["passes_holm"]
            and holm_contrasts["C03_f1_onl25e3_dir_m4_vs_quiet_8"]["passes_holm"]
            and holm_contrasts["C04_f1_onl25e3_dir_m4_vs_unif_m4"]["passes_holm"]
        )
        h2 = bool(
            s1_onl["mean_het_lean_net_margin_acc"] >= 0.80
            and (s1_onl["mean_het_lean_net_margin_acc"] - s1_onl["mean_het_raw_gap_acc"]) >= 0.20
            and holm_contrasts["C05_f1b_onl25e3_het_lean_vs_raw_gap"]["passes_holm"]
        )
        h3 = bool(
            f1_summary["max_p_hist_diff_fro"] <= 1e-13
            and f1_summary["max_static_k_drift"] == 0.0
            and f1_summary["max_static_a_drift"] == 0.0
            and s1_onl["mean_shuffled_history_null_b1_m4_acc"] <= 0.65
            and holm_contrasts["C06_f1_onl25e3_living_m4_vs_static_m4"]["passes_holm"]
            and holm_contrasts["C07_f1_onl25e3_dir_m4_vs_shuffled_null"]["passes_holm"]
        )
        h4 = bool(
            f2_summary["max_static_k_drift"] == 0.0
            and f2_summary["max_static_a_drift"] == 0.0
            and holm_contrasts["C08_f2_sym10e3_pair_dir_m4_vs_quiet_8"]["passes_holm"]
            and holm_contrasts["C09_f2_sym10e3_pair_living_m4_vs_static_m4"]["passes_holm"]
            and holm_contrasts["C10_f2_sym10e3_pair_dir_m4_vs_permuted_prose"]["passes_holm"]
            and holm_contrasts["C11_f2_sym10e3_bank_dir_m4_vs_quiet_shortlist"]["passes_holm"]
            and holm_contrasts["C12_f2_onl55e3_pair_dir_m4_vs_unif_m4"]["passes_holm"]
        )
        hypotheses = {
            "H1_localized_directed_beats_quiet_and_uniform": h1,
            "H2_heteroscedastic_noise_aware_margin_beats_raw_gap": h2,
            "H3_living_and_equal_count_temporal_order_causality": h3,
            "H4_disjoint_prose_directed_and_living_propagation": h4,
            "H5_exact_od_reflection_zero_mutation_oov_abstain": h5_val,
            "H6_nonvacuous_triple_lean4_bounds_satisfied": h6_val,
        }
        n_holm_pass = sum(1 for v in holm_contrasts.values() if v["passes_holm"] is True)
        n_hyp_pass = sum(1 for v in hypotheses.values() if v is True)

    universal_integrity_ok = bool(
        h5_val
        and h6_val
        and f1_summary["max_p_hist_diff_fro"] <= 1e-13
        and f1_summary["max_static_k_drift"] == 0.0
        and f1_summary["max_static_a_drift"] == 0.0
        and f2_summary["max_static_k_drift"] == 0.0
        and f2_summary["max_static_a_drift"] == 0.0
    )

    return {
        "family1_summary": f1_summary,
        "family2_summary": f2_summary,
        "family3_summary": f3_summary,
        "holm_contrasts": holm_contrasts,
        "hypotheses": hypotheses,
        "n_holm_passed": n_holm_pass,
        "n_holm_total": len(raw_contrasts),
        "n_hypotheses_passed": n_hyp_pass,
        "n_hypotheses_total": len(hypotheses),
        "universal_integrity_ok": universal_integrity_ok,
    }


# ---------------------------------------------------------------------------
# Minimal Scientific Receipt Validator (Bounded Scope: Schema, Custody, Recomputation)
# ---------------------------------------------------------------------------


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{idx}]")
    elif isinstance(obj, float):
        _check(math.isfinite(obj), f"Non-finite float at {path}: {obj}")


def verify_and_evaluate_receipt(receipt_path: Path) -> dict[str, Any]:
    raw_bytes = receipt_path.read_bytes()
    actual_sha = _sha256_bytes(raw_bytes)
    sidecar_path = Path(str(receipt_path) + ".sha256")
    _check(sidecar_path.exists(), f"Missing sidecar: {sidecar_path.name}")
    expected_sha = sidecar_path.read_text(encoding="utf-8").strip().split()[0]
    _check(actual_sha == expected_sha, f"Receipt SHA-256 mismatch: {actual_sha} != {expected_sha}")

    raw_text = raw_bytes.decode("utf-8")
    _check("/Users/" not in raw_text and "/home/" not in raw_text, "Local workstation path leak detected in receipt")

    rec = json.loads(raw_text)
    _assert_all_finite(rec)
    for req_key in ("schema_version", "mode", "git", "provenance", "disjointness", "raw_worlds", "evaluation"):
        _check(req_key in rec, f"Missing top-level receipt key: {req_key}")

    disj = rec["disjointness"]
    _check(disj.get("all_disjoint") is True, "Receipt disjointness check failed")
    _check(
        disj.get("dry_conf_eval_overlap") == 0
        and disj.get("dry_conf_bridge_overlap") == 0
        and disj.get("dry_conf_oov_overlap") == 0,
        "Dry/confirmatory prose sentence overlap reported in receipt",
    )

    # Recompute current bundle & corpus disjointness when verifying against the matching clean HEAD
    cur_git = _git_info()
    bundle_rechecked = False
    if cur_git["is_clean"] and cur_git["head"] == rec["git"]["head"]:
        cur_bundle = _compute_pre_run_bundle()
        _check(
            cur_bundle["pre_run_bundle_sha256"] == rec["provenance"]["pre_run_bundle_sha256"],
            "Current clean HEAD source bundle SHA-256 does not match receipt provenance",
        )
        cur_disj = _verify_disjointness_audit()
        _check(cur_disj == disj, "Current disjointness audit does not match receipt")
        bundle_rechecked = True

    mode = rec["mode"]
    f1 = rec["raw_worlds"]["family1"]
    f2 = rec["raw_worlds"]["family2"]
    f3 = rec["raw_worlds"]["family3"]
    if mode == "confirmatory":
        _check(rec["git"]["is_clean"] is True, "Confirmatory receipt must be produced from a clean Git HEAD")
        _check([w["seed"] for w in f1] == list(CONF_F1_SEEDS), "Family 1 confirmatory seed mismatch")
        _check([w["seed"] for w in f2] == list(CONF_F2_SEEDS), "Family 2 confirmatory seed mismatch")
        _check([w["seed"] for w in f3] == list(CONF_F3_SEEDS), "Family 3 confirmatory seed mismatch")
    else:
        _check([w["seed"] for w in f1] == list(DRY_F1_SEEDS), "Family 1 dry seed mismatch")
        _check([w["seed"] for w in f2] == list(DRY_F2_SEEDS), "Family 2 dry seed mismatch")
        _check([w["seed"] for w in f3] == list(DRY_F3_SEEDS), "Family 3 dry seed mismatch")

    recomputed = compute_summaries_and_verdicts(f1, f2, f3, mode=mode)
    stored_bytes = _canonical_json_bytes(rec["evaluation"])
    recomp_bytes = _canonical_json_bytes(recomputed)
    _check(stored_bytes == recomp_bytes, "Recomputed summaries/verdicts differ from stored evaluation block")

    return {
        "receipt_sha256": actual_sha,
        "mode": mode,
        "source_bundle_rechecked": bundle_rechecked,
        "universal_integrity_ok": recomputed["universal_integrity_ok"],
        "n_hypotheses_passed": recomputed["n_hypotheses_passed"],
        "n_hypotheses_total": recomputed["n_hypotheses_total"],
        "n_holm_passed": recomputed["n_holm_passed"],
        "n_holm_total": recomputed["n_holm_total"],
        "verified": True,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ZeroNN v17 Hypothesis-Directed Internal Sensing Benchmark")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="Run disjoint 6-world dry calibration split (970xxx)")
    group.add_argument("--confirmatory", action="store_true", help="Run locked 60-world confirmatory split (971xxx-973xxx)")
    group.add_argument("--verify-receipt", type=str, default="", help="Verify an existing receipt JSON and sidecar")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow dirty worktree (permitted ONLY with --dry-run)")
    args = parser.parse_args(argv)

    if args.verify_receipt:
        rep = verify_and_evaluate_receipt(Path(args.verify_receipt).resolve())
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0

    mode = "dry_run" if args.dry_run else "confirmatory"
    git = _git_info()
    if mode == "confirmatory":
        _check(not args.allow_dirty, "--allow-dirty is forbidden in --confirmatory mode")
        _check(git["is_clean"], f"Confirmatory run requires clean Git HEAD; dirty entries: {git['dirty_entries']}")
    elif not git["is_clean"] and not args.allow_dirty:
        raise ValueError("Worktree is dirty; pass --allow-dirty for dry-run exploration only")

    t0 = time.perf_counter()
    disjointness = _verify_disjointness_audit()
    provenance = _compute_pre_run_bundle()
    word_vecs, oov_vecs, prose_meta = _build_v17_prose_spectral_geometry(dim=12)

    f1_seeds = DRY_F1_SEEDS if mode == "dry_run" else CONF_F1_SEEDS
    f2_seeds = DRY_F2_SEEDS if mode == "dry_run" else CONF_F2_SEEDS
    f3_seeds = DRY_F3_SEEDS if mode == "dry_run" else CONF_F3_SEEDS

    f1_worlds = [run_family_1_world(s) for s in f1_seeds]
    f2_worlds = [run_family_2_world(s, word_vecs, mode=mode) for s in f2_seeds]
    f3_worlds = [run_family_3_world(s, oov_vecs, mode=mode) for s in f3_seeds]

    evaluation = compute_summaries_and_verdicts(f1_worlds, f2_worlds, f3_worlds, mode=mode)
    elapsed_sec = round(time.perf_counter() - t0, 3)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bundle_short = provenance["pre_run_bundle_sha256"][:12]
    receipt_obj = {
        "schema_version": "zeronn_v17_hypothesis_directed_v2",
        "track": "living_zeronn_v17_hypothesis_directed_sensor",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "mode": mode,
        "timestamp_utc": stamp,
        "elapsed_seconds": elapsed_sec,
        "python_optimize_flag": int(sys.flags.optimize),
        "git": git,
        "provenance": provenance,
        "disjointness": disjointness,
        "prose_geometry_meta": prose_meta,
        "raw_worlds": {
            "family1": f1_worlds,
            "family2": f2_worlds,
            "family3": f3_worlds,
        },
        "evaluation": evaluation,
    }

    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RECEIPTS_DIR / f"hypothesis_directed_v17_{mode}_{stamp}_{bundle_short}.json"
    json_text = json.dumps(receipt_obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _check("/Users/" not in json_text and "/home/" not in json_text, "Aborted write: local path leak in receipt")
    out_path.write_text(json_text, encoding="utf-8")
    r_sha = _sha256_file(out_path)
    sidecar_path = Path(str(out_path) + ".sha256")
    sidecar_path.write_text(f"{r_sha}  {out_path.name}\n", encoding="utf-8")

    v_rep = verify_and_evaluate_receipt(out_path)
    print(json.dumps({
        "receipt_rel_path": _rel_path(out_path),
        "receipt_sha256": r_sha,
        "pre_run_bundle_sha256": provenance["pre_run_bundle_sha256"],
        "elapsed_seconds": elapsed_sec,
        "mode": mode,
        "disjointness": disjointness,
        "universal_integrity_ok": v_rep["universal_integrity_ok"],
        "n_hypotheses_passed": v_rep["n_hypotheses_passed"],
        "n_hypotheses_total": v_rep["n_hypotheses_total"],
        "n_holm_passed": v_rep["n_holm_passed"],
        "n_holm_total": v_rep["n_holm_total"],
        "family1_summary": evaluation["family1_summary"],
        "family2_summary": evaluation["family2_summary"],
        "family3_summary": evaluation["family3_summary"],
        "hypotheses": evaluation["hypotheses"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
