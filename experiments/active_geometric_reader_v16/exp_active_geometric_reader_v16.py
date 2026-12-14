"""
Track A (`v16`) Prospective Benchmark — Active Geometric & Multi-Channel Living ZeroNN Reader
(`experiments/active_geometric_reader_v16/exp_active_geometric_reader_v16.py`).

Core Philosophy:
  "No AI, No Neural Networks — All Physics, Math & Geometry — Always a Living Lattice (dK/dt != 0)."

Design & Strict Disjointness from `v15`:
  - Uses brand-new seed bands (`860xxx` dry-run; `861xxx`, `862xxx`, `863xxx` confirmatory),
    programmatically verified 100% disjoint from every `v15` seed set.
  - Uses a brand-new 4-domain natural prose corpus (`geology`, `clockwork`, `weaving`, `cartography`),
    shared neutral `ledger` bridge passages, and strictly orthogonal unseen OOV `mycology` passages,
    programmatically verified 0 sentence overlap across all `v16` splits AND all `v15` corpora.
  - Minimal scientific receipt validator (schema, finiteness, split/seed disjointness, SHA-256
    provenance digests, exact summary & exact two-sided Wilcoxon / Holm-Bonferroni recomputation
    from raw per-world rows, plus normal + `-O` bit-exact replay parity).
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
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import resource
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zero_nn.active_geometric_reader import (
    ActiveGeometricVisitReader,
    ActiveReaderConfig,
    align_cloud_via_calibration_axes,
    build_history_address_prior,
    build_standard_probe_bank,
    invert_direct_anchor_single,
    rank_candidate_visits,
    read_active_geometric,
    read_coupling_channels,
    read_passive_cached_stream,
    read_passive_per_site,
    verify_anchor_recovery_lean_bound,
)
from zero_nn.living_perturbation_sensor import (
    LivingSensorConfig,
    LivingZeroNNPerturbationSensor,
    build_householder_reflection,
    solve_burg_anchors_pure_np,
)

SCRIPT_PATH = Path(__file__).resolve()
READER_MODULE_PATH = ROOT / "zero_nn" / "active_geometric_reader.py"
SENSOR_MODULE_PATH = ROOT / "zero_nn" / "living_perturbation_sensor.py"
TEST_MODULE_PATH = ROOT / "tests" / "test_active_geometric_reader.py"
PREREG_PATH = SCRIPT_PATH.parent / "PREREGISTRATION_ACTIVE_GEOMETRIC_READER_V16.md"
RECEIPTS_DIR = SCRIPT_PATH.parent / "receipts"

CORE_TRACKED_FILES: dict[str, Path] = {
    "reader_module": READER_MODULE_PATH,
    "sensor_module": SENSOR_MODULE_PATH,
    "test_module": TEST_MODULE_PATH,
    "preregistration": PREREG_PATH,
    "driver": SCRIPT_PATH,
}

# Disjoint seed bands (100% disjoint from all v15 seeds in {1000..2201, 73100..74315})
V15_RESERVED_SEEDS: frozenset[int] = frozenset(
    list(range(1000, 1006))
    + [2000, 2001, 2100, 2101, 2200, 2201]
    + list(range(73100, 73124))
    + list(range(74100, 74124))
    + list(range(74200, 74224))
    + list(range(74300, 74316))
)

DRY_FA_SEEDS: tuple[int, ...] = (860100, 860101)
DRY_FB_SEEDS: tuple[int, ...] = (860200, 860201)
DRY_FC_SEEDS: tuple[int, ...] = (860300, 860301)

CONF_FA_SEEDS: tuple[int, ...] = tuple(range(861000, 861020))  # 20 worlds x 4 visits = 80 trials
CONF_FB_SEEDS: tuple[int, ...] = tuple(range(862000, 862020))  # 20 worlds x 4 visits = 80 trials
CONF_FC_SEEDS: tuple[int, ...] = tuple(range(863000, 863016))  # 16 worlds

DOMAINS: tuple[str, ...] = ("geology", "clockwork", "weaving", "cartography")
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
# Brand-New Disjoint v16 Prose Corpus (0 overlap with v15 astronomy/botany/acoustics/maritime)
# ---------------------------------------------------------------------------

V16_TRAIN_PROSE_DOCS: dict[str, tuple[str, ...]] = {
    "geology": (
        "Layered basalt columns fracture along the volcanic caldera rim while hot magma cools into dark obsidian.",
        "Deep tectonic fault lines compress ancient limestone strata until marble veins crystallize inside the ridge.",
        "Glacial moraine gravel settles beside granite boulders while quartz seams gleam beneath weathered shale.",
        "Eroded sandstone canyons expose red ochre siltstone beds deposited along a dry alluvial basin.",
        "Seismic tremors ripple through limestone bedrock dolomite as mineral brine rises beside narrow quartz fissure vents.",
        "Metamorphic slate splits cleanly along folded strata foliation planes near the uplifted granite mountain batholith.",
        "Pumice ash blankets the caldera crater slope while sulfur crusts harden beside steaming geothermal springs.",
        "Conglomerate cobbles cement together inside the sandstone river gorge above dark basalt gabbro intrusions.",
        "Feldspar crystals weather into pale kaolin clay across the fractured granite plateau escarpment.",
        "Tectonic subduction drives dense oceanic basalt downward beneath thick continental granite.",
        "Calcite stalactites lengthen slowly inside the limestone cavern above clear subterranean pools.",
        "Basalt dikes cut vertically through tilted sandstone layers beside the eroded cinder cone.",
        "Gneiss bands swirl across the exposed cliff face where high pressure deformed ancient schist.",
        "Pyrite cubes sparkle inside hydrothermal quartz veins cutting across dark greywacke rock.",
        "Basalt columns, granite bedrock, quartz veins, and limestone strata map the eroded volcanic caldera ridge.",
        "Sandstone canyons, weathered shale, slate foliation, and tectonic fault lines expose ancient mineral beds.",
    ),
    "clockwork": (
        "A brass pendulum swings past the anchor escapement while the coiled mainspring drives the center gear.",
        "Jeweled pivot bearings reduce friction along the balance wheel arbor inside the pocket chronometer.",
        "Steel ratchet teeth engage the click pawl as the winding key tightens the barrel spring.",
        "Tiny hairspring coils regulate the escapement tick so the minute hand advances smoothly across the dial.",
        "Bronze chime hammers strike the tuned gong whenever the striking train releases the cam lever.",
        "Pinion leaves mesh with the crown wheel beneath the engraved cock plate of the regulator clock.",
        "A fusée chain equalizes spring torque across the conical drum inside the marine timepiece.",
        "Bimetallic balance rims compensate for thermal expansion so the chronometer keeps steady cadence.",
        "The fly governor slows the chime train while brass weights descend smoothly on braided cords.",
        "Milled bevel gears transfer motion from the arbor shaft to the recessed moonphase indicator.",
        "An enamel dial frames blued steel hands sweeping past crisp Roman numerals under domed crystal.",
        "Verge pallets rock rhythmically against the toothed escape wheel inside the tall lantern clock.",
        "Lubricated ruby bushings steady the fourth wheel pivot while the seconds subdial ticks evenly.",
        "A brass repeater rack counts the hour cam steps before releasing the resonant cathedral gong.",
        "Mainspring barrels drive the center gear and escapement wheel inside every brass regulator chronometer.",
        "Balance wheel hairsprings and jeweled pendulum pivots keep the striking chime train and dial accurate.",
    ),
    "weaving": (
        "A wooden shuttle glides between lifted warp threads while the weighted beater packs fresh linen weft.",
        "Tensioned heddle shafts raise alternating cotton yarns across the oak frame of the floor loom.",
        "Twisted wool roving winds evenly onto the birch spindle before plying into sturdy twill yarn.",
        "Indigo dyed skeins dry above the dye vat beside hanks of unbleached hemp and raw silk.",
        "Steel reed dents space the warp beam evenly so the herringbone selvedge stays flat and taut.",
        "Foot treadles cycle the four harness frames in sequence to form crisp diamond damask twill.",
        "A weighted warp temple holds the woven cloth width steady as the cloth beam turns slowly.",
        "Carded fleece drafts smoothly through the spinner flyer onto the maple bobbin spool.",
        "Brocade supplementary weft threads float over satin ground cloth in raised geometric motifs.",
        "Linen tow fibers comb straight on iron hackles before spinning into crisp tabby shirting.",
        "Tapestry bobbins interlock dyed worsted wool along vertical slits in the upright frame loom.",
        "Doubleweave layers exchange upper and lower warp sets cleanly along the folded selvedge edge.",
        "Braided tablet cards rotate quarter turns to lock dense patterned bands along the narrow belt.",
        "Madder root and weld baths tint soft merino yarn before warping the wide blanket beam.",
        "Floor loom harnesses lift linen warp yarn while the birch shuttle packs dyed wool weft tightly.",
        "Spindle bobbins feed dyed cotton and worsted yarn through the reed dents onto the woven cloth beam.",
    ),
    "cartography": (
        "Fine contour hachures trace the steep watershed divide across the copperplate topographic atlas sheet.",
        "A brass transit theodolite measures survey triangulation azimuths between distant stone datum cairns.",
        "Mercator graticule meridians intersect parallel contour latitude lines across the hand colored folio atlas.",
        "Isobar curves link equal barometric survey stations while compass wind barbs mark prevailing plateau drafts.",
        "Planetable survey sightings fix benchmark contour elevations onto linen vellum charts with crisp india ink.",
        "Bathymetric soundings sketch submerged shelf trenches along the stippled archipelago atlas chart.",
        "A vernier sextant sights solar altitude above the meridian horizon to chart true longitude bearings.",
        "Rhumb loxodromes radiate from ornate compass roses drawn beside the printed atlas scale bar legend.",
        "Photogrammetric stereo pairs resolve contour ridge profiles for the revised topographic quadrangle chart.",
        "Cadastral survey parcel boundaries follow dry creek meanders recorded in the municipal plat atlas.",
        "Albers conic chart projections preserve regional survey area across broad continental drainage basins.",
        "Surveyors stretch invar baseline chains between bronze datum cairns along the valley meridian.",
        "Shaded contour relief washes highlight northwest canyon walls behind fine serif atlas place labels.",
        "Magnetic compass declination arrows note annual meridian drift along the neatline chart border margin.",
        "Topographic atlas sheets pair contour relief lines with meridian graticule bearings and datum cairns.",
        "Surveyors draft compass rhumb charts, elevation soundings, and quadrangle plats with crisp india ink.",
    ),
    "ledger": (
        "Neutral archive marker notes a steady interval pause between recorded epoch entries.",
        "A quiet index token signals the routine cadence boundary across the ledger margin.",
        "Standard relay marker logs each balanced interval pulse along the calm transition line.",
        "Clear epoch tally records the steady pause cadence inside the neutral ledger book.",
        "Balanced index signal marks a uniform interval transition without favoring any section.",
        "Quiet ledger entries separate consecutive epoch records with an even marker cadence.",
    ),
}

V16_DRY_PROSE_PASSAGES: dict[str, tuple[str, ...]] = {
    "geology": (
        "Dark basalt columns rise beside fractured quartz veins along the quiet volcanic caldera ridge.",
        "Ancient limestone strata fold beneath eroded sandstone cliffs above the deep granite gorge.",
    ),
    "clockwork": (
        "A brass pendulum drives the anchor escapement while the coiled mainspring turns the center gear.",
        "Jeweled pivot bearings steady the balance wheel as bronze chime hammers strike the tuned gong.",
    ),
    "weaving": (
        "A wooden shuttle carries fresh linen weft across lifted warp threads on the oak floor loom.",
        "Four harness frames cycle via foot treadles to pack crisp twill yarn against the steel reed.",
    ),
    "cartography": (
        "Fine contour lines trace the steep watershed ridge across the copperplate topographic atlas sheet.",
        "Brass theodolite bearings connect stone survey cairns along the meridian graticule baseline.",
    ),
    "ledger": (
        "Quiet ledger marker notes a balanced interval pause along the calm epoch transition.",
        "Standard index signal logs a steady cadence record inside the neutral archive margin.",
    ),
}

V16_CONF_PROSE_PASSAGES: dict[str, tuple[str, ...]] = {
    "geology": (
        "Volcanic obsidian cools beside fractured basalt columns along the high caldera escarpment.",
        "Tectonic pressure folds pale limestone strata into shimmering marble veins above granite bedrock.",
        "Glacial cobbles rest inside the sandstone canyon where quartz fissures glint through dark shale.",
        "Geothermal springs coat the crater slope with yellow sulfur crusts beside grey pumice ash.",
        "Hydrothermal pyrite crystals glint inside narrow dolomite seams beneath the tilted ridge.",
        "Weathered feldspar turns to soft kaolin clay across the uplifted metamorphic slate basin.",
    ),
    "clockwork": (
        "Coiled mainspring tension turns the brass barrel wheel past the jeweled anchor escapement.",
        "Bimetallic balance rims steady the fine hairspring tick inside the engraved pocket chronometer.",
        "Steel ratchet teeth hold the winding arbor while bronze chime hammers await the hour cam.",
        "Braided cords lower heavy brass weights as the fly governor paces the resonant cathedral gong.",
        "Blued steel hands sweep past crisp enamel numerals driven by milled bevel pinion leaves.",
        "A conical fusée drum equalizes spring torque across the ruby pivoted regulator gear train.",
    ),
    "weaving": (
        "Tensioned cotton warp threads part cleanly as the birch shuttle shoots dyed linen weft across.",
        "Indigo merino skeins wind from the maple bobbin onto the wide beam of the oak loom.",
        "Weighted heddle shafts lift alternating twill harnesses while the beater packs tight herringbone cloth.",
        "Carded wool roving drafts smoothly through the flyer spindle into even worsted tapestry yarn.",
        "Steel reed dents guard the flat selvedge while brocade threads float across satin ground weave.",
        "Unbleached hemp warps hold taut beneath the wooden temple during crisp doubleweave tabby passes.",
    ),
    "cartography": (
        "Stippled bathymetric soundings outline deep shelf trenches across the hand colored folio chart.",
        "Surveyors stretch invar chains between bronze datum cairns to verify triangulation azimuth angles.",
        "Ornate compass roses emit straight rhumb lines across the Mercator meridian graticule grid.",
        "Vernier sextant sightings fix solar latitude while isobar curves track steady barometric drafts.",
        "Shaded relief washes clarify steep watershed ridges along the revised topographic quadrangle sheet.",
        "Cadastral survey plats trace creek meanders inside the neatline border with crisp india ink.",
    ),
    "ledger": (
        "Neutral marker logs a uniform interval pause along the quiet epoch ledger margin.",
        "Balanced index signal records an even cadence boundary across the calm archive line.",
        "Standard relay tally notes a steady transition pulse between sequential ledger entries.",
        "Quiet epoch token marks the routine interval pause inside the neutral record book.",
    ),
}

# Strictly unseen OOV domain (`mycology`): ZERO shared content words with train/dry/conf prose!
V16_UNSEEN_OOV_PROSE: tuple[str, ...] = (
    "Spore gills release velvety chanterelle hyphae over mossy mycelium mats.",
    "Morel caps sprout below damp conifer rhizomorphs amid ivory puffball rings.",
    "Truffle sclerotia perfume porous fungal mycelia among bracket polypore shelves.",
    "Oyster basidia sporulate silently over decaying alder mycelium trunks.",
)

DRY_PROSE_SCENARIOS: tuple[tuple[tuple[int, int, int, int], tuple[int, int, int, int], int, int, str], ...] = (
    ((0, 0, 0, 0), (1, 1, 1, 1), 0, 1, "interval"),
    ((1, 0, 1, 0), (0, 1, 0, 1), 1, 0, "marker"),
)

CONF_PROSE_SCENARIOS: tuple[tuple[tuple[int, int, int, int], tuple[int, int, int, int], int, int, str], ...] = (
    ((0, 0, 0, 0), (3, 3, 3, 3), 0, 1, "interval"),
    ((1, 1, 1, 1), (4, 4, 4, 4), 0, 2, "marker"),
    ((2, 2, 2, 2), (5, 5, 5, 5), 1, 2, "cadence"),
    ((0, 1, 2, 3), (3, 4, 5, 0), 1, 3, "ledger"),
    ((1, 2, 3, 4), (4, 5, 0, 1), 2, 3, "pause"),
    ((2, 3, 4, 5), (5, 0, 1, 2), 0, 3, "signal"),
    ((0, 2, 4, 1), (3, 5, 1, 4), 1, 0, "interval"),
    ((1, 3, 5, 2), (4, 0, 2, 5), 2, 0, "marker"),
    ((2, 4, 0, 3), (5, 1, 3, 0), 3, 1, "cadence"),
    ((3, 5, 1, 4), (0, 2, 4, 1), 3, 2, "ledger"),
    ((4, 0, 2, 5), (1, 3, 5, 2), 0, 2, "pause"),
    ((5, 1, 3, 0), (2, 4, 0, 3), 1, 3, "signal"),
    ((0, 3, 1, 4), (2, 5, 3, 0), 2, 1, "interval"),
    ((1, 4, 2, 5), (3, 0, 4, 1), 3, 0, "marker"),
    ((2, 5, 3, 0), (4, 1, 5, 2), 0, 1, "cadence"),
    ((3, 0, 4, 1), (5, 2, 0, 3), 1, 2, "ledger"),
    ((4, 1, 5, 2), (0, 3, 1, 4), 2, 3, "pause"),
    ((5, 2, 0, 3), (1, 4, 2, 5), 3, 1, "signal"),
    ((0, 4, 2, 1), (3, 1, 5, 4), 0, 3, "interval"),
    ((1, 5, 3, 2), (4, 2, 0, 5), 2, 0, "marker"),
)


# ---------------------------------------------------------------------------
# Helpers: Hashing, Disjointness, Exact Wilcoxon & Holm-Bonferroni
# ---------------------------------------------------------------------------


def _check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(msg)


def _sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rss_info() -> dict[str, Any]:
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        gb = float(raw) / float(1024 ** 3)
        unit = "bytes_darwin"
    else:
        gb = float(raw) / float(1024 ** 2)
        unit = "kib_linux"
    return {"peak_rss_raw": raw, "peak_rss_unit": unit, "peak_rss_gb": round(gb, 4)}


def _tokenize_content(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 3 and w not in _STOPWORDS]


def _all_sentences(mapping: Mapping[str, Sequence[str]]) -> set[str]:
    return {s.strip() for vals in mapping.values() for s in vals}


def _check_v15_and_split_disjointness() -> dict[str, Any]:
    """Verify 100% seed and sentence disjointness internally AND against v15."""
    all_v16_sets = {
        "dry_fa": set(DRY_FA_SEEDS),
        "dry_fb": set(DRY_FB_SEEDS),
        "dry_fc": set(DRY_FC_SEEDS),
        "conf_fa": set(CONF_FA_SEEDS),
        "conf_fb": set(CONF_FB_SEEDS),
        "conf_fc": set(CONF_FC_SEEDS),
    }
    seen_seeds: set[int] = set()
    for name, sset in all_v16_sets.items():
        _check(len(sset & V15_RESERVED_SEEDS) == 0, f"Seed overlap with v15 in {name}")
        _check(len(sset & seen_seeds) == 0, f"Internal seed overlap in {name}")
        seen_seeds |= sset

    s_train = _all_sentences(V16_TRAIN_PROSE_DOCS)
    s_dry = _all_sentences(V16_DRY_PROSE_PASSAGES)
    s_conf = _all_sentences(V16_CONF_PROSE_PASSAGES)
    s_oov = {s.strip() for s in V16_UNSEEN_OOV_PROSE}
    _check(len(s_train & s_dry) == 0, "train/dry prose overlap")
    _check(len(s_train & s_conf) == 0, "train/conf prose overlap")
    _check(len(s_dry & s_conf) == 0, "dry/conf prose overlap")
    _check(len((s_train | s_dry | s_conf) & s_oov) == 0, "OOV/seen sentence overlap")

    # Verify zero content-word overlap between unseen OOV prose and all seen prose splits
    seen_words = {w for s in (s_train | s_dry | s_conf) for w in _tokenize_content(s)}
    oov_words = {w for s in s_oov for w in _tokenize_content(s)}
    _check(len(seen_words & oov_words) == 0, f"OOV vocab leaked into seen splits: {seen_words & oov_words}")

    # Verify zero overlap with v15 prose sentences if v15 driver is present
    v15_driver = ROOT / "experiments" / "living_zeronn_perturbation" / "exp_living_zeronn_perturbation_sensor.py"
    v15_sentence_overlap = 0
    if v15_driver.exists():
        v15_txt = v15_driver.read_text(encoding="utf-8")
        for s in (s_train | s_dry | s_conf | s_oov):
            if s in v15_txt:
                v15_sentence_overlap += 1
        _check(v15_sentence_overlap == 0, f"Found {v15_sentence_overlap} v16 sentences inside v15 driver")

    return {
        "v16_seed_count": len(seen_seeds),
        "v15_seed_overlap": 0,
        "v15_sentence_overlap": v15_sentence_overlap,
        "internal_sentence_overlaps": 0,
        "oov_vocab_overlap": 0,
        "train_corpus_sha256": _sha256_bytes(json.dumps(V16_TRAIN_PROSE_DOCS, sort_keys=True).encode("utf-8")),
        "dry_corpus_sha256": _sha256_bytes(json.dumps(V16_DRY_PROSE_PASSAGES, sort_keys=True).encode("utf-8")),
        "conf_corpus_sha256": _sha256_bytes(json.dumps(V16_CONF_PROSE_PASSAGES, sort_keys=True).encode("utf-8")),
        "oov_corpus_sha256": _sha256_bytes(json.dumps(V16_UNSEEN_OOV_PROSE).encode("utf-8")),
    }


def build_v16_prose_manifold(dim: int = 12) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """
    Build deterministic pure-spectral lexical diffusion embeddings (`dim - 1` semantic axes +
    1 strictly orthogonal OOV axis at index `dim - 1`) strictly from `V16_TRAIN_PROSE_DOCS`.
    """
    _check(dim == 12, "Locked v16 prose manifold uses dim=12 (11 semantic + 1 OOV axis)")
    docs = [s for vals in V16_TRAIN_PROSE_DOCS.values() for s in vals]
    vocab = sorted({w for s in docs for w in _tokenize_content(s)})
    idx = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    co = np.zeros((V, V), dtype=np.float64)
    for s in docs:
        toks = _tokenize_content(s)
        for i, wi in enumerate(toks):
            ii = idx[wi]
            for j in range(max(0, i - 8), min(len(toks), i + 9)):
                if i == j:
                    continue
                jj = idx[toks[j]]
                co[ii, jj] += 1.0 + 0.5 / float(abs(i - j))
    co = 0.5 * (co + co.T)
    deg = np.sum(co, axis=1)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    sym = (co * inv_sqrt[:, None]) * inv_sqrt[None, :]
    evals, evecs = np.linalg.eigh(sym)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]

    sem_dim = dim - 1
    # Top `sem_dim` normalized diffusion eigenvectors (t=5), preserving all 4 domain components
    d_eff = min(sem_dim, int(np.sum(evals > 1e-6)))
    vals = np.maximum(evals[:d_eff], 1e-12) ** 5
    raw_emb = evecs[:, :d_eff] * vals[None, :]
    # Deterministic sign canonicalization per column
    for c in range(d_eff):
        k_max = int(np.argmax(np.abs(raw_emb[:, c])))
        if raw_emb[k_max, c] < 0.0:
            raw_emb[:, c] = -raw_emb[:, c]
    norms = np.linalg.norm(raw_emb, axis=1, keepdims=True)
    sem_unit = raw_emb / np.maximum(norms, 1e-12)
    full_emb = np.zeros((V, dim), dtype=np.float64)
    full_emb[:, :d_eff] = sem_unit
    word_vecs = {w: full_emb[i].copy() for i, w in enumerate(vocab)}

    # Check domain spectral separation & within-domain coherence on training vocab
    dom_stats: dict[str, Any] = {}
    for dom in DOMAINS:
        dtoks = sorted({w for p in V16_TRAIN_PROSE_DOCS[dom] for w in _tokenize_content(p)})
        M_d = np.stack([word_vecs[w] for w in dtoks])
        G_d = M_d @ M_d.T
        off = G_d[~np.eye(len(dtoks), dtype=bool)]
        dom_stats[dom] = {"n_words": len(dtoks), "within_cos_mean": round(float(np.mean(off)), 4)}
        _check(float(np.mean(off)) > 0.35, f"Domain '{dom}' diffusion coherence too low: {float(np.mean(off)):.4f}")

    # Strictly orthogonal OOV words along axis `dim - 1`
    oov_vocab = sorted({w for s in V16_UNSEEN_OOV_PROSE for w in _tokenize_content(s)})
    e_oov = np.zeros(dim, dtype=np.float64)
    e_oov[dim - 1] = 1.0
    oov_vecs = {w: e_oov.copy() for w in oov_vocab}

    # Verify all probe words are in train vocab
    for sc in DRY_PROSE_SCENARIOS + CONF_PROSE_SCENARIOS:
        _check(sc[4] in word_vecs, f"Probe word '{sc[4]}' missing from v16 train vocab")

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


def _make_birth_world(seed: int, *, N: int = 24, D: int = 12) -> tuple[np.ndarray, np.ndarray, float]:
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
    return birth_sensor.Z.copy(), birth_sensor.K.copy(), resid


def _exact_wilcoxon_signed_rank_two_sided(diffs: Sequence[float]) -> dict[str, Any]:
    """Exact two-sided Wilcoxon signed-rank test via dynamic programming (zero scipy, exact for n<=30)."""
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

    # Average ranks for ties in |x|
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

    # Scale ranks by 2 so all half-ranks become exact integers!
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


def _evaluate_4way_rankings(
    results_by_true_id: Mapping[str, Any],
    ref_selected: Mapping[str, str | None] | None = None,
    mgate_flags: Sequence[bool] | None = None,
    cgate_flags: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Compute standardized per-world metrics across the 4 test visits."""
    n = len(VISIT_IDS)
    n_correct = 0
    n_abstain = 0
    n_non_abs_correct = 0
    true_margins: list[float] = []
    sel_margins: list[float] = []
    steps_list: list[float] = []
    esc_list: list[float] = []
    agree = 0
    for vid in VISIT_IDS:
        r = results_by_true_id[vid]
        if r.abstained:
            n_abstain += 1
        else:
            if r.selected_visit_id == vid:
                n_correct += 1
                n_non_abs_correct += 1
        if ref_selected is not None and r.selected_visit_id == ref_selected[vid]:
            agree += 1
        sc_true = float(r.scores_by_visit_id[vid])
        rival_scores = [float(v) for k, v in r.scores_by_visit_id.items() if k != vid]
        true_margins.append(sc_true - max(rival_scores))
        sel_margins.append(float(r.margin_over_rival))
        steps_list.append(float(r.simulated_steps))
        esc_list.append(1.0 if r.escalated_to_active else 0.0)

    n_non_abs = n - n_abstain
    out: dict[str, Any] = {
        "accuracy": float(n_correct) / float(n),
        "hits": int(n_correct),
        "abstain_rate": float(n_abstain) / float(n),
        "conditional_accuracy": (float(n_non_abs_correct) / float(n_non_abs)) if n_non_abs > 0 else None,
        "mean_true_margin": float(np.mean(true_margins)),
        "mean_selected_rival_margin": float(np.mean(sel_margins)),
        "agreement_with_direct_Z": (float(agree) / float(n)) if ref_selected is not None else None,
        "mean_simulated_steps": float(np.mean(steps_list)),
        "escalation_rate": float(np.mean(esc_list)),
        "selected_visit_ids": {vid: results_by_true_id[vid].selected_visit_id for vid in VISIT_IDS},
    }
    if mgate_flags is not None:
        out["mgate_open_rate"] = float(np.mean([1.0 if b else 0.0 for b in mgate_flags]))
    if cgate_flags is not None:
        out["cgate_open_rate"] = float(np.mean([1.0 if b else 0.0 for b in cgate_flags]))
    return out


# ---------------------------------------------------------------------------
# Core World Evaluator (Shared by Family A Prose & Family B Matched-Unigram)
# ---------------------------------------------------------------------------


def _run_donor_world(
    *,
    seed: int,
    proto_seqs: list[list[np.ndarray]],
    test_seqs: list[list[np.ndarray]],
    proto_bridge: list[np.ndarray],
    test_bridge: list[np.ndarray],
    cue_vec: np.ndarray,
    steps_per_item: int,
    bridge_steps_per_item: int,
    noise_levels: tuple[float, ...],
    reader_cfg: ActiveReaderConfig,
) -> dict[str, Any]:
    """
    Run one complete 4-visit donor world comparing all Track A arms, matched-budget static controls,
    chiral-A vs sym-K organ channels, and null/site-swap controls across `noise_levels`.
    """
    Z_birth, K0, birth_resid = _make_birth_world(seed, N=24, D=12)
    probes = build_standard_probe_bank(12)
    reader = ActiveGeometricVisitReader(reader_cfg)

    # 1. Build living prototypes & tests (caching pre-onset passive last-4 bridge tokens strictly < t!)
    #    We also record mean living ||K||_F to construct a fair norm-matched static dK/dt=0 control!
    living_protos: list[LivingZeroNNPerturbationSensor] = []
    living_tests: list[LivingZeroNNPerturbationSensor] = []
    living_k_norms: list[float] = []

    for i in range(4):
        m = LivingZeroNNPerturbationSensor(Z_birth, K0, config=LivingSensorConfig())
        m.stream_sequence(proto_seqs[i], steps_per_item=steps_per_item, dt=0.1)
        m.stream_sequence(proto_bridge, steps_per_item=bridge_steps_per_item, dt=0.1)
        _check(float(np.linalg.norm(m.K - K0)) > 0.0 and float(np.linalg.norm(m.A)) > 0.0, "Living sensor did not evolve")
        living_k_norms.append(float(np.linalg.norm(m.K, ord="fro")))
        living_protos.append(m)

    for i in range(4):
        m = LivingZeroNNPerturbationSensor(Z_birth, K0, config=LivingSensorConfig())
        m.stream_sequence(test_seqs[i], steps_per_item=steps_per_item, dt=0.1)
        m.stream_sequence(test_bridge, steps_per_item=bridge_steps_per_item, dt=0.1)
        _check(float(np.linalg.norm(m.K - K0)) > 0.0 and float(np.linalg.norm(m.A)) > 0.0, "Living test sensor did not evolve")
        living_k_norms.append(float(np.linalg.norm(m.K, ord="fro")))
        living_tests.append(m)

    # Norm-matched static K control (dK/dt = 0, dA/dt = 0) with exact median living ||K||_F
    target_k_frob = float(np.median(living_k_norms))
    k0_frob = float(np.linalg.norm(K0, ord="fro"))
    K_static_matched = K0 * (target_k_frob / max(k0_frob, 1e-12))
    static_cfg = LivingSensorConfig(living_k=False, living_a=False)

    static_protos: list[LivingZeroNNPerturbationSensor] = []
    static_tests: list[LivingZeroNNPerturbationSensor] = []
    for i in range(4):
        ms = LivingZeroNNPerturbationSensor(Z_birth, K_static_matched, config=static_cfg)
        ms.stream_sequence(proto_seqs[i], steps_per_item=steps_per_item, dt=0.1)
        ms.stream_sequence(proto_bridge, steps_per_item=bridge_steps_per_item, dt=0.1)
        _check(float(np.linalg.norm(ms.K - K_static_matched)) == 0.0, "Static control mutated K")
        static_protos.append(ms)
    for i in range(4):
        ms = LivingZeroNNPerturbationSensor(Z_birth, K_static_matched, config=static_cfg)
        ms.stream_sequence(test_seqs[i], steps_per_item=steps_per_item, dt=0.1)
        ms.stream_sequence(test_bridge, steps_per_item=bridge_steps_per_item, dt=0.1)
        _check(float(np.linalg.norm(ms.K - K_static_matched)) == 0.0, "Static test control mutated K")
        static_tests.append(ms)

    # Pre-onset cached passive stream reads (clean + per noise level) strictly prior to cue arrival!
    # Also build matched physical-history token-order permutation nulls (same unigram multiset, destroyed order!)
    proto_pre_bridge: list[LivingZeroNNPerturbationSensor] = []
    test_pre_bridge: list[LivingZeroNNPerturbationSensor] = []
    perm_test_pre_bridge: list[LivingZeroNNPerturbationSensor] = []
    perm_living_tests: list[LivingZeroNNPerturbationSensor] = []
    rng_shuf = np.random.default_rng(seed * 100 + 707)
    for i in range(4):
        mp = LivingZeroNNPerturbationSensor(Z_birth, K0, config=LivingSensorConfig())
        mp.stream_sequence(proto_seqs[i], steps_per_item=steps_per_item, dt=0.1)
        proto_pre_bridge.append(mp)
        mt = LivingZeroNNPerturbationSensor(Z_birth, K0, config=LivingSensorConfig())
        mt.stream_sequence(test_seqs[i], steps_per_item=steps_per_item, dt=0.1)
        test_pre_bridge.append(mt)
        # Shuffled-token physical history control (exact same token multiset & length, destroyed temporal order!)
        shuf_idx = rng_shuf.permutation(len(test_seqs[i]))
        shuf_seq = [test_seqs[i][int(k)] for k in shuf_idx]
        m_sh = LivingZeroNNPerturbationSensor(Z_birth, K0, config=LivingSensorConfig())
        m_sh.stream_sequence(shuf_seq, steps_per_item=steps_per_item, dt=0.1)
        perm_test_pre_bridge.append(m_sh.clone())
        m_sh.stream_sequence(test_bridge, steps_per_item=bridge_steps_per_item, dt=0.1)
        perm_living_tests.append(m_sh)

    # Noise-invariant full-state & internal organ channel baselines
    direct_Z_protos = {VISIT_IDS[i]: living_protos[i].Z.copy() for i in range(4)}
    direct_Z_res = {
        VISIT_IDS[i]: rank_candidate_visits(
            living_tests[i].Z.copy(),
            direct_Z_protos,
            decision_margin_floor=reader_cfg.decision_margin_floor,
            simulated_steps=0,
            causal_regime="pre_onset_causal",
            is_pre_onset_causal=True,
            observability_tier="full_state_upper_bound",
        )
        for i in range(4)
    }
    direct_Z_sel = {vid: direct_Z_res[vid].selected_visit_id for vid in VISIT_IDS}

    birth_protos = {VISIT_IDS[i]: Z_birth.copy() for i in range(4)}
    birth_res = {
        VISIT_IDS[i]: rank_candidate_visits(
            Z_birth.copy(),
            birth_protos,
            decision_margin_floor=reader_cfg.decision_margin_floor,
            simulated_steps=0,
            observability_tier="null_control",
        )
        for i in range(4)
    }

    ch_protos = [read_coupling_channels(m) for m in living_protos]
    ch_tests = [read_coupling_channels(m) for m in living_tests]
    chiral_A_res = {
        VISIT_IDS[i]: rank_candidate_visits(
            ch_tests[i].chiral_A_field,
            {VISIT_IDS[j]: ch_protos[j].chiral_A_field for j in range(4)},
            decision_margin_floor=reader_cfg.decision_margin_floor,
            simulated_steps=0,
            observability_tier="internal_coupling_channel",
        )
        for i in range(4)
    }
    sym_K_res = {
        VISIT_IDS[i]: rank_candidate_visits(
            ch_tests[i].sym_K_field,
            {VISIT_IDS[j]: ch_protos[j].sym_K_field for j in range(4)},
            decision_margin_floor=reader_cfg.decision_margin_floor,
            simulated_steps=0,
            observability_tier="internal_coupling_channel",
        )
        for i in range(4)
    }

    # Evaluate across each noise level
    per_sigma: dict[str, dict[str, Any]] = {}
    for s_idx, sigma in enumerate(noise_levels):
        s_key = f"{sigma:g}"
        rng = np.random.default_rng(seed * 100 + 17 + s_idx * 31)

        # Active geometric methods (canonical precommitted fixed bank, probes=None => is_pre_onset_causal=True!)
        act_h01_p = [read_active_geometric(m, method="single_res_h01", config=reader_cfg, measurement_noise_std=sigma, noise_rng=rng) for m in living_protos]
        act_h01_t = [read_active_geometric(m, method="single_res_h01", config=reader_cfg, measurement_noise_std=sigma, noise_rng=rng) for m in living_tests]
        act_h01_perm = [read_active_geometric(m, method="single_res_h01", config=reader_cfg, measurement_noise_std=sigma, noise_rng=rng) for m in perm_living_tests]

        act_rep2_p = [read_active_geometric(m, method="single_res_rep2", config=reader_cfg, measurement_noise_std=sigma, noise_rng=rng) for m in living_protos]
        act_rep2_t = [read_active_geometric(m, method="single_res_rep2", config=reader_cfg, measurement_noise_std=sigma, noise_rng=rng) for m in living_tests]

        act_ext_p = [read_active_geometric(m, method="two_step_extrap", config=reader_cfg, measurement_noise_std=sigma, noise_rng=rng) for m in living_protos]
        act_ext_t = [read_active_geometric(m, method="two_step_extrap", config=reader_cfg, measurement_noise_std=sigma, noise_rng=rng) for m in living_tests]

        # Pre-onset cached passive stream (last 4 bridge tokens strictly < t)
        k_cache = min(4, len(proto_bridge), len(test_bridge))
        pas_c_p = [
            read_passive_cached_stream(
                proto_pre_bridge[i].clone(),
                proto_bridge,
                steps_per_item=bridge_steps_per_item,
                dt=0.1,
                cache_last_k=k_cache,
                config=reader_cfg,
                measurement_noise_std=sigma,
                noise_rng=rng,
            )[1]
            for i in range(4)
        ]
        pas_c_t = [
            read_passive_cached_stream(
                test_pre_bridge[i].clone(),
                test_bridge,
                steps_per_item=bridge_steps_per_item,
                dt=0.1,
                cache_last_k=k_cache,
                config=reader_cfg,
                measurement_noise_std=sigma,
                noise_rng=rng,
            )[1]
            for i in range(4)
        ]
        pas_c_perm = [
            read_passive_cached_stream(
                perm_test_pre_bridge[i].clone(),
                test_bridge,
                steps_per_item=bridge_steps_per_item,
                dt=0.1,
                cache_last_k=k_cache,
                config=reader_cfg,
                measurement_noise_std=sigma,
                noise_rng=rng,
            )[1]
            for i in range(4)
        ]

        # Cue-conditioned per-site passive (direct + lateral BEFORE pooling, 26 steps) & v15 pooled lateral (160 steps)
        cue_ps_p = [read_passive_per_site(m, cue_vec, config=reader_cfg, is_pre_onset_cached=False, measurement_noise_std=sigma, noise_rng=rng) for m in living_protos]
        cue_ps_t = [read_passive_per_site(m, cue_vec, config=reader_cfg, is_pre_onset_cached=False, measurement_noise_std=sigma, noise_rng=rng) for m in living_tests]

        v15_p = [m.probe_perturbation(cue_vec, dt=0.1, n_steps=80, readout_mode="module92", measurement_noise_std=sigma, noise_rng=rng) for m in living_protos]
        v15_t = [m.probe_perturbation(cue_vec, dt=0.1, n_steps=80, readout_mode="module92", measurement_noise_std=sigma, noise_rng=rng) for m in living_tests]

        # Matched-budget static dK/dt = 0 controls
        st_act_p = [read_active_geometric(m, method="single_res_h01", config=reader_cfg, measurement_noise_std=sigma, noise_rng=rng) for m in static_protos]
        st_act_t = [read_active_geometric(m, method="single_res_h01", config=reader_cfg, measurement_noise_std=sigma, noise_rng=rng) for m in static_tests]
        st_ps_p = [read_passive_per_site(m, cue_vec, config=reader_cfg, is_pre_onset_cached=False, measurement_noise_std=sigma, noise_rng=rng) for m in static_protos]
        st_ps_t = [read_passive_per_site(m, cue_vec, config=reader_cfg, is_pre_onset_cached=False, measurement_noise_std=sigma, noise_rng=rng) for m in static_tests]
        st_v15_p = [m.probe_perturbation(cue_vec, dt=0.1, n_steps=80, readout_mode="module92", measurement_noise_std=sigma, noise_rng=rng) for m in static_protos]
        st_v15_t = [m.probe_perturbation(cue_vec, dt=0.1, n_steps=80, readout_mode="module92", measurement_noise_std=sigma, noise_rng=rng) for m in static_tests]

        # Helper for cloud ranking
        def _rank_active(p_list: list[Any], t_list: list[Any], *, roll_sites: int = 0, perm_labels: bool = False) -> dict[str, Any]:
            if perm_labels:
                # Deterministic cyclic label derangement diagnostic (0 fixed points; NOT chance null)
                p_clouds = {VISIT_IDS[(j + 1) % 4]: p_list[j].inversion.Z_hat for j in range(4)}
                p_masks = {VISIT_IDS[(j + 1) % 4]: p_list[j].inversion.valid_site_mask for j in range(4)}
            else:
                p_clouds = {VISIT_IDS[j]: p_list[j].inversion.Z_hat for j in range(4)}
                p_masks = {VISIT_IDS[j]: p_list[j].inversion.valid_site_mask for j in range(4)}
            out_r = {}
            for i in range(4):
                z_q = np.roll(t_list[i].inversion.Z_hat, roll_sites, axis=0) if roll_sites else t_list[i].inversion.Z_hat
                m_q = np.roll(t_list[i].inversion.valid_site_mask, roll_sites) if roll_sites else t_list[i].inversion.valid_site_mask
                out_r[VISIT_IDS[i]] = rank_candidate_visits(
                    z_q,
                    p_clouds,
                    query_mask=m_q,
                    prototype_masks=p_masks,
                    query_abstained=t_list[i].inversion.abstained,
                    query_abstain_reason=t_list[i].inversion.abstain_reason,
                    decision_margin_floor=reader_cfg.decision_margin_floor,
                    simulated_steps=t_list[i].simulated_steps,
                    escalated_to_active=(t_list[i].method.startswith("single_res") or t_list[i].method.startswith("two_step")),
                    causal_regime=t_list[i].causal_regime,
                    is_pre_onset_causal=t_list[i].is_pre_onset_causal,
                    observability_tier=t_list[i].observability_tier,
                )
            return out_r

        r_h01 = _rank_active(act_h01_p, act_h01_t)
        r_rep2 = _rank_active(act_rep2_p, act_rep2_t)
        r_ext = _rank_active(act_ext_p, act_ext_t)
        r_pas_cached = _rank_active(pas_c_p, pas_c_t)
        r_st_act = _rank_active(st_act_p, st_act_t)
        r_swap = _rank_active(act_h01_p, act_h01_t, roll_sites=1)
        r_derang = _rank_active(act_h01_p, act_h01_t, perm_labels=True)
        # True matched physical-history permutation controls (exact same token multiset, shuffled order!)
        r_perm_active = _rank_active(act_h01_p, act_h01_perm)

        # Hybrid pre-onset gated: passive shortlist against active prototype library, escalating to active_single_res_h01 ONLY when ambiguous!
        h01_p_clouds = {VISIT_IDS[j]: act_h01_p[j].inversion.Z_hat for j in range(4)}
        h01_p_masks = {VISIT_IDS[j]: act_h01_p[j].inversion.valid_site_mask for j in range(4)}
        r_hybrid = {
            VISIT_IDS[i]: reader.select_visit_hybrid(
                living_tests[i],
                pas_c_t[i],
                h01_p_clouds,
                prototype_masks=h01_p_masks,
                precomputed_active=act_h01_t[i],
            )
            for i in range(4)
        }
        r_perm_hybrid = {
            VISIT_IDS[i]: reader.select_visit_hybrid(
                perm_living_tests[i],
                pas_c_perm[i],
                h01_p_clouds,
                prototype_masks=h01_p_masks,
                precomputed_active=act_h01_perm[i],
            )
            for i in range(4)
        }

        # Cue-conditioned 1-step direct displacement (2 steps)
        r_cue_1step = {
            VISIT_IDS[i]: rank_candidate_visits(
                cue_ps_t[i].direct_displacement,
                {VISIT_IDS[j]: cue_ps_p[j].direct_displacement for j in range(4)},
                query_abstained=cue_ps_t[i].abstained,
                query_abstain_reason=cue_ps_t[i].abstain_reason,
                decision_margin_floor=reader_cfg.decision_margin_floor,
                simulated_steps=2,
                causal_regime="cue_conditioned_post_onset",
                is_pre_onset_causal=False,
                observability_tier="external_displacement_only",
            )
            for i in range(4)
        }

        # Cue-conditioned per-site direct + lateral BEFORE pooling (26 steps)
        r_cue_dual = {
            VISIT_IDS[i]: rank_candidate_visits(
                cue_ps_t[i].direct_plus_lateral_sites,
                {VISIT_IDS[j]: cue_ps_p[j].direct_plus_lateral_sites for j in range(4)},
                query_abstained=cue_ps_t[i].abstained,
                query_abstain_reason=cue_ps_t[i].abstain_reason,
                decision_margin_floor=reader_cfg.decision_margin_floor,
                simulated_steps=cue_ps_t[i].simulated_steps,
                causal_regime="cue_conditioned_post_onset",
                is_pre_onset_causal=False,
                observability_tier=cue_ps_t[i].observability_tier,
            )
            for i in range(4)
        }

        # Per-site lateral ONLY (before pooling) vs static dK/dt=0 lateral ONLY (isolating living lateral memory!)
        r_living_lat_only = {
            VISIT_IDS[i]: rank_candidate_visits(
                cue_ps_t[i].lateral_site_integral,
                {VISIT_IDS[j]: cue_ps_p[j].lateral_site_integral for j in range(4)},
                query_abstained=cue_ps_t[i].abstained,
                query_abstain_reason=cue_ps_t[i].abstain_reason,
                decision_margin_floor=reader_cfg.decision_margin_floor,
                simulated_steps=cue_ps_t[i].simulated_steps,
                causal_regime="cue_conditioned_post_onset",
                is_pre_onset_causal=False,
                observability_tier=cue_ps_t[i].observability_tier,
            )
            for i in range(4)
        }
        r_st_dual = {
            VISIT_IDS[i]: rank_candidate_visits(
                st_ps_t[i].direct_plus_lateral_sites,
                {VISIT_IDS[j]: st_ps_p[j].direct_plus_lateral_sites for j in range(4)},
                query_abstained=st_ps_t[i].abstained,
                query_abstain_reason=st_ps_t[i].abstain_reason,
                decision_margin_floor=reader_cfg.decision_margin_floor,
                simulated_steps=st_ps_t[i].simulated_steps,
                causal_regime="cue_conditioned_post_onset",
                is_pre_onset_causal=False,
                observability_tier=st_ps_t[i].observability_tier,
            )
            for i in range(4)
        }
        r_st_lat_only = {
            VISIT_IDS[i]: rank_candidate_visits(
                st_ps_t[i].lateral_site_integral,
                {VISIT_IDS[j]: st_ps_p[j].lateral_site_integral for j in range(4)},
                query_abstained=st_ps_t[i].abstained,
                query_abstain_reason=st_ps_t[i].abstain_reason,
                decision_margin_floor=reader_cfg.decision_margin_floor,
                simulated_steps=st_ps_t[i].simulated_steps,
                causal_regime="cue_conditioned_post_onset",
                is_pre_onset_causal=False,
                observability_tier=st_ps_t[i].observability_tier,
            )
            for i in range(4)
        }

        # Original v15 80-tick pooled lateral bivector (ungated diagnostic) + explicit Mgate-gated decision arms!
        r_v15 = {
            VISIT_IDS[i]: rank_candidate_visits(
                v15_t[i].bivector_integral,
                {VISIT_IDS[j]: v15_p[j].bivector_integral for j in range(4)},
                query_abstained=(not v15_t[i].onset_raw_token.valid),
                query_abstain_reason=v15_t[i].onset_raw_token.abstain_reason,
                decision_margin_floor=reader_cfg.decision_margin_floor,
                simulated_steps=160,
                causal_regime="cue_conditioned_post_onset",
                is_pre_onset_causal=False,
                observability_tier="external_endpoints_with_organ_mgate",
            )
            for i in range(4)
        }
        r_v15_mgated = {
            VISIT_IDS[i]: rank_candidate_visits(
                v15_t[i].bivector_integral,
                {VISIT_IDS[j]: v15_p[j].bivector_integral for j in range(4)},
                query_abstained=(not v15_t[i].onset_raw_token.valid) or (not v15_t[i].matrix_gate_open),
                query_abstain_reason=(
                    v15_t[i].onset_raw_token.abstain_reason if not v15_t[i].onset_raw_token.valid else "MGATE_CLOSED"
                ),
                decision_margin_floor=reader_cfg.decision_margin_floor,
                simulated_steps=160,
                causal_regime="cue_conditioned_post_onset",
                is_pre_onset_causal=False,
                observability_tier="external_endpoints_with_organ_mgate",
            )
            for i in range(4)
        }
        r_st_v15 = {
            VISIT_IDS[i]: rank_candidate_visits(
                st_v15_t[i].bivector_integral,
                {VISIT_IDS[j]: st_v15_p[j].bivector_integral for j in range(4)},
                query_abstained=(not st_v15_t[i].onset_raw_token.valid),
                query_abstain_reason=st_v15_t[i].onset_raw_token.abstain_reason,
                decision_margin_floor=reader_cfg.decision_margin_floor,
                simulated_steps=160,
                causal_regime="cue_conditioned_post_onset",
                is_pre_onset_causal=False,
                observability_tier="external_endpoints_with_organ_mgate",
            )
            for i in range(4)
        }
        r_st_v15_mgated = {
            VISIT_IDS[i]: rank_candidate_visits(
                st_v15_t[i].bivector_integral,
                {VISIT_IDS[j]: st_v15_p[j].bivector_integral for j in range(4)},
                query_abstained=(not st_v15_t[i].onset_raw_token.valid) or (not st_v15_t[i].matrix_gate_open),
                query_abstain_reason=(
                    st_v15_t[i].onset_raw_token.abstain_reason if not st_v15_t[i].onset_raw_token.valid else "MGATE_CLOSED"
                ),
                decision_margin_floor=reader_cfg.decision_margin_floor,
                simulated_steps=160,
                causal_regime="cue_conditioned_post_onset",
                is_pre_onset_causal=False,
                observability_tier="external_endpoints_with_organ_mgate",
            )
            for i in range(4)
        }

        arms_out = {
            "direct_Z_upper_bound": _evaluate_4way_rankings(direct_Z_res, direct_Z_sel),
            "active_single_res_h01": _evaluate_4way_rankings(r_h01, direct_Z_sel),
            "active_single_res_rep2": _evaluate_4way_rankings(r_rep2, direct_Z_sel),
            "active_two_step_extrap": _evaluate_4way_rankings(r_ext, direct_Z_sel),
            "passive_pre_onset_4tok": _evaluate_4way_rankings(r_pas_cached, direct_Z_sel),
            "hybrid_pre_onset_gated": _evaluate_4way_rankings(r_hybrid, direct_Z_sel),
            "passive_cue_direct_1step": _evaluate_4way_rankings(r_cue_1step, direct_Z_sel),
            "passive_cue_per_site_direct_lat": _evaluate_4way_rankings(
                r_cue_dual,
                direct_Z_sel,
                mgate_flags=[x.matrix_gate_open for x in cue_ps_t],
                cgate_flags=[x.cue_response_gate_open for x in cue_ps_t],
            ),
            "living_per_site_lateral_only": _evaluate_4way_rankings(
                r_living_lat_only,
                direct_Z_sel,
                mgate_flags=[x.matrix_gate_open for x in cue_ps_t],
                cgate_flags=[x.cue_response_gate_open for x in cue_ps_t],
            ),
            "v15_pooled_lateral": _evaluate_4way_rankings(
                r_v15,
                direct_Z_sel,
                mgate_flags=[x.matrix_gate_open for x in v15_t],
                cgate_flags=[x.cue_response_gate_open for x in v15_t],
            ),
            "v15_pooled_lateral_mgate_gated": _evaluate_4way_rankings(
                r_v15_mgated,
                direct_Z_sel,
                mgate_flags=[x.matrix_gate_open for x in v15_t],
                cgate_flags=[x.cue_response_gate_open for x in v15_t],
            ),
            "chiral_A_channel_living": _evaluate_4way_rankings(chiral_A_res, direct_Z_sel),
            "sym_K_channel_living": _evaluate_4way_rankings(sym_K_res, direct_Z_sel),
            "static_dK0_active_h01": _evaluate_4way_rankings(r_st_act, direct_Z_sel),
            "static_dK0_passive_direct_lat": _evaluate_4way_rankings(
                r_st_dual,
                direct_Z_sel,
                mgate_flags=[x.matrix_gate_open for x in st_ps_t],
                cgate_flags=[x.cue_response_gate_open for x in st_ps_t],
            ),
            "static_dK0_lateral_only": _evaluate_4way_rankings(
                r_st_lat_only,
                direct_Z_sel,
                mgate_flags=[x.matrix_gate_open for x in st_ps_t],
                cgate_flags=[x.cue_response_gate_open for x in st_ps_t],
            ),
            "static_dK0_v15_pooled": _evaluate_4way_rankings(
                r_st_v15,
                direct_Z_sel,
                mgate_flags=[x.matrix_gate_open for x in st_v15_t],
                cgate_flags=[x.cue_response_gate_open for x in st_v15_t],
            ),
            "static_dK0_v15_mgate_gated": _evaluate_4way_rankings(
                r_st_v15_mgated,
                direct_Z_sel,
                mgate_flags=[x.matrix_gate_open for x in st_v15_t],
                cgate_flags=[x.cue_response_gate_open for x in st_v15_t],
            ),
            "birth_only_null": _evaluate_4way_rankings(birth_res, direct_Z_sel),
            "permuted_history_active_null": _evaluate_4way_rankings(r_perm_active, direct_Z_sel),
            "permuted_history_hybrid_null": _evaluate_4way_rankings(r_perm_hybrid, direct_Z_sel),
            "label_derangement_null": _evaluate_4way_rankings(r_derang, direct_Z_sel),
            "site_id_swapped_active": _evaluate_4way_rankings(r_swap, direct_Z_sel),
        }

        # Clean active recovery L2 error diagnostic
        max_l2_h01 = float(max(np.linalg.norm(act_h01_t[i].inversion.Z_hat - living_tests[i].Z, axis=1).max() for i in range(4)))
        max_l2_ext = float(max(np.linalg.norm(act_ext_t[i].inversion.Z_hat - living_tests[i].Z, axis=1).max() for i in range(4)))
        per_sigma[s_key] = {
            "arms": arms_out,
            "diagnostics": {
                "max_anchor_l2_err_single_res_h01": max_l2_h01,
                "max_anchor_l2_err_two_step_extrap": max_l2_ext,
                "mean_valid_site_frac_passive_4tok": float(np.mean([x.inversion.valid_site_fraction for x in pas_c_t])),
                "mean_valid_site_frac_active_h01": float(np.mean([x.inversion.valid_site_fraction for x in act_h01_t])),
                "mean_chiral_fraction": float(np.mean([x.chiral_fraction for x in ch_tests])),
            },
        }

    return {
        "seed": int(seed),
        "birth_endogenous_resid": float(birth_resid),
        "static_matched_k_frob": float(target_k_frob),
        "by_sigma": per_sigma,
    }


def _summarize_family_by_sigma(per_world: list[dict[str, Any]], noise_levels: tuple[float, ...]) -> dict[str, dict[str, dict[str, Any]]]:
    summary: dict[str, dict[str, dict[str, Any]]] = {}
    for sigma in noise_levels:
        s_key = f"{sigma:g}"
        arm_names = sorted(per_world[0]["by_sigma"][s_key]["arms"].keys())
        s_arms: dict[str, dict[str, Any]] = {}
        for arm in arm_names:
            rows = [w["by_sigma"][s_key]["arms"][arm] for w in per_world]
            cond_vals = [r["conditional_accuracy"] for r in rows if r["conditional_accuracy"] is not None]
            agree_vals = [r["agreement_with_direct_Z"] for r in rows if r["agreement_with_direct_Z"] is not None]
            rec: dict[str, Any] = {
                "mean_accuracy": float(np.mean([r["accuracy"] for r in rows])),
                "total_hits": int(sum(r["hits"] for r in rows)),
                "total_trials": int(4 * len(rows)),
                "mean_abstain_rate": float(np.mean([r["abstain_rate"] for r in rows])),
                "mean_conditional_accuracy": float(np.mean(cond_vals)) if cond_vals else None,
                "mean_true_margin": float(np.mean([r["mean_true_margin"] for r in rows])),
                "mean_selected_rival_margin": float(np.mean([r["mean_selected_rival_margin"] for r in rows])),
                "mean_agreement_with_direct_Z": float(np.mean(agree_vals)) if agree_vals else None,
                "mean_simulated_steps": float(np.mean([r["mean_simulated_steps"] for r in rows])),
                "mean_escalation_rate": float(np.mean([r["escalation_rate"] for r in rows])),
            }
            if "mgate_open_rate" in rows[0]:
                rec["mean_mgate_open_rate"] = float(np.mean([r["mgate_open_rate"] for r in rows]))
            if "cgate_open_rate" in rows[0]:
                rec["mean_cgate_open_rate"] = float(np.mean([r["cgate_open_rate"] for r in rows]))
            s_arms[arm] = rec
        summary[s_key] = s_arms
    return summary


# ---------------------------------------------------------------------------
# Family A: Unseen Brand-New Natural Prose Active vs Passive vs Hybrid
# ---------------------------------------------------------------------------


def run_family_a_prose(
    *,
    seeds: Sequence[int],
    scenarios: Sequence[tuple[tuple[int, int, int, int], tuple[int, int, int, int], int, int, str]],
    passages: Mapping[str, Sequence[str]],
    word_vecs: Mapping[str, np.ndarray],
    reader_cfg: ActiveReaderConfig,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    noise_levels = (0.0, 1e-5, 1e-3)

    def _tokens(domain: str, idx: int) -> list[np.ndarray]:
        return [word_vecs[w] for w in _tokenize_content(passages[domain][idx]) if w in word_vecs]

    per_world: list[dict[str, Any]] = []
    for seed, sc in zip(seeds, scenarios, strict=True):
        first, second, b1, b2, probe_w = sc
        p_blocks = [_tokens(dom, j) for dom, j in zip(DOMAINS, first, strict=True)]
        t_blocks = [_tokens(dom, j) for dom, j in zip(DOMAINS, second, strict=True)]
        proto_seqs = [[tok for d_idx in order for tok in p_blocks[d_idx]] for order in ORDERS]
        test_seqs = [[tok for d_idx in order for tok in t_blocks[d_idx]] for order in ORDERS]
        row = _run_donor_world(
            seed=int(seed),
            proto_seqs=proto_seqs,
            test_seqs=test_seqs,
            proto_bridge=_tokens("ledger", b1),
            test_bridge=_tokens("ledger", b2),
            cue_vec=word_vecs[probe_w],
            steps_per_item=1,
            bridge_steps_per_item=2,
            noise_levels=noise_levels,
            reader_cfg=reader_cfg,
        )
        row["probe_word"] = probe_w
        per_world.append(row)

    summary = _summarize_family_by_sigma(per_world, noise_levels)

    # Pre-registered paired contrasts (Family A Holm family)
    def _diffs(s_key: str, arm_a: str, arm_b: str, field: str) -> list[float]:
        return [
            float(w["by_sigma"][s_key]["arms"][arm_a][field]) - float(w["by_sigma"][s_key]["arms"][arm_b][field])
            for w in per_world
        ]

    raw_contrasts = {
        "clean_active_h01_vs_v15_pooled_acc": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "active_single_res_h01", "v15_pooled_lateral", "accuracy")),
        "clean_active_h01_vs_v15_pooled_margin": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "active_single_res_h01", "v15_pooled_lateral", "mean_true_margin")),
        "clean_active_h01_vs_permuted_acc": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "active_single_res_h01", "permuted_history_active_null", "accuracy")),
        "clean_active_h01_vs_site_swap_acc": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "active_single_res_h01", "site_id_swapped_active", "accuracy")),
        "clean_per_site_dual_vs_v15_pooled_acc": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "passive_cue_per_site_direct_lat", "v15_pooled_lateral", "accuracy")),
        "clean_hybrid_vs_permuted_acc": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "hybrid_pre_onset_gated", "permuted_history_hybrid_null", "accuracy")),
        "noisy1e3_single_h01_vs_twostep_acc": _exact_wilcoxon_signed_rank_two_sided(_diffs("0.001", "active_single_res_h01", "active_two_step_extrap", "accuracy")),
        "noisy1e3_single_h01_vs_twostep_margin": _exact_wilcoxon_signed_rank_two_sided(_diffs("0.001", "active_single_res_h01", "active_two_step_extrap", "mean_true_margin")),
        "noisy1e3_rep2_vs_twostep_acc": _exact_wilcoxon_signed_rank_two_sided(_diffs("0.001", "active_single_res_rep2", "active_two_step_extrap", "accuracy")),
        "noisy1e3_rep2_vs_twostep_margin": _exact_wilcoxon_signed_rank_two_sided(_diffs("0.001", "active_single_res_rep2", "active_two_step_extrap", "mean_true_margin")),
    }
    holm = _apply_holm_bonferroni(raw_contrasts, alpha=0.01)

    exploratory = {
        "clean_chiral_A_vs_sym_K_acc": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "chiral_A_channel_living", "sym_K_channel_living", "accuracy")),
        "clean_chiral_A_vs_v15_pooled_acc": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "chiral_A_channel_living", "v15_pooled_lateral", "accuracy")),
        "clean_living_active_vs_static_dK0_active_margin": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "active_single_res_h01", "static_dK0_active_h01", "mean_true_margin")),
        "clean_living_lat_vs_static_dK0_lat_margin": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "living_per_site_lateral_only", "static_dK0_lateral_only", "mean_true_margin")),
    }

    return {
        "n_worlds": len(per_world),
        "noise_levels": list(noise_levels),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "summary_by_sigma": summary,
        "paired_contrasts_holm": holm,
        "exploratory_contrasts": exploratory,
        "per_world": per_world,
    }


# ---------------------------------------------------------------------------
# Family B: Matched-Unigram Order + Extended Shared Bridge (Living vs Static)
# ---------------------------------------------------------------------------


def run_family_b_matched_unigram(
    *,
    seeds: Sequence[int],
    reader_cfg: ActiveReaderConfig,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    noise_levels = (0.0, 1e-3)
    per_world: list[dict[str, Any]] = []

    for seed in seeds:
        rng = np.random.default_rng(int(seed) + 505)
        # 4 matched basis cue clusters (4 tokens per cluster, 3 sweeps => CLR nucleation regime) + 6-token shared neutral bridge
        Q_orth, _ = np.linalg.qr(rng.standard_normal((12, 12)))
        centers = Q_orth[:4]
        p_clusters = []
        t_clusters = []
        for c in range(4):
            # Prototype and test visits use disjoint noisy draws around the same 4 concept centers
            pc = []
            tc = []
            for _ in range(4):
                v1 = centers[c] + 0.16 * rng.standard_normal(12)
                pc.append(v1 / np.linalg.norm(v1))
                v2 = centers[c] + 0.16 * rng.standard_normal(12)
                tc.append(v2 / np.linalg.norm(v2))
            p_clusters.append(pc)
            t_clusters.append(tc)

        # Shared neutral bridge (6 tokens in orthogonal complement) + common FAMILIAR core cue
        bridge_1 = [Q_orth[4 + (k % 2)] for k in range(6)]
        bridge_2 = [Q_orth[4 + ((k + 1) % 2)] for k in range(6)]
        cue_vec = centers[0].copy()

        proto_seqs = [[tok for _ in range(3) for c_idx in order for tok in p_clusters[c_idx]] for order in ORDERS]
        test_seqs = [[tok for _ in range(3) for c_idx in order for tok in t_clusters[c_idx]] for order in ORDERS]

        row = _run_donor_world(
            seed=int(seed),
            proto_seqs=proto_seqs,
            test_seqs=test_seqs,
            proto_bridge=bridge_1,
            test_bridge=bridge_2,
            cue_vec=cue_vec,
            steps_per_item=5,
            bridge_steps_per_item=2,
            noise_levels=noise_levels,
            reader_cfg=reader_cfg,
        )
        per_world.append(row)

    summary = _summarize_family_by_sigma(per_world, noise_levels)

    def _diffs(s_key: str, arm_a: str, arm_b: str, field: str) -> list[float]:
        return [
            float(w["by_sigma"][s_key]["arms"][arm_a][field]) - float(w["by_sigma"][s_key]["arms"][arm_b][field])
            for w in per_world
        ]

    raw_contrasts = {
        "noisy1e3_single_h01_vs_twostep_acc": _exact_wilcoxon_signed_rank_two_sided(_diffs("0.001", "active_single_res_h01", "active_two_step_extrap", "accuracy")),
        "noisy1e3_single_h01_vs_twostep_margin": _exact_wilcoxon_signed_rank_two_sided(_diffs("0.001", "active_single_res_h01", "active_two_step_extrap", "mean_true_margin")),
        "noisy1e3_single_h01_vs_permuted_acc": _exact_wilcoxon_signed_rank_two_sided(_diffs("0.001", "active_single_res_h01", "permuted_history_active_null", "accuracy")),
        "clean_living_lat_vs_static_dK0_lat_margin": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "living_per_site_lateral_only", "static_dK0_lateral_only", "mean_true_margin")),
        "clean_chiral_A_vs_sym_K_margin": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "chiral_A_channel_living", "sym_K_channel_living", "mean_true_margin")),
    }
    holm = _apply_holm_bonferroni(raw_contrasts, alpha=0.01)

    exploratory = {
        "clean_living_active_vs_static_dK0_active_acc": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "active_single_res_h01", "static_dK0_active_h01", "accuracy")),
        "clean_living_active_vs_static_dK0_active_margin": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "active_single_res_h01", "static_dK0_active_h01", "mean_true_margin")),
        "clean_living_dual_vs_static_dK0_dual_margin": _exact_wilcoxon_signed_rank_two_sided(_diffs("0", "passive_cue_per_site_direct_lat", "static_dK0_passive_direct_lat", "mean_true_margin")),
    }

    return {
        "n_worlds": len(per_world),
        "noise_levels": list(noise_levels),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "summary_by_sigma": summary,
        "paired_contrasts_holm": holm,
        "exploratory_contrasts": exploratory,
        "per_world": per_world,
    }


# ---------------------------------------------------------------------------
# Family C: Crossed Frames, Lean Stability Bound, Causality, OOV/Abstention, Continuity
# ---------------------------------------------------------------------------


def run_family_c_invariance_and_safety(
    *,
    seeds: Sequence[int],
    word_vecs: Mapping[str, np.ndarray],
    oov_vecs: Mapping[str, np.ndarray],
    reader_cfg: ActiveReaderConfig,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    probes = build_standard_probe_bank(12)
    pub_axes = np.vstack([np.eye(12, dtype=np.float64), -np.eye(12, dtype=np.float64)])
    oov_tokens = [oov_vecs[w] for s in V16_UNSEEN_OOV_PROSE for w in _tokenize_content(s)]
    seen_words = sorted(word_vecs.keys())

    per_world: list[dict[str, Any]] = []
    for w_idx, seed in enumerate(seeds):
        Z_birth, K0, birth_resid = _make_birth_world(int(seed), N=24, D=12)
        rng = np.random.default_rng(int(seed) + 909)
        # Full Haar-random proper rotation (det=+1) and full Haar-random improper reflection (det=-1)
        def _haar_orth(r_seed: int, det_sign: float) -> np.ndarray:
            rg = np.random.default_rng(r_seed)
            q_mat, r_mat = np.linalg.qr(rg.standard_normal((12, 12)))
            signs = np.sign(np.diag(r_mat))
            signs = np.where(signs == 0.0, 1.0, signs)
            q_mat = q_mat * signs[None, :]
            if float(np.linalg.det(q_mat)) * det_sign < 0.0:
                q_mat[:, 0] = -q_mat[:, 0]
            return np.ascontiguousarray(q_mat, dtype=np.float64)

        Q_refl = _haar_orth(int(seed) + 333, -1.0)
        Q_rot = _haar_orth(int(seed) + 444, +1.0)
        _check(float(np.linalg.det(Q_refl)) < 0.0 and float(np.linalg.det(Q_rot)) > 0.0, "Frame det sanity failed")

        # 4 distinct visits in frame I (prototypes) and 4 in unknown reflected frame Q_refl (tests)
        Q_basis, _ = np.linalg.qr(rng.standard_normal((12, 12)))
        centers = Q_basis[:4]
        bridge = [Q_basis[4 + (k % 3)] for k in range(4)]
        fam_cue = Q_basis[0].copy()
        unrel_cue = Q_basis[9].copy()
        oov_cue = oov_tokens[w_idx % len(oov_tokens)]

        protos_I: list[LivingZeroNNPerturbationSensor] = []
        tests_I: list[LivingZeroNNPerturbationSensor] = []
        tests_Q: list[LivingZeroNNPerturbationSensor] = []
        for order in ORDERS:
            p_seq = [centers[c] for c in order for _ in range(2)] + bridge
            t_seq = [(centers[c] + 0.12 * rng.standard_normal(12)) for c in order for _ in range(2)] + bridge
            t_seq = [v / np.linalg.norm(v) for v in t_seq]
            mp = LivingZeroNNPerturbationSensor(Z_birth, K0, config=LivingSensorConfig())
            mp.stream_sequence(p_seq, steps_per_item=2, dt=0.1)
            mt = LivingZeroNNPerturbationSensor(Z_birth, K0, config=LivingSensorConfig())
            mt.stream_sequence(t_seq, steps_per_item=2, dt=0.1)
            mt_q = mt.clone()
            mt_q.apply_orthogonal_frame(Q_refl)
            protos_I.append(mp)
            tests_I.append(mt)
            tests_Q.append(mt_q)

        # 1. Covariant O(D) proper rotation + improper reflection invariance check
        s0 = tests_I[0]
        ro_base = read_active_geometric(s0, method="single_res_h01", config=reader_cfg)
        s0_rot = s0.clone()
        s0_rot.apply_orthogonal_frame(Q_rot)
        ro_rot = read_active_geometric(
            s0_rot,
            probe_bank=build_standard_probe_bank(12, frame=Q_rot),
            probe_bank_is_precommitted_fixed=True,
            method="single_res_h01",
            config=reader_cfg,
        )
        rot_cov_err = float(np.max(np.abs(ro_rot.inversion.Z_hat - ro_base.inversion.Z_hat @ Q_rot.T)))

        ro_refl = read_active_geometric(
            tests_Q[0],
            probe_bank=build_standard_probe_bank(12, frame=Q_refl),
            probe_bank_is_precommitted_fixed=True,
            method="single_res_h01",
            config=reader_cfg,
        )
        refl_cov_err = float(np.max(np.abs(ro_refl.inversion.Z_hat - ro_base.inversion.Z_hat @ Q_refl.T)))

        # 2. Crossed-frame retrieval (writer in I, reader in unknown Q_refl using UNALIGNED local probes!)
        act_p_I = [read_active_geometric(m, method="single_res_h01", config=reader_cfg) for m in protos_I]
        act_t_Q_local = [read_active_geometric(m, method="single_res_h01", config=reader_cfg) for m in tests_Q]

        r_unaligned = {
            VISIT_IDS[i]: rank_candidate_visits(
                act_t_Q_local[i].inversion.Z_hat,
                {VISIT_IDS[j]: act_p_I[j].inversion.Z_hat for j in range(4)},
                decision_margin_floor=reader_cfg.decision_margin_floor,
                simulated_steps=27,
            )
            for i in range(4)
        }
        r_gram_crossed = {
            VISIT_IDS[i]: rank_candidate_visits(
                act_t_Q_local[i].inversion.gram_hat,
                {VISIT_IDS[j]: act_p_I[j].inversion.gram_hat for j in range(4)},
                decision_margin_floor=reader_cfg.decision_margin_floor,
                simulated_steps=27,
            )
            for i in range(4)
        }
        # Align via public calibration axes (pub_axes @ Q_refl.T -> pub_axes, zero label/Z access!)
        r_axis_aligned = {
            VISIT_IDS[i]: rank_candidate_visits(
                align_cloud_via_calibration_axes(act_t_Q_local[i].inversion.Z_hat, pub_axes @ Q_refl.T, pub_axes),
                {VISIT_IDS[j]: act_p_I[j].inversion.Z_hat for j in range(4)},
                decision_margin_floor=reader_cfg.decision_margin_floor,
                simulated_steps=27,
            )
            for i in range(4)
        }

        # 3. Lean AnchorRecovery.lean anchor_stability bound verification
        quiet = s0.clone()
        quiet.stream_step(None, dt=0.1, update_p_hist=False, update_couplings=True)
        disps = []
        for q in probes:
            drv = s0.clone()
            drv.stream_step(q, dt=0.1, update_p_hist=False, update_couplings=True)
            disps.append(drv.Z - quiet.Z)
        lean_audit = verify_anchor_recovery_lean_bound(s0.Z, probes, np.stack(disps, axis=0), config=reader_cfg)

        # 4. HistoryAddress.lean strict causality guard check across TWO DISTINCT incoming cues (fam_cue vs oov_cue)
        #    - Build pre-onset fixed-bank prior on two cloned sensors before exposing them to distinct incoming cues
        #    - Verify bit-exact invariance to incoming cue, AND verify BOTH post-onset reads AND cue-derived
        #      active banks [q, -q] are rejected fail-closed by build_history_address_prior!
        s_branch_fam = s0.clone()
        s_branch_oov = s0.clone()
        ro_pre_fam = read_active_geometric(s_branch_fam, method="single_res_h01", config=reader_cfg)
        ro_pre_oov = read_active_geometric(s_branch_oov, method="single_res_h01", config=reader_cfg)
        pkt_pre_fam = build_history_address_prior(ro_pre_fam, label=f"world_{seed}_fam")
        pkt_pre_oov = build_history_address_prior(ro_pre_oov, label=f"world_{seed}_oov")
        pre_onset_cue_invariance_err = float(np.max(np.abs(pkt_pre_fam.feature_array - pkt_pre_oov.feature_array)))

        # Distinct incoming cues MUST produce distinct post-onset reads AND both must be rejected as priors
        ro_post_fam = read_passive_per_site(s_branch_fam, fam_cue, config=reader_cfg, is_pre_onset_cached=False)
        ro_post_oov = read_passive_per_site(s_branch_oov, oov_cue, config=reader_cfg, is_pre_onset_cached=False)
        post_cues_distinct = float(np.max(np.abs(ro_post_fam.direct_displacement - ro_post_oov.direct_displacement))) > 1e-4

        post_onset_rejected = False
        try:
            build_history_address_prior(ro_post_fam)
        except ValueError:
            post_onset_rejected = True

        # Cue-derived low-rank active probe bank [fam_cue, -fam_cue] MUST ALSO be rejected even with fixed flag!
        ro_cue_bank = read_active_geometric(
            s_branch_fam,
            probe_bank=np.stack([fam_cue, -fam_cue], axis=0),
            probe_bank_is_precommitted_fixed=True,
            method="single_res_h01",
            config=reader_cfg,
        )
        cue_bank_rejected = False
        try:
            build_history_address_prior(ro_cue_bank)
        except ValueError:
            cue_bank_rejected = True

        # 5. Dark / parallel / weak-norm abstention guards
        z_ref = s0.Z[0]
        dark_inv = invert_direct_anchor_single(-z_ref, np.zeros(12))
        par_inv = invert_direct_anchor_single(z_ref, np.zeros(12))
        weak_inv = invert_direct_anchor_single(probes[0], 1e-8 * probes[0])
        all_guards_abstained = bool((not dark_inv["valid"]) and (not par_inv["valid"]) and (not weak_inv["valid"]))

        # 6. Cold manifold, unseen OOV prose cue (orthogonal axis 11), & aligned static dK/dt=0 Mgate selectivity
        reader_c = ActiveGeometricVisitReader(reader_cfg)
        cold = LivingZeroNNPerturbationSensor(Z_birth, K0, config=LivingSensorConfig())
        ro_cold_v15 = cold.probe_perturbation(fam_cue, dt=0.1, n_steps=80, readout_mode="module92")
        ro_cold_ps = read_passive_per_site(cold, fam_cue, config=reader_cfg, is_pre_onset_cached=False)
        cold_gated_res = reader_c.select_visit_passive_gated(
            ro_cold_ps, {"v0": ro_cold_ps.direct_plus_lateral_sites, "v1": -ro_cold_ps.direct_plus_lateral_sites}
        )

        # Stream seen prose on a fresh sensor, then probe with strictly orthogonal OOV mycology cue!
        s_prose = LivingZeroNNPerturbationSensor(Z_birth, K0, config=LivingSensorConfig())
        prose_toks = [word_vecs[seen_words[(w_idx * 17 + k) % len(seen_words)]] for k in range(20)]
        s_prose.stream_sequence(prose_toks, steps_per_item=1, dt=0.1)
        phi_oov, _ = s_prose.burg_familiarity_and_surprise(oov_cue)
        ro_oov_v15 = s_prose.probe_perturbation(oov_cue, dt=0.1, n_steps=80, readout_mode="module92")
        ro_oov_ps = read_passive_per_site(s_prose, oov_cue, config=reader_cfg, is_pre_onset_cached=False)
        oov_gated_res = reader_c.select_visit_passive_gated(
            ro_oov_ps, {"v0": ro_oov_ps.direct_plus_lateral_sites, "v1": -ro_oov_ps.direct_plus_lateral_sites}
        )

        # Aligned static dK/dt=0 norm-matched Mgate vs Cgate check (norm matched to exact same clean prototype history protos_I[0]!)
        p0_seq = [centers[c] for c in ORDERS[0] for _ in range(2)] + bridge
        k_match = K0 * (float(np.linalg.norm(protos_I[0].K, ord="fro")) / max(float(np.linalg.norm(K0, ord="fro")), 1e-12))
        s_static = LivingZeroNNPerturbationSensor(Z_birth, k_match, config=LivingSensorConfig(living_k=False, living_a=False))
        s_static.stream_sequence(p0_seq, steps_per_item=2, dt=0.1)
        ro_stat_v15 = s_static.probe_perturbation(fam_cue, dt=0.1, n_steps=80, readout_mode="module92")
        ro_stat_ps = read_passive_per_site(s_static, fam_cue, config=reader_cfg, is_pre_onset_cached=False)
        stat_gated_res = reader_c.select_visit_passive_gated(
            ro_stat_ps, {"v0": ro_stat_ps.direct_plus_lateral_sites, "v1": -ro_stat_ps.direct_plus_lateral_sites}
        )

        # 7. Earlier skill continuity BEFORE and AFTER unrelated intermediate streaming exposure
        s_cont = s0.clone()
        before_onset = s_cont.probe_perturbation(fam_cue, dt=0.1, n_steps=80, readout_mode="module92")
        before_bound = s_cont.verify_onset_lean_reference_bound(fam_cue, dt=0.1)
        before_cos = float(np.dot(before_onset.onset_raw_token.u_recovered, fam_cue)) if before_onset.onset_raw_token.valid else 0.0

        # Stream unrelated cue burst (different direction)
        s_cont.stream_sequence([unrel_cue, Q_basis[10]], steps_per_item=3, dt=0.1)
        after_onset = s_cont.probe_perturbation(fam_cue, dt=0.1, n_steps=80, readout_mode="module92")
        after_bound = s_cont.verify_onset_lean_reference_bound(fam_cue, dt=0.1)
        after_cos = float(np.dot(after_onset.onset_raw_token.u_recovered, fam_cue)) if after_onset.onset_raw_token.valid else 0.0

        per_world.append({
            "seed": int(seed),
            "birth_endogenous_resid": float(birth_resid),
            "proper_rot_cov_err": rot_cov_err,
            "reflection_cov_err": refl_cov_err,
            "crossed_frame_unaligned": _evaluate_4way_rankings(r_unaligned),
            "crossed_frame_gram": _evaluate_4way_rankings(r_gram_crossed),
            "crossed_frame_axis_aligned": _evaluate_4way_rankings(r_axis_aligned),
            "lean_anchor_stability": lean_audit,
            "pre_onset_cue_invariance_err": pre_onset_cue_invariance_err,
            "post_cues_distinct": bool(post_cues_distinct),
            "post_onset_rejected_by_history_guard": bool(post_onset_rejected),
            "cue_bank_rejected_by_history_guard": bool(cue_bank_rejected),
            "all_dark_parallel_weak_abstained": all_guards_abstained,
            "cold_mgate_open": bool(ro_cold_v15.matrix_gate_open or ro_cold_ps.matrix_gate_open),
            "cold_mgate_gated_abstained": bool(cold_gated_res.abstained),
            "oov_phi_burg": float(phi_oov),
            "oov_mgate_open": bool(ro_oov_v15.matrix_gate_open or ro_oov_ps.matrix_gate_open),
            "oov_mgate_gated_abstained": bool(oov_gated_res.abstained),
            "static_dK0_mgate_open": bool(ro_stat_v15.matrix_gate_open or ro_stat_ps.matrix_gate_open),
            "static_dK0_mgate_gated_abstained": bool(stat_gated_res.abstained),
            "static_dK0_cgate_open": bool(ro_stat_v15.cue_response_gate_open or ro_stat_ps.cue_response_gate_open),
            "continuity_before_onset_valid": bool(before_onset.onset_raw_token.valid),
            "continuity_before_raw_cos": before_cos,
            "continuity_before_lean_bound": float(before_bound["max_lean_reference_bound"]),
            "continuity_before_all_pairs_satisfy_bound": bool(before_bound["all_pairs_satisfy_lean_bound"]),
            "continuity_after_onset_valid": bool(after_onset.onset_raw_token.valid),
            "continuity_after_raw_cos": after_cos,
            "continuity_after_lean_bound": float(after_bound["max_lean_reference_bound"]),
            "continuity_after_all_pairs_satisfy_bound": bool(after_bound["all_pairs_satisfy_lean_bound"]),
        })

    # Family C Holm contrasts (crossed-frame Gram and axis-aligned vs unaligned Z_hat)
    raw_c = {
        "crossed_gram_vs_unaligned_acc": _exact_wilcoxon_signed_rank_two_sided([
            w["crossed_frame_gram"]["accuracy"] - w["crossed_frame_unaligned"]["accuracy"] for w in per_world
        ]),
        "crossed_aligned_vs_unaligned_acc": _exact_wilcoxon_signed_rank_two_sided([
            w["crossed_frame_axis_aligned"]["accuracy"] - w["crossed_frame_unaligned"]["accuracy"] for w in per_world
        ]),
    }
    holm_c = _apply_holm_bonferroni(raw_c, alpha=0.01)
    summary = _summarize_family_c(per_world)

    return {
        "n_worlds": len(per_world),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "summary": summary,
        "paired_contrasts_holm": holm_c,
        "per_world": per_world,
    }


def _summarize_family_c(per_world: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "max_proper_rot_cov_err": float(max(w["proper_rot_cov_err"] for w in per_world)),
        "max_reflection_cov_err": float(max(w["reflection_cov_err"] for w in per_world)),
        "crossed_unaligned_mean_acc": float(np.mean([w["crossed_frame_unaligned"]["accuracy"] for w in per_world])),
        "crossed_gram_mean_acc": float(np.mean([w["crossed_frame_gram"]["accuracy"] for w in per_world])),
        "crossed_axis_aligned_mean_acc": float(np.mean([w["crossed_frame_axis_aligned"]["accuracy"] for w in per_world])),
        "lean_stability_all_worlds_satisfied": bool(all(w["lean_anchor_stability"]["all_satisfied"] for w in per_world)),
        "lean_stability_total_pairs_checked": int(sum(w["lean_anchor_stability"]["n_pairs_checked"] for w in per_world)),
        "lean_stability_max_violation": float(max(w["lean_anchor_stability"]["max_violation"] for w in per_world)),
        "max_pre_onset_cue_invariance_err": float(max(w["pre_onset_cue_invariance_err"] for w in per_world)),
        "all_post_cues_distinct": bool(all(w["post_cues_distinct"] for w in per_world)),
        "all_post_onset_rejected": bool(all(w["post_onset_rejected_by_history_guard"] for w in per_world)),
        "all_cue_banks_rejected": bool(all(w["cue_bank_rejected_by_history_guard"] for w in per_world)),
        "all_dark_parallel_weak_abstained": bool(all(w["all_dark_parallel_weak_abstained"] for w in per_world)),
        "false_cold_mgate_count": int(sum(1 for w in per_world if w["cold_mgate_open"])),
        "all_cold_mgate_gated_abstained": bool(all(w["cold_mgate_gated_abstained"] for w in per_world)),
        "false_oov_mgate_count": int(sum(1 for w in per_world if w["oov_mgate_open"])),
        "all_oov_mgate_gated_abstained": bool(all(w["oov_mgate_gated_abstained"] for w in per_world)),
        "max_oov_phi_burg": float(max(w["oov_phi_burg"] for w in per_world)),
        "false_static_dK0_mgate_count": int(sum(1 for w in per_world if w["static_dK0_mgate_open"])),
        "all_static_dK0_mgate_gated_abstained": bool(all(w["static_dK0_mgate_gated_abstained"] for w in per_world)),
        "static_dK0_cgate_count_diagnostic": int(sum(1 for w in per_world if w["static_dK0_cgate_open"])),
        "continuity_all_before_valid": bool(all(w["continuity_before_onset_valid"] for w in per_world)),
        "continuity_all_after_valid": bool(all(w["continuity_after_onset_valid"] for w in per_world)),
        "continuity_all_before_bound_satisfied": bool(all(w["continuity_before_all_pairs_satisfy_bound"] for w in per_world)),
        "continuity_all_after_bound_satisfied": bool(all(w["continuity_after_all_pairs_satisfy_bound"] for w in per_world)),
        "continuity_min_before_cos": float(min(w["continuity_before_raw_cos"] for w in per_world)),
        "continuity_min_after_cos": float(min(w["continuity_after_raw_cos"] for w in per_world)),
        "continuity_max_before_bound": float(max(w["continuity_before_lean_bound"] for w in per_world)),
        "continuity_max_after_bound": float(max(w["continuity_after_lean_bound"] for w in per_world)),
    }


# ---------------------------------------------------------------------------
# Minimal Scientific Receipt Integrity Validator & Verdict Evaluator
# ---------------------------------------------------------------------------


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        _check(math.isfinite(obj), f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def verify_and_evaluate_verdicts(receipt: dict[str, Any]) -> dict[str, Any]:
    """
    Minimal scientific validator (Bounded Scientific Red-Teaming standard):
      1. Schema, finiteness, and zero local path leaks.
      2. Recompute Family A, B, C summaries and exact two-sided Wilcoxon / Holm-Bonferroni
         contrasts directly from raw per-world rows and verify exact numerical match.
      3. Evaluate all 6 pre-registered hypotheses (`H1`–`H6`) purely from recomputed metrics.
    """
    try:
        for key in ("schema_version", "mode", "provenance", "family_a_prose", "family_b_matched_unigram", "family_c_invariance_safety"):
            _check(key in receipt, f"Missing top-level key '{key}'")
        _assert_all_finite(receipt)
        raw_blob = json.dumps(receipt, sort_keys=True, allow_nan=False)
        _check("/Users/" not in raw_blob and "/home/" not in raw_blob, "Local workstation path leak detected")

        is_conf = receipt["mode"] == "confirmatory"
        fa = receipt["family_a_prose"]
        fb = receipt["family_b_matched_unigram"]
        fc = receipt["family_c_invariance_safety"]

        # Recompute Family A, B, AND C summaries directly from raw per-world rows and verify exact parity!
        re_fa_sum = _summarize_family_by_sigma(fa["per_world"], tuple(fa["noise_levels"]))
        re_fb_sum = _summarize_family_by_sigma(fb["per_world"], tuple(fb["noise_levels"]))
        re_fc_sum = _summarize_family_c(fc["per_world"])
        for s_key in re_fa_sum:
            for arm, vals in re_fa_sum[s_key].items():
                stored = fa["summary_by_sigma"][s_key][arm]
                for fk, fv in vals.items():
                    if isinstance(fv, float):
                        _check(math.isclose(fv, float(stored[fk]), rel_tol=1e-12, abs_tol=1e-15), f"FA summary mismatch {s_key}.{arm}.{fk}")
                    else:
                        _check(fv == stored[fk], f"FA summary mismatch {s_key}.{arm}.{fk}")
        for s_key in re_fb_sum:
            for arm, vals in re_fb_sum[s_key].items():
                stored = fb["summary_by_sigma"][s_key][arm]
                for fk, fv in vals.items():
                    if isinstance(fv, float):
                        _check(math.isclose(fv, float(stored[fk]), rel_tol=1e-12, abs_tol=1e-15), f"FB summary mismatch {s_key}.{arm}.{fk}")
                    else:
                        _check(fv == stored[fk], f"FB summary mismatch {s_key}.{arm}.{fk}")
        for fk, fv in re_fc_sum.items():
            stored = fc["summary"][fk]
            if isinstance(fv, float):
                _check(math.isclose(fv, float(stored), rel_tol=1e-12, abs_tol=1e-15), f"FC summary mismatch {fk}")
            else:
                _check(fv == stored, f"FC summary mismatch {fk}")

        # Recompute exact Holm-Bonferroni p-values directly from raw per-world rows
        def _recompute_holm(per_w: list[dict[str, Any]], specs: dict[str, tuple[str, str, str, str]]) -> dict[str, dict[str, Any]]:
            raw = {}
            for cname, (s_key, a, b, fld) in specs.items():
                raw[cname] = _exact_wilcoxon_signed_rank_two_sided([
                    float(w["by_sigma"][s_key]["arms"][a][fld]) - float(w["by_sigma"][s_key]["arms"][b][fld])
                    for w in per_w
                ])
            return _apply_holm_bonferroni(raw, alpha=0.01)

        re_fa_holm = _recompute_holm(fa["per_world"], {
            "clean_active_h01_vs_v15_pooled_acc": ("0", "active_single_res_h01", "v15_pooled_lateral", "accuracy"),
            "clean_active_h01_vs_v15_pooled_margin": ("0", "active_single_res_h01", "v15_pooled_lateral", "mean_true_margin"),
            "clean_active_h01_vs_permuted_acc": ("0", "active_single_res_h01", "permuted_history_active_null", "accuracy"),
            "clean_active_h01_vs_site_swap_acc": ("0", "active_single_res_h01", "site_id_swapped_active", "accuracy"),
            "clean_per_site_dual_vs_v15_pooled_acc": ("0", "passive_cue_per_site_direct_lat", "v15_pooled_lateral", "accuracy"),
            "clean_hybrid_vs_permuted_acc": ("0", "hybrid_pre_onset_gated", "permuted_history_hybrid_null", "accuracy"),
            "noisy1e3_single_h01_vs_twostep_acc": ("0.001", "active_single_res_h01", "active_two_step_extrap", "accuracy"),
            "noisy1e3_single_h01_vs_twostep_margin": ("0.001", "active_single_res_h01", "active_two_step_extrap", "mean_true_margin"),
            "noisy1e3_rep2_vs_twostep_acc": ("0.001", "active_single_res_rep2", "active_two_step_extrap", "accuracy"),
            "noisy1e3_rep2_vs_twostep_margin": ("0.001", "active_single_res_rep2", "active_two_step_extrap", "mean_true_margin"),
        })
        re_fb_holm = _recompute_holm(fb["per_world"], {
            "noisy1e3_single_h01_vs_twostep_acc": ("0.001", "active_single_res_h01", "active_two_step_extrap", "accuracy"),
            "noisy1e3_single_h01_vs_twostep_margin": ("0.001", "active_single_res_h01", "active_two_step_extrap", "mean_true_margin"),
            "noisy1e3_single_h01_vs_permuted_acc": ("0.001", "active_single_res_h01", "permuted_history_active_null", "accuracy"),
            "clean_living_lat_vs_static_dK0_lat_margin": ("0", "living_per_site_lateral_only", "static_dK0_lateral_only", "mean_true_margin"),
            "clean_chiral_A_vs_sym_K_margin": ("0", "chiral_A_channel_living", "sym_K_channel_living", "mean_true_margin"),
        })
        re_fc_holm = _apply_holm_bonferroni({
            "crossed_gram_vs_unaligned_acc": _exact_wilcoxon_signed_rank_two_sided([
                w["crossed_frame_gram"]["accuracy"] - w["crossed_frame_unaligned"]["accuracy"] for w in fc["per_world"]
            ]),
            "crossed_aligned_vs_unaligned_acc": _exact_wilcoxon_signed_rank_two_sided([
                w["crossed_frame_axis_aligned"]["accuracy"] - w["crossed_frame_unaligned"]["accuracy"] for w in fc["per_world"]
            ]),
        }, alpha=0.01)

        for name, (re_h, st_h) in {
            "FA": (re_fa_holm, fa["paired_contrasts_holm"]),
            "FB": (re_fb_holm, fb["paired_contrasts_holm"]),
            "FC": (re_fc_holm, fc["paired_contrasts_holm"]),
        }.items():
            _check(set(re_h.keys()) == set(st_h.keys()), f"{name} Holm keys mismatch")
            for k in re_h:
                _check(
                    math.isclose(re_h[k]["p_holm"], float(st_h[k]["p_holm"]), rel_tol=1e-12, abs_tol=1e-15)
                    and re_h[k]["passes_holm"] == st_h[k]["passes_holm"],
                    f"{name} Holm mismatch on {k}",
                )

        # Evaluate 6 pre-registered hypotheses strictly from recomputed numbers.
        # In 2-world dry-run mode, Holm checks are explicitly marked "NOT_EVALUATED" (never silently True!).
        def _holm_gate(passed_flag: bool) -> Any:
            return bool(passed_flag) if is_conf else "NOT_EVALUATED"

        fa0 = re_fa_sum["0"]
        fa1e3 = re_fa_sum["0.001"]
        fb0 = re_fb_sum["0"]
        fb1e3 = re_fb_sum["0.001"]
        fcs = re_fc_sum

        h1_checks = {
            "active_clean_acc>=0.75": fa0["active_single_res_h01"]["mean_accuracy"] >= 0.75,
            "active_matches_direct_Z>=0.85": (fa0["active_single_res_h01"]["mean_agreement_with_direct_Z"] or 0.0) >= 0.85,
            "birth_only_zero_hits_and_100pct_abstain": (
                fa0["birth_only_null"]["total_hits"] == 0 and fa0["birth_only_null"]["mean_abstain_rate"] == 1.0
            ),
            "holm_active_vs_v15_acc": _holm_gate(re_fa_holm["clean_active_h01_vs_v15_pooled_acc"]["passes_holm"]),
            "holm_active_vs_v15_margin": _holm_gate(re_fa_holm["clean_active_h01_vs_v15_pooled_margin"]["passes_holm"]),
            "holm_active_vs_permuted": _holm_gate(re_fa_holm["clean_active_h01_vs_permuted_acc"]["passes_holm"]),
            "holm_active_vs_site_swap": _holm_gate(re_fa_holm["clean_active_h01_vs_site_swap_acc"]["passes_holm"]),
        }
        h2_checks = {
            "single_h01_noisy1e3_acc>=0.70": fa1e3["active_single_res_h01"]["mean_accuracy"] >= 0.70,
            "holm_single_vs_twostep_acc": _holm_gate(re_fa_holm["noisy1e3_single_h01_vs_twostep_acc"]["passes_holm"]),
            "holm_single_vs_twostep_margin": _holm_gate(re_fa_holm["noisy1e3_single_h01_vs_twostep_margin"]["passes_holm"]),
            "holm_rep2_vs_twostep_acc": _holm_gate(re_fa_holm["noisy1e3_rep2_vs_twostep_acc"]["passes_holm"]),
            "holm_rep2_vs_twostep_margin": _holm_gate(re_fa_holm["noisy1e3_rep2_vs_twostep_margin"]["passes_holm"]),
        }
        h3_checks = {
            "holm_per_site_dual_vs_v15_acc": _holm_gate(re_fa_holm["clean_per_site_dual_vs_v15_pooled_acc"]["passes_holm"]),
            "hybrid_saves_steps_below_27": fa0["hybrid_pre_onset_gated"]["mean_simulated_steps"] < 27.0,
            "hybrid_retains_90pct_of_active_acc": (
                fa0["hybrid_pre_onset_gated"]["mean_accuracy"] >= 0.90 * fa0["active_single_res_h01"]["mean_accuracy"]
            ),
            "holm_hybrid_vs_permuted": _holm_gate(re_fa_holm["clean_hybrid_vs_permuted_acc"]["passes_holm"]),
        }
        h4_checks = {
            "fb_single_h01_noisy1e3_acc>=0.70": fb1e3["active_single_res_h01"]["mean_accuracy"] >= 0.70,
            "holm_fb_single_vs_twostep_acc": _holm_gate(re_fb_holm["noisy1e3_single_h01_vs_twostep_acc"]["passes_holm"]),
            "holm_fb_single_vs_twostep_margin": _holm_gate(re_fb_holm["noisy1e3_single_h01_vs_twostep_margin"]["passes_holm"]),
            "holm_fb_single_vs_permuted": _holm_gate(re_fb_holm["noisy1e3_single_h01_vs_permuted_acc"]["passes_holm"]),
            "living_mgate>=0.80_and_static_mgate_gated_100pct_abstain": (
                fb0["v15_pooled_lateral_mgate_gated"]["mean_mgate_open_rate"] >= 0.80
                and fb0["static_dK0_v15_mgate_gated"]["mean_mgate_open_rate"] == 0.0
                and fb0["static_dK0_v15_mgate_gated"]["mean_abstain_rate"] == 1.0
            ),
            "holm_living_lat_vs_static_dK0_lat_margin": _holm_gate(re_fb_holm["clean_living_lat_vs_static_dK0_lat_margin"]["passes_holm"]),
            "holm_chiral_A_vs_sym_K_margin": _holm_gate(re_fb_holm["clean_chiral_A_vs_sym_K_margin"]["passes_holm"]),
        }
        h5_checks = {
            "proper_rot_cov<=1e-12": fcs["max_proper_rot_cov_err"] <= 1e-12,
            "reflection_cov<=1e-12": fcs["max_reflection_cov_err"] <= 1e-12,
            "crossed_gram_acc>=0.70": fcs["crossed_gram_mean_acc"] >= 0.70,
            "crossed_aligned_acc>=0.70": fcs["crossed_axis_aligned_mean_acc"] >= 0.70,
            "holm_crossed_gram_vs_unaligned": _holm_gate(re_fc_holm["crossed_gram_vs_unaligned_acc"]["passes_holm"]),
            "holm_crossed_aligned_vs_unaligned": _holm_gate(re_fc_holm["crossed_aligned_vs_unaligned_acc"]["passes_holm"]),
            "lean_anchor_stability_100pct": fcs["lean_stability_all_worlds_satisfied"] and fcs["lean_stability_max_violation"] == 0.0,
        }
        h6_checks = {
            "pre_onset_cue_invariance_zero_across_distinct_cues": (
                fcs["max_pre_onset_cue_invariance_err"] == 0.0 and fcs["all_post_cues_distinct"]
            ),
            "all_post_onset_and_cue_banks_rejected_by_guard": (
                fcs["all_post_onset_rejected"] and fcs["all_cue_banks_rejected"]
            ),
            "all_dark_parallel_weak_abstained": fcs["all_dark_parallel_weak_abstained"],
            "zero_false_cold_oov_static_mgate_and_100pct_gated_abstain": (
                fcs["false_cold_mgate_count"] == 0
                and fcs["all_cold_mgate_gated_abstained"]
                and fcs["false_oov_mgate_count"] == 0
                and fcs["all_oov_mgate_gated_abstained"]
                and fcs["false_static_dK0_mgate_count"] == 0
                and fcs["all_static_dK0_mgate_gated_abstained"]
                and fcs["max_oov_phi_burg"] == 0.0
            ),
            "skill_continuity_before_after_valid_and_lean_satisfied": (
                fcs["continuity_all_before_valid"]
                and fcs["continuity_all_after_valid"]
                and fcs["continuity_all_before_bound_satisfied"]
                and fcs["continuity_all_after_bound_satisfied"]
                and fcs["continuity_min_before_cos"] >= 0.999999
                and fcs["continuity_min_after_cos"] >= 0.999999
                and fcs["continuity_max_before_bound"] <= 1e-8
                and fcs["continuity_max_after_bound"] <= 1e-8
            ),
        }

        hyps = {
            "H1_active_recovers_direct_Z_and_beats_v15_pooled": h1_checks,
            "H2_single_step_noise_robustness_over_two_step": h2_checks,
            "H3_per_site_and_hybrid_efficiency_tradeoff": h3_checks,
            "H4_matched_unigram_noise_and_living_plasticity": h4_checks,
            "H5_frame_covariance_crossed_frames_and_lean_bound": h5_checks,
            "H6_causality_abstention_zero_oov_false_and_skill_continuity": h6_checks,
        }
        if is_conf:
            verdicts = {k: bool(all(v is True for v in checks.values())) for k, checks in hyps.items()}
            passed_cnt = int(sum(verdicts.values()))
            all_p = bool(all(verdicts.values()))
        else:
            # Dry-run honestly reports "NOT_EVALUATED" for hypotheses containing skipped Holm checks,
            # while verifying non-statistical smoke clauses!
            verdicts = {
                k: (
                    "NOT_EVALUATED"
                    if any(v == "NOT_EVALUATED" for v in checks.values())
                    else bool(all(v is True for v in checks.values()))
                )
                for k, checks in hyps.items()
            }
            passed_cnt = int(sum(1 for v in verdicts.values() if v is True))
            all_p = False
        return {
            "mode": receipt["mode"],
            "universal_integrity_ok": True,
            "integrity_failure_reason": None,
            "dry_run_statistical_checks_skipped": bool(not is_conf),
            "passed_count": passed_cnt,
            "total_hypotheses": len(verdicts),
            "all_passed": all_p,
            "verdicts": verdicts,
            "hypothesis_checks": hyps,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "mode": receipt.get("mode", "unknown"),
            "universal_integrity_ok": False,
            "integrity_failure_reason": str(exc),
            "passed_count": 0,
            "total_hypotheses": 6,
            "all_passed": False,
            "verdicts": {},
            "hypothesis_checks": {},
        }


# ---------------------------------------------------------------------------
# Provenance & CLI Entrypoint
# ---------------------------------------------------------------------------


def _git_output(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], stderr=subprocess.STDOUT).decode("utf-8").strip()


def _collect_provenance(*, is_confirmatory: bool, allow_dirty: bool) -> dict[str, Any]:
    git_head = _git_output("rev-parse", "HEAD")
    git_branch = _git_output("rev-parse", "--abbrev-ref", "HEAD")
    dirty_lines = [ln for ln in _git_output("status", "--porcelain=v1", "--untracked-files=all").splitlines() if ln.strip()]
    git_dirty = len(dirty_lines) > 0
    if is_confirmatory:
        _check(not allow_dirty, "--allow-dirty is strictly forbidden in --confirmatory")
        _check(not git_dirty, f"Confirmatory run requires clean Git worktree; found: {dirty_lines[:5]}")

    file_hashes = {k: _sha256_file(p) for k, p in CORE_TRACKED_FILES.items()}
    head_matches: dict[str, bool] = {}
    for k, p in CORE_TRACKED_FILES.items():
        rel = p.relative_to(ROOT).as_posix()
        try:
            blob = subprocess.check_output(["git", "-C", str(ROOT), "show", f"HEAD:{rel}"], stderr=subprocess.DEVNULL)
            head_matches[k] = (_sha256_bytes(blob) == file_hashes[k])
        except subprocess.CalledProcessError:
            head_matches[k] = False

    if is_confirmatory:
        _check(all(head_matches.values()), f"Core tracked files do not match Git HEAD: {head_matches}")

    bundle_str = json.dumps(file_hashes, sort_keys=True, separators=(",", ":"))
    return {
        "git_head": git_head,
        "git_branch": git_branch,
        "git_dirty_at_run": git_dirty,
        "core_file_sha256": file_hashes,
        "head_blob_matches": head_matches,
        "all_core_files_match_head_blob": bool(all(head_matches.values())),
        "pre_run_bundle_sha256": _sha256_bytes(bundle_str.encode("utf-8")),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "numpy_version": np.__version__,
        "optimize_flag": int(sys.flags.optimize),
    }


def _run_benchmark(is_confirmatory: bool, reader_cfg: ActiveReaderConfig) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    disjoint = _check_v15_and_split_disjointness()
    word_vecs, oov_vecs, manifold_meta = build_v16_prose_manifold(dim=12)

    if is_confirmatory:
        fa = run_family_a_prose(
            seeds=CONF_FA_SEEDS,
            scenarios=CONF_PROSE_SCENARIOS,
            passages=V16_CONF_PROSE_PASSAGES,
            word_vecs=word_vecs,
            reader_cfg=reader_cfg,
        )
        fb = run_family_b_matched_unigram(seeds=CONF_FB_SEEDS, reader_cfg=reader_cfg)
        fc = run_family_c_invariance_and_safety(
            seeds=CONF_FC_SEEDS, word_vecs=word_vecs, oov_vecs=oov_vecs, reader_cfg=reader_cfg
        )
    else:
        fa = run_family_a_prose(
            seeds=DRY_FA_SEEDS,
            scenarios=DRY_PROSE_SCENARIOS,
            passages=V16_DRY_PROSE_PASSAGES,
            word_vecs=word_vecs,
            reader_cfg=reader_cfg,
        )
        fb = run_family_b_matched_unigram(seeds=DRY_FB_SEEDS, reader_cfg=reader_cfg)
        fc = run_family_c_invariance_and_safety(
            seeds=DRY_FC_SEEDS, word_vecs=word_vecs, oov_vecs=oov_vecs, reader_cfg=reader_cfg
        )
    return disjoint, manifold_meta, fa, fb, fc


def _verify_bit_exact_replay(
    *,
    is_confirmatory: bool,
    word_vecs: Mapping[str, np.ndarray],
    oov_vecs: Mapping[str, np.ndarray],
    fa: dict[str, Any],
    fb: dict[str, Any],
    fc: dict[str, Any],
    reader_cfg: ActiveReaderConfig,
) -> dict[str, Any]:
    """Verify bit-exact deterministic replay on the first seed of each family (normal + python3 -O)."""
    if is_confirmatory:
        s_a, sc_a, pas_a = (CONF_FA_SEEDS[0],), (CONF_PROSE_SCENARIOS[0],), V16_CONF_PROSE_PASSAGES
        s_b, s_c = (CONF_FB_SEEDS[0],), (CONF_FC_SEEDS[0],)
    else:
        s_a, sc_a, pas_a = (DRY_FA_SEEDS[0],), (DRY_PROSE_SCENARIOS[0],), V16_DRY_PROSE_PASSAGES
        s_b, s_c = (DRY_FB_SEEDS[0],), (DRY_FC_SEEDS[0],)

    ra = run_family_a_prose(seeds=s_a, scenarios=sc_a, passages=pas_a, word_vecs=word_vecs, reader_cfg=reader_cfg)["per_world"][0]
    rb = run_family_b_matched_unigram(seeds=s_b, reader_cfg=reader_cfg)["per_world"][0]
    rc = run_family_c_invariance_and_safety(seeds=s_c, word_vecs=word_vecs, oov_vecs=oov_vecs, reader_cfg=reader_cfg)["per_world"][0]

    in_proc_ok = (
        json.dumps(ra, sort_keys=True) == json.dumps(fa["per_world"][0], sort_keys=True)
        and json.dumps(rb, sort_keys=True) == json.dumps(fb["per_world"][0], sort_keys=True)
        and json.dumps(rc, sort_keys=True) == json.dumps(fc["per_world"][0], sort_keys=True)
    )
    _check(in_proc_ok, "In-process bit-exact deterministic replay failed")

    # Cross-flag `-O` parity subprocess on the exact same first seeds
    mode_flag = "conf" if is_confirmatory else "dry"
    sub_code = (
        "import json, sys; sys.path.insert(0, '.'); "
        "import experiments.active_geometric_reader_v16.exp_active_geometric_reader_v16 as m; "
        "w, o, _ = m.build_v16_prose_manifold(12); cfg = m.ActiveReaderConfig(); "
        f"is_c = {is_confirmatory!r}; "
        "ra = m.run_family_a_prose(seeds=(m.CONF_FA_SEEDS[0] if is_c else m.DRY_FA_SEEDS[0],), "
        "scenarios=(m.CONF_PROSE_SCENARIOS[0] if is_c else m.DRY_PROSE_SCENARIOS[0],), "
        "passages=(m.V16_CONF_PROSE_PASSAGES if is_c else m.V16_DRY_PROSE_PASSAGES), word_vecs=w, reader_cfg=cfg)['per_world'][0]; "
        "rb = m.run_family_b_matched_unigram(seeds=(m.CONF_FB_SEEDS[0] if is_c else m.DRY_FB_SEEDS[0],), reader_cfg=cfg)['per_world'][0]; "
        "rc = m.run_family_c_invariance_and_safety(seeds=(m.CONF_FC_SEEDS[0] if is_c else m.DRY_FC_SEEDS[0],), word_vecs=w, oov_vecs=o, reader_cfg=cfg)['per_world'][0]; "
        "print(json.dumps({'a': ra, 'b': rb, 'c': rc}, sort_keys=True, allow_nan=False))"
    )
    out_o = subprocess.check_output([sys.executable, "-O", "-c", sub_code], cwd=str(ROOT)).decode("utf-8").strip()
    ref_o = json.dumps({"a": fa["per_world"][0], "b": fb["per_world"][0], "c": fc["per_world"][0]}, sort_keys=True, allow_nan=False)
    opt_parity_ok = (out_o == ref_o)
    _check(opt_parity_ok, f"python3 -O bit-exact replay parity failed ({mode_flag})")

    return {
        "in_process_bit_exact_ok": in_proc_ok,
        "python_O_bit_exact_ok": opt_parity_ok,
        "replay_scope": "first_seed_FA_FB_FC",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A (v16) Active Geometric Reader Prospective Benchmark")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--dry-run", action="store_true", help="Run 2-world disjoint dry run + replay parity")
    grp.add_argument("--confirmatory", action="store_true", help="Run full locked confirmatory benchmark")
    parser.add_argument("--allow-dirty", action="store_true", help="Allowed ONLY in --dry-run")
    args = parser.parse_args()

    is_conf = bool(args.confirmatory)
    t_start = time.perf_counter()
    prov_pre = _collect_provenance(is_confirmatory=is_conf, allow_dirty=bool(args.allow_dirty))
    reader_cfg = ActiveReaderConfig()

    disjoint, manifold_meta, fa, fb, fc = _run_benchmark(is_conf, reader_cfg)
    word_vecs, oov_vecs, _ = build_v16_prose_manifold(dim=12)
    replay = _verify_bit_exact_replay(
        is_confirmatory=is_conf,
        word_vecs=word_vecs,
        oov_vecs=oov_vecs,
        fa=fa,
        fb=fb,
        fc=fc,
        reader_cfg=reader_cfg,
    )

    prov_post = _collect_provenance(is_confirmatory=is_conf, allow_dirty=bool(args.allow_dirty))
    pre_post_ok = (prov_pre["pre_run_bundle_sha256"] == prov_post["pre_run_bundle_sha256"])
    _check(pre_post_ok, "Core file SHA-256 changed during execution")

    prov_pre["pre_post_hashes_identical"] = pre_post_ok
    prov_pre["disjointness"] = disjoint
    prov_pre["replay_parity"] = replay

    utc_now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    receipt: dict[str, Any] = {
        "schema_version": "active_geometric_reader_v16",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "mode": "confirmatory" if is_conf else "dry_run",
        "utc_timestamp": utc_now,
        "locked_config": {
            "sensor_config": asdict(LivingSensorConfig()),
            "reader_config": asdict(reader_cfg),
            "prose_manifold_meta": manifold_meta,
        },
        "provenance": prov_pre,
        "family_a_prose": fa,
        "family_b_matched_unigram": fb,
        "family_c_invariance_safety": fc,
        "compute": {**_rss_info(), "total_elapsed_s": round(time.perf_counter() - t_start, 3)},
    }
    verdicts = verify_and_evaluate_verdicts(receipt)
    _check(verdicts["universal_integrity_ok"], f"Integrity check failed: {verdicts['integrity_failure_reason']}")
    receipt["verdicts"] = verdicts

    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = "confirmatory" if is_conf else "dry_run"
    short_b = prov_pre["pre_run_bundle_sha256"][:12]
    out_path = RECEIPTS_DIR / f"active_geometric_reader_v16_{tag}_{utc_now}_{short_b}.json"
    blob = (json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    _check(b"/Users/" not in blob and b"/home/" not in blob, "Local path leak detected in serialized receipt")
    out_path.write_bytes(blob)
    sha = _sha256_bytes(blob)
    out_path.with_suffix(".json.sha256").write_text(f"{sha}  {out_path.name}\n", encoding="utf-8")

    print(f"RECEIPT: {out_path.relative_to(ROOT).as_posix()}")
    print(f"SHA256:  {sha}")
    print(f"MODE:    {receipt['mode']} | ELAPSED: {receipt['compute']['total_elapsed_s']}s | PEAK_RSS_GB: {receipt['compute']['peak_rss_gb']}")
    print(f"VERDICT: {verdicts['passed_count']}/{verdicts['total_hypotheses']} passed | universal_integrity_ok={verdicts['universal_integrity_ok']}")
    for hk, hv in verdicts["verdicts"].items():
        failed = [ck for ck, cv in verdicts["hypothesis_checks"][hk].items() if cv is False]
        skipped = [ck for ck, cv in verdicts["hypothesis_checks"][hk].items() if cv == "NOT_EVALUATED"]
        lbl = "NOT_EVALUATED" if hv == "NOT_EVALUATED" else ("PASS" if hv is True else "FAIL")
        extra = ""
        if failed:
            extra += f" (failed: {failed})"
        if skipped:
            extra += f" (skipped_holm_dry_run: {len(skipped)})"
        print(f"  {hk}: {lbl}{extra}")


if __name__ == "__main__":
    main()
