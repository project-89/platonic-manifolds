"""
Continuous Paginated Silent-Reading Corpus & Custom Text Paginator for Muse Studio.

Designed around natural paginated silent reading where each click / Spacebar turn anchors
one complete paragraph (`~40-65` words, `~8-16s` natural read) cleanly in time, and every
paragraph is decomposed into a sequential sub-paragraph semantic trajectory inside our
frozen 50,257-word pure-physics `CC_dirJW_50K` oscillator atlas!

Three reading sources:
  1. `story` (Default): "The Observatory of Tides" — a continuous 24-paragraph narrative
     crafted to travel naturally through ALL 8 semantic octants of `CC_dirJW_50K`
     (Ocean/Water, Fire/Forge, Mountain/Stone, Forest/Earth, City/Architecture,
      Music/Sound, Cosmos/Stars, Mind/Science) with recurring thematic arcs!
  2. `custom_text`: Paste ANY book chapter, essay, or article you actually want to read —
     auto-paginated into natural ~45-65 word paragraphs with automatic `CC_dirJW_50K`
     sub-paragraph clause trajectories and octant-coverage tagging!
  3. `core4`: 4-concept compatibility mode (`FIRE / MOUNTAIN / MUSIC / RIVER`) matching
     your existing `canonical_80` / `2026-03-31` datasets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class ReadingPage:
    page_id: str
    page_num: int
    total_pages: int
    book_title: str
    sector_id: str
    sector_label: str
    title: str
    text: str
    prev_tail: str
    anchor_words: Tuple[str, ...]
    color: str


SECTORS_ATLAS8: List[Dict[str, str]] = [
    {"id": "RIVER", "label": "Water & Ocean", "color": "#06b6d4", "anchors": "ocean water river tide harbor waves sea rain current stream"},
    {"id": "FIRE", "label": "Fire & Forge", "color": "#f97316", "anchors": "fire flame ember furnace heat forge lava sparks lantern glow"},
    {"id": "MOUNTAIN", "label": "Mountain & Stone", "color": "#94a3b8", "anchors": "mountain granite summit cliff canyon glacier ridge rock stone peak"},
    {"id": "FOREST", "label": "Forest & Earth", "color": "#22c55e", "anchors": "forest cedar trees moss fern roots canopy woodland meadow soil"},
    {"id": "CITY", "label": "City & Architecture", "color": "#eab308", "anchors": "city bridge street skyline station tower cathedral plaza train building"},
    {"id": "MUSIC", "label": "Music & Sound", "color": "#a855f7", "anchors": "music cello piano harmony melody rhythm choir sound chord symphony"},
    {"id": "COSMOS", "label": "Cosmos & Stars", "color": "#6366f1", "anchors": "galaxy stars cosmos nebula orbit planet telescope universe comet light"},
    {"id": "SCIENCE", "label": "Mind & Science", "color": "#ec4899", "anchors": "science physics crystal lattice geometry prism mathematics equation laboratory compass"},
]

SECTORS_CORE4: List[Dict[str, str]] = [
    {"id": "FIRE", "label": "Fire", "color": "#f97316", "anchors": "fire flame ember heat forge sparks furnace"},
    {"id": "MOUNTAIN", "label": "Mountain", "color": "#94a3b8", "anchors": "mountain summit granite cliff rock glacier ridge"},
    {"id": "MUSIC", "label": "Music", "color": "#a855f7", "anchors": "music cello piano melody rhythm harmony sound"},
    {"id": "RIVER", "label": "River", "color": "#06b6d4", "anchors": "river water stream ocean tide current waves"},
]

# Continuous 24-paragraph story traveling organically across all 8 semantic octants (3 rich visits each!)
STORY_OBSERVATORY_OF_TIDES: List[Tuple[str, str, str]] = [
    (
        "RIVER",
        "I · The Harbor Before Dawn",
        "Cold turquoise swells rolled steadily beneath the timber pilings of the northern harbor before sunrise. Salt mist drifted across wet cobblestones as the incoming tide lifted dozens of moored fishing boats in a slow rhythmic heave, carrying the low hush of deep ocean water along the breakwater.",
    ),
    (
        "FIRE",
        "I · The Lighthouse Hearth",
        "Inside the stone boathouse, an iron stove roared with split oak logs and bright orange flames. Glowing embers snapped and drifted upward into the blackened flue while the keeper warmed a brass kettle over fierce dry heat, sparks dancing briefly across the dark hearth.",
    ),
    (
        "CITY",
        "I · Crossing the Steel Bridge",
        "At first light, Clara left the docks and walked across the long suspension bridge into the waking city. Thick braided steel cables arched overhead between twin concrete towers while yellow streetcars chimed along brick avenues, carrying commuters past glass arcades and crowded subway entrances.",
    ),
    (
        "MUSIC",
        "I · Rehearsal in the Old Hall",
        "Passing the open doors of the conservatory, she paused as a lone wooden cello drew a deep resonant chord across the quiet hall. Rich harmonic overtones shimmered against the vaulted timber ceiling while soft piano arpeggios answered in a slow cascading melody.",
    ),
    (
        "FOREST",
        "II · Into the Cedar Valley",
        "Beyond the last suburban road, the trail entered an ancient grove of towering red cedars and dense emerald canopy. Shafts of golden morning light slanted down onto thick damp moss and broad green sword ferns, filling the woodland air with fresh pine needles and dark soil.",
    ),
    (
        "MOUNTAIN",
        "II · The Granite Switchbacks",
        "By noon the trees thinned into steep granite switchbacks climbing toward the windswept alpine ridge. Jagged stone spires pierced the cobalt sky above ancient snowfields, and loose grey scree crunched underfoot as cold mountain gales swept across the high rocky pass.",
    ),
    (
        "COSMOS",
        "II · Opening the Dome",
        "At dusk the white observatory dome stood alone on the bare summit, its curved shutter parting to reveal a velvet expanse of outer space. Billions of distant suns wheeled silently overhead inside the luminous spiral arms of the galaxy while a faint comet trailed pale dust.",
    ),
    (
        "SCIENCE",
        "II · The Prism Bench",
        "Downstairs in the quiet laboratory, calibrated brass instruments framed a pure quartz crystal mounted beside a triangular glass prism. Coherent beams of starlight split into crisp continuous spectra across the drafting table, revealing exact mathematical symmetries hidden inside every wavelength.",
    ),
    (
        "RIVER",
        "III · The Glacier Meltwater",
        "The next morning she followed a roaring glacier river plunging down a sheer rocky cliff into a foaming emerald pool. Clear icy water raced over smooth river pebbles and tangled driftwood, winding through quiet tidal estuaries back toward the open sea.",
    ),
    (
        "FIRE",
        "III · The Valley Foundry",
        "Halfway down the gorge stood a weathered brick forge where a blacksmith pumped leather bellows until white-hot coals glowed blinding orange. Molten steel hissed sharply beneath the heavy iron hammer, scattering bright luminous arcs of burning sparks across the stone floor.",
    ),
    (
        "MUSIC",
        "III · Evening Choir",
        "When rain began tapping on the slate roof at twilight, a small chamber ensemble tuned their violins and upright bass beside the windows. Warm brass horns traded playful jazz rhythms with brushed snare drums, weaving bright echoing harmonies through the candlelit room.",
    ),
    (
        "FOREST",
        "III · Rain on the Canopy",
        "Outside, warm evening droplets pattered softly across broad waxy leaves and twisted oak roots anchored deep in rich woodland humus. Wild mushrooms sprouted quietly along decaying fallen timber while amber birch leaves fluttered gently onto tall meadow grass.",
    ),
    (
        "MOUNTAIN",
        "IV · The Red Sandstone Canyon",
        "East of the watershed, towering walls of red sandstone rose straight up from the dry canyon floor under crisp desert sunlight. Horizontal bands of compressed ancient rock recorded millions of silent years, standing immovable beside fractured slate boulders and deep shadowed gorges.",
    ),
    (
        "CITY",
        "IV · The Glass Skyline",
        "Returning to the metropolis by evening train, Clara watched mirrored skyscrapers reflect drifting amber clouds above narrow downtown blocks. Underground subway platforms hummed with rushing footsteps while streams of headlights glided smoothly down the long illuminated boulevard.",
    ),
    (
        "SCIENCE",
        "IV · Coupled Pendulums",
        "At the university archive she opened a leather notebook filled with geometric proofs and sketches of coupled brass pendulums swinging on a shared beam. Simple differential equations predicted the exact phase transition where drifting oscillators suddenly lock together into coherent order.",
    ),
    (
        "COSMOS",
        "IV · Radio Signals From Afar",
        "Across the courtyard, a dish antenna tracked millisecond pulses sweeping outward from a distant neutron star inside a glowing supernova remnant. Icy moons traced delicate elliptical orbits around ringed gas giants suspended in the vast silent vacuum of the outer solar system.",
    ),
    (
        "RIVER",
        "V · Storm Over the Estuary",
        "Late that night a sweeping coastal squall drove white foaming waves straight into the broad tidal bay. Dark swirling eddies spiraled past wooden dock pilings as rain dimpled the glassy surface of the estuary, merging freshwater currents into the heaving ocean.",
    ),
    (
        "FIRE",
        "V · Bonfire on the Headland",
        "High above the surf, coastal watchers kindled a tall driftwood bonfire whose yellow flames leaped fiercely into the cold salt wind. Pine resin crackled sharply as charred logs collapsed into a pulsing crimson bed of coals, shining like a volcanic lantern over the dark coast.",
    ),
    (
        "MOUNTAIN",
        "V · The Glacier Moraine",
        "In her notes she compared those glowing coals to the massive blue-white ice sheets grinding imperceptibly down the northern peak. Towering granite ridges and knife-edge alpine cliffs endured storms for millennia, anchoring the whole watershed between frozen summit fog and sea.",
    ),
    (
        "MUSIC",
        "V · The Final Cadence",
        "Inside the hilltop chapel, dozens of voices blended into a soaring cathedral choir that filled the vaulted stone nave with layered choral harmony. Deep resonant melodies lingered in the cool air long after the final cadence faded into peaceful silence.",
    ),
    (
        "FOREST",
        "VI · Dawn Through the Pines",
        "At daybreak soft mist curled around slender pine trunks and thick climbing vines glistening with morning dew. Unseen songbirds rustled high among vibrant green branches while crisp woodland air carried earthy scents of clover, damp bark, and wild cedar.",
    ),
    (
        "CITY",
        "VI · The Morning Plaza",
        "Down in the sunlit public plaza, cobblestone streets converged around corner bakeries and tall arched stone facades. Bicycles wove smoothly between bustling crosswalks as construction cranes pivoted high atop gleaming steel girders overlooking the calm harbor.",
    ),
    (
        "SCIENCE",
        "VI · The Invariant Lattice",
        "Back at the drafting bench, Clara set a steel compass across crisp paper and traced intersecting circles around a crystal diffraction diagram. Beneath every fleeting sensory detail—tide, flame, melody, and stone—the same invariant geometric symmetries quietly held at every scale.",
    ),
    (
        "COSMOS",
        "VI · Under the Returning Stars",
        "That evening she climbed once more to the mountain observatory as twilight dissolved into crisp constellations stretching from horizon to horizon. A polished telescope mirror gathered ancient starlight from distant galaxies, closing the long circle between earthly waters and the endless universe.",
    ),
]

CORE4_PAGES: List[Tuple[str, str, str]] = [
    ("FIRE", "Hearth & Ember", "Orange flames curl around dry oak logs in the iron hearth. Glowing embers pop and drift upward into the dark chimney, radiating fierce dry heat across your face and palms."),
    ("MOUNTAIN", "Granite Summit", "Jagged granite spires pierce the thin cobalt sky high above the treeline. Cold alpine wind sweeps across ancient snowfields and knife-edge ridges carved slowly by towering glaciers."),
    ("MUSIC", "Cello Resonance", "A lone wooden cello draws a deep resonant chord across the quiet wooden hall. Rich harmonic overtones shimmer in the air as slow melodic phrases rise and fall with breath."),
    ("RIVER", "Cold River Current", "Clear glacier water rushes smoothly over worn river pebbles and mossy boulders. Silver ripples twist around fallen driftwood, carrying the steady hush of cold flowing currents."),
    ("FIRE", "Blacksmith's Forge", "The blacksmith pumps the bellows until white-hot coals roar inside the brick furnace. Molten orange steel hisses beneath the hammer, scattering bright arcs of burning sparks."),
    ("MOUNTAIN", "Canyon Cliffs", "Towering walls of red sandstone rise straight up from the dry canyon floor. Horizontal bands of compressed ancient rock record millions of silent years baked beneath the sun."),
    ("MUSIC", "Piano Nocturne", "Soft felt hammers strike taut piano strings in a cascading minor arpeggio. Delicate echoing notes float between long silences, weaving a bright shimmering tapestry of pure tone."),
    ("RIVER", "Ocean Harbor Tide", "Deep turquoise swells roll steadily into the quiet stone harbor. White sea foam hisses across wet sand as the salty tide lifts moored wooden boats in a slow rhythmic heave."),
    ("FIRE", "Volcanic Torch", "Streams of incandescent lava crawl down black basalt slopes under a glowing crimson sky. Sulfurous smoke rises from cracked vents while sparks dance like wild lanterns in the night."),
    ("MOUNTAIN", "High Mountain Pass", "Loose grey scree crunches underfoot along the narrow switchback climbing toward the rocky saddle. Distant snow-capped peaks stretch across the horizon like frozen stone waves."),
    ("MUSIC", "Jazz Rhythm", "Brushed snare drums whisper a crisp swinging rhythm while an upright bass walks steadily underneath. Warm brass horns trade playful improvised melodies across the candlelit room."),
    ("RIVER", "Waterfall Mist", "A wide curtain of white water plunges over a sheer cliff into an emerald plunge pool. Cool mist drifts over slick wet stones while foaming rapids race outward toward the lake."),
]


def _extract_prev_tail(text: str) -> str:
    words = text.strip().split()
    if len(words) <= 10:
        return text.strip()
    return "… " + " ".join(words[-10:])


def compute_sector_atlas_centroids(sectors: List[Dict[str, str]], atlas) -> np.ndarray:
    """Computes pure-physics `CC_dirJW_50K` unit centroids for the 8 (or 4) TouchID manifold octants."""
    cents = []
    for s in sectors:
        vecs = []
        for w in s.get("anchors", "").split():
            v = atlas.embed_word(w)
            if v is not None:
                vecs.append(v)
        if vecs:
            m = np.mean(np.stack(vecs, axis=0), axis=0)
            cents.append(m / (np.linalg.norm(m) + 1e-12))
        else:
            cents.append(np.zeros(256, dtype=np.float64))
    return np.stack(cents, axis=0)


def extract_subparagraph_clause_vectors(
    text: str,
    atlas,
    n_clauses: int = 6,
    stopwords: set | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decomposes a single paginated paragraph into:
      1) `page_vec` (256,): overall pure-physics `CC_dirJW_50K` unit semantic vector of the paragraph
      2) `clause_vecs` (K, 256): sequential overlapping sub-paragraph clause trajectory vectors
         matching the natural reading order of the paragraph!
    """
    tokens = re.findall(r"[A-Za-z]+", text.lower())
    content_vecs = []
    for tok in tokens:
        if len(tok) < 3:
            continue
        if stopwords and tok in stopwords:
            continue
        v = atlas.embed_word(tok)
        if v is not None:
            content_vecs.append(v)
    if not content_vecs:
        z = np.zeros(256, dtype=np.float64)
        return z, np.zeros((1, 256), dtype=np.float64)

    V = np.stack(content_vecs, axis=0)
    page_m = np.mean(V, axis=0)
    page_vec = page_m / (np.linalg.norm(page_m) + 1e-12)

    L = len(V)
    if L <= 3:
        return page_vec, np.repeat(page_vec[None, :], max(1, min(n_clauses, 3)), axis=0)

    K = max(2, min(n_clauses, L))
    win = max(3, int(round(L / max(K * 0.55, 1.0))))
    starts = np.linspace(0, max(0, L - win), K, dtype=int)
    clauses = []
    for st in starts:
        sub = V[st : min(L, st + win)]
        cm = np.mean(sub, axis=0)
        clauses.append(cm / (np.linalg.norm(cm) + 1e-12))
    return page_vec, np.stack(clauses, axis=0)


def build_story_corpus(mode: str = "story") -> Tuple[List[Dict[str, str]], List[ReadingPage]]:
    if mode == "core4":
        sectors = SECTORS_CORE4
        raw = CORE4_PAGES
        book_title = "Core-4 Calibration Passages"
    else:
        sectors = SECTORS_ATLAS8
        raw = STORY_OBSERVATORY_OF_TIDES
        book_title = "The Observatory of Tides"

    sec_meta = {s["id"]: s for s in sectors}
    pages: List[ReadingPage] = []
    prev_tail = ""
    total = len(raw)
    for idx, (sid, title, text) in enumerate(raw):
        anchors = tuple(w for w in re.findall(r"[A-Za-z]+", text.lower()) if len(w) >= 5)[:6]
        pages.append(
            ReadingPage(
                page_id=f"{mode}_{idx + 1:02d}",
                page_num=idx + 1,
                total_pages=total,
                book_title=book_title,
                sector_id=sid,
                sector_label=sec_meta[sid]["label"],
                title=title,
                text=text,
                prev_tail=prev_tail if mode == "story" else "",
                anchor_words=anchors,
                color=sec_meta[sid]["color"],
            )
        )
        prev_tail = _extract_prev_tail(text)
    return sectors, pages


def paginate_custom_text(
    raw_text: str,
    atlas,
    title: str = "Custom Reading Passage",
    target_words_per_page: int = 48,
    stopwords: set | None = None,
) -> Tuple[List[Dict[str, str]], List[ReadingPage]]:
    """
    Splits ANY pasted article, essay, or book chapter into comfortable ~40-65 word paginated
    paragraphs, computes each paragraph's `CC_dirJW_50K` vector, and automatically tags each
    page with its dominant Platonic semantic octant!
    """
    sectors = SECTORS_ATLAS8
    sec_centroids = compute_sector_atlas_centroids(sectors, atlas)

    # Split on blank lines first, then sub-split very long paragraphs on sentence boundaries
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", raw_text.strip()) if p.strip()]
    chunks: List[str] = []
    for rp in raw_paras:
        rp_clean = re.sub(r"\s+", " ", rp)
        words = rp_clean.split()
        if len(words) <= int(target_words_per_page * 1.45):
            chunks.append(rp_clean)
        else:
            sents = re.split(r"(?<=[.!?])\s+", rp_clean)
            cur: List[str] = []
            cur_w = 0
            for s in sents:
                sw = len(s.split())
                if cur and cur_w + sw > int(target_words_per_page * 1.25):
                    chunks.append(" ".join(cur))
                    cur = [s]
                    cur_w = sw
                else:
                    cur.append(s)
                    cur_w += sw
            if cur:
                chunks.append(" ".join(cur))

    # Merge tiny trailing fragments (< 14 words) into previous page if > 1 page
    merged: List[str] = []
    for c in chunks:
        if merged and len(c.split()) < 14:
            merged[-1] = merged[-1] + " " + c
        else:
            merged.append(c)

    if not merged:
        return build_story_corpus("story")

    pages: List[ReadingPage] = []
    prev_tail = ""
    total = len(merged)
    for idx, txt in enumerate(merged):
        pvec, _ = extract_subparagraph_clause_vectors(txt, atlas, n_clauses=4, stopwords=stopwords)
        sims = sec_centroids @ pvec
        best_s = sectors[int(np.argmax(sims))]
        anchors = tuple(w for w in re.findall(r"[A-Za-z]+", txt.lower()) if len(w) >= 5)[:6]
        pages.append(
            ReadingPage(
                page_id=f"custom_{idx + 1:02d}",
                page_num=idx + 1,
                total_pages=total,
                book_title=title.strip() or "Custom Reading Passage",
                sector_id=best_s["id"],
                sector_label=best_s["label"],
                title=f"Page {idx + 1} of {total}",
                text=txt,
                prev_tail=prev_tail,
                anchor_words=anchors,
                color=best_s["color"],
            )
        )
        prev_tail = _extract_prev_tail(txt)
    return sectors, pages
