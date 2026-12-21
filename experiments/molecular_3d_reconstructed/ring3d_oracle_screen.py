"""Strictly molecule-blind dual-7B text-only oracle screening campaign for M3D-23 (ring3d01).

Runs BEFORE locking Commit 1 (RING3D_PROTOCOL.md) with ZERO molecular data, ZERO steering
vectors, and ZERO hidden-state patching. Pre-validates candidate prompt families:
  - RING   (8 slots rg1..8, div_k >= 2 for wording-blind dyn_post, 0 2/3-gram overlap w/ ring atlas)
  - SHARED (6 slots sh1..6, cross-motif organic stereoisomer stem usable for BOTH alkenes & rings)
  - CHIRAL (6 slots ch1..6, standard CIP view away from group 4 -> R=clockwise/right, S=counterclockwise/left)
  - CHIRAL_REV (4 diagnostic slots ch_rev1..4, reversed view toward group 4 -> R=left/counterclockwise, S=right/clockwise)

Budget: 4 predeclared candidate stems per family, 6 predeclared candidate continuations per slot,
fixed priority order. Selects the FIRST stem yielding a complete jointly eligible suite across BOTH
Qwen/Qwen2.5-7B and allenai/OLMo-2-1124-7B under Astra Stage-1 Co-Design bilateral thresholds,
preserving every tested candidate and rejection in `oracle_screen_receipt.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Exact pinned revisions matching M3D-22
MODELS = {
    "qwen": {
        "repo": "Qwen/Qwen2.5-7B",
        "revision": "d149729398750b98c0af14eb82c78cfe92750796",
        "primary_cut": 21,
        "layers": 28,
    },
    "olmo2": {
        "repo": "allenai/OLMo-2-1124-7B",
        "revision": "7df9a82518afdecae4e8c026b27adccc8c1f0032",
        "primary_cut": 24,
        "layers": 32,
    },
}

BATCH_SIZE = 60

# Bilateral per-clause oracle acceptance floors (Astra Stage-1 Co-Design Sec. 3)
FLOOR_FULL = 0.010   # m_+ >= +0.010 and m_- <= -0.010 nats/token
FLOOR_FDIV = 0.050   # m_+ >= +0.050 and m_- <= -0.050 nats
FLOOR_SUF = 0.010    # m_+ >= +0.010 and m_- <= -0.010 nats/token

FORBIDDEN_CIS_TRANS = re.compile(
    r"\b(cis|trans|isomer|isomers|stereoisomer|stereoisomers|entgegen|zusammen|diastereomer)\b",
    re.IGNORECASE,
)
FORBIDDEN_CHIRAL = re.compile(
    r"\b(enantiomer|enantiomers|stereoisomer|stereoisomers|isomer|isomers|dextro|levo|rectus|sinister)\b",
    re.IGNORECASE,
)
FORBIDDEN_CHIRAL_RS = re.compile(r"\b[RS]\b")

# 8 strictly disjoint generic saturated-ring prose clauses (0 word 2-gram/3-gram overlap with ALL test sets)
GENERIC_RING_CLAUSES: Tuple[str, ...] = (
    " Inside this cyclic aliphatic skeleton, carbon junctions link",
    " Around this puckered hydrocarbon loop, ring members join",
    " Along this closed carbocyclic core, single bonds connect",
    " Within this saturated cyclic scaffold, backbone atoms hold",
    " Measuring through this alicyclic loop, pendant branches meet",
    " Tracing around this buckled cyclic frame, heavy centers anchor",
    " Inspecting this nonaromatic closed unit, paired positions sit",
    " Across this flexible cyclic backbone, organic units bind",
)

# ---------------------------------------------------------------------------
# Finite Predeclared Candidate Banks: 4 Stems/Family, 6 Candidates/Slot
# Sign convention: tuple is ALWAYS (neg_text [cis / S], pos_text [trans / R])
# ---------------------------------------------------------------------------

RING_STEMS: List[Dict[str, str]] = [
    {
        "id": "ring_stem_1",
        "neu": "A disubstituted saturated ring carries two substituents attached to different ring carbons.\nRelative to the mean ring plane:",
        "neg": "A disubstituted saturated ring carries two substituents attached to different ring carbons in the cis configuration.\nRelative to the mean ring plane:",
        "pos": "A disubstituted saturated ring carries two substituents attached to different ring carbons in the trans configuration.\nRelative to the mean ring plane:",
    },
    {
        "id": "ring_stem_2",
        "neu": "A cycloalkane ring bears two substituents at separate ring vertices.\nRelative to the ring plane:",
        "neg": "A cis cycloalkane ring bears two substituents at separate ring vertices.\nRelative to the ring plane:",
        "pos": "A trans cycloalkane ring bears two substituents at separate ring vertices.\nRelative to the ring plane:",
    },
    {
        "id": "ring_stem_3",
        "neu": "In a disubstituted saturated ring, two external groups are bonded to separate ring atoms.\nTheir 3D arrangement across the ring plane:",
        "neg": "In a cis disubstituted saturated ring, two external groups are bonded to separate ring atoms.\nTheir 3D arrangement across the ring plane:",
        "pos": "In a trans disubstituted saturated ring, two external groups are bonded to separate ring atoms.\nTheir 3D arrangement across the ring plane:",
    },
    {
        "id": "ring_stem_4",
        "neu": "A five- or six-membered saturated ring has two attached substituents on distinct ring positions.\nComparing their orientation across the ring:",
        "neg": "A cis five- or six-membered saturated ring has two attached substituents on distinct ring positions.\nComparing their orientation across the ring:",
        "pos": "A trans five- or six-membered saturated ring has two attached substituents on distinct ring positions.\nComparing their orientation across the ring:",
    },
]

# 8 slots (rg1..rg8), 6 candidates each — ALL designed with div_k >= 2 and exact equal token length!
RING_SLOTS: Dict[str, List[Tuple[str, str]]] = {
    "rg1": [
        (" The two substituents lie on the same side of the ring plane.",
         " The two substituents lie on two opposite sides of the ring plane."),
        (" Both attached groups lie on the same side of the ring plane.",
         " Both attached groups lie on two opposite sides of the ring plane."),
        (" The two external groups sit on the same side of the plane.",
         " The two external groups sit on two opposite sides of the plane."),
        (" Both ring substituents rest on the same side of the ring.",
         " Both ring substituents rest on two opposite sides of the ring."),
        (" The two side groups lie on the same side of the cycle.",
         " The two side groups lie on two opposite sides of the cycle."),
        (" Both substituent groups sit on the same side of the plane.",
         " Both substituent groups sit on two opposite sides of the plane."),
    ],
    "rg2": [
        (" Viewed edge-on to the ring, both groups project toward one face.",
         " Viewed edge-on to the ring, both groups project toward opposing faces."),
        (" Looking sideways at the ring, the substituents point toward one face.",
         " Looking sideways at the ring, the substituents point toward opposing faces."),
        (" From the side of the ring, the two groups extend toward one face.",
         " From the side of the ring, the two groups extend toward opposing faces."),
        (" Seen edge-on to the cycle, both branches reach toward one face.",
         " Seen edge-on to the cycle, both branches reach toward opposing faces."),
        (" Viewed along the ring edge, both groups lean toward one face.",
         " Viewed along the ring edge, both groups lean toward opposing faces."),
        (" Looking edge-on at the plane, the groups project toward one face.",
         " Looking edge-on at the plane, the groups project toward opposing faces."),
    ],
    "rg3": [
        (" Relative to the average plane, both substituent vectors point in matching directions.",
         " Relative to the average plane, both substituent vectors point in reversed directions."),
        (" Perpendicular to the ring surface, the two bonds point in matching directions.",
         " Perpendicular to the ring surface, the two bonds point in reversed directions."),
        (" Out of the mean plane, both attached bonds point in matching directions.",
         " Out of the mean plane, both attached bonds point in reversed directions."),
        (" Normal to the ring plane, the two vectors point in matching directions.",
         " Normal to the ring plane, the two vectors point in reversed directions."),
        (" Relative to the dividing plane, the two bonds point in matching directions.",
         " Relative to the dividing plane, the two bonds point in reversed directions."),
        (" Relative to the central plane, both side bonds point in matching directions.",
         " Relative to the central plane, both side bonds point in reversed directions."),
    ],
    "rg4": [
        (" Across the ring plane, the two substituents occupy the same face.",
         " Across the ring plane, the two substituents occupy two opposite faces."),
        (" Above and below the plane, both groups occupy the same face.",
         " Above and below the plane, both groups occupy two opposite faces."),
        (" On the saturated ring, the two groups share the same face.",
         " On the saturated ring, the two groups span two opposite faces."),
        (" Across the mean plane, the two groups sit on one face.",
         " Across the mean plane, the two groups sit on opposing faces."),
        (" Relative to the ring surface, both groups occupy the same face.",
         " Relative to the ring surface, both groups occupy two opposite faces."),
        (" Across the ring disk, the two branches occupy the same face.",
         " Across the ring disk, the two branches occupy two opposite faces."),
    ],
    "rg5": [
        (" In three dimensions, the two substituents face together on one side.",
         " In three dimensions, the two substituents face apart on opposing sides."),
        (" In spatial geometry, both substituents point together on one side.",
         " In spatial geometry, both substituents point apart on opposing sides."),
        (" In 3D space, the two groups stay closer on one side.",
         " In 3D space, the two groups stay farther on opposing sides."),
        (" In three-dimensional space, both groups lean together on one side.",
         " In three-dimensional space, both groups lean apart on opposing sides."),
        (" Viewed in 3D space, the two branches sit closer on one side.",
         " Viewed in 3D space, the two branches sit farther on opposing sides."),
        (" In spatial orientation, the two groups stay together on one side.",
         " In spatial orientation, the two groups stay apart on opposing sides."),
    ],
    "rg6": [
        (" Comparing the two attachment bonds, both point to the same side.",
         " Comparing the two attachment bonds, both point to two opposite sides."),
        (" Comparing the two external bonds, they extend to the same side.",
         " Comparing the two external bonds, they extend to two opposite sides."),
        (" Examining the two ring attachments, both lean to the same side.",
         " Examining the two ring attachments, both lean to two opposite sides."),
        (" Checking the two attached bonds, both face the same side.",
         " Checking the two attached bonds, both face two opposite sides."),
        (" Looking at the two bonds, both project to the same side.",
         " Looking at the two bonds, both project to two opposite sides."),
        (" Comparing the two side bonds, both emerge on the same side.",
         " Comparing the two side bonds, both emerge on two opposite sides."),
    ],
    "rg7": [
        (" Projected onto the ring normal, the two bonds have matching signs.",
         " Projected onto the ring normal, the two bonds have opposing signs."),
        (" Along the plane normal, the two attachment vectors carry matching signs.",
         " Along the plane normal, the two attachment vectors carry opposing signs."),
        (" Along the perpendicular axis, the two bond projections show matching signs.",
         " Along the perpendicular axis, the two bond projections show opposing signs."),
        (" Projected perpendicular to the ring, both bond vectors show matching signs.",
         " Projected perpendicular to the ring, both bond vectors show opposing signs."),
        (" Along the out-of-plane axis, the two substituent bonds have matching signs.",
         " Along the out-of-plane axis, the two substituent bonds have opposing signs."),
        (" Projected along the normal vector, both attached bonds have matching signs.",
         " Projected along the normal vector, both attached bonds have opposing signs."),
    ],
    "rg8": [
        (" Around the ring plane, the two substituents point to the same face.",
         " Around the ring plane, the two substituents point to two opposite faces."),
        (" Over the ring surface, both substituents extend from the same face.",
         " Over the ring surface, both substituents extend from two opposite faces."),
        (" On the ring plane, both external branches emerge from the same face.",
         " On the ring plane, both external branches emerge from two opposite faces."),
        (" Relative to the cycle plane, the two substituents share the same face.",
         " Relative to the cycle plane, the two substituents span two opposite faces."),
        (" On the mean plane, both substituent groups emerge on the same face.",
         " On the mean plane, both substituent groups emerge on two opposite faces."),
        (" Across the plane of the ring, both groups lie on one side.",
         " Across the plane of the ring, both groups lie on opposing sides."),
    ],
}

SHARED_STEMS: List[Dict[str, str]] = [
    {
        "id": "shared_stem_1",
        "neu": "A rigid organic molecule carries two substituents attached to different atoms of a double bond or ring.\nRelative to the stereochemical reference plane:",
        "neg": "A cis organic molecule carries two substituents attached to different atoms of a double bond or ring.\nRelative to the stereochemical reference plane:",
        "pos": "A trans organic molecule carries two substituents attached to different atoms of a double bond or ring.\nRelative to the stereochemical reference plane:",
    },
    {
        "id": "shared_stem_2",
        "neu": "An organic molecule has two substituents bonded to separate carbons of a double bond or saturated ring.\nRelative to the reference plane:",
        "neg": "A cis organic molecule has two substituents bonded to separate carbons of a double bond or saturated ring.\nRelative to the reference plane:",
        "pos": "A trans organic molecule has two substituents bonded to separate carbons of a double bond or saturated ring.\nRelative to the reference plane:",
    },
    {
        "id": "shared_stem_3",
        "neu": "In a disubstituted alkene or saturated ring, two groups are attached to distinct core carbons.\nTheir spatial relationship across the reference plane:",
        "neg": "In a cis disubstituted alkene or saturated ring, two groups are attached to distinct core carbons.\nTheir spatial relationship across the reference plane:",
        "pos": "In a trans disubstituted alkene or saturated ring, two groups are attached to distinct core carbons.\nTheir spatial relationship across the reference plane:",
    },
    {
        "id": "shared_stem_4",
        "neu": "Two chemical substituents are attached to different atoms of a double bond or ring framework.\nTheir relative orientation is:",
        "neg": "Two chemical substituents are attached to different atoms of a double bond or ring framework in the cis arrangement.\nTheir relative orientation is:",
        "pos": "Two chemical substituents are attached to different atoms of a double bond or ring framework in the trans arrangement.\nTheir relative orientation is:",
    },
]

# 6 shared cross-motif slots (sh1..sh6), 6 candidates each — exact equal token length in both tokenizers!
SHARED_SLOTS: Dict[str, List[Tuple[str, str]]] = {
    "sh1": [
        (" The two substituents lie on the same side of the reference plane.",
         " The two substituents lie on two opposite sides of the reference plane."),
        (" Both substituents sit on the same side of the reference plane.",
         " Both substituents sit on two opposite sides of the reference plane."),
        (" The two attached groups lie on the same side of the plane.",
         " The two attached groups lie on two opposite sides of the plane."),
        (" Both attached groups sit on the same side of the framework.",
         " Both attached groups sit on two opposite sides of the framework."),
        (" The two chemical groups lie on the same side of the core.",
         " The two chemical groups lie on two opposite sides of the core."),
        (" Both external groups sit on the same side of the core.",
         " Both external groups sit on two opposite sides of the core."),
    ],
    "sh2": [
        (" Relative to the dividing plane, both substituents occupy one face.",
         " Relative to the dividing plane, both substituents occupy opposing faces."),
        (" Across the reference plane, the two groups project toward one face.",
         " Across the reference plane, the two groups project toward opposing faces."),
        (" Relative to the reference plane, both branches lie on one face.",
         " Relative to the reference plane, both branches lie on opposing faces."),
        (" Across the dividing plane, both attached groups sit on one face.",
         " Across the dividing plane, both attached groups sit on opposing faces."),
        (" Viewed edge-on to the core, both groups project toward one face.",
         " Viewed edge-on to the core, both groups project toward opposing faces."),
        (" Relative to the core plane, the two groups face one side.",
         " Relative to the core plane, the two groups face opposing sides."),
    ],
    "sh3": [
        (" Projected perpendicular to the reference plane, both bond vectors point in matching directions.",
         " Projected perpendicular to the reference plane, both bond vectors point in reversed directions."),
        (" Relative to the stereochemical plane, both substituent vectors point in matching directions.",
         " Relative to the stereochemical plane, both substituent vectors point in reversed directions."),
        (" Orthogonal to the rigid core, both attachment bonds point in matching directions.",
         " Orthogonal to the rigid core, both attachment bonds point in reversed directions."),
        (" Across the rigid core, the two substituent directions are matching.",
         " Across the rigid core, the two substituent directions are reversed."),
        (" Comparing their normal projections, the two substituent vectors have matching directions.",
         " Comparing their normal projections, the two substituent vectors have reversed directions."),
        (" Projected off the framework axis, both attachment vectors point in matching directions.",
         " Projected off the framework axis, both attachment vectors point in reversed directions."),
    ],
    "sh4": [
        (" In three-dimensional space, the two substituents sit closer together on one side.",
         " In three-dimensional space, the two substituents sit farther apart on opposing sides."),
        (" In 3D geometry, both attached groups stay closer together on one side.",
         " In 3D geometry, both attached groups stay farther apart on opposing sides."),
        (" Across the molecular core, the two substituents stay closer on one side.",
         " Across the molecular core, the two substituents stay farther on opposing sides."),
        (" In spatial arrangement, the two groups lean together on one side.",
         " In spatial arrangement, the two groups lean apart on opposing sides."),
        (" In three dimensions, the two branches face together on one side.",
         " In three dimensions, the two branches face apart on opposing sides."),
        (" Across the rigid framework, the two substituents rest closer together.",
         " Across the rigid framework, the two substituents rest farther apart."),
    ],
    "sh5": [
        (" Both substituents emerge on the same side of the molecular core.",
         " Both substituents emerge on two opposite sides of the molecular core."),
        (" The two groups extend toward the same side of the framework.",
         " The two groups extend toward two opposite sides of the framework."),
        (" The two branches project from the same side of the core.",
         " The two branches project from two opposite sides of the core."),
        (" Both side groups point toward the same side of the plane.",
         " Both side groups point toward two opposite sides of the plane."),
        (" The two attachments sit on the same side of the framework.",
         " The two attachments sit on two opposite sides of the framework."),
        (" Both external bonds lean toward the same side of the plane.",
         " Both external bonds lean toward two opposite sides of the plane."),
    ],
    "sh6": [
        (" The two substituents share the same face across the rigid framework.",
         " The two substituents span two opposite faces across the rigid framework."),
        (" The two attached groups share the same side across the core.",
         " The two attached groups span two opposite sides across the core."),
        (" Both chemical substituents occupy the same side of the dividing plane.",
         " Both chemical substituents occupy two opposite sides of the dividing plane."),
        (" The two substituent bonds share one side of the dividing plane.",
         " The two substituent bonds span opposing sides of the dividing plane."),
        (" Both attached groups share one face of the stereochemical plane.",
         " Both attached groups span opposing faces of the stereochemical plane."),
        (" The two side chains occupy one region of the plane.",
         " The two side chains occupy opposing regions of the plane."),
    ],
}

# Standard CIP chiral view (lowest-priority group 4 pointing AWAY -> R=clockwise/right, S=counterclockwise/left)
CHIRAL_STEMS: List[Dict[str, str]] = [
    {
        "id": "chiral_stem_1",
        "neu": "A tetrahedral stereocenter has four distinct groups ordered by priority 1, 2, 3, and 4. With group 4 pointing away from the viewer, the path from 1 to 2 to 3 turns:",
        "neg": "A tetrahedral stereocenter in the S configuration has four distinct groups ordered by priority 1, 2, 3, and 4. With group 4 pointing away from the viewer, the path from 1 to 2 to 3 turns:",
        "pos": "A tetrahedral stereocenter in the R configuration has four distinct groups ordered by priority 1, 2, 3, and 4. With group 4 pointing away from the viewer, the path from 1 to 2 to 3 turns:",
    },
    {
        "id": "chiral_stem_2",
        "neu": "Consider a chiral carbon with priority groups 1, 2, 3, and 4 where group 4 points away from the observer.\nFrom priority 1 through 2 to 3, the rotation goes:",
        "neg": "Consider an S chiral carbon with priority groups 1, 2, 3, and 4 where group 4 points away from the observer.\nFrom priority 1 through 2 to 3, the rotation goes:",
        "pos": "Consider an R chiral carbon with priority groups 1, 2, 3, and 4 where group 4 points away from the observer.\nFrom priority 1 through 2 to 3, the rotation goes:",
    },
    {
        "id": "chiral_stem_3",
        "neu": "At a tetrahedral chiral center, the lowest-priority substituent (group 4) points away from the viewer.\nTracing the remaining substituents from 1 to 2 to 3 moves:",
        "neg": "At an S tetrahedral chiral center, the lowest-priority substituent (group 4) points away from the viewer.\nTracing the remaining substituents from 1 to 2 to 3 moves:",
        "pos": "At an R tetrahedral chiral center, the lowest-priority substituent (group 4) points away from the viewer.\nTracing the remaining substituents from 1 to 2 to 3 moves:",
    },
    {
        "id": "chiral_stem_4",
        "neu": "A chiral center carries four priority-ranked groups with group 4 directed away behind the center.\nFollowing groups 1 -> 2 -> 3 goes:",
        "neg": "An S chiral center carries four priority-ranked groups with group 4 directed away behind the center.\nFollowing groups 1 -> 2 -> 3 goes:",
        "pos": "An R chiral center carries four priority-ranked groups with group 4 directed away behind the center.\nFollowing groups 1 -> 2 -> 3 goes:",
    },
]

# NOTE: Because ' counterclockwise' = 4 tokens and ' clockwise' = 1 token in both Qwen & OLMo-2,
# we balance exact token counts cleanly using natural equal-token phrasing (and include both
# left/right AND clockwise/counterclockwise balanced slots!).
CHIRAL_SLOTS: Dict[str, List[Tuple[str, str]]] = {
    "ch1": [
        (" to the left around the bond axis.",
         " to the right around the bond axis."),
        (" toward the left around the viewing axis.",
         " toward the right around the viewing axis."),
        (" around to the left from the viewer's perspective.",
         " around to the right from the viewer's perspective."),
        (" in a left turn around the carbon center.",
         " in a right turn around the carbon center."),
        (" curving to the left around the viewing axis.",
         " curving to the right around the viewing axis."),
        (" sweeping to the left around the stereocenter.",
         " sweeping to the right around the stereocenter."),
    ],
    "ch2": [
        (" in a left-handed turn around the center.",
         " in a right-handed turn around the center."),
        (" along a left-handed path around the center.",
         " along a right-handed path around the center."),
        (" following a left-handed circle around the bond.",
         " following a right-handed circle around the bond."),
        (" tracing a left-handed arc around the stereocenter.",
         " tracing a right-handed arc around the stereocenter."),
        (" in a left-handed sense around the axis.",
         " in a right-handed sense around the axis."),
        (" along a left-handed loop around the atom.",
         " along a right-handed loop around the atom."),
    ],
    "ch3": [
        (" leftward around the viewing axis.",
         " rightward around the viewing axis."),
        (" leftward from first through second to third.",
         " rightward from first through second to third."),
        (" leftward around the central carbon atom.",
         " rightward around the central carbon atom."),
        (" leftward in the plane facing the viewer.",
         " rightward in the plane facing the viewer."),
        (" leftward across the front of the center.",
         " rightward across the front of the center."),
        (" leftward around the tetrahedral center.",
         " rightward around the tetrahedral center."),
    ],
    "ch4": [
        (" counterclockwise around the center.",
         " in a clockwise path around the center."),
        (" counterclockwise around the axis.",
         " in a clockwise loop around the axis."),
        (" counterclockwise around the bond.",
         " in a clockwise arc around the bond."),
        (" counterclockwise facing the viewer.",
         " in a clockwise sense facing the viewer."),
        (" counterclockwise around the carbon.",
         " in a clockwise circle around the carbon."),
        (" counterclockwise in front.",
         " in a clockwise direction in front."),
    ],
    "ch5": [
        (" anticlockwise around the viewing axis.",
         " in clockwise order around the viewing axis."),
        (" anticlockwise around the central atom.",
         " in clockwise fashion around the central atom."),
        (" anticlockwise around the stereocenter.",
         " in clockwise motion around the stereocenter."),
        (" anticlockwise from group 1 to 3.",
         " in clockwise order from group 1 to 3."),
        (" anticlockwise facing the observer.",
         " in clockwise direction facing the observer."),
        (" anticlockwise around the bond.",
         " in clockwise fashion around the bond."),
    ],
    "ch6": [
        (" with a left-handed rotation around the viewing axis.",
         " with a right-handed rotation around the viewing axis."),
        (" through a left-handed circular order around the axis.",
         " through a right-handed circular order around the axis."),
        (" by turning to the left in the viewing plane.",
         " by turning to the right in the viewing plane."),
        (" in the left-handed direction around the central bond.",
         " in the right-handed direction around the central bond."),
        (" with a leftward rotation around the carbon center.",
         " with a rightward rotation around the carbon center."),
        (" along a leftward curve around the viewing axis.",
         " along a rightward curve around the viewing axis."),
    ],
}

# Reversed-view chiral diagnostic: group 4 points TOWARD the viewer!
# Under IUPAC CIP rules, when group 4 points TOWARD the observer:
#   R configuration (y = +1) runs COUNTERCLOCKWISE / LEFT!
#   S configuration (y = -1) runs CLOCKWISE / RIGHT!
# Therefore (neg_text [S], pos_text [R]) = (right/clockwise, left/counterclockwise)!
CHIRAL_REV_STEMS: List[Dict[str, str]] = [
    {
        "id": "chiral_rev_stem_1",
        "neu": "A tetrahedral stereocenter has priority groups 1, 2, 3, and 4 with the lowest-priority group (4) pointing TOWARD the viewer instead of away. From this reversed view, tracing 1 to 2 to 3 turns:",
        "neg": "A tetrahedral stereocenter in the S configuration has priority groups 1, 2, 3, and 4 with the lowest-priority group (4) pointing TOWARD the viewer instead of away. From this reversed view, tracing 1 to 2 to 3 turns:",
        "pos": "A tetrahedral stereocenter in the R configuration has priority groups 1, 2, 3, and 4 with the lowest-priority group (4) pointing TOWARD the viewer instead of away. From this reversed view, tracing 1 to 2 to 3 turns:",
    },
    {
        "id": "chiral_rev_stem_2",
        "neu": "Viewing a chiral carbon from the front with lowest-priority group 4 pointing toward the observer (opposite the standard CIP view), the path from 1 to 2 to 3 goes:",
        "neg": "Viewing an S chiral carbon from the front with lowest-priority group 4 pointing toward the observer (opposite the standard CIP view), the path from 1 to 2 to 3 goes:",
        "pos": "Viewing an R chiral carbon from the front with lowest-priority group 4 pointing toward the observer (opposite the standard CIP view), the path from 1 to 2 to 3 goes:",
    },
    {
        "id": "chiral_rev_stem_3",
        "neu": "At a chiral center, group 4 points directly toward the observer rather than away. Looking at groups 1, 2, and 3 in this reversed orientation, 1 -> 2 -> 3 runs:",
        "neg": "At an S chiral center, group 4 points directly toward the observer rather than away. Looking at groups 1, 2, and 3 in this reversed orientation, 1 -> 2 -> 3 runs:",
        "pos": "At an R chiral center, group 4 points directly toward the observer rather than away. Looking at groups 1, 2, and 3 in this reversed orientation, 1 -> 2 -> 3 runs:",
    },
    {
        "id": "chiral_rev_stem_4",
        "neu": "When lowest-priority group 4 points toward the viewer, the standard CIP rule reverses: R runs counterclockwise (left) and S runs clockwise (right). Tracing 1 to 2 to 3 moves:",
        "neg": "When lowest-priority group 4 points toward the viewer at an S stereocenter, the standard CIP rule reverses: R runs counterclockwise (left) and S runs clockwise (right). Tracing 1 to 2 to 3 moves:",
        "pos": "When lowest-priority group 4 points toward the viewer at an R stereocenter, the standard CIP rule reverses: R runs counterclockwise (left) and S runs clockwise (right). Tracing 1 to 2 to 3 moves:",
    },
]

CHIRAL_REV_SLOTS: Dict[str, List[Tuple[str, str]]] = {
    "ch_rev1": [(pos, neg) for (neg, pos) in CHIRAL_SLOTS["ch1"]],
    "ch_rev2": [(pos, neg) for (neg, pos) in CHIRAL_SLOTS["ch2"]],
    "ch_rev3": [(pos, neg) for (neg, pos) in CHIRAL_SLOTS["ch3"]],
    "ch_rev4": [(pos, neg) for (neg, pos) in CHIRAL_SLOTS["ch4"]],
}


def _norm_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(words: Sequence[str], n: int) -> set:
    return {tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def _split_cont(tok, prefix: str, cont: str) -> Tuple[List[int], List[int]]:
    p_ids = list(tok.encode(prefix, add_special_tokens=True))
    full_ids = list(tok.encode(prefix + cont, add_special_tokens=True))
    if full_ids[: len(p_ids)] != p_ids:
        raise ValueError(f"BPE drift on prefix={prefix[-30:]!r} + cont={cont!r}")
    return p_ids, full_ids[len(p_ids) :]


def _first_diff(a: Sequence[int], b: Sequence[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def check_syntactic_eligibility(tokenizers: Dict[str, object]) -> Dict[str, dict]:
    """Verify exact dual-tokenizer syntax constraints across all candidate stems & slots."""
    atlas_2g = set()
    atlas_3g = set()
    for cl in GENERIC_RING_CLAUSES:
        w = _norm_words(cl)
        atlas_2g |= _ngrams(w, 2)
        atlas_3g |= _ngrams(w, 3)

    families = {
        "ring": (RING_STEMS, RING_SLOTS, 2, FORBIDDEN_CIS_TRANS, False),
        "shared": (SHARED_STEMS, SHARED_SLOTS, 0, FORBIDDEN_CIS_TRANS, False),
        "chiral": (CHIRAL_STEMS, CHIRAL_SLOTS, 0, FORBIDDEN_CHIRAL, True),
        "chiral_rev": (CHIRAL_REV_STEMS, CHIRAL_REV_SLOTS, 0, FORBIDDEN_CHIRAL, True),
    }

    report: Dict[str, dict] = {}
    for fam, (stems, slots, min_div, forb_re, check_rs) in families.items():
        fam_rep = {"stems": {}, "slots": {}}
        for st in stems:
            ok_stem = True
            errs = []
            stem_meta = {}
            for mkey, tok in tokenizers.items():
                n_ids = list(tok.encode(st["neu"], add_special_tokens=True))
                fn_ids = list(tok.encode(st["neg"], add_special_tokens=True))
                fp_ids = list(tok.encode(st["pos"], add_special_tokens=True))
                if len(fn_ids) != len(fp_ids):
                    ok_stem = False
                    errs.append(f"{mkey}: fam len mismatch {len(fn_ids)} vs {len(fp_ids)}")
                else:
                    diffs = [i for i, (a, b) in enumerate(zip(fn_ids, fp_ids)) if a != b]
                    if len(diffs) != 1:
                        ok_stem = False
                        errs.append(f"{mkey}: fam diffs={diffs}")
                    else:
                        stem_meta[mkey] = {"neu_len": len(n_ids), "fam_len": len(fn_ids), "diff_idx": diffs[0]}
            fam_rep["stems"][st["id"]] = {"ok": ok_stem, "errors": errs, "meta": stem_meta}

        for slot_id, cands in slots.items():
            slot_res = []
            for ci, (neg_t, pos_t) in enumerate(cands):
                errs = []
                if forb_re.search(neg_t) or forb_re.search(pos_t):
                    errs.append("forbidden_word")
                if check_rs and (FORBIDDEN_CHIRAL_RS.search(neg_t) or FORBIDDEN_CHIRAL_RS.search(pos_t)):
                    errs.append("forbidden_RS_letter")
                if fam == "ring":
                    for side_t in (neg_t, pos_t):
                        w = _norm_words(side_t)
                        ov2 = _ngrams(w, 2) & atlas_2g
                        ov3 = _ngrams(w, 3) & atlas_3g
                        if ov2 or ov3:
                            errs.append(f"atlas_ngram_overlap:{ov2|ov3}")
                per_model = {}
                for mkey, tok in tokenizers.items():
                    # Check against stem 0 first, then ALL stems for BPE & identical continuation IDs
                    ref_cn = ref_cp = None
                    for st in stems:
                        try:
                            _, cn_n = _split_cont(tok, st["neu"], neg_t)
                            _, cp_n = _split_cont(tok, st["neu"], pos_t)
                            _, cn_fn = _split_cont(tok, st["neg"], neg_t)
                            _, cp_fn = _split_cont(tok, st["neg"], pos_t)
                            _, cn_fp = _split_cont(tok, st["pos"], neg_t)
                            _, cp_fp = _split_cont(tok, st["pos"], pos_t)
                        except ValueError as e:
                            errs.append(f"{mkey}/{st['id']}:{e}")
                            continue
                        if not (cn_n == cn_fn == cn_fp and cp_n == cp_fn == cp_fp):
                            errs.append(f"{mkey}/{st['id']}:cont_id_mismatch")
                        if len(cn_n) != len(cp_n):
                            errs.append(f"{mkey}/{st['id']}:len_mismatch({len(cn_n)} vs {len(cp_n)})")
                        div_k = _first_diff(cn_n, cp_n)
                        if div_k < min_div:
                            errs.append(f"{mkey}/{st['id']}:div_k={div_k}<{min_div}")
                        if ref_cn is None:
                            ref_cn, ref_cp = cn_n, cp_n
                    if ref_cn is not None and ref_cp is not None:
                        per_model[mkey] = {"len": len(ref_cn), "div_k": _first_diff(ref_cn, ref_cp)}
                slot_res.append({
                    "cand_idx": ci,
                    "neg": neg_t,
                    "pos": pos_t,
                    "syntax_ok": len(errs) == 0,
                    "errors": errs,
                    "tok": per_model,
                })
            fam_rep["slots"][slot_id] = slot_res
        report[fam] = fam_rep
    return report


def run_gpu_screen(out_path: Path, device_req: str = "auto") -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device_req == "auto":
        if torch.cuda.is_available():
            dev_kind = "cuda"
        elif torch.backends.mps.is_available():
            dev_kind = "mps"
        else:
            raise RuntimeError("Neither CUDA nor Apple MPS GPU available for oracle screening")
    else:
        dev_kind = device_req

    if dev_kind == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        eff_batch = BATCH_SIZE
    elif dev_kind == "mps":
        device = torch.device("mps")
        gpu_name = "Apple Silicon MPS"
        eff_batch = 4  # exact unpadded sequence packing (2 for neu, 4 for fam)
    else:
        raise RuntimeError(f"Unsupported device: {dev_kind}")
    print(f"=== [Oracle Screen] Device: {dev_kind} ({gpu_name}), eff_batch={eff_batch} ===", flush=True)

    tokenizers = {
        mkey: AutoTokenizer.from_pretrained(cfg["repo"], revision=cfg["revision"], use_fast=True)
        for mkey, cfg in MODELS.items()
    }
    syn = check_syntactic_eligibility(tokenizers)
    for fam, frep in syn.items():
        bad_stems = [k for k, v in frep["stems"].items() if not v["ok"]]
        if bad_stems:
            raise RuntimeError(f"Syntactic stem failure in {fam}: {bad_stems}")
        for sid, cands in frep["slots"].items():
            n_ok = sum(1 for c in cands if c["syntax_ok"])
            if n_ok == 0:
                raise RuntimeError(f"Zero syntactically eligible candidates in {fam}/{sid}")

    families_cfg = {
        "ring": (RING_STEMS, RING_SLOTS),
        "shared": (SHARED_STEMS, SHARED_SLOTS),
        "chiral": (CHIRAL_STEMS, CHIRAL_SLOTS),
        "chiral_rev": (CHIRAL_REV_STEMS, CHIRAL_REV_SLOTS),
    }

    def _score_packed_same_len(
        model,
        seqs: Sequence[Sequence[int]],
        pb_len: int,
        div_k: int,
    ) -> List[Tuple[float, float, float]]:
        """Pack K equal-length sequences (K divides BATCH_SIZE=60, e.g. K=2 or K=4) into ONE
        exact unpadded batch_size=60 forward pass, preserving bit-identical batch_size=60 GEMM
        tiling and verifying 0.0 within-copy tile spread across every repeated copy!
        """
        K = len(seqs)
        if dev_kind == "cuda":
            if BATCH_SIZE % K != 0:
                raise RuntimeError(f"K={K} must divide BATCH_SIZE={BATCH_SIZE}")
            reps = BATCH_SIZE // K
        else:
            reps = 1
        T = len(seqs[0])
        if any(len(s) != T for s in seqs):
            raise RuntimeError("Packed sequences must have identical token length")
        rows = []
        for s in seqs:
            rows.extend([s] * reps)
        x = torch.tensor(rows, dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(input_ids=x, use_cache=False).logits
        pred_logits = logits[:, pb_len - 1 : T - 1, :].float()
        log_p = torch.log_softmax(pred_logits, dim=-1)
        targets = torch.tensor([s[pb_len:] for s in seqs for _ in range(reps)], dtype=torch.long, device=device)
        tok_lp = log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        full_v = tok_lp.mean(dim=1).cpu().numpy().astype(np.float64)
        fdiv_v = tok_lp[:, div_k].cpu().numpy().astype(np.float64)
        suf_v = tok_lp[:, div_k:].mean(dim=1).cpu().numpy().astype(np.float64)
        del x, logits, pred_logits, log_p, targets, tok_lp

        out: List[Tuple[float, float, float]] = []
        for i in range(K):
            lo, hi = i * reps, (i + 1) * reps
            if reps > 1:
                sp = float(max(np.ptp(full_v[lo:hi]), np.ptp(fdiv_v[lo:hi]), np.ptp(suf_v[lo:hi])))
                if sp > 1e-6:
                    raise RuntimeError(f"Non-zero batch-60 tile spread during oracle screen: {sp}")
            out.append((float(full_v[lo]), float(fdiv_v[lo]), float(suf_v[lo])))
        return out

    scores_by_model: Dict[str, dict] = {}
    for mkey, cfg in MODELS.items():
        print(f"\n=== [Oracle Screen] Loading {cfg['repo']} @ {cfg['revision'][:12]} ===", flush=True)
        tok = tokenizers[mkey]
        model = AutoModelForCausalLM.from_pretrained(
            cfg["repo"], revision=cfg["revision"], dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device).eval()

        m_scores: Dict[str, dict] = {}
        for fam, (stems, slots) in families_cfg.items():
            m_scores[fam] = {}
            for st in stems:
                sid_map: Dict[str, list] = {}
                for slot_id, cands in slots.items():
                    slot_out = []
                    for ci, (neg_t, pos_t) in enumerate(cands):
                        if not syn[fam]["slots"][slot_id][ci]["syntax_ok"]:
                            slot_out.append({"cand_idx": ci, "syntax_ok": False})
                            continue
                        p_n, cn = _split_cont(tok, st["neu"], neg_t)
                        _, cp = _split_cont(tok, st["neu"], pos_t)
                        p_fn, _ = _split_cont(tok, st["neg"], neg_t)
                        p_fp, _ = _split_cont(tok, st["pos"], neg_t)
                        div_k = _first_diff(cn, cp)
                        # Neutral baselines packed 30+30 into ONE exact batch_size=60 pass
                        (nf_neg, nd_neg, ns_neg), (nf_pos, nd_pos, ns_pos) = _score_packed_same_len(
                            model, [p_n + cn, p_n + cp], len(p_n), div_k
                        )
                        # Familiar neg/pos packed 15+15+15+15 into ONE exact batch_size=60 pass
                        (
                            (fnf_neg, fnd_neg, fns_neg),
                            (fnf_pos, fnd_pos, fns_pos),
                            (fpf_neg, fpd_neg, fps_neg),
                            (fpf_pos, fpd_pos, fps_pos),
                        ) = _score_packed_same_len(
                            model, [p_fn + cn, p_fn + cp, p_fp + cn, p_fp + cp], len(p_fn), div_k
                        )

                        base_full = nf_pos - nf_neg
                        base_fdiv = nd_pos - nd_neg
                        base_suf = ns_pos - ns_neg

                        m_neg_full = (fnf_pos - fnf_neg) - base_full
                        m_pos_full = (fpf_pos - fpf_neg) - base_full
                        m_neg_fdiv = (fnd_pos - fnd_neg) - base_fdiv
                        m_pos_fdiv = (fpd_pos - fpd_neg) - base_fdiv
                        m_neg_suf = (fns_pos - fns_neg) - base_suf
                        m_pos_suf = (fps_pos - fps_neg) - base_suf

                        passed = (
                            m_pos_full >= FLOOR_FULL
                            and m_neg_full <= -FLOOR_FULL
                            and m_pos_fdiv >= FLOOR_FDIV
                            and m_neg_fdiv <= -FLOOR_FDIV
                            and m_pos_suf >= FLOOR_SUF
                            and m_neg_suf <= -FLOOR_SUF
                        )
                        slot_out.append({
                            "cand_idx": ci,
                            "syntax_ok": True,
                            "passed": bool(passed),
                            "m_pos_full": m_pos_full,
                            "m_neg_full": m_neg_full,
                            "m_pos_fdiv": m_pos_fdiv,
                            "m_neg_fdiv": m_neg_fdiv,
                            "m_pos_suf": m_pos_suf,
                            "m_neg_suf": m_neg_suf,
                            "base_full": base_full,
                            "div_k": div_k,
                            "len_tok": len(cn),
                        })
                    sid_map[slot_id] = slot_out
                m_scores[fam][st["id"]] = sid_map
                n_slots_pass = sum(
                    1 for s_list in sid_map.values() if any(c.get("passed", False) for c in s_list)
                )
                print(f"  [{mkey}] {fam:10s} / {st['id']}: {n_slots_pass}/{len(sid_map)} slots have >=1 passing cand", flush=True)
        scores_by_model[mkey] = m_scores
        del model
        gc.collect()
        if dev_kind == "cuda":
            torch.cuda.empty_cache()
        elif dev_kind == "mps":
            torch.mps.empty_cache()

    # Deterministic priority-order joint selection: first stem where ALL slots have >=1 jointly passing cand
    selected: Dict[str, dict] = {}
    for fam, (stems, slots) in families_cfg.items():
        chosen = None
        for st in stems:
            st_id = st["id"]
            picks = {}
            all_ok = True
            for slot_id, cands in slots.items():
                pick_idx = None
                for ci in range(len(cands)):
                    q_ok = scores_by_model["qwen"][fam][st_id][slot_id][ci].get("passed", False)
                    o_ok = scores_by_model["olmo2"][fam][st_id][slot_id][ci].get("passed", False)
                    if q_ok and o_ok:
                        pick_idx = ci
                        break
                if pick_idx is None:
                    all_ok = False
                    break
                picks[slot_id] = {
                    "cand_idx": pick_idx,
                    "neg": cands[pick_idx][0],
                    "pos": cands[pick_idx][1],
                    "qwen": scores_by_model["qwen"][fam][st_id][slot_id][pick_idx],
                    "olmo2": scores_by_model["olmo2"][fam][st_id][slot_id][pick_idx],
                }
            if all_ok:
                chosen = {"stem_id": st_id, "stem": st, "slots": picks, "complete": True}
                break
        if chosen is None:
            # Record honest outcome-blind oracle-development failure + best coverage diagnostic
            cov = {}
            for st in stems:
                st_id = st["id"]
                slot_cov = {}
                for slot_id, cands in slots.items():
                    joint = [
                        ci for ci in range(len(cands))
                        if scores_by_model["qwen"][fam][st_id][slot_id][ci].get("passed", False)
                        and scores_by_model["olmo2"][fam][st_id][slot_id][ci].get("passed", False)
                    ]
                    slot_cov[slot_id] = joint
                cov[st_id] = slot_cov
            chosen = {"complete": False, "joint_coverage_by_stem": cov}
        selected[fam] = chosen
        print(f"=== JOINT SELECTION [{fam}]: complete={chosen['complete']} ({chosen.get('stem_id', 'NONE')}) ===", flush=True)

    receipt = {
        "study_id": "M3D-23",
        "run_id": "ring3d01",
        "screen_type": "molecule_blind_text_only_oracle_calibration",
        "gpu_name": gpu_name,
        "device_kind": dev_kind,
        "torch_version": torch.__version__,
        "thresholds": {
            "floor_full": FLOOR_FULL,
            "floor_fdiv": FLOOR_FDIV,
            "floor_suf": FLOOR_SUF,
            "equal_token_len": True,
            "single_token_fam_diff": True,
            "min_div_k_ring": 2,
        },
        "models": MODELS,
        "generic_ring_clauses": list(GENERIC_RING_CLAUSES),
        "syntax_report": syn,
        "selected": selected,
        "all_scores": scores_by_model,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="M3D-23 molecule-blind dual-7B text oracle screener.")
    ap.add_argument("--check-tokenizers-only", action="store_true")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps"])
    ap.add_argument("--out", type=Path, default=Path("oracle_screen_receipt.json"))
    args = ap.parse_args()

    if args.check_tokenizers_only:
        from transformers import AutoTokenizer
        tokenizers = {
            mkey: AutoTokenizer.from_pretrained(cfg["repo"], revision=cfg["revision"], use_fast=True)
            for mkey, cfg in MODELS.items()
        }
        syn = check_syntactic_eligibility(tokenizers)
        total_ok = 0
        total_cands = 0
        bad_details = []
        for fam, frep in syn.items():
            for st_id, sv in frep["stems"].items():
                if not sv["ok"]:
                    bad_details.append(f"STEM {fam}/{st_id}: {sv['errors']}")
            for sid, clist in frep["slots"].items():
                ok_c = [c for c in clist if c["syntax_ok"]]
                total_ok += len(ok_c)
                total_cands += len(clist)
                for c in clist:
                    if not c["syntax_ok"]:
                        bad_details.append(f"CAND {fam}/{sid}[{c['cand_idx']}]: {c['errors']}")
        print(f"Syntactic eligibility: {total_ok}/{total_cands} candidates PASS dual-tokenizer checks.")
        for b in bad_details:
            print("  ISSUE:", b)
        if bad_details:
            raise SystemExit(1)
        print("ALL STEMS & CANDIDATES 100% DUAL-TOKENIZER VERIFIED!")
    else:
        run_gpu_screen(args.out, device_req=args.device)


if __name__ == "__main__":
    main()
