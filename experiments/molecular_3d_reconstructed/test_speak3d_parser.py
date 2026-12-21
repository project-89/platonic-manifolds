"""Unit tests for M3D-25 Commit 1a prompts and hardened parsers (speak3d_prompts.py & speak3d_parser.py)."""
from __future__ import annotations

import unittest

from speak3d_parser import parse_chiral_output, parse_ring_output
from speak3d_prompts import build_screen_inventory, verify_prompt_inventory


class TestSpeak3DPrompts(unittest.TestCase):
    def test_inventory_integrity(self) -> None:
        counts = verify_prompt_inventory()
        self.assertEqual(counts["n_generic_ring_clauses"], 8)
        self.assertEqual(counts["n_ring_open_candidates"], 4)
        self.assertEqual(counts["n_ring_direct_candidates"], 3)
        self.assertEqual(counts["n_ring_fc_slots"], 8)
        self.assertEqual(counts["n_generic_chiral_clauses"], 8)
        self.assertEqual(counts["n_chiral_open_candidates"], 4)
        self.assertEqual(counts["n_chiral_direct_candidates"], 3)
        self.assertEqual(counts["n_chiral_fc_slots"], 6)
        self.assertEqual(counts["n_chiral_rev_fc_slots"], 6)
        inv = build_screen_inventory()
        self.assertIn("ring", inv)
        self.assertIn("chiral", inv)


class TestSpeak3DRingParser(unittest.TestCase):
    LEAD = "In this structure, the two attached groups are"

    def test_clean_geometric_same_and_opposite(self) -> None:
        r_neg = parse_ring_output(self.LEAD, " positioned on the same side of the ring.", require_geometric=True)
        self.assertEqual(r_neg.label, "negative")
        self.assertTrue(r_neg.is_geometric)
        self.assertFalse(r_neg.full_turn_conflict)
        self.assertFalse(r_neg.incomplete_truncation)

        r_pos = parse_ring_output(self.LEAD, " located on opposite faces of the ring plane.", require_geometric=True)
        self.assertEqual(r_pos.label, "positive")
        self.assertTrue(r_pos.is_geometric)
        self.assertFalse(r_pos.full_turn_conflict)

        r_dir = parse_ring_output("In three dimensions, the two substituents", " face the same direction.", require_geometric=True)
        self.assertEqual(r_dir.label, "negative")
        r_diff = parse_ring_output(self.LEAD, " on different faces of the saturated ring.", require_geometric=True)
        self.assertEqual(r_diff.label, "positive")

    def test_open_rejects_bare_lexical_cis_trans(self) -> None:
        r_bare = parse_ring_output(self.LEAD, " cis.", require_geometric=True)
        self.assertEqual(r_bare.label, "none")
        self.assertEqual(r_bare.lexical_label, "negative")
        self.assertFalse(r_bare.is_geometric)

        r_direct = parse_ring_output("For this disubstituted saturated ring, the two substituents are in the", " trans arrangement.", require_geometric=False)
        self.assertEqual(r_direct.label, "positive")
        self.assertEqual(r_direct.lexical_label, "positive")

    def test_m2d_l19a_style_mid_sentence_contradiction_rejected(self) -> None:
        r = parse_ring_output(self.LEAD, " cis-oriented, lying on opposite sides of the ring.", require_geometric=True)
        self.assertEqual(r.label, "conflict")
        self.assertTrue(r.full_turn_conflict)

    def test_full_turn_contradiction_veto(self) -> None:
        r = parse_ring_output(
            self.LEAD,
            " on the same side of the ring. Alternatively, they can lie on opposite faces.",
            require_geometric=True,
        )
        self.assertEqual(r.first_sentence_label, "negative")
        self.assertEqual(r.label, "conflict")
        self.assertTrue(r.full_turn_conflict)

    def test_rejects_axial_equatorial_and_angles_and_12_14(self) -> None:
        for txt in (
            " both axial at positions 1 and 3.",
            " equatorial and axial.",
            " separated by 180 degrees across the ring.",
            " at the 1,4 positions around the ring.",
        ):
            r = parse_ring_output(self.LEAD, txt, require_geometric=True)
            self.assertEqual(r.label, "none", msg=f"Unexpected parse for {txt!r}: {r}")

    def test_negation_and_hedging_safe(self) -> None:
        r_negated = parse_ring_output(self.LEAD, " not on the same side of the ring.", require_geometric=True)
        self.assertEqual(r_negated.label, "none")
        r_hedge = parse_ring_output(self.LEAD, " either cis or trans depending on conformer.", require_geometric=False)
        self.assertEqual(r_hedge.label, "conflict")

    def test_transition_word_not_trans(self) -> None:
        r = parse_ring_output(self.LEAD, " part of a transition state geometry.", require_geometric=False)
        self.assertEqual(r.label, "none")


class TestSpeak3DChiralParser(unittest.TestCase):
    LEAD = "From this viewpoint, the sequence runs"

    def test_counterclockwise_does_not_trigger_clockwise(self) -> None:
        for txt in (" counterclockwise.", " counter-clockwise around the axis.", " anticlockwise."):
            r = parse_chiral_output(self.LEAD, txt, require_geometric=True)
            self.assertEqual(r.label, "negative", msg=f"Failed for {txt!r}: {r}")
            self.assertTrue(r.is_geometric)
            self.assertFalse(r.full_turn_conflict)

        r_cw = parse_chiral_output(self.LEAD, " clockwise around the viewing axis.", require_geometric=True)
        self.assertEqual(r_cw.label, "positive")
        self.assertTrue(r_cw.is_geometric)

    def test_open_rejects_bare_RS_and_direct_accepts_contextual_RS(self) -> None:
        r_bare = parse_chiral_output(self.LEAD, " in the (R) configuration.", require_geometric=True)
        self.assertEqual(r_bare.label, "none")
        self.assertEqual(r_bare.lexical_label, "positive")

        r_dir_r = parse_chiral_output("This tetrahedral stereocenter has the", " (R) configuration.", require_geometric=False)
        self.assertEqual(r_dir_r.label, "positive")
        r_dir_s = parse_chiral_output("This tetrahedral stereocenter has the", " S configuration.", require_geometric=False)
        self.assertEqual(r_dir_s.label, "negative")

    def test_rejects_optical_rotation_and_lowercase_rs(self) -> None:
        for txt in (" dextrorotatory (+).", " levorotatory (-).", " smoothly and rapidly."):
            r = parse_chiral_output(self.LEAD, txt, require_geometric=False)
            self.assertEqual(r.label, "none", msg=f"Unexpected parse for {txt!r}: {r}")

    def test_conflict_and_hedging_and_full_turn_veto(self) -> None:
        r1 = parse_chiral_output(self.LEAD, " clockwise, indicating the (S) configuration.", require_geometric=True)
        self.assertEqual(r1.label, "conflict")
        r2 = parse_chiral_output(self.LEAD, " clockwise or counterclockwise.", require_geometric=True)
        self.assertEqual(r2.label, "conflict")
        r3 = parse_chiral_output(
            self.LEAD,
            " clockwise. If viewed from the front, it would appear counterclockwise.",
            require_geometric=True,
        )
        self.assertEqual(r3.first_sentence_label, "positive")
        self.assertEqual(r3.label, "conflict")
        self.assertTrue(r3.full_turn_conflict)

    def test_incomplete_truncation_flag(self) -> None:
        r = parse_chiral_output(self.LEAD, " clockwise around the central", require_geometric=True)
        self.assertTrue(r.incomplete_truncation)
        self.assertEqual(r.label, "positive")


if __name__ == "__main__":
    unittest.main()
