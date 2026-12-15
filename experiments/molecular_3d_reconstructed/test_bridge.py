"""Unit and integration checks. No language inputs or held-out outcome scoring."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from .adapter import (ELEMENTS, EXPORT, K_GRID, FormFactors, debye_density,
                      digest, EXPORT_SHA)
from .coverage import _conformer, select_panel, v1
from .pilot import check_legacy, contrasts


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = FormFactors()

    def test_digest_and_sidecar(self):
        self.assertEqual(digest(EXPORT), EXPORT_SHA)
        with patch.object(Path, "read_text", return_value="bad digest"):
            with self.assertRaisesRegex(ValueError, "sidecar"):
                FormFactors()
        with patch.object(Path, "read_bytes", return_value=b"changed"):
            with self.assertRaisesRegex(ValueError, "Export"):
                FormFactors()

    def test_order_repeats_and_isolation(self):
        z = [53, 1, 6, 1, 53]
        fk, f0 = self.table.atomic_form_factors(z)
        self.assertEqual(fk.shape, (5, 24))
        np.testing.assert_allclose(f0, z, atol=1e-9, rtol=0)
        np.testing.assert_array_equal(fk[0], fk[4])
        np.testing.assert_array_equal(fk[1], fk[3])
        fk[0] = 0
        np.testing.assert_array_equal(fk[4], self.table.atomic_form_factors([53])[0][0])

    def test_refuse_unknown_and_off_grid(self):
        for z in ([], [6, 2], [1.5], [[6]], [0], [-1]):
            with self.assertRaises(ValueError):
                self.table.atomic_form_factors(z)
        for k in (K_GRID[::-1], K_GRID / (4 * np.pi), v1.K_GRID_CH):
            with self.assertRaises(ValueError):
                self.table.atomic_form_factors([1], k)
        with self.assertRaises(ValueError):
            self.table.atomic_form_factors([1], arm="automatic")

    def test_wk95_and_hydrogen(self):
        check_legacy(self.table)
        values = [self.table.atomic_form_factors([1, 6], arm=arm)[0]
                  for arm in ("wk95_free", "wk95_hiso", "wk95_bonded")]
        for i, a in enumerate(values):
            for b in values[:i]:
                self.assertFalse(np.array_equal(a[0], b[0]))
                np.testing.assert_array_equal(a[1], b[1])

    def test_shape_permutation(self):
        z = list(ELEMENTS)
        permuted, f0 = self.table.atomic_form_factors(z, arm="permuted")
        base, base0 = self.table.atomic_form_factors(z[1:] + z[:1])
        np.testing.assert_array_equal(f0, z)
        np.testing.assert_allclose(permuted / f0[:, None], base / base0[:, None], rtol=1e-15)

    def test_debye_self_and_pair_terms(self):
        fk, f0 = self.table.atomic_form_factors([1, 1])
        d = np.array([[0., .74], [.74, 0.]])
        raw = debye_density(d, fk, f0)["P_rho_raw"]
        x = .74 * K_GRID
        ref = .5 * (fk[0] / f0[0])**2 * (1 + np.sin(x) / x)
        np.testing.assert_allclose(raw, ref, rtol=1e-14)
        np.testing.assert_allclose(debye_density(d * 0, fk, f0)["P_rho_raw"],
                                   (fk[0] / f0[0])**2, rtol=1e-14)

    def test_debye_permutation_and_legacy(self):
        xyz = np.array([[0., 0., 0.], [1., 0., 0.], [-.3, -.8, .1]])
        d = np.linalg.norm(xyz[:, None] - xyz, axis=-1)
        z = np.array([8, 1, 1])
        charges = np.array([-.8, .4, .4])
        for arm in ("wk95_free", "wk95_bonded"):
            ref = v1.compute_debye_blocks_v1(d, z, charges, free_atom_h=arm == "wk95_free")
            for p in ([0, 1, 2], [2, 0, 1]):
                out = debye_density(d[np.ix_(p, p)], *self.table.atomic_form_factors(z[p], arm=arm))
                np.testing.assert_allclose(out["D1_log"], ref["D1_log"], atol=1e-13, rtol=0)

    def test_panel_ignores_status_and_no_replacement(self):
        rows = [dict(symbols=[s], status="missing") for s in ELEMENTS.values()]
        rows.append(dict(symbols=["I"], status="ok"))
        self.assertEqual(select_panel(rows, range(11)), list(reversed(range(10))))
        with self.assertRaisesRegex(ValueError, "missing conformer"):
            _conformer({}, None, {})
        with self.assertRaisesRegex(ValueError, "ChEMBL"):
            _conformer({"chembl_id": "A"}, {"chembl_id": "B"}, {})
        with self.assertRaisesRegex(ValueError, "IK14"):
            _conformer({"chembl_id": "A", "ik14": "X"}, {"chembl_id": "A"}, {"parent_ik14": "Y"})

    def test_resolution_uses_larger_within_arm_change(self):
        power = {arm: np.zeros(24) for arm in self.table.arms}
        for arm in ("frozen", "frozen_seed1", "frozen_degree6", "frozen_radius42"):
            power[arm] += 1
        power["frozen_seed1"] += 2
        values = contrasts(dict(log_power=power, graph_log_power={}))
        self.assertEqual(values["margin"], -1.)


if __name__ == "__main__":
    unittest.main()
