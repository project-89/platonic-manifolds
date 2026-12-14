import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from experiments.molecular_2d_matrix.graph import build, nearest, parity, operators
from experiments.molecular_2d_matrix.solver import compile_ops, Ops, solve
from experiments.molecular_2d_solvers.iterative import solve as reference


class TestMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.graph = root / "graph.so"
        build(cls.graph)
        compile_ops(root / "ops.so")
        cls.ops = Ops(root / "ops.so", 2)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_exact_neighbors_and_sparse_product(self):
        rng = np.random.default_rng(27)
        bits = rng.integers(256, size=(261, 536), dtype=np.uint8)
        desc = rng.normal(size=(len(bits), 15))
        j, w, _ = nearest(self.graph, bits, desc, 250, 2)
        self.assertLess(parity(bits, desc, 250, j, w), 1e-14)
        k, _ = operators(j, w, 250)
        z = rng.standard_normal((250, 64), dtype="f")
        np.testing.assert_allclose(self.ops.apply(k,z), k@z, atol=2e-6)

    def test_capital_against_double_reference(self):
        from experiments.molecular_2d_matrix.solver import SEED
        n, d = 300, 32
        a = np.random.default_rng(42).random((n,n))
        k = csr_matrix((a+a.T)/n, dtype="f")
        x = np.random.default_rng(SEED+1).standard_normal((n,2048),dtype="f")[:,:d].copy()
        for _ in range(2):
            x += self.ops.apply(k,x)
        expected, _ = reference(k, x, method="lbfgs", caps=(3,), p=.5)[3]
        actual, stats = solve(k,d,self.ops,3)
        self.assertEqual(len(stats["trace"]), 4)
        np.testing.assert_allclose(actual, expected, atol=2e-5)
        np.testing.assert_allclose(np.linalg.norm(actual,axis=1),1,atol=2e-6)

    def test_secular_solution(self):
        rng = np.random.default_rng(24)
        spectrum = rng.random(16)
        pull = rng.normal(size=(64,16))
        q = self.ops.insert(spectrum,pull)
        delta = pull-q*spectrum
        mu = (q*delta).sum(1)
        self.assertTrue(np.all(mu+spectrum.min()>0))
        np.testing.assert_allclose(delta, mu[:,None]*q,atol=2e-6)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
