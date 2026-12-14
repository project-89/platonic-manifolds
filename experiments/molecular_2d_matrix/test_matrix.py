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

    def test_live_query_scope(self):
        from experiments.molecular_2d_matrix.insertion import diagonalize, settle
        rng = np.random.default_rng(12)
        z = rng.standard_normal((120,160),dtype="f")
        z /= np.linalg.norm(z,axis=1,keepdims=True)
        anchors,e = diagonalize(z,5.)
        self.assertEqual(anchors.shape, (120,120))
        j = np.stack([rng.choice(120,25,replace=False) for _ in range(11)])
        w = rng.random((11,25))*.08
        q,f,motion = settle(anchors,j,w,e,self.ops)
        single,sfix,_ = settle(anchors,j[:1],w[:1],e,self.ops)
        np.testing.assert_array_equal(q[:1],single)
        np.testing.assert_array_equal(f[:1],sfix)
        self.assertGreater(motion,0)
        self.assertGreater(np.linalg.norm(q-f),0)

    def test_rank_and_rotation(self):
        from experiments.molecular_2d_matrix.views import chart, rotate, score, unit
        rng = np.random.default_rng(47)
        for n,d in [(76,12),(32,40)]:
            data = rng.standard_normal((n+5,d))
            train, q, norms, rank = chart(data[:n],data[n:],32)
            self.assertEqual(rank, min(n-1,d))
            a = unit(train[:,:10])
            x = unit(q[:,:10])
            rot,_ = rotate(a,a)
            np.testing.assert_allclose(rot,np.eye(10),atol=2e-6)
            ahead,tied,cos = score(x,x)
            self.assertTrue(np.all(ahead==0) and np.all(tied==1))
            np.testing.assert_allclose(cos,1,atol=2e-6)
            self.assertTrue(np.all(np.linalg.norm(q/norms,axis=1)<1.00001))

    def test_unrotated_control(self):
        from experiments.molecular_2d_matrix.views import geometry, unit
        rng = np.random.default_rng(81)
        x = unit(rng.normal(size=(64,31)))
        a = unit(rng.normal(size=(64,11)))
        g = geometry(x,x,(x@x.T,a@a.T))
        self.assertAlmostEqual(g["cka"],1.)
        self.assertAlmostEqual(g["gap"],0.)
        self.assertAlmostEqual(g["residual"],0.)

    def test_synthetic_evaluation(self):
        from experiments.molecular_2d_matrix.study import evaluate
        from experiments.molecular_2d_matrix.views import unit
        rng = np.random.default_rng(21)
        x = unit(rng.standard_normal((250,128),dtype="f"))
        t = unit(rng.standard_normal((250,128),dtype="f"))
        texts = dict(fake=dict(real=(x[:200],x[200:]), tokens=(t[:200],t[200:]),
                               nuisance=(t[200:]@t[200:].T,np.ones((50,50))+x[200:]@x[200:].T)))
        metrics, raw = evaluate("fake",(x[:200],x[200:],x[200:],1.),texts,200,128,{})
        self.assertTrue(np.all(raw["200/128/live"][0]==0))
        self.assertTrue(np.mean(raw["200/128/shuffle"][0])>5)
        self.assertEqual(metrics['test'],50)
