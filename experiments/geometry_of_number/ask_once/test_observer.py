"""Edge logic and tiny parity tables, without generating evaluation cases."""
import unittest
import numpy as np

from . import observer as o


class ObserverTests(unittest.TestCase):
    def test_lines_recovers_small_charts(self):
        ids = np.arange(1, 16)[::-1]
        marks = ((ids[:,None] >> np.arange(5)) & 1)[:,::-1]
        triples = o.lines(marks)
        self.assertEqual(triples.shape,(35,3))
        self.assertTrue((np.bitwise_xor.reduce(ids[triples],axis=1)==0).all())
        self.assertTrue((np.diff(triples,axis=1)>0).all())
        self.assertIsNone(o.lines(np.zeros_like(marks)))
        marks[0,4] = -1
        self.assertIsNone(o.lines(marks))

    def test_decoder_commits_only_on_unanimity(self):
        plan = dict(graph=np.array([[[1,1,0,0],[1,0,1,0],[0,0,1,1],[1,1,1,1]]],bool),
                    target=np.array([0]))
        result = o.decode(plan)
        np.testing.assert_array_equal(result["predictions"][0],[[0,1],[-1,-1],[1,0],[-1,-1]])
        np.testing.assert_array_equal(result["remaining"][0],[[2,2],[2,2],[2,2],[0,4]])
        plan["graph"][:,:,1::2] = False
        np.testing.assert_array_equal(o.decode(plan)["remaining"][0],[[1,1],[0,2],[1,1],[0,2]])

    def test_eligible_choices_and_ties(self):
        plan = dict(graph=np.array([[[1,1,0,0],[1,0,1,0],[0,0,1,1],[1,1,1,1]]],bool),
                    target=np.array([0]), popularity=np.array([[-1,2,3,6]]))
        volts = {"profiles":np.broadcast_to([0.,.25,.04,.25],(3,1,4))}
        votes = o.preferences(plan,volts,volts,volts)
        for label in ("live","frozen","exact","shared"):
            np.testing.assert_array_equal(votes[label],[[False,False,True,False]])
        np.testing.assert_array_equal(votes["balanced"],[[False,True,True,False]])
        np.testing.assert_array_equal(votes["loud"],[[False,True,False,True]])
        np.testing.assert_array_equal(votes["popular"],[[False,False,False,True]])
        np.testing.assert_array_equal(votes["removed"],[[False,True,False,True]])
