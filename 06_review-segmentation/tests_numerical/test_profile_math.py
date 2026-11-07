import unittest
import numpy as np
from profile_math import alignment, source_mass, centroid
from split_embedding_math import cosine

class ProfileMathTests(unittest.TestCase):
    def test_capacity_prevents_many_to_one(self):
        score, flow, error = alignment(np.array([[1.,0.],[1.,0.]]), [.5,.5], [.5,.5])
        self.assertAlmostEqual(score,.5); self.assertLess(error,1e-8)
        np.testing.assert_allclose(flow.sum(0),[.5,.5])

    def test_bootstrap_keeps_sections_and_matches_expanded_duplicates(self):
        owners=['a','a','b']; tokens=[1,3,2]; draw=['a','a','b']
        w=source_mass(owners,tokens,draw); np.testing.assert_allclose(w,[1/6,1/2,1/3])
        v=np.array([[1.,0.],[0.,1.],[.6,.8]]); other=np.eye(2)
        score,_,_=alignment(cosine(v,other),w,[.5,.5])
        expanded=v[[0,1,0,1,2]]; ew=[1/12,1/4,1/12,1/4,1/3]
        score2,_,_=alignment(cosine(expanded,other),ew,[.5,.5]); self.assertAlmostEqual(score,score2)
        mean=centroid(np.eye(2),['a','b'],draw); np.testing.assert_allclose(mean,np.array([2,1])/np.sqrt(5))

    def test_unselected_sources_have_zero_mass(self):
        w=source_mass(['a','a','b'],[1,3,2],['b']); np.testing.assert_allclose(w,[0,0,1])
        score,flow,_=alignment(np.eye(3),w,w); self.assertAlmostEqual(score,1); self.assertAlmostEqual(flow[2,2],1)

    def test_invalid_marginals_rejected(self):
        with self.assertRaises(ValueError): alignment(np.eye(2),[1,1],[.5,.5])
        with self.assertRaises(ValueError): source_mass(['a'],[1],['b'])
