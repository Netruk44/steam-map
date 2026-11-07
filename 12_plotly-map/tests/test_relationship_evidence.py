import unittest
import numpy as np

from analyze_relationship_evidence import deletion_effects, method_attribution, distinct_pairs, cross_cosines
from bounded_map_math import unit


class RelationshipEvidenceTests(unittest.TestCase):
    def test_deletion_effects_include_renormalization(self):
        reviews=unit(np.array([[1.,0.,0.],[1.,1.,0.],[0.,0.,1.]]))
        other=unit([1.,1.,1.])
        expected=[float(unit(reviews.mean(0))@other-unit(np.delete(reviews,i,axis=0).mean(0))@other) for i in range(len(reviews))]
        np.testing.assert_allclose(deletion_effects(reviews,other),expected,atol=1e-14,rtol=0)

    def test_additive_attribution_closes_and_is_symmetric(self):
        rng=np.random.default_rng(45)
        a,b,c,d=[unit(rng.normal(size=(n,7))) for n in [9,9,5,5]]
        left,right=method_attribution(a,b,c,d)
        swapped_left,swapped_right=method_attribution(c,d,a,b)
        np.testing.assert_allclose(left,swapped_right,atol=1e-14)
        np.testing.assert_allclose(right,swapped_left,atol=1e-14)
        self.assertAlmostEqual(float(left.sum()+right.sum()),float(unit(b.mean(0))@unit(d.mean(0))-unit(a.mean(0))@unit(c.mean(0))))
        zero_a,zero_b=method_attribution(a,a,c,c)
        np.testing.assert_array_equal(zero_a,np.zeros(len(a)))
        np.testing.assert_array_equal(zero_b,np.zeros(len(c)))

    def test_display_matches_keep_source_and_text_diversity(self):
        left=[{'case_id':'a','text':'x'},{'case_id':'a','text':'y'},{'case_id':'b','text':'x'},{'case_id':'c','text':'z'}]
        right=[{'case_id':'d','text':'p'},{'case_id':'e','text':'q'},{'case_id':'f','text':'r'}]
        scores=np.array([[.99,.1,.2],[.9,.98,.3],[.2,.95,.4],[.3,.4,.8]])
        pairs=distinct_pairs(scores,left,right)
        self.assertEqual([(r['left']['case_id'],r['right']['case_id']) for r in pairs],[('a','d'),('c','f')])

    def test_explicit_cosines_match_known_geometry(self):
        v=unit(np.array([[1.,0.],[1.,1.],[-1.,0.]]))
        expected=np.array([[1,2**-.5,-1],[2**-.5,1,-2**-.5],[-1,-2**-.5,1]])
        np.testing.assert_allclose(cross_cosines(v,v),expected,atol=1e-14,rtol=0)
