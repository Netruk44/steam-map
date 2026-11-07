import unittest
import numpy as np
from bounded_map_math import unit,cosine_distance,euclidean_distance,neighbors,overlap,bootstrap,review_vector,profile

class BoundedMathTests(unittest.TestCase):
 def test_normalization_and_tie_order(self):
  d=cosine_distance([[1,0],[1,0],[0,1]]);self.assertEqual(neighbors(d,[30,10,20],2)[0],[10,20]);self.assertEqual(d[0,0],0)
 def test_map_neighbors_ignore_rotation_translation_scale(self):
  x=np.array([[0,0],[1,0],[0,2],[6,7]],float);rotation=np.array([[0,-1],[1,0]])
  self.assertEqual(neighbors(euclidean_distance(x),[1,2,3,4],2),neighbors(euclidean_distance(3*x@rotation+8),[1,2,3,4],2))
 def test_resampling_whole_review_bundle(self):
  r=review_vector([[1,0],[0,1]],[1,3]);np.testing.assert_allclose(r,unit([1,3]))
  expected=unit(2*r+np.array([1,0]));np.testing.assert_allclose(profile(np.stack([r,[1,0]]),['a','b'],['a','a','b']),expected)
 def test_draws_are_matched_deterministic_and_whole_source(self):
  a=bootstrap(['a','b','c'],45,240,1);self.assertEqual(a,bootstrap(['a','b','c'],45,240,1));self.assertEqual(len(a),3);self.assertTrue(set(a)<={'a','b','c'})
 def test_overlap_and_invalid_mass(self):
  self.assertEqual(overlap([[1,2]],[[2,3]]),[.5])
  with self.assertRaises(ValueError):review_vector([[1,0]],[0])
  with self.assertRaises(ValueError):unit([0,0])
