import contextlib
import io
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clustering
import cluster
import cluster_diagnostics
import neighbors


class SphericalTests(unittest.TestCase):
    def test_objective_monotonicity_direct_assignments_and_duplicate_frequency(self):
        x = np.asarray([[1., 0]]*6 + [[0., 1]]*2)
        labels, info, restarts = clustering.spherical_kmeans(x, 2)
        np.testing.assert_array_equal(np.bincount(labels), [6,2])
        self.assertAlmostEqual(info["objective"], 8)
        self.assertTrue(info["direct_assignment_verified"])
        self.assertGreater(info["converged_starts"], 0)
        self.assertTrue(any(trial["status"]=="empty_cluster" for trial in info["restarts"]))
        for trial in info["restarts"]:
            self.assertTrue(np.all(np.diff(trial["objective_history"]) >= -1e-8))
        self.assertEqual(len(restarts), info["converged_starts"])
        again, other, _ = clustering.spherical_kmeans(x, 2)
        np.testing.assert_array_equal(labels,again)
        self.assertEqual(info,other)

    def test_normalized_directions_for_assignment_raw_means_for_pooling(self):
        x=neighbors.unit_vectors(np.asarray([[1.,0], [.7,.3], [.1,1], [0,1], [.8,.2], [.2,.8]]))
        labels, info, _=clustering.spherical_kmeans(x,2)
        means,counts,_,_=clustering.cluster_statistics(x,labels,list(range(1,len(x)+1)))
        self.assertTrue(np.any(np.linalg.norm(means,axis=1)<.9999))
        expected=x.sum(axis=0); expected/=np.linalg.norm(expected)
        np.testing.assert_allclose(clustering.mixture(means,counts,1),expected,atol=1e-7)
        scores=np.einsum('ij,kj->ik',x,neighbors.unit_vectors(means),optimize=False)
        self.assertTrue(np.all(scores.max(axis=1)-scores[np.arange(len(x)),labels]<1e-9))
        self.assertAlmostEqual(scores[np.arange(len(x)),labels].sum(),info['objective'])

    def test_invalid_starts_are_discarded_without_forcing_balance(self):
        labels, info, restarts=clustering.spherical_kmeans(np.ones((8,3)),2,seeds=range(3))
        self.assertIsNone(labels)
        self.assertEqual(info['converged_starts'],0)
        self.assertTrue(all(trial['status']=='empty_cluster' for trial in info['restarts']))
        self.assertEqual(restarts.shape,(0,8))
        random=neighbors.unit_vectors(np.random.default_rng(42).normal(size=(50,8)))
        labels, info, _=clustering.spherical_kmeans(random,4,seeds=[0],max_iterations=1)
        self.assertIsNone(labels)
        self.assertEqual(info['restarts'][0]['status'],'iteration_limit')

    def test_k1_is_a_valid_spherical_outcome(self):
        labels,info,_=clustering.spherical_kmeans(np.asarray([[1.,0],[0.,1],[1.,0]]),1)
        np.testing.assert_array_equal(labels,[0,0,0])
        self.assertEqual(info['converged_starts'],10)

    def test_ward_uses_euclidean_distance_on_unit_vectors(self):
        x=neighbors.unit_vectors(np.random.default_rng(4).normal(size=(12,5)))
        grid, tree=clustering.cluster_grid(x,[2,4],min_reviews=2,min_cluster_size=1,min_silhouette=-1,backend='ward')
        expected=linkage(pdist(x,metric='euclidean'),method='ward')
        np.testing.assert_allclose(tree,expected)
        for k in [2,4]:
            labels=clustering.canonical_labels(cut_tree(expected,n_clusters=[k]).ravel().astype(np.int64))
            np.testing.assert_array_equal(grid[k]['proposed_labels'],labels)

    def test_algorithm_names_do_not_collide(self):
        names={clustering.method_name(4,.75,backend) for backend in clustering.BACKENDS}
        self.assertEqual(len(names),3)
        self.assertNotIn(clustering.method_name(4,.75),names)

    def test_evidence_reports_lengths_duplicates_votes_and_margins(self):
        args=type('Args',(),dict(all_small=8,representatives=3,boundary_reviews=1,random_reviews=2,seed=42,min_cluster_size=3))()
        x=np.asarray([[1.,0],[1.,0],[0.,1],[0.,1]])
        summaries=cluster_diagnostics.describe_partition(x,np.asarray([10,11,12,13]),np.asarray([0,0,1,1]),args,[1,2,'proposed'])
        metadata={10:{'characters':20,'voted_up':True,'text_sha256':'same'},11:{'characters':20,'voted_up':True,'text_sha256':'same'},
                  12:{'characters':100,'voted_up':False,'text_sha256':'other'},13:{'characters':50,'voted_up':None,'text_sha256':'third'}}
        cluster_diagnostics.annotate_evidence(summaries,metadata)
        self.assertEqual(summaries[0]['count'],2)
        self.assertEqual(len(summaries[0]['examples']),2)
        self.assertEqual(len(summaries[0]['display_examples']),1)
        self.assertEqual(summaries[0]['display_examples'][0]['multiplicity'],2)
        self.assertEqual(summaries[0]['length_quantiles'][2],20)
        self.assertEqual(summaries[0]['recommended_fraction'],1)
        self.assertEqual(summaries[0]['assignment_margin_quantiles'][2],1)

    def test_cli_backends_and_proposal_only(self):
        args=cluster.parse_args(['--input','unused','--backend','spherical-kmeans','--proposal-only','--clusters','2','4'])
        self.assertEqual(args.backend,'spherical-kmeans')
        self.assertTrue(args.proposal_only)
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            cluster.parse_args(['--input','unused','--seed','-1'])


if __name__=='__main__':unittest.main()
