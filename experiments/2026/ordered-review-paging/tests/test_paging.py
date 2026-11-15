import unittest
import numpy as np
from paging_math import order_snippets,pack,validate_sources,page_weights,coherence


class PagingTests(unittest.TestCase):
    def setUp(self):
        self.cases={'a':{'text':'helloWORLD'},'b':{'text':'different'},'c':{'text':'long'}}
        self.rows=[{'id':'a:0','case_id':'a','start':0,'end':5,'text':'hello','content_tokens':2},
                   {'id':'a:1','case_id':'a','start':5,'end':10,'text':'WORLD','content_tokens':2},
                   {'id':'b:0','case_id':'b','start':0,'end':9,'text':'different','content_tokens':3},
                   {'id':'c:0','case_id':'c','start':0,'end':4,'text':'long','content_tokens':8}]

    def test_reordered_spans_are_lossless_and_oversize_stays_intact(self):
        pages=pack(self.rows,[1,2,0,3],5)
        validate_sources(self.cases,self.rows,pages)
        self.assertEqual(pages[-1]['snippet_ids'],['c:0']);self.assertTrue(pages[-1]['oversize'])
        weights=page_weights(self.rows,pages)
        self.assertAlmostEqual(sum(weights['review_mass_approx']),3)
        self.assertEqual(sum(weights['tokens']),15)

    def test_missing_duplicate_and_changed_source_rejected(self):
        for order in [[0,1,2],[0,0,2,3]]:
            with self.assertRaises(ValueError):pack(self.rows,order,5)
        pages=pack(self.rows,[0,1,2,3],5);pages[0]['body']='changed'
        with self.assertRaises(ValueError):validate_sources(self.cases,self.rows,pages)

    def test_seeded_shuffle_and_pca_ignore_input_enumeration(self):
        vectors=np.array([[1.,0.],[1.,.1],[.1,1.],[-1.,0.]])
        for method in ['shuffle','pca1']:
            a,_=order_snippets(self.rows,vectors,method,0,45)
            reverse=list(reversed(range(4)))
            rows=[self.rows[i] for i in reverse];v=vectors[reverse]
            b,_=order_snippets(rows,v,method,0,45)
            self.assertEqual([self.rows[i]['id'] for i in a],[rows[i]['id'] for i in b])

    def test_coherence_excludes_same_review_and_singletons(self):
        vectors=np.array([[1.,0.],[1.,0.],[0.,1.],[-1.,0.]])
        pages=pack(self.rows,[0,1,2,3],7)
        measured=coherence(self.rows,pages,vectors)
        self.assertEqual(measured['cross_review_pairs'],2)
        self.assertEqual(measured['pair_weighted_mean'],0)
        self.assertIsNone(measured['per_page'][-1])

    def test_flat_pca_has_stable_ties(self):
        order,meta=order_snippets(self.rows,np.ones((4,3)),'pca1',0,1)
        self.assertEqual(order,[0,1,2,3]);self.assertEqual(meta['explained_variance_fraction'],0)
