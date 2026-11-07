import unittest
import numpy as np
from length_math import unit,mm,moments,leace_factors,game_review_weights,transform,fit_corrections,ridge_fit,ridge_predict,scores


class LengthCorrectionTests(unittest.TestCase):
    def test_review_and_game_mass_conserved(self):
        apps=np.array([1,1,1,2]);cases=['a','a','b','c'];tokens=np.array([1.,3.,2.,20.])
        w=game_review_weights(apps,cases,tokens)
        np.testing.assert_allclose(w,[.0625,.1875,.25,.5])

    def test_leace_closes_covariance_preserves_mean_is_idempotent(self):
        rng=np.random.default_rng(45);x=rng.normal(size=(200,7));z=np.stack([x[:,0]+x[:,1],x[:,2]-x[:,3]],axis=1);w=np.ones(200)/200
        mx,mz,cov,cross=moments(x,z,w);left,right,audit=leace_factors(cov,cross)
        corrected=x-mm(mm(x-mx,right),left.T)
        np.testing.assert_allclose(corrected.mean(0),x.mean(0),atol=1e-12)
        np.testing.assert_allclose(moments(corrected,z,w)[3],0,atol=1e-12)
        np.testing.assert_allclose(corrected-mm(mm(corrected-mx,right),left.T),corrected,atol=1e-12)
        self.assertEqual(audit['rank'],2)

    def test_normalization_can_reintroduce_erased_information(self):
        x=np.array([[-.8,.6],[.8,.6],[-.6,.8],[.6,.8]]);tokens=np.array([1.,1.,10.,10.]);w=np.ones(4)/4
        fit={'kind':'projection','mean':x.mean(0),'left':np.array([[0.],[1.]]),'right':np.array([[0.],[1.]]),'alpha':1.}
        raw=transform(x,tokens,fit,False);normalized=transform(x,tokens,fit)
        np.testing.assert_allclose(moments(raw,tokens[:,None],w)[3],0,atol=1e-12)
        self.assertGreater(np.linalg.norm(moments(normalized,tokens[:,None],w)[3]),.01)

    def test_all_transforms_are_finite_and_partial_projection_is_between(self):
        rng=np.random.default_rng(7);tokens=rng.integers(1,300,size=300).astype(float);x=unit(rng.normal(size=(300,9)));w=np.ones(300)/300
        fits=fit_corrections(x,tokens,w,np.repeat([1,2,3],100))
        for fit in fits.values():
            corrected=transform(x,tokens,fit);np.testing.assert_allclose(np.linalg.norm(corrected,axis=1),1,atol=1e-12)
        half=transform(x,tokens,fits['length_half'],False);full=transform(x,tokens,fits['length_full'],False)
        np.testing.assert_allclose(half,(x+full)/2,atol=1e-12)

    def test_refitted_probe_generalizes_known_linear_signal(self):
        rng=np.random.default_rng(45);x=rng.normal(size=(400,8));y=2*x[:,0]-x[:,1]+.01*rng.normal(size=400)
        fit=ridge_fit(x[:200],y[:200],np.ones(200));prediction=ridge_predict(x[200:],fit)
        self.assertGreater(scores(y[200:],prediction,np.ones(200))['r2'],.99)

    def test_malformed_vectors_rejected(self):
        for x in [np.zeros((2,3)),np.array([[1.,np.nan]])]:
            with self.assertRaises(ValueError):unit(x)
