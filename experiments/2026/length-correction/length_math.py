"""Weighted length-nuisance corrections and independently refitted length probes."""
import numpy as np
from scipy import linalg
from scipy.linalg.blas import dgemm


def mm(a,b):
    value=dgemm(1.,np.asarray(a,dtype=float),np.asarray(b,dtype=float))
    if not np.isfinite(value).all():raise ValueError('Non-finite matrix product')
    return value


def unit(x):
    x=np.asarray(x,dtype=float);norm=np.sqrt(np.einsum('...d,...d->...',x,x,optimize=False))
    if not np.isfinite(x).all() or np.any(norm<=1e-12):raise ValueError('Degenerate representation')
    return x/np.expand_dims(norm,-1)


def mean(x,w):return np.einsum('n,nd->d',w/w.sum(),x,optimize=False)


def moments(x,z,w):
    w=np.asarray(w,float);w=w/w.sum();mx=mean(x,w);mz=mean(z,w)
    xc=x-mx;zc=z-mz
    return mx,mz,mm((xc*w[:,None]).T,xc),mm((xc*w[:,None]).T,zc)


def game_review_weights(apps,cases,tokens):
    totals={};counts={}
    for app,cid,t in zip(apps,cases,tokens):totals[cid]=totals.get(cid,0)+t;counts.setdefault(int(app),set()).add(cid)
    if any(v<=0 for v in totals.values()):raise ValueError('Zero review mass')
    weights=np.array([t/totals[cid]/len(counts[int(app)])/len(counts) for app,cid,t in zip(apps,cases,tokens)],float)
    if not np.isclose(weights.sum(),1):raise ValueError('Invalid source weights')
    return weights


def within_moments(x,y,w,apps):
    xc=x.copy();yc=y.copy()
    for app in sorted(set(apps)):
        mask=apps==app;xc[mask]-=mean(x[mask],w[mask]);yc[mask]-=float(np.average(y[mask],weights=w[mask]))
    c=np.einsum('n,nd,n->d',w/w.sum(),xc,yc,optimize=False)
    var=float(np.average(yc*yc,weights=w))
    if var<=1e-12 or np.linalg.norm(c)<=1e-12:raise ValueError('No within-game length variation')
    return c,var


def leace_factors(cov,cross):
    """Unregularized weighted LEACE; explicit eigentolerance, no shrinkage/trace mixing."""
    values,basis=linalg.eigh((cov+cov.T)/2,check_finite=True)
    tol=max(values[-1],0)*len(values)*np.finfo(float).eps
    keep=values>tol;v=basis[:,keep];s=values[keep]
    whitened=mm(v.T,cross)/np.sqrt(s)[:,None]
    u,singular,_=linalg.svd(whitened,full_matrices=False,check_finite=True)
    mask=singular>max(float(singular.max(initial=0)),1e-30)*1e-10
    u=u[:,mask]
    left=mm(v,np.sqrt(s)[:,None]*u);right=mm(v,u/np.sqrt(s)[:,None])
    residual=cross-mm(left,mm(right.T,cross))
    relative=float(np.linalg.norm(residual)/max(np.linalg.norm(cross),1e-30))
    if relative>1e-6:raise ValueError('LEACE cross-covariance did not close')
    return left,right,{'rank':int(mask.sum()),'covariance_rank':int(keep.sum()),'eigenvalue_cutoff':float(tol),'relative_covariance_residual':relative}


def fit_corrections(x,tokens,w,apps):
    y=np.log1p(tokens);mx=mean(x,w);c,var=within_moments(x,y,w,apps);d=c/np.linalg.norm(c)
    _,mz,cov,cross=moments(x,y[:,None],w)
    left,right,audit=leace_factors(cov,cross)
    bins=np.eye(4)[np.digitize(tokens,[8,32,128],right=True)]
    _,_,_,crossbins=moments(x,bins,w);lb,rb,auditbins=leace_factors(cov,crossbins)
    rng=np.random.default_rng(45);q,_=linalg.qr(rng.normal(size=(x.shape[1],3)),mode='economic')
    common={'mean':mx,'label_mean':float(mz[0])}
    return {
        'raw':{**common,'kind':'raw'},
        'random_rank1':{**common,'kind':'projection','left':q[:,:1],'right':q[:,:1],'alpha':1.},
        'random_rank3':{**common,'kind':'projection','left':q,'right':q,'alpha':1.},
        'length_half':{**common,'kind':'projection','left':d[:,None],'right':d[:,None],'alpha':.5},
        'length_full':{**common,'kind':'projection','left':d[:,None],'right':d[:,None],'alpha':1.},
        'length_regression':{**common,'kind':'regression','beta':c/var},
        'leace_log':{**common,'kind':'projection','left':left,'right':right,'alpha':1.,'audit':audit},
        'leace_bins':{**common,'kind':'projection','left':lb,'right':rb,'alpha':1.,'audit':auditbins},
    }


def transform(x,tokens,fit,normalize=True):
    if fit['kind']=='raw':result=np.asarray(x,float).copy()
    elif fit['kind']=='regression':result=x-(np.log1p(tokens)-fit['label_mean'])[:,None]*fit['beta']
    else:result=x-fit['alpha']*mm(mm(x-fit['mean'],fit['right']),fit['left'].T)
    if not np.isfinite(result).all():raise ValueError('Non-finite correction')
    return unit(result) if normalize else result


def ridge_fit(x,y,w,penalty=1e-3):
    mx,mz,cov,cross=moments(x,y[:,None],w)
    beta=ridge_solutions(cov,cross,[penalty])[penalty][:,0]
    return {'mean':mx,'target_mean':float(mz[0]),'beta':beta,'penalty':penalty}


def ridge_solutions(cov,cross,penalties):
    cov=(cov+cov.T)/2;values,basis=linalg.eigh(cov,check_finite=True)
    if values[0]<-1e-8*max(values[-1],1e-30):raise ValueError('Covariance is not PSD')
    values=np.maximum(values,0);projected=mm(basis.T,cross);solutions={}
    for penalty in penalties:
        if penalty<=0:raise ValueError('Ridge penalty must be positive')
        beta=mm(basis,projected/(values+penalty)[:,None])
        residual=mm(cov,beta)+penalty*beta-cross
        if np.linalg.norm(residual)>1e-7*max(np.linalg.norm(cross),1e-30):raise ValueError('Ridge equation residual failed')
        solutions[penalty]=beta
    return solutions


def ridge_predict(x,fit):return np.einsum('nd,d->n',x-fit['mean'],fit['beta'],optimize=False)+fit['target_mean']


def scores(y,prediction,w):
    w=w/w.sum();ym=float(np.average(y,weights=w));pm=float(np.average(prediction,weights=w))
    variance=float(np.average((y-ym)**2,weights=w));error=float(np.average((y-prediction)**2,weights=w))
    covariance=float(np.average((y-ym)*(prediction-pm),weights=w));pv=float(np.average((prediction-pm)**2,weights=w))
    return {'r2':1-error/variance if variance>0 else None,'rmse_log_tokens':float(np.sqrt(error)),
            'weighted_correlation':covariance/np.sqrt(variance*pv) if variance*pv>1e-20 else None,'occurrences':len(y)}


def rff_fit(x,w):
    rng=np.random.default_rng(453);indices=rng.choice(len(x),size=min(len(x),512),replace=False)
    selected=x[indices];dist=np.maximum(np.sum(selected*selected,axis=1)[:,None]+np.sum(selected*selected,axis=1)[None,:]-2*mm(selected,selected.T),0)
    bandwidth=float(np.median(dist[np.triu_indices(len(selected),1)]));bandwidth=max(bandwidth,1e-8)
    omega=rng.normal(size=(x.shape[1],256))/np.sqrt(bandwidth);phase=rng.uniform(0,2*np.pi,size=256)
    return omega,phase,bandwidth


def rff_features(x,omega,phase):return np.sqrt(2/len(phase))*np.cos(mm(x,omega)+phase)
