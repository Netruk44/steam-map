"""Original cosine neighborhoods and 2D Euclidean neighborhoods, with source-level draws."""
import hashlib
import random
import numpy as np


def unit(v):
 v=np.asarray(v,dtype=float);n=np.sqrt(np.einsum('...d,...d->...',v,v,optimize=False))
 if not np.isfinite(v).all() or np.any(n<=0):raise ValueError('Invalid vector norm')
 return v/np.expand_dims(n,-1)


def cosine_distance(v):
 v=unit(v);d=np.clip(1-np.einsum('id,jd->ij',v,v,optimize=False),0,2);np.fill_diagonal(d,0);return d


def euclidean_distance(x):
 x=np.asarray(x,float)
 if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('Invalid coordinates')
 d=np.sqrt(np.maximum(np.einsum('ijd,ijd->ij',x[:,None]-x[None,:],x[:,None]-x[None,:],optimize=False),0));np.fill_diagonal(d,0);return d


def neighbors(d,ids,k):
 if not 0<k<len(ids) or np.shape(d)!=(len(ids),len(ids)):raise ValueError('Invalid neighborhood')
 return [[int(ids[j]) for j in sorted((j for j in range(len(ids)) if j!=i),key=lambda j:(d[i,j],ids[j]))[:k]] for i in range(len(ids))]


def overlap(a,b):return [len(set(x)&set(y))/len(x) for x,y in zip(a,b)]


def bootstrap(ids,seed,appid,repeat):
 state=int.from_bytes(hashlib.sha256(f'{seed}:bootstrap:{appid}:{repeat}'.encode()).digest(),'big')
 return random.Random(state).choices(ids,k=len(ids))


def review_vector(vectors,tokens):
 t=np.asarray(tokens,float)
 if len(t)!=len(vectors) or np.any(t<0) or t.sum()<=0:raise ValueError('Invalid section mass')
 return unit(np.einsum('i,id->d',t/t.sum(),unit(vectors),optimize=False))


def profile(review_vectors,source_ids,draw):
 from collections import Counter
 count=Counter(draw);w=np.asarray([count[c]/len(draw) for c in source_ids])
 if not np.isclose(w.sum(),1):raise ValueError('Draw has unknown source')
 return unit(np.einsum('i,id->d',w,review_vectors,optimize=False))
