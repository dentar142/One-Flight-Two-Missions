"""Finite libraries of counterfactual wireless time series. No movement model or actions."""
from forward27 import *
from pathlib import Path
import hashlib
from functools import lru_cache
from scipy.spatial.distance import cdist
from scipy.special import expit,ndtr,softmax
from itertools import product
import os,sys,time
from time import perf_counter
PILOT=['pilot00','pilot01']
TEST=[f'test{i:03d}' for i in range(32)]
REPL=[f'rep{i:03d}' for i in range(128)]
COHORT={'pilot':PILOT,'test':TEST,'rep':REPL}
RAD=Path('data/radio');BPATH=Path('data/b');CPATH=Path('data/c');ST=Path('data/truth')
BARMS=['default','current','snapshot','static','coarse','GP','main','learned','always']
SCENES=['stable','site','local','mix','lost']
STYLE=['near','branch','separate']
EPOCHS=np.array([2,10,18,26,34]);REPS=range(5)
def ident(t):return seed('scoped-service-choice-v1',t)
def rng(tag,*keys):return np.random.default_rng(seed(ident(tag),*keys))
def group(t):
    if t in PILOT:return 'pilot'
    if t in TEST:return 'test'
    assert t in REPL;return 'rep'
def code(i,name):return f'B{i}' if name=='B' else f'C{i}_{name}'
def bookpath(tag,key,phase):return RAD/tag/phase/(key+'.npz')
def truthpath(tag,key,phase):return ST/tag/phase/(key+'.npz')
def grid():
    t=np.arange(1024);xy=np.stack(((t%32+.5)*10.,(t//32+.5)*10.),1)
    return xy,cdist(xy,xy)
@lru_cache(1)
def xygrid():return grid()
def prioronly(t):
    xy,D=xygrid();A=read(RAD/t/'prior.npz')['A']
    return NS(sc=t,xy=xy,D=D,prior=A.T,raw=A.T-h.w.SL.EPRE_GNB,records={})
@lru_cache(1)
def physical(tag):
    xy,D=xygrid()
    s=NS(xy=xy,D=D);A,T=power(s,rng(tag,'propagation'),False)
    s.prior=A.T;s.sc=tag
    return s,T
def changed(tag,i,ph):
    s,T=physical(tag)
    if ph=='stable':return T
    rand=rng(tag,i,'shift')
    station=int(rand.integers(6));sign=rand.choice([-1.,1.])
    center=rand.uniform(70,250,2)
    z=T.copy()
    if ph=='site':z[:,station]+=sign*6.
    elif ph=='local':z[:,station]+=9*sign*np.exp(-.5*np.sum((s.xy-center)**2,axis=1)/50**2)
    elif ph in ('lost','mix'):
        _,x=power(s,rng(tag,i,'independent'),True)
        if ph=='lost':z=x
        else:
            a=rand.uniform(0,2*np.pi);b=np.array([np.cos(a),np.sin(a)])
            w=np.clip(.5+((s.xy-160)@b)/40.,0,1)[:,None]
            z=T+(x-T)*w
    else:raise ValueError(ph)
    return z
def stencil(tag,i,profile):
    # Discrete, exogenous observation indices. Membership and ties are independent of RF outcomes.
    a=rng(tag,i,'initial')
    x,y=a.integers(0,3,size=2);pose=int(a.integers(8))
    def cell(x,y):
        assert 0<=x<32 and 0<=y<32
        if pose&1:x=31-x
        if pose&2:y=31-y
        if pose&4:x,y=y,x
        return int(x+32*y)
    first=np.array([cell(x,y),cell(x+1,y),cell(x+1,y+1)])
    x+=1;y+=1
    if profile=='B':lengths=[4]*5
    else:
        lengths={'near':[5,4,4,4,4],'branch':[4,4,6,6,6],'separate':[6,6,6,5,5]}[profile]
        if rng(tag,i,'later',profile).integers(2):lengths=[8-v for v in lengths]
    segments=[]
    for a in lengths:
        b=8-a
        u=[cell(x+j,y) for j in range(1,a+1)]+[cell(x+a,y+j) for j in range(1,b+1)]
        v=[cell(x,y+j) for j in range(1,b+1)]+[cell(x+j,y+b) for j in range(1,a+1)]
        assert u[-1]==v[-1] and len(set(u[:-1]+v[:-1]))==14
        x+=a;y+=b
        segments.append([u,v])
    seg=np.array(segments,dtype='i4')
    assert len(np.unique(np.r_[first,seg.ravel()]))==78
    coin=rng(tag,i,profile,'default').integers(0,2,5).astype('i1')
    return first,seg,coin
def genbook(tag,i,prof,ph,T):
    f,s,coin=stencil(tag,i,prof);key=code(i,prof)
    xy,D=xygrid();u=ident(tag)
    ex=newext(roadnet(u)[:2],seed(u,key,'ext'));eps=noise(seed(u,key,'obs'))[:43]
    grid=np.stack([np.r_[f,s[:,a,:].ravel()] for a in (0,1)]).astype('i4')
    assert (np.abs(D[grid[:,:-1],grid[:,1:]]-10)<1.e-6).all()
    sn=np.stack([radio(xy,T,z,ex) for z in grid])
    assert np.allclose(sn[0,np.r_[0,1,EPOCHS,42]],sn[1,np.r_[0,1,EPOCHS,42]])
    obs=np.concatenate([T[grid]+eps[None,:,:6],(sn+eps[None,:,6])[:,:,None]],axis=2)
    content(bookpath(tag,key,ph),ids=grid,obs=obs,default=coin)
    content(truthpath(tag,key,ph),sinr=sn)
def before(tag):
    s,T=physical(tag);content(RAD/tag/'prior.npz',A=s.prior.T);content(ST/tag/'Bground.npz',T=T)
    for i in REPS:genbook(tag,i,'B','stable',T)
def after(tag):
    assert Path(f'locks/{group(tag)}_BOUT.sha256').is_file()
    for i in REPS:
        f,s,_=stencil(tag,i,'B')
        for ph in SCENES:
            v=changed(tag,i,ph);content(ST/tag/ph/f'T{i}.npz',T=v)
            for profile in STYLE:
                fx,sx,_=stencil(tag,i,profile)
                assert np.array_equal(fx,f) and sx[-1,0,-1]!=s[-1,0,-1]
                genbook(tag,i,profile,ph,v)
def dispatch(phase,co,n):
    tags=COHORT[co];fn=before if phase=='B' else after
    with ProcessPoolExecutor(max_workers=n) as pool:list(pool.map(fn,tags))
    out=[]
    for t in tags:
        if phase=='B':
            q=list((RAD/t).glob('stable/B*.npz'))+list((ST/t).glob('stable/B*.npz'))+[RAD/t/'prior.npz',ST/t/'Bground.npz']
            assert len(q)==12
        else:
            q=list((RAD/t).glob('*/C*.npz'))+list((ST/t).glob('*/C*.npz'))+list((ST/t).glob('*/T*.npz'))
            assert len(q)==175
        out.extend(q)
    seal(co+'_'+phase+'DATA',out)
if __name__=='__main__':dispatch(sys.argv[1],sys.argv[2],int(sys.argv[3]))
