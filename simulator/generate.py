"""Archived synthetic radio fields with a portable file interface."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as NS
import argparse
import hashlib
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist

N_RE = 3276
EPRE_GNB = 46.0 - 10 * np.log10(N_RE)
NOISE = -174 + 10 * np.log10(30e3) + 7.0
h = NS(w=NS(SL=NS(EPRE_GNB=EPRE_GNB, NOISE=NOISE)))
EPOCHS = np.array([2, 10, 18, 26, 34])
REPS = range(5)
SCENES = ("stable", "site", "local", "mix", "lost")
STYLE = ("near", "branch", "separate")
SPLITS = {"pilot": 2, "train": 160, "dev": 16, "confirm": 64, "replicate": 128}


def content(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez(stream, **arrays)


def read(path, what=None):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in (what or data.files)}


def book(tag, part):
    if part != "B":
        raise ValueError("The dynamic tests use B records")
    return [read(bookpath(tag, code(i, "B"), "stable")) for i in REPS]



def seed(*args):return int.from_bytes(hashlib.sha256('|'.join(map(str,args)).encode()).digest()[:8],'big')

def radio(grid,T,nodes,ext):
    n=len(nodes)
    a=T[nodes];ss=a.max(1)
    den=.3*(np.sum(10**(a/10),1)-10**(ss/10))+10**(h.w.SL.NOISE/10)
    for xy,pw in ext:
        den+=((3e8/(4*np.pi*2.6e9))**2/(14400+((xy[:n]-grid[nodes])**2).sum(1)))*pw[:n]
    return ss-10*np.log10(den)

def noise(sd):return np.random.default_rng(sd^0x1912).normal(size=(180,7))


def power(s,rng,fixed):
    if fixed:
        A=s.prior.T.copy()
    else:
        sites=rng.uniform(-30,350,(6,2))
        d2=((s.xy[:,None,:]-sites[None,:,:])**2).sum(2)
        radio_gain=(3e8/(4*np.pi*2.6e9))**2/(d2+95**2)*10**(rng.uniform(-6,3,6)/10.)
        A=h.w.SL.EPRE_GNB+10*np.log10(radio_gain)
    offset=[]
    for _ in range(6):
        scratch=gaussian_filter(rng.normal(size=(32,32)),sigma=2.5)
        offset.append((4*scratch/scratch.std()+rng.normal(0,2)).ravel())
    return A,A+np.array(offset).T


@lru_cache(None)
def roadnet(master):
    rng=np.random.default_rng(seed(master,'streets'))
    def axes():return [0]+[x+int(rng.choice([-10,0,10])) for x in (80,160,240)]+[320]
    ax,ay=axes(),axes()
    xy=[(i,j) for i in range(0,321,10) for j in range(0,321,10) if i in ax or j in ay]
    idx={v:i for i,v in enumerate(xy)};adj=defaultdict(list)
    for k,(i,j) in enumerate(xy):
        for nxt in ((i+10,j),(i,j+10)):
            if nxt in idx:
                t=idx[nxt];adj[k].append(t);adj[t].append(k)
    return np.array(xy),adj,(ax,ay)

def newext(road,sd):
    # Exogenous co-channel interference from the two historical ambient cellular sources.
    # Re-evaluate their RF traces at sampling times only. Never controls, locations or actions of a receiver.
    xy,adj=road
    t=np.arange(180)*1.25
    out=[]
    cyc=np.random.default_rng(sd^0x74bcda)
    gen=np.random.default_rng(sd)
    for power,v in [(40.,3.),(35.,5.)]:
        loud=bool(cyc.integers(2));tt=0.;lev=[];tm=[]
        while tt<227:
            tm.append(tt);lev.append(10 if loud else -8)
            tt+=cyc.uniform(6,18) if loud else cyc.uniform(4,12)
            loud=not loud
        power=power+np.array(lev)[np.searchsorted(tm,t,side='right')-1]
        n=int(gen.choice(sorted(adj)));prev=-1;tt=0.;ix=[];tx=[]
        while tt<=226:
            m=int(gen.choice([i for i in adj[n] if i!=prev] or adj[n]))
            tx.append(tt);ix.append(n);tt+=np.linalg.norm(xy[m]-xy[n])/v
            prev,n=n,m
        pos=xy[np.array(ix)[np.searchsorted(tx,t,side='right')-1]]
        out.append((pos,10**(power/10)/3276))
    return out


def ident(t):return seed('scoped-service-choice-v1',t)

def rng(tag,*keys):return np.random.default_rng(seed(ident(tag),*keys))

def code(i,name):return f'B{i}' if name=='B' else f'C{i}_{name}'

def bookpath(tag,key,phase):return RAD/tag/phase/(key+'.npz')

def truthpath(tag,key,phase):return ST/tag/phase/(key+'.npz')

def grid():
    t=np.arange(1024);xy=np.stack(((t%32+.5)*10.,(t//32+.5)*10.),1)
    return xy,cdist(xy,xy)

@lru_cache(1)
def xygrid():return grid()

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


def test_a(tag):
    def seed(tag,rep): return int.from_bytes(hashlib.sha256(f'dynamic-route-v3|{tag}|{rep}'.encode()).digest()[:8],'little')

    def delta(ids,slot,phase):
     xy=np.stack([ids%32,ids//32],axis=-1).astype(float); out=np.zeros(len(ids))
     for q in range(2):
      ang=phase[0]+q*2.1+0.13*slot*(1 if q==0 else -1)
      rad=7+4*np.sin(phase[1]+0.19*slot+q)
      c=np.array([15.5+rad*np.cos(ang),15.5+rad*np.sin(ang)])
      amp=7+2*np.sin(phase[0]+.31*slot+q)
      out-=amp*np.exp(-.5*((xy-c)**2).sum(1)/(4.5**2))
     return out

    def make_field(tag):
     baseviews=book(tag,'B'); views=[]; truths=[]; hashes=[]
     for rep,w in enumerate(baseviews):
      rng=np.random.default_rng(seed(tag,rep)); ph=rng.uniform(0,2*np.pi,2)
      w2={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in w.items()}; base=read(truthpath(tag,f'B{rep}','stable'))['sinr']; truth=np.zeros((2,43)); field=np.zeros((43,1024))
      for slot in range(43): field[slot]=delta(np.arange(1024),slot,ph)
      for b in range(2):
       ds=field[np.arange(43),w['ids'][b]]; w2['obs'][b,:,6]+=ds; truth[b]=base[b]+ds
      views.append(w2); truths.append(truth); hashes.append(hashlib.sha256(np.asarray(field,dtype='<f8').tobytes()).hexdigest())
     return views,truths,hashes
    return make_field(tag)


def test_b(tag, phase):
    def seed(*x): return int.from_bytes(hashlib.sha256('|'.join(map(str,x)).encode()).digest()[:8],'little')

    def delta(ids,slot,phase):
     xy=np.stack([ids%32,ids//32],axis=-1).astype(float); out=np.zeros(len(ids))
     for q in range(2):
      ang=phase[0]+q*2.1+0.13*slot*(1 if q==0 else -1)
      rad=7+4*np.sin(phase[1]+0.19*slot+q)
      c=np.array([15.5+rad*np.cos(ang),15.5+rad*np.sin(ang)])
      amp=7+2*np.sin(phase[0]+.31*slot+q)
      out-=amp*np.exp(-.5*((xy-c)**2).sum(1)/(4.5**2))
     return out

    def make_views(tag,phase_label):
     views=[]; truths=[]; hashes=[]
     baseviews=book(tag,'B')
     for rep,w in enumerate(baseviews):
      rng=np.random.default_rng(seed('two-trip',phase_label,tag,rep)); ph=rng.uniform(0,2*np.pi,2)
      w2={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in w.items()}
      base=read(truthpath(tag,f'B{rep}','stable'))['sinr']; truth=np.zeros((2,43)); field=np.zeros((43,1024))
      for slot in range(43): field[slot]=delta(np.arange(1024),slot,ph)
      for b in range(2):
       ds=field[np.arange(43),w['ids'][b]]; w2['obs'][b,:,6]+=ds; truth[b]=base[b]+ds
      views.append(w2); truths.append(truth); hashes.append(hashlib.sha256(np.asarray(field,dtype='<f8').tobytes()).hexdigest())
     return views,truths,hashes
    return make_views(tag, phase)



def generate(tag, destination, include_c, dynamic):
    """Write the original field arrays and optional time-varying radio traces."""
    global RAD, ST
    RAD, ST = destination / "radio", destination / "truth"
    before(tag)
    if include_c:
        for i in REPS:
            for phase in SCENES:
                values = changed(tag, i, phase)
                content(ST / tag / phase / f"T{i}.npz", T=values)
                for profile in STYLE:
                    genbook(tag, i, profile, phase, values)
    if dynamic:
        for name, (views, actual, hashes) in [
            ("test_a", test_a(tag)),
            ("test_b_first", test_b(tag, "A")),
            ("test_b_second", test_b(tag, "C")),
        ]:
            for rep, view in enumerate(views):
                content(destination / name / tag / f"B{rep}.npz", **view,
                        sinr=actual[rep], field_sha256=hashes[rep])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=sorted(SPLITS), required=True)
    parser.add_argument("--index", type=int, help="Default is the entire split")
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument("--include-c", action="store_true", help="Add spatial test arrays")
    parser.add_argument("--dynamic", action="store_true", help="Add both dynamic comparisons")
    args = parser.parse_args()
    count = SPLITS[args.split]
    if args.index is not None and not 0 <= args.index < count:
        parser.error(f"Index must be between 0 and {count-1}")
    if args.split == "pilot" and args.include_c:
        parser.error("The pilot archive contains only B records")
    args.output.mkdir(parents=True, exist_ok=False)
    for index in (range(count) if args.index is None else [args.index]):
        tag = f"relay29v1_{args.split}{index:03d}"
        generate(tag, args.output, args.include_c, args.dynamic)
        print("Wrote", tag)


if __name__ == "__main__":
    main()
