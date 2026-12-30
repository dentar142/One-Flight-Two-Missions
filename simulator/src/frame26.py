from paired26 import *
from scipy.ndimage import gaussian_filter
from copy import copy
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
def tags(kind):
    if kind=='swap':return [f'swap{j:02d}' for j in range(64)]
    if kind=='blindradio':return [f'blindradio{j:02d}' for j in range(32)]
    if kind=='trainradio':return [f'trainradio{j:02d}' for j in range(24)]
    if kind=='devradio':return [f'devradio{j:02d}' for j in range(16)]
    raise ValueError(kind)
def assemble(tag,stress=False):
    orig=tag in REV+DEV
    if orig:sc=tag
    else:
        kind=tag[:-2];j=int(tag[-2:])
        assert tag in tags(kind)
        if kind in ['blindradio','swap']:sc=REV[j%8]
        else:sc=DEV[j%8]
        if kind=='blindradio':
            assert Path('locks/FIT.sha256').exists() and Path('locks/FINALTEST.sha256').exists()
    base=get(sc);keys,perm=link(base)
    if orig:
        assert not stress
        s=base;T=h.dg.truth(base);first={'O':s.records} if sc in DEV else {}
        if sc in REV:
            for m in (1,2):
                r=branches(s,T,m)
                for j,k in enumerate('CP'):first[k+str(m)]={y:w[j] for y,w in r.items()}
        cs,q,sl=planrow(s,keys)
        return NS(tag=tag,sc=sc,s=s,keys=keys,perm=perm,first=first,cs=cs,q=q,sl=sl,T=T)
    master=seed('transfer26',kind,j)
    A,T=power(base,np.random.default_rng(master),kind=='swap')
    TH=T.copy()
    if stress:
        rng=np.random.default_rng(seed(master,'stress'))
        TH[:,rng.integers(6)]+=rng.choice([-6.,6.])
        z=gaussian_filter(rng.normal(size=(32,32,6)),sigma=(2.5,2.5,0))
        TH+=3*z.reshape(1024,6)/z.std((0,1))
    s=NS(sc=sc,xy=base.xy,D=base.D,prior=A.T,raw=A.T-h.w.SL.EPRE_GNB,records={})
    spec={'O':{key:base.records[key].ids for key in keys}} if sc in DEV else {}
    if sc in REV:
        for i,d in enumerate(logs(sc)):
            for a in 'CP':
                spec[a+str(i+1)]={key:np.array(d[key]['arms'][a]['path'][:180]) for key in keys}
    first={v:{} for v in spec};outcome=[]
    for key in keys:
        dyn=external(sc,seed(master,key,'ext'),s.xy)
        e=noise(seed(master,key,'obs'))
        def record(ids,ground):
            t=radio(s.xy,ground,ids,dyn);n=len(t)
            return NS(key=key,ids=ids.copy(),rsrp=ground[ids]+e[:n,:6],ms=t+e[:n,6]),t
        rec,v=record(base.records[key].ids,T);s.records[key]=rec
        outcome.append(v)
        for label,source in spec.items():
            first[label][key]=record(source[key],TH)[0]
    cs=h.runplans(s,keys)
    idx=np.cumsum([0]+[len(c.k) for c in cs]);sl=[slice(a,b) for a,b in zip(idx[:-1],idx[1:])]
    q={k:np.concatenate([getattr(c,j0) for c in cs]) for k,j0 in zip(['k','h','cell'],['k','h','j'])}
    q['key']=np.concatenate([np.repeat(c.key,len(c.k)) for c in cs])
    q['y']=np.concatenate([v[c.a] for v,c in zip(outcome,cs)])<5.
    q['s']=h.sir(T[q['cell']])<5.
    assert not (q['s']&~q['y']).any()
    q['kind']=np.where(q['s'],0,np.where(q['y'],1,2))
    return NS(tag=tag,sc=sc,s=s,keys=keys,perm=perm,first=first,cs=cs,q=q,sl=sl,T=T)
