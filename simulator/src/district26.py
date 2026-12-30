"""Fresh synthetic RF districts. Passive schedules drawn from old measurement logs by grid isometry only."""
from frame26 import *
from types import SimpleNamespace as NS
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

def generate(tag,stress=False):
    assert Path('locks/FIT.sha256').exists() and Path('locks/FINALTEST.sha256').exists()
    assert tag in [f'town{i:02d}' for i in range(32)]
    j=int(tag[-2:]);template=REV[j%8]
    master=seed('disjoint-districts-26',j);nominal=get(template)
    A,T=power(nominal,np.random.default_rng(seed(master,'power')),False)
    TH=T.copy()
    if stress:
        rng=np.random.default_rng(seed(master,'stress'))
        TH[:,rng.integers(6)]+=rng.choice([-6.,6.])
        z=gaussian_filter(rng.normal(size=(32,32,6)),sigma=(2.5,2.5,0))
        TH+=3*z.reshape(1024,6)/z.std((0,1))
    geo=roadnet(master)
    s=NS(sc=tag,xy=nominal.xy,D=nominal.D,prior=A.T,raw=A.T-h.w.SL.EPRE_GNB,records={})
    source=logs(template)
    first={a+m:{} for m in '12' for a in 'CP'};truth={};d4=[]
    for key in sorted(nominal.records):
        rot=seed(master,key,'d4')%8
        fields=np.rot90(np.arange(1024).reshape(32,32),rot%4)
        reindex=(fields if rot<4 else fields.T).ravel()
        assert len(set(reindex))==1024
        d4.append(rot)
        env=newext(geo[:2],seed(master,key,'ext'));eps=noise(seed(master,key,'rx'))
        def measurements(ids,target):
            ix=reindex[np.asarray(ids)[:180]];sn=radio(s.xy,target,ix,env);n=len(ix)
            return NS(key=key,ids=ix,rsrp=target[ix]+eps[:n,:6],ms=sn+eps[:n,6]),sn
        b=nominal.records[key]
        rec,y=measurements(b.ids,T)
        rec.start=b.start;rec.group=b.group;s.records[key]=rec;truth[key]=y
        for i,x0 in enumerate(source):
            for a in 'CP':
                w,_=measurements(x0[key]['arms'][a]['path'],TH)
                assert w.ids[0]==rec.ids[0]
                first[a+str(i+1)][key]=w
    keys,perm=link(s);cs=h.runplans(s,keys)
    idx=np.cumsum([0]+[len(c.k) for c in cs]);sl=[slice(a,b) for a,b in zip(idx[:-1],idx[1:])]
    q={name:np.concatenate([getattr(c,v) for c in cs]) for name,v in zip(['k','h','cell'],['k','h','j'])}
    q['key']=np.concatenate([np.repeat(c.key,len(c.k)) for c in cs])
    q['y']=np.concatenate([truth[c.key][c.a] for c in cs])<5.
    q['s']=h.sir(T[q['cell']])<5.
    assert not (q['s']&~q['y']).any()
    q['kind']=np.where(q['s'],0,np.where(q['y'],1,2))
    return NS(tag=tag,sc=template,s=s,keys=keys,perm=perm,first=first,cs=cs,q=q,sl=sl,T=T,TH=TH,axes=np.array(geo[2]),symmetry=d4,master=master)
def frame(tag,st=False):
    if tag.startswith('town'):return generate(tag,st)
    if st and tag in REV:
        from change26 import arch_shift
        return arch_shift(assemble(tag))
    return assemble(tag,st)
