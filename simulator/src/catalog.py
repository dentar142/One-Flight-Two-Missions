from sources import *
import gzip,csv,math,zlib,sys
from scipy.optimize import linear_sum_assignment
from types import SimpleNamespace as NS
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
def seed(*args):return int.from_bytes(hashlib.sha256('|'.join(map(str,args)).encode()).digest()[:8],'big')
def link(s):
    keys=sorted(s.records);recs=[s.records[k] for k in keys]
    assert len(keys)==60
    mask=np.array([[a.group==b.group or a.start==b.start or a.ids[0]==b.ids[0] for b in recs] for a in recs])
    links=[]
    for r in range(1,6):
        g=np.random.default_rng(seed('link26',s.sc,r))
        i,j=linear_sum_assignment(np.where(mask,1e5,g.random((60,60))))
        assert (i==np.arange(60)).all() and not mask[i,j].any()
        mask[i,j]=True
        links.append(j)
    return keys,np.stack(links)
def rows(p):
    with gzip.open(p,'rt') as f:rr=json.load(f)
    r={t['key']:t for t in rr}
    assert len(r)==len(rr)==60
    return r
def signed():
    print('upstream guard',h.guard())
    assert digest(Path(os.environ['JOINT'])/'MANIFEST.sha256')=='7116b679b971330bedba1109c95675d5d57effdb480587bc3f2c0185aa5528f9'
    fs=[]
    for name,folder,H in [('r16',h.w.L,'f1a56579ad93de4a7b7964e55c8b396dce0779183d77d13895a8b4eaa767f714'),('r18',h.w.M,'4ff2ea447a7047579eca3846246888af627f63340d84e0514f6f0e11c0ac00e0')]:
        assert digest(folder/'MANIFEST.sha256')==H
        mf={s[66:]:s[:64] for s in (folder/'MANIFEST.sha256').read_text().splitlines()}
        for p in sorted((BASE/name).rglob('*')):
            if p.is_file():
                assert digest(p)==mf[str(p.relative_to(BASE/name))]
                fs.append(p)
    for sc in DEV+REV:
        fs.append(checked(h.ROOT,'work/'+sc+'/queries.npz'))
        if sc in REV:fs.append(checked(h.ROOT,'work/'+sc+'/archive.npz'))
    for root in [Path(os.environ['JOINT']),OLD,h.ROOT,Path(os.environ['D2']),Path(os.environ['FGH']),Path(os.environ['DG']),h.svc]:
        for path in sorted((root/'scripts' if (root/'scripts').is_dir() else root).glob('*.py')):
            if str(root)==os.environ['JOINT']:
                mh={t[66:].removeprefix('./'):t[:64] for t in (root/'MANIFEST.sha256').read_text().splitlines() if t}
                assert digest(path)==mh[str(path.relative_to(root))]
                fs.append(path)
            elif str(path.relative_to(root)) in hashes(root):fs.append(checked(root,str(path.relative_to(root))))
    print('verified',len(fs))
    with open('locks/INPUTS.sha256','x') as out:
        for p in fs:print(digest(p),'',p.relative_to(ROOT) if ROOT in p.parents else p,file=out)
def get(sc):
    assert sc in DEV+REV
    return h.scene(sc)
def distinct(nodes,n=30):
    ids=np.unique(nodes,return_index=True)[1]
    sel=np.sort(ids)[:n]
    assert n is None or len(sel)==n
    return sel
@lru_cache(None)
def dynlib(sc):
    with np.load(BASE/'r16'/sc/'roads.npz') as r:xy=r['nodes'][:,:2];edge=r['edges']
    adj=defaultdict(list)
    for i,j in edge.astype(int):
        if np.linalg.norm(xy[i]-xy[j])>.1:adj[i].append(j);adj[j].append(i)
    return xy,adj
def external(sc,sd,grid):
    # Exogenous co-channel interference from the two historical ambient cellular sources.
    # Re-evaluate their RF traces at sampling times only. Never controls, locations or actions of a receiver.
    xy,adj=dynlib(sc)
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
def radio(grid,T,nodes,ext):
    n=len(nodes)
    a=T[nodes];ss=a.max(1)
    den=.3*(np.sum(10**(a/10),1)-10**(ss/10))+10**(h.w.SL.NOISE/10)
    for xy,pw in ext:
        den+=((3e8/(4*np.pi*2.6e9))**2/(14400+((xy[:n]-grid[nodes])**2).sum(1)))*pw[:n]
    return ss-10*np.log10(den)
def noise(sd):return np.random.default_rng(sd^0x1912).normal(size=(180,7))
def sdof(k):return zlib.crc32(('dyn02|'+k).encode())
def packcsv(out,rr):
    rr=list(rr)
    with open(out,'x',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(rr[0]));c.writeheader();c.writerows(rr)
def logs(sc):
    assert sc in REV
    aa,bb=[rows(BASE/'r18'/k/(sc+'.gz')) for k in ('eval','cross_eval')]
    return (aa,bb) if int(sc[1:])<=12 else (bb,aa)
def recover(s,entry,arm,T):
    k=entry['key'];sd=entry['seed'];assert sd==sdof(k)
    z=entry['arms'][arm];nodes=np.array(z['path'][:180]);m=np.array(z['ms'])
    assert len(nodes)==len(m) and (nodes>=0).all() and (nodes<1024).all()
    return NS(key=k,ids=nodes,rsrp=T[nodes]+noise(sd)[:len(m),:6],ms=m)
if __name__=='__main__': signed()
