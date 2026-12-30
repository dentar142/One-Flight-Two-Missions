from catalog import *
X=np.arange(1024).reshape(32,32)
E0=np.r_[X[:-1].ravel(),X[:,:-1].ravel()];E1=np.r_[X[1:].ravel(),X[:,1:].ravel()]
def measures(M,T,mask):
    err=M-T;z=err[mask]
    ds=(h.sir(M)-h.sir(T))[mask]
    use=mask[E0]&mask[E1]
    return dict(pixels=len(z),mae=abs(z).mean(),mse=(z*z).mean(),relative=np.abs(z-z.mean(1,keepdims=True)).mean(),
        gradient=np.abs(err[E0[use]]-err[E1[use]]).mean(),sinr=abs(ds).mean(),
        best=(M[mask].argmax(1)!=T[mask].argmax(1)).mean(),bias=abs(z.mean(1)).mean())
def posterior(K,A,I,y):
    L=np.linalg.cholesky(K[np.ix_(I,I)]+np.eye(len(I)))
    V=solve_triangular(L,K[I],lower=True,check_finite=False)
    r=solve_triangular(L,y-A[I],lower=True,check_finite=False)
    return A+V.T@r,V
def localfilter(c,K,V):
    U=K[np.ix_(c.ids,c.ids)]
    if V is not None:
        u=V[:,c.ids]
        U=U-u.T@u
    L=np.linalg.cholesky(U+np.eye(len(c.ids)))
    W=L[c.a,:c.l]*c.seen
    inv=solve_triangular(L[:c.l,:c.l],np.eye(c.l),lower=True,check_finite=False)
    var=U[c.a,c.a]-(W*W).sum(1)
    assert var.min()>0
    return NS(W=W,inv=inv,var=var)
def predict(c,K,M,V):
    g=localfilter(c,K,V)
    x,mu=h.basis(c,g,M[:,None,:],True)
    p=h.w.risk(x[:,0],c.h)
    return p,mu[:,0],g.var
def branches(s,T,mi):
    aa=logs(s.sc)[mi-1]
    return {k:[recover(s,a,c,T) for c in 'CP'] for k,a in aa.items()}
def planrow(s,keys):
    cs=h.runplans(s,keys)
    q=h.qref(s.sc)
    for col,v in [('k','k'),('h','h'),('cell','j')]:assert np.array_equal(q[col],np.concatenate([getattr(c,v) for c in cs]))
    assert np.array_equal(q['key'],np.concatenate([np.repeat(c.key,len(c.k)) for c in cs]))
    idx=np.cumsum([0]+[len(c.k) for c in cs])
    return cs,q,[slice(a,b) for a,b in zip(idx[:-1],idx[1:])]
def precompute(s,T,code):
    keys,perm=link(s);cs,q,sl=planrow(s,keys)
    K=h.kernel(s) if code=='R' else h.border()
    A=s.prior.T
    out=BASE/'d1'/f'{s.sc}_{code}_base.npz'
    if not out.exists():
        p,mu,v=[np.concatenate(a) for a in zip(*(predict(c,K,A,None) for c in cs))]
        if code=='R':eq(p,read(checked(h.ROOT,'work/'+s.sc+'/archive.npz'),['A'])['A'],1e-6)
        save(out,prob=p,mae=np.abs(mu-T[q['cell']]).mean(1),v=v)
    return keys,perm,cs,q,sl,K,A
def district(job):
    sc,code=job;start=time.perf_counter()
    s=get(sc);T=h.dg.truth(s)
    keys,perm,cs,q,sl,K,A=precompute(s,T,code)
    inv=perm.argsort(1)
    B=BASE/'d1'
    for mi in (1,2):
        out=B/f'{sc}_{code}_{mi}.npz'
        if out.exists():continue
        first=branches(s,T,mi);ny=len(q['key'])
        loss=np.full((5,2,ny),np.nan)
        power=np.empty_like(loss,dtype='f');var=power.copy();gap=power.copy()
        unseen=np.empty((5,ny),bool)
        maps=[];hist=[]
        for i,key in enumerate(keys):
            rs=first[key];ss=[distinct(r.ids) for r in rs]
            inds=[r.ids[j] for r,j in zip(rs,ss)]
            mask=np.ones(1024,bool);mask[np.concatenate(inds)]=False
            for source,M in [('prior',A)]:maps.append(dict(sc=sc,method=mi,source=source,first=key,**measures(M,T,mask)))
            for u,(rec,j,ids) in enumerate(zip(rs,ss,inds)):
                z=rec.rsrp[j];m,V=posterior(K,A,ids,z)
                maps.append(dict(sc=sc,method=mi,source='CP'[u],first=key,**measures(m,T,mask)))
                hist.append(dict(sc=sc,method=mi,source='CP'[u],first=key,sec=j[-1]*1.25,positions=len(set(rec.ids)),duration=(len(rec.ms)-1)*1.25,
                    shared=len(set(inds[0])&set(inds[1])),avgmiss=np.min(s.D[:,ids],1)[mask].mean()))
                for rep,other in enumerate(inv[:,i]):
                    assert perm[rep,other]==i
                    c=cs[other];ii=sl[other]
                    p,mu,v=predict(c,K,m,V)
                    if i==rep==0 and u==0:
                        mm,C=condition(K,A,ids,z)
                        eq(mm,m);xx,mu2=h.basis(c,h.factor(c,C),mm[:,None,:],True)
                        eq(mu,mu2[:,0]);eq(v,xx[:,0,8]);eq(p,h.w.risk(xx[:,0],c.h))
                    loss[rep,u,ii]=p
                    power[rep,u,ii]=abs(mu-T[c.j]).mean(1)
                    var[rep,u,ii]=v;gap[rep,u,ii]=s.D[np.ix_(c.j,ids)].min(1)
                    use=mask[c.j]&(c.obs[:,9]>0)
                    if u==0:unseen[rep,ii]=use
                    else:assert np.array_equal(use,unseen[rep,ii])
        assert np.isfinite(loss).all()
        save(out,prob=loss,mae=power,v=var,gap=gap,unseen=unseen)
        packcsv(B/f'{sc}_{code}_{mi}_maps.csv',maps)
        if code=='R':packcsv(B/f'{sc}_{mi}_first.csv',hist)
        print(sc,code,mi,loss.shape,round(time.perf_counter()-start,3))
if __name__=='__main__':
    if len(sys.argv)>1:district(('g09','R'))
    else:
        with ProcessPoolExecutor(max_workers=12) as pool:list(pool.map(district,itertools.product(REV,'RJ')))
