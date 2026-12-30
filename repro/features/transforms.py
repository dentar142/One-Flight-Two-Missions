"""Offline input transforms for fixed, archived radio observations."""
import numpy as np
from functools import lru_cache
from types import SimpleNamespace as NS
try:
    from scipy.linalg import solve_triangular
except ModuleNotFoundError:
    def solve_triangular(a,b,lower,check_finite):
        return np.linalg.solve(a,b)

Obj=NS
NMW=10**((-174+10*np.log10(30000)+7)/10)
EPOCHS=np.array([2,10,18,26,34])
HORIZ=np.tile(np.arange(1,9),2)
SUB=np.rint(np.linspace(0,42,30)).astype(int)

def sq(x):
    return x*x

def sir(z):
    p = z.T
    v = p.max(0)
    other = (10**(p/10)).sum(0) - 10**(v/10)
    return v - 10*np.log10(.3*other+NMW)

def two(m):
    return np.stack((m.max(0),sir(m.T)),axis=1)


def centre(K):
    p=K.mean(0)
    return K-p[None,:]-p[:,None]+p.mean()

def scale(G):
    G=centre(G)
    return 4.+(16.*len(G)/np.trace(G))*G

@lru_cache(None)
def image1(ell=50.):
    x=np.arange(5.,320.,10.);a=x[:,None];b=x[None,:]
    return sum(np.exp(-sq((a-b+640*j)/ell))+np.exp(-sq((a+b+640*j)/ell)) for j in range(-2,3))

@lru_cache(None)
def border(ell=50.):
    G=image1(ell)
    M=scale(np.kron(G,G))
    assert np.allclose(M,M.T) and np.allclose(M.mean(0),4.)
    return M

def kernel(s):
    return 4.+16.*np.exp(-(s.D.astype(np.float64)/50.)**2)

@lru_cache(None)
def nodes():
    # Sample quadrature from nominal independent two-source link lengths and on/off occupancy.
    rng=np.random.default_rng(2026122621);n=65536
    rx=rng.uniform(0.,320.,(n,1,2));tx=rng.uniform(0.,320.,(n,2,2))
    gain=(3e8/(4*np.pi*2.6e9))**2/(14400.+((rx-tx)**2).sum(2))
    dbm=np.array([40.,35.])+np.where(rng.random((n,2))<.6,10.,-8.)
    ext=(gain*10**(.1*dbm)/3276).sum(1)
    # Absolute powers. No truth at any query or test district enters the distribution.
    lev=np.exp(np.log(np.sort(ext)).reshape(16,-1).mean(1))
    return lev

def observe(m,v,ms,dt):
    # Local multi-regime Gaussian score w.r.t. six log powers and negative diagonal Hessian.
    # Nonnegative unobserved interference adds in *linear* units. Conditional mixture
    # uncertainty includes the between-mode score variance; it can be negative information.
    n=len(m);row=np.arange(n);k=m.argmax(1)
    mask=np.eye(6)[k]
    oth=.3*10**(m*.1)*(1-mask)
    a=oth.sum(1)+NMW
    denom=a[:,None]+nodes()[None,:]
    pow=m[row,k,None]-10*np.log10(denom)
    g=mask[:,None,:]-oth[:,None,:]/denom[:,:,None]
    V=1+v[:,None]*(g*g).sum(2)
    r=ms[:,None]-pow
    logl=-.5*(np.log(V)+r*r/V)
    likelihood=np.exp(logl-logl.max(1,keepdims=True))
    # Prior refresh time constant 5 s. Reset on each separate historical/current job.
    rho=np.exp(-dt*1.25/5)
    w=np.zeros_like(logl);w0=np.ones(len(nodes()))/len(nodes())
    prev=w0
    for i in range(n):
        f=likelihood[i]*(rho[i]*prev+(1-rho[i])*w0)
        w[i]=f/f.sum();prev=w[i]
    score=g*(r/V)[:,:,None]
    delta=np.einsum('na,naj->nj',w,score)
    info=np.einsum('na,naj->nj',w,g*g/V[:,:,None]-score**2)+delta**2
    # Moment-matched symmetric single Gaussian: same prior dynamic power distribution.
    gm=g.mean(1);sm=pow.mean(1);u=1+pow.var(1)+v*(gm*gm).sum(1)
    d0=gm*((ms-sm)/u)[:,None];i0=gm**2/u[:,None]
    # Delta method is unreliable at a service-site tie. Reduce its influence, never flip identity.
    z=np.partition(m,-2,axis=1)[:,-2:];spread=abs(z[:,1]-z[:,0])
    tie=.2+.8*np.minimum(1.,spread/(np.sqrt(2*v)+1e-6))
    block=np.stack([delta,info,d0,i0],1)*tie[:,None,None]
    assert np.isfinite(block).all()
    return block

def triangular(B):
    L=np.linalg.cholesky(B+np.eye(len(B)))
    return L,solve_triangular(L,np.eye(len(L)),lower=True,check_finite=False)

def history(K,A,I,z,ms,steps,noisevar=None):
    # Whitened location noise-variance used for the repeated-measurements ablation only.
    noisevar=np.ones(len(I)) if noisevar is None else noisevar
    sc=np.sqrt(noisevar)
    L,O=triangular(K[np.ix_(I,I)]/np.outer(sc,sc))
    U=O/sc[None,:]
    V=U@K[I];e=U@(z-A[I])
    m=A+V.T@e;v=K.diagonal()-(V*V).sum(0)
    w=V.T@U
    move=observe(m[I],v[I],ms,np.diff(steps,prepend=steps[0]))[:,:2]
    past=np.c_[w@move[:,0],(w*w)@move[:,1]]
    return NS(m=m,v=v,I=I,V=V,U=U,e=e,w=w,move=move,past=past,sc=sc)

def prefix(c,K,A,H=None,updates=True):
    # RSRP-only posterior for x at each as-of time plus the response to dated SINR residuals.
    ids=c.ids
    B=K[np.ix_(ids,ids)]
    if H is not None:
        P=H.V[:,ids]
        B=B-P.T@P
        M=H.m
    else:M=A
    L,U=triangular(B)
    q=L[c.a,:c.l]*c.seen
    U=U[:c.l,:c.l]
    eps=U@(c.z-M[ids[:c.l]])
    m=M[c.j]+q@eps
    v=B[c.a,c.a]-(q*q).sum(1)
    o=NS(m=m,v=v,eps=eps,U=U,q=q)
    if not updates:return o
    # At receipt time i, the filtered location estimate is z_i - U_ii e_i.
    # This produces an online, single-pass approximation, not an iterative posterior likelihood fit.
    d=U.diagonal()
    mu=c.z-d[:,None]*eps;va=1.-d*d
    moments=observe(mu,va,c.ms,np.ones(c.l))
    wc=q@U
    o.cur=np.c_[wc@moments[:,0],(wc*wc)@moments[:,1],wc@moments[:,2],(wc*wc)@moments[:,3]]
    if H is not None:
        wh=H.w[c.j]-wc@H.w[ids[:c.l]]
        o.past=np.c_[wh@H.move[:,0],(wh*wh)@H.move[:,1]]
    else:o.past=np.zeros((len(m),12))
    return o

def expstats(o,c,base,H,extra):
    # Historic vs fresh evidence, standardized pre-update contrasts. No old SINR is used here.
    def strength(e):
        common=e.mean(1)*np.sqrt(6)
        q=e-e.mean(1,keepdims=True)
        u=np.c_[common**2,np.sum(q*q,1)/5]
        return np.cumsum(np.minimum(u,20),0)/np.arange(1,len(u)+1)[:,None]
    obs=strength(o.eps)[c.k];fresh=strength(base.eps)[c.k]
    return np.c_[np.log1p(c.k+1)/5,obs-1.,obs-fresh,np.broadcast_to(strength(H.e)[-1]-1.,obs.shape),extra]

def mapstats(H,n,extra):
    e=H.e;common=e.mean(1)*np.sqrt(6);q=e-e.mean(1,keepdims=True)
    z=np.minimum(np.c_[common**2,(q*q).sum(1)/5],20.).mean(0)-1.
    return np.c_[np.zeros((n,5)),np.broadcast_to(z,(n,2)),extra]

def details(A,M0,J,R,V0,VJ,VR,meta,cur,old,direct):
    # stored rows. A x6, M0 x6, J x6, R x6, variances x3, metadata x8,
    # causal SINR update x24, history-only update x12, direct observable summaries x14
    x=np.c_[A,M0,J,R,V0,VJ,VR,meta,cur,old,direct].astype('f')
    assert x.shape==(len(A),85) and np.isfinite(x).all(),x.shape
    return x

def robust(K,A,e):
    # Approximate unconditional archive-change covariance, marginalized instead of flagged as present.
    I=e.I;G=K[np.ix_(I,I)];Q=6.+9.*(G-4.)/16.
    L,U=fac.triangular(G+Q)
    V=U@K[I];eps=U@(e.z-A[I])
    m=A+V.T@eps;v=K.diagonal()-(V*V).sum(0)
    return NS(m=m,v=v,I=I,V=V,U=U,e=eps,w=V.T@U,move=np.zeros((len(I),2,6)))

def likelihood(U,eps):
    return np.cumsum(6*np.log(U.diagonal())-.5*(eps*eps).sum(1))

def direct(s,A,e):
    # A query-specific fixed set pooling baseline of the unmodified packet. Last two fields for extended models only.
    w=np.exp(-.5*(s.D[:,e.I].astype(float)/50.)**2)
    w/=w.sum(1,keepdims=True)+.05
    u=e.z-A[e.I];r=e.ms-h.sir(e.z)
    return np.c_[w@u/5,np.broadcast_to(u.mean(0)/5,A.shape),w@r/8,w@e.ms/12]

def bankprefix(c,o,means):
    # Means [N,6,6]; analytically update each expert under fixed R.
    err=c.z[:,:,None]-means[c.ids[:c.l]]
    eps=o.U@err.reshape(c.l,-1)
    pred=means[c.j]+(o.q@eps).reshape(len(c.j),6,6)
    seq=np.cumsum(np.clip(abs(eps),0,8),0)
    t=np.arange(1,c.l+1)
    f=(seq-np.r_[np.zeros_like(seq[:4]),seq[:-4]])/np.minimum(4,t)[:,None]
    return pred,f[c.k].reshape(pred.shape),(seq/t[:,None])[c.k].reshape(pred.shape)

def look(o,c):
    seq=np.cumsum(np.clip(abs(o.eps),0,8),0)
    t=np.arange(1,c.l+1)
    f=(seq-np.r_[np.zeros_like(seq[:4]),seq[:-4]])/np.minimum(4,t)[:,None]
    return f[c.k],(seq/t[:,None])[c.k]

def side(s,c):
    # Time, current and prior radio patterns, no expert ID or future measurements.
    # No dependence on archive, so removing an old measurement for the value test changes only GP posterior.
    k=c.k;l=c.l;h0=c.h
    e=c.ms-h.sir(c.z);d=s.D[np.ix_(c.j,c.ids[:l])].astype(float)
    a=k[:,None]-np.arange(l)
    def mean(z,t):
        end=k+1;start=np.maximum(0,end-t);ac=np.r_[0,np.cumsum(z)]
        return (ac[end]-ac[start])/(end-start)
    def local(t,r):
        u=np.exp(np.minimum(0,-d/r-a/t))*c.seen
        return (u@e)/(.3+u.sum(1))
    m=c.ms
    vals=[m[k]/12,(m[k]-mean(m,4))/8.,e[k]/6,mean(e,3)/6,mean(e,8)/6,mean(e,24)/6,
          mean(e,999)/6,np.sqrt(np.maximum(0,mean(e*e,8)-mean(e,8)**2))/5,
          local(2,24)/6,local(6,100)/6,local(20,200)/6,mean(m<5,8),mean(m<5,24),
          np.log(k+1)/5, np.minimum(c.obs[:,9],200)/50,np.minimum(c.obs[:,10],200)/50,
          np.log1p(c.obs[:,12])/2, np.minimum(c.obs[:,9],100)/(h0*10+10),
          h0/8,np.exp(-h0/3),np.exp(-h0/10),np.exp(-h0/40),
          (c.obs[:,6]+80)/16,c.obs[:,7]/14]
    z=np.stack(vals,1)
    assert z.shape==(len(k),24) and np.isfinite(z).all()
    return np.clip(z,-6,6)

def prior(s,e):
    A=s.prior.T;K=h.border();Kr=h.kernel(s)
    I=e.I
    J=fac.history(K,A,I,e.z,e.ms,e.step)
    R=fac.history(Kr,A,I,e.z,e.ms,e.step)
    D=robust(K,A,e)
    gap=s.D[:,I].min(1)
    L=likelihood(D.U,D.e)[-1]-likelihood(J.U,J.e)[-1]
    spread=np.mean(s.D[np.ix_(I,I)])/100.
    cv=(K.diagonal()-J.v)/20
    dm=np.c_[D.m,D.v,np.full(1024,L),np.zeros((1024,12)),np.full(1024,spread),cv]
    md=fac.mapstats(J,1024,np.minimum(gap/100.,3.))
    direct0=direct(s,A,e)
    full=fac.details(A,A,J.m,R.m,K.diagonal(),J.v,R.v,md,np.zeros((1024,24)),J.past,direct0)
    pt=np.c_[s.xy[I]/100.,(e.z+85)/15,(e.z-A[I])/5,np.zeros((len(I),2))]
    return NS(J=J,R=R,D=D,gap=gap,L=L,spread=spread,cv=cv,dm=dm,full=full,direct=direct0,pt=pt)

def item(s,c,t,base=None):
    A=s.prior.T;K=h.border();Kr=h.kernel(s);j=c.j
    if base is None:base=fac.prefix(c,K,A,None,True)
    if t is not None:
        a=fac.prefix(c,K,A,t.J,True);b=fac.prefix(c,Kr,A,t.R,False);z=fac.prefix(c,K,A,t.D,True)
        md=fac.expstats(a,c,base,t.J,np.minimum(t.gap[j]/100.,3))
        x=fac.details(A[j],base.m,a.m,b.m,base.v,a.v,b.v,md,a.cur,a.past,t.direct[j])
        lr=t.L+(likelihood(z.U,z.eps)-likelihood(a.U,a.eps))[c.k]
        dx=np.c_[z.m,z.v,lr,z.cur[:,:12],np.full(len(j),t.spread),t.cv[j]]
    else:
        a=z=base;b=fac.prefix(c,Kr,A,None,False)
        x=fac.details(A[j],base.m,a.m,b.m,base.v,a.v,b.v,np.zeros((len(j),8)),a.cur,np.zeros((len(j),12)),np.zeros((len(j),14)))
        dx=np.c_[z.m,z.v,np.zeros(len(j)),z.cur[:,:12],np.zeros((len(j),2))]
    return x,dx,a,b

def frame(s,ids,z,j):
    # s contains the coarse map only. z contains as-of measurements.
    l=len(z);k=l-1
    assert ids.shape==(l,) and z.shape==(l,7) and j.shape==(16,) and k in EPOCHS
    dist=s.D[np.ix_(j,ids)];age=k-np.arange(l)
    w=np.exp(-dist/100.-age[None,:]/6.)
    obs=np.full((len(j),26),np.nan)
    obs[:,6:8]=two(s.prior)[j]
    obs[:,9]=dist.min(1);obs[:,10]=dist[:,k];obs[:,12]=w.sum(1)
    return Obj(k=np.full(len(j),k),a=l+np.arange(len(j)),ids=np.r_[ids,j],l=l,j=j,ms=z[:,6],z=z[:,:6],
        h=HORIZ,seen=np.ones((len(j),l),bool),obs=obs,u=np.arange(l),d=w/(.5+w.sum(1)[:,None]),key='asof')

def support(s,t,j,when,at,lr):
    r=s.D[np.ix_(j,t.raw.I)]
    dist=r.min(1);q=r.argmin(1)
    age=when+(at+42-SUB[q])*1.25
    # nearest retained point ages, log likelihood ratio, nearest distance, local effective density, measured site flag
    return np.column_stack([np.ones(len(j)),np.log1p(age/60),np.clip(np.broadcast_to(lr,len(j)),-60,60),
                 dist/100.,np.exp(-.5*(r/50)**2).mean(1),dist==0])

def encode_row(x,dx,sides,cur0,meta,m,cv,er):
    a=np.concatenate([x,dx,sides,cur0,meta,m.reshape(len(x),36),cv.reshape(len(x),42),er.reshape(len(x),42)],axis=1)
    assert a.shape==(len(x),269) and np.isfinite(a).all(),a.shape
    return a.astype('f')

def current(s,ids,z,targets,t,delay=120):
    j=targets.reshape(16);c=frame(s,ids,z,j)
    base=fac.prefix(c,h.border(),s.prior.T,None,True)
    x,dx,a,b=item(s,c,t,base)
    n=len(j)
    if t is None:
        meta=np.zeros((n,6))
    else:
        lr=likelihood(base.U,base.eps)[-1]-likelihood(a.U,a.eps)[-1]
        meta=support(s,t,j,delay,len(ids)-1,lr)
    if t is not None and t.bank is not None:
        m,cv=t.bank;mm,fast,slow=bankprefix(c,b,m)
        v=np.broadcast_to(cv[:,[0,1,2,3,4,5,-1]],(n,6,7))
        er=np.concatenate([slow,look(a,c)[1][:,:,None]],axis=2)
    else:
        mm=np.broadcast_to(x[:,12:18,None],(n,6,6))
        v=er=np.zeros((n,6,7))
    return encode_row(x,dx,side(s,c),base.cur[:,:12],meta,mm,v,er)

def export(s,t,j=None):
    if j is None:j=np.arange(1024)
    n=len(j);u=support(s,t,j,0,0,-60.)
    if t.bank is not None:
        m,cv=t.bank;mm=m[j];v=np.broadcast_to(cv[:,[0,1,2,3,4,5,-1]],(n,6,7))
    else:
        mm=np.broadcast_to(t.J.m[j,:,None],(n,6,6));v=np.zeros((n,6,7))
    return encode_row(t.full[j],t.dm[j],np.zeros((n,24)),np.zeros((n,12)),u,mm,v,np.zeros((n,6,7)))

fac=NS(triangular=triangular,history=history,prefix=prefix,expstats=expstats,mapstats=mapstats,details=details)
ix=np.arange(1024)
XY=np.stack(((ix%32+.5)*10.,(ix//32+.5)*10.),1)
D=np.sqrt(np.square(XY[:,None,:]-XY[None,:,:]).sum(-1))
KR=kernel(NS(D=D))
h=NS(kernel=lambda s:KR, border=border, sir=sir)
