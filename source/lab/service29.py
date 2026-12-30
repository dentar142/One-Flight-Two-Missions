"""Sealed offline radio replay. Only candidate indices for all alternatives and selected prefixes feed the WM."""
from net29 import *
from copy import copy
from collections import defaultdict
from time import perf_counter
BMODELS={'default':'default','current':'instant','static':'static','snapshot':'snapshot','coarse':'coarse',
         'frozen':'frozen','frozenPoint':'frozen','frozenGP':'frozenGP',**{a:a for a in ARMS29},
         'jointPoint':'joint'}
BANKSRC=('default','joint','frozen')
MAPS={'frozen':('frozen','frozen'),'frozenDefault':('default','frozen'),'gpFrozen':('frozen','gp'),
      'sixFrozen':('frozen','six'),'gpOwn':('gp','gp'),'jointDefault':('default','joint'),
      'frozenJoint':('joint','frozen'),**{a:('joint',a) for a in ('gp','six','state','cut','joint','noSix','noAge')}}
# (B source, inference method, age in seconds). Unused packets are not materialized as model inputs.
BASE={'frozen':('frozen','frozen',120),'frozenClear':(None,'frozen',120),
      'frozenDefault':('default','frozen',120),'frozenGP':('frozen','frozenGP',120),
      'frozenJoint':('joint','frozen',120),'joint':('joint','joint',120),
      'jointClear':(None,'joint',120),'jointDefault':('default','joint',120),
      **{a:('joint',a,120) for a in ['gp','gpSignal','cut','noSix','noAge','state','six']}}
EXTEND={'default':(None,'default',120),'snapshot':(None,'snapshot',120),'coarse':(None,'coarse',120),
        'wm':(None,'wm',120),'rawWM':(None,'rawWM',120),
        'mean':('joint','mean',120),'variance':('joint','variance',120),
        'jointAge30':('joint','joint',30),'jointAge480':('joint','joint',480),
        'gpOwn':('gp','gp',120),'gpClear':(None,'gp',120),'sixFrozen':('frozen','six',120),
        'jointFrozen':('frozen','joint',120),'gpFrozen':('frozen','gp',120),
        'frozenPoint':('frozen','frozen',120),'jointPoint':('joint','joint',120),
        'frozenClearPoint':(None,'frozen',120),'jointClearPoint':(None,'joint',120),
        'frozenOwnPoint':('frozenPoint','frozen',120),
        'jointPerm':('joint','joint',120)}
def configs(phase):
    return {**BASE,**(EXTEND if phase=='stable' else {})}
def dsha(s):return hashlib.sha256(s).hexdigest()
def samsha(v):return dsha(np.ascontiguousarray(v).tobytes())
def mapfile(tag,arm):return Path('data/export')/tag/(arm+'.npz')
def alters(tag,i):return (i+2)%5
# jointPerm uses a different B recording in the same district to quantify spatial support dependence.
def packetids(tag,src,name):
    if src is None:return np.full(15,'cleared')
    ages=np.array([samsha(w) for w in source(tag,src)])
    if name=='jointPerm':ages=ages[[alters(tag,i) for i in REPS]]
    return np.repeat(ages,3)
def memories(s,tag,src):
    idx=source(tag,src)
    return [getmem(s,w,bankp(tag,src,i) if src in BANKSRC else None) for i,w in enumerate(idx)]
def spaced(t):return [q for q in t for _ in STYLE]
def candstate(s,items,arm,elapsed,archive):
    rows=[]
    for n,(ids,obs,targets) in enumerate(items):
        key=(n,ids.tobytes(),elapsed)
        if key not in archive['known']:
            t=archive['mem'][n]
            if t is not None and arm in (set(ARMS29)-{'gp','gpSignal','wm','rawWM','noSix'}):
                assert t.bank is not None
            archive['known'][key]=current(s,ids,obs,targets,t,elapsed)
        rows.append(archive['known'][key])
    return torch.from_numpy(np.concatenate(rows))
def frozen_preds(row,arm):
    d=object.__new__(pr.RadioBatch);d.device='cpu';d.train=False;d.old=False
    d.x=row[:,:85];d.dx=row[:,85:107];d.side=row[:,107:131]
    d.qid=torch.arange(len(row));d.mid=d.qid;d.size=len(row)
    if arm=='coarse':
        d.x=d.x.clone();d.dx=d.dx.clone()
        d.x[:,12:18]=d.x[:,:6];d.x[:,25]=20;d.x[:,35:47]=0;d.dx[:,7]=-30.
    f='J' if arm=='frozenGP' else MAIN
    return torch.stack([pr.loadnet(f,sd,'cpu').prediction(d,d.qid)[0] for sd in pr.seeds])
def cheap(s,items,arm):
    rv=[]
    for ids,z,targets in items:
        q=s.prior.T[targets.ravel()]
        if arm=='default':v=np.full(16,.5)
        elif arm=='instant':v=np.full(16,ndtr(5-z[-1,-1]))
        elif arm=='static':v=ndtr(5-h.sir(q))
        elif arm=='snapshot':v=ndtr(5-(h.sir(q+(z[-1,:6]-s.prior.T[ids[-1]]))+z[-1,6]-h.sir(z[-1:,:6])[0]))
        else:raise KeyError(arm)
        rv.append(v)
    return np.repeat(np.stack(rv)[:,None,:],5,axis=1)
@torch.inference_mode()
def forecasts(s,items,arm,elapsed,archive):
    if arm in ('default','instant','static','snapshot'):return cheap(s,items,arm)
    a=candstate(s,items,arm,elapsed,archive)
    if arm in ('frozenGP','frozen','coarse'):p=frozen_preds(a,arm)
    else:p=torch.stack([predictarm(arm,sd)(a)[0] for sd in pr.seeds])
    assert torch.isfinite(p).all() and p.min()>=0 and p.max()<=1
    return p.reshape(5,len(items),16).transpose(0,1).contiguous().numpy()
def playbook(s,views,archive,arm,by5=False,elapsed=120,forced=None,swap_first=False,logging=False):
    # Forced histories are logged as separate one-step counterfactual diagnostics only.
    ids=np.stack([w['ids'] for w in views]);obs=np.stack([w['obs'] for w in views])
    n=len(views);ix=np.arange(n)
    assert np.array_equal(ids[:,0,:3],ids[:,1,:3]) and np.array_equal(obs[:,0,:3],obs[:,1,:3])
    ids0,obs0=ids[:,0,:3].copy(),obs[:,0,:3].copy()
    probs=[];decisions=[];allseeds=[];received=[]
    for step,k in enumerate(EPOCHS):
        assert ids0.shape==(n,k+1) and obs0.shape==(n,k+1,7)
        # All rows at this step share the single causal prefix. No reference to a future reading passes to forecasts.
        items=[(ids0[j].copy(),obs0[j].copy(),ids[j,:,k+1:k+9].copy()) for j in ix]
        pp=forecasts(s,items,arm,elapsed,archive).reshape(n,5,2,8)
        p=pp.astype(float).mean(1)
        scores=p[:,:,3] if by5 else p.sum(2)
        b=preference(scores,np.array([w['default'][step] for w in views]))
        if step==0 and swap_first:b=1-b
        actual=b if forced is None else forced[:,step]
        decisions.append(b);probs.append(p);allseeds.append(pp);received.append(actual)
        ids0=np.concatenate([ids0,ids[ix,actual,k+1:k+9]],axis=1)
        obs0=np.concatenate([obs0,obs[ix,actual,k+1:k+9]],axis=1)
    ans=dict(actions=np.stack(decisions,1),risk=np.stack(probs,1),seedrisk=np.stack(allseeds,1),
             ids=ids0,obs_digest=np.array([samsha(q) for q in obs0]),used=np.stack(received,1))
    if logging:ans.update(wire=outgoing(ids0,obs0))
    return ans
def match(a,b):
    for k in ('actions','ids','obs_digest','risk','seedrisk'):
        assert np.array_equal(a[k],b[k]),k
def first(tag):
    setup();s=prioronly(tag);views=book(tag,'B')
    cache={'known':{},'mem':[None]*5}
    b={}
    for name,arm in BMODELS.items():
        p=bpath(tag,name)
        if not p.exists():save(p,**playbook(s,views,cache,arm,by5=name.endswith('Point'),logging=True))
        b[name]=read(p)
    assert all(np.array_equal(b['default'][k],b['current'][k]) for k in ['actions','wire','ids'])
    for key in ('frozen','joint'):
        match(b[key],playbook(s,views,{'known':{},'mem':[None]*5},key,logging=False))
def buildone(arg):
    tag,i=arg;setup();s=prioronly(tag);seen={}
    for src in BANKSRC:
        buf=source(tag,src)[i];key=samsha(buf);p=bankp(tag,src,i)
        if key not in seen:
            t=getmem(s,buf);fitbank(s,i,tag+'|B'+str(i),t.raw,p)
            seen[key]=p
        elif not p.exists():
            # Identical per-index inputs including matched-validation seed. Separate copies.
            from shutil import copyfile
            p.parent.mkdir(exist_ok=True,parents=True);copyfile(seen[key],p)
        getbank(p,getmem(s,buf).raw)
@torch.inference_mode()
def mapout(s,t,arm):
    if arm=='frozen':
        a=expit(np.clip(t.L,-30.,30.))
        M=t.J.m+a*(t.D.m-t.J.m)
        V=(1-a)*t.J.v[:,None]+a*t.D.v[:,None]+a*(1-a)*(t.D.m-t.J.m)**2
        return M,np.sqrt(V),np.array([0.,a,0.])
    z=torch.tensor(export(s,t))
    q=[predictarm(arm,sd).calibrate(z) for sd in pr.seeds[:1 if arm in ('gp','six','state') else 5]]
    mu=torch.stack([a[0] for a in q]).double();var=torch.stack([a[1] for a in q]).double()
    mean=mu.mean(0);v=var.mean(0)+(mu-mean).square().mean(0)
    diagnostics=np.array([np.mean([a[k].numpy() for a in q]) for k in (2,3,4)])
    return mean.numpy(),v.sqrt().numpy(),diagnostics
def publish(tag):
    setup();s=prioronly(tag)
    mem={src:memories(s,tag,src) for src in set(q[0] for q in MAPS.values())}
    for name,(src,arm) in MAPS.items():
        f=mapfile(tag,name)
        if f.exists():continue
        out=[mapout(s,t,arm) for t in mem[src]]
        mu,sd,gate=[np.stack(p) for p in zip(*out)]
        assert mu.shape==sd.shape==(5,1024,6) and np.isfinite(mu).all() and (sd>0).all()
        save(f,mu=mu.astype('f'),sd=sd.astype('f'),gate=gate,donor=src,
             wire_hash=np.array([samsha(w) for w in source(tag,src)]))
def second(tag):
    setup();s=prioronly(tag)
    table={src:spaced(memories(s,tag,src)) for src,a,l in set(configs('stable').values()) if src is not None}
    table[None]=[None]*15
    table['perm']=spaced([table['joint'][alters(tag,i)*3] for i in REPS])
    for ph in SCENES:
        views=book(tag,'C',ph);cache={src:{'known':{},'mem':v} for src,v in table.items()}
        for name,(src,arm,elapsed) in configs(ph).items():
            path=cpath(tag,ph,name)
            if path.exists():continue
            out=playbook(s,views,cache['perm' if name=='jointPerm' else src],arm,name.endswith('Point'),elapsed)
            save(path,**out,wire_hash=packetids(tag,src,name))
        if ph=='stable':
            for policy in ('joint','frozen'):
                on=read(cpath(tag,ph,policy));off=read(cpath(tag,ph,policy+'Clear'))
                for pref,ref,alt in [('on',on,policy+'Clear'),('off',off,policy)]:
                    src=None if pref=='on' else policy
                    pth=cpath(tag,ph,'shadow_'+policy+'_'+pref)
                    if pth.exists():continue
                    z=playbook(s,views,cache[src],policy,forced=ref['actions'])
                    assert np.array_equal(z['obs_digest'],ref['obs_digest'])
                    save(pth,**z,wire_hash=packetids(tag,src,alt))
def launch(mode,co,n):
    require('FIT','SERVICE');tags=TAGS[co];assert co!='train'
    if co in ('confirm','replicate'):require('READY')
    if mode=='B':
        require(co+'_BDATA');fn=first;args=tags;out=[bpath(t,a) for t in tags for a in BMODELS];name=co+'_BOUT'
    elif mode=='apb':
        require(co+'_BOUT');fn=buildone;args=list(product(tags,REPS))
        out=[bankp(t,src,i) for t,i in args for src in BANKSRC];name=co+'_BANK'
    elif mode=='map':
        require(co+'_BANK');fn=publish;args=tags
        out=[mapfile(t,a) for t in tags for a in MAPS];name=co+'_MAPOUT'
    elif mode=='C':
        require(co+'_MAPOUT',co+'_CDATA');fn=second;args=tags;out=[cpath(t,p,a) for t in tags for p in SCENES for a in configs(p)]
        out+=[cpath(t,'stable','shadow_'+q+'_'+r) for t in tags for q in ('joint','frozen') for r in ('on','off')]
        name=co+'_COUT'
    else:raise ValueError(mode)
    begin(name);forkentry(fn,args,n);seal(name,out)
if __name__=='__main__':launch(sys.argv[1],sys.argv[2],int(sys.argv[3]))

