"""Fresh synthetic signal books. One family of seeds per split. Generation is separate from scoring."""
import library28 as lib
from receiver28 import *
from legacy27 import fitbank
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
import hashlib,sys,time
from functools import lru_cache
import json
N={'pilot':2,'train':160,'dev':16,'confirm':64,'replicate':128}
TAGS={co:[f'relay29v1_{co}{i:03d}' for i in range(n)] for co,n in N.items()}
def split(tag):
    co=tag[10:-3]
    assert tag in TAGS[co]
    return co
lib.group=split
lib.COHORT=TAGS
def lock(name):return Path('locks')/(name+'.sha256')
def forkentry(fun,args,n):
    assert 0<n<=40
    t=time.perf_counter()
    with ProcessPoolExecutor(max_workers=n) as pool:
        for i,v in enumerate(pool.map(fun,args)):
            if i in (0,len(args)-1) or (i+1)%20==0:print(fun.__name__,i+1,len(args),round(time.perf_counter()-t,2),flush=True)
def begin(log):assert not lock(log).exists(),log
def require(*keys):
    for key in keys:assert lock(key).is_file(),key
def book(tag,part,ph='stable'):
    if part=='B':return [read(bookpath(tag,code(i,'B'),'stable')) for i in REPS]
    return [read(bookpath(tag,code(i,j),ph)) for i,j in product(REPS,STYLE)]
def sample(arr,actions):
    v=np.concatenate([np.zeros((len(actions),3),int),np.repeat(actions,8,axis=1)],axis=1)
    return arr[np.arange(len(v))[:,None],v,np.arange(43)[None,:]]
SUB=np.rint(np.linspace(0,42,30)).astype(int)
def observe(views,actions):
    ids=sample(np.stack([q['ids'] for q in views]),actions)
    zz=sample(np.stack([q['obs'] for q in views]),actions)
    assert all(len(np.unique(row))==43 for row in ids)
    return ids,zz
def outgoing(ids,z):
    ans=[]
    for j,u in zip(ids,z):
        w=encode(j[SUB],u[SUB,:6],np.zeros(len(SUB),int))
        assert len(w)==780
        x,y,_,_=decode(w,30)
        assert np.array_equal(x,j[SUB]) and np.array_equal(y,u[SUB,:6].astype('f'))
        ans.append(np.frombuffer(w,dtype='u1'))
    return np.stack(ans)
def bpath(tag,src):return BPATH/tag/(src+'.npz')
def cpath(tag,ph,src):return CPATH/tag/ph/(src+'.npz')
def bankp(tag,src,i):return Path('data/apb')/tag/src/f'B{i}.npz'
def source(tag,src):return read(bpath(tag,src),['wire'])['wire']
def initb(tag):
    setup()
    lib.before(tag)
    co=split(tag)
    if co=='train':
        views=book(tag,'B')
        b=np.stack([x['default'] for x in views])
        ids,z=observe(views,b)
        content(bpath(tag,'default'),actions=b,ids=ids,wire=outgoing(ids,z))
def trainbank(pair):
    tag,i=pair
    setup()
    s=prioronly(tag)
    w=source(tag,'default')[i].tobytes()
    v=fromwire(s,w)
    fitbank(s,i,tag+'|B'+str(i),v.raw,bankp(tag,'default',i))
def gen(part,co,n):
    tags=TAGS[co];dest=co+'_'+part+'DATA'
    begin(dest);require('PLAN','CHOICE','WEIGHTS')
    if co in ['confirm','replicate']:require('FIT','READY')
    if part=='B':
        forkentry(initb,tags,n)
        files=[p for t in tags for p in list((RAD/t).glob('stable/B*.npz'))+list((ST/t).glob('stable/B*.npz'))+[RAD/t/'prior.npz',ST/t/'Bground.npz']]
        assert len(files)==12*len(tags);seal(dest,files)
        if co=='train':seal(co+'_BOUT',[bpath(t,'default') for t in tags])
    elif part=='C':
        require(co+'_BOUT');forkentry(lib.after,tags,n)
        files=[p for t in tags for p in list((RAD/t).glob('*/C*.npz'))+list((ST/t).glob('*/C*.npz'))+list((ST/t).glob('*/T*.npz'))]
        assert len(files)==175*len(tags);seal(dest,files)
    elif part=='bank':
        assert co=='train';require(co+'_BOUT')
        tasks=list(product(tags,REPS))
        forkentry(trainbank,tasks,n)
        seal(dest,[bankp(t,'default',i) for t,i in tasks])
    else:raise ValueError(part)
if __name__=='__main__':gen(sys.argv[1],sys.argv[2],int(sys.argv[3]))

