"""Conditional probability predictor and supervised losses for archived features."""
import math

import torch
from torch import nn


NMW=10**((-174+10*math.log10(30000)+7.)/10)

LOG=math.log(10)/10

def dense(i,h,o):
    return nn.Sequential(nn.Linear(i,h),nn.SiLU(),nn.Linear(h,h//2),nn.SiLU(),nn.Linear(h//2,o))

def spatial(mu,var):
    # Sort power, couple serving and competing BS on the physical scale.
    z,k=mu.sort(-1,descending=True)
    v=var.gather(1,k)
    best=z[:,0]
    inter=.3*torch.exp(z[:,1:]*LOG)
    noise=inter.sum(1)+NMW
    g=best-noise.log()/LOG
    # Delta-method propagation through signal and interference powers.
    cv=(inter/noise[:,None]).square()
    uu=v[:,0]+(cv*v[:,1:]).sum(1)
    sigma=(uu+.10).sqrt()
    margin=(5.-g)/sigma
    x=torch.stack([(best+85)/15,(z[:,1]+85)/15,(best-z[:,1])/10,(best-z[:,2])/15,
        (best-z[:,3])/20,(best-z[:,5])/30,g/12,(best-g+90)/15,sigma/4,
        margin.clamp(-8,8)/3,cv.sum(1),v[:,0].sqrt()/4],1)
    return x.clamp(-6,6),g,sigma

class Outcome(nn.Module):
    def __init__(self,split):
        super().__init__()
        self.split=split
        self.forecast=dense(36,64,1)
        if split:self.static=dense(12,24,1)
    def forward(self,m,v,x):
        d,db,sd=spatial(m,v)
        a=self.forecast(torch.cat([d,x],1)).flatten()
        if self.split:
            # Conditional risk  P(weak)=P(static weak)+P(static ok)P(flip | static ok)
            s=torch.sigmoid((1.55*(5-db)/sd).clamp(-9,9)+self.static(d).flatten())
            f=torch.sigmoid(a)
            return s+(1.-s)*f,s,f
        return torch.sigmoid((1.3*(5-db)/torch.sqrt(sd.square()+5)).clamp(-6,6)+a),None,None

def adjust(var,info,g):
    # Conservative diagonal extension: single-site information with mixture spread,
    # allowing an increase in uncertainty. Capping is fixed prior to evaluation.
    amount=(g*(2-g))*info
    return torch.minimum((var-amount).clamp_min(.012),var*2.0+.04).maximum(var*.25)

ARMS29=('rawWM','wm','gp','gpSignal','six','mean','variance','state','cut','joint','noSix','noAge')

GATES={'cut','joint','noSix','noAge'}

CONTEXT={'state'}|GATES

def expand6(x):return x.expand(-1,6)

def moments(a,b,v,u,w):
    return a+w*(b-a),(1-w)*v+w*u+w*(1-w)*(a-b).square()

class RadioWM(nn.Module):
    def __init__(self,arm):
        super().__init__()
        assert arm in ARMS29
        self.arm=arm
        self.head=Outcome(True)
        if arm in CONTEXT:
            self.extra=dense(15,32,24)
            nn.init.zeros_(self.extra[-1].weight);nn.init.zeros_(self.extra[-1].bias)
        if arm in GATES:
            # Station-shared, learned expert log-weight offsets, trust and real-time correction.
            self.gate=dense(30,40,10)
            nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
    def calibrate(self,row):
        x=row[:,:85];d=row[:,85:107];r=row[:,143:149]
        has=r[:,0:1];age=r[:,1:2] if self.arm!='noAge' else r[:,1:2]*0
        mu0=x[:,6:12];v0=expand6(x[:,24:25])
        j=x[:,12:18];vj=expand6(x[:,25:26])
        md=d[:,:6];vd=expand6(d[:,6:7])
        u0=row[:,131:137];i0=row[:,137:143]
        zero=torch.zeros_like(mu0)
        now=mu0+u0;nv=adjust(v0,i0,1.)
        if self.arm=='rawWM':return x[:,:6],torch.full_like(v0,20.),zero,zero,zero
        if self.arm=='wm':return now,nv,zero,zero,zero
        if self.arm=='gp':return j,vj,zero,zero,zero
        if self.arm=='gpSignal':return j+x[:,35:41],adjust(vj,x[:,41:47],1.),zero,zero,zero
        bank=row[:,149:185].reshape(-1,6,6)
        cv=row[:,185:227].reshape(-1,6,7)
        er=row[:,227:].reshape(-1,6,7)
        if self.arm=='six':
            sel=bank.gather(2,cv[:,:,:6].argmin(2,keepdim=True)).squeeze(2)
            return torch.where(has.bool(),sel,mu0),vj+has*(sel-j).square(),expand6(has),zero,zero
        # Restrict the control to the GP and online evidence. No six-expert outputs or scores.
        if self.arm=='noSix':
            bank=j[:,:,None].expand(-1,-1,6)
            cv=cv[:,:,6:].expand(-1,-1,7);er=er[:,:,6:].expand(-1,-1,7)
        # Fixed evidence uses the matched spatial holdout MAE in dB.
        relcv=cv[:,:,:6]-cv[:,:,6:];relerr=er[:,:,:6]-er[:,:,6:]
        delta=bank-j[:,:,None]
        lD=d[:,7:8].clamp(-45,45)
        l0=r[:,2:3]
        g=zero[:,:,None].expand(-1,-1,10)
        if self.arm in GATES:
            # Identical station embedding for all six stations. Quantities at the prefix only.
            ns=torch.stack([expand6(has),expand6(age),expand6(r[:,3:4]),expand6(r[:,4:5]),
                expand6(lD/10),expand6(l0/10),vj.sqrt()/4,v0.sqrt()/4,(j-mu0)/5,(j-md)/5,
                (j-j.max(1,keepdim=True).values)/10.,x[:,35:41]*3],2)
            f=torch.cat([relcv,relerr,delta/5.,ns],2)
            g=self.gate(f.clamp(-5,5)).tanh()
        logits=-relcv.clamp(-4,4)-.5*relerr.clamp(-4,4)-math.log(18.)+2.5*g[:,:,:6]
        if self.arm=='noSix':logits=logits*0.-100.
        w=torch.softmax(torch.cat([logits,zero[:,:,None]],2),dim=2)
        w6=w[:,:,:6];share=w6.sum(2)
        corr=(w6*delta).sum(2)
        # Spatial uncertainty = GP measurement variance plus disagreement around the mixture mean.
        spread=((w6*delta.square()).sum(2)-corr.square()).clamp_min(0.)
        gain=1.+g[:,:,8]
        mj=j+corr+gain*x[:,35:41]
        vs=adjust(vj,x[:,41:47],gain)+spread
        gd=1.+g[:,:,9]
        dm=md+gd*d[:,8:14];dv=adjust(vd,d[:,14:20],gd)
        # Three possible explanations of disagreement: retained, degraded, unrelated history.
        # Common evidence is corrected by local, learned station-specific trust.
        ld=expand6(lD)-math.log(4.)+3*g[:,:,6]
        lf=expand6(l0)-math.log(4.)+3*g[:,:,7]
        trust=torch.softmax(torch.stack([zero,ld,lf],2),dim=2)
        drop=trust[:,:,2];drift=trust[:,:,1]
        mix=trust[:,:,0]*mj+drift*dm+drop*now
        var=trust[:,:,0]*(vs+(mj-mix).square())+drift*(dv+(dm-mix).square())+drop*(nv+(now-mix).square())
        # No archive or scores during the cold start. Learn only the current observation update.
        cold=mu0+gain*u0;coldv=adjust(v0,i0,gain)
        M=torch.where(has.bool(),mix,cold)
        V=torch.where(has.bool(),var,coldv)
        if self.arm=='mean':V=nv
        return M,V,has*(1.-drift-drop)*share,has*drift,has*drop
    def forward(self,row):
        m,v,share,drift,drop=self.calibrate(row)
        if self.arm=='cut':
            m,v,share,drift,drop=(u.detach() for u in (m,v,share,drift,drop))
        side0=row[:,107:131]
        if self.arm in CONTEXT:
            u=row[:,143:149]
            age=u[:,1:2] if self.arm!='noAge' else u[:,1:2]*0
            meta=torch.cat([(m-row[:,:6])/5,u[:,:1],age,u[:,2:3]/10,u[:,3:6],
                       share.mean(1,True),drift.mean(1,True),drop.mean(1,True)],1)
            side0=side0+self.extra(meta.clamp(-6,6))
        return self.head(m,v,side0)

def risk_loss(model,a,b):
    p,s,f=model(a)
    y,t,hz=b[:,0],b[:,1],b[:,8]
    aweight=1.+(hz==4).float()
    prob=((y-p).square()*aweight).sum()/aweight.sum()
    aux=((s-t).square()+(1-t)*(f-y).square()).mean()
    # Sum of probabilities approximates expected weak slots. Pairing never requires a differentiable decision.
    def contrast(z):return z.reshape(-1,2,8).mean(2).diff(dim=1)
    pair=(contrast(p)-contrast(y)).square().mean()
    return prob+.15*aux+.12*pair,torch.stack([prob.detach(),aux.detach(),pair.detach()])

def physical_loss(model,a,y):
    m,v,*_=model.calibrate(a)
    e=m-y
    rel=e-e.mean(1,keepdim=True)
    val=.012*e.abs().mean()+.005*rel.abs().mean()+.002*((v+.10).log()+e.square()/(v+.1)).mean()
    return val

def gradient_values(net,x,y,a,b):
    z,_=risk_loss(net,x,y)
    if net.arm not in GATES:return []
    def gradient(q):
        g=torch.autograd.grad(q,list(net.gate.parameters()),allow_unused=True)
        return float(sum(float(t.detach().abs().sum()) for t in g if t is not None))
    p=gradient(z);m=gradient(physical_loss(net,a,b))
    result=[p,m]
    assert m>0 and ((p==0) if net.arm=='cut' else p>0),result
    return result
