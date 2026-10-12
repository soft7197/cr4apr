import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
SETTINGS=((16,.1),(16,1.),(32,.1),(32,1.))

class Residual(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(80,width),nn.Tanh(),nn.Dropout(.1),nn.Linear(width,16),nn.Tanh())
        self.skill=nn.Parameter(torch.zeros(27,16))
    def forward(self,x,base):
        b=base.reshape(-1,9,3)
        delta=(self.mlp(x)@self.skill.T).reshape(-1,9,3)
        increments=(b[:,:,1:]-b[:,:,:-1]).clamp_min(1e-7)
        inverse=increments+torch.log(-torch.expm1(-increments))
        first=b[:,:,:1]+delta[:,:,:1]
        higher=first+F.softplus(inverse+delta[:,:,1:]).cumsum(2)
        corrected=torch.cat((first,higher),dim=2).reshape(-1,27)
        return corrected-base

def binary_loss(logits,y,k):
    n=k.sum(1)
    return ((F.binary_cross_entropy_with_logits(logits,y,reduction='none')*k).sum(1)/n.clamp_min(1))[n>0].mean()

def fit(x,base,target,mask,setting,seed,xv=None,bv=None,yv=None,kv=None,epochs=200):
    torch.manual_seed(seed);width,penalty=setting
    m=Residual(width);opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
    xx,bb,yy,kk=[torch.tensor(v,dtype=torch.float32) for v in (x,base,target,mask)]
    if xv is not None:vv,vb,vy,vk=[torch.tensor(v,dtype=torch.float32) for v in (xv,bv,yv,kv)]
    best,state,selected,stale=float('inf'),None,10,0;history=[]
    for ep in range(1,epochs+1):
        m.train();opt.zero_grad();r=m(xx,bb)
        loss=binary_loss(bb+r,yy,kk)+penalty*r.square().mean()
        loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        if ep%10==0 or ep==epochs:
            m.eval()
            with torch.no_grad():
                rec=dict(epoch=ep,train_loss=float(binary_loss(bb+m(xx,bb),yy,kk)))
                if xv is not None:
                    score=float(binary_loss(vb+m(vv,vb),vy,vk));rec['validation_loss']=score
                    if score<best-1e-6:best,selected,stale=score,ep,0;state=copy.deepcopy(m.state_dict())
                    else:stale+=1
                history.append(rec)
            if xv is not None and stale>=4:break
    if xv is not None:m.load_state_dict(state)
    m.eval();return m,selected if xv is not None else epochs,history

def predict(m,x,base):
    with torch.no_grad():
        bb=torch.tensor(base,dtype=torch.float32)
        p=(bb+m(torch.tensor(x,dtype=torch.float32),bb)).sigmoid().numpy()
    assert (np.diff(p.reshape(-1,9,3),axis=2)>=-1e-7).all()
    return p
