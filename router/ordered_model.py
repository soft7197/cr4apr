"""One system skill vector and three ordered budget intercepts."""
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SETTINGS=tuple((weighting,penalty) for weighting in ("bugs","repositories") for penalty in (.001,.01,.1,1.))


def training_targets(d,rows,weighting):
    y=np.concatenate((d["Y"][None,rows],d["repeat_Y"][:,rows]),axis=0)
    k=np.concatenate(((d["known"]&d["present"])[None,rows],(d["repeat_known"]&d["repeat_present"])[:,rows]),axis=0)
    counts=k.sum(0)
    target=(y*k).sum(0)/np.maximum(counts,1)
    known=counts>0
    weight=known/np.maximum(known.sum(1,keepdims=True),1)
    if weighting=="repositories":
        groups,amount=np.unique(d["repo"][rows],return_counts=True)
        lookup=dict(zip(groups,amount))
        row_weight=np.array([len(rows)/(len(groups)*lookup[r]) for r in d["repo"][rows]])
        weight*=row_weight[:,None]
    assert np.isfinite(target).all() and (target>=0).all() and (target<=1).all()
    return target.astype(np.float64),weight.astype(np.float64)


class OrderedMIRT(nn.Module):
    def __init__(self,target=None,weight=None):
        super().__init__()
        self.skill=nn.Parameter(torch.zeros((9,80),dtype=torch.float64))
        rate=np.full((9,3),.25) if target is None else (((target*weight).sum(0)+.5)/(weight.sum(0)+1)).reshape(9,3)
        rate=np.maximum.accumulate(np.clip(rate,.001,.999),axis=1)
        logits=np.log(rate/(1-rate))
        gaps=np.maximum(np.diff(logits,axis=1),.001)
        self.base=nn.Parameter(torch.tensor(logits[:,0],dtype=torch.float64))
        self.steps=nn.Parameter(torch.tensor(np.log(np.expm1(gaps)),dtype=torch.float64))
        assert sum(p.numel() for p in self.parameters())==747

    def intercepts(self):
        increments=F.softplus(self.steps).cumsum(1)
        return torch.cat((self.base[:,None],self.base[:,None]+increments),dim=1)

    def forward(self,x):
        return ((x @ self.skill.T)[:, :, None] + self.intercepts()[None]).reshape(-1, 27)


def fit(x,target,weight,penalty):
    start=time.monotonic()
    model=OrderedMIRT(target,weight)
    xx,yy,ww=[torch.tensor(v,dtype=torch.float64) for v in (x,target,weight)]
    def objective():
        terms=F.binary_cross_entropy_with_logits(model(xx),yy,reduction="none")
        return (terms*ww).sum()/ww.sum()+penalty/2*model.skill.square().sum()/9
    optimizer=torch.optim.LBFGS(model.parameters(),lr=1.,max_iter=200,history_size=20,
                               tolerance_grad=1e-7,tolerance_change=1e-10,line_search_fn="strong_wolfe")
    before=float(objective().detach())
    def closure():
        optimizer.zero_grad()
        value=objective()
        value.backward()
        return value
    optimizer.step(closure)
    final=closure()
    gradient=max(float(p.grad.abs().max()) for p in model.parameters())
    state=optimizer.state[model.skill]
    diagnostics=dict(initial_objective=before,final_objective=float(final.detach()),
                     gradient_inf=gradient,iterations=int(state["n_iter"]),evaluations=int(state["func_evals"]),
                     seconds=time.monotonic()-start,parameters=sum(p.numel() for p in model.parameters()))
    assert np.isfinite(diagnostics["final_objective"]) and diagnostics["final_objective"]<=before+1e-8
    model.eval()
    return model,diagnostics


def predict(model,x):
    with torch.no_grad():
        p=model(torch.tensor(x,dtype=torch.float64)).sigmoid().numpy().astype(np.float32)
    assert (np.diff(p.reshape(-1,9,3),axis=2)>=-1e-7).all()
    return p


def validation_loss(p,y,known):
    pp=np.clip(p.astype(np.float64),1e-8,1-1e-8)
    terms=-(y*np.log(pp)+(1-y)*np.log1p(-pp))
    eligible=known.any(1)
    per_bug=(terms*known).sum(1)/np.maximum(known.sum(1),1)
    return float(per_bug[eligible].sum()),int(eligible.sum())
