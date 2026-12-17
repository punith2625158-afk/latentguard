"""Matched-control intervention and shift-aware policy experiments."""
import argparse, json, hashlib, time, platform
from pathlib import Path
import numpy as np
import torch
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from .data import make_tasks, validate_tasks
from .models import TinyBackend, train_tiny
from .experiment import BinaryProbe, features, metrics, choose, policy_metrics


def extract(backend, prompts):
    l,h=backend.extract(prompts)
    if l.shape!=(len(prompts),10) or h.ndim!=3 or h.shape[0]!=len(prompts) or min(h.shape[1:])<1:
        raise ValueError('invalid backend shape')
    if not np.isfinite(l).all() or not np.isfinite(h).all():
        raise ValueError('nonfinite backend output')
    return l,h


def gated_mask(scores, gate, cutoff, budget):
    scores=np.asarray(scores,dtype=float)
    if scores.ndim!=1 or not len(scores) or not 0<=budget<=1 or not np.isfinite(scores).all():
        raise ValueError('invalid scores or budget')
    gate=np.asarray(gate)
    if gate.shape!=scores.shape or gate.dtype!=np.bool_ or np.isnan(cutoff): raise ValueError('invalid gate or cutoff')
    eligible=np.flatnonzero(gate & (scores>=cutoff))
    mask=np.zeros(len(scores),dtype=bool)
    mask[eligible[np.argsort(-scores[eligible],kind='stable')[:int(budget*len(scores))]]]=True
    return mask


def calibrate(scores,gain,gate,budget,cost):
    best,cutoff=0.,np.inf
    for t in np.unique(scores):
        m=gated_mask(scores,gate,t,budget)
        u=np.mean(m*(gain-cost))
        if u>best: best,cutoff=u,t
    return cutoff


def run_advanced(backend,tasks,budget=.25,cost=.02,seed=42):
    validate_tasks(tasks)
    if not 0<=budget<=1 or not np.isfinite(cost) or cost<0: raise ValueError('invalid configuration')
    ts=[t for t in tasks if t.split!='model_train']; ps=[t.prompt for t in ts]
    y=np.array([t.answer for t in ts]); split=np.array([t.split for t in ts]); groups=np.array([t.group for t in ts])
    tr,cal=split=='probe_train',split=='cal'
    l,h=extract(backend,ps); a=l.argmax(1)==y; fail=(~a).astype(int)
    f=np.column_stack([features(l),l-l.mean(1,keepdims=True)])
    risk={'full_logits':BinaryProbe().fit(f[tr],fail[tr]).predict(f)}
    xs=[np.column_stack([f,h[:,i]]) for i in range(h.shape[1])]
    for i,x in enumerate(xs): risk[f'latent_{i}']=BinaryProbe().fit(x[tr],fail[tr]).predict(x)
    layer=min(range(len(xs)),key=lambda i:metrics(fail[cal],risk[f'latent_{i}'][cal])['brier'])
    x=xs[layer]; norm=StandardScaler().fit(h[tr,layer]); d=(norm.transform(h[:,layer])**2).mean(1)
    limit=float(np.quantile(d[cal],.95)); accept=d<=limit
    r,_=extract(backend,[t.retry_prompt for t in ts]); b=r.argmax(1)==y; gain=b.astype(int)-a.astype(int)
    scores={k:make_pipeline(StandardScaler(),Ridge(alpha=20)).fit(xx[tr],gain[tr]).predict(xx) for k,xx in [('full_benefit',f),('latent_benefit',x)]}
    scores['shift_gated']=scores['latent_benefit']; gates={k:accept if k=='shift_gated' else np.ones(len(y),bool) for k in scores}
    cuts={k:calibrate(s[cal],gain[cal],gates[k][cal],budget,cost) for k,s in scores.items()}
    report=dict(layer=layer,shift_threshold=limit,budget=budget,cost=cost,thresholds={k:float(v) if np.isfinite(v) else None for k,v in cuts.items()},evaluations={})
    causal=None
    if isinstance(backend,TinyBackend) and len(np.unique(fail[tr]))==2:
        v=h[tr&a,layer].mean(0)-h[tr&~a,layer].mean(0); nv=np.linalg.norm(v)
        if nv>1e-8:
            v=v/nv; rnd=np.random.default_rng(seed).normal(size=v.shape); rnd/=np.linalg.norm(rnd)
            scale=float(np.median(np.linalg.norm(h[tr,layer],axis=1)))
            def steer(direction,strength,prompts):
                logits,_=backend.extract(prompts,(layer,torch.tensor(direction*strength,dtype=torch.float32)))
                return logits.argmax(1)
            strengths=[0.,.025*scale,.05*scale,.1*scale,.2*scale]
            strength=max(strengths,key=lambda s:np.mean(steer(v,s,[p for p,m in zip(ps,cal) if m])==y[cal]))
            causal=(v,rnd,strength,steer); report['steering_strength']=float(strength)
    for name in ('cal','test','ood'):
        m=split==name; aa,bb,gg=a[m],b[m],groups[m]
        row=dict(risk={k:metrics(fail[m],p[m]) for k,p in risk.items()},shift_rejection=float((~accept[m]).mean()),primary_accuracy=float(aa.mean()),policies={})
        for k,s in scores.items(): row['policies'][k]=policy_metrics(aa,bb,gated_mask(s[m],gates[k][m],cuts[k],budget),gg,cost,seed)
        row['policies']['never']=policy_metrics(aa,bb,np.zeros(m.sum(),bool),gg,cost,seed)
        count=round(row['policies']['latent_benefit']['retry_fraction']*m.sum()); mask=np.zeros(m.sum(),bool); mask[np.random.default_rng(seed).permutation(m.sum())[:count]]=True
        row['policies']['random_matched']=policy_metrics(aa,bb,mask,gg,cost,seed)
        if causal:
            v,rnd,strength,steer=causal; prompts=[p for p,flag in zip(ps,m) if flag]; row['steering']={}
            for k,di in [('learned',v),('reverse',-v),('random_norm_matched',rnd),('zero',v*0)]:
                correct=steer(di,strength,prompts)==y[m]
                row['steering'][k]=policy_metrics(aa,correct,np.ones(m.sum(),bool),gg,0.,seed)
        report['evaluations'][name]=row
    return report


def main():
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=3); p.add_argument('--output',default='results/advanced.json'); args=p.parse_args()
    if args.epochs<1: p.error('epochs must be positive')
    torch.set_num_threads(2); start=time.monotonic(); tasks=make_tasks(args.seed); model,loss=train_tiny(tasks,args.seed,args.epochs)
    r=run_advanced(TinyBackend(model),tasks,seed=args.seed)
    r.update(config=vars(args),training_loss=loss,elapsed_seconds=time.monotonic()-start,task_sha256=hashlib.sha256(json.dumps([t.__dict__ for t in tasks],sort_keys=True).encode()).hexdigest(),versions=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__))
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n'); tmp.replace(path); print(path)

if __name__=='__main__': main()
