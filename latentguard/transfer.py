"""Source-only cross-model probes with full-vocabulary controls.

All transfer features have fixed dimensions regardless of model width/depth.
Target test labels are used only to score frozen source probes.
"""
import argparse
import gc
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from .experiment import BinaryProbe, features, metrics
from .pretrained import tasks, token_boundary

DEPTHS=(.25,.5,.75,1.)
def latent_summary(h):
    h=np.asarray(h,dtype=np.float64)
    if h.ndim!=3 or min(h.shape)<1 or not np.isfinite(h).all():
        raise ValueError("expected finite N x layers x width activations")
    idx=[min(h.shape[1]-1,int(np.ceil(q*h.shape[1]))-1) for q in DEPTHS]
    x=h[:,idx,:]
    rms=np.sqrt((x*x).mean(axis=-1,keepdims=True))
    z=x/np.maximum(rms,1e-8)
    cols=[z.mean(-1),np.abs(z).mean(-1),(np.abs(z)<.1).mean(-1),
          (np.abs(z)>2).mean(-1),(z**4).mean(-1)]
    cos=(z[:,1:]*z[:,:-1]).mean(-1)
    return np.column_stack([*cols,cos])

def full_features(logits,candidates):
    if logits.ndim!=2 or candidates.shape!=(len(logits),10):
        raise ValueError("invalid logit/candidate shape")
    if not torch.isfinite(logits).all() or candidates.min()<0 or candidates.max()>=logits.shape[1]:
        raise ValueError("invalid logits or candidates")
    if torch.any(torch.sort(candidates,dim=1).values.diff(dim=1)==0):
        raise ValueError("duplicate candidates")
    logits=logits.float()
    logp=logits.log_softmax(dim=1)
    probs=logp.exp()
    top=probs.topk(2,dim=1).values
    digit_logits=logits.gather(1,candidates)
    digit_logp=logp.gather(1,candidates)
    normalized_entropy=-(probs*logp).sum(1)/np.log(logits.shape[1])
    f=torch.stack([top[:,0],top[:,0]-top[:,1],normalized_entropy,
                   digit_logp.exp().sum(1),digit_logp.max(1).values],dim=1)
    d=digit_logits.cpu().numpy()
    return np.column_stack([features(d),d-d.mean(1,keepdims=True),f.cpu().numpy()]),d.argmax(1)

@torch.inference_mode()
def collect(model,tokenizer,data,device="cpu",batch_size=8):
    if batch_size<1: raise ValueError("batch_size must be positive")
    rows,latent,pred=[],[],[]
    model.eval()
    for start in range(0,len(data),batch_size):
        enc=[token_boundary(tokenizer,t.prompt) for t in data[start:start+batch_size]]
        lens=[len(t[0]) for t in enc]; n=max(lens)
        pad=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if pad is None: raise ValueError("no padding token")
        ids=torch.tensor([t[0]+[pad]*(n-len(t[0])) for t in enc],device=device)
        mask=torch.tensor([[1]*length+[0]*(n-length) for length in lens],device=device)
        ix=torch.arange(len(enc),device=device); last=torch.tensor(lens,device=device)-1
        labels=torch.tensor([t[1] for t in enc],device=device)
        out=model(input_ids=ids,attention_mask=mask,output_hidden_states=True,use_cache=False)
        f,p=full_features(out.logits[ix,last],labels)
        h=torch.stack([v[ix,last].float() for v in out.hidden_states[1:]],dim=1)
        rows.append(f); latent.append(latent_summary(h.cpu().numpy())); pred.append(p)
    return dict(output=np.concatenate(rows),latent=np.concatenate(latent),
                failure=(np.concatenate(pred)!=np.array([t.answer for t in data])).astype(int))

def paired_auc(y,a,b,groups,seed=20261217,reps=300):
    y,a,b,groups=map(np.asarray,(y,a,b,groups))
    if len(np.unique(y))<2: return None
    group_rows=[np.flatnonzero(groups==g) for g in np.unique(groups)]
    rng=np.random.default_rng(seed)
    vals=[]
    for _ in range(reps):
        ix=np.concatenate([group_rows[i] for i in rng.integers(len(group_rows),size=len(group_rows))])
        if len(np.unique(y[ix]))==2:
            vals.append(roc_auc_score(y[ix],b[ix])-roc_auc_score(y[ix],a[ix]))
    return dict(delta=float(roc_auc_score(y,b)-roc_auc_score(y,a)),
                ci95=np.quantile(vals,[.025,.975]).tolist() if vals else None,valid_resamples=len(vals))

def selective(y,p,threshold):
    keep=p<=threshold
    return dict(coverage=float(keep.mean()),risk=float(y[keep].mean()) if keep.any() else None)

def evaluate_transfer(source,target,data):
    split=np.array([t.split for t in data]); groups=np.array([t.group for t in data])
    tr=split=="probe_train"; cal=split=="cal"
    for v in (source,target):
        if not all(len(v[k])==len(data) and np.isfinite(v[k]).all() for k in ("output","latent","failure")):
            raise ValueError("malformed features")
        if not np.isin(v["failure"],[0,1]).all(): raise ValueError("invalid labels")
    if len(np.unique(source["failure"][tr]))<2: return {"status":"source_single_class"}
    x=lambda v,k: v["output"] if k=="full_vocab" else np.column_stack([v["output"],v["latent"]])
    preds={}; cuts={}
    for k in ("full_vocab","latent_transfer"):
        probe=BinaryProbe().fit(x(source,k)[tr],source["failure"][tr])
        cuts[k]=float(np.quantile(probe.predict(x(source,k)[cal]),.8))
        preds[k]=probe.predict(x(target,k))
    result={"status":"ok","source_only_thresholds":cuts,"evaluations":{}}
    for s in ("test","ood"):
        m=split==s; y=target["failure"][m]
        result["evaluations"][s]={"n":int(m.sum()),"failure_rate":float(y.mean()),
            "probes":{k:{**metrics(y,p[m]),**selective(y,p[m],cuts[k])} for k,p in preds.items()},
            "paired_auc_delta":paired_auc(y,preds["full_vocab"][m],preds["latent_transfer"][m],groups[m])}
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--models",nargs=2,required=True)
    p.add_argument("--revisions",nargs=2,default=["main","main"])
    p.add_argument("--groups",type=int,default=60)
    p.add_argument("--device",default="cpu")
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    if len(set(a.models))!=2: p.error("two distinct models required")
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import transformers, sklearn
    torch.set_num_threads(2)
    data=tasks(groups_per_split=a.groups,seed=20261218)
    start=time.monotonic(); collected=[]; revisions={}
    for name,requested in zip(a.models,a.revisions):
        sha=HfApi().model_info(name,revision=requested).sha
        if not sha: raise RuntimeError("unresolved revision")
        revisions[name]=sha
        tok=AutoTokenizer.from_pretrained(name,revision=sha,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(name,revision=sha,trust_remote_code=False,use_safetensors=True,attn_implementation='eager').to(a.device)
        if model.config.is_encoder_decoder: raise ValueError("decoder-only required")
        collected.append(collect(model,tok,data,a.device,a.batch_size))
        del model,tok; gc.collect()
        if a.device.startswith("cuda"): torch.cuda.empty_cache()
    r={"revisions":revisions,"config":vars(a),"task_sha256":hashlib.sha256(json.dumps([t.__dict__ for t in data],sort_keys=True).encode()).hexdigest(),
       "versions":dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,sklearn=sklearn.__version__,transformers=transformers.__version__),
       "scope":"Source-only probes; no target fitting or threshold selection. Fresh seed, same synthetic task family; candidate-restricted correctness, full-vocabulary uncertainty controls.",
       "directions":{f"{a.models[i]} -> {a.models[j]}":evaluate_transfer(collected[i],collected[j],data) for i,j in ((0,1),(1,0))}}
    r["elapsed_seconds"]=time.monotonic()-start
    path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp"); tmp.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n"); tmp.replace(path)
    print(json.dumps(r,indent=2,allow_nan=False))

if __name__=="__main__": main()
