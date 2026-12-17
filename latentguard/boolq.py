"""Natural-language, unconstrained greedy generation on BoolQ.

Probe features come from the prompt forward pass, before generated answers.
The primary failure label is strict yes/no correctness, not forced choice.
"""
import argparse
import gc
import hashlib
import json
import platform
import re
import time
from pathlib import Path
import numpy as np
import torch
from .experiment import BinaryProbe, metrics
from .transfer import latent_summary, paired_auc, selective

def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def normalize(s):
    return " ".join(s.casefold().split())

def select_rows(train,validation,n=80,seed=20261219):
    if n<2: raise ValueError("n must be >= 2")
    def unique(rows,excluded):
        candidates={}
        for row in rows:
            passage=row["passage"].strip(); q=row["question"].strip(); a=row["answer"]
            if not isinstance(a,bool) or not passage or not q or len(passage)>1000 or len(q)>200: continue
            group=sha(normalize(passage))
            if group in excluded: continue
            # Break normalized-question ties deterministically.
            key=(sha(normalize(q)),sha(json.dumps([passage,q,a],ensure_ascii=False)))
            item=dict(passage=passage,question=q,answer=a,group=group)
            if group not in candidates or key<candidates[group][0]:
                candidates[group]=(key,item)
        return [v[1] for g,v in sorted(candidates.items(),key=lambda kv:sha(f"{seed}:{kv[0]}"))]
    tr=unique(train,set())
    va=unique(validation,{r["group"] for r in tr})
    if len(tr)<2*n or len(va)<n: raise ValueError("insufficient distinct passages")
    out=[]
    for label,rows in (("probe_train",tr[:n]),("cal",tr[n:2*n]),("test",va[:n])):
        out.extend(dict(r,split=label) for r in rows)
    return out

def strict_answer(text):
    m=re.fullmatch(r"\s*(yes|no)[.!]?\s*",text,flags=re.IGNORECASE)
    return None if m is None else m.group(1).lower()=="yes"

def prefix_answer(text):
    m=re.match(r"\s*(yes|no)\b",text,flags=re.IGNORECASE)
    return None if m is None else m.group(1).lower()=="yes"

def format_prompt(tokenizer,row):
    question=row["question"].rstrip("?")+"?"
    msg=f"Read the passage and answer the question using only Yes or No.\n\nPassage: {row['passage']}\nQuestion: {question}"
    if getattr(tokenizer,"chat_template",None):
        return tokenizer.apply_chat_template([{"role":"user","content":msg}],tokenize=False,add_generation_prompt=True)
    return msg+"\nAnswer:"

def uncertainty(logits):
    if logits.ndim!=2 or logits.shape[1]<16 or not torch.isfinite(logits).all(): raise ValueError("invalid logits")
    logp=logits.float().log_softmax(1); p=logp.exp(); top=p.topk(16,dim=1).values
    ent=-(p*logp).sum(1,keepdim=True)/np.log(p.shape[1])
    return torch.cat([top,top[:,:1]-top[:,1:2],ent],dim=1).cpu().numpy()

@torch.inference_mode()
def collect(model,tok,rows,device="cpu",batch=4):
    if batch<1: raise ValueError("invalid batch size")
    tok.padding_side="left"
    if tok.pad_token_id is None:
        if tok.eos_token_id is None: raise ValueError("no padding or EOS token")
        tok.pad_token=tok.eos_token
    model.eval(); f,h,strict,prefix,invalid,prefix_invalid=[],[],[],[],[],[]
    from copy import deepcopy
    config=deepcopy(model.generation_config)
    config.do_sample=False; config.temperature=None; config.top_p=None; config.top_k=None; config.num_beams=1
    for start in range(0,len(rows),batch):
        items=rows[start:start+batch]
        prompts=[format_prompt(tok,r) for r in items]
        inputs=tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to(device)
        if inputs.input_ids.shape[1]>1024: raise ValueError("prompt exceeds declared context limit")
        # Read original prompt states independently of generation.
        # Explicit left-padding position IDs match decoder-only generation.
        pos=inputs.attention_mask.long().cumsum(-1)-1
        pos.masked_fill_(inputs.attention_mask==0,0)
        out=model(**inputs,position_ids=pos,output_hidden_states=True,use_cache=False)
        f.append(uncertainty(out.logits[:,-1,:]))
        states=torch.stack([z[:,-1].float() for z in out.hidden_states[1:]],dim=1)
        h.append(latent_summary(states.cpu().numpy()))
        del out,states
        generated=model.generate(**inputs,generation_config=config,max_new_tokens=6,pad_token_id=tok.pad_token_id)
        decoded=tok.batch_decode(generated[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)
        for row,t in zip(items,decoded):
            a,b=strict_answer(t),prefix_answer(t)
            strict.append(a is not None and a==row["answer"])
            prefix.append(b is not None and b==row["answer"])
            invalid.append(a is None)
            prefix_invalid.append(b is None)
    return dict(output=np.concatenate(f),latent=np.concatenate(h),failure=1-np.asarray(strict,dtype=int),
                prefix_correct=np.asarray(prefix,dtype=int),invalid=np.asarray(invalid,dtype=int),prefix_invalid=np.asarray(prefix_invalid,dtype=int))

def rank_transform(x,ref):
    """Empirical marginal CDF from reference only, with ties and clipping."""
    x,ref=np.asarray(x,dtype=float),np.asarray(ref,dtype=float)
    if x.ndim!=2 or ref.ndim!=2 or x.shape[1]!=ref.shape[1] or len(ref)<2 or not np.isfinite(x).all() or not np.isfinite(ref).all(): raise ValueError("invalid rank features")
    z=np.empty_like(x)
    for j in range(x.shape[1]):
        s=np.sort(ref[:,j])
        lo=np.searchsorted(s,x[:,j],side="left"); hi=np.searchsorted(s,x[:,j],side="right")
        z[:,j]=(lo+hi+1)/(2*(len(s)+1))
    return z

def evaluate(source,target,rows,adapt=False):
    split=np.array([r["split"] for r in rows]); groups=np.array([r["group"] for r in rows])
    tr,cal,test=split=="probe_train",split=="cal",split=="test"
    y=source["failure"]
    if len(np.unique(y[tr]))<2: return dict(status="source_single_class")
    probs={}; result=dict(status="ok",probes={})
    for name in ("output","latent"):
        get=lambda v: v["output"] if name=="output" else np.column_stack([v["output"],v["latent"]])
        xs,xt=get(source),get(target)
        if adapt:
            # Target references are probe-training features only, never labels or test features.
            xs,xt=rank_transform(xs,xs[tr]),rank_transform(xt,xt[tr])
        probe=BinaryProbe().fit(xs[tr],y[tr])
        cutoff=float(np.quantile(probe.predict(xs[cal]),.8))
        p=probe.predict(xt[test]); probs[name]=p
        result["probes"][name]={**metrics(target["failure"][test],p),**selective(target["failure"][test],p,cutoff),"threshold":cutoff}
    result["paired_auc_delta"]=paired_auc(target["failure"][test],probs["output"],probs["latent"],groups[test])
    result["test_n"]=int(test.sum())
    return result

def endpoint_views(v):
    return {"strict_format_and_answer":v, "initial_yes_no_answer":{**v,"failure":1-v["prefix_correct"]}, "initial_answer_parse_failure":{**v,"failure":v["prefix_invalid"]}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--models",nargs=2,required=True)
    p.add_argument("--revisions",nargs=2,default=["12fd25f77366fa6b3b4b768ec3050bf629380bac","7ae557604adf67be50417f59c2c2f167def9a775"])
    p.add_argument("--dataset-revision",default="35b264d03638db9f4ce671b711558bf7ff0f80d5")
    p.add_argument("--n",type=int,default=80); p.add_argument("--batch",type=int,default=4)
    p.add_argument("--device",default="cpu"); p.add_argument("--output",required=True)
    a=p.parse_args()
    if len(set(a.models))!=2: p.error("distinct models required")
    from huggingface_hub import HfApi
    from datasets import load_dataset
    import datasets, transformers, sklearn
    from transformers import AutoModelForCausalLM,AutoTokenizer
    api=HfApi(); dsha=api.dataset_info("google/boolq",revision=a.dataset_revision).sha
    if not dsha: raise RuntimeError("unresolved dataset revision")
    ds=load_dataset("google/boolq",revision=dsha)
    rows=select_rows(ds["train"],ds["validation"],a.n)
    torch.set_num_threads(2); start=time.monotonic(); features=[]; revisions={}
    for name,rev in zip(a.models,a.revisions):
        rev=api.model_info(name,revision=rev).sha
        if not rev: raise RuntimeError("unresolved model revision")
        revisions[name]=rev
        tok=AutoTokenizer.from_pretrained(name,revision=rev,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(name,revision=rev,trust_remote_code=False,use_safetensors=True,attn_implementation='eager').to(a.device)
        features.append(collect(model,tok,rows,a.device,a.batch))
        del model,tok; gc.collect()
        if a.device.startswith("cuda"): torch.cuda.empty_cache()
    test=np.array([r["split"]=="test" for r in rows])
    r=dict(dataset="google/boolq",dataset_revision=dsha,revisions=revisions,config=vars(a),
           task_sha256=sha(json.dumps(rows,sort_keys=True)),versions=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,transformers=transformers.__version__,datasets=datasets.__version__),
           scope="Generated, unforced yes/no answers. Strict exact-format accuracy is primary. Passage-disjoint sampled subsets; no generalization to arbitrary free-form generation claimed.",
           model_results={},transfer={},endpoint_transfer={})
    for name,v in zip(a.models,features):
        r["model_results"][name]=dict(strict_accuracy=float(1-v["failure"][test].mean()),prefix_accuracy=float(v["prefix_correct"][test].mean()),format_invalid=float(v["invalid"][test].mean()),initial_answer_invalid=float(v["prefix_invalid"][test].mean()),probe=evaluate(v,v,rows),endpoints={k:evaluate(view,view,rows) for k,view in endpoint_views(v).items()})
    for i,j in ((0,1),(1,0)):
        key=f"{a.models[i]} -> {a.models[j]}"
        r["transfer"][key]=dict(source_only=evaluate(features[i],features[j],rows),unlabeled_harmonization=evaluate(features[i],features[j],rows,adapt=True))
        src,tgt=endpoint_views(features[i]),endpoint_views(features[j])
        r["endpoint_transfer"][key]={k:dict(source_only=evaluate(src[k],tgt[k],rows),unlabeled_harmonization=evaluate(src[k],tgt[k],rows,adapt=True)) for k in src}
    r["elapsed_seconds"]=time.monotonic()-start
    path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp"); tmp.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n"); tmp.replace(path)
    print(json.dumps(r,indent=2,allow_nan=False))

if __name__=="__main__": main()
