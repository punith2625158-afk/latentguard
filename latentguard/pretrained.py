"""Pretrained-model evaluation on fresh, group-disjoint arithmetic tasks."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from .data import Task, validate_tasks
from .advanced import run_advanced

def tasks(seed=20261217, groups_per_split=80):
    rng=np.random.default_rng(seed)
    pairs=[(a,b) for a in range(10,50) for b in range(a+1,50)]
    rng.shuffle(pairs)
    if not 1<=groups_per_split<=len(pairs)//3: raise ValueError("invalid group count")
    out=[]
    for i,split in enumerate(("probe_train","cal","test","ood")):
        group_pairs=pairs[i*groups_per_split:(i+1)*groups_per_split] if i<3 else [(a+50,b+50) for a,b in pairs[:groups_per_split]]
        for a,b in group_pairs:
            for op in ("+","*") if split!="ood" else ("-","*"):
                value=(a+b if op=="+" else a*b if op=="*" else b-a)%10
                expr=f"{b} - {a}" if op=="-" else f"{a} {op} {b}"
                alt=f"{b} {op} {a}" if op!="-" else expr
                p=f"Give only the last digit of the result.\n{expr}\nAnswer:"
                q=f"Compute ({alt}) modulo 10. Output one digit.\nAnswer:"
                out.append(Task(p,q,value,f"{a}:{b}",split))
    validate_tasks(out)
    return out

def token_boundary(tokenizer,prompt):
    for suffix in ("\n"," ","\n\n",":\n",""):
        for prefix in (""," "):
            p=prompt+suffix
            ids=tokenizer.encode(p,add_special_tokens=False)
            full=[tokenizer.encode(p+prefix+str(i),add_special_tokens=False) for i in range(10)]
            if ids and all(len(t)==len(ids)+1 and t[:-1]==ids for t in full):
                labels=[t[-1] for t in full]
                if len(set(labels))==10: return ids,labels
    raise ValueError("no stable one-token digit boundary")

class BatchedBackend:
    def __init__(self,model,tokenizer,device="cpu",batch_size=8):
        if batch_size<1: raise ValueError("invalid batch size")
        self.model=model.eval(); self.tokenizer=tokenizer; self.device=device; self.batch_size=batch_size
    @torch.inference_mode()
    def extract(self,prompts):
        if not prompts: raise ValueError("empty prompts")
        all_l,all_h=[],[]
        for start in range(0,len(prompts),self.batch_size):
            enc=[token_boundary(self.tokenizer,p) for p in prompts[start:start+self.batch_size]]
            lengths=[len(t[0]) for t in enc]; n=max(lengths)
            pad=self.tokenizer.pad_token_id
            if pad is None: pad=self.tokenizer.eos_token_id
            if pad is None: raise ValueError("no pad or EOS token")
            ids=torch.tensor([t[0]+[pad]*(n-len(t[0])) for t in enc],device=self.device)
            mask=torch.tensor([[1]*length+[0]*(n-length) for length in lengths],device=self.device)
            idx=torch.arange(len(enc),device=self.device); last=torch.tensor(lengths,device=self.device)-1
            labels=torch.tensor([t[1] for t in enc],device=self.device)
            out=self.model(input_ids=ids,attention_mask=mask,output_hidden_states=True,use_cache=False)
            l=out.logits[idx,last].float().gather(1,labels)
            h=torch.stack([state[idx,last].float() for state in out.hidden_states[1:]],dim=1)
            all_l.append(l.cpu().numpy()); all_h.append(h.cpu().numpy())
        return np.concatenate(all_l),np.concatenate(all_h)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    p.add_argument("--revision",default="main")
    p.add_argument("--device",default="cpu")
    p.add_argument("--groups",type=int,default=80)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import transformers
    torch.set_num_threads(2)
    start=time.monotonic()
    revision=HfApi().model_info(args.model,revision=args.revision).sha
    if not revision: raise RuntimeError("unresolved revision")
    tokenizer=AutoTokenizer.from_pretrained(args.model,revision=revision,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=revision,trust_remote_code=False,use_safetensors=True,attn_implementation='eager').to(args.device)
    if model.config.is_encoder_decoder: raise ValueError("decoder-only model required")
    data=tasks(groups_per_split=args.groups)
    r=run_advanced(BatchedBackend(model,tokenizer,args.device,args.batch_size),data,seed=20261217)
    r.update(model=args.model,revision=revision,config=vars(args),task_sha256=hashlib.sha256(json.dumps([t.__dict__ for t in data],sort_keys=True).encode()).hexdigest(),elapsed_seconds=time.monotonic()-start,versions=dict(python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__),scope="Restricted digit candidates, synthetic arithmetic; OOD changes operand range and operation. Separate probes per model; not cross-model transfer. No pretrained activation steering.")
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(".tmp"); tmp.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n"); tmp.replace(path)
    print(json.dumps({k:{"accuracy":v["primary_accuracy"],"risk":v["risk"],"shift_rejection":v["shift_rejection"]} for k,v in r["evaluations"].items()},indent=2))

if __name__=="__main__": main()
