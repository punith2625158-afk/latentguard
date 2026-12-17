import argparse, json, platform, time
from pathlib import Path
import numpy as np
import torch, sklearn
from .data import make_tasks, read_tasks
from .models import train_tiny, TinyBackend, HFBackend
from .experiment import run


def main():
    p = argparse.ArgumentParser(description='LatentGuard controlled next-token experiments')
    p.add_argument('--backend',choices=['tiny','hf'],default='tiny')
    p.add_argument('--model-id'); p.add_argument('--revision'); p.add_argument('--device',default='cpu')
    p.add_argument('--tasks'); p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=24)
    p.add_argument('--threads',type=int,default=2); p.add_argument('--budget',type=float,default=.25)
    p.add_argument('--output',default='results/report.json')
    args = p.parse_args()
    if not 0 <= args.budget <= 1 or args.epochs<1 or args.threads<1: p.error('invalid budget, epochs or threads')
    torch.set_num_threads(args.threads); start=time.monotonic()
    tasks = read_tasks(args.tasks) if args.tasks else make_tasks(args.seed)
    if args.backend=='tiny':
        model,losses = train_tiny(tasks,args.seed,args.epochs); backend=TinyBackend(model)
    else:
        if not args.model_id or not args.revision: p.error('HF requires model ID and pinned revision')
        backend=HFBackend(args.model_id,args.revision,args.device); losses=[]
    report=run(backend,tasks,args.budget,seed=args.seed)
    report.update({'config':vars(args),'training_loss':losses,'elapsed_seconds':time.monotonic()-start,
                   'versions':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,'sklearn':sklearn.__version__},
                   'scope':'Synthetic arithmetic, restricted 10-way next-token classification; not general hallucination detection.'})
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(f'Wrote {path} ({report["elapsed_seconds"]:.1f}s)')

if __name__=='__main__': main()
