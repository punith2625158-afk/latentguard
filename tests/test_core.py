import dataclasses
import numpy as np
import pytest
import torch
from latentguard.data import make_tasks, validate_tasks
from latentguard.models import TinyTransformer, TinyBackend, encode
from latentguard.experiment import BinaryProbe, features, metrics, select_threshold, choose, policy_metrics, run


def test_splits():
    tasks=make_tasks(); validate_tasks(tasks)
    assert tasks==make_tasks()
    assert all(int(t.prompt[:2])>=50 for t in tasks if t.split=='ood')


def test_group_leakage():
    tasks=make_tasks(); t=tasks[0]
    with pytest.raises(ValueError): validate_tasks(tasks+[dataclasses.replace(t,split='ood')])


def test_labels():
    for t in make_tasks():
        a,b=int(t.prompt[:2]),int(t.prompt[3:5]); assert t.answer==(a+b if t.prompt[2]=='+' else a*b)%10


def test_model_shapes():
    torch.set_num_threads(1); m=TinyTransformer(); l,s=TinyBackend(m).extract(['01+02=','03*04=']); assert l.shape==(2,10) and s.shape==(2,3,48)


def test_intervention_changes_output():
    torch.manual_seed(42); m=TinyTransformer(); b=TinyBackend(m); p=['01+02=']; l,_=b.extract(p); r,_=b.extract(p,(1,torch.arange(48).float()/5)); assert not np.allclose(l,r)


def test_features():
    f=features(np.zeros((3,10))); assert f.shape==(3,3); assert np.allclose(f[:,0],.9)


def test_constant_probe():
    x=np.zeros((4,2)); assert np.all(BinaryProbe().fit(x,np.ones(4)).predict(x)==1)
    assert metrics(np.ones(4),np.ones(4))['auroc'] is None


def test_threshold_no_gain():
    assert select_threshold(np.arange(4),-np.ones(4),.5)==float('inf')


def test_budget():
    s=np.ones(9); assert choose(s,0,.25).sum()==2; assert not choose(s,2,.25).any()


def test_damage_count():
    p=policy_metrics([0,1,1,0],[1,0,1,0],[1,1,0,0],['a','a','b','b']); assert p['corrected']==p['damaged']==1 and p['net_gain']==0


def test_end_to_end():
    torch.set_num_threads(1); r=run(TinyBackend(TinyTransformer()),make_tasks()); assert set(r['evaluations'])=={'cal','test','ood'}
    for split in r['evaluations'].values():
        assert all(p['retry_fraction']<=.25 for p in split['policies'].values())
