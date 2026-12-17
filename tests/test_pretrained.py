import numpy as np
import pytest
import torch
from types import SimpleNamespace
from latentguard.pretrained import tasks, token_boundary, BatchedBackend

class Tokenizer:
    pad_token_id=0
    eos_token_id=0
    def encode(self,p,add_special_tokens=False): return [ord(c) for c in p]

class FakeModel:
    def eval(self): return self
    def __call__(self,input_ids,attention_mask,**kw):
        x=input_ids.float()
        logits=x.unsqueeze(-1)+torch.arange(128).float()
        h=x.unsqueeze(-1).expand(-1,-1,4)
        return SimpleNamespace(logits=logits,hidden_states=(h,h+1,h+2))

def test_fresh_split():
    t=tasks(groups_per_split=10)
    assert len(t)==80 and t==tasks(groups_per_split=10)
    assert len({x.group for x in t})==40
    assert any(" - " in x.prompt for x in t if x.split=="ood")
    assert not any(" - " in x.prompt for x in t if x.split!="ood")

def test_invalid_groups():
    with pytest.raises(ValueError): tasks(groups_per_split=0)

def test_boundary():
    ids,labels=token_boundary(Tokenizer(),"Answer:")
    assert len(labels)==10 and len(set(labels))==10 and ids[-1]==10

def test_bad_boundary():
    class Bad(Tokenizer):
        def encode(self,p,add_special_tokens=False): return [1]
    with pytest.raises(ValueError): token_boundary(Bad(),"Answer:")

def test_batched_gather():
    b=BatchedBackend(FakeModel(),Tokenizer(),batch_size=2)
    l,h=b.extract(["a","longer","third"])
    assert l.shape==(3,10) and h.shape==(3,2,4)
    assert np.all(h[:,0,:]==11)
    single=BatchedBackend(FakeModel(),Tokenizer(),batch_size=1)
    a,s=single.extract(["a","longer","third"])
    assert np.array_equal(l,a) and np.array_equal(h,s)

def test_empty():
    with pytest.raises(ValueError): BatchedBackend(FakeModel(),Tokenizer()).extract([])
