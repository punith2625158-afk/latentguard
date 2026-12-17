import numpy as np
import pytest
import torch
from latentguard.boolq import select_rows, strict_answer, prefix_answer, uncertainty, rank_transform, evaluate

@pytest.mark.parametrize("s,expected",[("Yes",True),("no.",False),(" YES! ",True),("Yes or no",None),("maybe",None),("",None)])
def test_strict(s,expected):
    assert strict_answer(s) is expected

def test_prefix():
    assert prefix_answer("No, because") is False
    assert prefix_answer("nobody") is None

def fixture_rows():
    train=[dict(passage=f"Train paragraph {i}",question="is it true",answer=bool(i%2)) for i in range(40)]
    val=[dict(passage=f"Validation paragraph {i}",question="is it true",answer=bool(i%2)) for i in range(40)]
    return train,val

def test_group_split():
    tr,va=fixture_rows()
    a=select_rows(tr,va+tr,n=8); b=select_rows(list(reversed(tr)),list(reversed(va)),n=8)
    assert a==b and len(a)==24 and len({r["group"] for r in a})==24

def test_uncertainty():
    f=uncertainty(torch.zeros(2,20))
    assert f.shape==(2,18)
    assert np.allclose(f[:,-1],1.)
    assert np.allclose(f[:,-2],0.)

def test_rank_scale_invariant():
    x=np.array([[1.,10.],[2.,20.],[2.,30.]])
    assert np.allclose(rank_transform(x,x),rank_transform(x*100+3,x*100+3))
    assert np.all((rank_transform(x,x)>0)&(rank_transform(x,x)<1))

def test_rank_references_only():
    ref=np.array([[0.],[1.],[2.]])
    a=rank_transform(np.array([[1.]]),ref)
    b=rank_transform(np.array([[1.],[1000.]]),ref)
    assert a[0,0]==b[0,0]

def test_adaptation_target_labels_not_used():
    tr,va=fixture_rows(); rows=select_rows(tr,va,n=8); n=len(rows)
    rng=np.random.default_rng(123)
    s=dict(output=rng.normal(size=(n,18)),latent=rng.normal(size=(n,23)),failure=np.arange(n)%2)
    t=dict(output=rng.normal(size=(n,18)),latent=rng.normal(size=(n,23)),failure=np.arange(n)%2)
    a=evaluate(s,t,rows,adapt=True)
    t["failure"][:16]=1-t["failure"][:16]
    assert a==evaluate(s,t,rows,adapt=True)
