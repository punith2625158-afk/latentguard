import numpy as np
import pytest
import torch
from latentguard.transfer import latent_summary,full_features,paired_auc,evaluate_transfer,selective
from latentguard.pretrained import tasks

def test_fixed_width_and_depth():
    a=latent_summary(np.ones((5,2,3)))
    b=latent_summary(np.ones((5,32,64)))
    assert a.shape==b.shape==(5,23)
    assert np.allclose(a,b)

def test_scale_invariant():
    h=np.random.default_rng(8).normal(size=(6,7,9))
    assert np.allclose(latent_summary(h),latent_summary(5*h))

def test_invalid_activations():
    with pytest.raises(ValueError): latent_summary(np.array([[[np.nan]]]))

def test_full_vocab():
    l=torch.zeros(2,20)
    c=torch.arange(10).repeat(2,1)
    f,p=full_features(l,c)
    assert f.shape==(2,18)
    assert np.allclose(f[:,-2],.5)
    assert np.allclose(f[:,-3],1.)
    assert np.all(p==0)

def test_duplicate_candidates():
    with pytest.raises(ValueError): full_features(torch.zeros(1,20),torch.zeros(1,10,dtype=torch.long))

def test_paired_auc():
    y=np.array([0,1,0,1]); p=np.array([.1,.8,.2,.7])
    r=paired_auc(y,p,p,['a','a','b','b'],reps=20)
    assert r['delta']==0 and r['ci95']==[0,0]
    assert paired_auc(np.ones(4),p,p,['a','a','b','b']) is None

def test_selective_empty():
    assert selective(np.array([1,0]),np.array([.9,.8]),.1)==dict(coverage=0.,risk=None)

def test_target_labels_not_used_to_fit():
    data=tasks(groups_per_split=8); n=len(data)
    rng=np.random.default_rng(10)
    src=dict(output=rng.normal(size=(n,18)),latent=rng.normal(size=(n,23)),failure=np.arange(n)%2)
    tgt=dict(output=rng.normal(size=(n,18)),latent=rng.normal(size=(n,23)),failure=np.arange(n)%2)
    a=evaluate_transfer(src,tgt,data)
    m=np.array([t.split in ('probe_train','cal') for t in data])
    tgt['failure'][m]=1-tgt['failure'][m]
    b=evaluate_transfer(src,tgt,data)
    assert a==b and a['status']=='ok'

def test_single_class_source():
    data=tasks(groups_per_split=4); n=len(data)
    s=dict(output=np.zeros((n,18)),latent=np.zeros((n,23)),failure=np.zeros(n))
    assert evaluate_transfer(s,s,data)=={'status':'source_single_class'}
