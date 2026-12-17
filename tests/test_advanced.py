import numpy as np
import pytest
import torch
from latentguard.advanced import gated_mask,calibrate,extract,run_advanced
from latentguard.models import TinyBackend,TinyTransformer
from latentguard.data import make_tasks

@pytest.fixture(scope='module')
def result():
    torch.set_num_threads(1); torch.manual_seed(1)
    return run_advanced(TinyBackend(TinyTransformer()),make_tasks())

@pytest.mark.parametrize('budget',[0,.1,.25,1])
def test_budget(budget):
    assert gated_mask(np.ones(10),np.ones(10,bool),0,budget).sum()==int(10*budget)

def test_gate(): assert not gated_mask(np.ones(10),np.zeros(10,bool),0,1).any()
def test_bad_budget():
    with pytest.raises(ValueError): gated_mask(np.ones(3),np.ones(3,bool),0,1.1)
def test_bad_values():
    with pytest.raises(ValueError): gated_mask(np.array([np.nan]),np.ones(1,bool),0,1)
def test_negative_gain(): assert calibrate(np.arange(4),-np.ones(4),np.ones(4,bool),.5,.02)==np.inf
def test_shape():
    class Bad:
        def extract(self,p): return np.zeros((len(p),9)),np.zeros((len(p),3,4))
    with pytest.raises(ValueError): extract(Bad(),['x'])
def test_nonfinite():
    class Bad:
        def extract(self,p): return np.full((len(p),10),np.nan),np.zeros((len(p),3,4))
    with pytest.raises(ValueError): extract(Bad(),['x'])
def test_policies(result):
    for e in result['evaluations'].values():
        assert all(p['retry_fraction']<=.25 for p in e['policies'].values())
        assert e['policies']['random_matched']['retry_fraction']==e['policies']['latent_benefit']['retry_fraction']
def test_zero_control(result):
    for e in result['evaluations'].values(): assert e['steering']['zero']['net_gain']==0
