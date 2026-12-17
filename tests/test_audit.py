import numpy as np
import pytest
from dataclasses import replace
from latentguard.experiment import BinaryProbe, choose, metrics, policy_metrics, select_threshold, softmax
from latentguard.advanced import gated_mask
from latentguard.data import make_tasks, validate_tasks

@pytest.mark.parametrize("x",[[],[[np.nan,0]],[[1]], [1,2]])
def test_bad_logits(x):
    with pytest.raises(ValueError): softmax(x)

@pytest.mark.parametrize("p",[[1.1],[-.1],[np.nan],[.1,.2]])
def test_bad_probabilities(p):
    with pytest.raises(ValueError): metrics([1],p)

def test_nonbinary_labels():
    with pytest.raises(ValueError): BinaryProbe().fit([[1],[2]],[1,2])

def test_unfitted():
    with pytest.raises(ValueError): BinaryProbe().predict([[1]])

def test_width():
    with pytest.raises(ValueError): BinaryProbe().fit([[1],[2]],[1,1]).predict([[1,2]])

@pytest.mark.parametrize("budget",[-.1,1.1,np.nan])
def test_bad_budget(budget):
    with pytest.raises(ValueError): choose([1,2],0,budget)

def test_tied_calibration():
    assert select_threshold([1,1,1,1],[1,1,-1,-1],.5)==1
    assert choose([1,1,1,1],1,.5).tolist()==[True,True,False,False]

def test_gate_budget_denominator():
    assert gated_mask(np.ones(8),np.array([True,False]*4),0,.25).sum()==2

def test_bad_gate_shape():
    with pytest.raises(ValueError): gated_mask(np.ones(4),np.ones(1,bool),0,.5)

def test_policy_no_broadcast():
    with pytest.raises(ValueError): policy_metrics([0,1],[1],[True,True],['a','b'])

def test_policy_no_truncation():
    with pytest.raises(ValueError): policy_metrics([.5,1],[1,1],[True,True],['a','b'])

def test_duplicate_primary():
    t=make_tasks()
    with pytest.raises(ValueError): validate_tasks(t+[t[0]])

def test_noninteger_label():
    t=make_tasks()
    with pytest.raises(ValueError): validate_tasks([replace(t[0],answer=.5)]+t[1:])
