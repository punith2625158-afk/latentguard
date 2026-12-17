import numpy as np
from latentguard.boolq import endpoint_views, select_rows

def test_separate_endpoints():
    v=dict(failure=np.array([1,0,1]),prefix_correct=np.array([1,1,0]),prefix_invalid=np.array([0,0,1]))
    r=endpoint_views(v)
    assert r['strict_format_and_answer']['failure'].tolist()==[1,0,1]
    assert r['initial_yes_no_answer']['failure'].tolist()==[0,0,1]
    assert r['initial_answer_parse_failure']['failure'].tolist()==[0,0,1]

def test_duplicate_question_ties():
    train=[dict(passage=f"p{i}",question="same",answer=bool(i%2)) for i in range(20)]
    train.append(dict(passage="p0",question="SAME",answer=True))
    val=[dict(passage=f"v{i}",question="same",answer=True) for i in range(10)]
    assert select_rows(train,val,n=4)==select_rows(train[::-1],val[::-1],n=4)
