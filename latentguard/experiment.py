"""Held-out activation probes and paired retry policy evaluation."""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss


def matrix(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError('expected nonempty finite feature matrix')
    return x


def vector(x, name, binary=False):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError(f'invalid {name}')
    if binary and not np.isin(x, [0, 1]).all():
        raise ValueError(f'nonbinary {name}')
    return x


def softmax(x):
    x = matrix(x)
    if x.shape[1] < 2: raise ValueError('at least two classes required')
    z = np.exp(x - x.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def features(logits):
    p = softmax(logits)
    ordered = np.sort(p, axis=1)
    return np.column_stack([1 - ordered[:, -1], ordered[:, -1] - ordered[:, -2], -(p * np.log(p.clip(1e-12))).sum(axis=1)])


class BinaryProbe:
    def fit(self, x, y):
        x, y = matrix(x), vector(y, 'labels', binary=True)
        if len(x) != len(y): raise ValueError('feature/label length mismatch')
        self.width = x.shape[1]
        self.constant = float(y.mean()) if len(np.unique(y)) == 1 else None
        self.model = None if self.constant is not None else make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=.1)).fit(x, y)
        return self

    def predict(self, x):
        x = matrix(x)
        if not hasattr(self, 'width') or x.shape[1] != self.width: raise ValueError('unfitted probe or feature width mismatch')
        if self.constant is not None:
            return np.full(len(x), self.constant)
        return self.model.predict_proba(x)[:, 1]


def metrics(y, p):
    y, p = vector(y, 'labels', binary=True), vector(p, 'probabilities')
    if len(y) != len(p) or not ((0 <= p) & (p <= 1)).all(): raise ValueError('invalid probabilities or length mismatch')
    both = len(np.unique(y)) == 2
    return {'auroc': float(roc_auc_score(y,p)) if both else None,
            'average_precision': float(average_precision_score(y,p)) if both else None,
            'brier': float(brier_score_loss(y,p))}


def select_threshold(scores, gain, budget=.25, cost=.02):
    """Pick threshold on calibration only, using paired utility and max retry fraction."""
    scores, gain = vector(scores, 'scores'), vector(gain, 'gain')
    if not 0 <= budget <= 1 or not np.isfinite(cost) or cost < 0: raise ValueError('invalid budget or cost')
    if len(scores) != len(gain) or not np.isin(gain, [-1,0,1]).all(): raise ValueError('invalid gain')
    best = (0., float('inf'))
    for t in np.unique(scores)[::-1]:
        use = choose(scores, t, budget)
        utility = np.mean(use * (gain-cost))
        if utility > best[0]: best = (float(utility), float(t))
    return best[1]


def choose(scores, threshold, budget):
    """Cap batch retries even if score distributions shift; ties use stable order."""
    scores = vector(scores, 'scores')
    if not 0 <= budget <= 1 or np.isnan(threshold): raise ValueError('invalid budget or threshold')
    mask = np.zeros(len(scores), dtype=bool)
    eligible = np.flatnonzero(scores >= threshold)
    idx = eligible[np.argsort(-scores[eligible], kind='stable')[:int(budget*len(scores))]]
    mask[idx] = True
    return mask


def policy_metrics(primary, retry, mask, groups, cost=.02, seed=42, bootstrap=300):
    a,b = vector(primary, 'primary', binary=True).astype(int),vector(retry, 'retry', binary=True).astype(int)
    mask = vector(mask, 'mask', binary=True).astype(bool)
    groups = np.asarray(groups)
    if groups.ndim != 1 or not len(a)==len(b)==len(mask)==len(groups): raise ValueError('policy length mismatch')
    if not np.isfinite(cost) or cost < 0 or not isinstance(bootstrap, int) or not 1 <= bootstrap <= 10000: raise ValueError('invalid cost or bootstrap count')
    final = np.where(mask,b,a)
    gain = final-a
    # Resample operand pairs as clusters; the two operations are correlated.
    groups = np.asarray(groups)
    _, inverse = np.unique(groups,return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse,weights=gain)
    rng = np.random.default_rng(seed)
    # Bound temporary allocation for large group counts.
    boot = np.array([sums[ix].sum()/counts[ix].sum() for ix in (rng.integers(0,len(counts),size=len(counts)) for _ in range(bootstrap))])
    return {'n':len(a),'primary_accuracy':float(a.mean()),'final_accuracy':float(final.mean()),
            'retry_fraction':float(mask.mean()),'net_gain':float(gain.mean()),
            'utility':float(gain.mean()-cost*mask.mean()),'corrected':int(((a==0)&(final==1)).sum()),
            'damaged':int(((a==1)&(final==0)).sum()),'gain_ci95':np.quantile(boot,[.025,.975]).tolist()}


def run(backend, tasks, budget=.25, cost=.02, seed=42):
    from .data import validate_tasks
    from .advanced import extract
    validate_tasks(tasks)
    if not 0 <= budget <= 1 or not np.isfinite(cost) or cost < 0: raise ValueError('invalid configuration')
    selected = [t for t in tasks if t.split != 'model_train']
    # Inference is performed before probe fitting; test outcomes never affect decisions.
    logits, states = extract(backend, [t.prompt for t in selected])
    retry_logits,_ = extract(backend, [t.retry_prompt for t in selected])
    y = np.array([t.answer for t in selected]); splits = np.array([t.split for t in selected])
    groups = np.array([t.group for t in selected]); a = logits.argmax(1)==y; b = retry_logits.argmax(1)==y
    failure = (~a).astype(int); gain = b.astype(int)-a.astype(int)
    tr,cal = splits=='probe_train',splits=='cal'
    f = features(logits)
    # Compare calibrated output-only and each hidden-state layer; choose layer on calibration.
    risk = {'output_only':BinaryProbe().fit(f[tr],failure[tr]).predict(f)}
    for i in range(states.shape[1]):
        x = np.concatenate([f,states[:,i,:]],axis=1)
        risk[f'layer_{i}'] = BinaryProbe().fit(x[tr],failure[tr]).predict(x)
    best = min((k for k in risk if k.startswith('layer_')),key=lambda k:metrics(failure[cal],risk[k][cal])['brier'])
    # Predict benefit, including the chance of damaging an initially correct result.
    x = np.concatenate([f,states[:,int(best.split('_')[1]),:]],axis=1)
    benefit = make_pipeline(StandardScaler(),Ridge(alpha=20.)).fit(x[tr],gain[tr]).predict(x)
    output_benefit = make_pipeline(StandardScaler(),Ridge(alpha=20.)).fit(f[tr],gain[tr]).predict(f)
    scores = {'output_risk':risk['output_only'],'latent_risk':risk[best],
              'output_benefit':output_benefit,'latent_benefit':benefit}
    thresholds = {k:select_threshold(s[cal],gain[cal],budget,cost) for k,s in scores.items()}
    report = {'selected_layer':best,'budget':budget,'retry_cost':cost,
              'split_sizes':{k:int((splits==k).sum()) for k in ['probe_train','cal','test','ood']},'evaluations':{}}
    for split in ('cal','test','ood'):
        m = splits==split
        out = {'risk':{k:metrics(failure[m],p[m]) for k,p in risk.items()},'policies':{}}
        out['policies']['never_retry'] = policy_metrics(a[m],b[m],np.zeros(m.sum(),bool),groups[m],cost,seed)
        # A random ranking with the same maximum budget, independent of labels.
        random = np.random.default_rng(seed).random(m.sum())
        out['policies']['random_retry'] = policy_metrics(a[m],b[m],choose(random,-np.inf,budget),groups[m],cost,seed)
        for k,s in scores.items():
            out['policies'][k] = policy_metrics(a[m],b[m],choose(s[m],thresholds[k],budget),groups[m],cost,seed)
        report['evaluations'][split] = out
    report['thresholds'] = {k:float(v) if np.isfinite(v) else None for k,v in thresholds.items()}
    return report
