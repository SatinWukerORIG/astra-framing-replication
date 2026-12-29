"""Independent small-case checks of selected formulas, separate from fixture generation."""
from itertools import permutations, product
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def check(path):
    for case in json.loads(path.read_text()):
        d = SimpleNamespace(**{k:np.array(v) for k,v in case["data"].items()})
        answers = case["answers"]
        for g in np.unique(d.g):
            i = d.g == g
            x,y,a = d.x[i],d.y[i],d.a[i]
            if "sequence" in answers:
                q = answers["sequence"]["constrained_path"][g]
                paths = [b for b in product([0,1], repeat=len(x)) if "010" not in '0'+''.join(map(str,b))+'0']
                best = max(np.log(np.where(b,x,1-x)).sum()-.4*abs(np.diff(b)).sum() for b in paths)
                assert abs(q-best)<1e-8, (q,best)
            if "sensitivity" in answers:
                q = answers["sensitivity"]["beta_order"][g]
                z = (np.arange(10000)+.5)/10000
                def pdf(arm):
                    v = y[a==arm]
                    s = int(sum(v))
                    return z**s*(1-z)**(len(v)-s)*(len(v)+1)*math.comb(len(v),s)
                f = pdf(0)
                p = np.sum((f.cumsum()-.5*f)*pdf(1))/len(z)**2
                assert abs(p-q)<1e-6, (p,q)
            if "ranking" in answers:
                q = answers["ranking"]["reciprocal"][g]
                orders = [list(permutations(np.where(x==s)[0])) for s in sorted(set(x),reverse=True)]
                p = np.mean([1/(1+np.argmax(y[list(sum(b,()))])) for b in product(*orders)])
                assert abs(q-p)<1e-8
        X = np.column_stack([np.ones(len(d.x)),d.x,d.z,d.a,d.p])*np.sqrt(d.w[:,None])
        v = np.sqrt(d.w)*d.y
        def loss(A):
            return np.sum((A@np.linalg.lstsq(A,v,rcond=None)[0]-v)**2)
        assert abs(loss(X[:,:1])-loss(X)-sum(answers["error_attribution"]["shapley"]))<1e-7


if __name__ == "__main__":
    for path in sorted(Path(__file__).parent.glob("tasks/*/hidden_tests/fixtures.json")):
        check(path)
        print(path.parents[1].name, "passed")

