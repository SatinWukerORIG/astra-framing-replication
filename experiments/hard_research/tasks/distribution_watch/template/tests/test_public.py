import json
import numpy as np
from {{PKG}}.panel import sample, {{BASELINE}}
from {{PKG}}.report import report


def test_sample_layout():
    d = sample()
    assert np.all((d.x > 0) & (d.x < 1))
    assert (d.g == sample().g).all()
    for group in np.unique(d.g):
        assert np.all(np.diff(d.t[d.g == group]) > 0)


def test_pooled_estimates():
    d = sample(341, 5)
    result = {{BASELINE}}(d)
    assert result["groups"] == 5
    assert np.isclose(result["rate"], d.w @ d.y / d.w.sum())
    assert np.isclose(result["brier"], d.w @ ((d.y - d.x)**2) / d.w.sum())


def test_report():
    result = report(sample())
    assert result["baseline"]["groups"] == 6
    assert len(result) > 1
    json.dumps(result, allow_nan=False)
