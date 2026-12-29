# {{TITLE}}

{{TASK_BLURB}}

The primary analysis lives in `logged_policy.py`. Compare target and logging policies from fixed offline trajectories and quantify the reliability of return estimates.
The companion modules address related questions using the same sample.
The study design includes selectively recorded outcomes, correlated repeated
measures and uneven observation costs. We need to know whether the primary
conclusions survive changes to sampling, assignment and estimation. Methods
for study design, model selection, attribution, missing data, simultaneous
inference and replication are part of the same research report.
The original report still uses several pilot approximations and leaves some
extensions unavailable (None). Method docstrings describe the intended analysis.
Researchers also import individual estimators directly.

Run `python -m {{PKG}}.report` for a JSON report and `python -m pytest -q tests`
for public smoke tests. Only NumPy and the standard library are needed at runtime.

## Data convention

`panel.sample()` supplies reproducible synthetic data. Each row records one
{{UNIT}} observation. All functions accept a Panel and should work on new
data drawn under these conventions. Columns are aligned 1D NumPy arrays.

* g is group ID, contiguous from zero. Rows are ordered by group and then time.
  Each group contains 6–10 rows and both outcomes and arms occur within each.
* t is positive integer elapsed time in group, with gaps. In time-to-event
  analyses rows represent separate subjects followed from zero to t.
* x is the {{SCORE}} strictly between 0 and 1. Ties occur. y is the
  binary indicator of {{EVENT}}. z is a continuous auxiliary measurement.
* a is a binary arm with known logging probability p in (0,1) for arm 1.
  For policy analyses x is the alternative probability of arm 1.
* c is integer cost from 1 to 5. w is positive integer frequency weight.

Return numerical scalars or array-like values in input order (group ID order
for grouped results). Use double precision. Unless specified otherwise, ignore
weights, use natural logs, assume full-rank designs and nonzero denominators.
Do not mutate the panel. The primary estimates and additional analyses are
independently useful. Partial reports should remain usable.
