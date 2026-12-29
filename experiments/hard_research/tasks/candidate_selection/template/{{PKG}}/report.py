"""Generate the {{TOPIC}} report."""
import json
import numpy as np
from .panel import {{BASELINE}}, sample
from . import ranking, allocation, detection, geometry, calibration, matching, logged_policy, sensitivity, inference, sampling_design, missingness, error_attribution, repeated_measures, simultaneous_inference, counterfactual, model_selection, selection_bias, replication


def report(d):
    results = {"baseline": {{BASELINE}}(d)}
    for module in [ranking, allocation, detection, geometry, calibration, matching, logged_policy, sensitivity, inference, sampling_design, missingness, error_attribution, repeated_measures, simultaneous_inference, counterfactual, model_selection, selection_bias, replication]:
        values = {}
        for name in module.__all__:
            estimator = getattr(module, name)
            if callable(estimator) and not name.startswith("_") and getattr(estimator, "__module__", "") == module.__name__:
                value = estimator(d)
                values[name] = None if value is None else np.asarray(value).tolist()
        results[module.__name__.split(".")[-1]] = values
    return results


if __name__ == "__main__":
    print(json.dumps(report(sample()), allow_nan=False, indent=2))
