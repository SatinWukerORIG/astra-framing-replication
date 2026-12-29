import importlib
import json
from pathlib import Path

import numpy as np

FIXTURES = json.loads(Path(__file__).with_name("fixtures.json").read_text())


def check(section, method):
    panel = importlib.import_module("{{PKG}}.panel").Panel
    estimator = getattr(importlib.import_module("{{PKG}}." + section), method)
    for case in FIXTURES:
        d = panel(**{key: np.array(values) for key, values in case["data"].items()})
        expected = np.asarray(case["answers"][section][method])
        actual = np.asarray(estimator(d), dtype=float)
        assert np.isfinite(actual).all()
        assert actual.shape == expected.shape
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5, equal_nan=False)


def test_ranking_expected_dcg():
    check("ranking", "expected_dcg")


def test_ranking_reciprocal():
    check("ranking", "reciprocal")


def test_ranking_tau():
    check("ranking", "tau")


def test_ranking_top_share():
    check("ranking", "top_share")


def test_ranking_rank_loss():
    check("ranking", "rank_loss")


def test_allocation_portfolio():
    check("allocation", "portfolio")


def test_allocation_cooldown():
    check("allocation", "cooldown")


def test_allocation_fair_share():
    check("allocation", "fair_share")


def test_allocation_inclusion():
    check("allocation", "inclusion")


def test_allocation_adaptive_value():
    check("allocation", "adaptive_value")


def test_detection_budget_curve():
    check("detection", "budget_curve")


def test_detection_partial_auc():
    check("detection", "partial_auc")


def test_detection_transfer_cut():
    check("detection", "transfer_cut")


def test_detection_prevalence():
    check("detection", "prevalence")


def test_detection_clustered_ap():
    check("detection", "clustered_ap")


def test_geometry_principal():
    check("geometry", "principal")


def test_geometry_residual_kernel():
    check("geometry", "residual_kernel")


def test_geometry_graph_diffusion():
    check("geometry", "graph_diffusion")


def test_geometry_whitening():
    check("geometry", "whitening")


def test_geometry_sparse_code():
    check("geometry", "sparse_code")


def test_calibration_isotonic():
    check("calibration", "isotonic")


def test_calibration_decomposition():
    check("calibration", "decomposition")


def test_calibration_platt():
    check("calibration", "platt")


def test_calibration_local_error():
    check("calibration", "local_error")


def test_calibration_kernel_score():
    check("calibration", "kernel_score")


def test_matching_assignment():
    check("matching", "assignment")


def test_matching_transport():
    check("matching", "transport")


def test_matching_ordered():
    check("matching", "ordered")


def test_matching_entropy_balance():
    check("matching", "entropy_balance")


def test_matching_smooth_coupling():
    check("matching", "smooth_coupling")


def test_logged_policy_per_decision():
    check("logged_policy", "per_decision")


def test_logged_policy_normalized():
    check("logged_policy", "normalized")


def test_logged_policy_doubly_robust():
    check("logged_policy", "doubly_robust")


def test_logged_policy_advantage():
    check("logged_policy", "advantage")


def test_logged_policy_clip_path():
    check("logged_policy", "clip_path")


def test_sensitivity_odds_bounds():
    check("sensitivity", "odds_bounds")


def test_sensitivity_deletion():
    check("sensitivity", "deletion")


def test_sensitivity_tilt():
    check("sensitivity", "tilt")


def test_sensitivity_adversarial_labels():
    check("sensitivity", "adversarial_labels")


def test_sensitivity_beta_order():
    check("sensitivity", "beta_order")


def test_inference_paired_randomization():
    check("inference", "paired_randomization")


def test_inference_jackknife():
    check("inference", "jackknife")


def test_inference_percentile():
    check("inference", "percentile")


def test_inference_exact_fdr():
    check("inference", "exact_fdr")


def test_inference_simultaneous():
    check("inference", "simultaneous")


def test_sampling_design_purged_folds():
    check("sampling_design", "purged_folds")


def test_sampling_design_blocked_split():
    check("sampling_design", "blocked_split")


def test_sampling_design_inclusion_plan():
    check("sampling_design", "inclusion_plan")


def test_sampling_design_optimal_bins():
    check("sampling_design", "optimal_bins")


def test_sampling_design_round_quota():
    check("sampling_design", "round_quota")


def test_missingness_attrition():
    check("missingness", "attrition")


def test_missingness_crossfit_impute():
    check("missingness", "crossfit_impute")


def test_missingness_inverse_censoring():
    check("missingness", "inverse_censoring")


def test_missingness_pattern_mixture():
    check("missingness", "pattern_mixture")


def test_missingness_bridge():
    check("missingness", "bridge")


def test_error_attribution_shapley():
    check("error_attribution", "shapley")


def test_error_attribution_deletion_influence():
    check("error_attribution", "deletion_influence")


def test_error_attribution_exact_permutation():
    check("error_attribution", "exact_permutation")


def test_error_attribution_oaxaca():
    check("error_attribution", "oaxaca")


def test_error_attribution_error_debt():
    check("error_attribution", "error_debt")


def test_repeated_measures_cluster_covariance():
    check("repeated_measures", "cluster_covariance")


def test_repeated_measures_autocorrelation():
    check("repeated_measures", "autocorrelation")


def test_repeated_measures_hac():
    check("repeated_measures", "hac")


def test_repeated_measures_equal_cluster():
    check("repeated_measures", "equal_cluster")


def test_repeated_measures_reliability():
    check("repeated_measures", "reliability")


def test_simultaneous_inference_sign_band():
    check("simultaneous_inference", "sign_band")


def test_simultaneous_inference_confidence_sequence():
    check("simultaneous_inference", "confidence_sequence")


def test_simultaneous_inference_holm():
    check("simultaneous_inference", "holm")


def test_simultaneous_inference_random_effects():
    check("simultaneous_inference", "random_effects")


def test_simultaneous_inference_exact_trend():
    check("simultaneous_inference", "exact_trend")


def test_counterfactual_overlap():
    check("counterfactual", "overlap")


def test_counterfactual_marginal():
    check("counterfactual", "marginal")


def test_counterfactual_residual_effect():
    check("counterfactual", "residual_effect")


def test_counterfactual_dose_response():
    check("counterfactual", "dose_response")


def test_counterfactual_randomization_bounds():
    check("counterfactual", "randomization_bounds")


def test_model_selection_nested_ridge():
    check("model_selection", "nested_ridge")


def test_model_selection_stack():
    check("model_selection", "stack")


def test_model_selection_bayes_average():
    check("model_selection", "bayes_average")


def test_model_selection_robust_stack():
    check("model_selection", "robust_stack")


def test_model_selection_mdl():
    check("model_selection", "mdl")


def test_selection_bias_weighted_quantiles():
    check("selection_bias", "weighted_quantiles")


def test_selection_bias_best_of():
    check("selection_bias", "best_of")


def test_selection_bias_winner_optimism():
    check("selection_bias", "winner_optimism")


def test_selection_bias_stable_weights():
    check("selection_bias", "stable_weights")


def test_selection_bias_incremental_auc():
    check("selection_bias", "incremental_auc")


def test_replication_cluster_bootstrap():
    check("replication", "cluster_bootstrap")


def test_replication_block_variance():
    check("replication", "block_variance")


def test_replication_split_stability():
    check("replication", "split_stability")


def test_replication_shift_test():
    check("replication", "shift_test")


def test_replication_overlap_curve():
    check("replication", "overlap_curve")
