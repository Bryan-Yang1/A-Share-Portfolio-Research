import numpy as np
import pandas as pd

from evaluation.selection_residuals import evaluate_cohort


def synthetic_cohort():
    returns = {
        "A1": 0.30, "A2": 0.02, "A3": -0.01,
        "B1": 0.25, "B2": 0.04, "B3": 0.00,
        "C1": 0.20, "C2": 0.06, "C3": 0.01,
        "D1": 0.15, "D2": 0.08, "D3": 0.03,
    }
    selected = {"A2", "B2", "C2", "D2"}
    scores = {
        code: 0.95 - 0.01 * i if code in selected else 0.50 - 0.01 * i
        for i, code in enumerate(returns)
    }
    outcomes = pd.DataFrame({
        "formation_date": pd.Timestamp("2024-01-31"),
        "ts_code": list(returns),
        "index_code": [code[0] for code in returns],
        "target_entry_at": pd.Timestamp("2024-02-01 09:30"),
        "target_exit_at": pd.Timestamp("2024-03-01 09:30"),
        "forward_return": list(returns.values()),
        "return_status": "exact_adjusted_open_proxy",
        "is_outcome_assumption": False,
    })
    prediction = outcomes[["ts_code", "index_code"]].copy()
    prediction["score"] = prediction["ts_code"].map(scores)
    targets = pd.DataFrame({
        "ts_code": sorted(selected),
        "index_code": [code[0] for code in sorted(selected)],
        "target_weight": 0.25,
        "execution_date": pd.Timestamp("2024-02-01"),
    })
    return prediction, outcomes, targets


def test_constrained_oracle_and_selection_gap():
    scores, outcomes, targets = synthetic_cohort()
    metrics, comparison, deciles = evaluate_cohort(
        scores, outcomes, targets, sample="all_resolved", requested_stocks=4,
        industry_count_cap=1, top_fraction=0.25,
    )
    oracle = set(comparison.loc[comparison["in_oracle"], "ts_code"])
    assert oracle == {"A1", "B1", "C1", "D1"}
    assert np.isclose(metrics["oracle_monthly_return"], 0.225)
    assert np.isclose(metrics["model_monthly_return"], 0.05)
    assert np.isclose(metrics["selection_regret"], 0.175)
    assert metrics["oracle_overlap"] == 0
    assert metrics["selected_top30_precision"] == 0
    assert metrics["top30_prediction_overlap"] == 0
    assert metrics["model_observation_coverage"] == 1
    assert set(deciles["score_decile"]) == set(range(1, 11))


def test_exact_open_sample_excludes_proxy_outcomes():
    scores, outcomes, targets = synthetic_cohort()
    outcomes.loc[outcomes["ts_code"].eq("A1"), [
        "return_status", "is_outcome_assumption",
    ]] = ["prior_close_exit_valuation_proxy", True]
    metrics, comparison, _ = evaluate_cohort(
        scores, outcomes, targets, sample="exact_open_only", requested_stocks=4,
        industry_count_cap=1, top_fraction=0.25,
    )
    oracle = set(comparison.loc[comparison["in_oracle"], "ts_code"])
    assert "A1" not in oracle
    assert "A2" in oracle
    assert np.isclose(metrics["exact_open_share"], 1.0)
    assert np.isclose(metrics["assumed_outcome_share"], 0.0)
    assert np.isclose(metrics["model_observation_coverage"], 1.0)
