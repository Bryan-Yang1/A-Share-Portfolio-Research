import numpy as np
import pandas as pd
import pytest

from asset_allocation.workflow import run_m4, run_m5
from data_preparation.global_inputs import DecisionInputs
from portfolio_execution.allocation_ledger import run_allocation_backtest
from asset_allocation.optimization import (
    M5_METHODS,
    build_m5_targets,
    hierarchical_risk_parity_weights,
    m5_arm_name,
    minimum_variance_weights,
)
from risk_control.volatility import build_m4_targets, m4_arm_name


ASSETS = ("IVV", "BIL", "IEF", "GLD", "AQMIX")
WEIGHTS = ["V5", "CNY_CASH", *ASSETS]


def synthetic_inputs():
    rng = np.random.default_rng(19)
    dates = pd.bdate_range("2020-01-01", periods=500)
    returns = pd.DataFrame(
        rng.normal(0.0002, 0.05, (len(dates), 6)),
        index=dates,
        columns=["V5", *ASSETS],
    )
    levels = (1 + returns).cumprod()
    schedule = pd.DataFrame({
        "signal_date": [dates[400], dates[450]],
        "execution_date": [dates[402], dates[452]],
    })
    m3 = pd.DataFrame.from_records([
        {
            "date": date,
            "arm": "M3_TREND_INV_VOL",
            "V5": 0.50,
            "CNY_CASH": 0.30,
            "IVV": 0.08,
            "BIL": 0.07,
            "IEF": 0.05,
            "GLD": 0.0,
            "AQMIX": 0.0,
        }
        for date in schedule["execution_date"]
    ])
    return levels, schedule, m3


def assert_funded(targets):
    weights = targets.loc[:, WEIGHTS]
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    assert weights.ge(0).all().all()


def test_m4_scales_all_risky_assets_and_reconciles_cash():
    levels, schedule, m3 = synthetic_inputs()
    targets, audit = build_m4_targets(
        levels, levels[list(ASSETS)], schedule, m3,
    )
    assert_funded(targets)
    assert set(targets["arm"]) == {"M4_TREND_INV_VOL_VOL18", "M4_TREND_INV_VOL_VOL20"}
    assert audit["volatility_scale"].between(0, 1).all()
    assert (audit["volatility_scale"] < 1).any()
    np.testing.assert_allclose(
        audit["post_scale_annualized_volatility"],
        np.minimum(audit["pre_scale_annualized_volatility"], audit["target_annualized_volatility"]),
        rtol=0,
        atol=1e-12,
    )
    for index, row in targets.iterrows():
        scale = audit.loc[index, "volatility_scale"]
        source = m3.loc[m3["date"].eq(row["date"])].iloc[0]
        expected = source[["V5", *ASSETS]].astype(float).to_numpy() * scale
        np.testing.assert_allclose(row[["V5", *ASSETS]].astype(float), expected)


def test_m4_forecast_does_not_use_post_signal_levels():
    levels, schedule, m3 = synthetic_inputs()
    original, original_audit = build_m4_targets(levels, levels[list(ASSETS)], schedule, m3)
    changed = levels.copy()
    first_signal = schedule.loc[0, "signal_date"]
    changed.loc[changed.index >= first_signal, "V5"] *= 1.5
    revised, revised_audit = build_m4_targets(changed, changed[list(ASSETS)], schedule, m3)
    first_execution = schedule.loc[0, "execution_date"]
    pd.testing.assert_frame_equal(
        original.loc[original["date"].eq(first_execution)].reset_index(drop=True),
        revised.loc[revised["date"].eq(first_execution)].reset_index(drop=True),
    )
    assert (original_audit["covariance_last_return_date"] < original_audit["signal_date"]).all()


def test_m5_preserves_m3_budgets_eligibility_and_caps():
    levels, schedule, m3 = synthetic_inputs()
    targets, audit = build_m5_targets(
        levels, levels[list(ASSETS)], schedule, m3,
        target_volatilities=(10.0,),
    )
    assert_funded(targets)
    assert set(targets["arm"]) == {m5_arm_name(method, 10.0) for method in M5_METHODS}
    np.testing.assert_allclose(targets["V5"], 0.5, rtol=0, atol=1e-12)
    np.testing.assert_allclose(targets[list(ASSETS)].sum(axis=1), 0.2, rtol=0, atol=1e-12)
    assert targets[list(ASSETS)].max().max() <= 0.1 + 1e-12
    assert targets[["GLD", "AQMIX"]].eq(0).all().all()
    assert np.allclose(audit["volatility_scale"], 1.0)
    assert audit.loc[audit["optimization_method"].eq("MIN_VAR"), "solver_status"].eq("converged").all()
    core = audit.loc[audit["optimization_method"].eq("CORE_MIN_VAR")]
    assert core["pre_scale_portfolio_variance_change_vs_m3"].le(1e-10).all()


def test_optimizer_known_solution_and_hrp_budget():
    covariance = pd.DataFrame(
        np.diag([0.04, 0.01, 0.02]),
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )
    minimum, result = minimum_variance_weights(covariance, budget=1.0, cap=1.0)
    assert result.success
    np.testing.assert_allclose(minimum, np.array([1, 4, 2]) / 7, atol=1e-7)
    hrp = hierarchical_risk_parity_weights(covariance)
    np.testing.assert_allclose(hrp.sum(), 1.0)
    assert (hrp > 0).all()


def test_whole_portfolio_variance_uses_covariance_with_fixed_core():
    covariance = pd.DataFrame(np.diag([0.04, 0.01]), index=["A", "B"], columns=["A", "B"])
    # Asset A is more volatile on its own, but it hedges the fixed core.
    core_covariance = pd.Series([-0.02, 0.005], index=covariance.index)
    satellite, _ = minimum_variance_weights(covariance, budget=0.20, cap=0.20)
    whole_portfolio, _ = minimum_variance_weights(
        covariance, budget=0.20, cap=0.20, weighted_core_covariance=0.80 * core_covariance,
    )
    np.testing.assert_allclose(satellite, [0.04, 0.16], atol=1e-7)
    np.testing.assert_allclose(whole_portfolio, [0.20, 0.0], atol=1e-7)


def test_optimizers_reject_an_indefinite_covariance():
    invalid = pd.DataFrame([[0.04, 0.05], [0.05, 0.01]], index=["A", "B"], columns=["A", "B"])
    with pytest.raises(ValueError, match="positive semidefinite"):
        minimum_variance_weights(invalid, budget=0.20, cap=0.20)
    with pytest.raises(ValueError, match="positive semidefinite"):
        hierarchical_risk_parity_weights(invalid)


def test_custom_targets_and_csv_dates_reach_matched_comparisons():
    levels, schedule, m3 = synthetic_inputs()
    cash = m3.assign(arm="CNY_CASH", V5=.8, CNY_CASH=.2, **dict.fromkeys(ASSETS, 0.0))
    v5 = cash.assign(arm="V5", V5=1.0, CNY_CASH=0.0)
    inputs = DecisionInputs(
        valuation_levels=levels.assign(CNY_CASH=1.0),
        decision_usd=levels[list(ASSETS)],
        decision_cny=levels[list(ASSETS)],
        schedule=schedule.astype(str),
        observation_audit=pd.DataFrame(),
        fx_audit=pd.DataFrame(),
        source_files=(),
    )
    # These levels previously rounded to the same arm and failed before reporting.
    targets = (0.195, 0.19500001)
    m4 = run_m4(inputs, pd.concat([v5, cash, m3]), overlay_cost_bps=0, target_volatilities=targets)
    assert len(set(map(m4_arm_name, targets))) == 2
    m5 = run_m5(inputs, m4["targets"], overlay_cost_bps=0, target_volatilities=targets)
    assert len(m5["pairwise"]) == 10
    assert set(m5["pairwise"]["control"]).issuperset(map(m4_arm_name, targets))
    missing = m4["targets"].loc[
        ~(
            m4["targets"]["arm"].eq(m4_arm_name(targets[0]))
            & m4["targets"]["date"].eq(schedule["execution_date"].iloc[-1])
        )
    ]
    with pytest.raises(ValueError, match="share all M3 rebalance dates"):
        run_m5(inputs, missing, overlay_cost_bps=0, target_volatilities=targets)


def test_m4_and_m5_targets_run_through_existing_ledger():
    levels, schedule, m3 = synthetic_inputs()
    m4, _ = build_m4_targets(levels, levels[list(ASSETS)], schedule, m3)
    m5, _ = build_m5_targets(
        levels, levels[list(ASSETS)], schedule, pd.concat([m3, m4], ignore_index=True),
    )
    targets = pd.concat([m3, m4, m5], ignore_index=True)
    valuation = levels.loc[targets["date"].min():].assign(CNY_CASH=1.0)
    daily, trades = run_allocation_backtest(valuation, targets, overlay_cost_bps=10.0)
    assert set(daily["arm"]) == set(targets["arm"])
    assert daily.groupby("arm")["nav"].apply(lambda values: np.isfinite(values).all() and values.gt(0).all()).all()
    assert not trades.empty
