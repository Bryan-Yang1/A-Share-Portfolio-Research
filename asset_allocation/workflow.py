"""Matched historical comparisons for the V5.3 allocation experiments."""

from itertools import combinations

import numpy as np
import pandas as pd

from evaluation.portfolio_metrics import evaluate

from data_preparation.global_inputs import ASSETS, DecisionInputs
from portfolio_execution.allocation_ledger import run_allocation_backtest
from .optimization import M5_METHODS, build_m5_targets, m5_arm_name
from risk_control.volatility import (
    M4_SOURCE_ARM, _validate_target_volatilities, build_m4_targets, m4_arm_name, volatility_target_text,
)
from asset_allocation.satellite_signals import build_m2_targets
from risk_control.equity_timing import build_m3_targets


COMPARISONS = (
    ("Fixed satellite vs CNY cash", "FIXED_BASKET", "CNY_CASH"),
    ("Fixed-slot selection at matched cash", "TREND_SLOTS", "SLOTS_CASH_MATCHED"),
    ("Normalized equal selection at matched cash", "TREND_EQUAL", "NORMALIZED_CASH_MATCHED"),
    ("Normalized inverse-vol selection and sizing at matched cash",
     "TREND_INV_VOL", "NORMALIZED_CASH_MATCHED"),
    ("Inverse volatility vs equal sizing, same eligible assets", "TREND_INV_VOL", "TREND_EQUAL"),
    ("Normalized budget vs 4% slots, same eligible assets", "TREND_EQUAL", "TREND_SLOTS"),
)
CASH_MATCHED_ARMS = (
    ("TREND_SLOTS", "SLOTS_CASH_MATCHED"),
    ("TREND_EQUAL", "NORMALIZED_CASH_MATCHED"),
    ("TREND_INV_VOL", "NORMALIZED_CASH_MATCHED"),
)
M3_COMPARISONS = (
    ("V5 timing with cash only", "M3_CASH_ONLY", "CNY_CASH"),
    ("V5 timing with identical trend satellite targets", "M3_TREND_INV_VOL", "TREND_INV_VOL"),
    ("Trend satellite with identical V5 timing", "M3_TREND_INV_VOL", "M3_CASH_ONLY"),
    ("Trend selection and sizing with identical V5 timing and cash",
     "M3_TREND_INV_VOL", "M3_NORMALIZED_CASH_MATCHED"),
)
M5_METHOD_LABELS = {
    "MIN_VAR": "satellite minimum variance",
    "HRP": "HRP",
    "CORE_MIN_VAR": "whole-portfolio minimum variance",
}


def _m4_comparisons(target_volatilities):
    controls = [
        (f"{volatility_target_text(target)} volatility target vs unscaled M3", m4_arm_name(target), M4_SOURCE_ARM)
        for target in target_volatilities
    ]
    pairs = [
        (f"{volatility_target_text(first)} vs {volatility_target_text(second)} volatility target",
         m4_arm_name(first), m4_arm_name(second))
        for first, second in combinations(target_volatilities, 2)
    ]
    return controls + pairs


def _m5_comparisons(target_volatilities):
    comparisons = []
    for target in target_volatilities:
        label = f"{volatility_target_text(target)} target"
        for method in M5_METHODS:
            comparisons.append((
                f"M5 {M5_METHOD_LABELS[method]} vs M4 inverse volatility, {label}",
                m5_arm_name(method, target), m4_arm_name(target),
            ))
        comparisons.extend([
            (f"M5 satellite minimum variance vs HRP, {label}",
             m5_arm_name("MIN_VAR", target), m5_arm_name("HRP", target)),
            (f"M5 whole-portfolio vs satellite minimum variance, {label}",
             m5_arm_name("CORE_MIN_VAR", target), m5_arm_name("MIN_VAR", target)),
        ])
    return comparisons


def _check_targets(targets, equity_weight, cap_fraction):
    if targets.duplicated(["date", "arm"]).any():
        raise ValueError("Target arm/date pairs must be unique.")
    weights = targets[["V5", "CNY_CASH", *ASSETS]]
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-12)
    if (weights.lt(-1e-12).any().any()
        or weights[list(ASSETS)].max().max() > (1 - equity_weight) * cap_fraction + 1e-12):
        raise ValueError("V5.3 targets exceed the funded long-only weights or asset cap.")
    np.testing.assert_allclose(targets.loc[targets["arm"].ne("V5"), "V5"], equity_weight)
    cash = targets.pivot(index="date", columns="arm", values="CNY_CASH")
    for a, b in CASH_MATCHED_ARMS:
        np.testing.assert_allclose(cash[a], cash[b], atol=1e-12)


def _downside_months(monthly):
    matrix = monthly.pivot(index="month", columns="arm", values="return").sort_index()
    # The allocation starts after the first day's mark and the archive ends mid-month.
    full = matrix.iloc[1:-1]
    if full.empty:
        raise ValueError("The matched sample needs complete months for the downside summary.")
    worst = full["V5"].nsmallest(int(np.ceil(len(full) / 10))).index
    observed = full.loc[worst]
    summary = observed.mean().rename("mean_return_in_worst_v5_months")
    return summary, observed.reset_index()


def _pairwise(summary, comparisons):
    metrics = (
        "cagr", "annualized_volatility", "max_drawdown", "longest_underwater_days",
        "mean_return_in_worst_v5_months", "annualized_one_way_turnover",
        "mean_v5_target_weight", "mean_satellite_target_weight",
    )
    by_arm = summary.set_index("arm")
    return pd.DataFrame.from_records([
        {
            "comparison": label, "arm": arm, "control": control,
            **{f"delta_{column}": by_arm.loc[arm, column] - by_arm.loc[control, column]
               for column in metrics},
        }
        for label, arm, control in comparisons
    ])


def _run_targets(inputs, targets, overlay_cost_bps, comparisons, *, v5_resize_cost_bps=0.0):
    dated_levels = inputs.valuation_levels.loc[targets["date"].min():]
    daily, trades = run_allocation_backtest(
        dated_levels, targets, overlay_cost_bps=overlay_cost_bps,
        v5_resize_cost_bps=v5_resize_cost_bps,
    )
    evaluation = evaluate(daily, trades)
    downside, worst_months = _downside_months(evaluation["monthly_returns"])
    summary = evaluation["summary"]
    summary["mean_return_in_worst_v5_months"] = summary["arm"].map(downside)
    summary["mean_v5_target_weight"] = summary["arm"].map(targets.groupby("arm")["V5"].mean())
    satellite_weight = targets.loc[:, list(ASSETS)].sum(axis=1)
    summary["mean_satellite_target_weight"] = summary["arm"].map(satellite_weight.groupby(targets["arm"]).mean())
    for cost in ("v5_resize_cost", "allocation_cost"):
        summary[f"{cost}_in_initial_nav_units"] = summary["arm"].map(trades.groupby("arm")[cost].sum())
    return {
        **evaluation,
        "portfolio_daily": daily,
        "rebalance_trades": trades,
        "targets": targets,
        "worst_v5_months": worst_months,
        "pairwise": _pairwise(summary, comparisons),
    }


def run_m2(
    inputs: DecisionInputs,
    *,
    signal_currency: str,
    overlay_cost_bps: float,
    equity_weight: float,
    cap_fraction: float,
    lookback_months: int,
    vol_com: int,
):
    """Run one point-in-time signal/cost scenario and summarize the matched arms."""
    targets, audit = build_m2_targets(
        inputs.decision_usd, inputs.decision_cny, inputs.schedule,
        assets=ASSETS, signal_currency=signal_currency, equity_weight=equity_weight,
        max_satellite_asset_fraction=cap_fraction, lookback_months=lookback_months, vol_com=vol_com,
    )
    _check_targets(targets, equity_weight, cap_fraction)
    reports = _run_targets(inputs, targets, overlay_cost_bps, COMPARISONS)
    return {**reports, "signal_audit": audit}


def run_m3(
    inputs: DecisionInputs,
    m2_targets: pd.DataFrame,
    *,
    overlay_cost_bps: float,
    v5_resize_cost_bps: float = 0.0,
    short_lookback_months: int = 3,
    long_lookback_months: int = 12,
):
    """Compare timed V5 allocations with their static and cash-matched controls."""
    targets_m3, audit = build_m3_targets(
        inputs.valuation_levels, inputs.schedule, m2_targets,
        short_lookback_months=short_lookback_months, long_lookback_months=long_lookback_months,
    )
    comparison_arms = ("V5", "CNY_CASH", "TREND_INV_VOL")
    controls = m2_targets.loc[m2_targets["arm"].isin(comparison_arms)]
    targets = pd.concat([controls, targets_m3], ignore_index=True)
    reports = _run_targets(
        inputs, targets, overlay_cost_bps, M3_COMPARISONS, v5_resize_cost_bps=v5_resize_cost_bps,
    )
    return {**reports, "v5_timing_audit": audit}


def run_m4(
    inputs: DecisionInputs,
    m3_targets: pd.DataFrame,
    *,
    overlay_cost_bps: float,
    v5_resize_cost_bps: float = 0.0,
    target_volatilities: tuple[float, ...] = (0.18, 0.20),
    vol_com: int = 60,
):
    """Compare total volatility targeting with the identical unscaled M3 targets."""
    target_volatilities = _validate_target_volatilities(target_volatilities)
    targets_m4, audit = build_m4_targets(
        inputs.valuation_levels, inputs.decision_cny, inputs.schedule, m3_targets,
        target_volatilities=target_volatilities, assets=ASSETS, vol_com=vol_com,
    )
    targets = pd.concat([m3_targets, targets_m4], ignore_index=True)
    reports = _run_targets(
        inputs, targets, overlay_cost_bps, _m4_comparisons(target_volatilities),
        v5_resize_cost_bps=v5_resize_cost_bps,
    )
    return {**reports, "risk_audit": audit}


def run_m5(
    inputs: DecisionInputs,
    m4_targets: pd.DataFrame,
    *,
    overlay_cost_bps: float,
    v5_resize_cost_bps: float = 0.0,
    target_volatilities: tuple[float, ...] = (0.18, 0.20),
    cap_fraction: float = 0.50,
    satellite_budget_cap: float = 0.20,
    vol_com: int = 60,
):
    """Compare constrained satellite optimizers at identical M4 risk targets."""
    target_volatilities = _validate_target_volatilities(target_volatilities)
    control_arms = {m4_arm_name(target) for target in target_volatilities}
    m3_dates = pd.DatetimeIndex(pd.to_datetime(
        m4_targets.loc[m4_targets["arm"].eq(M4_SOURCE_ARM), "date"], errors="raise",
    )).sort_values()
    missing_controls = control_arms - set(m4_targets["arm"])
    if missing_controls:
        raise ValueError(f"M5 needs the M4 comparison arms for its chosen targets: {sorted(missing_controls)}.")
    for arm in sorted(control_arms):
        control_dates = pd.DatetimeIndex(pd.to_datetime(
            m4_targets.loc[m4_targets["arm"].eq(arm), "date"], errors="raise",
        )).sort_values()
        if not control_dates.equals(m3_dates):
            raise ValueError(f"M4 comparison arm {arm} must share all M3 rebalance dates.")
    targets_m5, audit = build_m5_targets(
        inputs.valuation_levels, inputs.decision_cny, inputs.schedule, m4_targets,
        target_volatilities=target_volatilities, assets=ASSETS,
        max_satellite_asset_fraction=cap_fraction,
        satellite_budget_cap=satellite_budget_cap, vol_com=vol_com,
    )
    targets = pd.concat([m4_targets, targets_m5], ignore_index=True)
    if targets.duplicated(["date", "arm"]).any():
        raise ValueError("M5 inputs and optimized targets must not duplicate date/arm pairs.")
    reports = _run_targets(
        inputs, targets, overlay_cost_bps, _m5_comparisons(target_volatilities),
        v5_resize_cost_bps=v5_resize_cost_bps,
    )
    return {**reports, "optimization_audit": audit}
