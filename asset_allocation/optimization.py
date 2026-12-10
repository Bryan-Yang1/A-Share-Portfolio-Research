"""M5 constrained satellite optimization with M4 volatility targeting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import OptimizeResult, minimize
from scipy.spatial.distance import squareform

from risk_control.volatility import (
    M4_SOURCE_ARM,
    _target_label,
    _validate_target_volatilities,
    build_risk_forecasts,
    scale_risky_target,
    schedule_for_executions,
    source_m3_rows,
)
from asset_allocation.satellite_signals import DEFAULT_ASSETS


OBJECTIVES = {
    "MIN_VAR": "satellite_variance",
    "HRP": "hierarchical_satellite_risk",
    "CORE_MIN_VAR": "whole_portfolio_variance",
}
M5_METHODS = tuple(OBJECTIVES)


def m5_arm_name(method: str, target_volatility: float) -> str:
    if method not in M5_METHODS:
        raise ValueError(f"Unknown M5 method: {method}.")
    return f"M5_{method}_VOL{_target_label(target_volatility)}"


def _cap_allocation(raw: np.ndarray, budget: float, cap: float) -> np.ndarray:
    raw = np.asarray(raw, dtype=float)
    if (
        raw.ndim != 1
        or not len(raw)
        or not np.isfinite(raw).all()
        or (raw < 0).any()
        or raw.max() <= 0
        or not np.isfinite([budget, cap]).all()
        or budget < 0
        or cap <= 0
        or budget > cap * len(raw) + 1e-12
    ):
        raise ValueError("Capped allocation needs feasible nonnegative weights and a positive cap.")
    raw = raw / raw.max()
    weights = np.zeros(len(raw))
    active = np.arange(len(raw))
    remaining = budget
    while len(active):
        active_raw = raw[active]
        denominator = active_raw.sum()
        proportions = (
            active_raw / denominator if denominator > 0 else np.full(len(active), 1 / len(active))
        )
        proposed = remaining * proportions
        capped = proposed > cap
        if not capped.any():
            weights[active] = proposed
            break
        weights[active[capped]] = cap
        remaining = max(0.0, remaining - cap * capped.sum())
        active = active[~capped]
    if not np.isclose(weights.sum(), budget) or (weights > cap + 1e-10).any():
        raise RuntimeError("Optimized satellite weights do not satisfy their budget and cap.")
    return weights


def _covariance_values(covariance: pd.DataFrame, label: str) -> np.ndarray:
    if (
        covariance.empty
        or covariance.index.has_duplicates
        or not covariance.index.equals(covariance.columns)
    ):
        raise ValueError(f"{label} requires unique, consistently ordered covariance axes.")
    values = covariance.to_numpy(dtype=float)
    diagonal = np.diag(values)
    if not np.isfinite(values).all() or (diagonal <= 0).any():
        raise ValueError(f"{label} requires finite, strictly positive asset variances.")
    normalized = values / diagonal.max()
    if not np.allclose(normalized, normalized.T, rtol=0, atol=1e-12):
        raise ValueError(f"{label} requires a symmetric covariance matrix.")
    symmetric = 0.5 * values + 0.5 * values.T
    if np.linalg.eigvalsh(symmetric / diagonal.max()).min() < -1e-10:
        raise ValueError(f"{label} requires a positive semidefinite covariance matrix.")
    return symmetric


def minimum_variance_weights(
    covariance: pd.DataFrame,
    *,
    budget: float,
    cap: float,
    weighted_core_covariance: pd.Series | None = None,
) -> tuple[np.ndarray, object]:
    """Minimize variance at a fixed budget with long-only satellite caps.

    Pass the covariances between each satellite and the fixed V5 sleeve,
    multiplied by the V5 weight, to include the core-satellite cross term.
    The fixed core variance is constant over the feasible satellite weights.
    """
    values = _covariance_values(covariance, "Minimum variance")
    count = len(values)
    if (
        not np.isfinite([budget, cap]).all()
        or budget < 0
        or cap <= 0
        or budget > count * cap + 1e-12
    ):
        raise ValueError("Minimum variance requires a feasible nonnegative budget and positive cap.")
    core = np.zeros(count)
    if weighted_core_covariance is not None:
        if not weighted_core_covariance.index.equals(covariance.index):
            raise ValueError("Weighted core covariances must match the satellite covariance order.")
        core = weighted_core_covariance.to_numpy(dtype=float)
        if not np.isfinite(core).all():
            raise ValueError("Weighted core covariances must be finite.")
    budget = min(budget, count * cap)
    if budget == 0:
        return core * 0.0, OptimizeResult(
            x=np.zeros(count), success=True, status=0, nit=0, fun=0.0,
            message="Zero satellite budget.",
        )

    start = np.full(count, budget / count)
    scale = max(float(np.diag(values).max()), float(np.abs(core).max()))
    scaled = values / scale
    linear = core / scale
    result = minimize(
        lambda weight: float(weight @ scaled @ weight + 2 * linear @ weight),
        start,
        jac=lambda weight: 2 * (scaled @ weight + linear),
        method="SLSQP",
        bounds=[(0.0, cap)] * count,
        constraints=[{"type": "eq", "fun": lambda weight: weight.sum() - budget,
                      "jac": lambda weight: np.ones(count)}],
        options={"maxiter": 1000, "ftol": 1e-15},
    )
    if not result.success:
        raise RuntimeError(f"Minimum-variance optimization failed: {result.message}")
    weights = np.asarray(result.x, dtype=float)
    if (
        not np.isfinite(weights).all()
        or weights.min() < -1e-9
        or weights.max() > cap + 1e-9
        or not np.isclose(weights.sum(), budget, rtol=0, atol=1e-9)
    ):
        raise RuntimeError("Minimum-variance optimizer returned infeasible weights.")
    return _cap_allocation(np.clip(weights, 0.0, cap), budget, cap), result


def _cluster_variance(covariance: np.ndarray, indices: list[int]) -> float:
    selected = covariance[np.ix_(indices, indices)]
    variances = np.diag(selected)
    inverse_variance = variances.min() / variances
    weights = inverse_variance / inverse_variance.sum()
    return max(0.0, float(weights @ selected @ weights))


def hierarchical_risk_parity_weights(covariance: pd.DataFrame) -> np.ndarray:
    """Allocate by single-linkage HRP recursive bisection, before portfolio caps."""
    values = _covariance_values(covariance, "HRP")
    count = len(values)
    if count == 1:
        return np.ones(1)
    volatility = np.sqrt(np.diag(values))
    correlation = values / np.outer(volatility, volatility)
    correlation = np.clip(correlation, -1.0, 1.0)
    distance = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - correlation)))
    tree = linkage(squareform(distance, checks=False), method="single", optimal_ordering=True)
    order = leaves_list(tree).tolist()
    weights = np.ones(count)
    clusters = [order]
    while clusters:
        cluster = clusters.pop(0)
        if len(cluster) <= 1:
            continue
        split = len(cluster) // 2
        left, right = cluster[:split], cluster[split:]
        left_variance = _cluster_variance(values, left)
        right_variance = _cluster_variance(values, right)
        combined_variance = left_variance + right_variance
        left_share = right_variance / combined_variance if combined_variance > 0 else 0.5
        weights[left] *= left_share
        weights[right] *= 1.0 - left_share
        clusters.extend((left, right))
    return weights


def build_m5_targets(
    valuation_levels: pd.DataFrame,
    decision_cny: pd.DataFrame,
    schedule: pd.DataFrame,
    m3_targets: pd.DataFrame,
    *,
    target_volatilities: tuple[float, ...] = (0.18, 0.20),
    assets: tuple[str, ...] = DEFAULT_ASSETS,
    max_satellite_asset_fraction: float = 0.50,
    satellite_budget_cap: float = 0.20,
    vol_com: float = 60,
    vol_min_observations: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Optimize eligible satellites at M3's V5 weight and invested budget.

    MIN_VAR and HRP use satellite covariance. CORE_MIN_VAR additionally uses
    covariance with V5 to minimize whole-portfolio variance before M4 scaling.
    """
    assets = tuple(assets)
    target_volatilities = _validate_target_volatilities(target_volatilities)
    if not 0 < max_satellite_asset_fraction <= 1 or not 0 < satellite_budget_cap <= 1:
        raise ValueError("M5 satellite and asset caps must be positive fractions no greater than one.")
    source = source_m3_rows(m3_targets, assets=assets, source_arm=M4_SOURCE_ARM)
    required_schedule = schedule_for_executions(schedule, source.index)
    forecasts = build_risk_forecasts(
        valuation_levels, decision_cny, required_schedule, assets=assets,
        vol_com=vol_com, vol_min_observations=vol_min_observations,
    )
    if not source.index.isin(forecasts).all():
        raise ValueError("Every M3 target date requires a point-in-time covariance forecast.")

    target_rows, audit_rows = [], []
    cap = satellite_budget_cap * max_satellite_asset_fraction
    for date, source_row in source.iterrows():
        forecast = forecasts[date]
        names = list(assets)
        source_satellites = source_row.loc[names].astype(float)
        eligible_names = source_satellites.index[source_satellites > 0].tolist()
        budget = float(source_satellites.sum())
        if budget > satellite_budget_cap + 1e-12:
            raise ValueError("M3 source satellite weights exceed the M5 budget cap.")
        if budget > cap * len(eligible_names) + 1e-12:
            raise ValueError("M3 satellite budget is infeasible under the M5 asset cap.")
        full_covariance = forecast.covariance.loc[names, names].to_numpy(dtype=float)
        weighted_core_covariance = forecast.covariance.loc[names, "V5"] * float(source_row["V5"])
        source_weights = source_satellites.to_numpy(dtype=float)
        source_satellite_variance = float(source_weights @ full_covariance @ source_weights)
        source_cross = 2 * float(weighted_core_covariance @ source_satellites)
        source_variance = (
            float(source_row["V5"]) ** 2 * float(forecast.covariance.loc["V5", "V5"])
            + source_satellite_variance + source_cross
        )
        if eligible_names:
            covariance = forecast.covariance.loc[eligible_names, eligible_names]
            minimum, minimum_result = minimum_variance_weights(covariance, budget=budget, cap=cap)
            hrp = _cap_allocation(hierarchical_risk_parity_weights(covariance), budget, cap)
            core, core_result = minimum_variance_weights(
                covariance, budget=budget, cap=cap,
                weighted_core_covariance=weighted_core_covariance.loc[eligible_names],
            )
            solutions = {
                "MIN_VAR": (minimum, minimum_result),
                "HRP": (hrp, None),
                "CORE_MIN_VAR": (core, core_result),
            }
        else:
            solutions = {method: (np.empty(0), None) for method in M5_METHODS}
        for method in M5_METHODS:
            weights, solver = solutions[method]
            optimized_source = source_row.copy()
            optimized_source.loc[names] = 0.0
            optimized_source.loc[eligible_names] = weights
            optimized_source["CNY_CASH"] = max(
                0.0, 1.0 - float(optimized_source["V5"]) - float(weights.sum()),
            )
            satellite_weights = optimized_source.loc[names].to_numpy(dtype=float)
            satellite_variance = float(satellite_weights @ full_covariance @ satellite_weights)
            cross = 2 * float(weighted_core_covariance.to_numpy() @ satellite_weights)
            variance_change = (satellite_variance - source_satellite_variance) + (cross - source_cross)
            if method == "CORE_MIN_VAR" and source_satellites.le(cap + 1e-12).all() and variance_change > 1e-10:
                raise RuntimeError("Core-aware minimum variance worsened the feasible M3 forecast.")
            for target in target_volatilities:
                row, audit = scale_risky_target(
                    optimized_source, forecast, target, m5_arm_name(method, target), assets=assets,
                )
                audit.update({
                    "optimization_method": method,
                    "optimization_objective": OBJECTIVES[method],
                    "eligible_assets": ",".join(eligible_names),
                    "eligible_count": len(eligible_names),
                    "solver_status": "converged" if solver is not None else "not_applicable",
                    "solver_iterations": int(solver.nit) if solver is not None else 0,
                    "cap_binding_count": int(np.sum(weights >= cap - 1e-9)),
                    "m3_pre_scale_annualized_volatility": float(np.sqrt(max(0.0, source_variance))),
                    "pre_scale_satellite_variance": satellite_variance,
                    "pre_scale_v5_satellite_variance_contribution": cross,
                    "pre_scale_portfolio_variance_change_vs_m3": variance_change,
                })
                target_rows.append(row)
                audit_rows.append(audit)
    return pd.DataFrame.from_records(target_rows), pd.DataFrame.from_records(audit_rows)
