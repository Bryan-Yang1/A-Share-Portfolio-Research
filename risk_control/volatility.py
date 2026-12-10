"""Point-in-time covariance forecasts and M4 portfolio volatility targeting."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd

from asset_allocation.satellite_signals import DEFAULT_ASSETS, _positive_levels, _session_index


M4_SOURCE_ARM = "M3_TREND_INV_VOL"


@dataclass(frozen=True)
class RiskForecast:
    signal_date: pd.Timestamp
    execution_date: pd.Timestamp
    covariance: pd.DataFrame
    last_return_date: pd.Timestamp


def _target_label(target_volatility: float) -> str:
    target, = _validate_target_volatilities((target_volatility,))
    percentage = format(Decimal(str(target)) * 100, "f")
    whole, _, decimal = percentage.partition(".")
    decimal = decimal.rstrip("0")
    return f"{whole}_{decimal}" if decimal else whole


def m4_arm_name(target_volatility: float) -> str:
    return f"M4_TREND_INV_VOL_VOL{_target_label(target_volatility)}"


def volatility_target_text(target_volatility: float) -> str:
    return _target_label(target_volatility).replace("_", ".") + "%"


def _validate_target_volatilities(target_volatilities) -> tuple[float, ...]:
    targets = tuple(float(target) for target in target_volatilities)
    if (
        not targets
        or len(targets) != len(set(targets))
        or not np.isfinite(targets).all()
        or any(target <= 0 for target in targets)
    ):
        raise ValueError("Portfolio volatility targets must be unique, finite and strictly positive.")
    return targets


def _dated_schedule(schedule: pd.DataFrame) -> pd.DataFrame:
    if not {"signal_date", "execution_date"}.issubset(schedule.columns):
        raise ValueError("The schedule requires signal dates and execution dates.")
    signals = _session_index(pd.to_datetime(schedule["signal_date"], errors="raise"), "Signal dates")
    executions = _session_index(
        pd.to_datetime(schedule["execution_date"], errors="raise"), "Execution dates",
    )
    if not (signals < executions).all() or not (executions[:-1] < signals[1:]).all():
        raise ValueError("Each risk execution must follow its signal and precede the next signal.")
    return schedule.assign(signal_date=signals, execution_date=executions)


def schedule_for_executions(schedule: pd.DataFrame, execution_dates) -> pd.DataFrame:
    """Return the chronological decision marks corresponding to the source targets."""
    dated = _dated_schedule(schedule)
    dates = _session_index(pd.to_datetime(execution_dates, errors="raise"), "Target dates")
    if not dates.isin(dated["execution_date"]).all():
        raise ValueError("Every M3 target date requires a scheduled risk forecast.")
    return dated.loc[dated["execution_date"].isin(dates)]


def _validated_covariance(matrix: pd.DataFrame, signal_date: pd.Timestamp) -> np.ndarray:
    values = matrix.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Covariance forecast is missing or nonfinite at {signal_date.date()}.")
    tolerance = 1e-12 * float(np.max(np.abs(values)))
    if not np.allclose(values, values.T, rtol=0, atol=tolerance):
        raise ValueError(f"Covariance forecast is not symmetric at {signal_date.date()}.")
    if np.linalg.eigvalsh(values).min() < -tolerance:
        raise ValueError(f"Covariance forecast is not positive semidefinite at {signal_date.date()}.")
    return values


def build_risk_forecasts(
    valuation_levels: pd.DataFrame,
    decision_cny: pd.DataFrame,
    schedule: pd.DataFrame,
    *,
    assets: tuple[str, ...] = DEFAULT_ASSETS,
    vol_com: float = 60,
    vol_min_observations: int = 60,
) -> dict[pd.Timestamp, RiskForecast]:
    """Forecast annualized CNY covariance using only pre-signal daily returns."""
    assets = tuple(assets)
    risky = ("V5", *assets)
    if not assets or len(set(risky)) != len(risky) or "CNY_CASH" in risky:
        raise ValueError("Risk assets must be distinct and exclude CNY cash.")
    if (
        not np.isfinite(vol_com) or vol_com <= 0
        or not isinstance(vol_min_observations, (int, np.integer))
        or vol_min_observations < 2
    ):
        raise ValueError("Require a finite positive EWMA center of mass and at least two observations.")
    dates = _session_index(valuation_levels.index, "Valuation dates")
    if not dates.equals(_session_index(decision_cny.index, "CNY decision dates")):
        raise ValueError("Valuation and decision levels must share the same sessions.")
    v5 = _positive_levels(valuation_levels, ("V5",), "V5 valuation marks")
    foreign = _positive_levels(decision_cny, assets, "CNY decision marks")
    levels = v5.join(foreign)
    schedule = _dated_schedule(schedule)
    signals, executions = schedule["signal_date"], schedule["execution_date"]
    if not signals.isin(dates).all() or not executions.isin(dates).all():
        raise ValueError("Every signal and execution date must have a risk input mark.")

    returns = levels.pct_change(fill_method=None)
    if not np.isfinite(returns.iloc[1:].to_numpy()).all():
        raise ValueError("Risk input marks must imply finite daily returns.")
    covariances = returns.shift(1).ewm(
        com=vol_com, min_periods=vol_min_observations,
    ).cov(bias=True) * 252
    forecasts = {}
    for signal_date, execution_date in zip(signals, executions, strict=True):
        matrix = covariances.loc[signal_date].loc[list(risky), list(risky)].astype(float)
        _validated_covariance(matrix, signal_date)
        signal_position = dates.get_loc(signal_date)
        if signal_position == 0:
            raise ValueError("Covariance estimation requires a prior Shanghai session.")
        forecasts[execution_date] = RiskForecast(
            signal_date=signal_date,
            execution_date=execution_date,
            covariance=matrix,
            last_return_date=dates[signal_position - 1],
        )
    return forecasts


def source_m3_rows(
    m3_targets: pd.DataFrame,
    *,
    assets: tuple[str, ...] = DEFAULT_ASSETS,
    source_arm: str = M4_SOURCE_ARM,
) -> pd.DataFrame:
    columns = ["date", "arm", "V5", "CNY_CASH", *assets]
    if (
        m3_targets.columns.has_duplicates
        or len(set(columns)) != len(columns)
        or not set(columns).issubset(m3_targets.columns)
        or m3_targets.duplicated(["date", "arm"]).any()
    ):
        raise ValueError("M3 targets require unique date/arm pairs and all portfolio weights.")
    source = m3_targets.loc[m3_targets["arm"].eq(source_arm), columns].copy()
    source["date"] = pd.to_datetime(source["date"], errors="raise")
    source = source.set_index("date").sort_index()
    weights = source[["V5", "CNY_CASH", *assets]].astype(float)
    if (
        source.empty
        or source.index.has_duplicates
        or not np.isfinite(weights.to_numpy()).all()
        or weights.lt(-1e-12).any().any()
        or not np.allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    ):
        raise ValueError(f"{source_arm} must supply funded long-only targets on unique dates.")
    _session_index(source.index, "M3 target dates")
    return weights.assign(arm=source_arm).loc[:, columns[1:]]


def scale_risky_target(
    source: pd.Series,
    forecast: RiskForecast,
    target_volatility: float,
    arm: str,
    *,
    assets: tuple[str, ...] = DEFAULT_ASSETS,
) -> tuple[dict, dict]:
    """Scale all risky sleeves down to the target and retain the residue in CNY cash."""
    target_volatility, = _validate_target_volatilities((target_volatility,))
    risky = ["V5", *assets]
    funded = source.loc[[*risky, "CNY_CASH"]].to_numpy(dtype=float)
    if (
        not np.isfinite(funded).all() or (funded < -1e-12).any()
        or not np.isclose(funded.sum(), 1.0, rtol=0, atol=1e-12)
    ):
        raise ValueError("Volatility targeting requires finite, funded long-only weights.")
    weights = np.maximum(funded[:-1], 0.0)
    matrix = forecast.covariance.reindex(index=risky, columns=risky)
    covariance = _validated_covariance(matrix, forecast.signal_date)
    variance = float(weights @ covariance @ weights)
    if not np.isfinite(variance):
        raise ValueError(f"Nonfinite portfolio variance at {forecast.signal_date.date()}.")
    tolerance = 1e-12 * float(np.max(np.abs(covariance)))
    if variance < -tolerance:
        raise ValueError(f"Negative portfolio variance at {forecast.signal_date.date()}.")
    predicted = float(np.sqrt(max(variance, 0.0)))
    scale = min(1.0, target_volatility / predicted) if predicted > 0 else 1.0
    scaled = weights * scale
    row = {
        "date": forecast.execution_date,
        "arm": arm,
        "V5": scaled[0],
        "CNY_CASH": max(0.0, 1.0 - scaled.sum()),
        **dict(zip(assets, scaled[1:], strict=True)),
    }
    audit = {
        "signal_date": forecast.signal_date,
        "execution_date": forecast.execution_date,
        "arm": arm,
        "covariance_last_return_date": forecast.last_return_date,
        "target_annualized_volatility": target_volatility,
        "pre_scale_annualized_volatility": predicted,
        "volatility_scale": scale,
        "post_scale_annualized_volatility": predicted * scale,
        "pre_scale_v5_weight": weights[0],
        "pre_scale_satellite_weight": weights[1:].sum(),
        "pre_scale_cny_cash_weight": max(funded[-1], 0.0),
        "final_risky_weight": scaled.sum(),
        "final_cny_cash_weight": row["CNY_CASH"],
        **{
            f"annualized_volatility_{asset}": np.sqrt(max(covariance[i, i], 0.0))
            for i, asset in enumerate(risky)
        },
    }
    return row, audit


def build_m4_targets(
    valuation_levels: pd.DataFrame,
    decision_cny: pd.DataFrame,
    schedule: pd.DataFrame,
    m3_targets: pd.DataFrame,
    *,
    target_volatilities: tuple[float, ...] = (0.18, 0.20),
    assets: tuple[str, ...] = DEFAULT_ASSETS,
    vol_com: float = 60,
    vol_min_observations: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply no-leverage portfolio volatility targets to the M3 inverse-vol arm."""
    assets = tuple(assets)
    targets = _validate_target_volatilities(target_volatilities)
    source = source_m3_rows(m3_targets, assets=assets)
    required_schedule = schedule_for_executions(schedule, source.index)
    forecasts = build_risk_forecasts(
        valuation_levels, decision_cny, required_schedule, assets=assets,
        vol_com=vol_com, vol_min_observations=vol_min_observations,
    )
    if not source.index.isin(forecasts).all():
        raise ValueError("Every M3 target date requires a point-in-time covariance forecast.")

    target_rows, audit_rows = [], []
    for date, source_row in source.iterrows():
        forecast = forecasts[date]
        for target in targets:
            row, audit = scale_risky_target(
                source_row, forecast, target, m4_arm_name(target), assets=assets,
            )
            target_rows.append(row)
            audit_rows.append(audit)
    return pd.DataFrame.from_records(target_rows), pd.DataFrame.from_records(audit_rows)
