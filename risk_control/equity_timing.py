"""M3 V5 momentum timing and matched satellite controls."""

from __future__ import annotations

import numpy as np
import pandas as pd

from asset_allocation.satellite_signals import DEFAULT_ASSETS, _positive_levels, _session_index


M3_ARMS = (
    "M3_CASH_ONLY",
    "M3_TREND_INV_VOL",
    "M3_NORMALIZED_CASH_MATCHED",
)
SATELLITE_CONTROLS = ("TREND_INV_VOL", "NORMALIZED_CASH_MATCHED")


def _v5_momentum(valuation_levels, schedule, short_lookback_months, long_lookback_months):
    dates = _session_index(valuation_levels.index, "Valuation dates")
    levels = _positive_levels(valuation_levels, ("V5", "CNY_CASH"), "V5 and CNY cash marks")
    signals = _session_index(schedule["signal_date"], "Signal dates")
    executions = _session_index(schedule["execution_date"], "Execution dates")
    months = signals.to_period("M")
    if not months.equals(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("V5 timing requires one signal anchor per consecutive calendar month.")
    if not signals.isin(dates).all() or not executions.isin(dates).all():
        raise ValueError("Every signal and execution date needs a valuation mark.")
    if not (signals < executions).all() or not (executions[:-1] < signals[1:]).all():
        raise ValueError("Each execution must follow its signal and precede the next signal.")
    if len(signals) <= long_lookback_months:
        raise ValueError("The schedule needs a full V5 momentum warm-up.")

    marked = levels.loc[signals]
    audit = pd.DataFrame({
        "signal_date": signals,
        "execution_date": executions,
        "v5_level": marked["V5"].to_numpy(),
        "cny_cash_level": marked["CNY_CASH"].to_numpy(),
    })
    for label, lag in (("short", short_lookback_months), ("long", long_lookback_months)):
        growth = marked / marked.shift(lag)
        audit[f"{label}_lookback_date"] = audit["signal_date"].shift(lag)
        audit[f"{label}_v5_level"] = audit["v5_level"].shift(lag)
        audit[f"{label}_cny_cash_level"] = audit["cny_cash_level"].shift(lag)
        audit[f"{label}_excess_momentum"] = (growth["V5"] - growth["CNY_CASH"]).to_numpy()

    audit = audit.iloc[long_lookback_months:].set_index("execution_date")
    if not np.isfinite(audit[["short_excess_momentum", "long_excess_momentum"]]).all().all():
        raise ValueError("The archived sleeve marks produced nonfinite excess momentum.")
    short_positive = audit["short_excess_momentum"] > 0
    long_positive = audit["long_excess_momentum"] > 0
    audit["short_positive"], audit["long_positive"] = short_positive, long_positive
    audit["v5_timing_state"] = np.select(
        [short_positive & long_positive, short_positive, long_positive],
        ["both_positive", "short_positive_only", "long_positive_only"],
        default="neither_positive",
    )
    audit["v5_target_weight"] = np.select(
        [short_positive & long_positive, short_positive | long_positive],
        [0.80, 0.50],
        default=0.20,
    )
    return audit


def build_m3_targets(
    valuation_levels: pd.DataFrame,
    schedule: pd.DataFrame,
    m2_targets: pd.DataFrame,
    *,
    short_lookback_months: int = 3,
    long_lookback_months: int = 12,
    assets: tuple[str, ...] = DEFAULT_ASSETS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build M3 targets on the same marks as their M2 controls.

    V5 timing uses the archived, unscaled V5 wealth series and compounded
    CNY cash growth. The controlled strategies copy M2 satellite targets
    exactly. Any capital released by V5 timing goes to CNY cash.
    """
    if not (
        isinstance(short_lookback_months, int) and isinstance(long_lookback_months, int)
        and 0 < short_lookback_months < long_lookback_months
    ):
        raise ValueError("V5 momentum lookbacks must be positive integers, with short below long.")
    if not {"signal_date", "execution_date"}.issubset(schedule.columns):
        raise ValueError("The schedule requires signal dates and execution dates.")
    assets = tuple(assets)
    columns = ["date", "arm", "V5", "CNY_CASH", *assets]
    if (
        not assets or len(set(columns)) != len(columns) or m2_targets.columns.has_duplicates
        or not set(columns).issubset(m2_targets.columns)
    ):
        raise ValueError("M2 targets require distinct satellite and portfolio-weight columns.")

    audit = _v5_momentum(valuation_levels, schedule, short_lookback_months, long_lookback_months)
    source = m2_targets.loc[m2_targets["arm"].isin(SATELLITE_CONTROLS), columns].copy()
    source["date"] = pd.to_datetime(source["date"], errors="raise")
    if source.duplicated(["date", "arm"]).any():
        raise ValueError("M2 satellite controls require unique date/arm pairs.")
    by_arm = {
        arm: source.loc[source["arm"].eq(arm)].set_index("date").sort_index()
        for arm in SATELLITE_CONTROLS
    }
    dates = by_arm[SATELLITE_CONTROLS[0]].index
    if dates.empty or not all(frame.index.equals(dates) for frame in by_arm.values()):
        raise ValueError("Both M2 satellite controls must share all execution dates.")
    if not dates.isin(audit.index).all():
        raise ValueError("M3 momentum must have a full lookback on all M2 execution dates.")
    audit = audit.loc[dates].rename_axis("execution_date")

    satellites = [frame[list(assets)].astype(float) for frame in by_arm.values()]
    totals = [weights.sum(axis=1) for weights in satellites]
    if (
        any(not np.isfinite(weights.to_numpy()).all() or weights.lt(0).any().any()
            for weights in satellites)
        or any(total.gt(0.20 + 1e-12).any() for total in totals)
        or not np.allclose(totals[0], totals[1], rtol=0, atol=1e-12)
    ):
        raise ValueError("M2 control satellites must have equal budgets capped at 20% of NAV.")
    audit["satellite_target_weight"] = totals[0]
    audit["trend_cash_target_weight"] = (1 - audit["v5_target_weight"] - totals[0]).clip(lower=0)
    audit["cash_only_target_weight"] = 1 - audit["v5_target_weight"]

    cash_only = pd.DataFrame(0.0, index=dates, columns=list(assets))
    targets = []
    for arm, weights in zip(M3_ARMS, (cash_only, *satellites), strict=True):
        frame = weights.assign(
            arm=arm,
            V5=audit["v5_target_weight"],
            CNY_CASH=(1 - audit["v5_target_weight"] - weights.sum(axis=1)).clip(lower=0),
        )
        targets.append(frame.rename_axis("date").reset_index().loc[:, columns])
    return pd.concat(targets, ignore_index=True), audit.reset_index()
