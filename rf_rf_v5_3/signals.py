"""Month-end momentum eligibility and fully funded V5.3 target weights."""

from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_ASSETS = ("IVV", "BIL", "IEF", "GLD", "AQMIX")
M2_ARMS = (
    "V5", "CNY_CASH", "FIXED_BASKET", "TREND_SLOTS", "SLOTS_CASH_MATCHED",
    "TREND_EQUAL", "TREND_INV_VOL", "NORMALIZED_CASH_MATCHED",
)


def _session_index(values, name):
    dates = pd.DatetimeIndex(values)
    if (
        dates.empty or dates.hasnans or dates.tz is not None
        or not dates.equals(dates.normalize()) or dates.has_duplicates
        or not dates.is_monotonic_increasing
    ):
        raise ValueError(f"{name} must contain increasing, unique, timezone-naive session dates.")
    return dates


def _positive_levels(frame, columns, name):
    if frame.columns.has_duplicates or not set(columns).issubset(frame.columns):
        raise ValueError(f"{name} needs one level column per input: {columns}.")
    values = frame.loc[:, list(columns)].astype(float)
    if not (np.isfinite(values.to_numpy()).all() and (values > 0).all().all()):
        raise ValueError(f"{name} must contain positive, finite levels on every supplied session.")
    return values


def _capped_inverse_vol(volatility, eligible, budget, cap):
    weights = np.zeros(len(volatility))
    active = np.flatnonzero(eligible)
    if not len(active):
        return weights

    # Reallocate only to qualifying names that still have capacity.
    remaining_budget = budget
    while len(active):
        active_volatility = volatility[active]
        inverse_vol = active_volatility.min() / active_volatility
        proposed = remaining_budget * inverse_vol / inverse_vol.sum()
        capped = proposed > cap
        if not capped.any():
            weights[active] = proposed
            break
        weights[active[capped]] = cap
        remaining_budget = max(0.0, remaining_budget - cap * capped.sum())
        active = active[~capped]
    if not np.isclose(weights.sum(), budget) or (weights > cap + 1e-12).any():
        raise RuntimeError("Capped inverse-volatility weights do not reconcile to their budget.")
    return weights


def build_m2_targets(
    decision_usd: pd.DataFrame,
    decision_cny: pd.DataFrame,
    schedule: pd.DataFrame,
    *,
    assets: tuple[str, ...] = DEFAULT_ASSETS,
    signal_currency: str = "CNY",
    equity_weight: float = 0.80,
    max_satellite_asset_fraction: float = 0.50,
    lookback_months: int = 12,
    vol_com: float = 60,
    vol_min_observations: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return targets and signal diagnostics from point-in-time decision marks.

    Each schedule row supplies a Shanghai month-end `signal_date` and a strictly
    later `execution_date`. Include the lookback months as schedule anchors.
    CNY momentum subtracts compounded CNY cash growth from asset growth.
    Provide a CNY_CASH decision level for interest-bearing cash, or omit it for
    constant cash. USD sensitivity uses a zero USD hurdle and the same CNY risk
    estimates. Lagged volatility uses daily observations through the prior
    Shanghai session and annualizes the EWMA variance on 252 sessions.
    """
    assets = tuple(assets)
    if not assets or len(assets) != len(set(assets)) or {"V5", "CNY_CASH"} & set(assets):
        raise ValueError("The satellite universe must contain distinct asset identifiers.")
    if signal_currency not in {"CNY", "USD"}:
        raise ValueError("signal_currency must be CNY or USD.")
    if not 0 < equity_weight < 1 or not 1 / len(assets) <= max_satellite_asset_fraction <= 1:
        raise ValueError("The asset cap must allow the satellite's fixed equal-weight benchmark.")
    if lookback_months < 1 or vol_com <= 0 or vol_min_observations < 2:
        raise ValueError("Require positive lookback and EWMA center of mass and at least two observations.")

    decision_dates = _session_index(decision_usd.index, "USD decision dates")
    _session_index(decision_cny.index, "CNY decision dates")
    if not decision_dates.equals(decision_cny.index):
        raise ValueError("USD and CNY decision levels must share the same daily sessions.")
    usd = _positive_levels(decision_usd, assets, "USD decision marks")
    cny_columns = [*assets, "CNY_CASH"] if "CNY_CASH" in decision_cny else list(assets)
    cny = _positive_levels(decision_cny, cny_columns, "CNY decision marks")
    if "CNY_CASH" not in cny:
        cny["CNY_CASH"] = 1.0

    if not {"signal_date", "execution_date"} <= set(schedule.columns):
        raise ValueError("The schedule must include signal_date and execution_date.")
    signal_dates = _session_index(schedule["signal_date"], "Signal dates")
    execution_dates = _session_index(schedule["execution_date"], "Execution dates")
    months = signal_dates.to_period("M")
    if not months.equals(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("The signal schedule must include one anchor per consecutive calendar month.")
    if not signal_dates.isin(decision_dates).all() or not execution_dates.isin(decision_dates).all():
        raise ValueError("Signal and execution dates must be present in the decision calendar.")
    if not (signal_dates < execution_dates).all() or not (execution_dates[:-1] < signal_dates[1:]).all():
        raise ValueError("Each execution must follow its own signal and precede the next signal.")
    if len(signal_dates) <= lookback_months:
        raise ValueError("The schedule does not have a full momentum lookback before an executable signal.")

    monthly_usd = usd.loc[signal_dates]
    monthly_cny = cny.loc[signal_dates]
    usd_growth = monthly_usd / monthly_usd.shift(lookback_months)
    cny_growth = monthly_cny / monthly_cny.shift(lookback_months)
    cny_excess = cny_growth[list(assets)].sub(cny_growth["CNY_CASH"], axis=0)
    usd_momentum = usd_growth - 1
    cny_returns = cny.loc[:, list(assets)].pct_change(fill_method=None)
    volatility = np.sqrt(252 * cny_returns.shift(1).ewm(
        com=vol_com, min_periods=vol_min_observations,
    ).var(bias=True))

    satellite_weight = 1 - equity_weight
    slot = satellite_weight / len(assets)
    cap = satellite_weight * max_satellite_asset_fraction
    zero = np.zeros(len(assets))
    fixed = np.full(len(assets), slot)
    target_rows = []
    audit_rows = []
    for position in range(lookback_months, len(signal_dates)):
        signal_date = signal_dates[position]
        execution_date = execution_dates[position]
        vol = volatility.loc[signal_date].to_numpy()
        cny_score = cny_excess.loc[signal_date].to_numpy()
        usd_score = usd_momentum.loc[signal_date].to_numpy()
        score = cny_score if signal_currency == "CNY" else usd_score
        if not np.isfinite(np.concatenate([score, vol])).all():
            raise ValueError(f"Insufficient or invalid signal history at {signal_date.date()}.")
        eligible = score > 0
        if (vol[eligible] <= 0).any():
            raise ValueError(f"An eligible asset has zero forecast volatility at {signal_date.date()}.")

        count = int(eligible.sum())
        slot_budget = slot * count
        normalized_budget = min(satellite_weight, cap * count)
        equal_weight = normalized_budget / count if count else 0.0
        inv_vol = _capped_inverse_vol(vol, eligible, normalized_budget, cap)
        arms = {
            "V5": (1.0, zero),
            "CNY_CASH": (equity_weight, zero),
            "FIXED_BASKET": (equity_weight, fixed),
            "TREND_SLOTS": (equity_weight, slot * eligible),
            "SLOTS_CASH_MATCHED": (equity_weight, np.full(len(assets), slot_budget / len(assets))),
            "TREND_EQUAL": (equity_weight, equal_weight * eligible),
            "TREND_INV_VOL": (equity_weight, inv_vol),
            "NORMALIZED_CASH_MATCHED": (
                equity_weight, np.full(len(assets), normalized_budget / len(assets)),
            ),
        }
        for arm, (v5, satellite) in arms.items():
            target_rows.append({
                "date": execution_date,
                "arm": arm,
                "V5": v5,
                "CNY_CASH": max(0.0, 1 - v5 - satellite.sum()),
                **dict(zip(assets, satellite, strict=True)),
            })

        matching_date = signal_dates[position - lookback_months]
        vol_last_date = decision_dates[decision_dates.get_loc(signal_date) - 1]
        for j, asset in enumerate(assets):
            audit_rows.append({
                "signal_date": signal_date,
                "execution_date": execution_date,
                "lookback_date": matching_date,
                "volatility_last_return_date": vol_last_date,
                "asset": asset,
                "signal_currency": signal_currency,
                "usd_momentum": usd_score[j],
                "cny_momentum": cny_score[j],
                "cny_asset_growth": cny_growth.loc[signal_date, asset],
                "cny_cash_growth": cny_growth.loc[signal_date, "CNY_CASH"],
                "annualized_cny_volatility": vol[j],
                "eligible": bool(eligible[j]),
                "eligible_count": count,
                "slots_risky_weight": slot_budget,
                "normalized_risky_weight": normalized_budget,
                "trend_slots_weight": slot * eligible[j],
                "trend_equal_weight": equal_weight * eligible[j],
                "trend_inverse_vol_weight": inv_vol[j],
            })

    return pd.DataFrame.from_records(target_rows), pd.DataFrame.from_records(audit_rows)
