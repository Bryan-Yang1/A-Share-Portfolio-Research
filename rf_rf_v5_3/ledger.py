"""Self-financing allocation across marked CNY sleeves."""

from __future__ import annotations

import numpy as np
import pandas as pd


V5 = "V5"
CASH = "CNY_CASH"


def _validate_levels(levels: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    dates = levels.index
    if (
        not isinstance(dates, pd.DatetimeIndex)
        or len(dates) < 2
        or dates.hasnans
        or dates.tz is not None
        or not dates.equals(dates.normalize())
        or dates.has_duplicates
        or not dates.is_monotonic_increasing
    ):
        raise ValueError("Levels need at least two ordered, unique daily date labels.")
    sleeves = levels.columns.tolist()
    if (
        levels.columns.has_duplicates
        or any(not isinstance(name, str) or not name.strip() for name in sleeves)
        or not {V5, CASH}.issubset(sleeves)
        or {"date", "arm"}.intersection(sleeves)
    ):
        raise ValueError("Use unique sleeve names with V5 and CNY_CASH and no date or arm columns.")
    values = levels.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Sleeve levels must be finite and strictly positive.")
    with np.errstate(over="ignore", under="ignore"):
        factors = values[1:] / values[:-1]
    if not np.isfinite(factors).all() or (factors <= 0).any():
        raise ValueError("Sleeve valuation ratios must be finite and strictly positive.")
    return sleeves, factors


def _validate_targets(
    targets: pd.DataFrame, sleeves: list[str], dates: pd.DatetimeIndex
) -> dict[str, dict[pd.Timestamp, np.ndarray]]:
    required = ["date", "arm", *sleeves]
    if targets.empty or targets.columns.has_duplicates or not set(required).issubset(targets.columns):
        raise ValueError("Targets need one date, arm and weight for every sleeve.")
    schedule = targets.loc[:, required].copy()
    target_dates = pd.DatetimeIndex(pd.to_datetime(schedule["date"], errors="raise"))
    if target_dates.hasnans or target_dates.tz is not None or not target_dates.equals(target_dates.normalize()):
        raise ValueError("Targets must use timezone-naive valuation dates.")
    schedule["date"] = target_dates
    if schedule.duplicated(["date", "arm"]).any():
        raise ValueError("Targets must contain only one row per arm and valuation date.")
    if any(not isinstance(arm, str) or not arm.strip() for arm in schedule["arm"]):
        raise ValueError("Each target needs a nonempty arm identifier.")
    if not target_dates.isin(dates).all():
        raise ValueError("Every target date must have a matching sleeve valuation.")

    schedules = {}
    for arm, group in schedule.groupby("arm", sort=False):
        weights = group[sleeves].to_numpy(dtype=float)
        totals = weights.sum(axis=1)
        if (
            not np.isfinite(weights).all()
            or (weights < 0).any()
            or not np.allclose(totals, 1.0, rtol=0, atol=1e-10)
        ):
            raise ValueError(f"Targets for {arm} must be finite, nonnegative and sum to one.")
        arm_schedule = dict(zip(group["date"], weights / totals[:, None], strict=True))
        if dates[0] not in arm_schedule:
            raise ValueError(f"Targets for {arm} must include its initial funding on {dates[0].date()}.")
        schedules[arm] = arm_schedule
    return schedules


def _allocate(
    marked: np.ndarray, target: np.ndarray, pre_nav: float, fee_rates: np.ndarray,
) -> np.ndarray:
    """Allocate target weights from capital net of sleeve trading fees."""
    before_fees = target * pre_nav
    charged = fee_rates > 0
    if np.array_equal(before_fees[charged], marked[charged]):
        return before_fees

    # Work in units of pre-fee NAV. Post-fee capital x solves
    # x + sum(rate_i * abs(target_i * x - current_i)) = 1. The left
    # side is strictly increasing because each sleeve's fee rate is below one.
    current_charged = marked[charged] / pre_nav
    target_charged = target[charged]
    rates = fee_rates[charged]
    lower, upper = 0.0, 1.0
    for _ in range(54):
        middle = (lower + upper) / 2
        cost = np.dot(rates, np.abs(target_charged * middle - current_charged))
        if middle + cost > 1.0:
            upper = middle
        else:
            lower = middle

    return target * (pre_nav * ((lower + upper) / 2))


def run_allocation_backtest(
    levels: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    overlay_cost_bps: float = 0.0,
    v5_resize_cost_bps: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Value positions at each mark before applying any target on that date.

    Levels are positive CNY wealth or total-return levels indexed by Shanghai
    session. Targets contain date, arm and one weight column per sleeve. All
    arms start with one unit of CNY cash and require a first-date target.
    Weights drift until the next target. Foreign positions incur the optional
    fee on both purchases and sales, including initial purchases. The optional
    V5 fee applies to changes in the stock sleeve at subsequent target marks.
    V5 levels already include the stock sleeve's internal trading costs.

    Daily rows contain close weights and net NAV. The rebalance ledger records
    signed changes by sleeve and fees in units of initial CNY capital.
    """
    if not 0 <= overlay_cost_bps < 10_000:
        raise ValueError("Overlay cost must be nonnegative and below 10,000 basis points.")
    if not 0 <= v5_resize_cost_bps < 10_000:
        raise ValueError("V5 resize cost must be nonnegative and below 10,000 basis points.")
    sleeves, factors = _validate_levels(levels)
    dates = levels.index
    schedules = _validate_targets(targets, sleeves, dates)

    equity_index = sleeves.index(V5)
    cash_index = sleeves.index(CASH)
    foreign = np.array([asset not in {V5, CASH} for asset in sleeves], dtype=bool)
    initial_rates = foreign * (overlay_cost_bps / 10_000)
    rebalance_rates = initial_rates.copy()
    rebalance_rates[equity_index] = v5_resize_cost_bps / 10_000
    daily_rows, trade_rows = [], []
    for arm, schedule in schedules.items():
        holdings = np.zeros(len(sleeves))
        holdings[cash_index] = 1.0
        previous_nav = high_water = 1.0
        for index, date in enumerate(dates):
            initial = index == 0
            if not initial:
                holdings *= factors[index - 1]
            pre_nav = float(holdings.sum())
            if not np.isfinite(pre_nav) or pre_nav <= 0:
                raise ValueError(f"Invalid marked NAV in {arm} on {date.date()}.")

            target = schedule.get(date)
            overlay_cost = v5_resize_cost = turnover = overlay_trade_fraction = 0.0
            if target is not None:
                marked = holdings
                fee_rates = initial_rates if initial else rebalance_rates
                holdings = _allocate(marked, target, pre_nav, fee_rates)
                trades = holdings - marked
                overlay_cost = float(initial_rates[foreign] @ np.abs(trades[foreign]))
                v5_resize_cost = float(fee_rates[equity_index] * abs(trades[equity_index]))
                turnover = float(np.abs(trades).sum() / (2 * pre_nav))
                overlay_trade_fraction = float(np.abs(trades[foreign]).sum() / pre_nav)
                post_nav = float(holdings.sum())
                before = marked / pre_nav
                after = holdings / post_nav
                trade_rows.append({
                    "date": date,
                    "arm": arm,
                    "phase": "initial_allocation" if initial else "rebalance",
                    "pre_nav": pre_nav,
                    "post_nav": post_nav,
                    "overlay_cost": overlay_cost,
                    "v5_resize_cost": v5_resize_cost,
                    "allocation_cost": overlay_cost + v5_resize_cost,
                    "one_way_turnover": turnover,
                    "overlay_trade_fraction": overlay_trade_fraction,
                    **dict(zip((f"pre_weight_{asset}" for asset in sleeves), before, strict=True)),
                    **dict(zip((f"post_weight_{asset}" for asset in sleeves), after, strict=True)),
                    **dict(zip((f"trade_{asset}" for asset in sleeves), trades, strict=True)),
                })

            nav = float(holdings.sum())
            high_water = max(high_water, nav)
            weights = holdings / nav
            daily_rows.append({
                "date": date,
                "arm": arm,
                "nav": nav,
                "daily_return": nav / previous_nav - 1,
                "drawdown": nav / high_water - 1,
                "equity_weight": weights[equity_index],
                "cash_weight": weights[cash_index],
                "overlay_weight": weights[foreign].sum(),
                "is_initial": initial,
                "rebalanced": not initial and target is not None,
                "overlay_cost": overlay_cost,
                "v5_resize_cost": v5_resize_cost,
                "allocation_cost": overlay_cost + v5_resize_cost,
                "one_way_turnover": turnover,
                "overlay_trade_fraction": overlay_trade_fraction,
                **dict(zip((f"weight_{asset}" for asset in sleeves), weights, strict=True)),
            })
            previous_nav = nav
    return pd.DataFrame(daily_rows), pd.DataFrame(trade_rows)
