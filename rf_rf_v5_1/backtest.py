"""Monthly sleeve allocation over synchronized daily CNY valuation levels."""

from collections.abc import Iterable

import numpy as np
import pandas as pd


def _month_end_dates(
    dates: pd.DatetimeIndex, rebalance_dates: Iterable[pd.Timestamp] | None
) -> pd.DatetimeIndex:
    if rebalance_dates is None:
        months = dates.to_period("M")
        # A successor in another month confirms the preceding observed month-end.
        return dates[:-1][months[:-1] != months[1:]]

    schedule = pd.DatetimeIndex(rebalance_dates)
    if schedule.hasnans or schedule.tz is not None or schedule.has_duplicates:
        raise ValueError("Rebalance dates must be unique, timezone-naive dates.")
    schedule = schedule[(schedule > dates[0]) & (schedule <= dates[-1])]
    missing = schedule.difference(dates)
    if len(missing):
        raise ValueError(f"Missing sleeve valuations on rebalance dates: {missing.date.tolist()}")
    if schedule.to_period("M").has_duplicates:
        raise ValueError("Only one scheduled rebalance per calendar month is supported.")
    return schedule


def _allocate(
    equity_value: float, overlay_value: float, target_overlay: float, fee_rate: float
) -> tuple[float, float, float, float, float]:
    """Return sleeve values, fee, total one-way turnover, and overlay trade fraction."""
    pre_nav = equity_value + overlay_value
    overlay_trade_before_fees = target_overlay * pre_nav - overlay_value
    if overlay_trade_before_fees >= 0:
        post_nav = (pre_nav + fee_rate * overlay_value) / (1 + fee_rate * target_overlay)
    else:
        post_nav = (pre_nav - fee_rate * overlay_value) / (1 - fee_rate * target_overlay)
    new_overlay = target_overlay * post_nav
    new_equity = post_nav - new_overlay
    overlay_trade = abs(new_overlay - overlay_value)
    fee = fee_rate * overlay_trade
    turnover = (abs(new_equity - equity_value) + overlay_trade) / (2 * pre_nav)
    return new_equity, new_overlay, fee, turnover, overlay_trade / pre_nav


def run_fixed_weight_backtest(
    levels: pd.DataFrame,
    overlay_assets: Iterable[str],
    equity_weight: float = 0.8,
    overlay_cost_bps: float = 0.0,
    *,
    rebalance_dates: Iterable[pd.Timestamp] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mark value before rebalancing, with weights taking effect the following day.

    Each comparison arm combines the existing V5 stock sleeve with a single
    overlay. The first row funds each arm from one unit of capital. Portfolio
    weights drift between scheduled valuations. Supply the known exchange
    month-ends to avoid treating a partial final month as a rebalance.

    The optional fee applies to absolute overlay trade value on buys and sells,
    including initial funding. The baseline and cash control face no overlay fee.
    V5 sleeve levels already include that sleeve's internal trading costs.
    """
    if isinstance(overlay_assets, str):
        raise TypeError("Pass overlay asset identifiers in a list or tuple.")
    assets = list(overlay_assets)
    if any(not isinstance(asset, str) or not asset or asset == "V5" for asset in assets):
        raise ValueError("Overlay asset identifiers must be nonempty names other than V5.")
    if len(assets) != len(set(assets)):
        raise ValueError("Overlay asset identifiers must be unique.")
    if not 0 < equity_weight < 1:
        raise ValueError("The V5 equity weight must be strictly between zero and one.")
    if not 0 <= overlay_cost_bps < 10_000:
        raise ValueError("Overlay cost must be nonnegative and below 10,000 basis points.")

    dates = levels.index
    if (
        not isinstance(dates, pd.DatetimeIndex)
        or len(dates) < 2
        or dates.hasnans
        or dates.tz is not None
        or not dates.equals(dates.normalize())
        or not dates.is_monotonic_increasing
        or dates.has_duplicates
    ):
        raise ValueError("Levels need at least two increasing, unique daily date labels.")
    required = ["V5", *assets]
    if levels.columns.has_duplicates or not set(required).issubset(levels.columns):
        raise ValueError(f"Levels need one column per required asset: {required}.")
    values = levels[required].to_numpy(dtype=float)
    if not (np.isfinite(values).all() and (values > 0).all()):
        raise ValueError("All sleeve levels must be finite and strictly positive.")
    with np.errstate(over="ignore", under="ignore"):
        factors = values[1:] / values[:-1]
    if not (np.isfinite(factors).all() and (factors > 0).all()):
        raise ValueError("Sleeve valuation ratios must be finite and strictly positive.")
    schedule = _month_end_dates(dates, rebalance_dates)
    monthly = dates.isin(schedule)

    daily_rows = []
    trade_rows = []
    for column, arm in enumerate(required):
        overlay_asset = arm if column else ""
        target_overlay = 1 - equity_weight if column else 0.0
        fee_rate = overlay_cost_bps / 10_000 if overlay_asset and arm != "CNY_CASH" else 0.0
        equity_value, overlay_value = 1.0, 0.0
        previous_nav, high_water_mark = 1.0, 1.0

        for i, date in enumerate(dates):
            initial = i == 0
            if not initial:
                equity_value *= factors[i - 1, 0]
                overlay_value *= factors[i - 1, column]
            pre_nav = equity_value + overlay_value
            if not np.isfinite(pre_nav) or pre_nav <= 0:
                raise ValueError(f"Invalid marked NAV in {arm} on {date.date()}.")

            cost = turnover = overlay_trade_fraction = 0.0
            rebalanced = bool(column and not initial and monthly[i])
            if column and (initial or rebalanced):
                pre_overlay_weight = overlay_value / pre_nav
                equity_value, overlay_value, cost, turnover, overlay_trade_fraction = _allocate(
                    equity_value, overlay_value, target_overlay, fee_rate,
                )
                post_nav = equity_value + overlay_value
                trade_rows.append({
                    "date": date,
                    "arm": arm,
                    "overlay_asset": overlay_asset,
                    "phase": "initial_allocation" if initial else "monthly_rebalance",
                    "pre_nav": pre_nav,
                    "post_nav": post_nav,
                    "pre_equity_weight": 1 - pre_overlay_weight,
                    "pre_overlay_weight": pre_overlay_weight,
                    "post_equity_weight": equity_value / post_nav,
                    "post_overlay_weight": overlay_value / post_nav,
                    "one_way_turnover": turnover,
                    "overlay_trade_fraction": overlay_trade_fraction,
                    "overlay_cost": cost,
                })

            nav = equity_value + overlay_value
            high_water_mark = max(high_water_mark, nav)
            daily_rows.append({
                "date": date,
                "arm": arm,
                "overlay_asset": overlay_asset,
                "nav": nav,
                "daily_return": nav / previous_nav - 1,
                "drawdown": nav / high_water_mark - 1,
                "equity_weight": equity_value / nav,
                "overlay_weight": overlay_value / nav,
                "is_initial": initial,
                "rebalanced": rebalanced,
                "one_way_turnover": turnover,
                "overlay_trade_fraction": overlay_trade_fraction,
                "overlay_cost": cost,
            })
            previous_nav = nav

    trade_columns = [
        "date", "arm", "overlay_asset", "phase", "pre_nav", "post_nav",
        "pre_equity_weight", "pre_overlay_weight", "post_equity_weight",
        "post_overlay_weight", "one_way_turnover", "overlay_trade_fraction", "overlay_cost",
    ]
    return pd.DataFrame(daily_rows), pd.DataFrame(trade_rows, columns=trade_columns)
