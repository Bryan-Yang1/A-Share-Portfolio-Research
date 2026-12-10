"""Matched-sample performance and drawdown diagnostics for V5.1."""
from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.diagnostics import performance_stats
from evaluation.drawdown.diagnostics import drawdown_episodes


ANNUAL_SESSIONS = 252
CONTROLS = {"V5": "v5", "CNY_CASH": "cny_cash"}
DEFAULT_STRESS_WINDOWS = {
    "2015 China equity drawdown": ("2015-06-12", "2015-09-15"),
    "2020 global equity shock": ("2020-02-19", "2020-03-23"),
    "2022 calendar year": ("2021-12-31", "2022-12-31"),
    "Early 2024 V5 drawdown": ("2024-01-04", "2024-02-07"),
}


def _aligned_arms(daily):
    required = {"date", "arm", "nav", "daily_return", "drawdown"}
    if not required.issubset(daily.columns):
        raise ValueError(f"Missing daily columns: {sorted(required - set(daily.columns))}")

    frame = daily.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    if frame[["date", "arm"]].isna().any().any() or frame.duplicated(["date", "arm"]).any():
        raise ValueError("Daily evaluation requires unique, nonmissing arm and date keys.")
    amounts = ["nav", "daily_return", "drawdown"]
    frame[amounts] = frame[amounts].apply(pd.to_numeric)
    if not np.isfinite(frame[amounts]).all().all() or frame["nav"].le(0).any():
        raise ValueError("Daily evaluation requires finite returns and drawdowns and positive NAV.")

    arms = {
        arm: group.set_index("date").sort_index()
        for arm, group in frame.groupby("arm", sort=False)
    }
    if not CONTROLS.keys() <= arms.keys():
        raise ValueError("Evaluation requires both V5 and CNY_CASH control arms.")
    dates = arms["V5"].index
    if len(dates) < 2 or any(not group.index.equals(dates) for group in arms.values()):
        raise ValueError("Every arm must share the same valuation dates and initial observation.")

    for arm, group in arms.items():
        nav = group["nav"]
        prior_nav = nav.shift(fill_value=1.0)
        if not np.allclose(nav / prior_nav - 1, group["daily_return"], rtol=1e-9, atol=1e-12):
            raise ValueError(f"{arm} daily returns do not reconcile to NAV and starting capital of 1.")
        expected_drawdown = nav / nav.cummax().clip(lower=1.0) - 1
        if not np.allclose(expected_drawdown, group["drawdown"], rtol=1e-9, atol=1e-12):
            raise ValueError(f"{arm} drawdown does not reconcile to its high-water mark.")
    return arms


def _period_returns(group, frequency, column):
    returns = group["daily_return"].iloc[1:].copy()
    # Initial investment fees affect compounded wealth without adding an elapsed session.
    returns.iloc[0] = (1 + group["daily_return"].iloc[0]) * (1 + returns.iloc[0]) - 1
    periods = returns.index.to_period(frequency)
    result = (1 + returns).groupby(periods).agg(["prod", "size"]).rename(
        columns={"prod": "return", "size": "observations"},
    )
    result["return"] -= 1
    dates = returns.index.to_series().groupby(periods).agg(["min", "max"])
    result["first_return_date"] = dates["min"]
    result["last_return_date"] = dates["max"]
    result.index = result.index.astype(str).rename(column)
    return result.reset_index().assign(arm=group["arm"].iloc[0])


def _arm_episodes(group):
    nav = group["nav"]
    if nav.iloc[0] >= 1:
        return drawdown_episodes(nav)

    # The pre-fee high and post-fee mark belong to the same funding date.
    origin = nav.index[0]
    pre_fee = origin - pd.Timedelta(nanoseconds=1)
    seeded = pd.concat([pd.Series([1.0], index=[pre_fee]), nav])
    episodes = drawdown_episodes(seeded)
    opening = episodes["peak_date"].eq(pre_fee)
    episodes.loc[opening, "peak_date"] = origin
    episodes.loc[opening, "peak_to_trough_sessions"] -= 1
    episodes.loc[opening, "underwater_sessions"] -= 1
    return episodes


def _summary_row(arm, group, episodes, monthly, rebalances):
    r = group["daily_return"].iloc[1:]
    stats = performance_stats(r, annualization=ANNUAL_SESSIONS)
    deepest = episodes.iloc[0] if len(episodes) else {}
    worst_month = monthly.loc[monthly["return"].idxmin()]
    summary = {
        "arm": arm,
        "start_date": group.index[0],
        "end_date": group.index[-1],
        "observations": len(r),
        "ending_nav": group["nav"].iloc[-1],
        "total_return": group["nav"].iloc[-1] - 1,
        "cagr": group["nav"].iloc[-1] ** (ANNUAL_SESSIONS / len(r)) - 1,
        "annualized_volatility": stats["volatility"],
        "sharpe": stats["sharpe"],
        "max_drawdown": group["drawdown"].min(),
        "worst_month": worst_month["return"],
        "worst_month_period": worst_month["month"],
        "deepest_drawdown_peak": deepest.get("peak_date", pd.NaT),
        "deepest_drawdown_trough": deepest.get("trough_date", pd.NaT),
        "deepest_drawdown_recovered": deepest.get("recovered", None),
        "deepest_drawdown_recovery": deepest.get("recovery_date", pd.NaT),
        "deepest_drawdown_underwater_days": deepest.get("underwater_days", 0),
        "longest_underwater_days": episodes["underwater_days"].max() if len(episodes) else 0,
        "sessions_below_high": int(group["drawdown"].lt(0).sum()),
    }
    if "overlay_cost" in rebalances:
        summary["overlay_cost_in_initial_nav_units"] = rebalances.loc[
            rebalances["arm"].eq(arm), "overlay_cost"
        ].sum()
    if "one_way_turnover" in group:
        summary["annualized_one_way_turnover"] = group["one_way_turnover"].iloc[1:].mean() * ANNUAL_SESSIONS
    return summary


def _stress_results(arms, windows):
    dates = arms["V5"].index
    records = []
    for window, (start, end) in windows.items():
        start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        if pd.isna(start) or pd.isna(end) or start >= end:
            raise ValueError(f"Stress window {window!r} needs an ordered start and end date.")
        left, right = dates.searchsorted([start, end], side="right") - 1
        available = left >= 0 and right > left
        for arm, group in arms.items():
            nav = group["nav"].iloc[left:right + 1] if available else group["nav"].iloc[:0]
            records.append({
                "window": window, "arm": arm,
                "requested_start": start, "requested_end": end,
                "start_close": nav.index[0] if available else pd.NaT,
                "end_close": nav.index[-1] if available else pd.NaT,
                "observations": len(nav) - 1 if available else 0,
                "status": ("partial" if end > dates[-1] else "complete") if available else "unavailable",
                "return": nav.iloc[-1] / nav.iloc[0] - 1 if available else np.nan,
                "window_max_drawdown": (nav / nav.cummax() - 1).min() if available else np.nan,
            })
    return pd.DataFrame.from_records(records)


def evaluate(daily, rebalances, stress_windows=None):
    """Summarize net NAV on common dates, with time measured in 252-session years.

    Stress windows compare end NAV with the start close. When a requested date is
    a holiday or weekend, its latest available common close is used.
    """
    arms = _aligned_arms(daily)
    summaries, episodes, months, years = [], [], [], []
    for arm, group in arms.items():
        arm_episodes = _arm_episodes(group)
        arm_months = _period_returns(group, "M", "month")
        summaries.append(_summary_row(arm, group, arm_episodes, arm_months, rebalances))
        episodes.append(arm_episodes.assign(arm=arm))
        months.append(arm_months)
        years.append(_period_returns(group, "Y", "year"))

    summary = pd.DataFrame.from_records(summaries)
    stress = _stress_results(arms, DEFAULT_STRESS_WINDOWS if stress_windows is None else stress_windows)
    summary_metrics = ["cagr", "annualized_volatility", "max_drawdown", "sharpe", "worst_month"]
    for arm, control in CONTROLS.items():
        base = summary.loc[summary["arm"].eq(arm), summary_metrics].iloc[0]
        summary = summary.join(summary[summary_metrics].subtract(base).rename(
            columns=lambda metric: f"delta_{metric}_vs_{control}",
        ))
        if not stress.empty:
            references = stress.loc[stress["arm"].eq(arm)].set_index("window")
            for metric in ("return", "window_max_drawdown"):
                stress[f"delta_{metric}_vs_{control}"] = stress[metric] - stress["window"].map(references[metric])

    return {
        "summary": summary,
        "stress_windows": stress,
        "drawdown_episodes": pd.concat(episodes, ignore_index=True),
        "monthly_returns": pd.concat(months, ignore_index=True),
        "annual_returns": pd.concat(years, ignore_index=True),
    }
