"""Drawdown reconstruction, portfolio risk and breadth comparisons."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from portfolio_execution.equity_simulator.core.cache import atomic_json

from .attribution import date_effective_industry


ANNUAL_SESSIONS = 252
RF_BASE = "RF_BASE"
FIXED_ARMS = ("TOP_10", "TOP_20", "TOP_30", "TOP_50", "TOP_100")
EPISODE_COLUMNS = [
    "peak_date", "trough_date", "recovery_date", "observed_end_date",
    "peak_nav", "trough_nav", "depth", "recovered",
    "peak_to_trough_sessions", "trough_to_recovery_sessions", "underwater_sessions",
    "peak_to_trough_days", "trough_to_recovery_days", "underwater_days",
]


def _wealth_series(daily):
    return daily.set_index("trade_date").sort_index()["nav"].astype(float)


def _seeded_nav(daily, calendar):
    nav = _wealth_series(daily)
    first = pd.Timestamp(nav.index[0])
    calendar = pd.DatetimeIndex(calendar, name=nav.index.name)
    location = calendar.get_indexer([first])[0]
    if location < 1:
        raise ValueError("The execution calendar must include a session before the first NAV observation")
    starting_nav = float(daily.sort_values("trade_date")["nav_start"].iloc[0])
    return pd.concat([pd.Series([starting_nav], index=calendar[location - 1:location]), nav]).rename("nav")


def drawdown_episodes(nav):
    """Find disjoint high-water episodes, keeping the latest peak when NAV ties."""
    if nav.empty or not nav.index.is_monotonic_increasing or nav.index.has_duplicates:
        raise ValueError("NAV must contain unique, ordered session dates")
    if not np.isfinite(nav).all() or (nav <= 0).any():
        raise ValueError("Drawdown reconstruction requires finite positive NAV")
    dates, values = nav.index, nav.to_numpy()
    peak = trough = 0
    records = []

    def record(end, recovered):
        records.append({
            "peak_date": dates[peak], "trough_date": dates[trough],
            "recovery_date": dates[end] if recovered else pd.NaT,
            "observed_end_date": dates[end],
            "peak_nav": values[peak], "trough_nav": values[trough],
            "depth": values[trough] / values[peak] - 1, "recovered": recovered,
            "peak_to_trough_sessions": trough - peak,
            "trough_to_recovery_sessions": end - trough if recovered else np.nan,
            "underwater_sessions": end - peak - int(recovered),
            "peak_to_trough_days": (dates[trough] - dates[peak]).days,
            "trough_to_recovery_days": (dates[end] - dates[trough]).days if recovered else np.nan,
            "underwater_days": (dates[end] - dates[peak]).days,
        })

    for i in range(1, len(values)):
        if values[i] >= values[peak]:
            if trough != peak:
                record(i, True)
            peak = trough = i
        elif values[i] < values[trough]:
            trough = i
    if trough != peak:
        record(len(values) - 1, False)
    return (pd.DataFrame.from_records(records, columns=EPISODE_COLUMNS)
            .sort_values(["depth", "peak_date"]).reset_index(drop=True))


def _month_returns(values):
    return (1 + values).groupby(values.index.to_period("M")).prod(min_count=1) - 1


def run_reconstruction(inputs, cfg, run_dir):
    folder = Path(run_dir) / "reconstruction"
    folder.mkdir(parents=True, exist_ok=True)
    settings = cfg["drawdown"]
    saved = inputs["saved_daily"]
    net = saved.set_index("trade_date")["net_return"].sort_index()
    nav = _seeded_nav(saved, inputs["data"]["calendar"])
    rebuilt = nav.iloc[0] * (1 + net).cumprod()
    if not np.allclose(rebuilt, nav.iloc[1:], rtol=1e-10, atol=0.001):
        raise AssertionError("Compounded RF_BASE daily returns do not reproduce the original NAV")
    underwater = (nav / nav.cummax() - 1).rename("drawdown")
    curves = pd.concat([nav, rebuilt.rename("nav_from_returns"), underwater], axis=1)
    all_episodes = drawdown_episodes(nav)
    all_episodes.insert(0, "episode_id", [f"DD_{i:02d}" for i in range(1, len(all_episodes) + 1)])
    in_focus_year = all_episodes["peak_date"].dt.year.eq(settings["focus_year"])
    if not in_focus_year.any():
        raise ValueError(f"No RF_BASE drawdown starts in focus year {settings['focus_year']}")
    focus_id = all_episodes.loc[in_focus_year, "episode_id"].iloc[0]
    all_episodes["is_focus"] = all_episodes["episode_id"].eq(focus_id)
    months = _month_returns(net).rename("net_return")
    all_episodes["worst_observed_month_return"] = [
        _month_returns(net.loc[(net.index > row.peak_date) & (net.index <= row.observed_end_date)]).min()
        for row in all_episodes.itertuples()
    ]
    top = all_episodes.head(5)
    studied = all_episodes.loc[all_episodes["episode_id"].isin(top["episode_id"]) | all_episodes["is_focus"]]
    window_rows = []

    def add(row, phase, start, end, kind="primary"):
        dates = net.index[(net.index >= start) & (net.index <= end)]
        if len(dates):
            window_rows.append({"episode_id": row.episode_id, "phase": phase, "start_date": dates[0],
                                "end_date": dates[-1], "is_focus": row.is_focus, "window_kind": kind})

    for row in studied.itertuples(index=False):
        add(row, "pre_crash", row.peak_date - pd.DateOffset(months=settings["pre_crash_months"]), row.peak_date)
        add(row, "drawdown", row.peak_date + pd.Timedelta(days=1), row.trough_date)
        add(row, "recovery" if row.recovered else "after_trough_unrecovered",
            row.trough_date + pd.Timedelta(days=1), row.observed_end_date)
        if row.is_focus:
            focus_year_end = pd.Timestamp(year=settings["focus_year"], month=12, day=31)
            first_leg = nav.loc[(nav.index > row.peak_date) & (nav.index <= min(focus_year_end, row.trough_date))]
            if not first_leg.empty:
                local_trough = first_leg.idxmin()
                add(row, f"{settings['focus_year']}_peak_to_local_trough", row.peak_date + pd.Timedelta(days=1),
                    local_trough, "supplemental")
                add(row, "local_trough_to_full_trough", local_trough + pd.Timedelta(days=1),
                    row.trough_date, "supplemental")

    windows = pd.DataFrame(window_rows)
    curves.rename_axis("trade_date").to_csv(folder / "daily_nav_drawdown.csv")
    months.rename_axis("month").to_csv(folder / "monthly_returns.csv")
    all_episodes.to_csv(folder / "drawdown_episodes.csv", index=False)
    top.to_csv(folder / "five_largest_drawdowns.csv", index=False)
    windows.to_csv(folder / "event_windows.csv", index=False)
    figure = folder / "01_nav_and_underwater.png"
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 7), layout="constrained")
    (nav / nav.iloc[0]).plot(ax=axes[0], color="#184e77", title="RF_BASE daily NAV, initial capital = 1")
    axes[1].fill_between(underwater.index, underwater, 0, color="#a33d3d", alpha=0.7)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_title("Drawdown from prior portfolio high")
    focus = all_episodes.loc[all_episodes["is_focus"]].iloc[0]
    for ax in axes:
        for key in ("peak_date", "trough_date", "recovery_date"):
            if pd.notna(focus[key]):
                ax.axvline(focus[key], color="0.35", linestyle="--", linewidth=0.8)
        ax.grid(alpha=0.18)
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    return {"daily": curves, "top": top, "focus": focus, "windows": windows,
            "monthly": months, "figure": figure}


def _correlation_history(data, as_of, code_axis, holding_codes):
    """Mean pairwise correlation of observed consecutive close returns."""
    window, minimum = 60, 30
    end = data["calendar"].get_loc(as_of)
    if end < window or len(holding_codes) < 2:
        return np.nan, 0, np.nan
    positions = code_axis.get_indexer(holding_codes)
    if (positions < 0).any():
        raise ValueError("Funded holdings are missing from the frozen stock price axis")
    prices = np.asarray(data["market"]["close_hfq_exact"][end-window:end+1, positions])
    prices = np.where(prices > 0, prices, np.nan)
    returns = prices[1:] / prices[:-1] - 1
    correlations = pd.DataFrame(returns).corr(min_periods=minimum).to_numpy()
    pairwise = correlations[np.triu_indices(len(holding_codes), k=1)]
    valid = np.isfinite(pairwise)
    return (float(pairwise[valid].mean()) if valid.any() else np.nan,
            int(valid.sum()), float(valid.mean()))


def _rolling_beta(portfolio_return, market_return, sessions, downside=False):
    usable = market_return.lt(0) if downside else market_return.notna()
    x, y = market_return.where(usable), portfolio_return.where(usable)
    min_days = sessions // 4 if downside else sessions
    window = x.rolling(sessions, min_periods=min_days)
    return window.cov(y) / window.var().replace(0, np.nan)


def _numeric_rolling_risk(net, market):
    result = pd.DataFrame(index=net.index)
    for sessions in (60, 120):
        result[f"beta_{sessions}"] = _rolling_beta(net, market, sessions)
        result[f"downside_beta_{sessions}"] = _rolling_beta(net, market, sessions, downside=True)
        result[f"volatility_{sessions}"] = net.rolling(sessions).std() * np.sqrt(ANNUAL_SESSIONS)
    return result


def run_risk(inputs, cfg, run_dir, windows, benchmark):
    folder = Path(run_dir) / "risk"
    folder.mkdir(parents=True, exist_ok=True)
    saved = inputs["saved_daily"].set_index("trade_date").sort_index()
    calendar = saved.index
    market_return = benchmark["market_return"].reindex(calendar)
    rolling = _numeric_rolling_risk(saved["net_return"], market_return)
    holdings = inputs["baseline_ledgers"]["holdings"]
    stock_axis = pd.Index(inputs["data"]["codes"].astype(str))
    membership = inputs["data"]["membership"]
    month_ends = calendar.to_series().groupby(calendar.to_period("M")).last()
    concentrations, monthly_names, correlation_rows = [], [], []
    columns = ["trade_date", "ts_code", "index_code", "weight", "target_weight"]
    for path in holdings.paths:
        rows = pd.read_parquet(path, columns=columns)
        rows["trade_date"] = pd.to_datetime(rows["trade_date"])
        rows["industry"] = date_effective_industry(rows, membership)
        position_weight = rows[["trade_date", "weight"]].copy()
        position_weight["weight_squared"] = position_weight["weight"].pow(2)
        stats = position_weight.groupby("trade_date").agg(
            equity_weight=("weight", "sum"), holdings=("weight", "size"),
            sum_stock_weight_squared=("weight_squared", "sum"),
        )
        stats["top5_weight"] = (rows.sort_values("weight", ascending=False).groupby("trade_date")
                                .head(5).groupby("trade_date")["weight"].sum())
        industry_weights = rows.groupby(["trade_date", "industry"])["weight"].sum()
        stats["equity_industry_hhi"] = industry_weights.pow(2).groupby("trade_date").sum() / stats["equity_weight"].pow(2)
        unmapped = industry_weights.index.get_level_values("industry") == "UNCLASSIFIED"
        stats["unclassified_weight"] = industry_weights[unmapped].droplevel("industry").reindex(stats.index, fill_value=0)
        stats["effective_stock_count_nav"] = 1 / stats["sum_stock_weight_squared"].replace(0, np.nan)
        stats["effective_stock_count_equity"] = stats["equity_weight"].pow(2) / stats["sum_stock_weight_squared"].replace(0, np.nan)
        concentrations.append(stats.drop(columns="sum_stock_weight_squared"))
        snapshot = rows.loc[rows["trade_date"].isin(month_ends)]
        monthly_names.append(snapshot)
        for date, batch in snapshot.groupby("trade_date"):
            estimate, count, coverage = _correlation_history(
                inputs["data"], date, stock_axis, batch["ts_code"].astype(str))
            correlation_rows.append({"trade_date": date, "stock_correlation_60": estimate,
                                     "correlation_pairs": count, "correlation_pair_coverage": coverage})
    daily = (rolling.join(pd.concat(concentrations).sort_index())
             .join(saved[["cash_weight", "rf_available", "rebalance_scheduled", "rebalance_success",
                          "stale_exposure_weight", "outstanding_sell_count"]]))
    daily["holdings"] = daily["holdings"].fillna(0).astype(int)
    if not daily["holdings"].equals(saved["stock_count"].astype(int).rename("holdings")):
        raise AssertionError("Funded holding counts do not match the saved V2 daily ledger")
    correlation = pd.DataFrame(correlation_rows, columns=[
        "trade_date", "stock_correlation_60", "correlation_pairs", "correlation_pair_coverage"
    ]).set_index("trade_date")
    monthly = daily.reindex(month_ends.to_numpy()).join(correlation)
    monthly.index.name = "trade_date"
    monthly_holding_rows = pd.concat(monthly_names, ignore_index=True)
    monthly_industry = (monthly_holding_rows.groupby(["trade_date", "industry"], as_index=False)
                        .agg(weight=("weight", "sum"), holdings=("ts_code", "size")))
    phase_rows = []
    for row in windows.itertuples(index=False):
        phase = daily.loc[row.start_date:row.end_date]
        snapshot = daily.loc[daily.index < row.start_date].tail(1)
        monthly_snapshot = monthly.loc[monthly.index < row.start_date].tail(1)
        market_phase = market_return.loc[phase.index]
        portfolio_phase = saved.loc[phase.index, "net_return"]
        down = market_phase.lt(0)
        phase_rows.append({
            **row._asdict(), "pre_phase_risk_date": snapshot.index.max(),
            "pre_phase_beta_60": snapshot["beta_60"].mean(),
            "pre_phase_beta_120": snapshot["beta_120"].mean(),
            "pre_phase_downside_beta_60": snapshot["downside_beta_60"].mean(),
            "pre_phase_volatility_60": snapshot["volatility_60"].mean(),
            "pre_phase_correlation_date": monthly_snapshot.index.max(),
            "pre_phase_stock_correlation_60": monthly_snapshot["stock_correlation_60"].mean(),
            "pre_phase_effective_stock_count": snapshot["effective_stock_count_equity"].mean(),
            "observed_phase_beta": _sample_beta(portfolio_phase, market_phase),
            "observed_phase_downside_beta": _sample_beta(portfolio_phase[down], market_phase[down]),
            "observed_phase_volatility": portfolio_phase.std() * np.sqrt(ANNUAL_SESSIONS),
            "mean_effective_stock_count": phase["effective_stock_count_equity"].mean(),
            "mean_top5_weight": phase["top5_weight"].mean(),
            "mean_industry_hhi": phase["equity_industry_hhi"].mean(),
            "mean_cash_weight": phase["cash_weight"].mean(),
            "mean_stock_correlation": monthly.loc[row.start_date:row.end_date, "stock_correlation_60"].mean(),
            "unavailable_rf_sessions": int((~phase["rf_available"]).sum()),
        })
    phases = pd.DataFrame(phase_rows)
    daily.to_csv(folder / "daily_risk.csv")
    monthly.to_csv(folder / "monthly_risk.csv")
    monthly_holding_rows.to_parquet(folder / "month_end_holdings.parquet", index=False)
    monthly_industry.to_csv(folder / "month_end_industry_weights.csv", index=False)
    phases.to_csv(folder / "phase_risk.csv", index=False)

    figure = folder / "03_rolling_portfolio_risk.png"
    start, end = cfg["drawdown"]["zoom_start"], cfg["drawdown"]["zoom_end"]
    zoom = daily.loc[start:end]
    month_zoom = monthly.loc[start:end]
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(12, 11), layout="constrained")
    zoom[["beta_60", "beta_120", "downside_beta_60", "downside_beta_120"]].plot(ax=axes[0], title="Rolling CSI 300 beta")
    zoom[["volatility_60", "volatility_120"]].plot(ax=axes[1], title="Annualized realized volatility")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    month_zoom["stock_correlation_60"].plot(ax=axes[2], marker=".", title="Mean pairwise correlation of month-end holdings (60 sessions)")
    zoom[["top5_weight", "equity_industry_hhi"]].plot(ax=axes[3], title="Top-five NAV weight and equity industry concentration")
    for ax in axes:
        ax.grid(alpha=0.18)
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    return {"daily": daily, "monthly": monthly, "phases": phases, "figure": figure}


def _sample_beta(portfolio, market):
    matched = pd.concat([portfolio, market], axis=1).dropna()
    if len(matched) < 2:
        return np.nan
    x, y = matched.iloc[:, 0], matched.iloc[:, 1]
    variance = y.var()
    return x.cov(y) / variance if variance > 0 else np.nan


def _compound(returns):
    return (1 + returns).prod(min_count=1) - 1


def _metrics(frame, market):
    returns = frame["net_return"]
    nav = pd.concat([pd.Series([1.0]), (1 + returns).cumprod().reset_index(drop=True)], ignore_index=True)
    volatility = returns.std()
    market = market.reindex(frame.index)
    down = market.lt(0)
    return {
        "sessions": len(frame),
        "net_return": _compound(returns),
        "annualized_return": nav.iloc[-1] ** (ANNUAL_SESSIONS / len(frame)) - 1,
        "annualized_volatility": volatility * np.sqrt(ANNUAL_SESSIONS),
        "sharpe_zero_cash_rate": returns.mean() / volatility * np.sqrt(ANNUAL_SESSIONS) if volatility > 0 else np.nan,
        "max_drawdown": (nav / nav.cummax() - 1).min(),
        "market_beta": _sample_beta(returns, market),
        "downside_beta": _sample_beta(returns[down], market[down]),
        "annualized_one_way_turnover": frame["turnover_one_way"].mean() * ANNUAL_SESSIONS,
        "mean_stock_count": frame["stock_count"].mean(),
        "mean_cash_weight": frame["cash_weight"].mean(),
        "mean_cash_when_rf_available": frame.loc[frame["rf_available"], "cash_weight"].mean(),
        "mean_cash_when_rf_unavailable": frame.loc[~frame["rf_available"], "cash_weight"].mean(),
    }


def _market_regimes(benchmark, sessions):
    price, market = benchmark["market_close"], benchmark["market_return"]
    ma = price.rolling(200).mean()
    vol = market.rolling(60).std() * np.sqrt(ANNUAL_SESSIONS)
    high_vol_cut = vol.shift(1).expanding(min_periods=126).median()
    features = pd.DataFrame({"prior_close": price.shift(1), "prior_ma_200": ma.shift(1),
                             "prior_vol_60": vol.shift(1), "prior_high_vol_cut": high_vol_cut.shift(1)})
    first_day = sessions.to_series().groupby(sessions.to_period("M")).first()
    regimes = features.reindex(first_day.to_numpy()).copy()
    regimes.index = first_day.index
    regimes.insert(0, "first_execution_session", first_day)
    regimes["regime"] = np.select([
        regimes["prior_ma_200"].isna() | regimes["prior_high_vol_cut"].isna(),
        regimes["prior_close"].lt(regimes["prior_ma_200"]),
        regimes["prior_vol_60"].gt(regimes["prior_high_vol_cut"]),
    ], ["unavailable", "below_200d", "above_200d_high_vol"], default="above_200d_lower_vol")
    return regimes


def _breadth_spreads(monthly, cfg, sample):
    """Paired circular block bootstrap retaining month order and observed regimes."""
    settings = cfg["drawdown"]
    n, block = len(monthly), 6
    rng = np.random.default_rng(2015)
    starts = rng.integers(n, size=(3000, (n + block - 1) // block))
    indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
    rows = []
    comparisons = [(arm, "TOP_30") for arm in FIXED_ARMS if arm != "TOP_30"] + [("TOP_10", "TOP_100")]
    for arm, comparator in comparisons:
        difference = (monthly[arm] - monthly[comparator]).to_numpy()
        sampled = difference[indices]
        for regime in ("all", "below_200d", "above_200d_high_vol", "above_200d_lower_vol"):
            observed = np.isfinite(difference)
            if regime != "all":
                observed &= monthly["regime"].eq(regime).to_numpy()
            samples = observed[indices]
            counts = samples.sum(axis=1)
            bootstrap = np.divide(np.where(samples, sampled, 0.0).sum(axis=1), counts,
                                  out=np.full(len(counts), np.nan), where=counts > 0)
            length = int(observed.sum())
            enough = length >= settings["regime_min_months"]
            lower, upper = np.nanquantile(bootstrap, [0.025, 0.975]) if enough else (np.nan, np.nan)
            net = difference[observed]
            rows.append({"sample": sample, "arm": arm, "comparator": comparator, "regime": regime, "months": length,
                         "mean_monthly_difference": net.mean() if length else np.nan,
                         "monthly_win_rate": (net > 0).mean() if length else np.nan,
                         "descriptive_95pct_lower": lower, "descriptive_95pct_upper": upper,
                         "sample_threshold_met": enough})
    return pd.DataFrame(rows)


def run_breadth_analysis(daily_by_arm, inputs, cfg, run_dir, reconstruction, benchmark):
    folder = Path(run_dir) / "breadth"
    folder.mkdir(parents=True, exist_ok=True)
    arms = (RF_BASE, *FIXED_ARMS)
    dates = pd.DatetimeIndex(inputs["saved_daily"]["trade_date"])
    market = benchmark["market_return"]
    metrics_rows, events, arm_episodes, monthly_returns = [], [], [], []
    curves = {}
    settings = cfg["drawdown"]
    windows = reconstruction["windows"]
    for arm in arms:
        daily = daily_by_arm[arm].set_index("trade_date").sort_index()
        if not daily.index.equals(dates) or daily["net_return"].isna().any():
            raise AssertionError(f"{arm} does not match the saved RF_BASE return calendar")
        nav = _seeded_nav(daily_by_arm[arm], inputs["data"]["calendar"])
        episodes = drawdown_episodes(nav)
        if not episodes.empty:
            arm_episodes.append(episodes.assign(arm=arm))
        summary = {"arm": arm, **_metrics(daily, market)}
        worst = episodes.iloc[0] if not episodes.empty else {}
        for column in ("peak_date", "trough_date", "recovery_date", "recovered", "underwater_sessions",
                       "trough_to_recovery_sessions", "trough_to_recovery_days"):
            summary[f"worst_episode_{column}"] = worst.get(column)
        summary["worst_monthly_return"] = _month_returns(daily["net_return"]).min()
        metrics_rows.append(summary)
        monthly_returns.append(_month_returns(daily["net_return"]).rename(arm))
        curves[arm] = pd.DataFrame({"nav": nav, "underwater": nav / nav.cummax() - 1})
        for row in windows.itertuples(index=False):
            section = daily.loc[row.start_date:row.end_date]
            events.append({"arm": arm, **row._asdict(), **_metrics(section, market)})
        zoom = daily.loc[settings["zoom_start"]:settings["zoom_end"]]
        if not zoom.empty:
            events.append({"arm": arm, "episode_id": "ZOOM", "phase": "2014_2017_calendar",
                           "start_date": zoom.index.min(), "end_date": zoom.index.max(), "is_focus": True,
                           "window_kind": "calendar", **_metrics(zoom, market)})

    monthly = _market_regimes(benchmark, dates).join(monthly_returns)
    # The source ends mid-month. Retain that observation in NAV and drawdowns, and
    # remove it from complete-month regime comparisons.
    month_last = pd.DatetimeIndex(inputs["data"]["calendar"])
    month_last = month_last.to_series().groupby(month_last.to_period("M")).last()
    observed_last = dates.to_series().groupby(dates.to_period("M")).last()
    monthly["complete_month"] = observed_last.eq(month_last.reindex(observed_last.index))
    focus = reconstruction["focus"]
    monthly["focal_drawdown_or_recovery"] = (
        (monthly.index >= focus["peak_date"].to_period("M"))
        & (monthly.index <= focus["observed_end_date"].to_period("M"))
    )
    complete = monthly.loc[monthly["complete_month"]]
    if complete.empty:
        raise ValueError("The comparison requires complete funded months")
    regime_metrics = []
    for regime, interval in complete.groupby("regime"):
        for arm in arms:
            returns = interval[arm]
            std = returns.std()
            regime_metrics.append({"regime": regime, "arm": arm, "months": len(returns),
                                   "mean_monthly_return": returns.mean(), "median_monthly_return": returns.median(),
                                   "monthly_volatility": std, "positive_month_fraction": returns.gt(0).mean(),
                                   "annualized_sharpe_from_months": returns.mean() / std * np.sqrt(12) if std > 0 else np.nan})
    regimes = pd.DataFrame(regime_metrics)
    spread_samples = [_breadth_spreads(complete, cfg, "full_history")]
    elsewhere = complete.copy()
    # Keep all calendar months in their original order for the bootstrap.
    elsewhere.loc[elsewhere["focal_drawdown_or_recovery"], list(FIXED_ARMS)] = np.nan
    spread_samples.append(_breadth_spreads(elsewhere, cfg, "outside_focal_episode"))
    spreads = pd.concat(spread_samples, ignore_index=True)
    metrics, phases = pd.DataFrame(metrics_rows), pd.DataFrame(events)
    tables = {"performance": metrics, "event_performance": phases, "regime_performance": regimes,
              "regime_spreads": spreads,
              "arm_drawdowns": (pd.concat(arm_episodes, ignore_index=True)
                                if arm_episodes else pd.DataFrame(columns=[*EPISODE_COLUMNS, "arm"]))}
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    monthly.rename_axis("month").to_csv(folder / "causal_regime_monthly_returns.csv")
    pd.concat(curves, names=["arm", "trade_date"]).to_csv(folder / "daily_nav_drawdown.csv")
    figures = []
    for title, start, end in (("full_history", None, None),
                              ("2014_to_2017", settings["zoom_start"], settings["zoom_end"])):
        figure = folder / f"04_fixed_n_{title}.png"
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 8), layout="constrained")
        palette = ("#172440", "#397db7", "#e58d35", "#397e57", "#b04452", "#794f96")
        for color, (arm, values) in zip(palette, curves.items()):
            displayed = values.loc[start:end]
            if displayed.empty:
                continue
            linestyle = "--" if arm == RF_BASE else "-"
            axes[0].plot(displayed.index, displayed["nav"] / displayed["nav"].iloc[0],
                         color=color, linestyle=linestyle, label=arm)
            axes[1].plot(displayed.index, displayed["underwater"], color=color, linestyle=linestyle)
        axes[0].set_title("NAV rebased at the start of the plot")
        axes[0].legend(ncol=3)
        axes[1].set_title("Drawdown from each arm’s running peak over full history")
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        for ax in axes:
            ax.grid(alpha=0.18)
        fig.savefig(figure, dpi=150)
        plt.close(fig)
        figures.append(figure)
    return {**tables, "monthly": monthly, "figures": figures}


def _number(value, percent=False):
    if not np.isfinite(value):
        return "unavailable"
    return f"{value:+.2%}" if percent else f"{value:.2f}"


def _date(value):
    return str(value.date()) if pd.notna(value) else "unrecovered"


def write_readout(inputs, cfg, run_dir, reconstruction, attribution, risk, ranking, breadth):
    """Report measured mechanisms and a conservative screen for further breadth research."""
    folder = Path(run_dir)
    focus = reconstruction["focus"]
    drawdown = attribution["phases"].loc[
        attribution["phases"]["is_focus"] & attribution["phases"]["phase"].eq("drawdown")].iloc[0]
    stress_risk = risk["phases"].loc[
        risk["phases"]["is_focus"] & risk["phases"]["phase"].eq("drawdown")].iloc[0]
    monthly_ic = ranking["monthly_ic"]
    usable_ic = monthly_ic.loc[monthly_ic["complete_horizon"]]
    stress_ic = usable_ic.loc[usable_ic["focus_phase"].eq("drawdown")]
    other_ic = usable_ic.loc[usable_ic["focus_phase"].eq("outside_focus")]
    comparison = breadth["performance"].set_index("arm")
    fixed = comparison.loc[list(FIXED_ARMS)]
    spreads = breadth["regime_spreads"]
    contrast = spreads.loc[(spreads["arm"] == "TOP_10") & (spreads["comparator"] == "TOP_100")
                           & spreads["regime"].ne("all")]
    full = contrast.loc[contrast["sample"].eq("full_history")].set_index("regime")
    outside = contrast.loc[contrast["sample"].eq("outside_focal_episode")].set_index("regime")
    meaningful = cfg["drawdown"]["minimum_monthly_spread"]
    confirmed = (
        full["sample_threshold_met"] & outside["sample_threshold_met"]
        & full["mean_monthly_difference"].abs().ge(meaningful)
        & np.sign(full["mean_monthly_difference"]).eq(np.sign(outside["mean_monthly_difference"]))
    )
    positive = confirmed & full["descriptive_95pct_lower"].gt(0)
    negative = confirmed & full["descriptive_95pct_upper"].lt(0)
    screen = bool(positive.any() and negative.any())
    focal_arms = breadth["event_performance"].loc[
        breadth["event_performance"]["is_focus"] & breadth["event_performance"]["phase"].eq("drawdown")]
    episode_net = focal_arms.set_index("arm")["net_return"]
    drivers = {
        "market": "market",
        "industry_allocation": "industry allocation",
        "stock_selection": "within-industry selection",
    }
    negative_drivers = drawdown[list(drivers)].loc[lambda values: values.lt(0)].sort_values()
    driver_summary = ""
    if not negative_drivers.empty:
        name = negative_drivers.index[0]
        driver_summary = (f"The largest loss among the three primary attribution components was "
                          f"{drivers[name]} ({negative_drivers.iloc[0] * 100:+.2f} percentage points).")
    alternative = attribution.get("sensitivity_phases", pd.DataFrame())
    market_summary = ""
    if "benchmark_compounded_return" in drawdown.index:
        market_summary = f"The standalone CSI 300 price index returned {drawdown['benchmark_compounded_return']:.2%}."
    if not alternative.empty:
        corresponding = alternative.loc[
            alternative["is_focus"] & alternative["phase"].eq("drawdown")].iloc[0]
        market_summary += (
            f" The CSI All Share sensitivity attributes {corresponding['market'] * 100:+.2f} percentage points "
            "to the market."
        )

    lines = [
        "# Frozen V2 stock-selection drawdown diagnostic", "",
        f"RF_BASE peaked on {_date(focus['peak_date'])}, bottomed on {_date(focus['trough_date'])} "
        f"at {focus['depth']:.2%}, and recovered on {_date(focus['recovery_date'])}. "
        f"Peak to trough took {focus['peak_to_trough_sessions']:,} sessions. "
        f"Trough to recovery took {_number(focus['trough_to_recovery_sessions'])} sessions.",
        "",
        "## What drove the losses", "",
        "| Linked contribution to the focal drawdown | Percentage points |",
        "| --- | ---: |",
    ]
    for column, label in (
        ("market", "CSI 300 market"),
        ("industry_allocation", "Industry allocation"),
        ("stock_selection", "Within-industry stock selection"),
        ("unmapped_stock", "Stock exposure without an industry reference"),
        ("cash", "Cash and cash opportunity effect"),
        ("interval_alignment", "Overnight to intraday capital alignment"),
        ("terminal", "Terminal adjustments"),
        ("trading_cost", "Trading costs"),
        ("net_return", "RF_BASE net"),
    ):
        lines.append(f"| {label} | {drawdown[column] * 100:+.2f} |")
    lines.extend([
        "",
        " ".join(part for part in (driver_summary, market_summary) if part),
        "",
        f"At the preceding close, 60-session beta was {_number(stress_risk['pre_phase_beta_60'])} "
        f"and annualized volatility was {_number(stress_risk['pre_phase_volatility_60'], True)}. "
        f"Observed beta over the drawdown was {_number(stress_risk['observed_phase_beta'])}. "
        f"The drawdown included {stress_risk['unavailable_rf_sessions']:,} sessions with an unavailable RF model. "
        f"Mean realized cash was {stress_risk['mean_cash_weight']:.2%}.",
        "",
        f"Mean raw Rank IC was {_number(stress_ic['raw_rank_ic'].mean())} during the drawdown "
        f"and {_number(other_ic['raw_rank_ic'].mean())} outside the focal phases. "
        f"Mean industry-relative IC during the drawdown was {_number(stress_ic['industry_relative_rank_ic'].mean())}. "
        "Use the coverage and exact-open columns in the ranking tables to assess how much missing or proxied outcomes affect the comparison.",
        "",
        "## Fixed-breadth evidence", "",
        "| Portfolio | Annualized return | Max drawdown | Return in RF_BASE drawdown | Mean cash |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for arm, row in comparison.iterrows():
        lines.append(f"| {arm} | {row['annualized_return']:.2%} | {row['max_drawdown']:.2%} | "
                     f"{episode_net[arm]:.2%} | {row['mean_cash_weight']:.2%} |")
    lines.extend([
        "",
        f"Fixed-N full-history drawdowns ranged from {fixed['max_drawdown'].min():.2%} "
        f"to {fixed['max_drawdown'].max():.2%}. Review the other RF_BASE drawdowns and the industry, "
        "turnover, and cash audits alongside the return differences.",
        "",
        "## Implications for a possible KNN controller", "",
        f"Exploratory breadth screen: **{'passed' if screen else 'inconclusive or failed'}**. "
        f"The screen requires opposing Top 10 versus Top 100 mean return spreads of at least "
        f"{meaningful:.2%} per month across causal market regimes, descriptive 95% block intervals "
        f"excluding zero in the full sample, and a matching sign outside the focal episode with at least "
        f"{cfg['drawdown']['regime_min_months']} observations per regime in both samples.",
        "",
        "| Evidence to inspect | Potential modeling response |",
        "| --- | --- |",
        "| Fixed-N differences vary across regimes and other drawdowns, with economically meaningful spreads after costs | Test a breadth controller with lagged trend, volatility and equity concentration. Evaluate it against a fixed-N arm on new data. |",
        "| Larger target or realized positions, shared industries or high correlations coincide with breadth-dependent losses | Test equity-normalized concentration and pairwise correlation available at the formation close. |",
        "| Market or high beta accounts for much of the loss across fixed-N arms | Test beta-aware selection under the long-only equity constraint. |",
        "| Industry contribution drives the loss | Test sector-risk limits within the stock portfolio. |",
        "| Raw and industry-relative Rank IC weaken with sufficient outcome coverage | Investigate signal performance in stressed markets before changing stock count. |",
        "",
        "Regime results and screening thresholds are retrospective. Universe and industry membership "
        "use the frozen date-effective V2 sources. Historical announcement timestamps and authoritative 2015 "
        "suspension/price-limit files are unverified. The funded replay uses V2’s missing-status and fee "
        "assumptions. CSI 300 and CSI All Share are price benchmarks, so dividend treatment can contribute "
        "to attributed differences with HFQ stock returns.",
        "",
        "Target equity is 100% on successful fixed-N formations. Realized cash reflects execution and "
        "failed-refit rules. RF_BASE uses its own industry budgets and can have planned cash, so the "
        "comparisons across the five nested fixed-N arms isolate the stock-count rule more closely. "
        "Changing N still changes concentration, industry weights, turnover, and realized cash.",
        "",
    ])
    report = folder / "readout.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def complete_run(run_dir):
    root = Path(run_dir)
    status = json.loads((root / "run_status.json").read_text(encoding="utf-8"))
    latest = {stage["name"]: stage["status"] for stage in status["stages"]}
    required = ("data", "benchmark", "reconstruction", "attribution", "risk", "ranking", "execution", "breadth", "readout")
    pending = [name for name in required if latest.get(name) != "complete"]
    if pending:
        raise RuntimeError(f"Unfinished diagnostic stages: {pending}")
    status.update(status="complete", completed_at_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(root / "run_status.json", status)
