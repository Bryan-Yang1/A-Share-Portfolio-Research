"""Evaluate the four V5 arms on common forecast rows and funded sessions."""
from __future__ import annotations

import json
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score

from portfolio_execution.equity_simulator.core.diagnostics import performance_stats
from evaluation.drawdown.attribution import date_effective_industry
from evaluation.drawdown.diagnostics import drawdown_episodes


ARMS = ("ORIGINAL_RF2", "ORIGINAL_RF_RF", "EXPANDED_RF2", "EXPANDED_RF_RF")
CONTRASTS = {
    "rf1_original_pool": ("ORIGINAL_RF_RF", "ORIGINAL_RF2"),
    "rf1_expanded_pool": ("EXPANDED_RF_RF", "EXPANDED_RF2"),
    "expand_pool_rf2": ("EXPANDED_RF2", "ORIGINAL_RF2"),
    "expand_pool_rf_rf": ("EXPANDED_RF_RF", "ORIGINAL_RF_RF"),
}
LABEL_COLUMNS = [
    "formation_date", "ts_code", "index_code", "target_entry_at", "target_exit_at",
    "label_available_at", "forward_return", "label", "return_status", "is_outcome_assumption",
]
PREDICTION_METRICS = (
    "rank_ic", "within_industry_rank_ic", "exact_open_rank_ic", "extreme_label_auc", "top_30_minus_rest",
)


def _rank_ic(score, outcome):
    if len(score) < 3 or score.nunique() < 2 or outcome.nunique() < 2:
        return np.nan
    return score.rank().corr(outcome.rank())


def _prediction_statistics(frame):
    if frame.empty:
        return dict.fromkeys(PREDICTION_METRICS, np.nan)
    score, outcome = frame["score"], frame["forward_return"]
    industry_ic = pd.Series([
        _rank_ic(group["score"], group["forward_return"])
        for _, group in frame.groupby("index_code", sort=False)
    ], dtype=float)
    exact = frame.loc[frame["return_status"].eq("exact_adjusted_open_proxy")]
    extreme = frame.loc[frame["label"].notna()]
    ordered = frame.sort_values(["score", "ts_code"], ascending=[False, True])
    top_n = int(np.floor(0.30 * len(ordered)))
    return {
        "rank_ic": _rank_ic(score, outcome),
        "within_industry_rank_ic": industry_ic.mean(),
        "exact_open_rank_ic": _rank_ic(exact["score"], exact["forward_return"]),
        "extreme_label_auc": roc_auc_score(extreme["label"].astype(int), extreme["score"])
        if extreme["label"].nunique() == 2 else np.nan,
        "top_30_minus_rest": ordered["forward_return"].iloc[:top_n].mean()
        - ordered["forward_return"].iloc[top_n:].mean() if top_n else np.nan,
    }


def _prediction_report(scores, labels, start, end, benchmark_open):
    rows, sources = [], []
    cutoff = end + pd.Timedelta(hours=16)
    panel_dates = {arm: set(panel.months) for arm, panel in scores.items()}
    dates = sorted(set(chain.from_iterable(panel_dates.values())))
    for date in dates:
        if date not in labels.months:
            raise ValueError(f"V5 scores have no matching label cohort on {date.date()}")
        observed = labels.read(date, columns=LABEL_COLUMNS).set_index("ts_code", verify_integrity=True)
        horizon = observed[["target_entry_at", "target_exit_at"]].drop_duplicates()
        if len(horizon) > 1:
            raise ValueError(f"V5 label rows disagree on the outcome horizon for {date.date()}")
        entry, exit_at = horizon.iloc[0] if len(horizon) else (pd.NaT, pd.NaT)
        if pd.notna(entry) and entry.normalize() < start:
            continue
        # A final forecast can still be pending. Retain its coverage row.
        complete = pd.notna(entry) and pd.notna(exit_at) and entry < exit_at <= cutoff
        market_return = np.nan
        if complete and benchmark_open is not None:
            entry_level, exit_level = benchmark_open.reindex([entry.normalize(), exit_at.normalize()])
            if np.isfinite([entry_level, exit_level]).all() and min(entry_level, exit_level) > 0:
                market_return = exit_level / entry_level - 1
        resolved = complete & np.isfinite(observed["forward_return"])
        resolved &= observed["label_available_at"].ge(exit_at) & observed["label_available_at"].le(cutoff)
        joined, scored = observed.copy(), {}
        for arm in ARMS:
            frame = (scores[arm].read(date, columns=["ts_code", "index_code", "score"])
                     if date in panel_dates[arm] else pd.DataFrame(columns=["ts_code", "index_code", "score"]))
            frame = frame.set_index("ts_code", verify_integrity=True)
            if not frame.index.isin(observed.index).all():
                raise ValueError(f"{arm} scored rows absent from the eligible label cohort on {date.date()}")
            if not frame["index_code"].eq(observed.loc[frame.index, "index_code"]).all():
                raise ValueError(f"{arm} scored rows with mismatched industries on {date.date()}")
            values = pd.to_numeric(frame["score"], errors="raise").astype(float)
            if (np.isinf(values) | values.lt(0) | values.gt(1)).any():
                raise ValueError(f"{arm} has invalid RF2 probabilities on {date.date()}")
            joined[arm] = values.reindex(joined.index)
            scored[arm] = np.isfinite(joined[arm])
        common = joined.loc[resolved & np.logical_and.reduce([scored[arm] for arm in ARMS])]
        for status, group in observed.groupby("return_status", dropna=False, sort=True):
            sources.append({
                "formation_date": date, "return_status": status, "eligible_stocks": len(group),
                "resolved_stocks": int(resolved.loc[group.index].sum()),
                "common_scored_resolved_stocks": int(group.index.isin(common.index).sum()),
            })
        for arm in ARMS:
            own = resolved & scored[arm]
            rows.append({
                "arm": arm, "formation_date": date, "target_entry_at": entry, "target_exit_at": exit_at,
                "benchmark_next_open_to_open_return": market_return,
                "complete_horizon": complete, "eligible_stocks": len(observed),
                "scored_stocks": int(scored[arm].sum()), "resolved_eligible_stocks": int(resolved.sum()),
                "resolved_scored_stocks": int(own.sum()), "common_scored_resolved_stocks": len(common),
                "common_exact_open_stocks": int(common["return_status"].eq("exact_adjusted_open_proxy").sum()),
                "common_assumed_outcomes": int(common["is_outcome_assumption"].sum()),
                "common_extreme_labels": int(common["label"].notna().sum()),
                **_prediction_statistics(common.rename(columns={arm: "score"}).reset_index()),
                "own_sample_rank_ic": _rank_ic(joined.loc[own, arm], joined.loc[own, "forward_return"]),
            })
    if not rows:
        raise ValueError("No V5 forecast dates overlap the funded evaluation horizon")
    return pd.DataFrame(rows), pd.DataFrame(sources)


def _dated_daily(portfolio_result, start_date):
    frames = {}
    for arm in ARMS:
        daily = portfolio_result[arm]["daily"].copy()
        daily["trade_date"] = pd.to_datetime(daily["trade_date"]).dt.normalize()
        daily = daily.set_index("trade_date", verify_integrity=True).sort_index()
        if daily.empty or daily.index.hasnans:
            raise ValueError(f"{arm} has no valid funded calendar")
        frames[arm] = daily
    start = max(frame.index.min() for frame in frames.values())
    if start_date is not None:
        start = max(start, pd.Timestamp(start_date).normalize())
    end = min(frame.index.max() for frame in frames.values())
    frames = {arm: frame.loc[start:end] for arm, frame in frames.items()}
    dates = frames[ARMS[0]].index
    if dates.empty or any(not dates.equals(frame.index) for frame in frames.values()):
        raise ValueError("V5 funded results do not share a complete common session axis")
    return frames, dates


def _benchmark_frame(benchmark, dates):
    frame = pd.read_csv(benchmark) if isinstance(benchmark, (str, Path)) else benchmark.copy()
    if "trade_date" in frame:
        frame = frame.set_index("trade_date")
    if isinstance(frame.index, pd.RangeIndex) or "market_return" not in frame:
        raise ValueError("V5 benchmark must contain dated market_return observations")
    frame.index = pd.DatetimeIndex(frame.index).normalize()
    if frame.index.has_duplicates or frame.index.hasnans:
        raise ValueError("V5 benchmark sessions must be unique and dated")
    return frame.reindex(dates)


def _market_statistics(net, market):
    values = pd.to_numeric(market, errors="raise")
    finite = np.isfinite(values)
    paired_market, paired_net = values.loc[finite], net.loc[finite]
    variance = paired_market.var()
    return {
        "benchmark_paired_sessions": int(finite.sum()),
        "market_beta": paired_net.cov(paired_market) / variance if variance > 0 else np.nan,
        "benchmark_total_return": (1 + values).prod() - 1 if finite.all() else np.nan,
        "portfolio_minus_benchmark_total_return": (1 + net).prod() - (1 + values).prod() if finite.all() else np.nan,
    }


def _funded_statistics(frame, market):
    net, gross = frame["net_return"], frame["gross_addback_return"]
    if not np.isfinite(frame[["net_return", "gross_addback_return", "nav", "nav_start"]]).all().all():
        raise ValueError("V5 funded ledger contains unresolved NAV or return values")
    if not np.allclose(net + frame["cost_return"], gross, rtol=1e-10, atol=1e-12):
        raise ValueError("V5 same-fill gross return does not reconcile to net return plus fees")
    net_stats, gross_stats = performance_stats(net), performance_stats(gross)
    return {
        "sessions": len(frame), "start": frame.index.min(), "end": frame.index.max(),
        **{f"net_{key}": value for key, value in net_stats.items() if key != "observations"},
        "gross_addback_total_return": gross_stats["total_return"],
        "gross_addback_cagr": gross_stats["cagr"],
        **_market_statistics(net, market.reindex(frame.index)),
        "total_cost_cny": frame["costs_cash"].sum(),
        "annualized_one_way_turnover": 252 * frame["turnover_one_way"].mean(),
        "mean_holdings": frame["stock_count"].mean(),
        "mean_cash_weight": frame["cash_weight"].mean(),
        "unfilled_buys": frame["unfilled_buy_count"].sum(),
        "unfilled_sells": frame["unfilled_sell_count"].sum(),
    }


def _industry_reports(arm, portfolio, daily, membership):
    target_frames = []
    targets = portfolio["targets"]
    for date in targets.months:
        target = targets.read(date, columns=["formation_date", "execution_date", "index_code", "target_weight"])
        if not target.empty and target["execution_date"].iloc[0] in daily.index:
            target_frames.append(
                target.groupby(["formation_date", "execution_date", "index_code"]).agg(
                    stock_count=("target_weight", "size"), target_weight=("target_weight", "sum")).reset_index()
            )
    target_columns = ["formation_date", "execution_date", "index_code", "stock_count", "target_weight"]
    target = pd.concat(target_frames, ignore_index=True) if target_frames else pd.DataFrame(columns=target_columns)
    ledger = portfolio["ledgers"]["holdings"]
    month_end = daily.index.to_series().groupby(daily.index.to_period("M")).max()
    fields = ["trade_date", "ts_code", "index_code", "weight"]
    holdings = pd.DataFrame(columns=fields)
    if not ledger.empty:
        holdings = (
            ledger.scan().filter(pl.col("trade_date").dt.date().is_in(month_end.dt.date.tolist()))
            .select(fields).collect(engine="streaming").to_pandas()
        )
    basis = "formation_industry_from_ledger"
    if not holdings.empty and membership is not None:
        holdings["trade_date"] = pd.to_datetime(holdings["trade_date"]).astype("datetime64[ns]")
        holdings["index_code"] = date_effective_industry(holdings, membership)
        basis = "historical_industry_at_session"
    realized = (
        holdings.groupby(["trade_date", "index_code"], dropna=False).agg(
            stock_count=("ts_code", "size"), realized_weight=("weight", "sum")).reset_index()
    )
    grouped = realized.groupby("trade_date", sort=True)
    summary = pd.DataFrame({"trade_date": month_end.to_numpy()}).set_index("trade_date")
    summary["max_industry_weight"] = grouped["realized_weight"].max().reindex(summary.index).fillna(0.0)
    summary["industry_weight_hhi_on_equity"] = grouped["realized_weight"].agg(
        lambda weights: ((weights / weights.sum()) ** 2).sum() if weights.sum() > 0 else np.nan
    ).reindex(summary.index)
    summary["unclassified_equity_weight"] = (
        realized.loc[realized["index_code"].eq("UNCLASSIFIED"), ["trade_date", "realized_weight"]]
        .set_index("trade_date")["realized_weight"].reindex(summary.index).fillna(0.0)
    )
    summary["cash_weight"] = daily["cash_weight"].reindex(summary.index)
    return (target.assign(arm=arm), realized.assign(arm=arm, classification_basis=basis),
            summary.reset_index().assign(arm=arm, classification_basis=basis))


def _selection_reports(fits):
    stability, frequency = [], []
    if fits is not None:
        complete = fits.loc[fits["status"].eq("fresh_fit")]
        for arm, group in complete.groupby("arm", sort=True):
            last_factors, last_month = None, None
            admitted_counts, selected_counts = {}, {}
            for row in group.sort_values("formation_date").itertuples():
                selected = set(json.loads(row.selected_factors))
                admitted = set(json.loads(row.admitted_factors))
                for factor in admitted:
                    admitted_counts[factor] = admitted_counts.get(factor, 0) + 1
                for factor in selected:
                    selected_counts[factor] = selected_counts.get(factor, 0) + 1
                date = pd.Timestamp(row.formation_date)
                if last_month is not None:
                    union = selected | last_factors
                    stability.append({
                        "arm": arm, "formation_date": date, "prior_fit_formation": last_month,
                        "formation_gap_months": date.to_period("M").ordinal - last_month.to_period("M").ordinal,
                        "selected_feature_jaccard": len(selected & last_factors) / len(union) if union else np.nan,
                    })
                last_month, last_factors = date, selected
            for factor, admitted in sorted(admitted_counts.items()):
                selected = selected_counts.get(factor, 0)
                frequency.append({
                    "arm": arm, "feature_id": factor, "successful_fits": len(group),
                    "admitted_fits": admitted, "selected_fits": selected,
                    "selection_frequency_when_admitted": selected / admitted,
                })
    return (
        pd.DataFrame(stability, columns=["arm", "formation_date", "prior_fit_formation", "formation_gap_months",
                                         "selected_feature_jaccard"]),
        pd.DataFrame(frequency, columns=["arm", "feature_id", "successful_fits", "admitted_fits", "selected_fits",
                                         "selection_frequency_when_admitted"]),
    )


def _paired_contrasts(prediction, performance):
    rows, monthly_rows = [], []
    for name, (arm, control) in CONTRASTS.items():
        a, b = (prediction.loc[prediction["arm"].eq(key)].set_index("formation_date")
                for key in (arm, control))
        differences = a[list(PREDICTION_METRICS)].subtract(b[list(PREDICTION_METRICS)])
        monthly_rows.append(differences.add_prefix("delta_").reset_index().assign(
            contrast=name, arm=arm, control=control))
        record = {"contrast": name, "arm": arm, "control": control}
        for metric, delta in differences.items():
            paired = delta.dropna()
            record[f"{metric}_paired_months"] = len(paired)
            record[f"mean_delta_{metric}"] = paired.mean()
            record[f"positive_delta_share_{metric}"] = paired.gt(0).mean()
        metrics = ["net_cagr", "net_total_return", "net_sharpe", "net_max_drawdown",
                   "total_cost_cny", "annualized_one_way_turnover"]
        a, b = (performance.loc[(performance["arm"].eq(key) & performance["period"].eq("full"))]
                for key in (arm, control))
        for metric in metrics:
            record[f"delta_{metric}"] = a[metric].iloc[0] - b[metric].iloc[0]
        rows.append(record)
    return pd.DataFrame(rows), pd.concat(monthly_rows, ignore_index=True)


def evaluate(scores, labels, portfolio_result, benchmark, run_dir, *, fit_audit=None, start_date=None, membership=None):
    """Persist paired forecasting, portfolio, coverage, and stability diagnostics."""
    if set(scores) != set(ARMS) or set(portfolio_result) != set(ARMS):
        raise ValueError(f"V5 evaluation requires exactly {ARMS}")
    folder = Path(run_dir) / "evaluation"
    folder.mkdir(parents=True, exist_ok=True)
    daily, dates = _dated_daily(portfolio_result, start_date)
    benchmark = _benchmark_frame(benchmark, dates)
    market = benchmark["market_return"]
    if membership is not None:
        membership = membership.assign(**{
            column: pd.to_datetime(membership[column]).astype("datetime64[ns]")
            for column in ["start_date", "end_date"]
        })
    prediction, outcome_sources = _prediction_report(scores, labels, dates[0], dates[-1], benchmark.get("market_open"))
    summaries, episodes, daily_records, targets, exposures, concentration = [], [], [], [], [], []
    for arm, frame in daily.items():
        periods = [("full", frame), *[(str(year), group) for year, group in frame.groupby(frame.index.year)]]
        for period, group in periods:
            metrics = _funded_statistics(group, market)
            if "sensitivity_market_return" in benchmark:
                sensitivity = _market_statistics(group["net_return"], benchmark["sensitivity_market_return"].reindex(group.index))
                metrics.update({f"sensitivity_{key}": value for key, value in sensitivity.items()})
            summaries.append({"arm": arm, "period": period, **metrics})
        nav = pd.concat([pd.Series([frame["nav_start"].iloc[0]], index=[dates[0] - pd.Timedelta(days=1)]),
                         frame["nav"]])
        arm_episodes = drawdown_episodes(nav).assign(arm=arm)
        for row in arm_episodes.itertuples():
            drawdown_dates = dates[(dates > row.peak_date) & (dates <= row.trough_date)]
            fold = frame.loc[drawdown_dates]
            market_fold = market.reindex(drawdown_dates)
            arm_episodes.loc[row.Index, "benchmark_peak_to_trough_return"] = (
                (1 + market_fold).prod() - 1 if market_fold.notna().all() else np.nan
            )
            arm_episodes.loc[row.Index, "trading_cost_cny_peak_to_trough"] = fold["costs_cash"].sum()
            arm_episodes.loc[row.Index, "mean_cash_weight_peak_to_trough"] = fold["cash_weight"].mean()
            matching_predictions = prediction.loc[prediction["arm"].eq(arm)
                                                   & prediction["target_entry_at"].dt.normalize().gt(row.peak_date)
                                                   & prediction["target_exit_at"].dt.normalize().le(row.trough_date)]
            arm_episodes.loc[row.Index, "mean_rank_ic_peak_to_trough"] = matching_predictions["rank_ic"].mean()
        episodes.append(arm_episodes)
        daily_records.append(pd.DataFrame({
            "trade_date": dates, "arm": arm, "net_return": frame["net_return"].to_numpy(),
            "gross_addback_return": frame["gross_addback_return"].to_numpy(),
            "market_return": market.to_numpy(), "net_nav_index": (frame["nav"] / nav.iloc[0]).to_numpy(),
            "drawdown": (frame["nav"] / nav.cummax().reindex(dates) - 1).to_numpy(),
            "cash_weight": frame["cash_weight"].to_numpy(), "costs_cash": frame["costs_cash"].to_numpy(),
        }))
        target, exposure, summary = _industry_reports(arm, portfolio_result[arm], frame, membership)
        targets.append(target)
        exposures.append(exposure)
        concentration.append(summary)
    performance = pd.DataFrame(summaries)
    contrasts, monthly_contrasts = _paired_contrasts(prediction, performance)
    selection_stability, selection_frequency = _selection_reports(fit_audit)
    prediction_summary = prediction.groupby("arm", sort=False).agg(
        score_available_months=("scored_stocks", lambda count: int(count.gt(0).sum())),
        common_sample_months=("common_scored_resolved_stocks", lambda count: int(count.gt(0).sum())),
        common_scored_resolved_stocks=("common_scored_resolved_stocks", "sum"),
        **{f"mean_{key}": (key, "mean") for key in PREDICTION_METRICS},
    ).reset_index()
    result = {
        "predictive_summary": prediction_summary, "predictive_by_formation": prediction,
        "predictive_outcome_sources": outcome_sources, "funded_performance": performance,
        "funded_daily": pd.concat(daily_records, ignore_index=True),
        "drawdown_episodes": pd.concat(episodes, ignore_index=True), "paired_contrasts": contrasts,
        "paired_monthly_contrasts": monthly_contrasts,
        "target_industry_weights": pd.concat(targets, ignore_index=True),
        "realized_month_end_industry_weights": pd.concat(exposures, ignore_index=True),
        "month_end_industry_concentration": pd.concat(concentration, ignore_index=True),
        "feature_selection_stability": selection_stability, "feature_selection_frequency": selection_frequency,
    }
    for name, frame in result.items():
        frame.to_csv(folder / f"{name}.csv", index=False)
    return result
