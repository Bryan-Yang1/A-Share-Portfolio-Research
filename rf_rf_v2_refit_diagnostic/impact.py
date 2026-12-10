"""Reconcile observed trades and cash during the archived RF refit outage."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


OUTAGE_START = pd.Timestamp("2015-09-01")
RECOVERY_START = pd.Timestamp("2016-09-01")
TRADE_COLUMNS = ["trade_date", "side", "notional_cny", "costs_cash"]
EVENT_COLUMNS = [
    "trade_date", "ts_code", "side", "event_type", "reason",
    "requested_notional_cny", "filled_notional_cny",
]
TERMINAL_CASH_EVENTS = ["terminal_settlement", "terminal_recovery_after_writeoff"]
UNFILLED_EVENTS = ["unfilled_order", "partially_filled_order"]
FLOW_COLUMNS = [
    "sell_proceeds_cny", "buy_outlays_cny", "trade_fees_cny",
    "cash_interest_cny", "terminal_cash_proceeds_cny",
]
WEIGHT_COLUMNS = [
    *(column.removesuffix("_cny") + "_weight_effect" for column in FLOW_COLUMNS),
    "stock_mark_weight_effect", "terminal_nav_weight_effect",
    "cash_interest_nav_weight_effect", "trade_fees_nav_weight_effect",
]


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_window(paths, columns, start, end):
    first, last = str(start.to_period("M")), str(end.to_period("M"))
    parts = [pd.read_parquet(path, columns=columns) for path in map(Path, paths)
             if first <= path.stem <= last]
    if not parts:
        return pd.DataFrame({column: pd.Series(dtype="datetime64[ns]" if column == "trade_date" else object)
                             for column in columns})
    frame = pd.concat(parts, ignore_index=True)
    return frame.loc[frame["trade_date"].between(start, end)].copy()


def _ledger_paths(inputs, arm, kind):
    if arm == "RF_BASE":
        return inputs["baseline_ledgers"][kind].paths
    folder = Path(inputs["drawdown_run"]) / "portfolios" / arm
    return _json(folder / f"{kind}_manifest.json")["paths"]


def _aligned(frame, values, index):
    return frame.groupby("trade_date")[values].sum().reindex(index, fill_value=0.0)


def _cash_bridge(daily, trades, events, initial_cash):
    """Keep funding flows and the change in the NAV denominator explicit."""
    index = daily.index
    buys, sells = (trades.loc[trades["side"].eq(side)] for side in ("buy", "sell"))
    blocked = events.loc[events["event_type"].eq("model_unavailable_buy_block")]
    unpriced = events.loc[events["reason"].eq("no_causal_target_mark")]
    terminal = events.loc[events["event_type"].isin(TERMINAL_CASH_EVENTS)]
    result = pd.DataFrame(index=index)
    result["cash_start_cny"] = daily["cash"].shift(fill_value=initial_cash)
    result["cash_end_cny"] = daily["cash"]
    result["sell_proceeds_cny"] = _aligned(sells, "notional_cny", index)
    result["buy_outlays_cny"] = -_aligned(buys, "notional_cny", index)
    result["trade_fees_cny"] = -_aligned(trades, "costs_cash", index)
    result["cash_interest_cny"] = daily["cash_interest"]
    result["terminal_cash_proceeds_cny"] = _aligned(terminal, "filled_notional_cny", index)
    result["cash_change_cny"] = result["cash_end_cny"] - result["cash_start_cny"]
    result["cash_reconciliation_error_cny"] = result["cash_change_cny"] - result[FLOW_COLUMNS].sum(axis=1)

    result["model_blocked_buy_requests"] = blocked.groupby("trade_date").size().reindex(index, fill_value=0)
    result["model_blocked_buy_notional_cny"] = _aligned(blocked, "requested_notional_cny", index)
    result["unpriced_buy_requests"] = unpriced.groupby("trade_date").size().reindex(index, fill_value=0)
    result["cash_weight_start"] = result["cash_start_cny"] / daily["nav_start"]
    result["cash_weight_end"] = daily["cash_weight"]
    result["cash_weight_change"] = result["cash_weight_end"] - result["cash_weight_start"]
    for column in FLOW_COLUMNS:
        result[column.removesuffix("_cny") + "_weight_effect"] = result[column] / daily["nav"]
    nav_pnl_multiplier = -result["cash_weight_start"] / daily["nav"]
    result["stock_mark_weight_effect"] = nav_pnl_multiplier * (daily["overnight_pnl"] + daily["intraday_pnl"])
    result["terminal_nav_weight_effect"] = nav_pnl_multiplier * daily["terminal_pnl"]
    result["cash_interest_nav_weight_effect"] = nav_pnl_multiplier * daily["cash_interest"]
    result["trade_fees_nav_weight_effect"] = nav_pnl_multiplier * -daily["costs_cash"]
    result["cash_weight_reconciliation_error"] = result["cash_weight_change"] - result[WEIGHT_COLUMNS].sum(axis=1)

    validation = {
        "cash balance": (result["cash_reconciliation_error_cny"], 0.0),
        "sale proceeds": (result["sell_proceeds_cny"], daily["sold_notional_cny"]),
        "buy outlays": (-result["buy_outlays_cny"], daily["bought_notional_cny"]),
        "costs": (-result["trade_fees_cny"], daily["costs_cash"]),
        "model-blocked buy notional": (
            result["model_blocked_buy_notional_cny"], daily["model_unavailability_buy_blocked_notional_cny"],
        ),
    }
    for name, (reconstructed, expected) in validation.items():
        if not np.allclose(reconstructed, expected, atol=0.05, rtol=1e-10):
            raise AssertionError(f"Archived execution failed {name} reconciliation")
    if not np.allclose(result["cash_weight_reconciliation_error"], 0, atol=1e-10):
        raise AssertionError("Archived execution failed cash-weight reconciliation")
    for side, subset in (("buy", buys), ("sell", sells)):
        counts = subset.groupby("trade_date").size().reindex(index, fill_value=0)
        if not np.array_equal(counts.to_numpy(), daily[f"filled_{side}s"].to_numpy()):
            raise AssertionError(f"Archived {side} trade counts differ from daily funded counts")
    return result


def _event_breakdown(events, arm):
    events = events.copy()
    events["month"] = events["trade_date"].dt.strftime("%Y-%m")
    events["unfilled_residual_notional_cny"] = (
        events["requested_notional_cny"] - events["filled_notional_cny"]
    ).clip(lower=0).where(events["event_type"].isin(UNFILLED_EVENTS), 0.0)
    result = (events.groupby(["month", "side", "event_type", "reason"], dropna=False, as_index=False)
              .agg(event_count=("ts_code", "size"),
                   requested_notional_cny=("requested_notional_cny", "sum"),
                   filled_notional_cny=("filled_notional_cny", "sum"),
                   unfilled_residual_notional_cny=("unfilled_residual_notional_cny", "sum")))
    result.insert(0, "portfolio", arm)
    return result


def _monthly_portfolio(daily, refit, arm, outage_start, recovery_start):
    rows = []
    for month, values in daily.groupby(daily.index.to_period("M"), sort=True):
        first, last = values.iloc[0], values.iloc[-1]
        rebalance = values.loc[values["rebalance_scheduled"]]
        if len(rebalance) != 1:
            raise ValueError(f"Expected one monthly schedule row for {arm} in {month}")
        event_date = rebalance.index[0]
        recorded = refit.loc[event_date]
        rf_available_at_rebalance = bool(rebalance.iloc[0]["rf_available"])
        if rf_available_at_rebalance != bool(recorded["success"]):
            raise AssertionError(f"Saved refit and execution availability disagree for {arm} in {month}")
        phase = "before_outage" if event_date < outage_start else (
            "outage" if event_date < recovery_start else "after_refit_recovery")
        metrics = {
            "portfolio": arm, "month": str(month), "outage_phase": phase,
            "formation_date": recorded["formation_date"], "execution_date": event_date,
            "refit_succeeded": bool(recorded["success"]), "refit_status": recorded["status_y"],
            "refit_reason": recorded["reason"], "n_predictions": recorded["n_predictions"],
            "scheduled_rebalance_succeeded": bool(rebalance.iloc[0]["rebalance_success"]),
            "sessions": len(values), "days_rf_available": int(values["rf_available"].sum()),
            "fresh_target_stock_count": int(rebalance.iloc[0]["target_stocks"]) if rf_available_at_rebalance else 0,
            "active_target_stock_count": int(rebalance.iloc[0]["target_stocks"]),
            "stocks_at_rebalance_close": int(rebalance.iloc[0]["stock_count"]),
            "month_end_stock_count": int(last["stock_count"]),
            "month_end_held_target_count": int(last["held_target_stocks"]),
            "cash_weight_start": float(first["cash_weight_start"]),
            "rebalance_close_cash_weight": float(rebalance.iloc[0]["cash_weight"]),
            "month_end_cash_weight": float(last["cash_weight"]),
            "mean_cash_weight": float(values["cash_weight"].mean()),
            "month_end_equity_weight": float(last["achieved_equity_weight_at_close"]),
            "mean_equity_weight": float(values["achieved_equity_weight_at_close"].mean()),
            "mean_baseline_planned_cash_weight": float(values["baseline_planned_cash_weight"].mean()),
            "target_cash_weight_at_rebalance": float(rebalance.iloc[0]["target_cash_weight"]),
            "month_end_desired_cash_weight": float(last["desired_cash_weight"]),
            "month_end_execution_cash_gap": float(last["execution_tracking_cash_gap_weight"]),
            "month_end_stale_exposure_weight": float(last["stale_exposure_weight"]),
            "month_end_outstanding_sell_count": int(last["outstanding_sell_count"]),
            "month_end_outstanding_sell_value_cny": float(last["outstanding_sell_value"]),
            "nav_start_cny": float(first["nav_start"]),
            "nav_end_cny": float(last["nav"]),
            "stock_mark_pnl_cny": float(values[["overnight_pnl", "intraday_pnl"]].sum().sum()),
            "terminal_nav_pnl_cny": float(values["terminal_pnl"].sum()),
            "monthly_net_return": float(last["nav"] / first["nav_start"] - 1),
            "monthly_one_way_turnover": float(values["turnover_one_way"].sum()),
        }
        sums = ["cash_change_cny", "cash_weight_change", "cash_reconciliation_error_cny",
                "cash_weight_reconciliation_error", "model_blocked_buy_requests",
                "model_blocked_buy_notional_cny", "unpriced_buy_requests", *FLOW_COLUMNS, *WEIGHT_COLUMNS]
        metrics.update(values[sums].sum().to_dict())
        for side, verb in (("buy", "bought"), ("sell", "sold")):
            metrics.update({
                f"attempted_{side}_orders": int(values[f"attempted_{side}s"].sum()),
                f"filled_{side}_orders": int(values[f"filled_{side}s"].sum()),
                f"fully_unfilled_{side}_orders": int(values[f"unfilled_{side}_count"].sum()),
                f"partially_filled_{side}_orders": int(values[f"partially_filled_{side}_count"].sum()),
                f"attempted_{side}_notional_cny": float(
                    (values[f"{verb}_notional_cny"] + values[f"unfilled_{side}_notional_cny"]).sum()),
                f"filled_{side}_notional_cny": float(values[f"{verb}_notional_cny"].sum()),
                f"unfilled_{side}_notional_cny": float(values[f"unfilled_{side}_notional_cny"].sum()),
            })
        rows.append(metrics)
    return pd.DataFrame(rows)


def _validate_monthly(monthly, exclusions, archived_cash, archived_events):
    # The drawdown diagnostic exports are an independent check on the raw-ledger read.
    keys = ["portfolio", "month"]
    columns = ["mean_cash_weight", "month_end_cash_weight", "mean_baseline_planned_cash_weight",
               "month_end_stock_count", "days_rf_available", "sessions"]
    pair = monthly.merge(archived_cash[keys + columns], on=keys, how="left", validate="one_to_one",
                         suffixes=("", "_archive"))
    for column in columns:
        if not np.allclose(pair[column], pair[f"{column}_archive"], atol=1e-10, rtol=1e-10):
            raise AssertionError(f"Archived cash audit differs for {column}")
    keys += ["side", "event_type", "reason"]
    columns = ["event_count", "requested_notional_cny", "filled_notional_cny"]
    archived_events = archived_events.fillna({"side": "", "reason": ""})
    pair = exclusions.merge(archived_events, on=keys, how="outer", validate="one_to_one",
                            suffixes=("", "_archive"), indicator=True)
    if not pair["_merge"].eq("both").all():
        raise AssertionError("Archived execution event groups differ from the detailed ledgers")
    for column in columns:
        if not np.allclose(pair[column], pair[f"{column}_archive"], atol=0.05, rtol=1e-10):
            raise AssertionError(f"Archived execution event audit differs for {column}")


def _write_plot(daily, monthly, outage_start, recovery_start, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    chart, axes = plt.subplots(2, 1, figsize=(13, 8), layout="constrained")
    for arm, group in daily.groupby("portfolio", sort=False):
        baseline = arm == "RF_BASE"
        axes[0].plot(group.index, group["achieved_equity_weight_at_close"], label=arm,
                     linewidth=2.2 if baseline else 1.1, alpha=1.0 if baseline else 0.78)
    axes[0].axvspan(outage_start, recovery_start, color="#c77c24", alpha=0.11)
    axes[0].set(title="Actual equity exposure during the refit outage", ylabel="Share of NAV")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(loc="best", ncols=3, fontsize=8)
    base = monthly.loc[monthly["portfolio"].eq("RF_BASE")].set_index("month")
    weight = pd.DataFrame({
        "Sale proceeds": base["sell_proceeds_weight_effect"],
        "Buy outlays": base["buy_outlays_weight_effect"],
        "Stock marks": base["stock_mark_weight_effect"],
        "Fees, interest and terminal items": base[
            [name for name in WEIGHT_COLUMNS if name.startswith(("trade_fees", "cash_interest", "terminal_"))]
        ].sum(axis=1),
    })
    weight.plot.bar(stacked=True, ax=axes[1], width=0.77, color=["#2e8b70", "#607da8", "#b76248", "#706188"])
    axes[1].plot(np.arange(len(base)), base["cash_weight_change"], "ko", markersize=3, label="Net change")
    axes[1].axhline(0, color="#333333", linewidth=0.7)
    axes[1].set(title="RF_BASE monthly cash-weight bridge", ylabel="Change in NAV share", xlabel="")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(ncols=3, fontsize=8)
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
    chart.savefig(output, dpi=150)
    plt.close(chart)


def run_execution_impact(inputs, cfg, run_dir):
    """Audit the historical executions from the completed drawdown investigation."""
    output = Path(run_dir) / "03_execution_audit"
    output.mkdir(parents=True, exist_ok=True)
    archived = Path(inputs["drawdown_run"])
    portfolio_folder = archived / "portfolios"
    start, end = pd.Timestamp("2015-08-01"), pd.Timestamp("2016-09-30")
    refit = pd.read_csv(archived / "rf_formation_and_refit_audit.csv",
                        parse_dates=["formation_date", "execution_date"]).set_index("execution_date")
    failure_dates = refit.loc[start:end].index[~refit.loc[start:end, "success"]]
    if len(failure_dates) != 12:
        raise ValueError("Expected twelve failed historical formations in the August 2015–September 2016 audit")
    outage_start = failure_dates[0]
    recovery_start = refit.loc[refit.index > failure_dates[-1]].index[0]
    if (outage_start != OUTAGE_START or recovery_start != RECOVERY_START
            or not bool(refit.loc[recovery_start, "success"])):
        raise ValueError("The recorded failed-refit execution boundaries differ from the target episode")
    dataset = pd.read_parquet(portfolio_folder / "daily.parquet")
    dataset = dataset.loc[dataset["trade_date"] <= end]
    arms = dataset["portfolio"].drop_duplicates()
    daily, monthly, exclusions, summaries = [], [], [], []
    for arm in arms:
        all_days = dataset.loc[dataset["portfolio"].eq(arm)].set_index("trade_date").sort_index()
        values = all_days.loc[start:end].copy()
        prior = all_days.loc[all_days.index < start].iloc[-1]
        trades = _read_window(_ledger_paths(inputs, arm, "trades"), TRADE_COLUMNS, start, end)
        events = _read_window(_ledger_paths(inputs, arm, "events"), EVENT_COLUMNS, start, end)
        bridge = _cash_bridge(values, trades, events, float(prior["cash"]))
        values = values.join(bridge)
        if arm == "RF_BASE":
            source_daily = inputs["saved_daily"].set_index("trade_date").loc[start:end]
            pd.testing.assert_index_equal(values.index, source_daily.index)
            for column in ("nav", "cash", "net_return"):
                if not np.allclose(values[column], source_daily[column], atol=1e-8, rtol=1e-10):
                    raise AssertionError(f"Saved RF_BASE {column} differs from the original V2 daily ledger")
        monthly.append(_monthly_portfolio(values, refit, arm, outage_start, recovery_start))
        exclusions.append(_event_breakdown(events, arm))
        unavailable = values.loc[(values.index >= outage_start) & (values.index < recovery_start)]
        first, last = unavailable.iloc[0], unavailable.iloc[-1]
        summaries.append({
            "portfolio": arm, "first_failed_execution": outage_start, "first_successful_execution": recovery_start,
            "unavailable_rf_sessions": int((~unavailable["rf_available"]).sum()),
            "outage_net_return": float(last["nav"] / first["nav_start"] - 1),
            "mean_realized_equity_weight": float(unavailable["achieved_equity_weight_at_close"].mean()),
            "pre_outage_cash_weight": float(first["cash_weight_start"]),
            "first_failed_execution_cash_weight": float(first["cash_weight"]),
            "last_outage_cash_weight": float(last["cash_weight"]),
            "first_successful_execution_cash_weight": float(values.loc[recovery_start, "cash_weight"]),
            "outage_filled_buy_orders": int(unavailable["filled_buys"].sum()),
            "outage_filled_sell_orders": int(unavailable["filled_sells"].sum()),
            "outage_model_blocked_buy_requests": int(unavailable["model_blocked_buy_requests"].sum()),
            "outage_model_blocked_buy_notional_cny": float(unavailable["model_blocked_buy_notional_cny"].sum()),
            "outage_sell_proceeds_cny": float(unavailable["sell_proceeds_cny"].sum()),
            "outage_costs_cny": float(-unavailable["trade_fees_cny"].sum()),
            "outage_cash_change_cny": float(unavailable["cash_change_cny"].sum()),
            "outage_mark_weight_effect": float(unavailable["stock_mark_weight_effect"].sum()),
            "outage_cash_reconciliation_max_error_cny": float(unavailable["cash_reconciliation_error_cny"].abs().max()),
        })
        daily.append(values)

    monthly = pd.concat(monthly, ignore_index=True)
    exclusions = pd.concat(exclusions, ignore_index=True)
    daily = pd.concat(daily)
    summary = pd.DataFrame(summaries)
    if summary["outage_filled_buy_orders"].ne(0).any():
        raise AssertionError("An unavailable RF arm recorded a filled buy during the historical outage")
    archived_cash = pd.read_csv(portfolio_folder / "monthly_cash_and_breadth.csv")
    archived_events = pd.read_csv(portfolio_folder / "monthly_execution_events.csv")
    coverage = pd.read_csv(portfolio_folder / "monthly_order_data_coverage.csv")
    _validate_monthly(
        monthly, exclusions, archived_cash, archived_events.loc[archived_events["month"].between("2015-08", "2016-09")],
    )
    coverage = coverage.loc[coverage["month"].between("2015-08", "2016-09")].copy()
    monthly = monthly.merge(
        coverage.groupby(["portfolio", "month"], as_index=False)[
            ["observed_open_count", "missing_open_count", "known_limit_boundary_count", "explicit_suspension_flag_count"]
        ].sum(), on=["portfolio", "month"], how="left", validate="one_to_one",
    )
    breakdown_path = output / "execution_failure_impact.csv"
    monthly.to_csv(breakdown_path, index=False)
    daily.sort_values(["portfolio", "trade_date"]).to_csv(output / "daily_cash_bridge.csv")
    exclusions.to_csv(output / "execution_exclusions.csv", index=False)
    coverage.to_csv(output / "order_data_coverage.csv", index=False)
    summary.to_csv(output / "outage_summary.csv", index=False)
    figure = output / "equity_exposure_and_cash_bridge.png"
    _write_plot(daily, monthly, outage_start, recovery_start, figure)
    (output / "execution_accounting.md").write_text(
        "# Execution accounting and evidence\n\n"
        "Each month is joined by the scheduled execution date to the prior formation and its recorded refit result. "
        "Fresh targets and the active prior target book are reported separately when a refit failed. "
        "Order counts are requests per security and session, so repeated retries can appear more than once. "
        "Attempted and filled order counts follow the daily engine ledger. Model-blocked and "
        "unpriced buy requests are separately counted in the event ledger.\n\n"
        "The cash balance changes by filled sale proceeds, filled buy outlays, trading costs, interest and documented terminal proceeds. "
        "The cash-weight bridge scales actual flows by closing NAV, then apportions the denominator movement "
        "to stock marks, terminal P&L, interest and costs. The effects add to the observed weight change. "
        "Blocked or unfilled amounts are order exposure in the audit. They have no booked cash movement or standalone causal return interpretation.\n\n"
        "Observed opening quotes, explicit suspension flags, and known limit boundaries are counted separately. "
        "The frozen run records missing opening quotes without assigning a cause. "
        "Authoritative historical suspension records, price limits, and the dated cost schedule remain unverified. "
        "Report the impact of a repair through the matched counterfactual comparison.\n",
        encoding="utf-8",
    )
    return {"monthly": monthly, "daily_cash_bridge": daily, "exclusions": exclusions,
            "order_coverage": coverage, "summary": summary, "figure": figure}
