"""Replay frozen V2 target changes using identical funded execution."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.cache import atomic_json
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel, read_months, write_month_partition
from portfolio_execution.equity_simulator.core.portfolio import _load_cost_schedule, _terminal_events
from portfolio_execution.equity_simulator.reference import TARGET_COLUMNS, _target_frame, build_alpha_targets
from evaluation.drawdown.diagnostics import _seeded_nav, drawdown_episodes
from evaluation.drawdown.execution import _execution_arrays, _normalize_daily_dates, _replay_arm


ARMS = ("A0", "A1", "A2", "A3")
CALENDAR_KEYS = ["formation_date", "execution_date"]


def _new_targets(arm, signal, inputs, cfg, folder):
    """Use the original selector only where a previously failed signal is repaired."""
    original = inputs["baseline"]
    schedule = original["schedule"].copy()
    fallback = signal["refit_audit"].loc[
        signal["refit_audit"]["success"].fillna(False)
        & signal["refit_audit"]["formation_date"].isin(schedule.loc[~schedule["success"], "formation_date"])
    ]
    origins = inputs["alpha"]["predictions"]
    live_dates = schedule.loc[schedule["success"], "formation_date"]
    keys = ["formation_date", "ts_code"]
    cols = keys + ["score", "score_all_features"]
    for frame in (origins, signal["predictions"]):
        if frame.duplicated(keys).any():
            raise ValueError(f"Duplicate stock scores in {arm}")
    fixed_scores = origins.loc[origins["formation_date"].isin(live_dates), cols]
    normal_scores = signal["predictions"].loc[signal["predictions"]["formation_date"].isin(live_dates), cols]
    pd.testing.assert_frame_equal(normal_scores.sort_values(keys).reset_index(drop=True),
                                  fixed_scores.sort_values(keys).reset_index(drop=True), check_dtype=False)
    if fallback.empty:
        return original
    repair_cfg = deepcopy(cfg)
    repair_cfg.pop("_cache", None)
    repair_cfg["refit_policy_target_arm"] = arm
    repaired = build_alpha_targets(inputs["data"], {
        **signal, "refit_audit": fallback,
        "predictions": signal["predictions"].loc[
            signal["predictions"]["formation_date"].isin(fallback["formation_date"])],
    }, repair_cfg, folder)
    modified = repaired["schedule"].set_index("formation_date")
    if not modified["success"].all():
        raise ValueError(f"Some scored fallback formations in {arm} did not produce valid targets")
    schedule = schedule.set_index("formation_date")
    schedule.loc[modified.index, modified.columns] = modified
    schedule = schedule.reset_index().loc[:, original["schedule"].columns]
    before, after = original["targets"], repaired["targets"]
    counts = {**before.row_counts, **after.row_counts}
    panel = MonthlyPanel({**before.paths, **after.paths}, counts, columns=TARGET_COLUMNS)
    return {"targets": panel, "schedule": schedule}


def _fill_stock_budget(frame, cap):
    """Proportionally scale positive targets up to the common stock cap."""
    weights = frame["target_weight"].to_numpy(dtype=float)
    if len(weights) * cap < 1 - 1e-12 or (weights <= 0).any():
        raise ValueError("Stock budget requires enough positive targets under the common cap")
    room = np.ones(len(weights), dtype=bool)
    final = np.zeros(len(weights))
    while room.any():
        proposed = weights[room] * ((1.0 - final.sum()) / weights[room].sum())
        capped = proposed > cap
        if not capped.any():
            final[room] = proposed
            break
        positions = np.flatnonzero(room)[capped]
        final[positions] = cap
        room[positions] = False
    if not np.isclose(final.sum(), 1.0, rtol=0, atol=1e-12):
        raise AssertionError("Long-only stock budgets do not sum to one")
    return frame.assign(target_weight=final)


def _fully_invested(targets, inputs, cfg, folder):
    """Apply one common stock-only budget rule to every model policy."""
    cap = float(cfg["portfolio"]["max_stock_target_weight"])
    paths, counts, audit = {}, {}, []
    schedule = targets["schedule"].copy()
    panel = targets["targets"]
    previous_target = _target_frame()
    for row in schedule.itertuples(index=False):
        formation = row.formation_date
        selected = panel.read(formation)
        identities = read_months(inputs["alpha"]["panel"], formation,
                                  columns=["formation_date", "ts_code", "index_code", "eligible"])
        eligible = identities.loc[identities["eligible"].fillna(False),
                                  ["ts_code", "index_code"]].set_index("ts_code")
        if not selected.empty:
            previous_target = selected
            rule = "scale_current_rf_targets"
        else:
            selected = previous_target.loc[previous_target["ts_code"].isin(eligible.index)].copy()
            if not selected.empty:
                selected["index_code"] = selected["ts_code"].map(eligible["index_code"])
                selected["formation_date"], selected["execution_date"] = formation, row.execution_date
                selected["score"], selected["score_source"] = np.nan, "previous_target_eligible"
            rule = "scale_previous_rf_targets_still_eligible"
        if len(selected) * cap < 1 - 1e-12:
            count = len(eligible)
            if count * cap < 1 - 1e-12:
                raise ValueError(f"Too few eligible stocks to fund equity under the stock cap on {formation.date()}")
            equal_weight = 1.0 / count
            selected = _target_frame({
                "portfolio": "RF_BASE", "formation_date": formation, "execution_date": row.execution_date,
                "ts_code": code, "index_code": industry, "target_weight": equal_weight,
                "score": np.nan, "score_source": "eligible_stock_contingency",
            } for code, industry in eligible["index_code"].items())
            rule = "equal_weight_current_eligible_stocks"
        selected = _fill_stock_budget(selected, cap)
        paths[formation] = write_month_partition(folder, formation, selected)
        counts[formation] = len(selected)
        position = schedule["formation_date"].eq(formation)
        schedule.loc[position, ["success", "status", "reason"]] = [True, "ready", ""]
        schedule.loc[position, ["target_stocks", "target_weight_sum", "target_cash_weight", "cash_industry_slots"]] = [
            len(selected), 1.0, 0.0, 0]
        audit.append({"formation_date": formation, "execution_date": row.execution_date,
                      "rf_signal_available": row.success, "stock_order_authorized": True, "rule": rule,
                      "target_count": len(selected), "target_equity_weight": selected["target_weight"].sum()})
    panel = MonthlyPanel(paths, counts, columns=TARGET_COLUMNS)
    atomic_json(folder / "manifest.json", panel.manifest())
    pd.DataFrame(audit).to_csv(folder / "stock_budget_audit.csv", index=False)
    return {"targets": panel, "schedule": schedule}


def _range_metrics(daily, dates, name, arm, experiment, calendar):
    sampled = daily.loc[daily["trade_date"].isin(dates)].sort_values("trade_date")
    if sampled.empty:
        return {"experiment": experiment, "arm": arm, "period": name, "sessions": 0, "status": "no_observations"}
    net = sampled.set_index("trade_date")["net_return"]
    nav = _seeded_nav(sampled, calendar)
    episodes = drawdown_episodes(nav)
    main = episodes.iloc[0] if not episodes.empty else {}
    cumulative = float(np.prod(1 + net) - 1)
    daily_vol = net.std()
    record = {
        "experiment": experiment, "arm": arm, "period": name, "status": "funded",
        "start_date": net.index[0], "end_date": net.index[-1], "sessions": len(net),
        "cumulative_return": cumulative, "annualized_return_252": (1 + cumulative) ** (252 / len(net)) - 1,
        "annualized_volatility_252": daily_vol * np.sqrt(252),
        "sharpe_zero_cash_rate": net.mean() / daily_vol * np.sqrt(252) if daily_vol > 0 else np.nan,
        "max_drawdown": main.get("depth", 0.0), "peak_date": main.get("peak_date"),
        "trough_date": main.get("trough_date"), "recovery_date": main.get("recovery_date"),
        "observed_end_date": main.get("observed_end_date"),
        "trough_to_recovery_sessions": main.get("trough_to_recovery_sessions"),
        "mean_equity_weight": sampled["achieved_equity_weight_at_close"].mean(),
        "mean_cash_weight": sampled["cash_weight"].mean(), "max_cash_weight": sampled["cash_weight"].max(),
        "mean_holdings": sampled["stock_count"].mean(),
        "annualized_one_way_turnover": sampled["turnover_one_way"].mean() * 252,
        "trading_costs_cny": sampled["costs_cash"].sum(),
        "engine_buy_gate_unavailable_sessions": int((~sampled["rf_available"]).sum()),
        "skipped_rebalances": int((sampled["rebalance_scheduled"] & ~sampled["rebalance_success"]).sum()),
    }
    for name in ("attempted_buys", "filled_buys", "unfilled_buy_count", "attempted_sells", "filled_sells",
                 "unfilled_sell_count", "model_unavailability_buy_blocked_notional_cny"):
        record[name] = sampled[name].sum()
    return record


def _focal_outage(inputs):
    schedule = inputs["baseline"]["schedule"]
    first = schedule.loc[schedule["formation_date"].eq(pd.Timestamp("2015-08-31")), "execution_date"].item()
    resumed = schedule.loc[schedule["formation_date"].eq(pd.Timestamp("2016-08-31")), "execution_date"].item()
    return first, resumed


def _comparison_periods(inputs, cfg):
    observed = pd.DatetimeIndex(inputs["saved_daily"]["trade_date"])
    first, resumed = _focal_outage(inputs)
    periods = {
        "full_history": observed,
        "focal_outage": observed[(observed >= first) & (observed < resumed)],
        "pre_outage": observed[observed < first],
        "later_period_retrospective": observed[observed >= cfg["refit_diagnostic"]["later_evaluation_start"]],
    }
    archived = pd.read_csv(Path(inputs["drawdown_run"]) / "reconstruction" / "five_largest_drawdowns.csv")
    for episode in archived.itertuples(index=False):
        name = f"baseline_{episode.episode_id}_peak_to_trough"
        periods[name] = observed[(observed > episode.peak_date) & (observed <= episode.trough_date)]
    return periods


def _figure(results, folder, first, resumed):
    path = folder / "nav_drawdown_and_exposure.png"
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), layout="constrained", sharex="col")
    for col, (experiment, arms) in enumerate(results.items()):
        for arm, daily in arms.items():
            dates = daily["trade_date"]
            nav = daily["nav"]
            axes[0, col].plot(dates, nav / daily["nav_start"].iloc[0], label=arm)
            axes[1, col].plot(dates, nav / nav.cummax().clip(lower=daily["nav_start"].iloc[0]) - 1)
            axes[2, col].plot(dates, daily["achieved_equity_weight_at_close"])
        axes[0, col].set_title(experiment.replace("_", " ").title())
        axes[0, col].legend()
        for row in range(3):
            axes[row, col].axvspan(first, resumed, color="0.65", alpha=0.18)
            axes[row, col].grid(alpha=0.15)
    if "stock_only_full_target" not in results:
        for ax in axes[:, 1]:
            ax.set_visible(False)
    for row, text in enumerate(("NAV, initial = 1", "Drawdown", "Realized stock weight")):
        axes[row, 0].set_ylabel(text)
        if row > 0:
            for ax in axes[row]:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _validate_replay(inputs, targets, outputs):
    """Verify isolation before the first changed target and the funded calendar."""
    saved = _normalize_daily_dates(inputs["saved_daily"])
    keys = ["trade_date", "nav", "net_return", "cash", "costs_cash", "stock_count", "turnover_one_way"]
    checks = []
    for arm, daily in outputs.items():
        original = inputs["baseline"]["schedule"]
        active = targets[arm]["schedule"]
        pd.testing.assert_frame_equal(original[CALENDAR_KEYS], active[CALENDAR_KEYS], check_dtype=False)
        changed = original["success"].ne(active["success"])
        boundary = active.loc[changed, "execution_date"].min()
        before = daily["trade_date"] < boundary if pd.notna(boundary) else daily["trade_date"].notna()
        pd.testing.assert_frame_equal(daily.loc[before, keys], saved.loc[before, keys],
                                      check_dtype=False, rtol=1e-12, atol=0.001)
        for field in ("nav", "net_return", "cash_weight"):
            if not np.isfinite(daily[field]).all():
                raise AssertionError(f"{arm} produced a non-finite {field}")
        if ((daily["cash_weight"] < -1e-9) | (daily["achieved_equity_weight_at_close"] > 1 + 1e-9)).any():
            raise AssertionError(f"{arm} violates the long-only funded budget")
        checks.append({"arm": arm, "first_repaired_execution": boundary,
                       "pre_branch_parity": True, "pre_branch_sessions": int(before.sum()),
                       "changed_formation_count": int(changed.sum())})
    return pd.DataFrame(checks)


def _monthly_execution(results, books, policy_audit):
    frames = []
    repair_formations = policy_audit.loc[policy_audit["changed_signal"]]
    for experiment, arms in results.items():
        for arm, daily in arms.items():
            targets = books[experiment][arm]["schedule"][["formation_date", "success"]].copy()
            targets["formation_date"] = pd.to_datetime(targets["formation_date"])
            repaired = repair_formations.loc[repair_formations["arm"].eq(arm), "formation_date"]
            targets["repair_signal_used"] = targets["formation_date"].isin(repaired)
            frame = _normalize_daily_dates(daily).merge(
                targets.rename(columns={"success": "rf_signal_available"}), on="formation_date",
                how="left", validate="many_to_one",
            )
            if frame["rf_signal_available"].isna().any():
                raise AssertionError(f"{experiment} {arm} has funded sessions without an RF state")
            guards = frame["rf_available"].eq(frame["rf_signal_available"])
            if experiment == "repair_only" and not guards.all():
                raise AssertionError(f"{arm} RF state disagrees with the funded buy gate")
            frame["month"] = frame["trade_date"].dt.to_period("M").astype(str)
            monthly = frame.groupby("month", sort=False).agg(
                sessions=("trade_date", "size"),
                net_return=("net_return", lambda returns: (1 + returns).prod() - 1),
                mean_equity_weight=("achieved_equity_weight_at_close", "mean"),
                month_end_equity_weight=("achieved_equity_weight_at_close", "last"),
                mean_cash_weight=("cash_weight", "mean"),
                month_end_cash_weight=("cash_weight", "last"),
                mean_stock_count=("stock_count", "mean"),
                month_end_stock_count=("stock_count", "last"),
                one_way_turnover=("turnover_one_way", "sum"),
                trading_costs_cny=("costs_cash", "sum"),
                filled_buy_orders=("filled_buys", "sum"),
                filled_sell_orders=("filled_sells", "sum"),
                rf_signal_available_sessions=("rf_signal_available", "sum"),
                repair_signal_sessions=("repair_signal_used", "sum"),
                engine_buy_gate_available_sessions=("rf_available", "sum"),
            ).reset_index()
            frames.append(monthly.assign(experiment=experiment, arm=arm))
    return pd.concat(frames, ignore_index=True)


def run_counterfactuals(inputs, cfg, run_dir, repairs):
    folder = Path(run_dir) / "04_counterfactual_replays"
    folder.mkdir(exist_ok=True)
    source, data = inputs["saved_daily"], inputs["data"]
    arrays = _execution_arrays(data)
    fees, terminals = _load_cost_schedule(cfg), _terminal_events(data, cfg)
    all_targets = {"A0": inputs["baseline"]}
    for arm in (arm for arm in ARMS[1:] if arm in repairs["signals"]):
        location = folder / "repair_only" / arm
        location.mkdir(parents=True, exist_ok=True)
        all_targets[arm] = _new_targets(arm, repairs["signals"][arm], inputs, cfg, location)
    books = {"repair_only": all_targets}
    if cfg["refit_diagnostic"]["run_fully_invested"]:
        books["stock_only_full_target"] = {
            arm: _fully_invested(target, inputs, cfg, folder / "stock_only_full_target" / arm / "targets")
            for arm, target in all_targets.items()
        }
    results = {}
    for experiment, arms in books.items():
        results[experiment] = {}
        for arm, target in arms.items():
            location = folder / experiment / arm
            location.mkdir(parents=True, exist_ok=True)
            if experiment == "repair_only" and target is inputs["baseline"]:
                daily = source.assign(portfolio=arm)
            else:
                daily, _ = _replay_arm(f"{experiment}_{arm}", cfg, location, inputs, target, arrays, fees, terminals)
                daily = daily.assign(portfolio=arm)
            _normalize_daily_dates(daily).to_parquet(location / "daily.parquet", index=False)
            results[experiment][arm] = daily
            target["schedule"].to_csv(location / "formation_schedule.csv", index=False)
    parity = _validate_replay(inputs, all_targets, results["repair_only"])
    validation = Path(run_dir) / "05_validation"
    validation.mkdir(exist_ok=True)
    parity.to_csv(validation / "repair_only_parity.csv", index=False)
    periods = _comparison_periods(inputs, cfg)
    comparison = pd.DataFrame(
        _range_metrics(daily, dates, period, arm, experiment, data["calendar"])
        for experiment, arms in results.items() for arm, daily in arms.items()
        for period, dates in periods.items()
    )
    a4 = pd.DataFrame([{"experiment": "gate_sensitivity", "arm": "A4", "period": "threshold_grid",
                        "status": "gate_only_see_sensitivity_table"}])
    comparison = pd.concat([comparison, a4], ignore_index=True)
    comparison.to_csv(folder / "repair_experiment_comparison.csv", index=False)
    monthly = _monthly_execution(results, {study: all_targets for study in books}, repairs["signal_audit"])
    monthly.to_csv(folder / "repair_monthly_execution.csv", index=False)
    first, resumed = _focal_outage(inputs)
    figure = _figure(results, folder, first, resumed)
    return {"comparison": comparison, "monthly": monthly, "parity": parity,
            "figure": figure, "results": results}
