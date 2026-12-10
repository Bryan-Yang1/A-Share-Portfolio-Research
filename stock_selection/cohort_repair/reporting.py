"""Evaluate V4 reliability and economics without selecting by historical returns."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from portfolio_execution.equity_simulator.core.cache import atomic_json
from evaluation.drawdown.attribution import benchmark_daily
from evaluation.drawdown.diagnostics import _sample_beta, _seeded_nav, drawdown_episodes


OUTAGE = (pd.Timestamp("2015-09-01"), pd.Timestamp("2016-08-31"))
LATER = pd.Timestamp("2017-01-01")
ORIGINAL_PEAK = pd.Timestamp("2015-06-12")
ORIGINAL_TROUGH = pd.Timestamp("2018-10-18")
RECENT_EPISODE = (pd.Timestamp("2023-11-24"), pd.Timestamp("2024-02-07"))
RECENT_YEARS = (pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-31"))
LABEL_FIELDS = ["ts_code", "index_code", "target_entry_at", "target_exit_at",
                "label_available_at", "label", "forward_return", "return_status"]
PRIMARY_CONTRASTS = (
    ("stock_budget_and_contingency", "V4_B0", "V2_A0"),
    ("shortened_window", "V4_A2", "V4_B0"),
    ("earlier_substitution", "V4_A3", "V4_B0"),
    ("earlier_substitution_vs_shortened_window", "V4_A3", "V4_A2"),
    ("last_good_after_shortened_window", "V4_A2_A1", "V4_A2"),
    ("last_good_after_earlier_substitution", "V4_A3_A1", "V4_A3"),
)


def _correlation(score, realized):
    complete = score.notna() & realized.notna()
    if complete.sum() < 10 or score[complete].nunique() < 2 or realized[complete].nunique() < 2:
        return np.nan
    return score[complete].rank().corr(realized[complete].rank())


def _rank_diagnostics(inputs, training, folder):
    industry_open = inputs["data"]["industry"]["open"]
    labels = inputs["labels"]
    cutoff = inputs["saved_daily"]["trade_date"].max().normalize() + pd.Timedelta(hours=16)
    # Several arms make identical forecasts. Read each label cohort once, and
    # evaluate each distinct forecast only once on the same dated observations.
    groups = {}
    for arm, signal in training["signals"].items():
        forecasts = signal["predictions"]
        key = id(forecasts)
        if key not in groups:
            groups[key] = ([], forecasts[["formation_date", "ts_code", "score"]].groupby("formation_date", sort=True))
        groups[key][0].append(arm)
    metrics, reasons = [], []
    dates = sorted({date for _, grouped in groups.values() for date in grouped.groups})
    for date in dates:
        observed = labels.read(date, columns=LABEL_FIELDS)
        if observed["ts_code"].duplicated().any():
            raise ValueError(f"Duplicate label identities on {date.date()}")
        horizon = observed[["target_entry_at", "target_exit_at"]].drop_duplicates()
        if len(horizon) > 1:
            raise ValueError(f"Conflicting label horizons on {date.date()}")
        entry, exit_at = (pd.Timestamp(value) for value in horizon.iloc[0]) if len(horizon) else (pd.NaT, pd.NaT)
        mature = pd.notna(entry) and pd.notna(exit_at) and entry < exit_at <= cutoff
        final = observed["label_available_at"].le(cutoff) & np.isfinite(observed["forward_return"])
        observed = observed.assign(
            resolved_return=observed["forward_return"].where(mature & final),
            available_label=observed["label"].where(mature & final),
        )
        if mature:
            prices = industry_open.reindex([entry.normalize(), exit_at.normalize()])
            opening, closing = prices.iloc[0], prices.iloc[1]
            open_return = closing.where(np.isfinite(closing) & closing.gt(0)).div(
                opening.where(np.isfinite(opening) & opening.gt(0))).sub(1)
            observed["industry_relative_return"] = observed["resolved_return"].sub(
                observed["index_code"].map(open_return))
        else:
            observed["industry_relative_return"] = np.nan
        for arms, grouped in groups.values():
            if date not in grouped.groups:
                continue
            scores = grouped.get_group(date)
            frame = scores[["ts_code", "score"]].merge(observed, on="ts_code", how="left", validate="one_to_one")
            scored = np.isfinite(frame["score"])
            matched = frame.loc[scored]
            usable = matched["resolved_return"].notna()
            extreme = matched.loc[matched["available_label"].notna()]
            exact = matched.loc[matched["return_status"].eq("exact_adjusted_open_proxy")]
            auc = (roc_auc_score(extreme["available_label"].astype(int), extreme["score"])
                   if extreme["available_label"].nunique() == 2 else np.nan)
            record = {
                "formation_date": date, "target_entry_at": entry, "target_exit_at": exit_at,
                "complete_horizon": mature, "eligible_stocks": len(frame), "scored_stocks": len(matched),
                "score_coverage": len(matched) / len(frame) if len(frame) else np.nan,
                "resolved_scored_outcomes": int(usable.sum()),
                "scored_outcome_coverage": usable.mean() if len(matched) else np.nan,
                "industry_relative_stocks": matched["industry_relative_return"].count(),
                "exact_open_scored_outcomes": exact["resolved_return"].count(),
                "raw_rank_ic": _correlation(matched["score"], matched["resolved_return"]),
                "industry_relative_rank_ic": _correlation(matched["score"], matched["industry_relative_return"]),
                "exact_open_raw_rank_ic": _correlation(exact["score"], exact["resolved_return"]),
                "exact_open_industry_relative_rank_ic": _correlation(exact["score"], exact["industry_relative_return"]),
                "extreme_label_rows": len(extreme), "extreme_label_auc": auc,
            }
            metrics.extend({"arm": arm, **record} for arm in arms)
            statuses = matched["return_status"].fillna("missing_label_row").astype(str)
            if not mature:
                statuses = pd.Series("incomplete_historical_horizon", index=statuses.index)
            else:
                unreleased = np.isfinite(matched["forward_return"]) & ~matched["label_available_at"].le(cutoff)
                statuses = statuses.mask(unreleased, "outcome_not_available_by_evaluation_cutoff")
            missing = statuses.loc[~usable].value_counts().to_dict()
            if (~scored).any():
                missing["no_valid_score"] = int((~scored).sum())
            missing_industry = int((usable & matched["industry_relative_return"].isna()).sum())
            if missing_industry:
                missing["resolved_return_without_industry_open_pair"] = missing_industry
            reasons.extend({"arm": arm, "formation_date": date, "missing_reason": reason, "stocks": count}
                           for arm in arms for reason, count in missing.items())
    result = pd.DataFrame(metrics)
    result.to_csv(folder / "rank_ic.csv", index=False)
    pd.DataFrame(reasons, columns=["arm", "formation_date", "missing_reason", "stocks"]).to_csv(
        folder / "rank_ic_missingness.csv", index=False)
    return result


def _periods(observed):
    return {"full_common_history": observed,
            "2015_2016_outage": observed[observed.to_series().between(*OUTAGE).to_numpy()],
            "2015_2018_original_peak_to_trough": observed[(observed > ORIGINAL_PEAK) & (observed <= ORIGINAL_TROUGH)],
            "2023_2024_calendar_years": observed[observed.to_series().between(*RECENT_YEARS).to_numpy()],
            "2023_2024_drawdown": observed[observed.to_series().between(*RECENT_EPISODE).to_numpy()],
            "2017_onward_retrospective": observed[observed >= LATER]}


def _recovery_to_original_peak(nav, reference):
    """Use a fixed pre-drawdown NAV threshold and search from the original trough."""
    qualifying = nav.loc[(nav.index >= ORIGINAL_TROUGH) & (nav >= reference)]
    return qualifying.index[0] if len(qualifying) else pd.NaT


def _funded_metrics(frame, comparison, dates, calendar, market, ic):
    daily = frame.set_index("trade_date").loc[dates]
    year = 252
    net = daily["net_return"]
    cumulative = (1 + net).prod() - 1
    nav = _seeded_nav(daily.reset_index(), calendar)
    episodes = drawdown_episodes(nav)
    worst = episodes.iloc[0] if len(episodes) else {}
    std = net.std()
    return {
        "period": comparison, "sessions": len(daily), "cumulative_return": cumulative,
        "cagr_252": (1 + cumulative) ** (year / len(net)) - 1,
        "annualized_volatility": std * np.sqrt(year),
        "sharpe_zero_cash_rate": net.mean() / std * np.sqrt(year) if std > 0 else np.nan,
        "max_drawdown": worst.get("depth", 0.0),
        "peak_date": worst.get("peak_date"), "trough_date": worst.get("trough_date"),
        "recovery_date_within_window": worst.get("recovery_date"),
        "max_underwater_sessions": episodes["underwater_sessions"].max() if len(episodes) else 0,
        "market_beta_csi300": _sample_beta(net, market.reindex(dates)),
        "mean_realized_equity_weight": daily["achieved_equity_weight_at_close"].mean(),
        "mean_cash_weight": daily["cash_weight"].mean(), "max_cash_weight": daily["cash_weight"].max(),
        "first_session_cash_weight": daily["cash_weight"].iloc[0],
        "last_session_cash_weight": daily["cash_weight"].iloc[-1],
        "mean_holdings": daily["stock_count"].mean(),
        "annualized_one_way_turnover": daily["turnover_one_way"].mean() * year,
        "total_trading_cost_cny": daily["costs_cash"].sum(),
        "filled_buys": daily["filled_buys"].sum(), "filled_sells": daily["filled_sells"].sum(),
        "unfilled_buys": daily["unfilled_buy_count"].sum(), "unfilled_sells": daily["unfilled_sell_count"].sum(),
        "blocked_buy_notional_cny": daily["model_unavailability_buy_blocked_notional_cny"].sum(),
        "unfilled_buy_notional_cny": daily["unfilled_buy_notional_cny"].sum(),
        "unfilled_sell_notional_cny": daily["unfilled_sell_notional_cny"].sum(),
        "mean_raw_rank_ic": ic["raw_rank_ic"].mean(),
        "mean_industry_relative_rank_ic": ic["industry_relative_rank_ic"].mean(),
        "mean_extreme_label_auc": ic["extreme_label_auc"].mean(),
        "rank_ic_months": ic["raw_rank_ic"].count(), "auc_months": ic["extreme_label_auc"].count(),
    }


def _figure(by_arm, path, original_peak):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")
    for arm, frame in by_arm.items():
        if arm.endswith(("_AGE1", "_AGE2")):
            continue
        dates, nav = frame["trade_date"], frame["nav"]
        first = frame["nav_start"].iloc[0]
        (line,) = axes[0].plot(dates, nav / first, label=arm)
        color = line.get_color()
        axes[1].plot(dates, nav.div(nav.cummax().clip(lower=first)).sub(1), color=color)
        axes[2].plot(dates, frame["achieved_equity_weight_at_close"], color=color)
        recovery = _recovery_to_original_peak(frame.set_index("trade_date")["nav"], original_peak)
        if pd.notna(recovery):
            axes[0].scatter(recovery, frame.loc[dates.eq(recovery), "nav"].iloc[0] / first, color=color, s=18)
    first_nav = next(iter(by_arm.values()))["nav_start"].iloc[0]
    axes[0].axhline(original_peak / first_nav, color="0.45", ls=":", label="Original June 2015 peak")
    axes[0].legend(ncol=3)
    for i, label in enumerate(("NAV, initial capital = 1", "Drawdown", "Realized stock weight")):
        axes[i].set_ylabel(label)
        axes[i].axvspan(*OUTAGE, color="0.55", alpha=.15)
        axes[i].grid(alpha=.2)
        if i:
            axes[i].yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(path, dpi=145)
    plt.close(fig)


def _contrasts(comparison):
    metrics = ["fresh_fit_formations", "rf_unavailable_formations", "last_good_formations",
               "stock_contingency_formations", "mean_forecast_coverage", "mean_realized_equity_weight",
               "cumulative_return", "cagr_252", "max_drawdown", "mean_raw_rank_ic",
               "mean_industry_relative_rank_ic", "annualized_one_way_turnover", "total_trading_cost_cny"]
    rows = []
    for intervention, arm, control in PRIMARY_CONTRASTS:
        left, right = (comparison.loc[comparison["arm"].eq(name)].set_index("period") for name in (arm, control))
        for period, row in left[metrics].subtract(right[metrics]).iterrows():
            rows.append({"intervention": intervention, "arm": arm, "control": control, "period": period,
                         **{f"delta_{key}": value for key, value in row.items()}})
    return pd.DataFrame(rows)


def run_evaluation(inputs, cfg, run_dir, training, targets, replays):
    root = Path(run_dir)
    folder = root / "audits"
    original = inputs["saved_daily"].set_index("trade_date").sort_index()
    observed = pd.DatetimeIndex(original.index)
    original_peak = original.loc[ORIGINAL_PEAK, "nav"]
    calendar = inputs["data"]["calendar"]
    market = benchmark_daily(inputs, cfg)["market_return"]
    ranks = _rank_diagnostics(inputs, training, folder)
    states = training["model_state_audit"].merge(
        inputs["baseline"]["schedule"][["formation_date", "execution_date"]],
        on="formation_date", how="left", validate="many_to_one")
    budgets = targets["audit"]
    rows, episodes = [], []
    for arm, daily in replays["by_arm"].items():
        daily = daily.sort_values("trade_date")
        if not pd.DatetimeIndex(daily["trade_date"]).equals(observed):
            raise ValueError(f"{arm} differs from the original V2 funded calendar")
        arm_ic = ranks.loc[ranks["arm"].eq(arm)]
        arm_states = states.loc[states["arm"].eq(arm)].sort_values("execution_date")
        arm_budgets = budgets.loc[budgets["arm"].eq(arm)]
        last_outage = arm_states.loc[arm_states["execution_date"].between(*OUTAGE)]
        first_outage = last_outage.loc[~last_outage["model_authorizes_rf_orders"], "execution_date"].min()
        first_available = arm_states.loc[
            arm_states["execution_date"].gt(first_outage) & arm_states["model_authorizes_rf_orders"],
            "execution_date"].min()
        outage_sessions = (int(((observed >= first_outage) & (observed < first_available)).sum())
                           if pd.notna(first_available) else 0 if pd.isna(first_outage) else np.nan)
        recovery = _recovery_to_original_peak(daily.set_index("trade_date")["nav"], original_peak)
        recovery_sessions = int(((observed > ORIGINAL_PEAK) & (observed <= recovery)).sum()) if pd.notna(recovery) else np.nan
        episode = drawdown_episodes(_seeded_nav(daily, calendar))
        episodes.append(episode.assign(arm=arm))
        for period, dates in _periods(observed).items():
            if dates.empty:
                continue
            ic = arm_ic.loc[arm_ic["target_entry_at"].dt.normalize().isin(dates)]
            decisions = arm_states.loc[arm_states["execution_date"].isin(dates)]
            target = arm_budgets.loc[arm_budgets["execution_date"].isin(dates)]
            funded_period = daily.loc[daily["trade_date"].isin(dates)]
            attempted = target["budget_attempted"]
            before = daily.loc[daily["trade_date"].lt(dates[0]), "cash_weight"]
            rows.append({"arm": arm, **_funded_metrics(daily, period, dates, calendar, market, ic),
                         "cohort_policy": cfg["v4"]["arms"][arm]["cohort_policy"],
                         "model_fallback": cfg["v4"]["arms"][arm]["model_fallback"],
                         "model_fallback_age_cap_months": cfg["v4"]["arms"][arm]["max_age_months"],
                         "target_budget_policy": cfg["v4"]["arms"][arm]["target_budget"],
                         "fresh_fit_formations": int(decisions["model_status"].eq("FRESH_FIT").sum()),
                         "last_good_formations": int(decisions["model_status"].eq("LAST_GOOD_CURRENT_FEATURES").sum()),
                         "rf_unavailable_formations": int((~decisions["model_authorizes_rf_orders"]).sum()),
                         "days_with_qualified_rf": int(funded_period["model_authorizes_rf_orders"].sum()),
                         "days_with_last_good_rf": int(funded_period["model_status"].eq("LAST_GOOD_CURRENT_FEATURES").sum()),
                         "mean_forecast_coverage": decisions["score_coverage"].mean(),
                         "oldest_last_good_information_months": decisions.loc[
                             decisions["model_status"].eq("LAST_GOOD_CURRENT_FEATURES"), "effective_age_months"].max(),
                         "full_stock_target_formations": int(np.isclose(target["target_equity_weight"], 1).sum()),
                         "target_budget_attempted_formations": int(attempted.sum()),
                         "target_budget_infeasible_formations": int((attempted & ~target["budget_feasible"]).sum()),
                         "mean_authorized_target_equity_weight": target["target_equity_weight"].mean(),
                         "stock_contingency_formations": int(target["target_source"].str.endswith("_contingency").sum()),
                         "unauthorized_buy_orders": int(funded_period["unauthorized_buy_orders"].sum()),
                         "cash_weight_before_period": before.iloc[-1] if len(before) else np.nan,
                         "first_rf_unavailable_execution_in_2015_outage": first_outage,
                         "first_rf_restored_execution_after_unavailability": first_available,
                         "rf_unavailable_sessions_before_first_restoration": outage_sessions,
                         "original_peak_date": ORIGINAL_PEAK, "original_peak_nav_cny": original_peak,
                         "original_peak_recovery_from_full_series": recovery,
                         "original_peak_to_recovery_sessions": recovery_sessions})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(folder / "policy_comparison.csv", index=False)
    contrasts = _contrasts(comparison)
    contrasts.to_csv(folder / "policy_contrasts.csv", index=False)
    pd.concat(episodes, ignore_index=True).to_csv(folder / "drawdown_episodes.csv", index=False)
    figure = root / "figures" / "funded_nav_drawdown_and_stock_weight.png"
    _figure(replays["by_arm"], figure, original_peak)
    parity = training["score_parity"]
    score_checks = parity.loc[parity["check"].eq("frozen_v2_month")]
    reproduced = parity.loc[parity["check"].eq("scoring_checkpoint_reproduction")]
    scores_ok = (len(score_checks) == len(inputs["alpha"]["refit_audit"])
                 and score_checks["archived_score_parity"].eq(True).all()
                 and score_checks["monthly_artifact_compared"].eq(True).all()
                 and not reproduced.empty and reproduced["archived_score_parity"].eq(True).all())
    target_parity = targets["parity"]
    targets_ok = not target_parity.empty and target_parity["passed"].eq(True).all()
    authorization_consistent = (
        budgets["stock_orders_authorized"].eq(budgets["target_equity_weight"].notna()).all()
        and budgets.loc[budgets["target_budget"].eq("stock_only_full_target") & budgets["stock_orders_authorized"],
                        "target_equity_weight"].sub(1.0).abs().le(1e-12).all()
        and budgets["target_max_stock_weight"].dropna().le(cfg["portfolio"]["max_stock_target_weight"] + 1e-12).all()
    )
    qualified = pd.DataFrame([
        {"test": "dated_v2_scores_and_archived_model_checkpoint", "category": "parity",
         "status": "passed" if scores_ok else "failed",
         "detail": f"{len(score_checks)} monthly archived scores and {len(reproduced)} reconstructed scoring checkpoint(s)"},
        {"test": "v2_targets_schedule_and_v4_budget_caps", "category": "targets",
         "status": "passed" if targets_ok and authorization_consistent else "failed",
         "detail": "Original target and schedule identity, authorized V4 stock budget sums, and per-name caps"},
    ])
    return {"comparison": comparison, "contrasts": contrasts, "rank_ic": ranks, "figure": figure,
            "qualification": qualified}


def write_decision(cfg, run_dir, evaluation, validation, replay_checks):
    directory = Path(run_dir) / "report"
    audits = Path(run_dir) / "audits"
    path = directory / "V4_decision_log.md"
    funded = bool(replay_checks.get("qualification_passed", False))
    final_validation = pd.concat([validation, evaluation["qualification"], pd.DataFrame([{
        "test": "funded_parity_cash_nav_and_buy_authorization", "category": "funded",
        "status": "passed" if funded else "failed",
        "detail": "Original-ledger and pre-divergence checks plus per-session cash, NAV, and fill reconciliation",
    }])], ignore_index=True)
    final_validation.to_csv(audits / "validation_matrix.csv", index=False)
    passed = not validation.empty and final_validation["status"].eq("passed").all()
    candidate, reliability = None, {}
    if passed:
        scenarios = pd.read_csv(audits / "failure_injection_audit.csv")
        contenders = ("V4_A2_A1", "V4_A3_A1")
        for arm in contenders:
            config = cfg["v4"]["arms"][arm]
            tested = scenarios.loc[
                scenarios["cohort_policy"].eq(config["cohort_policy"])
                & scenarios["age_cap_months"].eq(config["max_age_months"])
            ]
            if tested.empty:
                raise ValueError(f"No prespecified failure-injection evidence for {arm}")
            reliability[arm] = {
                "dated_scenario_formations": len(tested),
                "model_unavailable": int((~tested["model_authorizes_rf_orders"]).sum()),
                "last_good_current_features": int(tested["model_status"].eq("LAST_GOOD_CURRENT_FEATURES").sum()),
                "fresh_fits": int(tested["model_status"].eq("FRESH_FIT").sum()),
            }
        # A2 is the earlier entry and simpler policy if both have the same
        # availability and fresh-fit counts. Neither rank uses historical returns.
        candidate = min(contenders, key=lambda arm: (
            reliability[arm]["model_unavailable"], reliability[arm]["last_good_current_features"]))
    comparison = evaluation["comparison"]
    result = comparison.loc[comparison["period"].eq("full_common_history")]
    original_outage = comparison.loc[
        comparison["period"].eq("2015_2016_outage") & comparison["arm"].eq("V2_A0")
    ].iloc[0]
    lines = [
        "# V4 decision log", "",
        f"Recorded {datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat()} (Asia/Shanghai).", "",
        (f"The historical replay and prespecified operational checks qualify under the frozen inputs. "
         f"`{candidate}` is frozen as the candidate for prospective evaluation." if passed else
         "One or more hard correctness checks failed. The experimental configuration is frozen and candidate selection is pending."),
        "",
    ]
    if candidate is not None:
        lines.extend([
            "The selection rule minimizes unavailable formations and use of the prior forest in the fixed "
            "coverage-fault scenarios. A2 takes precedence on a tie because its training date selection is simpler.",
            "",
            "| Prespecified scenario arm | Formations | RF unavailable | Last-good scoring | Fresh fits |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for arm, evidence in reliability.items():
            lines.append(f"| {arm} | {evidence['dated_scenario_formations']} | {evidence['model_unavailable']} | "
                         f"{evidence['last_good_current_features']} | {evidence['fresh_fits']} |")
        lines.append("")
    lines.extend([
        "| Arm | Annualized return | Max drawdown | Mean realized stock weight | Recovery to June 2015 peak |",
        "| --- | ---: | ---: | ---: | --- |",
    ])
    for row in result.itertuples(index=False):
        recovery = (str(pd.Timestamp(row.original_peak_recovery_from_full_series).date())
                    if pd.notna(row.original_peak_recovery_from_full_series) else "Unrecovered")
        lines.append(f"| {row.arm} | {row.cagr_252:.2%} | {row.max_drawdown:.2%} | "
                     f"{row.mean_realized_equity_weight:.2%} | {recovery} |")
    lines.extend([
        "", f"The original V2 control recorded {int(original_outage.filled_buys)} filled buys and "
        f"{int(original_outage.filled_sells)} filled sells during the 2015–16 outage. Its cash weight was "
        f"{original_outage.cash_weight_before_period:.2%} at the preceding close, "
        f"{original_outage.first_session_cash_weight:.2%} at the first outage close and "
        f"{original_outage.last_session_cash_weight:.2%} at the final outage close.", "",
        "The V2_A0 and V4_B0 contrast includes both the stock-budget and contingency changes. "
        "The A2 and A3 comparisons use the same stock-only mandate. The 2015–16 event and the post-2017 analysis "
        "are retrospective. The fault scenarios test operational behavior. An independent economic evaluation "
        "and forward qualification remain pending.", "",
        "The audit preserves the V2 label cutoff, features and funded execution assumptions. Dated external "
        "verification of the June 2015 missing observations, historical suspensions, price limits, financial vintages "
        "and terminal outcomes remains pending. Realized stock exposure reflects executable prices, capacity and costs.", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")
    atomic_json(directory / "config_v4_final.json", {
        "configuration_sha256": cfg["v4_configuration_sha256"],
        "source_sha256": cfg["v4_source_sha256"], "configuration": cfg,
        "correctness_checks_passed": bool(passed),
        "candidate_selection_status": "frozen_for_prospective_evaluation" if passed else "hard_gate_failed",
        "candidate_decision_basis": reliability,
        "operating_arm": candidate,
        "operating_policy": cfg["v4"]["arms"][candidate] if candidate else None,
        "prospective_economic_qualification": "pending",
    })
    return path
