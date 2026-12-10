"""Export the integrity checks and interpret the diagnostic outputs."""
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.portfolio import _tradability
from .replay import _fill_stock_budget


def run_execution_checks(run_dir):
    """Exercise the same trade guards and cap-constrained target rule as the replay."""
    security_ids = np.arange(5)
    arrays = {
        "open": np.array([[10., 10., np.nan, 10., 10.]]),
        "raw_open": np.array([[10., 10., np.nan, 11., 9.]]),
        "suspended": np.array([[False, True, False, False, False]]),
        "upper": np.array([[11., 11., 11., 11., 11.]]),
        "lower": np.array([[9., 9., 9., 9., 9.]]),
    }
    allowed, reasons = _tradability(security_ids, 0, "buy", arrays, np.zeros(5, bool), 1e-6)
    allowed_sell, reasons_sell = _tradability(security_ids, 0, "sell", arrays, np.zeros(5, bool), 1e-6)
    targets = _fill_stock_budget(pd.DataFrame({"target_weight": [.04] + [.015] * 24}), .05)
    observations = [
        ("observed_tradeable_stock", allowed[0] and allowed_sell[0]),
        ("documented_suspension_blocks_trade", not allowed[1] and reasons[1] == "explicit_suspension"),
        ("missing_open_blocks_trade", not allowed[2] and reasons[2] == "no_exact_open"),
        ("known_upper_limit_blocks_buy", not allowed[3] and reasons[3] == "opening_upper_limit"),
        ("known_lower_limit_blocks_sell", not allowed_sell[4] and reasons_sell[4] == "opening_lower_limit"),
        ("stock_budget_fully_allocated_under_cap", np.isclose(targets["target_weight"].sum(), 1)
         and targets["target_weight"].le(.05 + 1e-12).all()),
    ]
    checks = pd.DataFrame(observations, columns=["check", "passed"])
    folder = Path(run_dir) / "05_validation"
    folder.mkdir(exist_ok=True)
    checks.to_csv(folder / "execution_functional_checks.csv", index=False)
    if not checks["passed"].all():
        raise AssertionError("A stock target or execution functional check failed")
    return checks


def _format_percent(value):
    return f"{value:.2%}" if pd.notna(value) else "unavailable"


def write_report(cfg, run_dir, diagnostic, impact, rep, comparisons):
    root = Path(run_dir) / "report"
    root.mkdir(exist_ok=True)
    gate = diagnostic["gate_summary"]
    outage = impact["summary"].loc[lambda table: table["portfolio"].eq("RF_BASE")].iloc[0]
    table = comparisons["comparison"]
    selected = table.loc[table["period"].isin(["focal_outage", "later_period_retrospective", "full_history"])]
    repair = table.loc[table["experiment"].eq("repair_only")]
    outage_arms = repair.loc[repair["period"].eq("focal_outage")].set_index("arm")
    a0, a1 = outage_arms.loc["A0"], outage_arms.loc["A1"]
    restored = int(a0["engine_buy_gate_unavailable_sessions"] - a1["engine_buy_gate_unavailable_sessions"])
    a1_drawdown_change = a1["max_drawdown"] - a0["max_drawdown"]
    a1_return_change = a1["cumulative_return"] - a0["cumulative_return"]
    scores = rep["score_validation"]
    checkpoint_verified = not scores.empty and bool(scores["archived_score_parity"].all())
    later_start = pd.Timestamp(cfg["refit_diagnostic"]["later_evaluation_start"])
    signal_audit = rep["signal_audit"]
    later_triggers = signal_audit.loc[
        signal_audit["arm"].eq("A0") & signal_audit["coverage_repair_eligible"]
        & signal_audit["formation_date"].ge(later_start)]
    later_repairs = signal_audit.loc[
        signal_audit["changed_signal"] & signal_audit["formation_date"].ge(later_start)]
    body = [
        "# RF–RF V2 refit failure diagnostic", "",
        "## Coverage and persistence", "",
        f"The June 30, 2015 label gate admitted {gate['resolved_outcomes']:,} resolved outcomes "
        f"out of {gate['eligible_rows']:,} eligible stocks ({gate['coverage']:.6%}). "
        f"The required coverage was {gate['threshold']:.2%}. "
        f"An additional {gate['additional_outcomes_needed']:,} resolved outcomes would have reached the threshold.",
        "",
        f"The saved label engine recorded {gate['missing_entry_open']:,} missing entry opens "
        f"and {gate['missing_exit_open']:,} missing exit opens. "
        f"Of the exit gaps, {gate['missing_exit_stale_prior_close']:,} had a prior close older than "
        "the 20-calendar-day proxy limit. "
        "The stock-level audit distinguishes observed quote gaps, stale-price handling, and independently supported restrictions.",
        "",
        f"The cohort entered the mandatory training list at {gate['first_failure_formation']} and remained in it "
        f"for {gate['repeated_failures']} consecutive formations. The window dropped it before fitting on "
        f"{gate['resumed_formation']}. V2 requires the latest 12 calendar-mature cohorts, then checks every cohort "
        "before fitting either forest. An unavailable refit propagates through the empty target partition to the "
        "funded engine's sell-only reconciliation.",
        "",
        "## Observed execution", "",
        f"RF_BASE recorded {int(outage['unavailable_rf_sessions']):,} unavailable sessions, "
        f"{int(outage['outage_filled_buy_orders']):,} filled buy orders and "
        f"{int(outage['outage_filled_sell_orders']):,} filled sell orders. Cash changed from "
        f"{outage['pre_outage_cash_weight']:.2%} immediately before the outage to "
        f"{outage['last_outage_cash_weight']:.2%} on the last outage close. "
        "Use the cash bridge to separate executed cash flows from weighting effects caused by stock valuation.",
        "",
        "## Funded experiments", "",
        "| Study | Period | Policy | Return | Max drawdown | Mean stock weight |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in selected.itertuples(index=False):
        body.append(f"| {row.experiment} | {row.period} | {row.arm} | "
                    f"{_format_percent(row.cumulative_return)} | {_format_percent(row.max_drawdown)} | "
                    f"{_format_percent(row.mean_equity_weight)} |")
    body.extend([
        "",
        "A0 uses the original execution rule. A1 scores current data with the prior valid scoring state, "
        "which is checked against its archived scores before use. A2 omits a cohort rejected for coverage. "
        "A3 substitutes a deterministically selected earlier valid cohort. A4 reports gate sensitivity separately. "
        "Cohorts that originally failed the gate have no archived binary training labels.",
        "",
        "The stock-only study allocates a full target budget across the current RF picks when available. "
        "Otherwise it reallocates across still-eligible prior picks, with current eligible stocks as the "
        "contingency if those picks cannot absorb the budget under the stock cap. All four variants use the same "
        "rule. Realized equity reflects feasible fills. The analysis files also record the actual RF state "
        "separately from stock order authorization under the contingency.",
        "",
        "Outside the addressed branches, the repair-only replay reuses the original scores and target partitions. "
        "After a repaired trade, path-dependent holdings, capacity, fees and NAV can continue to differ. "
        "The recorded pre-branch parity checks test the period before any affected order.",
        "",
        "## Research decision", "",
        f"A1 changed the outage buy-gate availability by {restored:+,} sessions, cumulative return by "
        f"{a1_return_change * 100:+.2f} percentage points and maximum drawdown by "
        f"{a1_drawdown_change * 100:+.2f} percentage points versus A0 in the repair-only study.",
        "",
        ("A1 qualifies as the first operational candidate for further testing because the cached scores "
         "reconcile and the replay restored buy access." if checkpoint_verified and restored > 0 else
         "The A1 replay still needs score-parity and buy-availability evidence before operational testing."),
        "",
        "Compare current-feature coverage and model age with the A2 and A3 results. Use the other "
        "drawdown windows and the later period starting "
        f"{cfg['refit_diagnostic']['later_evaluation_start']}. Treat those later observations as retrospective, "
        "since the original historical sample was already available.",
        f"The later window contains {len(later_triggers):,} qualifying original refit failures and "
        f"{len(later_repairs):,} changed policy signals across the tested arms. "
        + ("With no later trigger, the later results measure carryover from earlier trades. "
           if later_triggers.empty else "")
        + "A prospective holdout remains open.",
        "",
        "The frozen evidence uses date-effective membership and vendor observations with unverified historical "
        "financial vintages, official suspension and limit files, and terminal outcomes. Changes in performance "
        "are conditional on the stored execution assumptions. Resolve the refit and execution failure policy "
        "before using these months as examples of when to change stock count.",
        "",
    ])
    output = root / "refit_failure_readout.md"
    output.write_text("\n".join(body), encoding="utf-8")
    return output
