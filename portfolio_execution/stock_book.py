"""Convert global V5 rankings to capped targets and reuse funded execution."""
from __future__ import annotations

from collections import Counter
from math import floor
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.cache import atomic_json
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel, write_month_partition
from portfolio_execution.equity_simulator.core.portfolio import (
    _calendar_and_codes,
    _industry_end,
    _load_cost_schedule,
    _terminal_events,
)
from portfolio_execution.equity_simulator.reference import TARGET_COLUMNS, _target_frame
from evaluation.drawdown.execution import _replay_arm
from portfolio_execution.grouped_books.pipeline import _execution_arrays


SCORE_COLUMNS = ["formation_date", "ts_code", "index_code", "score"]
SCHEDULE_KEYS = ["formation_date", "execution_date"]


def _portfolio_settings(cfg):
    target_count = cfg["v5"]["target_holdings"]
    industry_cap = float(cfg["v5"]["industry_weight_cap"])
    if isinstance(target_count, bool) or not isinstance(target_count, int) or target_count < 1:
        raise ValueError("v5.target_holdings must be a positive integer")
    if not np.isfinite(industry_cap) or not 0 < industry_cap <= 1:
        raise ValueError("v5.industry_weight_cap must be in (0, 1]")
    industry_count_cap = floor(industry_cap * target_count + 1e-12)
    if industry_count_cap < 1:
        raise ValueError("The industry cap must allow at least one equal-weight position")
    if cfg["portfolio"]["execution_lag_sessions"] != 1:
        raise ValueError("V5 uses next-session execution")
    return target_count, industry_cap, industry_count_cap


def _replay_endpoint(calendar, market, cfg):
    if not len(calendar):
        raise ValueError("The V5 market calendar is empty")
    endpoint = min(calendar[-1], _industry_end(market))
    if cfg["run"].get("end_date"):
        endpoint = min(endpoint, pd.Timestamp(cfg["run"]["end_date"]).normalize())
    return endpoint


def _effective_industries(membership, formation):
    active = membership.loc[
        membership["start_date"].le(formation)
        & (membership["end_date"].isna() | membership["end_date"].gt(formation)),
        ["ts_code", "index_code"],
    ]
    if active["ts_code"].duplicated().any():
        raise ValueError(f"Overlapping CITIC classification on {formation.date()}")
    return active.set_index("ts_code")["index_code"]


def _ranked_scores(frame, formation, industries, codes):
    if frame.empty:
        return frame
    if (not frame["formation_date"].eq(formation).all()
            or frame[["ts_code", "index_code"]].isna().any().any()
            or frame["ts_code"].duplicated().any()):
        raise ValueError(f"Invalid or duplicate model-score keys on {formation.date()}")
    value = pd.to_numeric(frame["score"], errors="raise").to_numpy(float, na_value=np.nan)
    if np.isinf(value).any() or ((value < 0) | (value > 1)).any():
        raise ValueError(f"Invalid positive-class scores on {formation.date()}")
    if not frame["ts_code"].isin(codes).all():
        raise ValueError(f"Model score lies outside the market axes on {formation.date()}")
    dated_industry = frame["ts_code"].map(industries)
    if dated_industry.isna().any() or not dated_industry.eq(frame["index_code"]).all():
        raise ValueError(f"Model scores disagree with dated CITIC membership on {formation.date()}")
    return frame.assign(score=value).loc[np.isfinite(value)].sort_values(
        ["score", "ts_code"], ascending=[False, True],
    )


def _select_targets(ranked, formation, execution, count, industry_count_cap):
    baskets = []
    by_industry = Counter()
    for ts_code, industry, score in ranked[["ts_code", "index_code", "score"]].itertuples(index=False, name=None):
        if by_industry[industry] == industry_count_cap:
            continue
        baskets.append(("RF_BASE", formation, execution, ts_code, industry, 1.0 / count, score, "score"))
        by_industry[industry] += 1
        if len(baskets) == count:
            break
    # The engine locates its funded sleeve by RF_BASE. Output folders and
    # schedules carry the public V5 arm name.
    return _target_frame(baskets)


def build_targets(scores, market, cfg, run_dir):
    """Write matched T+1 schedules with global stock ranks and a target industry cap."""
    if not scores:
        raise ValueError("No V5 scores were supplied")
    calendar, codes = _calendar_and_codes(market)
    endpoint = _replay_endpoint(calendar, market, cfg)
    months = next(iter(scores.values())).months
    if any(not panel.months.equals(months) for panel in scores.values()):
        raise ValueError("V5 comparison arms must share the monthly score calendar")
    count, industry_cap, industry_count_cap = _portfolio_settings(cfg)
    membership = market["membership"]
    start = pd.Timestamp(cfg["run"]["start_date"]).normalize()
    months = months[months <= endpoint]
    positions = calendar.get_indexer(months)
    if (positions < 0).any():
        raise ValueError("A V5 formation is absent from the stock calendar")

    root = Path(run_dir) / "targets"
    paths = {arm: {} for arm in scores}
    counts = {arm: {} for arm in scores}
    schedules = {arm: [] for arm in scores}
    industry_audit = []
    started = False
    for formation, position in zip(months, positions):
        if position + 1 >= len(calendar) or not start <= calendar[position + 1] <= endpoint:
            continue
        execution = calendar[position + 1]
        industries = _effective_industries(membership, formation)
        rankings = {
            arm: _ranked_scores(panel.read(formation, columns=SCORE_COLUMNS), formation, industries, codes)
            for arm, panel in scores.items()
        }
        # Use one starting NAV date across the arms. Keep every scheduled
        # formation thereafter, including months with no fresh causal fit.
        started = started or all(not ranking.empty for ranking in rankings.values())
        if not started:
            continue
        for arm, ranked in rankings.items():
            target = _select_targets(ranked, formation, execution, count, industry_count_cap)
            weights = target.groupby("index_code", observed=True)["target_weight"].sum()
            weight_sum = float(weights.sum())
            largest = float(weights.max()) if len(weights) else 0.0
            if len(target) > count or largest > industry_cap + 1e-12 or weight_sum > 1 + 1e-12:
                raise AssertionError(f"{arm} exceeded a funded target budget on {formation.date()}")
            success = not ranked.empty
            paths[arm][formation] = write_month_partition(root / arm, formation, target)
            counts[arm][formation] = len(target)
            schedules[arm].append({
                "portfolio": arm, "formation_date": formation, "execution_date": execution,
                "success": success,
                "reason": "target_underfill" if success and len(target) < count else (
                    "" if success else "no_fresh_score_sell_only"
                ),
                "scored_stocks": len(ranked), "requested_stocks": count, "target_stocks": len(target),
                "target_industries": len(weights), "max_target_industry_weight": largest,
                "industry_weight_cap": industry_cap, "max_names_per_industry": industry_count_cap,
                "target_weight_sum": weight_sum if success else np.nan,
                "target_cash_weight": max(0.0, 1.0 - weight_sum) if success else np.nan,
            })
            industry_audit.extend(
                {"portfolio": arm, "formation_date": formation, "execution_date": execution,
                 "index_code": industry, "target_weight": weight}
                for industry, weight in weights.items()
            )
    if not started:
        raise ValueError("No common finite V5 score month has a subsequent execution session")

    books = {}
    for arm in scores:
        schedule = pd.DataFrame(schedules[arm])
        panel = MonthlyPanel(paths[arm], counts[arm], columns=TARGET_COLUMNS)
        atomic_json(root / arm / "manifest.json", panel.manifest())
        schedule.to_csv(root / arm / "formation_schedule.csv", index=False)
        books[arm] = {"targets": panel, "schedule": schedule, "audit": schedule}
    pd.concat([book["audit"] for book in books.values()], ignore_index=True).to_csv(
        root / "target_audit.csv", index=False,
    )
    pd.DataFrame(industry_audit).to_csv(root / "target_industry_weights.csv", index=False)
    return books


def _verify_funded(daily, schedule, cfg):
    active = daily["formation_date"].map(schedule.set_index("formation_date")["success"])
    rebalances = daily.loc[daily["rebalance_scheduled"], ["trade_date", "rebalance_success"]]
    if (active.isna().any() or not active.eq(daily["rf_available"]).all()
            or not rebalances["trade_date"].reset_index(drop=True).equals(schedule["execution_date"])
            or not rebalances["rebalance_success"].reset_index(drop=True).equals(schedule["success"])
            or daily.loc[~daily["rf_available"], ["attempted_buys", "filled_buys"]].ne(0).any().any()):
        raise AssertionError("Funded trading did not respect the dated V5 score authorization")
    tolerance = np.maximum(float(cfg["execution"]["reconciliation_tolerance_cny"]), daily["nav_start"] * 1e-10)
    if (not np.isfinite(daily[["nav", "cash", "net_return", "nav_reconciliation_error_cny"]]).all().all()
            or (daily["cash"] < -1e-9).any() or (daily["nav"] <= 0).any()
            or (daily["nav_reconciliation_error_cny"].abs() > tolerance).any()
            or not np.allclose(daily["achieved_equity_weight_at_close"] + daily["cash_weight"], 1.0,
                               rtol=0, atol=1e-10)):
        raise AssertionError("The funded V5 portfolio did not reconcile")


def run_portfolios(books, market, cfg, run_dir):
    """Replay the original V2 funded engine on matched V5 stock target books."""
    if not books:
        raise ValueError("V5 requires at least one target book")
    root = Path(run_dir) / "portfolios"
    root.mkdir(parents=True, exist_ok=True)
    calendar, _ = _calendar_and_codes(market)
    endpoint = _replay_endpoint(calendar, market, cfg)
    reference = next(iter(books.values()))["schedule"].loc[:, SCHEDULE_KEYS]
    if any(not book["schedule"][SCHEDULE_KEYS].equals(reference) for book in books.values()):
        raise ValueError("Funded V5 comparisons require identical formation and execution calendars")
    initial_execution = reference["execution_date"].iloc[0]
    expected = pd.DataFrame({"trade_date": calendar[(calendar >= initial_execution) & (calendar <= endpoint)]})
    fees = _load_cost_schedule(cfg)
    terminals = _terminal_events(market, cfg)
    input_coverage = market["readiness"].loc[
        market["readiness"]["gate"].isin([
            "official_exchange_calendar", "daily_price_limits", "daily_suspensions",
            "corporate_actions_terminal_outcomes", "historical_cost_schedule",
        ])
    ]
    input_coverage.to_csv(root / "execution_source_coverage.csv", index=False)
    atomic_json(root / "execution_assumptions.json", {
        "unit": "funded adjusted-return units",
        "engine": "V2 funded, exposure multiplier 1",
        "dated_fee_rows": len(fees),
        "fee_assumptions": cfg["costs"],
        "terminal_event_rows": len(terminals),
        "terminal_policy": cfg["portfolio"]["terminal_policy"],
        "failed_refit_policy": cfg["portfolio"]["skipped_rebalance_policy"],
        "participation_cap": cfg["portfolio"]["liquidity_participation_cap"],
        "buy_retries": cfg["risk"].get("retry_buys", True),
        "first_execution_date": initial_execution,
        "last_mark_date": expected["trade_date"].iloc[-1],
        "trade_sessions": len(expected),
    })
    arrays = _execution_arrays(market)
    outputs = {}
    for arm, book in books.items():
        destination = root / arm
        destination.mkdir(exist_ok=True)
        daily, ledgers = _replay_arm(
            arm, cfg, destination, {"data": market, "saved_daily": expected}, book, arrays, fees, terminals,
        )
        _verify_funded(daily, book["schedule"], cfg)
        daily = daily.assign(realized_equity_weight=daily["achieved_equity_weight_at_close"])
        daily.to_parquet(destination / "daily.parquet", index=False)
        outputs[arm] = {**book, "daily": daily, "ledgers": ledgers}
    return outputs
