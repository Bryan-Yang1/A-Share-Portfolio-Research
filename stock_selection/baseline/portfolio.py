"""Matched targets and an auditable, exploratory adjusted-return-unit ledger.

This is an HFQ adjusted-return-unit simulation, not a raw-share/corporate-action
ledger.  A carried mark can value a holding but can never supply an execution.
All execution capacity uses information known at the signal/previous close.
Imports have no side effects.  Neither public function runs on import.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import polars as pl

from .ledgers import ParquetLedger
from .cache import get_cache_context
from .panels import MonthlyPanel, read_months, write_month_partition


def _materialize_ledger(ledger, source_root, run_root):
    """Expose cached partitions in this run without loading their rows."""
    paths = []
    for value in ledger.paths:
        source = Path(value)
        target = Path(run_root) / source.relative_to(source_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
        paths.append(str(target.resolve()))
    return ParquetLedger(tuple(paths), len(ledger))




CONTROL_DEFINITIONS = {
    "C00": ("all", "all", "score"),
    "C10": ("industry_score", "all", "score"),
    "C01": ("all", "rf", "score"),
    "C11": ("industry_score", "rf", "score"),
    "RF_NO_SELECTION": ("industry_score", "rf", "score_all_features"),
    "ALWAYS_DIFFUSION": ("momentum_score", "rf", "score"),
    "ALWAYS_REVERSAL": ("reversal_score", "rf", "score"),
}


def _settings(cfg):
    p, e, c = cfg.get("portfolio", {}), cfg.get("execution", {}), cfg.get("costs", {})
    controls = list(p.get("controls", CONTROL_DEFINITIONS))
    unknown = set(controls).difference(CONTROL_DEFINITIONS)
    if unknown:
        raise ValueError(f"Unknown portfolio controls: {sorted(unknown)}")
    s = {
        "controls": controls,
        "top_k": int(p.get("selected_industries", cfg.get("industry", {}).get("top_k", 6))),
        "fraction": float(p.get("stock_fraction_within_industry", 0.20)),
        "min_sector": int(p.get("min_eligible_stocks_per_industry", 20)),
        "max_weight": float(p.get("max_stock_target_weight", 0.05)),
        "lag": int(p.get("execution_lag_sessions", 1)),
        "capital": float(p.get("initial_capital_cny", 10_000_000)),
        "adv_fraction": float(p.get("liquidity_participation_cap", 0.01)),
        "terminal_policy": p.get("terminal_policy", "zero_on_delist"),
        "skip_policy": p.get("skipped_rebalance_policy", "reconcile_last_targets_sells_only"),
        "cash_rate": float(p.get("cash_annual_rate", 0.0)),
        "shadow": bool(p.get("shadow_enabled", True)),
        "details": set(p.get("detail_portfolios", ["C11"])),
        "save_holdings": bool(p.get("save_daily_holdings", True)),
        "commission": float(c.get("commission_bps_per_side_assumption", 3.0)),
        "slippage": float(c.get("slippage_bps_per_side_assumption", 10.0)),
        "sell_tax": float(c.get("sell_tax_bps_assumption", 0.0)),
        "buy_tax": float(c.get("buy_tax_bps_assumption", 0.0)),
        "transfer": float(c.get("transfer_bps_per_side_assumption", 0.0)),
        "minimum_commission": float(c.get("minimum_commission_cny", 0.0)),
        "limit_tolerance": float(e.get("limit_tolerance", 1e-6)),
        "tolerance": float(e.get("reconciliation_tolerance_cny", 0.05)),
        "stale_days": int(e.get("stale_exposure_calendar_days", 20)),
    }
    if s["lag"] < 1 or s["top_k"] < 1 or s["min_sector"] < 1:
        raise ValueError("Execution lag, industry count and minimum industry size must be positive")
    if not 0 < s["fraction"] <= 1 or not 0 < s["max_weight"] <= 1:
        raise ValueError("Stock fraction and maximum stock target weight must be in (0, 1]")
    if s["capital"] <= 0 or s["adv_fraction"] <= 0 or s["cash_rate"] <= -1:
        raise ValueError("Capital/capacity must be positive and annual cash rate must exceed -1")
    if s["terminal_policy"] not in {"zero_on_delist", "carry_last_mark"}:
        raise ValueError("Unsupported terminal policy")
    if s["skip_policy"] not in {"reconcile_last_targets_sells_only", "retain_holdings_cancel_orders"}:
        raise ValueError("Unsupported skipped-rebalance policy")
    if any(s[k] < 0 for k in ["commission", "slippage", "sell_tax", "buy_tax", "transfer", "minimum_commission"]):
        raise ValueError("Assumed trading costs cannot be negative")
    if e.get("lot_rounding", False):
        raise ValueError("Lot rounding requires raw-share/corporate-action accounting; V1 uses adjusted units")
    if cfg.get("run", {}).get("mode", "exploratory") == "strict":
        raise ValueError("V1 adjusted-return-unit portfolio accounting is exploratory, not strict execution")
    return s


def _frame(obj, name, columns=None):
    out = obj.get(name)
    if out is None:
        return pd.DataFrame()
    if not isinstance(out, pd.DataFrame):
        if hasattr(out, "to_pandas"):
            out = out.to_pandas()
        else:
            out = pd.DataFrame(out)
    if columns is not None:
        out = out[[column for column in columns if column in out]]
    return out.copy()


def _dates(frame, column="formation_date"):
    frame[column] = pd.to_datetime(frame[column], errors="coerce").dt.normalize()
    if frame[column].isna().any():
        raise ValueError(f"Invalid {column} in input frame")
    return frame


def _calendar_and_codes(data):
    calendar = pd.DatetimeIndex(data["calendar"]).normalize()
    codes = pd.Index(data["codes"], dtype="str")
    if not calendar.is_monotonic_increasing or calendar.has_duplicates or codes.has_duplicates:
        raise ValueError("Market calendar and stock identifiers must be ordered and unique")
    return calendar, codes


def _industry_end(data, industry_monthly=None):
    for name in ["industry_end", "industry_last_date"]:
        if data.get(name) is not None:
            return pd.Timestamp(data[name]).normalize()
    for name in ["industry_daily", "industry_prices"]:
        obj = data.get(name)
        if isinstance(obj, pd.DataFrame) and len(obj):
            for col in ["trade_date", "date"]:
                if col in obj:
                    return pd.to_datetime(obj[col]).max().normalize()
            if isinstance(obj.index, pd.DatetimeIndex):
                return obj.index.max().normalize()
    # Data loading bounds the unified calendar to the last industry observation.
    return pd.DatetimeIndex(data["calendar"]).max().normalize()


def build_targets(data, feature_result, prediction_result, cfg, run_dir=None):
    """Freeze seven matched portfolios at each attempted formation close.

    All controls share the same eligible, finite-RF-score pool and common refit
    gate.  A top-six industry with fewer than the minimum eligible stocks keeps
    its budget in cash; there is no seventh-industry substitution.  The broad
    controls retain 1/N industry budgets even for an empty industry.

    Returns disk-backed monthly ``targets`` plus compact ``decisions`` and
    ``schedule`` DataFrames. In-memory input callers without a run directory
    retain the legacy DataFrame target return.
    Schedule rows include failed refits so the ledger can apply the same skipped
    rebalance policy to every control.  No portfolio returns are calculated here.
    """
    s = _settings(cfg)
    calendar, codes = _calendar_and_codes(data)
    panel = feature_result.get("panel")
    panel_columns = ["formation_date", "ts_code", "index_code", "eligible"]
    if panel is None:
        raise ValueError("Feature result requires a panel")
    if isinstance(panel, MonthlyPanel) and run_dir is None:
        raise ValueError("A run directory is required for disk-backed monthly portfolio targets")
    if not isinstance(panel, (MonthlyPanel, pd.DataFrame)):
        panel = _frame(feature_result, "panel", panel_columns)
    industry = _frame(feature_result, "industry_monthly")
    predictions = _frame(prediction_result, "predictions", ["formation_date", "ts_code", "score", "score_all_features"])
    refits = _frame(prediction_result, "refit_audit")
    for frame, required, label in [
        (panel, ["formation_date", "ts_code", "index_code", "eligible"], "panel"),
        (industry, ["formation_date", "index_code", "industry_score"], "industry_monthly"),
        (predictions, ["formation_date", "ts_code", "score"], "predictions"),
        (refits, ["formation_date"], "refit_audit"),
    ]:
        absent = set(required).difference(frame.columns)
        if absent:
            raise ValueError(f"{label} lacks {sorted(absent)}")
        if not isinstance(frame, MonthlyPanel):
            # Read only monthly identity columns below. Avoid normalizing or
            # copying a full raw factor/lineage panel here.
            if frame is not panel:
                _dates(frame)
    if predictions.duplicated(["formation_date", "ts_code"]).any():
        raise ValueError("Duplicate stock forecasts")
    if industry.duplicated(["formation_date", "index_code"]).any():
        raise ValueError("Duplicate industry scores")
    if refits.duplicated("formation_date").any():
        raise ValueError("Duplicate refit status at a formation date")
    if "success" not in refits:
        if "status" not in refits:
            raise ValueError("Refit audit requires success or status")
        refits["success"] = refits["status"].isin(["success", "reused"])
    industries = sorted(industry["index_code"].dropna().astype(str).unique())
    if not industries:
        raise ValueError("No covered industries")
    wanted = ["formation_date", "ts_code", "score"]
    if "score_all_features" in predictions:
        wanted.append("score_all_features")
    require_all_features = "RF_NO_SELECTION" in s["controls"]
    if require_all_features and "score_all_features" not in wanted:
        raise ValueError("RF_NO_SELECTION requires predictions.score_all_features")
    by_industry_date = {date: group for date, group in industry.groupby("formation_date", sort=False)}
    run = cfg.get("run", {})
    start = pd.Timestamp(run.get("start_date", "2012-01-01")).normalize()
    endpoint = _industry_end(data, industry)
    if run.get("end_date"):
        endpoint = min(endpoint, pd.Timestamp(run["end_date"]).normalize())
    targets, decisions, schedule = [], [], []
    target_paths, target_counts = {}, {}
    target_columns = ["portfolio", "formation_date", "execution_date", "ts_code", "index_code", "target_weight", "score", "score_source", "regime"]
    panel_dates = set(panel.months) if isinstance(panel, MonthlyPanel) else None
    for refit in refits.sort_values("formation_date").to_dict("records"):
        date = refit["formation_date"]
        if date > endpoint:
            continue
        loc = calendar.get_indexer([date])[0]
        if loc < 0:
            raise ValueError(f"Formation {date:%Y-%m-%d} is absent from the market calendar")
        execution_position = loc + s["lag"]
        if execution_position >= len(calendar) or calendar[execution_position] > endpoint:
            continue
        execution = calendar[execution_position]
        if execution < start:
            continue
        if panel_dates is None or date in panel_dates:
            month_panel = read_months(panel, [date], columns=panel_columns)
        else:
            month_panel = pd.DataFrame(columns=panel_columns)
        _dates(month_panel)
        if month_panel.duplicated(["formation_date", "ts_code"]).any():
            raise ValueError(f"One stock has multiple feature/membership rows at {date:%Y-%m-%d}")
        forecasts = predictions.loc[predictions["formation_date"].eq(date), wanted]
        month_pool = month_panel.merge(forecasts, on=["formation_date", "ts_code"], how="left", validate="one_to_one")
        month_pool["ts_code"] = month_pool["ts_code"].astype(str)
        month_pool["index_code"] = month_pool["index_code"].astype(str)
        month_pool["eligible"] = month_pool["eligible"].fillna(False).astype(bool)
        month_pool["score"] = pd.to_numeric(month_pool["score"], errors="coerce")
        scoreable = month_pool["eligible"] & np.isfinite(month_pool["score"])
        if require_all_features:
            month_pool["score_all_features"] = pd.to_numeric(month_pool["score_all_features"], errors="coerce")
            scoreable &= np.isfinite(month_pool["score_all_features"])
        month_pool = month_pool.loc[scoreable].copy()
        if month_pool["ts_code"].isin(codes).eq(False).any():
            raise ValueError("A scoreable stock is absent from the market arrays")
        month_targets = []
        month_industry = by_industry_date.get(date, pd.DataFrame(columns=industry.columns)).copy()
        month_industry["index_code"] = month_industry["index_code"].astype(str)
        common_reason = ""
        if not bool(refit.get("success", False)):
            common_reason = "failed_refit"
        elif month_pool.empty:
            common_reason = "no_common_scoreable_stocks"
        main_scores = pd.to_numeric(month_industry["industry_score"], errors="coerce")
        if not common_reason and np.isfinite(main_scores).sum() < s["top_k"]:
            common_reason = "insufficient_main_industry_scores"
        for portfolio in s["controls"]:
            industry_rule, stock_rule, score_column = CONTROL_DEFINITIONS[portfolio]
            reason = common_reason
            if industry_rule == "all":
                chosen = industries
            elif industry_rule not in month_industry:
                chosen, reason = [], reason or f"missing_{industry_rule}"
            else:
                ranks = month_industry[["index_code", industry_rule]].copy()
                ranks[industry_rule] = pd.to_numeric(ranks[industry_rule], errors="coerce")
                ranks = ranks.loc[np.isfinite(ranks[industry_rule])]
                ranks = ranks.sort_values([industry_rule, "index_code"], ascending=[False, True], kind="mergesort")
                chosen = ranks.head(s["top_k"])["index_code"].tolist()
                if len(chosen) < s["top_k"]:
                    reason = reason or f"insufficient_{industry_rule}"
            budget_count = len(industries) if industry_rule == "all" else s["top_k"]
            budget = 1.0 / budget_count
            target_sum, n_targets, n_cash_sectors = 0.0, 0, 0
            regime_values = month_industry.get("regime", pd.Series(dtype="str")).dropna().astype(str)
            regime = regime_values.iloc[0] if len(regime_values) else "unknown"
            for index_code in chosen:
                candidates = month_pool.loc[month_pool["index_code"].eq(index_code)].copy()
                number = len(candidates)
                stock_count, stock_weight, sector_status = 0, 0.0, "selected"
                if reason:
                    sector_status = "skipped_" + reason
                elif number < s["min_sector"]:
                    sector_status = "budget_in_cash_insufficient_stocks"
                    n_cash_sectors += 1
                else:
                    stock_count = number if stock_rule == "all" else int(np.ceil(s["fraction"] * number))
                    candidates = candidates.sort_values([score_column, "ts_code"], ascending=[False, True], kind="mergesort").head(stock_count)
                    stock_weight = min(budget / stock_count, s["max_weight"])
                    for stock in candidates.to_dict("records"):
                        month_targets.append({
                            "portfolio": portfolio, "formation_date": date, "execution_date": execution,
                            "ts_code": stock["ts_code"], "index_code": index_code,
                            "target_weight": stock_weight, "score": float(stock[score_column]),
                            "score_source": score_column, "regime": regime,
                        })
                    n_targets += stock_count
                    target_sum += stock_count * stock_weight
                industry_row = month_industry.loc[month_industry["index_code"].eq(index_code)]
                signal_value = np.nan if industry_rule == "all" or industry_row.empty else industry_row.iloc[0].get(industry_rule, np.nan)
                decisions.append({
                    "portfolio": portfolio, "formation_date": date, "execution_date": execution,
                    "index_code": index_code, "industry_rule": industry_rule, "industry_score": signal_value,
                    "eligible_scoreable_stocks": number, "target_stocks": stock_count,
                    "industry_budget": budget, "invested_target_budget": stock_count * stock_weight,
                    "residual_cash_budget": budget - stock_count * stock_weight,
                    "status": sector_status, "regime": regime,
                })
            schedule.append({
                "portfolio": portfolio, "formation_date": date, "execution_date": execution,
                "success": not bool(reason), "status": "ready" if not reason else "skipped",
                "reason": reason, "regime": regime, "common_scoreable_stocks": len(month_pool),
                "selected_industries": "|".join(chosen), "target_stocks": n_targets,
                "target_weight_sum": target_sum if not reason else np.nan,
                "target_cash_weight": 1 - target_sum if not reason else np.nan,
                "cash_industry_slots": n_cash_sectors,
            })
        month_frame = pd.DataFrame(month_targets, columns=target_columns)
        # Stable types also cover skipped months with zero target rows, so
        # projected lazy scans can combine successful and failed formations.
        for column in ["portfolio", "ts_code", "index_code", "score_source", "regime"]:
            month_frame[column] = month_frame[column].astype("string")
        for column in ["formation_date", "execution_date"]:
            month_frame[column] = pd.to_datetime(month_frame[column])
        for column in ["target_weight", "score"]:
            month_frame[column] = pd.to_numeric(month_frame[column]).astype(float)
        if not month_frame.empty:
            sums = month_frame.groupby(["portfolio", "formation_date"])["target_weight"].sum()
            if (sums > 1 + 1e-10).any() or (month_frame["target_weight"] > s["max_weight"] + 1e-10).any():
                raise AssertionError("Portfolio target budget/cap violation")
        if run_dir is not None:
            target_paths[date] = write_month_partition(Path(run_dir) / "portfolio_targets", date, month_frame)
            target_counts[date] = len(month_frame)
        else:
            targets.extend(month_targets)
        print(f"Targets {date:%Y-%m-%d}: {len(month_frame):,} positions across {len(s['controls'])} controls saved", flush=True)
        del month_targets, month_frame, month_panel, month_pool, forecasts
    result = {
        "targets": MonthlyPanel(target_paths, target_counts, columns=target_columns)
        if run_dir is not None else pd.DataFrame(targets, columns=target_columns),
        "decisions": pd.DataFrame(decisions), "schedule": pd.DataFrame(schedule),
    }
    if result["schedule"].empty:
        raise ValueError("No formation/execution dates fall within the configured period")
    if isinstance(result["targets"], MonthlyPanel):
        manifest_path = Path(run_dir) / "portfolio_targets_manifest.json"
        manifest_path.write_text(json.dumps(result["targets"].manifest(), indent=2), encoding="utf-8")
    return result


def _market_array(data, names, shape, default=None):
    for name in names:
        if name in data.get("market", {}):
            value = data["market"][name]
            break
        if name in data:
            value = data[name]
            break
    else:
        if default is None:
            raise ValueError(f"Missing required market array: {names}")
        return default
    values = value.to_numpy() if hasattr(value, "to_numpy") else np.asarray(value)
    if values.shape != shape:
        raise ValueError(f"Market array {names[0]} has shape {values.shape}; expected {shape}")
    return values


def _load_cost_schedule(cfg):
    root = Path(cfg.get("paths", {}).get("workspace", "."))
    configured = cfg.get("costs", {}).get("schedule_path") or cfg.get("paths", {}).get("dated_cost_schedule_required")
    if not configured:
        return pd.DataFrame()
    path = Path(configured)
    path = path if path.is_absolute() else root / path
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    date_col = next((c for c in ["effective_date", "start_date", "trade_date", "date"] if c in frame), None)
    if date_col is None:
        raise ValueError("Cost schedule requires effective_date")
    date_values = frame[date_col].astype("string").str.replace(r"\.0$", "", regex=True)
    frame["effective_date"] = pd.to_datetime(date_values, errors="coerce", format="mixed").dt.normalize()
    if frame["effective_date"].isna().any() or frame["effective_date"].duplicated().any():
        raise ValueError("Cost schedule has invalid/duplicate effective dates")
    allowed = {
        "commission_bps_per_side": "commission", "slippage_bps_per_side": "slippage",
        "sell_tax_bps": "sell_tax", "buy_tax_bps": "buy_tax",
        "transfer_bps_per_side": "transfer", "minimum_commission_cny": "minimum_commission",
    }
    if not set(allowed).intersection(frame.columns):
        raise ValueError("Cost schedule lacks recognized fee columns; see portfolio._load_cost_schedule")
    frame = frame.rename(columns={k: v for k, v in allowed.items() if k in frame})
    for col in allowed.values():
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
            if (frame[col].dropna() < 0).any():
                raise ValueError("Dated fee assumptions cannot be negative")
    return frame.sort_values("effective_date")


def _rates_for_day(date, s, schedule, shadow):
    keys = ["commission", "slippage", "sell_tax", "buy_tax", "transfer", "minimum_commission"]
    rates = {key: 0.0 if shadow else s[key] for key in keys}
    if not shadow and not schedule.empty:
        known = schedule.loc[schedule["effective_date"].le(date)]
        # Forward-fill fields across effective rows, never from a future row.
        if not known.empty:
            for key in keys:
                if key in known and known[key].notna().any():
                    rates[key] = float(known[key].dropna().iloc[-1])
    return rates


def _costs(notional, side, rates):
    positive = np.asarray(notional, dtype=float) > 0
    notional = np.asarray(notional, dtype=float)
    commission = np.where(positive, np.maximum(notional * rates["commission"] / 10000, rates["minimum_commission"]), 0.0)
    slippage = notional * rates["slippage"] / 10000
    taxes = notional * rates["sell_tax" if side == "sell" else "buy_tax"] / 10000
    transfer = notional * rates["transfer"] / 10000
    return commission, slippage, taxes, transfer


def _security_dates(data, codes):
    master = data.get("security_master")
    if master is None:
        master = pd.DataFrame(index=codes)
    elif not isinstance(master, pd.DataFrame):
        master = pd.DataFrame(master)
    else:
        master = master.copy()
    if "ts_code" in master:
        master = master.set_index("ts_code")
    master.index = master.index.astype(str)
    series = data.get("delisting_dates")
    if series is None:
        col = next((c for c in ["delisting_date", "delist_date"] if c in master), None)
        series = master[col] if col else pd.Series(pd.NaT, index=codes)
    if not isinstance(series, pd.Series):
        series = pd.Series(series, index=codes)
    series.index = series.index.astype(str)
    aligned = series.reindex(codes)
    if not pd.api.types.is_datetime64_any_dtype(aligned.dtype):
        aligned = aligned.astype("string").str.replace(r"\.0$", "", regex=True)
    return pd.to_datetime(aligned, errors="coerce", format="mixed").to_numpy(dtype="datetime64[ns]")


def _terminal_events(data, cfg):
    """Optional verified settlements expressed as recovery fraction, not raw shares.

    CSV columns: ts_code, effective_date, recovery_fraction.  A fraction of 0
    means writeoff; 1 returns the current carried mark in cash.  A nonzero
    fraction is an external assumption/evidence item and is exported as such.
    Raw cash per raw share cannot be applied to HFQ units without conversion.
    """
    supplied = data.get("terminal_events")
    if supplied is not None:
        frame = supplied.copy() if isinstance(supplied, pd.DataFrame) else pd.DataFrame(supplied)
    else:
        path = cfg.get("paths", {}).get("terminal_outcomes_optional")
        if not path:
            return pd.DataFrame()
        path = Path(path)
        path = path if path.is_absolute() else Path(cfg.get("paths", {}).get("workspace", ".")) / path
        if not path.is_file():
            return pd.DataFrame()
        frame = pd.read_csv(path)
    if not {"ts_code", "effective_date", "recovery_fraction"}.issubset(frame):
        raise ValueError("Terminal outcomes require ts_code,effective_date,recovery_fraction (adjusted-unit mark fraction)")
    date_values = frame["effective_date"].astype("string").str.replace(r"\.0$", "", regex=True)
    frame["effective_date"] = pd.to_datetime(date_values, errors="coerce", format="mixed").dt.normalize()
    frame["recovery_fraction"] = pd.to_numeric(frame["recovery_fraction"], errors="coerce")
    if frame[["effective_date", "recovery_fraction"]].isna().any().any() or (frame["recovery_fraction"] < 0).any():
        raise ValueError("Invalid terminal-outcome dates or recovery fractions")
    if frame["ts_code"].duplicated().any():
        raise ValueError("V1 supports one terminal settlement per stock; staged settlements need a raw ledger")
    return frame


def _tradability(indices, day, side, arrays, delisted, tolerance):
    prices = np.asarray(arrays["open"][day, indices], dtype=float)
    allowed = np.isfinite(prices) & (prices > 0)
    reason = np.full(len(indices), "", dtype=object)
    reason[~allowed] = "no_exact_open"
    suspended = np.asarray(arrays["suspended"][day, indices])
    # Missing status is not silently interpreted as an authoritative non-halt.
    if suspended.dtype.kind in {"b", "i", "u"}:
        is_suspended = suspended.astype(bool)
    else:
        is_suspended = pd.Series(suspended).fillna(False).astype(bool).to_numpy()
    reason[allowed & is_suspended] = "explicit_suspension"
    allowed &= ~is_suspended
    reason[allowed & delisted[indices]] = "on_or_after_delisting"
    allowed &= ~delisted[indices]
    raw = np.asarray(arrays["raw_open"][day, indices], dtype=float)
    boundary = np.asarray(arrays["upper" if side == "buy" else "lower"][day, indices], dtype=float)
    known_boundary = np.isfinite(boundary) & (boundary > 0)
    unknown_raw = known_boundary & (~np.isfinite(raw) | (raw <= 0))
    reason[allowed & unknown_raw] = "cannot_check_known_limit_without_raw_open"
    allowed &= ~unknown_raw
    at_boundary = raw >= boundary * (1 - tolerance) if side == "buy" else raw <= boundary * (1 + tolerance)
    at_boundary &= known_boundary
    reason[allowed & at_boundary] = "opening_upper_limit" if side == "buy" else "opening_lower_limit"
    allowed &= ~at_boundary
    return allowed, reason


def _aggregate_sector(rows, old_sectors, new_sectors, previous_value, end_value, overnight, intraday,
                      terminal, cost, previous_nav, nav, date, portfolio, cash_interest, cash):
    # Attribute the overnight leg to yesterday's target classification and the
    # intraday leg/cost to the classification frozen at the latest formation.
    active = (np.abs(previous_value) + np.abs(end_value) + np.abs(overnight) +
              np.abs(intraday) + np.abs(terminal) + np.abs(cost)) > 1e-12
    if active.any():
        indices = np.flatnonzero(active)
        temp = pd.DataFrame({
            "index_code": old_sectors[indices], "begin_value": previous_value[indices],
            "overnight_pnl": overnight[indices],
        }).groupby("index_code", dropna=False).sum()
        rest = pd.DataFrame({
            "index_code": new_sectors[indices], "end_value": end_value[indices],
            "intraday_pnl": intraday[indices], "terminal_pnl": terminal[indices], "costs_cash": cost[indices],
        }).groupby("index_code", dropna=False).sum()
        joined = temp.join(rest, how="outer").fillna(0.0)
        for code, record in joined.iterrows():
            record = record.to_dict()
            gross = record["overnight_pnl"] + record["intraday_pnl"] + record["terminal_pnl"]
            rows.append({
                "portfolio": portfolio, "trade_date": date, "date": date, "index_code": code,
                **record, "cash_interest": 0.0, "net_pnl": gross - record["costs_cash"],
                "return_contribution": (gross - record["costs_cash"]) / previous_nav,
                "begin_weight": record["begin_value"] / previous_nav,
                "end_weight": record["end_value"] / nav if nav > 0 else np.nan,
            })
    rows.append({
        "portfolio": portfolio, "trade_date": date, "date": date, "index_code": "CASH",
        "begin_value": previous_nav - previous_value.sum(), "end_value": cash,
        "overnight_pnl": 0.0, "intraday_pnl": 0.0, "terminal_pnl": 0.0,
        "costs_cash": 0.0, "cash_interest": cash_interest, "net_pnl": cash_interest,
        "return_contribution": cash_interest / previous_nav,
        "begin_weight": (previous_nav - previous_value.sum()) / previous_nav,
        "end_weight": cash / nav if nav > 0 else np.nan,
    })


def _simulate_one(name, data, target_result, cfg, s, arrays, fee_schedule, terminal_table, shadow=False, ledger_dir=None):
    calendar, codes = _calendar_and_codes(data)
    code_to_position = {code: i for i, code in enumerate(codes)}
    size = len(codes)
    schedule = target_result["schedule"].loc[target_result["schedule"]["portfolio"].eq(name)].copy()
    target_source = target_result["targets"]
    if isinstance(target_source, MonthlyPanel):
        targets_by_date = None
    else:
        target_frame = target_source.loc[target_source["portfolio"].eq(name)].copy()
        targets_by_date = {date: rows for date, rows in target_frame.groupby("execution_date", sort=False)}
    if schedule.empty:
        raise ValueError(f"No schedule for portfolio {name}")
    if schedule.duplicated("execution_date").any():
        raise ValueError("Two formations execute on the same date")
    schedule_by_date = {pd.Timestamp(r["execution_date"]): r for r in schedule.to_dict("records")}
    first = pd.Timestamp(schedule["execution_date"].min())
    endpoint = _industry_end(data)
    if cfg.get("run", {}).get("end_date"):
        endpoint = min(endpoint, pd.Timestamp(cfg["run"]["end_date"]).normalize())
    positions = np.flatnonzero((calendar >= first) & (calendar <= endpoint))
    if not len(positions):
        raise ValueError("No portfolio valuation dates")
    cash = s["capital"]
    units = np.zeros(size, dtype=float)
    pending_sells = np.zeros(size, dtype=float)
    target_weights = np.zeros(size, dtype=float)
    sector = np.full(size, "UNKNOWN", dtype=object)
    last_close = np.zeros(size, dtype=float)
    previous_nav = s["capital"]
    previous_date = calendar[positions[0] - 1] if positions[0] else calendar[positions[0]]
    last_formation = pd.NaT
    current_regime = "unknown"
    delist_dates = _security_dates(data, codes)
    terminal_done = np.zeros(size, dtype=bool)
    # Written-off claims remain an off-balance quantity so a later settlement
    # can be recognized on its effective date without knowing it in advance.
    terminal_claim_units = np.zeros(size, dtype=float)
    terminal_claim_mark = np.zeros(size, dtype=float)
    terminal_carry_mark = np.zeros(size, dtype=float)
    terminal_by_date = {}
    if not terminal_table.empty:
        for rec in terminal_table.to_dict("records"):
            if rec["ts_code"] in code_to_position:
                pos = calendar.searchsorted(pd.Timestamp(rec["effective_date"]))
                if pos < len(calendar):
                    terminal_by_date.setdefault(calendar[pos], []).append(rec)
    daily_rows, trades, holdings, stock_rows, sector_rows, events = [], [], [], [], [], []
    ledger_buffers = {"trades": trades, "holdings": holdings, "stock_pnl": stock_rows,
                      "sector_pnl": sector_rows, "events": events}
    ledger_paths = {key: [] for key in ledger_buffers}
    ledger_counts = {key: 0 for key in ledger_buffers}
    buffered_month = None
    ledger_started = time.perf_counter()

    def flush_ledgers(month):
        if ledger_dir is None or month is None:
            return
        for key, buffer in ledger_buffers.items():
            if not buffer:
                continue
            path = Path(ledger_dir) / key / f"portfolio={name}" / f"year={month.year}" / f"{month}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".parquet.tmp")
            pd.DataFrame.from_records(buffer).to_parquet(temporary, index=False)
            temporary.replace(path)
            ledger_paths[key].append(str(path.resolve()))
            ledger_counts[key] += len(buffer)
            buffer.clear()
        print(f"Portfolio {output_name}: saved through {month}; "
              f"{len(daily_rows):,} sessions ({(time.perf_counter() - ledger_started) / 60:.1f} min)", flush=True)
    detail = name in s["details"] and not shadow
    output_name = f"{name}_ZERO_COST_NO_CAPACITY" if shadow else name

    def event(day, pos, kind, reason, side="", requested=0.0, filled=0.0, outstanding=0.0):
        if not shadow:
            events.append({
                "portfolio": name, "trade_date": day, "date": day,
                "ts_code": codes[pos] if pos is not None else "", "index_code": sector[pos] if pos is not None else "",
                "event_type": kind, "reason": reason, "side": side,
                "requested_notional_cny": float(requested), "filled_notional_cny": float(filled),
                "outstanding_adjusted_units": float(outstanding), "formation_date": last_formation,
            })

    for day_position in positions:
        date = calendar[day_position]
        month = date.to_period("M")
        if buffered_month is not None and month != buffered_month:
            flush_ledgers(buffered_month)
        buffered_month = month
        before_units, old_sector = units.copy(), sector.copy()
        before_value = before_units * last_close
        open_raw = np.asarray(arrays["mark_open"][day_position], dtype=float)
        open_mark = np.where(np.isfinite(open_raw) & (open_raw > 0), open_raw, last_close)
        exact_open = np.asarray(arrays["open"][day_position], dtype=float)
        open_mark = np.where(np.isfinite(exact_open) & (exact_open > 0), exact_open, open_mark)
        close_raw = np.asarray(arrays["mark_close"][day_position], dtype=float)
        close_mark = np.where(np.isfinite(close_raw) & (close_raw > 0), close_raw, open_mark)
        day_terminal = (~pd.isna(delist_dates)) & (delist_dates <= date.to_datetime64())
        if s["terminal_policy"] == "carry_last_mark":
            newly_frozen = day_terminal & (units > 0) & (terminal_carry_mark <= 0)
            terminal_carry_mark[newly_frozen] = np.where(last_close[newly_frozen] > 0, last_close[newly_frozen], open_mark[newly_frozen])
            frozen = terminal_carry_mark > 0
            open_mark[frozen] = terminal_carry_mark[frozen]
            close_mark[frozen] = terminal_carry_mark[frozen]
        if ((before_units > 0) & ((open_mark <= 0) | ~np.isfinite(open_mark))).any():
            raise AssertionError("A held position lacks a causal valuation mark")
        overnight = before_units * (open_mark - last_close)
        cash_interest = cash * ((1 + s["cash_rate"]) ** ((date - previous_date).days / 365.0) - 1)
        cash += cash_interest
        terminal = np.zeros(size, dtype=float)
        commissions, slippage, taxes, transfers = (np.zeros(size, dtype=float) for _ in range(4))
        just_delisted = day_terminal & ~terminal_done
        explicit_settlements = {code_to_position[rec["ts_code"]]: rec for rec in terminal_by_date.get(date, [])}
        writeoffs = np.flatnonzero(just_delisted & (units > 0))
        for pos in writeoffs:
            if pos in explicit_settlements:
                continue
            if s["terminal_policy"] == "zero_on_delist":
                terminal_claim_units[pos] = units[pos]
                terminal_claim_mark[pos] = open_mark[pos]
                terminal[pos] -= units[pos] * open_mark[pos]
                event(date, pos, "terminal_writeoff", "conservative_zero_recovery_assumption", outstanding=units[pos])
                units[pos] = 0.0
                pending_sells[pos] = 0.0
                terminal_done[pos] = True
            else:
                event(date, pos, "unresolved_terminal", "carry_last_mark_assumption", outstanding=units[pos])
                terminal_done[pos] = True
        for pos, rec in explicit_settlements.items():
            if units[pos] > 0:
                value = units[pos] * open_mark[pos]
                proceeds = value * float(rec["recovery_fraction"])
                cash += proceeds
                terminal[pos] += proceeds - value
                event(date, pos, "terminal_settlement", "external_recovery_fraction_of_carried_mark", filled=proceeds, outstanding=units[pos])
                units[pos], pending_sells[pos] = 0.0, 0.0
            elif terminal_claim_units[pos] > 0:
                proceeds = terminal_claim_units[pos] * terminal_claim_mark[pos] * float(rec["recovery_fraction"])
                cash += proceeds
                terminal[pos] += proceeds
                event(date, pos, "terminal_recovery_after_writeoff", "external_recovery_fraction_of_delisting_mark", filled=proceeds,
                      outstanding=terminal_claim_units[pos])
                terminal_claim_units[pos], terminal_claim_mark[pos] = 0.0, 0.0
            terminal_done[pos] = True
        # No stock can be rebought after an effective terminal event.
        forbidden = day_terminal | terminal_done
        rates = _rates_for_day(date, s, fee_schedule, shadow)
        record = schedule_by_date.get(date)
        is_rebalance = record is not None
        rebalance_success = bool(record["success"]) if record else False
        desired_units = np.zeros(size, dtype=float)
        buy_request = np.zeros(size, dtype=float)
        target_count = 0
        if record:
            last_formation = pd.Timestamp(record["formation_date"])
            pending_sells[:] = 0.0  # cancel the previous frozen order before reconciliation
            if rebalance_success:
                target_weights[:] = 0.0
                if isinstance(target_source, MonthlyPanel):
                    # Read the scheduled formation only. No historical target
                    # table or date->target-frame dictionary is held in RAM.
                    month_targets = target_source.read(last_formation, columns=["portfolio", "ts_code", "index_code", "target_weight"])
                    rows = month_targets.loc[month_targets["portfolio"].eq(name)]
                else:
                    rows = targets_by_date.get(date, pd.DataFrame(columns=target_frame.columns))
                target_count = len(rows)
                for target in rows.to_dict("records"):
                    pos = code_to_position[target["ts_code"]]
                    target_weights[pos] = float(target["target_weight"])
                    sector[pos] = target["index_code"]
                if isinstance(target_source, MonthlyPanel):
                    del rows, month_targets
                current_regime = record.get("regime", "unknown")
                equity_open = cash + np.dot(units, open_mark)
                desired_units = np.divide(equity_open * target_weights, open_mark, out=np.zeros(size), where=open_mark > 0)
                # Retain forbidden purchases as failed intended orders in the
                # audit; do not silently erase their target budget or replace
                # them with another stock. Legacy forbidden units still need
                # a reduction request, which tradability may block.
                sell_target_units = np.where(forbidden, 0.0, desired_units)
                pending_sells = np.maximum(units - sell_target_units, 0.0)
                buy_request = np.maximum(desired_units - units, 0.0)
                missing_marks = (target_weights > 0) & (open_mark <= 0)
                for pos in np.flatnonzero(missing_marks):
                    event(date, pos, "unfilled_order", "no_causal_target_mark", side="buy", requested=equity_open * target_weights[pos])
            else:
                event(date, None, "skipped_rebalance", record.get("reason", "refit_or_industry_failure"))
                if s["skip_policy"] == "reconcile_last_targets_sells_only":
                    equity_open = cash + np.dot(units, open_mark)
                    desired_units = np.divide(equity_open * target_weights, open_mark, out=np.zeros(size), where=open_mark > 0)
                    desired_units[forbidden] = 0.0
                    pending_sells = np.maximum(units - desired_units, 0.0)
        pending_sells = np.minimum(pending_sells, units)
        sold_notional = bought_notional = 0.0
        filled_buys = filled_sells = attempted_buys = attempted_sells = 0
        partial_buys = partial_sells = 0
        unfilled_buy_notional = unfilled_sell_notional = 0.0
        remaining_capacity = np.full(size, np.inf, dtype=float)
        participation_max = 0.0
        # Scheduled opening capacity is frozen at the signal.  Retry capacity
        # updates through the preceding close, never today's eventual activity.
        capacity_position = calendar.get_indexer([last_formation])[0] if is_rebalance else day_position - 1
        if capacity_position < 0:
            capacity_adv = np.full(size, np.nan)
        else:
            capacity_adv = np.asarray(arrays["adv"][capacity_position], dtype=float)
        if not shadow:
            remaining_capacity = np.where(np.isfinite(capacity_adv) & (capacity_adv > 0), capacity_adv * s["adv_fraction"], 0.0)

        for side, request_units in [("sell", pending_sells.copy()), ("buy", buy_request)]:
            indices = np.flatnonzero(request_units > 1e-12)
            if not len(indices):
                continue
            if side == "sell":
                attempted_sells = len(indices)
            else:
                attempted_buys = len(indices)
            allowed, reasons = _tradability(indices, day_position, side, arrays, forbidden, s["limit_tolerance"])
            requested_notional = request_units[indices] * open_mark[indices]
            candidate_notional = np.minimum(requested_notional, remaining_capacity[indices])
            candidate_notional[~allowed] = 0.0
            no_capacity = allowed & (candidate_notional <= 0)
            reasons[no_capacity] = "no_known_pre_session_liquidity_capacity"
            if side == "sell":
                candidate_notional = np.minimum(candidate_notional, units[indices] * open_mark[indices])
                sale_costs = sum(_costs(candidate_notional, side, rates))
                # An aggregate minimum-fee deficit must be funded by actual
                # cash, rather than funding every negative-proceeds sale from
                # the same cash balance independently.
                cannot_fund_fee = (candidate_notional > 0) & (sale_costs > candidate_notional)
                if np.maximum(sale_costs - candidate_notional, 0).sum() <= cash + np.maximum(candidate_notional - sale_costs, 0).sum():
                    cannot_fund_fee[:] = False
                candidate_notional[cannot_fund_fee] = 0.0
                reasons[cannot_fund_fee] = "unfunded_sale_minimum_fee"
            else:
                total_needed = candidate_notional.sum() + sum(_costs(candidate_notional, side, rates)).sum()
                if total_needed > cash + 1e-9:
                    low, high = 0.0, 1.0
                    # Scaling all buys proportionally avoids order-priority bets.
                    for _ in range(48):
                        mid = (low + high) / 2
                        trial = candidate_notional * mid
                        needed = trial.sum() + sum(_costs(trial, side, rates)).sum()
                        if needed <= cash:
                            low = mid
                        else:
                            high = mid
                    candidate_notional *= low
                    if low < 1e-12:
                        candidate_notional[:] = 0.0
                    reasons[(candidate_notional <= 0) & allowed & ~no_capacity] = "insufficient_cash_after_actual_sales_and_costs"
            executed_units = np.divide(candidate_notional, open_mark[indices], out=np.zeros(len(indices)), where=open_mark[indices] > 0)
            comm, slip, tax, transfer = _costs(candidate_notional, side, rates)
            total_cost = comm + slip + tax + transfer
            partial = (candidate_notional > 0) & (candidate_notional < requested_notional - 1e-8)
            if side == "sell":
                units[indices] -= executed_units
                pending_sells[indices] = np.maximum(pending_sells[indices] - executed_units, 0.0)
                cash += candidate_notional.sum() - total_cost.sum()
                sold_notional = float(candidate_notional.sum())
                filled_sells = int((candidate_notional > 0).sum())
                partial_sells = int(partial.sum())
                unfilled_sell_notional = float(np.maximum(requested_notional - candidate_notional, 0).sum())
            else:
                units[indices] += executed_units
                cash -= candidate_notional.sum() + total_cost.sum()
                bought_notional = float(candidate_notional.sum())
                filled_buys = int((candidate_notional > 0).sum())
                partial_buys = int(partial.sum())
                unfilled_buy_notional = float(np.maximum(requested_notional - candidate_notional, 0).sum())
            commissions[indices] += comm
            slippage[indices] += slip
            taxes[indices] += tax
            transfers[indices] += transfer
            remaining_capacity[indices] -= candidate_notional
            finite_adv = np.isfinite(capacity_adv[indices]) & (capacity_adv[indices] > 0)
            if finite_adv.any():
                participation_max = max(participation_max, float(np.max(candidate_notional[finite_adv] / capacity_adv[indices][finite_adv])))
            for offset, pos in enumerate(indices):
                notional = float(candidate_notional[offset])
                if notional > 0 and not shadow:
                    trades.append({
                        "portfolio": name, "trade_date": date, "date": date,
                        "formation_date": last_formation, "ts_code": codes[pos], "index_code": sector[pos],
                        "side": side, "order_type": "scheduled" if is_rebalance else "frozen_sell_retry",
                        "adjusted_units": float(executed_units[offset]),
                        "reference_open_hfq": float(open_mark[pos]), "notional_cny": notional,
                        "requested_notional_cny": float(requested_notional[offset]),
                        "commission_cny": float(comm[offset]), "slippage_cny": float(slip[offset]),
                        "tax_cny": float(tax[offset]), "transfer_cny": float(transfer[offset]),
                        "costs_cash": float(total_cost[offset]),
                        "capacity_asof": calendar[capacity_position] if capacity_position >= 0 else pd.NaT,
                        "adv_cny_known_before_open": float(capacity_adv[pos]),
                        "participation": notional / capacity_adv[pos] if np.isfinite(capacity_adv[pos]) and capacity_adv[pos] > 0 else np.nan,
                        "units_convention": "HFQ adjusted-return units; no raw lot rounding",
                    })
                outstanding = max(float(request_units[pos] - executed_units[offset]), 0.0)
                if outstanding > 1e-10:
                    cause = reasons[offset] or ("pre_session_liquidity_cap" if remaining_capacity[pos] <= 1e-8 else "cash_scaled_buy")
                    event(date, pos, "partially_filled_order" if notional else "unfilled_order", cause,
                          side, requested_notional[offset], notional, outstanding)
        units[np.abs(units) < 1e-12] = 0.0
        if cash < -s["tolerance"] or (units < -1e-9).any():
            raise AssertionError("Negative cash/short position in a long-only funded ledger")
        cash = max(cash, 0.0)
        intraday = units * (close_mark - open_mark)
        cost = commissions + slippage + taxes + transfers
        end_value = units * close_mark
        nav = float(cash + end_value.sum())
        expected_nav = previous_nav + overnight.sum() + intraday.sum() + terminal.sum() + cash_interest - cost.sum()
        reconciliation_error = nav - expected_nav
        if not np.isfinite(nav) or nav <= 0 or abs(reconciliation_error) > max(s["tolerance"], 1e-10 * previous_nav):
            raise AssertionError(f"{name} {date:%Y-%m-%d}: NAV reconciliation failed by {reconciliation_error:,.6f}")
        quote_age = np.asarray(arrays["age"][day_position], dtype=float)
        stale = (quote_age > s["stale_days"]) | ~np.isfinite(quote_age)
        delisted_exposure = float(end_value[day_terminal].sum() / nav)
        gross_pnl = float(overnight.sum() + intraday.sum() + terminal.sum() + cash_interest)
        net_pnl = gross_pnl - float(cost.sum())
        daily_rows.append({
            "portfolio": output_name, "trade_date": date, "date": date,
            "nav": nav, "nav_start": previous_nav, "net_return": nav / previous_nav - 1,
            "gross_addback_return": gross_pnl / previous_nav,
            "net_pnl": net_pnl, "overnight_pnl": float(overnight.sum()),
            "intraday_pnl": float(intraday.sum()), "terminal_pnl": float(terminal.sum()),
            "pnl_market_overnight": float(overnight.sum()), "pnl_market_intraday": float(intraday.sum()),
            "pnl_terminal": float(terminal.sum()), "cash_interest": cash_interest,
            "commission_cny": float(commissions.sum()), "slippage_cny": float(slippage.sum()),
            "tax_cny": float(taxes.sum()), "transfer_cny": float(transfers.sum()),
            "costs_cash": float(cost.sum()), "cost_return": float(cost.sum() / previous_nav),
            "cash": cash, "cash_weight": cash / nav, "stock_count": int((units > 0).sum()),
            "bought_notional_cny": bought_notional, "sold_notional_cny": sold_notional,
            "gross_traded_notional_cny": bought_notional + sold_notional,
            "turnover_two_way": (bought_notional + sold_notional) / previous_nav,
            "turnover_one_way": (bought_notional + sold_notional) / (2 * previous_nav),
            "attempted_buys": attempted_buys, "attempted_sells": attempted_sells,
            "filled_buys": filled_buys, "filled_sells": filled_sells,
            "unfilled_buy_count": attempted_buys - filled_buys, "unfilled_sell_count": attempted_sells - filled_sells,
            "partially_filled_buy_count": partial_buys, "partially_filled_sell_count": partial_sells,
            "unfilled_buy_notional_cny": unfilled_buy_notional, "unfilled_sell_notional_cny": unfilled_sell_notional,
            "outstanding_sell_count": int((pending_sells > 1e-10).sum()),
            "outstanding_sell_value": float(np.dot(pending_sells, close_mark)),
            "max_participation": participation_max,
            "stale_exposure_weight": float(end_value[stale].sum() / nav),
            "delisted_carry_exposure_weight": delisted_exposure,
            "max_stock_weight": float(end_value.max() / nav),
            "rebalance_scheduled": is_rebalance, "rebalance_success": rebalance_success,
            "formation_date": last_formation, "regime": current_regime,
            "target_stocks": target_count if is_rebalance else np.nan,
            "held_target_stocks": int(((target_weights > 0) & (units > 0)).sum()),
            "target_cash_weight": float(1 - target_weights.sum()),
            "nav_reconciliation_error_cny": reconciliation_error,
        })
        if not shadow:
            _aggregate_sector(sector_rows, old_sector, sector, before_value, end_value, overnight, intraday,
                              terminal, cost, previous_nav, nav, date, name, cash_interest, cash)
        if detail:
            active = np.flatnonzero((np.abs(before_value) + np.abs(end_value) + np.abs(cost) + np.abs(terminal)) > 1e-9)
            for pos in active:
                stock_rows.append({
                    "portfolio": name, "trade_date": date, "date": date, "ts_code": codes[pos],
                    "index_code": sector[pos], "overnight_index_code": old_sector[pos],
                    "begin_value": float(before_value[pos]), "end_value": float(end_value[pos]),
                    "begin_weight": float(before_value[pos] / previous_nav), "end_weight": float(end_value[pos] / nav),
                    "overnight_pnl": float(overnight[pos]), "intraday_pnl": float(intraday[pos]),
                    "terminal_pnl": float(terminal[pos]), "commission_cny": float(commissions[pos]),
                    "slippage_cny": float(slippage[pos]), "tax_cny": float(taxes[pos]),
                    "transfer_cny": float(transfers[pos]), "costs_cash": float(cost[pos]),
                    "net_pnl": float(overnight[pos] + intraday[pos] + terminal[pos] - cost[pos]),
                    "return_contribution": float((overnight[pos] + intraday[pos] + terminal[pos] - cost[pos]) / previous_nav),
                    "price_stale_days": float(quote_age[pos]),
                })
            if s["save_holdings"]:
                for pos in np.flatnonzero(units > 0):
                    holdings.append({
                        "portfolio": name, "trade_date": date, "date": date, "ts_code": codes[pos],
                        "index_code": sector[pos], "adjusted_units": float(units[pos]),
                        "mark_close_hfq": float(close_mark[pos]), "market_value": float(end_value[pos]),
                        "weight": float(end_value[pos] / nav), "target_weight": float(target_weights[pos]),
                        "pending_sell_adjusted_units": float(pending_sells[pos]),
                        "price_stale_days": float(quote_age[pos]), "is_delisted_carry": bool(day_terminal[pos]),
                        "regime": current_regime, "formation_date": last_formation,
                    })
        previous_nav, previous_date = nav, date
        last_close = close_mark
    flush_ledgers(buffered_month)
    if ledger_dir is not None:
        return {"daily": daily_rows,
                **{key: ParquetLedger(tuple(ledger_paths[key]), ledger_counts[key]) for key in ledger_buffers}}
    return {"daily": daily_rows, "trades": trades, "holdings": holdings,
            "stock_pnl": stock_rows, "sector_pnl": sector_rows, "events": events}


def _monthly_results(daily, schedule, calendar):
    records = []
    for (portfolio, month), group in daily.groupby(["portfolio", daily["trade_date"].dt.to_period("M")], sort=True):
        group = group.sort_values("trade_date")
        month_calendar = calendar[calendar.to_period("M") == month]
        complete_start = len(month_calendar) and group["trade_date"].iloc[0] == month_calendar.min()
        # Compare with the full stock-session calendar, not generic weekdays.
        # This handles exchange holidays at a month-end and detects a portfolio
        # ending before later stock sessions (e.g. the Sep-17 industry cutoff).
        # Without calendar evidence through the calendar-month end, retain a
        # conservative incomplete/unverified flag even if the file ends Friday.
        complete_end = (group["trade_date"].iloc[-1] == month_calendar.max()
                        and calendar[-1] >= month.end_time.normalize())
        complete_sessions = len(group) == len(month_calendar)
        records.append({
            "portfolio": portfolio, "month": str(month), "month_end": month.end_time.normalize(),
            "first_date": group["trade_date"].iloc[0], "last_date": group["trade_date"].iloc[-1],
            "net_return": float(np.prod(1 + group["net_return"]) - 1),
            "gross_addback_return": float(np.prod(1 + group["gross_addback_return"]) - 1),
            "costs_cash": float(group["costs_cash"].sum()),
            "gross_traded_notional_cny": float(group["gross_traded_notional_cny"].sum()),
            "turnover_one_way": float(group["turnover_one_way"].sum()),
            "mean_cash_weight": float(group["cash_weight"].mean()),
            "mean_stale_exposure_weight": float(group["stale_exposure_weight"].mean()),
            "scheduled_rebalances": int(group["rebalance_scheduled"].sum()),
            "successful_rebalances": int(group["rebalance_success"].sum()),
            "complete_calendar_month": bool(complete_start and complete_end and complete_sessions),
        })
    return pd.DataFrame(records)


def run_portfolios(data, target_result, cfg, run_dir=None):
    """Run matched, funded HFQ-unit portfolios with exact-open execution only.

    Gross addback is the P&L of the *same executed holdings* before cash costs;
    it is not a second frictionless trading strategy.  The optional C11 shadow
    removes costs and ADV capacity, retains exact-open/suspension/limit checks,
    and is separately rebalanced.  Its gap is a path-dependent implementation
    counterfactual, not a causal alpha attribution.
    """
    s = _settings(cfg)
    calendar, codes = _calendar_and_codes(data)
    shape = (len(calendar), len(codes))
    blank = np.broadcast_to(np.nan, shape)
    false = np.broadcast_to(False, shape)
    arrays = {
        "open": _market_array(data, ["open_hfq"], shape),
        "close_exact": _market_array(data, ["close_hfq_exact", "exact_close_hfq"], shape),
        "mark_open": _market_array(data, ["mark_open_hfq"], shape),
        "mark_close": _market_array(data, ["mark_close_hfq", "close_hfq"], shape),
        "raw_open": _market_array(data, ["raw_open", "open"], shape, blank),
        "upper": _market_array(data, ["upper_limit", "up_limit"], shape, blank),
        "lower": _market_array(data, ["lower_limit", "down_limit"], shape, blank),
        "suspended": _market_array(data, ["suspended", "is_suspended"], shape, false),
        "age": _market_array(data, ["quote_age_days"], shape),
        "adv": _market_array(data, ["adv_cny"], shape),
    }
    cost_schedule = _load_cost_schedule(cfg)
    terminals = _terminal_events(data, cfg)
    results = {name: [] for name in ["daily", "trades", "holdings", "stock_pnl", "sector_pnl", "events"]}
    ledger_root = Path(run_dir) / "portfolio_ledgers" if run_dir is not None else None
    cache = get_cache_context(cfg, stage="portfolios")
    simulation_root = cache.path("ledgers") if cache.enabled and ledger_root is not None else ledger_root
    for name in s["controls"]:
        print(f"Simulating {name}: adjusted-return units, observed opening fills, causal ADV capacity", flush=True)
        control_key = f"controls/{name}"
        checkpoint = cache.load_json(control_key) if ledger_root is not None and cache.completed(control_key) else None
        if checkpoint is not None:
            daily_part = cache.load_frame(f"{control_key}/daily")
            if daily_part is None:
                raise RuntimeError(f"The completed {name} checkpoint is missing daily NAV; set runtime.force_rebuild=True.")
            part = {"daily": daily_part.to_dict("records"),
                    **{key: ParquetLedger(tuple(value["paths"]), int(value["rows"]))
                       for key, value in checkpoint["ledgers"].items()}}
            if any(not Path(path).is_file() for value in part.values() if isinstance(value, ParquetLedger) for path in value.paths):
                raise RuntimeError(f"A completed {name} checkpoint is missing ledger partitions; set runtime.force_rebuild=True.")
            print(f"Portfolio {name}: restored completed control checkpoint", flush=True)
        else:
            part = _simulate_one(name, data, target_result, cfg, s, arrays, cost_schedule, terminals,
                                 ledger_dir=simulation_root)
            if cache.enabled and ledger_root is not None:
                cache.save_frame(f"{control_key}/daily", pd.DataFrame(part["daily"]))
                cache.save_json(control_key, {"ledgers": {key: value.manifest() for key, value in part.items()
                                                         if isinstance(value, ParquetLedger)}})
        if ledger_root is not None and simulation_root != ledger_root:
            part = {key: _materialize_ledger(value, simulation_root, ledger_root) if isinstance(value, ParquetLedger) else value
                    for key, value in part.items()}
        for key in results:
            if isinstance(part[key], ParquetLedger):
                results[key].append(part[key])
            else:
                results[key].extend(part[key])
    # Release the large list-of-records containers as frames are constructed.
    # Only configured detailed portfolios retain individual daily positions.
    part = None
    output = {}
    for key in list(results):
        chunks = results.pop(key)
        if ledger_root is not None and key != "daily":
            output[key] = ParquetLedger(tuple(path for chunk in chunks for path in chunk.paths),
                                        sum(len(chunk) for chunk in chunks))
        else:
            output[key] = pd.DataFrame(chunks)
    daily = output["daily"]
    output["monthly"] = _monthly_results(daily, target_result["schedule"], calendar)
    if not output["sector_pnl"].empty:
        if isinstance(output["sector_pnl"], ParquetLedger):
            sector_summary = (output["sector_pnl"].scan().group_by(["portfolio", "trade_date"])
                              .agg(pl.col("return_contribution").sum()).collect(engine="streaming").to_pandas())
            sector_sum = sector_summary.set_index(["portfolio", "trade_date"])["return_contribution"]
        else:
            sector_sum = output["sector_pnl"].groupby(["portfolio", "trade_date"])["return_contribution"].sum()
        target_net = daily.set_index(["portfolio", "trade_date"])["net_return"]
        attribution_error = (sector_sum - target_net).abs().max()
        if attribution_error > 1e-9:
            raise AssertionError(f"Industry/cash attribution fails daily return reconciliation: {attribution_error}")
    output["shadow_daily"] = pd.DataFrame()
    output["execution_drag"] = pd.DataFrame()
    if s["shadow"] and "C11" in s["controls"]:
        print("Simulating the separate C11 zero-cost/no-capacity counterfactual", flush=True)
        shadow = _simulate_one("C11", data, target_result, cfg, s, arrays, cost_schedule, terminals, shadow=True)
        output["shadow_daily"] = pd.DataFrame(shadow["daily"])
        actual = daily.loc[daily["portfolio"].eq("C11"), ["trade_date", "nav", "net_return", "cost_return", "cash_weight"]]
        ideal = output["shadow_daily"][["trade_date", "nav", "net_return", "cash_weight"]]
        gap = actual.merge(ideal, on="trade_date", suffixes=("_actual", "_counterfactual"), validate="one_to_one")
        gap["implementation_gap_return"] = gap["net_return_actual"] - gap["net_return_counterfactual"]
        gap["relative_nav_gap"] = gap["nav_actual"] / gap["nav_counterfactual"] - 1
        gap["interpretation"] = "Path-dependent gap; zero costs/no ADV cap; retains quote and explicit tradability checks"
        output["execution_drag"] = gap
    for key in ["targets", "decisions", "schedule"]:
        output[key] = target_result[key]
    metadata = {
        "accounting_convention": "HFQ adjusted-return units; no raw-share/corporate-action ledger or lot rounding",
        "execution_convention": "Exact observed opens only; carried marks never fill an order",
        "slippage_convention": "Cash cost at reference adjusted open, separately attributed",
        "capacity_convention": "Signal-close ADV for scheduled orders; previous-close ADV for frozen sell retries",
        "sell_retry_convention": "Frozen units reduced by fills; cancel and reconcile at next schedule",
        "skipped_rebalance_policy": s["skip_policy"],
        "terminal_policy": s["terminal_policy"],
        "terminal_policy_is_verified_outcome": bool(cfg.get("evidence", {}).get("terminal_outcomes_verified", False)),
        "dated_cost_schedule_present": not cost_schedule.empty,
        "taxes_and_transfer_fees": "Dated input used where supplied; otherwise configured assumptions, default unmodeled zero",
        "missing_status_policy": "Observed positive exact open assumed tradable where no authoritative suspension/limit input exists",
        "daily_detail_portfolios": sorted(s["details"]),
        "ledger_storage": "Monthly Parquet partitions; lazy projected scans" if ledger_root else "In-memory frames",
        "shadow_interpretation": "Separate path-dependent zero-cost/no-capacity counterfactual; not causal alpha attribution",
        "cash_interest_convention": "Configured annual rate compounded over actual calendar days; default zero",
        "monthly_completeness": "Calendar-month edge checks; final partial month excluded by default diagnostics",
    }
    output["metadata"] = metadata
    if run_dir is not None:
        root = Path(run_dir)
        root.mkdir(parents=True, exist_ok=True)
        (root / "portfolio_accounting_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        manifests = {key: value.manifest() for key, value in output.items() if isinstance(value, (ParquetLedger, MonthlyPanel))}
        (root / "portfolio_ledger_manifest.json").write_text(json.dumps(manifests, ensure_ascii=False, indent=2), encoding="utf-8")
        if not isinstance(output["holdings"], ParquetLedger) and not output["holdings"].empty:
            frame = output["holdings"]
            for (portfolio, year), group in frame.groupby(["portfolio", frame["trade_date"].dt.year], sort=True):
                folder = root / "portfolio_holdings" / f"portfolio={portfolio}" / f"year={year}"
                folder.mkdir(parents=True, exist_ok=True)
                group.to_parquet(folder / "holdings.parquet", index=False)
    return output
