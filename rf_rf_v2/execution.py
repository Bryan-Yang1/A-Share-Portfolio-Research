"""Funded V2 risk-overlay execution with independent cash and unit ledgers.

Risk decisions use an earlier close; gap PnL precedes opening trades. Carried
marks value holdings but never fill orders. Detailed records commit monthly.
Imports perform no data loading, fitting, simulation, or filesystem writes.
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
import polars as pl

from .core.cache import atomic_json, file_digest, get_cache_context
from .core.ledgers import ParquetLedger
from .core.portfolio import (
    _aggregate_sector, _calendar_and_codes, _costs, _industry_end,
    _load_cost_schedule, _market_array, _materialize_ledger, _monthly_results,
    _rates_for_day, _security_dates, _settings, _terminal_events, _tradability,
)

_PRIMARY = ("RF_BASE", "RF_VOL", "RF_DOWN", "RF_BOTH")


def _execution_settings(cfg):
    # Core validation stays frozen; V2 names are handled here.
    inherited = dict(cfg)
    inherited["portfolio"] = {**cfg["portfolio"], "controls": ["C01"]}
    settings = _settings(inherited)
    settings["controls"] = list(_PRIMARY) + list(cfg["risk"].get("static_exposures", {}))
    settings["details"] = set(cfg["portfolio"].get("detail_portfolios", _PRIMARY))
    settings["shadow"] = False
    return settings


def _exposure_decisions(reference, risk_result, cfg, calendar):
    """Freeze close-t controls, without reading any future price or return."""
    ref = reference["daily"].copy()
    risk = risk_result["daily"].copy()
    required_ref = {"signal_date", "execution_date", "rf_available", "monthly_rebalance", "rf_formation_date"}
    required_risk = {"signal_date", "execution_date", "cap_vol", "cap_downside", "cap_both", "forecast_ready",
                     "volatility_forecast_annual", "downside_var_loss"}
    if required_ref.difference(ref) or required_risk.difference(risk):
        raise ValueError(f"Reference/risk decision columns missing: {sorted(required_ref.difference(ref))}; "
                         f"{sorted(required_risk.difference(risk))}")
    for frame in [ref, risk]:
        for key in ["signal_date", "execution_date"]:
            frame[key] = pd.to_datetime(frame[key], errors="raise").dt.normalize()
        if frame["signal_date"].duplicated().any() or frame["execution_date"].duplicated().any():
            raise ValueError("Reference and risk forecasts require unique signal/execution dates")
    if set(ref["signal_date"]) != set(risk["signal_date"]):
        raise ValueError("Risk forecasts and reference book must cover the same signal closes")
    cols = ["signal_date", "execution_date", "cap_vol", "cap_downside", "cap_both", "forecast_ready",
            "volatility_forecast_annual", "downside_var_loss"]
    for optional in ["vol_status", "downside_status", "risk_history_end", "history_rows", "history_direct_coverage"]:
        if optional in risk:
            cols.append(optional)
    common = ref.merge(risk[cols], on="signal_date", suffixes=("", "_risk"), validate="one_to_one")
    if not common["execution_date"].eq(common["execution_date_risk"]).all():
        raise ValueError("Reference and forecast execution dates disagree")
    common = common.drop(columns="execution_date_risk").sort_values("signal_date")
    lag = int(cfg["portfolio"].get("execution_lag_sessions", 1))
    signal_positions = calendar.get_indexer(common["signal_date"])
    execution_positions = calendar.get_indexer(common["execution_date"])
    if (signal_positions < 0).any() or (execution_positions - signal_positions != lag).any():
        raise ValueError("Execution dates must obey the configured session lag")
    r = cfg["risk"]
    records = []
    for name in list(_PRIMARY) + list(r.get("static_exposures", {})):
        previous = None
        for row in common.to_dict("records"):
            if name == "RF_BASE":
                raw = 1.0
            elif name in r.get("static_exposures", {}):
                raw = float(r["static_exposures"][name])
            else:
                raw = float(row[{"RF_VOL": "cap_vol", "RF_DOWN": "cap_downside", "RF_BOTH": "cap_both"}[name]])
            if not np.isfinite(raw) or not 0 <= raw <= 1:
                raise ValueError(f"Invalid risk exposure for {name} at {row['signal_date']}")
            if name == "RF_BOTH" and abs(raw - min(float(row["cap_vol"]), float(row["cap_downside"]))) > 1e-10:
                raise ValueError("Combined risk exposure must use the minimum, not the product")
            if previous is None or name == "RF_BASE" or name in r.get("static_exposures", {}):
                exposure = raw
            else:
                exposure = previous + float(r.get("smoothing_alpha", 1.0)) * (raw - previous)
                exposure = np.clip(exposure, previous - float(r.get("max_daily_decrease", 1.0)),
                                   previous + float(r.get("max_daily_increase", 1.0)))
                if abs(exposure - previous) < float(r.get("exposure_band", 0.05)):
                    exposure = previous
                exposure = float(np.clip(exposure, r.get("exposure_floor", 0.0), r.get("exposure_ceiling", 1.0)))
            records.append({**row, "portfolio": name, "raw_exposure_multiplier": raw,
                            "exposure_multiplier": exposure,
                            "exposure_changed": previous is None or abs(exposure - previous) > 1e-12,
                            "success": bool(row["rf_available"]),
                            "formation_date": row["rf_formation_date"]})
            previous = exposure
    return pd.DataFrame.from_records(records)


def _simulate_one(name, data, reference, decisions, cfg, s, arrays, fee_schedule, terminal_table, cache):
    """One funded ledger, with bounded detail buffers and atomic month commits."""
    ledger_dir = cache.path("ledgers")
    calendar, codes = _calendar_and_codes(data)
    code_to_position = {code: i for i, code in enumerate(codes)}
    size = len(codes)
    schedule = decisions.loc[decisions["portfolio"].eq(name)].copy()
    if schedule.empty:
        raise ValueError(f"No risk/execution decisions for {name}")
    if schedule.duplicated("execution_date").any():
        raise ValueError("Two signal closes execute on the same session")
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
    current_regime = "no_market_state_detection"
    nominal_target_weights = np.zeros(size, dtype=float)
    pending_buys = np.zeros(size, dtype=float)
    last_signal = pd.NaT
    current_exposure = 1.0 if name == "RF_BASE" else 0.0
    rf_available = False
    reference_equity = 0.0
    baseline_cash = 1.0
    risk_cash = 0.0
    desired_equity = 0.0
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
    daily_paths = []
    ledger_checksums = {}
    buffered_month = None
    ledger_started = time.perf_counter()
    detail = name in s["details"]
    output_name = name
    completed_date = None
    progress_key = f"arms/{name}/progress"
    progress = cache.load_json(progress_key) if cache.enabled else None
    if progress:
        for path, digest in progress["checksums"].items():
            if not Path(path).is_file() or file_digest(path) != digest:
                raise RuntimeError(f"Corrupt {name} execution checkpoint partition: {path}")
        state_path = Path(progress["state_path"])
        if not state_path.is_file() or file_digest(state_path) != progress["state_sha256"]:
            raise RuntimeError(f"Corrupt {name} execution checkpoint state: {state_path}")
        with np.load(state_path, allow_pickle=False) as state:
            units[:] = state["units"]
            pending_sells[:] = state["pending_sells"]
            pending_buys[:] = state["pending_buys"]
            target_weights[:] = state["target_weights"]
            nominal_target_weights[:] = state["nominal_target_weights"]
            sector[:] = state["sector"].astype(str)
            last_close[:] = state["last_close"]
            terminal_done[:] = state["terminal_done"]
            terminal_claim_units[:] = state["terminal_claim_units"]
            terminal_claim_mark[:] = state["terminal_claim_mark"]
            terminal_carry_mark[:] = state["terminal_carry_mark"]
        cash = float(progress["cash"])
        previous_nav = float(progress["previous_nav"])
        previous_date = pd.Timestamp(progress["previous_date"])
        last_formation = pd.Timestamp(progress["last_formation"])
        last_signal = pd.Timestamp(progress["last_signal"])
        current_exposure = float(progress["current_exposure"])
        rf_available = bool(progress["rf_available"])
        reference_equity = float(progress["reference_equity"])
        baseline_cash = float(progress["baseline_cash"])
        risk_cash = float(progress["risk_cash"])
        desired_equity = float(progress["desired_equity"])
        ledger_paths = {key: list(value) for key, value in progress["ledger_paths"].items()}
        ledger_counts = {key: int(value) for key, value in progress["ledger_counts"].items()}
        daily_paths = list(progress["daily_paths"])
        ledger_checksums = dict(progress["checksums"])
        completed_date = pd.Timestamp(progress["completed_date"])
        print(f"Portfolio {name}: restored through {completed_date:%Y-%m-%d}", flush=True)

    def flush_ledgers(month):
        if month is None or not daily_rows:
            return
        for key, buffer in ledger_buffers.items():
            if not buffer:
                continue
            path = Path(ledger_dir) / key / f"portfolio={name}" / f"year={month.year}" / f"{month}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".parquet.tmp")
            pd.DataFrame.from_records(buffer).to_parquet(temporary, index=False)
            temporary.replace(path)
            absolute = str(path.resolve())
            ledger_paths[key].append(absolute)
            ledger_counts[key] += len(buffer)
            ledger_checksums[absolute] = file_digest(path)
            buffer.clear()
        daily_path = cache.save_frame(f"arms/{name}/daily/{month}", pd.DataFrame.from_records(daily_rows))
        daily_paths.append(str(daily_path.resolve()))
        ledger_checksums[str(daily_path.resolve())] = file_digest(daily_path)
        state_path = cache.path(f"arms/{name}/state/{month}", ".npz")
        temporary = state_path.with_suffix(".npz.part")
        with temporary.open("wb") as handle:
            np.savez(handle, units=units, pending_sells=pending_sells, pending_buys=pending_buys,
                     target_weights=target_weights, nominal_target_weights=nominal_target_weights,
                     sector=sector.astype(str), last_close=last_close, terminal_done=terminal_done,
                     terminal_claim_units=terminal_claim_units, terminal_claim_mark=terminal_claim_mark,
                     terminal_carry_mark=terminal_carry_mark)
        temporary.replace(state_path)
        cache.save_json(progress_key, {
            "state_path": str(state_path.resolve()), "state_sha256": file_digest(state_path),
            "cash": cash, "previous_nav": previous_nav, "previous_date": previous_date,
            "last_formation": last_formation, "last_signal": last_signal,
            "current_exposure": current_exposure, "rf_available": rf_available,
            "reference_equity": reference_equity, "baseline_cash": baseline_cash,
            "risk_cash": risk_cash, "desired_equity": desired_equity,
            "completed_date": previous_date, "ledger_paths": ledger_paths,
            "ledger_counts": ledger_counts, "daily_paths": daily_paths, "checksums": ledger_checksums,
        })
        daily_rows.clear()
        print(f"Portfolio {name}: saved through {month}; "
              f"{(time.perf_counter() - ledger_started) / 60:.1f} min", flush=True)

    def event(day, pos, kind, reason, side="", requested=0.0, filled=0.0, outstanding=0.0):
        events.append({
            "portfolio": name, "trade_date": day, "date": day,
            "ts_code": codes[pos] if pos is not None else "", "index_code": sector[pos] if pos is not None else "",
            "event_type": kind, "reason": reason, "side": side,
            "requested_notional_cny": float(requested), "filled_notional_cny": float(filled),
            "outstanding_adjusted_units": float(outstanding), "formation_date": last_formation,
        })

    for day_position in positions:
        date = calendar[day_position]
        if completed_date is not None and date <= completed_date:
            continue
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
        rates = _rates_for_day(date, s, fee_schedule, False)
        record = schedule_by_date.get(date)
        is_rebalance = bool(record and record["monthly_rebalance"])
        rebalance_success = bool(is_rebalance and record["rf_available"])
        buy_request = np.zeros(size, dtype=float)
        target_count = int((target_weights > 0).sum())
        model_blocked_buy_notional = 0.0
        order_reason = "frozen_sell_retry" if (pending_sells > 1e-12).any() else "hold"
        capacity_position = day_position - 1
        if record:
            last_signal = pd.Timestamp(record["signal_date"])
            last_formation = pd.Timestamp(record["rf_formation_date"])
            rf_available = bool(record["rf_available"])
            current_exposure = float(record["exposure_multiplier"])
            signal_position = calendar.get_indexer([last_signal])[0]
            if signal_position < 0 or signal_position >= day_position:
                raise ValueError("Execution requires a strictly earlier observed signal close")
            capacity_position = signal_position
            book = reference["book"].read(last_signal,
                    columns=["signal_date", "ts_code", "index_code", "reference_weight"])
            weights = np.zeros(size, dtype=float)
            if not book.empty:
                positions_book = codes.get_indexer(book["ts_code"].astype(str))
                if (positions_book < 0).any() or book["ts_code"].duplicated().any():
                    raise ValueError("Reference book has duplicate or unknown stock identifiers")
                weights[positions_book] = pd.to_numeric(book["reference_weight"], errors="raise").to_numpy(float)
                sector[positions_book] = book["index_code"].astype(str)
            if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() > 1 + 1e-8:
                raise ValueError("Reference book exceeds its long-only equity budget")
            # Formation targets are opening budgets. Between formations, carry
            # the reference units across the signal-to-open gap, retaining stock
            # drift and intended cash. Never re-equal-weight stocks each day.
            if rebalance_success:
                nominal_target_weights[:] = weights
                open_weights = weights
            else:
                signal_marks = np.asarray(arrays["mark_close"][signal_position], dtype=float)
                invalid = (weights > 0) & (~np.isfinite(signal_marks) | (signal_marks <= 0))
                if invalid.any():
                    raise ValueError("A positive reference weight lacks a signal-close valuation mark")
                carried = np.divide(weights * open_mark, signal_marks, out=np.zeros(size),
                                    where=np.isfinite(signal_marks) & (signal_marks > 0))
                gap_days = max((date - last_signal).days, 0)
                carried_cash = max(1 - weights.sum(), 0.0) * (1 + s["cash_rate"]) ** (gap_days / 365.0)
                total_reference = float(carried.sum() + carried_cash)
                open_weights = carried / total_reference if total_reference > 0 else np.zeros(size)
            reference_equity = float(open_weights.sum())
            baseline_cash = float(max(1 - reference_equity, 0.0))
            target_weights[:] = open_weights * current_exposure
            risk_cash = float((1 - current_exposure) * reference_equity)
            desired_equity = float(target_weights.sum())
            target_count = int((target_weights > 0).sum())
            equity_open = float(cash + np.dot(units, open_mark))
            new_instruction = rebalance_success or bool(record["exposure_changed"])
            if is_rebalance and not rebalance_success:
                event(date, None, "skipped_rebalance", "failed_refit_new_buys_blocked_until_success")
                pending_buys[:] = 0.0
                pending_sells[:] = 0.0
                if s["skip_policy"] == "reconcile_last_targets_sells_only":
                    # Preserve the inherited monthly failed-refit rule, distinct
                    # from daily drifted overlay instructions.
                    target_weights[:] = nominal_target_weights * current_exposure
                    reference_equity = float(nominal_target_weights.sum())
                    baseline_cash = float(max(1 - reference_equity, 0.0))
                    risk_cash = float((1 - current_exposure) * reference_equity)
                    desired_equity = float(target_weights.sum())
                    new_instruction = True
            target_count = int((target_weights > 0).sum())
            retry_buy = bool(cfg["risk"].get("retry_buys", True) and (pending_buys > 1e-12).any())
            if new_instruction or retry_buy:
                desired_units = np.divide(equity_open * target_weights, open_mark,
                                          out=np.zeros(size), where=open_mark > 0)
                sell_target_units = np.where(forbidden, 0.0, desired_units)
                if new_instruction:
                    pending_sells[:] = np.maximum(units - sell_target_units, 0.0)
                buy_request[:] = np.maximum(desired_units - units, 0.0)
                if not rf_available:
                    model_blocked_buy_notional = float(np.dot(buy_request, open_mark))
                    for pos in np.flatnonzero(buy_request > 1e-12):
                        event(date, pos, "model_unavailable_buy_block", "failed_refit_current_state",
                              side="buy", requested=buy_request[pos] * open_mark[pos],
                              outstanding=buy_request[pos])
                    buy_request[:] = 0.0
                order_reason = "monthly_rf_rebalance" if rebalance_success else (
                    "failed_refit_sells_only" if is_rebalance else (
                    "risk_exposure_change" if record["exposure_changed"] else "funded_buy_retry"))
                for pos in np.flatnonzero((target_weights > 0) & (open_mark <= 0)):
                    event(date, pos, "unfilled_order", "no_causal_target_mark", side="buy",
                          requested=equity_open * target_weights[pos])
            del book, weights, open_weights
        elif not rf_available:
            # Safety invariant also holds on sessions without a fresh forecast.
            pending_buys[:] = 0.0
        pending_buys[:] = buy_request
        pending_sells = np.minimum(pending_sells, units)
        sold_notional = bought_notional = 0.0
        filled_buys = filled_sells = attempted_buys = attempted_sells = 0
        partial_buys = partial_sells = 0
        unfilled_buy_notional = unfilled_sell_notional = 0.0
        remaining_capacity = np.full(size, np.inf, dtype=float)
        participation_max = 0.0
        # Scheduled opening capacity is frozen at the signal.  Retry capacity
        # updates through the preceding close, never today's eventual activity.
        if capacity_position < 0:
            capacity_adv = np.full(size, np.nan)
        else:
            capacity_adv = np.asarray(arrays["adv"][capacity_position], dtype=float)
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
                pending_buys[indices] = np.maximum(buy_request[indices] - executed_units, 0.0)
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
                if notional > 0:
                    trades.append({
                        "portfolio": name, "trade_date": date, "date": date,
                        "formation_date": last_formation, "ts_code": codes[pos], "index_code": sector[pos],
                        "side": side, "order_type": order_reason,
                        "signal_date": last_signal, "rf_available": rf_available,
                        "exposure_multiplier": current_exposure,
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
        invested_open = float(np.dot(units, open_mark))
        funded_open_nav = cash + invested_open
        achieved_equity_open = invested_open / funded_open_nav if funded_open_nav > 0 else np.nan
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
            "signal_date": last_signal, "rf_available": rf_available,
            "risk_exposure_multiplier": current_exposure,
            "reference_equity_weight_at_open": reference_equity,
            "desired_equity_weight_at_open": desired_equity,
            "achieved_equity_weight_at_open": achieved_equity_open,
            "achieved_equity_weight_at_close": float(end_value.sum() / nav),
            "opening_cash_weight": float(cash / funded_open_nav) if funded_open_nav > 0 else np.nan,
            "execution_tracking_equity_gap_at_open": float(achieved_equity_open - desired_equity),
            "achieved_reference_exposure_multiplier": float(achieved_equity_open / reference_equity) if reference_equity > 0 else np.nan,
            "baseline_planned_cash_weight": baseline_cash,
            "risk_reserved_cash_weight": risk_cash,
            "desired_cash_weight": float(1 - desired_equity),
            "execution_tracking_cash_gap_weight": float(cash / nav - (1 - desired_equity)),
            "model_unavailability_buy_blocked_notional_cny": model_blocked_buy_notional,
            "model_unavailability_associated_cash_gap_weight": float(
                max(cash / nav - (1 - desired_equity), 0.0) if not rf_available else 0.0),
            "forecast_ready": bool(record["forecast_ready"]) if record else False,
            "risk_forecast_signal_date": last_signal,
            "volatility_forecast_annual": float(record["volatility_forecast_annual"]) if record else np.nan,
            "downside_var_loss": float(record["downside_var_loss"]) if record else np.nan,
            "risk_order_reason": order_reason,
            "raw_risk_exposure_multiplier": float(record["raw_exposure_multiplier"]) if record else current_exposure,
            "raw_cap_vol": float(record["cap_vol"]) if record else np.nan,
            "raw_cap_downside": float(record["cap_downside"]) if record else np.nan,
            "raw_cap_both": float(record["cap_both"]) if record else np.nan,

            "nav_reconciliation_error_cny": reconciliation_error,
        })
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
    daily = pd.concat([pd.read_parquet(path) for path in daily_paths], ignore_index=True)
    if daily.duplicated("trade_date").any():
        raise AssertionError(f"Duplicate committed execution days for {name}")
    return {"daily": daily,
            **{key: ParquetLedger(tuple(ledger_paths[key]), ledger_counts[key]) for key in ledger_buffers}}


def run_portfolios(data, reference, risk_result, cfg, run_dir):
    """Execute four matched risk candidates and predeclared static controls.

    A failed RF refit blocks new buys until the next successful refit for every
    candidate; risk reductions and existing sell retries remain permissible.
    Cash diagnostics separate intended reserves from observed tracking gaps.
    They are not an additive causal attribution of model or liquidity effects.
    """
    settings = _execution_settings(cfg)
    calendar, codes = _calendar_and_codes(data)
    decisions = _exposure_decisions(reference, risk_result, cfg, calendar)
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
    cache = get_cache_context(cfg, stage="execution_v2")
    fees, terminals = _load_cost_schedule(cfg), _terminal_events(data, cfg)
    chunks = {key: [] for key in ["daily", "trades", "holdings", "stock_pnl", "sector_pnl", "events"]}
    for name in settings["controls"]:
        print(f"Simulating {name}: own funded ledger, prior-close decisions, exact-open fills", flush=True)
        part = _simulate_one(name, data, reference, decisions, cfg, settings, arrays, fees, terminals, cache)
        for key, value in part.items():
            chunks[key].append(value)
    output = {"daily": pd.concat(chunks.pop("daily"), ignore_index=True)}
    ledger_root = Path(run_dir) / "portfolio_ledgers"
    source_root = cache.path("ledgers")
    for key, values in chunks.items():
        ledger = ParquetLedger(tuple(path for item in values for path in item.paths), sum(len(item) for item in values))
        output[key] = _materialize_ledger(ledger, source_root, ledger_root)
    daily = output["daily"]
    schedule = decisions.loc[decisions["monthly_rebalance"]].copy()
    output["monthly"] = _monthly_results(daily, schedule, calendar)
    output["decisions"] = decisions
    output["schedule"] = schedule
    output["targets"] = reference["monthly_targets"]
    output["shadow_daily"] = pd.DataFrame()
    output["execution_drag"] = pd.DataFrame()
    if not output["sector_pnl"].empty:
        observed = (output["sector_pnl"].scan().group_by(["portfolio", "trade_date"])
                    .agg(pl.col("return_contribution").sum()).collect(engine="streaming").to_pandas())
        actual = daily.set_index(["portfolio", "trade_date"])["net_return"]
        error = (observed.set_index(["portfolio", "trade_date"])["return_contribution"] - actual).abs().max()
        if not np.isfinite(error) or error > 1e-9:
            raise AssertionError(f"Industry/cash return attribution does not reconcile: {error}")
    metadata = {
        "accounting_convention": "HFQ adjusted-return units; no raw-share/corporate-action ledger or lot rounding",
        "reference_convention": "Shared causal unscaled RF basket; cash retained; units drift between monthly formations",
        "execution_convention": "Prior-close instructions; gap PnL before trades; exact observed opens only",
        "capacity_convention": "Signal-close ADV for fresh instructions; previous-close ADV for stale retries",
        "funding_convention": "Sells first; actual cash proceeds net of fees fund proportionally scaled buys",
        "buy_retry_policy": bool(cfg["risk"].get("retry_buys", True)),
        "failed_refit_policy": settings["skip_policy"],
        "failed_refit_buy_gate": "No new buys throughout unavailable RF state, until a successful refit",
        "baseline_comparison": "RF alpha specification unchanged; V2 shared daily buy-retry policy can differ from old C01 execution",
        "risk_budget_convention": "Caps multiply reference equity weights; smoothing/bands may lag raw forecast caps",
        "cash_interpretation": "Baseline and risk reserves are intended. Signed cash tracking gap includes costs, drift, blocked orders and funding; model-associated gaps are not causal attribution",
        "dated_cost_schedule_present": not fees.empty,
        "terminal_policy": settings["terminal_policy"],
        "terminal_policy_is_verified_outcome": bool(cfg.get("evidence", {}).get("terminal_outcomes_verified", False)),
        "missing_status_policy": "Exact positive open assumed tradable where authoritative suspension/limit data absent",
        "daily_detail_portfolios": sorted(settings["details"]),
        "ledger_storage": "Monthly Parquet partitions and per-arm source-qualified monthly state checkpoints",
        "cash_interest_convention": "Configured annual rate over actual calendar days; default zero",
    }
    output["metadata"] = metadata
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "portfolio_accounting_metadata.json", metadata)
    atomic_json(root / "portfolio_ledger_manifest.json",
                {key: value.manifest() for key, value in output.items() if hasattr(value, "manifest")})
    return output
