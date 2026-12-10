"""Causal, monthly-reset RF/index books with joint intramonth drift.

These are independent ideal composition references, not the funded portfolios.
Opening prices are first consulted on the date that open has actually occurred.
No managed NAV or future index quote enters an allocation signal.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.books import DailyBook, book_frame, write_book_month
from portfolio_execution.equity_simulator.core.cache import atomic_json
from portfolio_execution.equity_simulator.core.portfolio import _calendar_and_codes, _security_dates


INDEX_PREFIX = "IDX::"


def parse_index_weights(value):
    """Validate one unscaled allocation map, with exact raw index identifiers."""
    mapping = json.loads(value) if isinstance(value, str) else value
    if not isinstance(mapping, dict):
        raise ValueError("Index allocations must be JSON objects")
    result = {str(code): float(weight) for code, weight in mapping.items()}
    if any(not np.isfinite(weight) or weight < 0 for weight in result.values()):
        raise ValueError("Index allocations require finite, nonnegative weights")
    return {code: weight for code, weight in result.items() if weight > 0}


def _allocation(row, basket, known_indices):
    fraction = float(row["rf_fraction"])
    if not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("RF sleeve capital fraction must be in [0,1]")
    indices = parse_index_weights(row["index_weights_json"])
    if set(indices).difference(known_indices):
        raise ValueError(f"Unknown allocated index codes: {sorted(set(indices).difference(known_indices))}")
    if fraction + sum(indices.values()) > 1 + 1e-10:
        raise ValueError("RF capital plus index capital exceeds the unlevered budget")
    weights, sectors = {}, {}
    if basket["ts_code"].astype(str).str.startswith(INDEX_PREFIX).any():
        raise ValueError("The frozen RF source book already contains synthetic indices")
    original = pd.to_numeric(basket["reference_weight"], errors="raise").to_numpy(float)
    if not np.isfinite(original).all() or (original < 0).any() or original.sum() > 1 + 1e-8:
        raise ValueError("Original RF reference violates its long-only cash budget")
    for holding in basket.itertuples(index=False):
        code = str(holding.ts_code)
        weight = fraction * float(holding.reference_weight)
        if weight > 0:
            weights[code] = weight
            sectors[code] = "RF|" + str(holding.index_code)
    for code, weight in indices.items():
        weights[INDEX_PREFIX + code] = weight
        sectors[INDEX_PREFIX + code] = "INDEX|" + code
    return weights, sectors


def build_candidate_book(reference, decisions, directory, portfolio, index_codes, *, data, arrays, cfg):
    """Export monthly opening budgets and drift the whole joint book otherwise.

    ``rf_fraction`` includes the RF sleeve's intended cash. ``exposure_multiplier``
    is deliberately absent from this book: the unchanged funded engine applies
    it once. A reference unit reset happens only after an announced allocation
    reaches its execution open. Failures inherit the V2 sells-only convention.
    """
    selected = decisions.loc[decisions["portfolio"].eq(portfolio)].copy()
    if selected.empty or selected["signal_date"].duplicated().any():
        raise ValueError(f"Missing or duplicate instructions for {portfolio}")
    selected["signal_date"] = pd.to_datetime(selected["signal_date"]).dt.normalize()
    selected = selected.set_index("signal_date", verify_integrity=True).sort_index()
    dates = pd.DatetimeIndex(selected.index)
    source = reference["book"]
    if source.signal_dates is not None and len(dates.difference(source.signal_dates)):
        raise ValueError("Allocation dates fall outside the frozen RF reference")
    calendar, codes = _calendar_and_codes(data)
    positions = calendar.get_indexer(dates)
    if (positions < 0).any() or (np.diff(positions) != 1).any():
        raise ValueError("Candidate books require consecutive observed signal sessions")
    known_indices = set(map(str, index_codes))
    code_positions = {str(code): position for position, code in enumerate(codes)}
    delisting = _security_dates(data, codes)
    cash_rate = float(cfg.get("portfolio", {}).get("cash_annual_rate", 0.0))
    policy = cfg.get("portfolio", {}).get("terminal_policy", "zero_on_delist")
    skip = cfg.get("portfolio", {}).get("skipped_rebalance_policy", "reconcile_last_targets_sells_only")
    units, sectors, last_close, frozen = {}, {}, {}, {}
    cash, previous_date, pending, nominal = 1.0, None, None, {}
    paths, counts, audits = {}, {}, []
    root = Path(directory) / portfolio

    for month, source_month in source.iter_months():
        month_dates = dates[dates.to_period("M") == month]
        if not len(month_dates):
            continue
        records = []
        grouped = {date: frame for date, frame in source_month.groupby("signal_date", sort=False)}
        for date in month_dates:
            row = selected.loc[date]
            basket = grouped.get(date, book_frame())
            reset = bool(row["allocation_rebalance"])
            if portfolio == "RF_ONLY":
                # Preserve the unchanged source exactly, including industry labels,
                # failed-refit behavior, all-cash dates and floating-point weights.
                records.extend(basket.loc[:, ["signal_date", "ts_code", "index_code", "reference_weight"]].itertuples(index=False, name=None))
                audits.append({"portfolio": portfolio, "signal_date": date,
                               "allocation_rebalance": reset, "book_source": "unchanged_rf_reference",
                               "desired_rf_weight_before_total_multiplier": float(basket.reference_weight.sum()),
                               "desired_index_weight_before_total_multiplier": 0.0,
                               "baseline_cash_weight": max(1 - float(basket.reference_weight.sum()), 0)})
                continue

            day = calendar.get_indexer([date])[0]
            active = sorted(set(units) | (set(pending[0]) if pending is not None else set()))
            indexer = np.array([code_positions[code] for code in active], dtype=int)
            open_values = np.asarray(arrays["mark_open"][day, indexer], dtype=float)
            exact_values = np.asarray(arrays["open"][day, indexer], dtype=float)
            close_values = np.asarray(arrays["mark_close"][day, indexer], dtype=float)
            opening, closing, forbidden = {}, {}, set()
            for offset, code in enumerate(active):
                prior = last_close.get(code, 0.0)
                mark = open_values[offset]
                mark = mark if np.isfinite(mark) and mark > 0 else prior
                exact = exact_values[offset]
                if np.isfinite(exact) and exact > 0:
                    mark = exact
                close = close_values[offset]
                close = close if np.isfinite(close) and close > 0 else mark
                terminal = not pd.isna(delisting[code_positions[code]]) and delisting[code_positions[code]] <= date.to_datetime64()
                if terminal:
                    forbidden.add(code)
                    if policy == "zero_on_delist":
                        units[code] = 0.0
                    else:
                        if units.get(code, 0.0) > 0 and code not in frozen:
                            frozen[code] = prior if prior > 0 else mark
                        if code in frozen:
                            mark = close = frozen[code]
                opening[code], closing[code] = mark, close
            if previous_date is not None:
                cash *= (1 + cash_rate) ** ((date - previous_date).days / 365.0)
            if pending is not None:
                weights, labels, execution, available = pending
                if execution != date:
                    raise ValueError("Monthly reference targets must execute at the next observed open")
                nav_open = cash + sum(quantity * opening[code] for code, quantity in units.items() if quantity > 0)
                if available:
                    nominal = dict(weights)
                    desired = {code: nav_open * weight / opening[code]
                               for code, weight in weights.items()
                               if code not in forbidden and np.isfinite(opening[code]) and opening[code] > 0}
                    units = desired
                    sectors.update(labels)
                    cash = nav_open - sum(quantity * opening[code] for code, quantity in units.items())
                elif skip == "reconcile_last_targets_sells_only":
                    for code in list(units):
                        desired = nav_open * nominal.get(code, 0.0) / opening[code] if opening[code] > 0 else 0.0
                        reduction = max(units[code] - desired, 0.0)
                        units[code] -= reduction
                        cash += reduction * opening[code]
                pending = None
            values = {code: quantity * closing[code] for code, quantity in units.items() if quantity > 0}
            if any(not np.isfinite(value) or value < 0 for value in values.values()):
                raise ValueError("A joint reference holding lacks a valid causal close mark")
            nav = cash + sum(values.values())
            if not np.isfinite(nav) or nav <= 0 or cash < -1e-10:
                raise AssertionError("Joint reference has invalid NAV or negative cash")
            weights = {code: value / nav for code, value in values.items() if value > 0}
            labels = sectors
            source_name = "joint_frozen_units_drift"
            if reset:
                weights, labels = _allocation(row, basket, known_indices)
                execution = pd.Timestamp(row["execution_date"]).normalize()
                pending = (dict(weights), dict(labels), execution, bool(row["rf_available"]))
                source_name = "announced_next_open_allocation"
            weight_sum = sum(weights.values())
            if not np.isfinite(weight_sum) or weight_sum > 1 + 1e-8:
                raise AssertionError("Joint reference exceeds the long-only budget")
            records.extend((date, code, labels[code], weight) for code, weight in weights.items() if weight > 0)
            rf_weight = sum(weight for code, weight in weights.items() if not code.startswith(INDEX_PREFIX))
            index_weight = sum(weight for code, weight in weights.items() if code.startswith(INDEX_PREFIX))
            audits.append({"portfolio": portfolio, "signal_date": date,
                           "allocation_rebalance": reset, "book_source": source_name,
                           "desired_rf_weight_before_total_multiplier": rf_weight,
                           "desired_index_weight_before_total_multiplier": index_weight,
                           "baseline_cash_weight": max(1 - weight_sum, 0.0)})
            last_close = closing
            previous_date = date
        frame = book_frame(records)
        paths[month] = write_book_month(root, month, frame)
        counts[month] = len(frame)
    book = DailyBook(paths, counts, signal_dates=dates, attrs={
        "portfolio": portfolio,
        "monthly_signal": "Announced opening budgets use RF target weights and raw index weights; no next-open price is read at the signal",
        "intramonth": "Whole joint stock/index/cash reference drifts with frozen adjusted units between monthly resets",
        "risk_scaling": "This book is unscaled; the funded engine applies exposure_multiplier exactly once",
        "failed_rf": "Inherited all-buy gate and failed-month nominal-target sells-only convention",
        "reference": "Independent ideal units omit costs, capacity and external terminal recoveries",
    })
    atomic_json(root / "manifest.json", book.manifest())
    source.clear_cache()
    return book, pd.DataFrame.from_records(audits)
