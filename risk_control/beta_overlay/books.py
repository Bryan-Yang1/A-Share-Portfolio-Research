"""Bounded monthly books for the stock/industry-index allocation experiment.

Only the original RF book is read.  Industry budgets are its contemporaneous
industry sums, so switching sleeves does not introduce an industry-selection
signal.  These are desired weights, not a claim about achieved executions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.books import DailyBook, book_frame, write_book_month
from portfolio_execution.equity_simulator.core.cache import atomic_json


INDEX_PREFIX = "IDX::"


def build_candidate_book(reference, decisions, directory, portfolio, index_codes):
    """Write one candidate's desired composition one month at a time.

    The stock fraction multiplies each RF stock weight.  Its complementary
    fraction multiplies the RF book's industry budgets.  Original intended cash
    is retained before the separate total-equity multiplier is applied by the
    funded execution engine.  All-cash signal dates remain in book metadata.
    """
    selected = decisions.loc[decisions["portfolio"].eq(portfolio)].copy()
    if selected.empty or selected["signal_date"].duplicated().any():
        raise ValueError(f"Missing or duplicate daily instructions for {portfolio}")
    selected["signal_date"] = pd.to_datetime(selected["signal_date"]).dt.normalize()
    selected = selected.set_index("signal_date", verify_integrity=True).sort_index()
    dates = pd.DatetimeIndex(selected.index)
    source = reference["book"]
    available = source.signal_dates
    if available is not None and len(dates.difference(available)):
        raise ValueError("Candidate instructions fall outside the RF reference book")
    known_indices = set(map(str, index_codes))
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
            fraction = float(row["stock_fraction"])
            if not np.isfinite(fraction) or not 0 <= fraction <= 1:
                raise ValueError(f"Invalid stock fraction for {portfolio} on {date:%Y-%m-%d}")
            basket = grouped.get(date, book_frame())
            if basket["ts_code"].astype(str).str.startswith(INDEX_PREFIX).any():
                raise ValueError("The original RF reference book already contains synthetic indices")
            weights = pd.to_numeric(basket["reference_weight"], errors="raise").to_numpy(float)
            if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() > 1 + 1e-8:
                raise ValueError("The original RF book violates the long-only equity budget")
            industry = basket.groupby("index_code", sort=True)["reference_weight"].sum()
            unknown = set(industry.index.astype(str)).difference(known_indices)
            if unknown:
                raise ValueError(f"No industry-index prices for RF sectors {sorted(unknown)}")
            for holding in basket.itertuples(index=False):
                weight = fraction * float(holding.reference_weight)
                if weight > 0:
                    records.append((date, str(holding.ts_code), "RF|" + str(holding.index_code), weight))
            for code, weight in industry.items():
                weight = (1 - fraction) * float(weight)
                if weight > 0:
                    records.append((date, INDEX_PREFIX + str(code), "INDEX|" + str(code), weight))
            original_equity = float(weights.sum())
            audits.append({
                "portfolio": portfolio, "signal_date": date,
                "stock_fraction": fraction, "reference_equity_weight": original_equity,
                "desired_rf_weight_before_total_multiplier": original_equity * fraction,
                "desired_index_weight_before_total_multiplier": original_equity * (1 - fraction),
                "baseline_cash_weight": max(1 - original_equity, 0.0),
                "industry_matching_error": 0.0,
            })
        frame = book_frame(records)
        path = write_book_month(root, month, frame)
        paths[month], counts[month] = path, len(frame)
    book = DailyBook(paths, counts, signal_dates=dates, attrs={
        "portfolio": portfolio,
        "sleeve_matching": "Each signal-close desired index budget equals the corresponding RF industry budget times (1-stock_fraction)",
        "cash": "Original intended RF cash retained before total-equity scaling",
        "classification": "RF|industry for stocks; INDEX|industry for synthetic price-index units",
        "execution": "Matching applies to desired instructions; drift, gaps, fees and blocked orders can cause achieved differences",
    })
    atomic_json(root / "manifest.json", book.manifest())
    source.clear_cache()
    return book, pd.DataFrame.from_records(audits)
