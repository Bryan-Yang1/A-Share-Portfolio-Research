"""Separate funded stock/index/cash ledgers using the unchanged V2 engine.

The index sleeve uses synthetic units of observed industry index levels.  It is
an exploratory price-index experiment, not a claim of ETF implementability.
Original stock arrays remain read-only and are never concatenated in full.
"""
from __future__ import annotations

import hashlib
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest, get_cache_context
from portfolio_execution.equity_simulator.core.ledgers import ParquetLedger
from portfolio_execution.equity_simulator.core.portfolio import (
    _calendar_and_codes, _load_cost_schedule, _materialize_ledger,
    _monthly_results, _settings, _terminal_events,
)
from portfolio_execution.equity_simulator.execution import _simulate_one

from .books import INDEX_PREFIX, build_candidate_book


class RowAppendedArray:
    """Append a small synthetic index row without copying a stock matrix.

    The inherited engine only requests ``[day]`` and ``[day, positions]``.
    Deliberately reject whole-array coercion rather than silently allocating
    several gigabytes when a later caller changes that access contract.
    """

    def __init__(self, stocks, indices):
        if len(stocks.shape) != 2 or len(indices.shape) != 2 or stocks.shape[0] != indices.shape[0]:
            raise ValueError("Stock and synthetic-index array calendars disagree")
        self.stocks = stocks
        self.indices = indices
        self.shape = (stocks.shape[0], stocks.shape[1] + indices.shape[1])
        self.ndim = 2

    def __getitem__(self, key):
        day, columns = key if isinstance(key, tuple) else (key, slice(None))
        if not isinstance(day, Integral):
            raise TypeError("Hybrid execution arrays support one observed session at a time")
        row = np.concatenate((np.asarray(self.stocks[day]), np.asarray(self.indices[day])))
        return row[columns]

    def __array__(self, dtype=None, copy=None):
        raise TypeError("Whole hybrid-array materialization is disabled; request an explicit session row")


def _stock_array(data, names, shape, default=None):
    for name in names:
        array = data.get(name)
        if array is not None:
            if getattr(array, "shape", None) != shape:
                raise ValueError(f"Original stock array {name} has an unexpected shape")
            return array
    if default is not None:
        return np.broadcast_to(default, shape)
    raise KeyError(f"Missing original stock array: {names}")


def _index_arrays(data, cfg):
    """Align exact quotes and strictly past/current valuation marks."""
    calendar, _ = _calendar_and_codes(data)
    industry = data["industry"]
    open_frame = industry["open"].copy()
    close_frame = industry["close"].copy()
    open_frame.index = pd.to_datetime(open_frame.index).normalize()
    close_frame.index = pd.to_datetime(close_frame.index).normalize()
    if open_frame.index.has_duplicates or close_frame.index.has_duplicates:
        raise ValueError("Industry-index quote dates must be unique")
    codes = pd.Index(sorted(set(open_frame.columns.astype(str)).intersection(close_frame.columns.astype(str))))
    if not len(codes):
        raise ValueError("No common industry-index open and close columns")
    exact_open = open_frame.reindex(index=calendar, columns=codes).astype(float)
    exact_close = close_frame.reindex(index=calendar, columns=codes).astype(float)
    exact_open = exact_open.where(np.isfinite(exact_open) & exact_open.gt(0))
    exact_close = exact_close.where(np.isfinite(exact_close) & exact_close.gt(0))
    # A close mark may use today's opening quote.  An opening mark can use
    # today's open or the preceding observed close/open, never today's close.
    mark_close = exact_close.combine_first(exact_open).ffill()
    mark_open = exact_open.combine_first(mark_close.shift(1))
    observed = exact_close.notna() | exact_open.notna()
    date_grid = pd.DataFrame(
        np.broadcast_to(calendar.to_numpy()[:, None], observed.shape),
        index=calendar, columns=codes,
    )
    last_observed = date_grid.where(observed).ffill()
    age = (date_grid - last_observed) / pd.Timedelta(days=1)
    nshape = exact_open.shape
    assumed_adv = float(cfg["hybrid"].get("synthetic_index_adv_cny", 1e12))
    if not np.isfinite(assumed_adv) or assumed_adv <= 0:
        raise ValueError("The explicitly assumed synthetic-index ADV must be positive and finite")
    arrays = {
        "open": exact_open.to_numpy(), "close_exact": exact_close.to_numpy(),
        "mark_open": mark_open.to_numpy(), "mark_close": mark_close.to_numpy(),
        "raw_open": exact_open.to_numpy(),
        "upper": np.broadcast_to(np.nan, nshape), "lower": np.broadcast_to(np.nan, nshape),
        "suspended": np.broadcast_to(False, nshape), "age": age.to_numpy(dtype=float),
        "adv": np.broadcast_to(assumed_adv, nshape),
    }
    return codes, arrays


def extend_market(data, cfg):
    """Return a shallow data view and per-row adapters; never mutate V2 data."""
    calendar, stocks = _calendar_and_codes(data)
    index_codes, synthetic = _index_arrays(data, cfg)
    synthetic_codes = pd.Index([INDEX_PREFIX + str(code) for code in index_codes])
    if len(stocks.intersection(synthetic_codes)):
        raise ValueError("Synthetic index identifiers collide with source stocks")
    shape = (len(calendar), len(stocks))
    aliases = {
        "open": (["open_hfq"], None),
        "close_exact": (["close_hfq_exact", "exact_close_hfq"], None),
        "mark_open": (["mark_open_hfq"], None),
        "mark_close": (["mark_close_hfq", "close_hfq"], None),
        "raw_open": (["raw_open", "open"], np.nan),
        "upper": (["upper_limit", "up_limit"], np.nan),
        "lower": (["lower_limit", "down_limit"], np.nan),
        "suspended": (["suspended", "is_suspended"], False),
        "age": (["quote_age_days"], None), "adv": (["adv_cny"], None),
    }
    arrays = {name: RowAppendedArray(_stock_array(data, names, shape, default), synthetic[name])
              for name, (names, default) in aliases.items()}
    extended = dict(data)
    extended["codes"] = stocks.append(synthetic_codes)
    master = data.get("security_master", pd.DataFrame(index=stocks)).copy()
    if "ts_code" in master:
        master = master.set_index("ts_code")
    master.index = master.index.astype(str)
    if master.index.has_duplicates:
        raise ValueError("Original security master contains duplicate identifiers")
    extended["security_master"] = master.reindex(extended["codes"])
    # _security_dates also permits an explicit Series.  Reindex it so appended
    # synthetic units never inherit an unrelated stock's terminal date.
    if data.get("delisting_dates") is not None:
        dates = data["delisting_dates"]
        if not isinstance(dates, pd.Series):
            dates = pd.Series(dates, index=stocks)
        dates = dates.copy()
        dates.index = dates.index.astype(str)
        extended["delisting_dates"] = dates.reindex(extended["codes"])
    return extended, arrays, index_codes


def _decisions(allocation_result, calendar):
    out = allocation_result["daily"].copy()
    if "stock_fraction" not in out and "rf_weight" in out:
        out["stock_fraction"] = out["rf_weight"]
    required = {"portfolio", "signal_date", "execution_date", "stock_fraction", "exposure_multiplier",
                "exposure_changed", "monthly_rebalance", "rf_available", "rf_formation_date"}
    missing = required.difference(out)
    if missing:
        raise ValueError(f"Allocation decisions lack {sorted(missing)}")
    for column in ["signal_date", "execution_date", "rf_formation_date"]:
        out[column] = pd.to_datetime(out[column], errors="raise").dt.normalize()
    if out.duplicated(["portfolio", "signal_date"]).any() or out.duplicated(["portfolio", "execution_date"]).any():
        raise ValueError("Each candidate requires one instruction per signal/execution date")
    signal_positions = calendar.get_indexer(out["signal_date"])
    execution_positions = calendar.get_indexer(out["execution_date"])
    if (signal_positions < 0).any() or (execution_positions - signal_positions != 1).any():
        raise ValueError("Stock/index decisions must execute exactly one stock session after the signal")
    for column in ["stock_fraction", "exposure_multiplier"]:
        values = pd.to_numeric(out[column], errors="raise")
        if not np.isfinite(values).all() or not values.between(0, 1).all():
            raise ValueError(f"Invalid long-only allocation column {column}")
        out[column] = values.astype(float)
    defaults = {
        "forecast_ready": False, "volatility_forecast_annual": np.nan, "downside_var_loss": np.nan,
        "raw_exposure_multiplier": out["exposure_multiplier"], "cap_vol": out["exposure_multiplier"],
        "cap_downside": 1.0, "cap_both": out["exposure_multiplier"],
    }
    for key, value in defaults.items():
        if key not in out:
            out[key] = value
    # A sleeve switch is an execution instruction even when total equity stays
    # constant.  Keep the signal module's trigger and enforce this invariant.
    out = out.sort_values(["portfolio", "signal_date"]).reset_index(drop=True)
    change = out.groupby("portfolio", sort=False)[["stock_fraction", "exposure_multiplier"]].diff().abs().max(axis=1)
    first = out.groupby("portfolio", sort=False).cumcount().eq(0)
    out["exposure_changed"] = out["exposure_changed"].astype(bool) | first | change.gt(1e-12)
    out["success"] = out["rf_available"].astype(bool)
    out["formation_date"] = out["rf_formation_date"]
    return out


def _cache_key(reference, decisions):
    # Config, source metadata, package hashes and dates are already in the run
    # cache identity.  Qualify the engine's arm checkpoints by the actual shared
    # source book content and frozen allocation rows as well.
    digest = hashlib.sha256()
    digest.update(decisions.to_json(orient="split", date_format="iso", double_precision=15).encode())
    for month, path in sorted(reference["book"].paths.items()):
        digest.update(str(month).encode())
        digest.update(file_digest(path).encode())
    return digest.hexdigest()


def _sleeve_summary(daily, stock_ledger, holdings_ledger):
    columns = ["portfolio", "trade_date", "sleeve", "net_pnl", "return_contribution",
               "overnight_pnl", "intraday_pnl", "terminal_pnl", "costs_cash", "end_weight", "end_value"]
    if stock_ledger.empty:
        stock = pd.DataFrame(columns=columns)
    else:
        stock = (stock_ledger.scan()
                 .with_columns(pl.when(pl.col("ts_code").str.starts_with(INDEX_PREFIX))
                               .then(pl.lit("INDEX")).otherwise(pl.lit("RF")).alias("sleeve"))
                 .group_by(["portfolio", "trade_date", "sleeve"])
                 .agg(pl.col("net_pnl").sum(), pl.col("return_contribution").sum(),
                      pl.col("overnight_pnl").sum(), pl.col("intraday_pnl").sum(),
                      pl.col("terminal_pnl").sum(), pl.col("costs_cash").sum(),
                      pl.col("end_weight").sum(), pl.col("end_value").sum())
                 .collect(engine="streaming").to_pandas())
    cash = daily[["portfolio", "trade_date", "cash_interest", "nav_start", "cash_weight", "cash"]].copy()
    cash["sleeve"] = "CASH"
    cash["net_pnl"] = cash["cash_interest"]
    cash["return_contribution"] = cash["cash_interest"] / cash["nav_start"]
    cash["end_weight"] = cash["cash_weight"]
    cash["end_value"] = cash["cash"]
    for key in ["overnight_pnl", "intraday_pnl", "terminal_pnl", "costs_cash"]:
        cash[key] = 0.0
    result = pd.concat([stock[columns], cash[columns]], ignore_index=True)
    # Explicit zero sleeves keep means and cumulative charts well defined.
    # Detailed PnL omits tiny inactive values, whereas the holdings ledger
    # records every positive unit balance; use holdings for exact counts.
    grid = daily[["portfolio", "trade_date"]].merge(
        pd.DataFrame({"sleeve": ["RF", "INDEX", "CASH"]}), how="cross")
    result = grid.merge(result, on=["portfolio", "trade_date", "sleeve"], how="left", validate="one_to_one")
    for column in columns[3:]:
        result[column] = result[column].fillna(0.0)
    if holdings_ledger.empty:
        result["instrument_count"] = 0
    else:
        counts = (holdings_ledger.scan()
                  .with_columns(pl.when(pl.col("ts_code").str.starts_with(INDEX_PREFIX))
                                .then(pl.lit("INDEX")).otherwise(pl.lit("RF")).alias("sleeve"))
                  .group_by(["portfolio", "trade_date", "sleeve"])
                  .len(name="instrument_count").collect(engine="streaming").to_pandas())
        result = result.merge(counts, on=["portfolio", "trade_date", "sleeve"], how="left", validate="one_to_one")
        result["instrument_count"] = result["instrument_count"].fillna(0).astype(int)
    # Close value minus the same units' intraday PnL reconstructs value just
    # after opening orders.  This is an actual funded opening weight, distinct
    # from a close weight or an unexecuted target.
    funded = daily[["portfolio", "trade_date", "nav", "intraday_pnl"]].copy()
    funded["funded_open_nav"] = funded["nav"] - funded["intraday_pnl"]
    result = result.merge(funded[["portfolio", "trade_date", "funded_open_nav"]],
                          on=["portfolio", "trade_date"], validate="many_to_one")
    result["opening_weight"] = (result["end_value"] - result["intraday_pnl"]) / result["funded_open_nav"]
    result["pnl_cny"] = result["net_pnl"]
    result = result.drop(columns="funded_open_nav")
    weight_totals = result.groupby(["portfolio", "trade_date"])[["end_weight", "opening_weight"]].sum()
    if (weight_totals.sub(1).abs().max() > 1e-9).any():
        raise AssertionError("Actual stock/index/cash opening or closing weights do not sum to one")
    observed = result.groupby(["portfolio", "trade_date"])["return_contribution"].sum()
    actual = daily.set_index(["portfolio", "trade_date"])["net_return"]
    error = (observed.reindex(actual.index).fillna(0) - actual).abs().max()
    if not np.isfinite(error) or error > 1e-9:
        raise AssertionError(f"Stock/index/cash return attribution does not reconcile: {error}")
    return result.sort_values(["portfolio", "trade_date", "sleeve"]).reset_index(drop=True)


def run_portfolios(data, reference, allocation_result, cfg, run_dir):
    """Execute separate cash-funded stock/index books with prior-close signals.

    Every arm inherits the same V2 failed-RF buy gate, exact stock quotes,
    transaction costs, funding constraints, terminal policy and buy retries.
    Industry matching applies at desired instruction times.  This is not a
    passive index benchmark during RF outages; those restrictions are retained
    deliberately so the RF_ONLY bridge has a like-for-like policy comparison.
    """
    extended, arrays, index_codes = extend_market(data, cfg)
    calendar, _ = _calendar_and_codes(extended)
    decisions = _decisions(allocation_result, calendar)
    names = list(decisions["portfolio"].drop_duplicates())
    if any(not str(name).replace("_", "").isalnum() for name in names):
        raise ValueError("Portfolio names must use only letters, digits and underscores")
    inherited = dict(cfg)
    inherited["portfolio"] = {**cfg["portfolio"], "controls": ["C01"]}
    settings = _settings(inherited)
    settings.update(controls=names, details=set(names), save_holdings=True, shadow=False)
    cache = get_cache_context(cfg, stage="hybrid_execution/" + _cache_key(reference, decisions))
    fees, terminals = _load_cost_schedule(cfg), _terminal_events(extended, cfg)
    chunks = {key: [] for key in ["daily", "trades", "holdings", "stock_pnl", "sector_pnl", "events"]}
    book_audits = []
    book_root = Path(run_dir) / "candidate_books"
    for name in names:
        print(f"Simulating {name}: funded RF/index/cash ledger, next-open instructions", flush=True)
        book, audit = build_candidate_book(reference, decisions, book_root, name, index_codes)
        book_audits.append(audit)
        candidate_reference = {**reference, "book": book}
        part = _simulate_one(name, extended, candidate_reference, decisions, cfg, settings,
                             arrays, fees, terminals, cache)
        book.clear_cache()
        for key, value in part.items():
            chunks[key].append(value)
    output = {"daily": pd.concat(chunks.pop("daily"), ignore_index=True)}
    ledger_root = Path(run_dir) / "portfolio_ledgers"
    for key, values in chunks.items():
        ledger = ParquetLedger(tuple(path for item in values for path in item.paths), sum(len(item) for item in values))
        output[key] = _materialize_ledger(ledger, cache.path("ledgers"), ledger_root)
    output["sleeve_daily"] = _sleeve_summary(output["daily"], output["stock_pnl"], output["holdings"])
    actual = output["sleeve_daily"].pivot(index=["portfolio", "trade_date"], columns="sleeve", values="end_weight").fillna(0)
    actual = actual.reindex(columns=["RF", "INDEX", "CASH"], fill_value=0).rename(columns={
        "RF": "actual_rf_equity_weight_at_close", "INDEX": "actual_index_equity_weight_at_close",
        "CASH": "actual_cash_weight_at_close",
    })
    daily = output["daily"].merge(actual, left_on=["portfolio", "trade_date"], right_index=True, validate="one_to_one")
    instruction_columns = ["portfolio", "execution_date", "stock_fraction"]
    daily = daily.merge(decisions[instruction_columns].rename(columns={"execution_date": "trade_date",
                        "stock_fraction": "applied_stock_fraction"}), on=["portfolio", "trade_date"], validate="one_to_one")
    equity = daily["actual_rf_equity_weight_at_close"] + daily["actual_index_equity_weight_at_close"]
    daily["actual_rf_fraction_of_equity"] = daily["actual_rf_equity_weight_at_close"].div(equity.where(equity > 1e-12))
    daily["stock_fraction_tracking_gap_at_close"] = daily["actual_rf_fraction_of_equity"] - daily["applied_stock_fraction"]
    opening = output["sleeve_daily"].pivot(index=["portfolio", "trade_date"], columns="sleeve", values="opening_weight").fillna(0)
    opening = opening.reindex(columns=["RF", "INDEX", "CASH"], fill_value=0).rename(columns={
        "RF": "actual_rf_equity_weight_at_open", "INDEX": "actual_index_equity_weight_at_open",
        "CASH": "actual_cash_weight_at_open",
    })
    daily = daily.merge(opening, left_on=["portfolio", "trade_date"], right_index=True, validate="one_to_one")
    opening_equity = daily["actual_rf_equity_weight_at_open"] + daily["actual_index_equity_weight_at_open"]
    daily["actual_rf_fraction_of_equity_at_open"] = daily["actual_rf_equity_weight_at_open"].div(opening_equity.where(opening_equity > 1e-12))
    daily["stock_fraction_tracking_gap_at_open"] = daily["actual_rf_fraction_of_equity_at_open"] - daily["applied_stock_fraction"]
    counts = output["sleeve_daily"].pivot(index=["portfolio", "trade_date"], columns="sleeve", values="instrument_count").fillna(0)
    counts = counts.reindex(columns=["RF", "INDEX"], fill_value=0).rename(columns={
        "RF": "rf_stock_count", "INDEX": "industry_index_count",
    }).astype(int)
    daily = daily.merge(counts, left_on=["portfolio", "trade_date"], right_index=True, validate="one_to_one")
    daily["total_instrument_count"] = daily["stock_count"]
    if not daily["rf_stock_count"].add(daily["industry_index_count"]).eq(daily["total_instrument_count"]).all():
        raise AssertionError("RF stock and synthetic index counts do not reconcile to the funded engine")
    output["daily"] = daily
    output["book_audit"] = pd.concat(book_audits, ignore_index=True)
    schedule = decisions.loc[decisions["monthly_rebalance"]].copy()
    output.update(monthly=_monthly_results(daily, schedule, calendar), decisions=decisions, schedule=schedule,
                  targets=reference.get("monthly_targets"), shadow_daily=pd.DataFrame(), execution_drag=pd.DataFrame())
    basis = cfg["hybrid"].get("index_return_basis", "price_index")
    metadata = {
        "execution_engine": "Unchanged rf_rf_v2.execution._simulate_one",
        "source_stock_arrays": "Read-only original arrays; shallow data view; one-row synthetic append; whole-array conversion prohibited",
        "index_return_basis": basis,
        "synthetic_index_units": "IDX::industry units of supplied observed index open/close levels; not an ETF or constituent replication",
        "index_execution_assumptions": "Exact positive index open only; no verified index liquidity/limits/suspensions; missing quotes never fill",
        "synthetic_index_adv_cny_assumption": float(cfg["hybrid"].get("synthetic_index_adv_cny", 1e12)),
        "synthetic_index_codes": list(map(str, index_codes)),
        "costs": "Same configured dated/assumed stock transaction-cost schedule applied to synthetic index units; no invented ETF fee or tracking adjustment",
        "dividend_interpretation": "Price indices omit cash dividends unless the user explicitly supplies aligned total-return levels; HFQ stock returns are a different return convention",
        "industry_matching": "Reference RF industry weights are matched at each desired instruction; actual weights drift and fills can be blocked",
        "execution_clock": "Close-t allocation, next observed stock-session open; previous holdings bear overnight gaps before orders",
        "funding": "Sells first; cash net of actual costs funds proportional buys; no shorts or leverage",
        "failed_refit_buy_gate": "Inherited V2 gate blocks all new buys, including industry indices, throughout unavailable RF state; this is not a passive index arm during outages",
        "failed_month_reconciliation": settings["skip_policy"],
        "failed_month_mix_qualification": "The inherited sells-only nominal-target reset can differ from the latest desired stock/index mix; requested versus achieved weights are retained",
        "retry_buys": bool(cfg["risk"].get("retry_buys", True)),
        "detail_storage": "All arms retain monthly disk-backed holdings, stock/index PnL, trades, events and state checkpoints",
        "instrument_counts": "Legacy stock_count includes both sleeves; use rf_stock_count and industry_index_count for separate closing counts, or total_instrument_count for their sum",
        "cash": "Original intended RF cash plus optional total-equity reserve; actual cash also reflects fees, drift and blocked orders",
        "beta": "A target based on estimated betas is not a guarantee of realized or achieved beta",
        "terminal_policy": settings["terminal_policy"],
        "dated_cost_schedule_present": not fees.empty,
    }
    output["metadata"] = metadata
    root = Path(run_dir)
    atomic_json(root / "portfolio_accounting_metadata.json", metadata)
    atomic_json(root / "portfolio_ledger_manifest.json", {key: value.manifest() for key, value in output.items()
                if isinstance(value, ParquetLedger)})
    atomic_json(root / "candidate_book_manifest.json", {
        "root": str(book_root.resolve()), "portfolios": names,
        "allocation_rows_sha256": hashlib.sha256(decisions.to_json(date_format="iso", orient="split").encode()).hexdigest(),
    })
    # Export compact results here: the notebook invokes this stage directly.
    # Detailed ledgers remain metadata-only handles to monthly Parquet files.
    portfolio_root = root / "portfolios"
    portfolio_root.mkdir(parents=True, exist_ok=True)
    output["daily"].to_csv(portfolio_root / "daily.csv", index=False)
    output["daily"].to_parquet(portfolio_root / "daily.parquet", index=False)
    for key in ["monthly", "decisions", "schedule"]:
        output[key].to_csv(portfolio_root / f"{key}.csv", index=False)
    output["sleeve_daily"].to_parquet(portfolio_root / "sleeve_daily.parquet", index=False)
    output["book_audit"].to_parquet(portfolio_root / "book_audit.parquet", index=False)
    output["paths"] = {key: str((portfolio_root / filename).resolve()) for key, filename in {
        "daily_csv": "daily.csv", "daily_parquet": "daily.parquet", "monthly": "monthly.csv",
        "decisions": "decisions.csv", "schedule": "schedule.csv", "sleeve_daily": "sleeve_daily.parquet",
        "book_audit": "book_audit.parquet",
    }.items()}
    return output
