"""Cash-funded monthly RF/A-share-index allocation using the frozen V2 engine.

Only the small configured index matrices are materialized. Stock memmaps and
the original industry panel remain unchanged; each arm owns a funded ledger.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.cache import atomic_json, get_cache_context
from portfolio_execution.equity_simulator.core.ledgers import ParquetLedger
from portfolio_execution.equity_simulator.core.portfolio import (
    _calendar_and_codes, _load_cost_schedule, _materialize_ledger,
    _monthly_results, _settings, _terminal_events,
)
from portfolio_execution.equity_simulator.execution import _simulate_one
from risk_control.beta_overlay.execution import RowAppendedArray, _cache_key, _sleeve_summary, _stock_array

from .books import INDEX_PREFIX, build_candidate_book, parse_index_weights


def _index_arrays(data, indices, cfg):
    """Exact opens fill orders; causal carried marks only value positions."""
    calendar, _ = _calendar_and_codes(data)
    frames = {}
    for field in ["open", "close"]:
        frame = indices[field].copy()
        frame.index = pd.to_datetime(frame.index, errors="raise").normalize()
        frame.columns = frame.columns.astype(str)
        if frame.index.has_duplicates or frame.columns.has_duplicates:
            raise ValueError("Index quote dates and identifiers must be unique")
        frames[field] = frame
    if set(frames["open"].columns) != set(frames["close"].columns):
        raise ValueError("Index open/close panels must have identical configured codes")
    codes = pd.Index(sorted(frames["open"].columns))
    if not len(codes):
        raise ValueError("No configured index prices")
    quotes = {}
    for field, frame in frames.items():
        exact = frame.reindex(index=calendar, columns=codes).astype(float)
        quotes[field] = exact.where(np.isfinite(exact) & exact.gt(0))
    exact_open, exact_close = quotes["open"], quotes["close"]
    mark_close = exact_close.combine_first(exact_open).ffill()
    mark_open = exact_open.combine_first(mark_close.shift(1))
    observed = exact_close.notna() | exact_open.notna()
    grid = pd.DataFrame(np.broadcast_to(calendar.to_numpy()[:, None], observed.shape),
                        index=calendar, columns=codes)
    age = (grid - grid.where(observed).ffill()) / pd.Timedelta(days=1)
    adv = float(cfg.get("v22_execution", {}).get("synthetic_index_adv_cny", 1e12))
    if not np.isfinite(adv) or adv <= 0:
        raise ValueError("Synthetic-index ADV assumption must be positive and finite")
    shape = exact_open.shape
    return codes, {
        "open": exact_open.to_numpy(), "close_exact": exact_close.to_numpy(),
        "mark_open": mark_open.to_numpy(), "mark_close": mark_close.to_numpy(),
        "raw_open": exact_open.to_numpy(), "age": age.to_numpy(dtype=float),
        "upper": np.broadcast_to(np.nan, shape), "lower": np.broadcast_to(np.nan, shape),
        "suspended": np.broadcast_to(False, shape), "adv": np.broadcast_to(adv, shape),
    }


def extend_market(data, indices, cfg):
    """Append index row adapters to a shallow view without replacing industry."""
    calendar, stocks = _calendar_and_codes(data)
    index_codes, synthetic = _index_arrays(data, indices, cfg)
    appended = pd.Index([INDEX_PREFIX + str(code) for code in index_codes])
    if len(stocks.intersection(appended)):
        raise ValueError("Synthetic index identifiers collide with RF stock identifiers")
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
    extended["codes"] = stocks.append(appended)
    master = data.get("security_master", pd.DataFrame(index=stocks)).copy()
    if "ts_code" in master:
        master = master.set_index("ts_code")
    master.index = master.index.astype(str)
    if master.index.has_duplicates:
        raise ValueError("RF security master has duplicate identifiers")
    extended["security_master"] = master.reindex(extended["codes"])
    if data.get("delisting_dates") is not None:
        dates = data["delisting_dates"]
        if not isinstance(dates, pd.Series):
            dates = pd.Series(dates, index=stocks)
        dates = dates.copy()
        dates.index = dates.index.astype(str)
        extended["delisting_dates"] = dates.reindex(extended["codes"])
    return extended, arrays, index_codes


def _decisions(allocation_result, calendar):
    """Freeze strictly next-session, monthly-only allocation instructions."""
    out = allocation_result["daily"].copy()
    required = {"portfolio", "signal_date", "execution_date", "rf_fraction", "index_weights_json",
                "exposure_multiplier", "allocation_rebalance", "monthly_rebalance", "rf_available", "rf_formation_date"}
    if required.difference(out):
        raise ValueError(f"Allocation decisions lack {sorted(required.difference(out))}")
    for column in ["signal_date", "execution_date", "rf_formation_date"]:
        out[column] = pd.to_datetime(out[column], errors="raise").dt.normalize()
    if out.duplicated(["portfolio", "signal_date"]).any() or out.duplicated(["portfolio", "execution_date"]).any():
        raise ValueError("Candidates require unique signal and execution dates")
    signal_positions = calendar.get_indexer(out["signal_date"])
    execution_positions = calendar.get_indexer(out["execution_date"])
    if (signal_positions < 0).any() or (execution_positions - signal_positions != 1).any():
        raise ValueError("Allocation must execute exactly one observed stock session after its signal")
    for column in ["rf_fraction", "exposure_multiplier"]:
        values = pd.to_numeric(out[column], errors="raise")
        if not np.isfinite(values).all() or not values.between(0, 1).all():
            raise ValueError(f"Invalid unlevered allocation column: {column}")
        out[column] = values.astype(float)
    for row in out.itertuples(index=False):
        indices = parse_index_weights(row.index_weights_json)
        if float(row.rf_fraction) + sum(indices.values()) > 1 + 1e-10:
            raise ValueError("RF capital and raw index targets exceed the capital budget")
    out = out.sort_values(["portfolio", "signal_date"]).reset_index(drop=True)
    if not out["allocation_rebalance"].astype(bool).eq(out["monthly_rebalance"].astype(bool)).all():
        raise ValueError("V2.2 monthly allocation dates must match the frozen RF formation schedule")
    # Exposures and nominal allocations may change only at announced formations.
    # Daily close rows describe drift/retries; they are never fresh daily targets.
    for name, part in out.groupby("portfolio", sort=False):
        previous = None
        for row in part.to_dict("records"):
            instruction = (float(row["rf_fraction"]), float(row["exposure_multiplier"]),
                           tuple(sorted(parse_index_weights(row["index_weights_json"]).items())))
            if previous is not None and instruction != previous and not bool(row["allocation_rebalance"]):
                raise ValueError(f"Intramonth allocation reset requested for {name}")
            previous = instruction
    changed_k = out.groupby("portfolio", sort=False)["exposure_multiplier"].diff().abs().gt(1e-12)
    out["exposure_changed"] = changed_k | (out["allocation_rebalance"].astype(bool) & out["portfolio"].ne("RF_ONLY"))
    first = out.groupby("portfolio", sort=False).cumcount().eq(0)
    out.loc[first, "exposure_changed"] = True
    defaults = {"forecast_ready": False, "volatility_forecast_annual": np.nan,
                "downside_var_loss": np.nan, "raw_exposure_multiplier": out["exposure_multiplier"],
                "cap_vol": 1.0, "cap_downside": out["exposure_multiplier"], "cap_both": out["exposure_multiplier"]}
    for key, value in defaults.items():
        if key not in out:
            out[key] = value
    out["success"] = out["rf_available"].astype(bool)
    out["formation_date"] = out["rf_formation_date"]
    return out


def run_portfolios(assets, allocation_result, cfg, run_dir):
    """Execute independent monthly RF/index/cash arms; no fitting occurs here."""
    data, reference, indices = assets["data"], assets["reference"], assets["indices"]
    policy = cfg.get("v22_execution", {}).get("shared_failed_rf_policy", "inherit_all_buy_gate")
    if policy != "inherit_all_buy_gate":
        raise ValueError("V2.2 requires the inherited shared failed-RF all-buy gate")
    extended, arrays, index_codes = extend_market(data, indices, cfg)
    calendar, _ = _calendar_and_codes(extended)
    decisions = _decisions(allocation_result, calendar)
    names = list(decisions["portfolio"].drop_duplicates())
    if any(not str(name).replace("_", "").isalnum() for name in names):
        raise ValueError("Portfolio names require letters, digits and underscores")
    inherited = dict(cfg)
    inherited["portfolio"] = {**cfg["portfolio"], "controls": ["C01"]}
    settings = _settings(inherited)
    settings.update(controls=names, details=set(names), save_holdings=True, shadow=False)
    cache = get_cache_context(cfg, stage="v22_execution/" + _cache_key(reference, decisions))
    fees, terminals = _load_cost_schedule(cfg), _terminal_events(extended, cfg)
    chunks = {key: [] for key in ["daily", "trades", "holdings", "stock_pnl", "sector_pnl", "events"]}
    audits, book_root = [], Path(run_dir) / "candidate_books"
    for name in names:
        print(f"Simulating {name}: monthly funded RF/index/cash ledger, next-open execution", flush=True)
        book, audit = build_candidate_book(reference, decisions, book_root, name, index_codes,
                                            data=extended, arrays=arrays, cfg=cfg)
        audits.append(audit)
        part = _simulate_one(name, extended, {**reference, "book": book}, decisions, cfg,
                             settings, arrays, fees, terminals, cache)
        book.clear_cache()
        for key, value in part.items():
            chunks[key].append(value)
    output = {"daily": pd.concat(chunks.pop("daily"), ignore_index=True)}
    root = Path(run_dir)
    for key, values in chunks.items():
        ledger = ParquetLedger(tuple(path for item in values for path in item.paths), sum(len(item) for item in values))
        output[key] = _materialize_ledger(ledger, cache.path("ledgers"), root / "portfolio_ledgers")
    output["sleeve_daily"] = _sleeve_summary(output["daily"], output["stock_pnl"], output["holdings"])
    daily = output["daily"]
    for mark, measure in [("close", "end_weight"), ("open", "opening_weight")]:
        sleeve = output["sleeve_daily"].pivot(index=["portfolio", "trade_date"], columns="sleeve", values=measure)
        sleeve = sleeve.reindex(columns=["RF", "INDEX", "CASH"], fill_value=0).fillna(0).rename(columns={
            "RF": f"actual_rf_equity_weight_at_{mark}", "INDEX": f"actual_index_equity_weight_at_{mark}",
            "CASH": f"actual_cash_weight_at_{mark}",
        })
        daily = daily.merge(sleeve, left_on=["portfolio", "trade_date"], right_index=True, validate="one_to_one")
    counts = output["sleeve_daily"].pivot(index=["portfolio", "trade_date"], columns="sleeve", values="instrument_count")
    counts = counts.reindex(columns=["RF", "INDEX"], fill_value=0).fillna(0).rename(columns={
        "RF": "rf_stock_count", "INDEX": "alternative_index_count",
    }).astype(int)
    daily = daily.merge(counts, left_on=["portfolio", "trade_date"], right_index=True, validate="one_to_one")
    daily["total_instrument_count"] = daily["stock_count"]
    if not daily.rf_stock_count.add(daily.alternative_index_count).eq(daily.total_instrument_count).all():
        raise AssertionError("Separate RF/index instrument counts do not reconcile")
    instruction_columns = ["portfolio", "execution_date", "rf_fraction", "index_weights_json", "allocation_rebalance"]
    daily = daily.merge(decisions[instruction_columns].rename(columns={"execution_date": "trade_date",
                        "rf_fraction": "applied_rf_capital_fraction"}), on=["portfolio", "trade_date"], validate="one_to_one")
    output["daily"] = daily
    output["book_audit"] = pd.concat(audits, ignore_index=True)
    schedule = decisions.loc[decisions["monthly_rebalance"]].copy()
    output.update(monthly=_monthly_results(daily, schedule, calendar), decisions=decisions, schedule=schedule,
                  targets=reference.get("monthly_targets"), shadow_daily=pd.DataFrame(), execution_drag=pd.DataFrame())
    metadata = {
        "execution_engine": "Unchanged rf_rf_v2.execution._simulate_one",
        "allocation_frequency": "Monthly at frozen RF formation closes; next observed session open; intramonth units drift and existing orders may retry",
        "reference_book": "RF_ONLY preserves the frozen RF book exactly. Other arms use joint RF/index/cash nominal units reset only at monthly opens",
        "risk_scaling": "One exposure_multiplier applies once to unscaled joint reference weights; no leverage",
        "source_arrays": "Read-only stock memmaps; one-row synthetic-index append; original industry panel retained for RF proxy inputs",
        "index_return_basis": cfg.get("indices", {}).get("return_basis", "price_index"),
        "synthetic_index_codes": list(map(str, index_codes)),
        "synthetic_index_units": "IDX::raw-code observed index level units; proxy allocation research rather than an ETF execution claim",
        "synthetic_index_adv_cny_assumption": float(cfg.get("v22_execution", {}).get("synthetic_index_adv_cny", 1e12)),
        "index_execution": "Exact positive index opens only; no verified index capacity, lot, suspension or price-limit rules; missing opens cannot fill",
        "index_costs": "Same assumed/dated stock transaction-cost schedule applied to index proxy units; no ETF tracking or management fees invented",
        "return_conventions": "Price indices omit dividends. Original HFQ stocks retain their original adjusted-return convention",
        "overnight_pnl": "Existing holdings bear signal-to-open gaps before any opening orders",
        "funding": "Actual sales net of costs fund proportionally scaled buys; no negative cash, shorts or leverage",
        "failed_refit_buy_gate": "All new buys, including indices, blocked throughout unavailable RF state until a successful RF refit",
        "failed_month_policy": settings["skip_policy"],
        "failed_month_qualification": "Inherited failed-month sells-only nominal-target reset may differ from current requested index mix; inspect achieved sleeve weights",
        "buy_retries": bool(cfg.get("risk", {}).get("retry_buys", True)),
        "terminal_policy": settings["terminal_policy"],
        "cash_rate": settings["cash_rate"],
        "cash_attribution": "Planned RF residual cash, index nonqualification, ES reserves, fees, drift and blocked orders all affect achieved cash",
        "dated_cost_schedule_present": not fees.empty,
        "detail_storage": "Monthly Parquet holdings, trades, PnL, events, candidate books and inherited execution checkpoints",
    }
    output["metadata"] = metadata
    atomic_json(root / "portfolio_accounting_metadata.json", metadata)
    atomic_json(root / "portfolio_ledger_manifest.json", {key: value.manifest() for key, value in output.items()
                if isinstance(value, ParquetLedger)})
    atomic_json(root / "candidate_book_manifest.json", {
        "root": str(book_root.resolve()), "portfolios": names,
        "allocation_rows_sha256": hashlib.sha256(decisions.to_json(date_format="iso", orient="split").encode()).hexdigest(),
    })
    portfolio_root = root / "portfolios"
    portfolio_root.mkdir(parents=True, exist_ok=True)
    daily.to_csv(portfolio_root / "daily.csv", index=False)
    daily.to_parquet(portfolio_root / "daily.parquet", index=False)
    for key in ["monthly", "decisions", "schedule"]:
        output[key].to_csv(portfolio_root / f"{key}.csv", index=False)
    for key in ["sleeve_daily", "book_audit"]:
        output[key].to_parquet(portfolio_root / f"{key}.parquet", index=False)
    output["paths"] = {key: str((portfolio_root / filename).resolve()) for key, filename in {
        "daily_csv": "daily.csv", "daily_parquet": "daily.parquet", "monthly": "monthly.csv",
        "decisions": "decisions.csv", "schedule": "schedule.csv", "sleeve_daily": "sleeve_daily.parquet",
        "book_audit": "book_audit.parquet",
    }.items()}
    return output
