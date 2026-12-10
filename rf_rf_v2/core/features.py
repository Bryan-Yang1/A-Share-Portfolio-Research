"""Causal industry signals and a version-aware monthly forty-factor stock panel.

The fixed candidate library is computed before model selection. Financial fields
are never statistically imputed here, and missing flow components are not zeros.
Financial vintages in the current downloads remain explicitly unverified.
"""
from __future__ import annotations

from pathlib import Path
import gc
import json
import os
import time
import uuid

from .cache import atomic_json, file_digest, get_cache_context
from .panels import MonthlyPanel, write_month_partition
from .storage import create_array, flush_array, iter_stock_blocks, release_array_pages, guard_working_memory
import numpy as np
import pandas as pd
import polars as pl

FEATURE_IDS = [f"F{i:02d}" for i in range(1, 41)]
INDUSTRIAL_ONLY = {3, 4, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 19, 22, 23}
FINANCIAL_REQUIREMENTS = {
    1: [("income", "n_income_attr_p", "ttm")],
    2: [("balancesheet", "total_hldr_eqy_exc_min_int", "stock")],
    3: [("cashflow", "n_cashflow_act", "ttm")],
    4: [("income", "revenue", "ttm")],
    5: [("income", "n_income_attr_p", "ttm"), ("balancesheet", "total_hldr_eqy_exc_min_int", "avg")],
    6: [("income", "n_income", "ttm"), ("balancesheet", "total_assets", "avg")],
    7: [("income", "revenue", "ttm"), ("income", "oper_cost", "ttm")],
    8: [("income", "n_income", "ttm"), ("income", "revenue", "ttm")],
    9: [("cashflow", "n_cashflow_act", "ttm"), ("income", "n_income", "ttm")],
    10: [("income", "n_income", "ttm"), ("cashflow", "n_cashflow_act", "ttm"), ("balancesheet", "total_assets", "avg")],
    11: [("balancesheet", "total_liab", "stock"), ("balancesheet", "total_assets", "stock")],
    12: [("balancesheet", "total_ncl", "stock"), ("balancesheet", "total_hldr_eqy_exc_min_int", "stock")],
    13: [("balancesheet", "fix_assets", "stock"), ("balancesheet", "total_assets", "stock")],
    14: [("balancesheet", "total_cur_assets", "stock"), ("balancesheet", "total_cur_liab", "stock")],
    15: [("balancesheet", "total_cur_assets", "stock"), ("balancesheet", "inventories", "stock"), ("balancesheet", "total_cur_liab", "stock")],
    16: [("balancesheet", "money_cap", "stock"), ("balancesheet", "total_assets", "stock")],
    17: [("income", "revenue", "ttm"), ("income", "revenue", "ttm_prior")],
    18: [("income", "n_income_attr_p", "ttm"), ("income", "n_income_attr_p", "ttm_prior")],
    19: [("cashflow", "n_cashflow_act", "ttm"), ("cashflow", "n_cashflow_act", "ttm_prior")],
    20: [("income", "n_income_attr_p", "ttm"), ("balancesheet", "total_hldr_eqy_exc_min_int", "avg"),
         ("income", "n_income_attr_p", "ttm_prior"), ("balancesheet", "total_hldr_eqy_exc_min_int", "avg_prior")],
    21: [("balancesheet", "total_assets", "stock"), ("balancesheet", "total_assets", "prior")],
    22: [("income", "revenue", "ttm"), ("balancesheet", "total_assets", "avg")],
    23: [("income", "oper_cost", "ttm"), ("balancesheet", "inventories", "avg")],
}


def _safe_ratio(a, b, positive=True):
    if not np.isfinite(a) or not np.isfinite(b) or (b <= 0 if positive else abs(b) <= 1):
        return np.nan
    return a / b


def _formula(identifier, v, mc, growth_floor=1.):
    """All monetary inputs and market capitalizations are CNY."""
    if identifier in {1, 2, 3, 4}:
        return _safe_ratio(v[0], mc)
    if identifier in {5, 6, 8, 9, 11, 12, 13, 14, 16, 22, 23}:
        return _safe_ratio(v[0], v[1])
    if identifier in {7, 10, 15}:
        return _safe_ratio(v[0] - v[1], v[0] if identifier == 7 else v[2])
    if identifier in {17, 21}:
        value = _safe_ratio(v[0], v[1])
        return value - 1 if np.isfinite(value) else np.nan
    if identifier in {18, 19}:
        return (v[0] - v[1]) / abs(v[1]) if abs(v[1]) > growth_floor else np.nan
    if identifier == 20:
        return _safe_ratio(v[0], v[1]) - _safe_ratio(v[2], v[3])
    raise ValueError(identifier)


def _component(state, table, field, quarter, kind):
    """Return value and actual component rows, enforcing compatible company type."""
    def stock(q):
        record = state[table].get(q)
        if record is None or not np.isfinite(record.get(field, np.nan)):
            return None
        return float(record[field]), [record]
    def ttm(q):
        if q.quarter == 4:
            return stock(q)
        pieces = [stock(pd.Period(year=q.year-1, quarter=4, freq="Q-DEC")), stock(q), stock(q-4)]
        if any(p is None for p in pieces):
            return None
        return pieces[0][0] + pieces[1][0] - pieces[2][0], sum([p[1] for p in pieces], [])
    if kind == "stock":
        return stock(quarter)
    if kind == "prior":
        return stock(quarter-4)
    if kind == "ttm":
        return ttm(quarter)
    if kind == "ttm_prior":
        return ttm(quarter-4)
    if kind in {"avg", "avg_prior"}:
        q = quarter if kind == "avg" else quarter-4
        a, b = stock(q), stock(q-4)
        if a is None or b is None:
            return None
        # Average balance ratios require both stocks positive, not just their mean.
        value = (a[0]+b[0])/2 if a[0] > 0 and b[0] > 0 else np.nan
        return value, a[1]+b[1]
    raise ValueError(kind)


def _block_positions(code_positions, codes):
    """Global monthly row positions for a deterministic security block."""
    arrays = [code_positions[code] for code in codes if code in code_positions]
    return np.sort(np.concatenate(arrays)) if arrays else np.empty(0, dtype=np.int64)


def _checked_block(cache, key, positions):
    cached = cache.load_frame(key)
    if cached is None:
        return None
    if "_row_position" not in cached or not np.array_equal(cached["_row_position"].to_numpy(), positions):
        raise ValueError(f"Feature checkpoint row identity mismatch: {key}; rebuild the cache")
    return cached


def _progress(label, done, total, started, cached=False):
    state = "reused" if cached else "saved"
    elapsed = (time.perf_counter()-started)/60
    print(f"{label}: {done:,}/{total:,} securities; block {state}; elapsed {elapsed:.1f} min", flush=True)


def _financial_snapshot(states, date, cfg):
    """Re-evaluate a financial state only when a disclosure changes its contents.

    F01--F04 are kept as CNY numerators until the current formation market cap
    is applied. All other formulas, company-type gates, quarter search order,
    fiscal-age gates, and underlying availability dates match the original code.
    """
    values = np.full(23, np.nan)
    applicable = np.ones(23, dtype=bool)
    anchors = np.full(23, np.datetime64("NaT"), dtype="datetime64[ns]")
    availability = anchors.copy()
    all_records = [record for state in states.values() for record in state.values()]
    company_type = (str(max(all_records, key=lambda record: (record["end_date"], record["available_at"])).get("comp_type", "UNKNOWN"))
                    if all_records else "UNKNOWN")
    quarters = sorted(set(quarter for state in states.values() for quarter in state), reverse=True)
    max_age = int(cfg["accounting"].get("max_fiscal_period_age_calendar_days", 550))
    floor = float(cfg["accounting"].get("growth_denominator_floor_cny", 1.))
    memo = {}
    for identifier, requirements in FINANCIAL_REQUIREMENTS.items():
        column = identifier-1
        if identifier in INDUSTRIAL_ONLY and company_type != "1":
            applicable[column] = company_type not in {"2", "3", "4"}
            continue
        for quarter in quarters:
            period_end = quarter.end_time.normalize()
            if (date-period_end).days > max_age:
                break
            if period_end > date:
                continue
            components = []
            for table, field, kind in requirements:
                key = table, field, quarter, kind
                if key not in memo:
                    memo[key] = _component(states, table, field, quarter, kind)
                components.append(memo[key])
            if any(component is None for component in components):
                continue
            lineage = [record for component in components for record in component[1]]
            if any(str(record.get("comp_type")) != company_type for record in lineage):
                continue
            availability[column] = max(record["available_at"] for record in lineage)
            anchors[column] = period_end
            arguments = [component[0] for component in components]
            values[column] = _formula(identifier, arguments, 1., floor)
            break
    future_ends = [record["end_date"] for record in all_records if record["end_date"] > date]
    next_fiscal_activation = min(future_ends) if future_ends else pd.NaT
    return values, applicable, anchors, availability, company_type, next_fiscal_activation


def _financial_block(panel, positions, data, cfg, table_groups, heartbeat_seconds):
    n = len(positions)
    values = np.full((n, 23), np.nan)
    applicable = np.ones((n, 23), dtype=bool)
    anchors = np.full((n, 23), np.datetime64("NaT"), dtype="datetime64[ns]")
    availability = anchors.copy()
    company_types = np.full(n, "UNKNOWN", dtype=object)
    base = panel.loc[positions, ["formation_date", "ts_code", "market_cap_cny"]].reset_index(drop=True)
    max_age = int(cfg["accounting"].get("max_fiscal_period_age_calendar_days", 550))
    last_heartbeat = time.perf_counter()
    for code, local_positions in base.groupby("ts_code", sort=False).indices.items():
        states = {table: {} for table in data["financials"]}
        pointers = {table: 0 for table in states}
        # Convert only this security's records to Python objects. A whole-table
        # records dictionary previously multiplied fundamental-data RAM usage.
        streams = {}
        for table, records in data["financials"].items():
            index = table_groups[table].get(code, [])
            streams[table] = (records.iloc[index].sort_values(["available_at", "end_date"]).to_dict("records")
                              if len(index) else [])
        snapshot = None
        next_fiscal_activation = pd.NaT
        for position in sorted(local_positions, key=lambda item: base.at[item, "formation_date"]):
            date = base.at[position, "formation_date"]
            changed = snapshot is None or (pd.notna(next_fiscal_activation) and next_fiscal_activation <= date)
            for table, stream in streams.items():
                pointer = pointers[table]
                while pointer < len(stream) and stream[pointer]["available_at"] <= date:
                    record = stream[pointer]
                    states[table][record["end_date"].to_period("Q-DEC")] = record
                    pointer += 1
                    changed = True
                pointers[table] = pointer
            if changed:
                snapshot = _financial_snapshot(states, date, cfg)
            current, applies, periods, disclosed, company_type, next_fiscal_activation = snapshot
            values[position] = current
            applicable[position] = applies
            anchors[position] = periods
            availability[position] = disclosed
            company_types[position] = company_type
            # Time advances without a new disclosure: old anchors can expire,
            # but an expired anchor cannot reveal an otherwise newer quarter.
            too_old = (np.datetime64(date, "ns")-periods) > np.timedelta64(max_age, "D")
            values[position, too_old] = np.nan
            anchors[position, too_old] = np.datetime64("NaT")
            availability[position, too_old] = np.datetime64("NaT")
            market_cap = base.at[position, "market_cap_cny"]
            for column in range(4):
                values[position, column] = _safe_ratio(values[position, column], market_cap)
        if time.perf_counter()-last_heartbeat >= heartbeat_seconds:
            print(f"Financial factors: working on {code}; checkpoint follows this security block", flush=True)
            last_heartbeat = time.perf_counter()
    values[~np.isfinite(values)] = np.nan
    result = {"_row_position": positions, "comp_type": company_types}
    for column in range(23):
        name = f"F{column+1:02d}"
        result[name] = values[:, column]
        result[name+"__applicable"] = applicable[:, column]
        result[name+"__anchor_period"] = anchors[:, column]
        result[name+"__available_at"] = availability[:, column]
    return pd.DataFrame(result, copy=False)


def _save_feature_block(cache, key, frame, stock_batch_size):
    """Commit a bounded stock block with range-readable row groups.

    Rows remain ordered by their original global monthly coordinate. Twelve
    months per row group balances predicate pruning with Parquet footer size;
    month assembly below reads only the intersecting groups and projected data.
    """
    path = cache.path(key, ".parquet")
    temporary = path.with_name(path.name+".part-"+uuid.uuid4().hex)
    try:
        frame.to_parquet(temporary, index=False,
                         row_group_size=max(1, int(stock_batch_size)*12))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    cache.mark_complete(key, {"format": "parquet", "rows": len(frame),
        "bytes": path.stat().st_size, "sha256": file_digest(path)})
    return path


def _build_financial_features(panel, data, cfg, cache):
    """Commit stock blocks without assembling an all-month financial matrix."""
    code_positions = panel.groupby("ts_code", sort=False).indices
    codes = pd.Index(sorted(code_positions))
    table_groups = {table: records.groupby("ts_code", sort=False).indices
                    for table, records in data.get("financials", {}).items()}
    block_size = int(cfg.get("runtime", {}).get("stock_batch_size", 32))
    heartbeat = float(cfg.get("runtime", {}).get("heartbeat_seconds", 30))
    started = time.perf_counter()
    paths = []
    for number, block in enumerate(iter_stock_blocks(len(codes), block_size)):
        positions = _block_positions(code_positions, codes[block])
        key = f"financial/block_{number:05d}"
        result = _checked_block(cache, key, positions)
        reused = result is not None
        if result is None:
            if not data.get("financials"):
                raise RuntimeError("Financial source tables were already released and an unfinished "
                    "checkpoint remains. Rerun the data-loading cell before rebuilding features.")
            guard_working_memory(cfg, max(1, len(positions))*23*8*8,
                                 "financial security-block calculation")
            result = _financial_block(panel, positions, data, cfg, table_groups, heartbeat)
            _save_feature_block(cache, key, result, block_size)
        paths.append(str(cache.path(key, ".parquet")))
        del result
        _progress("Financial factors", block.stop, len(codes), started, reused)
    del table_groups, code_positions
    # Source records and their group dictionaries have no further use once all
    # blocks are safely committed. Audits/source lineage remain in the outputs.
    data.pop("financials", None)
    gc.collect()
    print("Financial source tables released; complete factor/lineage blocks are on disk", flush=True)
    return paths


def _technical_parameters(cfg):
    opts = cfg.get("features", {})
    parameters = {"momentum_windows": [21, 63, 126, 252], "volatility_windows": [21, 63, 126],
        "turnover_windows": [21, 63], "traded_value_window": 21, "ma_windows": [20, 60],
        "rsi_window": 14, "macd_fast": 12, "macd_slow": 26, "macd_signal": 9,
        "macd_min_observed_sessions": 130, "drawdown_window": 63, "annualization": 252,
        "max_price_stale_calendar_days": 20}
    parameters.update(opts)
    parameters["macd_min_observed_sessions"] = opts.get("macd_warmup", opts.get("macd_min_observed_sessions", 130))
    if len(parameters["momentum_windows"]) != 4 or len(parameters["volatility_windows"]) != 3 or len(parameters["turnover_windows"]) != 2 or len(parameters["ma_windows"]) != 2:
        raise ValueError("Keep four momentum, three volatility, two turnover, two MA slots for F26–F40")
    for key in ["momentum_windows", "volatility_windows", "turnover_windows", "ma_windows"]:
        if any(int(value) != value or value < 1 for value in parameters[key]):
            raise ValueError(f"{key} must contain positive integers")
    if parameters["rsi_window"] < 1 or not 0 < parameters["macd_fast"] < parameters["macd_slow"] or parameters["macd_signal"] < 1:
        raise ValueError("Invalid RSI / MACD windows")
    return parameters


def _rsi_macd_block(valid_prices, quote_mask, row_days, row_columns, parameters, heartbeat_seconds):
    """Vectorize the identical Wilder/EMA recurrences across a security block.

    Seed gains/losses use the explicit first-N arithmetic mean. Unknown prices
    reset every state, while carried quotes do not increment observed counts.
    Only monthly values escape this bounded daily-history calculation.
    """
    n_codes = valid_prices.shape[1]
    n = int(parameters["rsi_window"])
    gains = np.empty((n, n_codes), dtype=np.float64)
    losses = np.empty_like(gains)
    seed_count = np.zeros(n_codes, dtype=np.int64)
    observed = np.zeros(n_codes, dtype=np.int64)
    g = np.full(n_codes, np.nan)
    loss_mean = g.copy()
    previous, fast, slow, signal = (g.copy() for _ in range(4))
    fast_a, slow_a, signal_a = [2/(parameters[key]+1) for key in ["macd_fast", "macd_slow", "macd_signal"]]
    rsi = np.full(len(row_days), np.nan)
    macd = rsi.copy()
    monthly = {}
    for position, day in enumerate(row_days):
        monthly.setdefault(int(day), []).append(position)
    last_heartbeat = time.perf_counter()
    for day in range(len(valid_prices)):
        prices = valid_prices[day]
        known = np.isfinite(prices)
        unknown = ~known
        for state in (g, loss_mean, previous, fast, slow, signal):
            state[unknown] = np.nan
        seed_count[unknown] = 0
        observed[unknown] = 0
        observed[known] += quote_mask[day, known]
        delta_known = known & np.isfinite(previous)
        gain = np.maximum(prices-previous, 0)
        loss = np.maximum(previous-prices, 0)
        seeded = delta_known & np.isfinite(g)
        g[seeded] = ((n-1)*g[seeded]+gain[seeded])/n
        loss_mean[seeded] = ((n-1)*loss_mean[seeded]+loss[seeded])/n
        seeding_columns = np.flatnonzero(delta_known & ~np.isfinite(g))
        if len(seeding_columns):
            gains[seed_count[seeding_columns], seeding_columns] = gain[seeding_columns]
            losses[seed_count[seeding_columns], seeding_columns] = loss[seeding_columns]
            seed_count[seeding_columns] += 1
            ready = seeding_columns[seed_count[seeding_columns] == n]
            if len(ready):
                g[ready] = gains[:, ready].mean(axis=0)
                loss_mean[ready] = losses[:, ready].mean(axis=0)
        initialize = known & ~np.isfinite(fast)
        advance = known & ~initialize
        fast[initialize] = prices[initialize]
        slow[initialize] = prices[initialize]
        signal[initialize] = 0.
        fast[advance] += fast_a*(prices[advance]-fast[advance])
        slow[advance] += slow_a*(prices[advance]-slow[advance])
        signal[advance] += signal_a*((fast[advance]-slow[advance])-signal[advance])
        previous[known] = prices[known]
        if day in monthly:
            positions = np.asarray(monthly[day], dtype=np.int64)
            columns = row_columns[positions]
            good = np.isfinite(g[columns])
            target = positions[good]
            selected = columns[good]
            both_zero = (g[selected] == 0) & (loss_mean[selected] == 0)
            loss_zero = loss_mean[selected] == 0
            # Masked division avoids warnings on the explicit flat-price case.
            ratios = np.divide(g[selected], g[selected]+loss_mean[selected],
                               out=np.full(len(selected), .5), where=~both_zero)
            rsi[target] = np.where(both_zero, .5, np.where(loss_zero, 1., ratios))
            warmed = observed[columns] >= parameters["macd_min_observed_sessions"]
            selected = columns[warmed]
            macd[positions[warmed]] = 2*((fast[selected]-slow[selected])-signal[selected])/prices[selected]
        if time.perf_counter()-last_heartbeat >= heartbeat_seconds:
            print(f"Technical Wilder/EMA history: {day+1:,}/{len(valid_prices):,} sessions in current block", flush=True)
            last_heartbeat = time.perf_counter()
    return rsi, macd


def _technical_features(panel, data, cfg, cache):
    """Commit all F24--F40 on complete histories in bounded stock blocks."""
    parameters = _technical_parameters(cfg)
    r = data["calendar"].get_indexer(panel.formation_date)
    c = data["codes"].get_indexer(panel.ts_code)
    if (r < 0).any() or (c < 0).any():
        raise ValueError("Monthly feature coordinates outside daily market arrays")
    paths = []
    block_size = int(cfg.get("runtime", {}).get("stock_batch_size", 32))
    heartbeat = float(cfg.get("runtime", {}).get("heartbeat_seconds", 30))
    started = time.perf_counter()
    code_positions = panel.groupby("ts_code", sort=False).indices
    for number, block in enumerate(iter_stock_blocks(len(data["codes"]), block_size)):
        positions = _block_positions(code_positions, data["codes"][block])
        if not len(positions):
            continue
        key = f"technical/block_{number:05d}"
        result = _checked_block(cache, key, positions)
        reused = result is not None
        if result is None:
            guard_working_memory(cfg, len(data["calendar"])*(block.stop-block.start)*8*30,
                                 "technical security-block calculation")
            coords = r[positions], c[positions]-block.start
            frame = pd.DataFrame(np.asarray(data["close_hfq"][:, block]), index=data["calendar"])
            prices = frame.where(data["quote_age_days"][:, block] <= parameters["max_price_stale_calendar_days"])
            returns = prices.pct_change(fill_method=None)
            block_values = np.full((len(positions), 17), np.nan)
            def assign(identifier, calculated):
                block_values[:, identifier-24] = calculated.to_numpy()[coords]
            for identifier, field in [(24, "total_mv"), (25, "circ_mv")]:
                current = data[field][r[positions], c[positions]]*10000
                block_values[:, identifier-24] = np.log(np.where(current > 0, current, np.nan))
            for identifier, window in enumerate(parameters["momentum_windows"], 26):
                complete = prices.notna().rolling(window+1, min_periods=window+1).sum().eq(window+1)
                assign(identifier, (prices/prices.shift(window)-1).where(complete))
            for identifier, window in enumerate(parameters["volatility_windows"], 30):
                assign(identifier, returns.rolling(window, min_periods=window).std(ddof=1)*np.sqrt(parameters["annualization"]))
            turnover = pd.DataFrame(np.asarray(data["turnover_rate"][:, block]), index=data["calendar"])
            for identifier, window in enumerate(parameters["turnover_windows"], 33):
                assign(identifier, turnover.rolling(window, min_periods=window).mean()/100)
            amounts = pd.DataFrame(np.asarray(data["amount"][:, block]), index=data["calendar"]).rolling(
                parameters["traded_value_window"], min_periods=parameters["traded_value_window"]).mean()*1000
            assign(35, np.log(amounts.where(amounts > 0)))
            for identifier, window in enumerate(parameters["ma_windows"], 36):
                assign(identifier, prices/prices.rolling(window, min_periods=window).mean()-1)
            block_values[:, 38-24], block_values[:, 39-24] = _rsi_macd_block(
                prices.to_numpy(), data["quote_mask"][:, block], coords[0], coords[1], parameters, heartbeat)
            window = int(parameters["drawdown_window"])
            assign(40, prices/prices.rolling(window, min_periods=window).max()-1)
            block_values[~np.isfinite(block_values)] = np.nan
            result = pd.DataFrame(block_values, columns=FEATURE_IDS[23:])
            result.insert(0, "_row_position", positions)
            _save_feature_block(cache, key, result, block_size)
            del frame, prices, returns, complete, turnover, amounts, block_values
        paths.append(str(cache.path(key, ".parquet")))
        del result
        release_array_pages({field: data[field] for field in ["close_hfq", "quote_age_days", "quote_mask", "turnover_rate", "amount", "total_mv", "circ_mv"]})
        _progress("Technical factors", block.stop, len(data["codes"]), started, reused)
    return paths, parameters


def _industry_ma_masks(data, cfg, cache):
    """Persist only exact comparison masks; never allocate an all-stock daily MA."""
    p = cfg["industry"]
    dates = data["industry"]["close"].index
    if data["calendar"].get_indexer([dates[0]])[0] < p["stock_ma_window"]-1:
        raise ValueError("data.warmup_start is too recent for industry.stock_ma_window; request an earlier warm-up start")
    shape = len(data["calendar"]), len(data["codes"])
    directory = cache.path("industry_masks")
    known_path, up_path = directory/"ma_known.npy", directory/"above_ma.npy"
    existing = known_path.is_file() and up_path.is_file()
    known = create_array(directory, "ma_known", shape, dtype="bool", fill=False,
                         disk_backed=True, overwrite=not existing, order="F")
    above = create_array(directory, "above_ma", shape, dtype="bool", fill=False,
                         disk_backed=True, overwrite=not existing, order="F")
    block_size = int(cfg.get("runtime", {}).get("stock_batch_size", 32))
    started = time.perf_counter()
    for number, block in enumerate(iter_stock_blocks(shape[1], block_size)):
        key = f"industry_masks/block_{number:05d}"
        reused = existing and cache.completed(key)
        if not reused:
            prices = pd.DataFrame(np.asarray(data["close_hfq"][:, block]), index=data["calendar"])
            average = prices.rolling(p["stock_ma_window"], min_periods=p["stock_ma_window"]).mean().to_numpy()
            known[:, block] = np.isfinite(average)
            above[:, block] = prices.to_numpy() > average*(1+p["ma_distance_threshold"])
            flush_array(known, release_pages=True)
            flush_array(above, release_pages=True)
            cache.mark_complete(key, {"column_start": block.start, "column_stop": block.stop})
            del prices, average
        flush_array(data["close_hfq"], release_pages=True)
        _progress("Industry MA comparisons", block.stop, shape[1], started, reused)
    return known, above


def _industry_signals(data, cfg, run_dir, cache):
    """Recompute CI and MA diffusion; all industry parameters affect this run."""
    p = cfg["industry"]
    close = data["industry"]["close"]
    dates, industries = close.index, close.columns
    returns = close/close.shift(p["ci_return_window"])-1
    ranks = returns.rank(axis=1, method=p["ci_rank_method"])
    displacement = (ranks-ranks.shift(p["ci_rank_lag"])).abs()/len(industries)
    ci = displacement.mean(axis=1, skipna=False).to_frame("rank_displacement_mean")
    ci["ci_raw"] = ci.rank_displacement_mean.rolling(p["ci_vol_window"], min_periods=p["ci_vol_window"]).std(ddof=p["ci_std_ddof"])
    ci["ci_smooth"] = ci.ci_raw.rolling(p["ci_smooth_window"], min_periods=p["ci_smooth_window"]).mean()
    ci["ci_slope"] = ci.ci_smooth.diff(p["ci_slope_lag"])
    ci["regime"] = np.where(ci.ci_slope <= p["ci_slope_threshold"], "Momentum", "Reversal")
    ci.loc[ci.ci_slope.isna(), "regime"] = None
    ma_known, above_ma = _industry_ma_masks(data, cfg, cache)
    manifest_path = data["root"] / cfg["paths"]["constituent_weights"] / "_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    manifest = manifest.loc[manifest.index_code.isin(industries)].copy()
    quality_rows = []
    weight_root = manifest_path.parent.resolve()
    started = time.perf_counter()
    processed = 0
    expected_groups = len(set(dates.year))*len(industries)
    for year in sorted(set(dates.year)):
        rows = manifest.loc[manifest.year.eq(year)]
        if set(rows.index_code) != set(industries) or rows.index_code.duplicated().any():
            raise ValueError(f"Missing/duplicate weight manifest groups for {year}")
        for record in rows.sort_values("index_code").itertuples(index=False):
            file = (weight_root/str(record.file)).resolve()
            if not file.is_relative_to(weight_root) or not file.is_file():
                raise ValueError("Invalid weight manifest path")
            key = f"industry_quality/{record.index_code}_{year}"
            quality = cache.load_frame(key)
            reused = quality is not None
            if quality is None:
                # A single industry/year is bounded independently of the full
                # market and avoids the old all-industry annual weight copy.
                weights = pl.scan_parquet(str(file), hive_partitioning=False).select(
                    "trade_date", "ts_code", "index_code", "weight_pct", "is_estimated", "is_partial").collect(engine="streaming").to_pandas()
                weights["trade_date"] = pd.to_datetime(weights.trade_date).dt.normalize()
                weights = weights.loc[weights.trade_date.isin(dates)]
                if weights.duplicated(["trade_date", "ts_code", "index_code"]).any():
                    raise ValueError("Duplicate constituent-weight keys")
                if len(weights) and not weights.index_code.eq(record.index_code).all():
                    raise ValueError("Weight file industry differs from its manifest")
                r = data["calendar"].get_indexer(weights.trade_date)
                c = data["codes"].get_indexer(weights.ts_code)
                if (r < 0).any() or (c < 0).any():
                    raise ValueError("Weight constituent/date outside stock arrays")
                price = data["close_hfq"][r, c]
                fresh = (data["quote_age_days"][r, c] <= p["max_stale_calendar_days"]
                         if p["max_stale_calendar_days"] is not None else np.ones(len(weights), dtype=bool))
                valid_weight = np.isfinite(weights.weight_pct) & weights.weight_pct.ge(0)
                eligible = np.isfinite(price) & ma_known[r, c] & fresh & valid_weight
                if not p["include_estimated_weights"]:
                    eligible &= ~weights.is_estimated
                up = above_ma[r, c]
                weighted = pd.DataFrame({
                    "trade_date": weights.trade_date, "index_code": weights.index_code,
                    "weight_pct": weights.weight_pct, "ts_code": weights.ts_code,
                    "n_eligible": np.asarray(eligible, dtype=int),
                    "eligible_weight_pct": np.where(eligible, weights.weight_pct, 0),
                    "eligible_up_weight_pct": np.where(eligible & up, weights.weight_pct, 0),
                    "estimated_weight_pct": np.where(weights.is_estimated, weights.weight_pct, 0),
                    "stale_weight_pct": np.where(~fresh, weights.weight_pct, 0),
                    "input_partial": weights.is_partial | ~valid_weight})
                quality = weighted.groupby(["trade_date", "index_code"], as_index=False).agg(
                    total_weight_pct=("weight_pct", "sum"), n_constituents=("ts_code", "size"), n_eligible=("n_eligible", "sum"),
                    eligible_weight_pct=("eligible_weight_pct", "sum"), eligible_up_weight_pct=("eligible_up_weight_pct", "sum"),
                    estimated_weight_pct=("estimated_weight_pct", "sum"), stale_weight_pct=("stale_weight_pct", "sum"), input_partial=("input_partial", "max"))
                quality["coverage"] = quality.eligible_weight_pct/quality.total_weight_pct
                allowed = quality.eligible_weight_pct.gt(0) & quality.n_eligible.ge(p["minimum_eligible_constituents"]) & quality.coverage.add(1e-12).ge(p["minimum_eligible_weight_coverage"])
                if p["require_complete_weight_valuation"]:
                    allowed &= ~quality.input_partial
                quality["breadth"] = (quality.eligible_up_weight_pct/quality.eligible_weight_pct).where(allowed)
                cache.save_frame(key, quality)
                del weights, weighted, price, fresh, valid_weight, eligible, up
            quality_rows.append(quality)
            processed += 1
            print(f"Industry diffusion: {processed:,}/{expected_groups:,} industry/year groups; "
                  f"{record.index_code} {year} {'reused' if reused else 'saved'}; "
                  f"elapsed {(time.perf_counter()-started)/60:.1f} min", flush=True)
            release_array_pages({"close": data["close_hfq"], "age": data["quote_age_days"],
                                 "ma_known": ma_known, "above_ma": above_ma})
    quality = pd.concat(quality_rows, ignore_index=True).sort_values(["trade_date", "index_code"]).reset_index(drop=True)
    breadth = quality.pivot(index="trade_date", columns="index_code", values="breadth").reindex(index=dates, columns=industries)
    smooth = breadth.rolling(p["diffusion_smooth_window"], min_periods=p["diffusion_smooth_window"]).mean()
    vol = close.pct_change(fill_method=None).rolling(p["industry_vol_window"], min_periods=p["industry_vol_window"]).std(ddof=p["industry_vol_ddof"])
    if p["annualize_industry_volatility"]:
        vol *= np.sqrt(p["annualization"])
    momentum = smooth/vol.where(vol > p["industry_vol_floor"])
    reversal = -(close/close.shift(p["reversal_window"])-1)
    long = momentum.rename_axis(index="trade_date", columns="index_code").stack(dropna=False).rename("momentum_score").reset_index()
    long["reversal_score"] = reversal.stack(dropna=False).to_numpy()
    long = long.merge(ci.reset_index().rename(columns={ci.index.name or "index": "trade_date"}), on="trade_date", validate="many_to_one")
    long["industry_score"] = np.where(long.regime.eq("Momentum"), long.momentum_score, long.reversal_score)
    long.loc[long.regime.isna(), "industry_score"] = np.nan
    long = long.merge(quality, on=["trade_date", "index_code"], how="left", validate="one_to_one")
    if len(long) != len(dates)*len(industries):
        raise ValueError("Missing industry-day signal groups")
    long.to_parquet(run_dir / "industry_daily.parquet", index=False)
    return long, ci, quality


def _read_feature_month(paths, start, stop, label):
    """Read one formation range from committed blocks using Parquet statistics.

    This is a lazy, projected range scan, not a concatenation of every block in
    pandas. At most the requested formation is collected into memory. Stock
    checkpoints retain their original row coordinates for an exact join audit.
    """
    if not paths:
        raise ValueError(f"No {label} security-block checkpoints")
    frame = (pl.scan_parquet(paths, hive_partitioning=False)
             .filter((pl.col("_row_position") >= int(start)) &
                     (pl.col("_row_position") < int(stop)))
             .collect(engine="streaming").to_pandas()
             .sort_values("_row_position").reset_index(drop=True))
    if not np.array_equal(frame["_row_position"].to_numpy(),
                          np.arange(start, stop, dtype=np.int64)):
        raise ValueError(f"Incomplete or duplicate {label} checkpoint coordinates for formation rows {start}:{stop}")
    return frame.drop(columns="_row_position")


def _assemble_month(base, financial_paths, technical_paths, start, stop, data):
    """Attach metadata, complete raw factors, and disclosure lineage for one month."""
    panel = base.iloc[start:stop].reset_index(drop=True)
    r = data["calendar"].get_indexer(panel.formation_date)
    c = data["codes"].get_indexer(panel.ts_code)
    if (r < 0).any() or (c < 0).any():
        raise ValueError("Monthly membership coordinates outside daily market arrays")
    coords = r, c
    master = data["security_master"]
    metadata = pd.DataFrame({
        "formation_at": panel.formation_date+pd.Timedelta(hours=16),
        "listing_date": panel.ts_code.map(master.listing_date),
        "delisting_date": panel.ts_code.map(master.delisting_date),
        "circulating_cap_cny": data["circ_mv"][coords]*10000,
        "adv_cny": data["adv_cny"][coords],
        "quote_age_days": data["quote_age_days"][coords],
        "observed_price_sessions": data["observed_price_count"][coords],
        "ST": data["st_mask"][coords],
        "ST_snapshot_date_covered": data["st_coverage_known"][r]})
    financial = _read_feature_month(financial_paths, start, stop, "financial")
    technical = _read_feature_month(technical_paths, start, stop, "technical")
    for feature in FEATURE_IDS[:23]:
        financial[feature+"__anchor_age_days"] = (
            panel.formation_date-pd.to_datetime(financial[feature+"__anchor_period"])).dt.days.astype("Float32")
        if int(feature[1:]) <= 4:
            financial[feature+"__financial_available_at"] = financial[feature+"__available_at"]
            financial[feature+"__available_at"] = (panel.formation_date+pd.Timedelta(hours=16)).where(
                np.isfinite(financial[feature]))
    technical = pd.concat([technical, pd.DataFrame({
        feature+"__applicable": np.ones(len(panel), dtype=bool) for feature in FEATURE_IDS[23:]})],
        axis=1, copy=False)
    return pd.concat([panel, metadata, financial, technical], axis=1, copy=False)


def _apply_eligibility(panel, data, cfg):
    """Apply the unchanged fixed-library and trading-universe rules to one month."""
    candidate = panel[FEATURE_IDS].to_numpy(float)
    applies = panel[[feature+"__applicable" for feature in FEATURE_IDS]].to_numpy(bool)
    applicable_count = applies.sum(axis=1)
    nonstructural_missing = np.where(applicable_count > 0,
        (applies & ~np.isfinite(candidate)).sum(axis=1)/np.maximum(applicable_count, 1), 1.)
    panel = pd.concat([panel, pd.DataFrame({"applicable_factor_count": applicable_count,
        "nonstructural_missing_fraction": nonstructural_missing}, index=panel.index)], axis=1, copy=False)
    coords = (data["calendar"].get_indexer(panel.formation_date), data["codes"].get_indexer(panel.ts_code))
    u = cfg["stock_universe"]
    minimum_listing = panel.listing_date.map(lambda date: date+pd.DateOffset(
        months=int(u["min_listing_age_calendar_months"])) if pd.notna(date) else pd.NaT)
    rules = {
        "unknown_listing_date": panel.listing_date.isna(),
        "listing_age": panel.formation_date.lt(minimum_listing),
        "already_delisted": panel.delisting_date.notna() & panel.formation_date.ge(panel.delisting_date),
        "insufficient_observed_history": panel.observed_price_sessions.lt(u["min_observed_price_sessions"]),
        "missing_same_day_quote": ~data["quote_mask"][coords] if u["require_same_day_positive_volume_quote_at_formation"] else np.zeros(len(panel), bool),
        "nonpositive_or_unknown_volume": ~(np.isfinite(data["vol"][coords]) & (data["vol"][coords] > 0)) if u["require_same_day_positive_volume_quote_at_formation"] else np.zeros(len(panel), bool),
        "ST": panel.ST if u["exclude_ST_at_formation"] else np.zeros(len(panel), bool),
        "unknown_ST_snapshot": ~panel.ST_snapshot_date_covered if u["exclude_ST_at_formation"] else np.zeros(len(panel), bool),
        "insufficient_fixed_library_coverage": panel.nonstructural_missing_fraction.gt(u["max_nonstructural_feature_missing_fraction"]),
    }
    rejection_matrix = np.column_stack([np.asarray(value, bool) for value in rules.values()])
    extra_columns = {"exclude_"+name: np.asarray(value, dtype=bool) for name, value in rules.items()}
    extra_columns["eligible"] = ~rejection_matrix.any(axis=1)
    extra_columns["eligibility_reason"] = [";".join(name for name, rejected in zip(rules, flags) if rejected)
        or "eligible" for flags in rejection_matrix]
    for column, feature in enumerate(FEATURE_IDS):
        extra_columns["structural_"+feature] = ~applies[:, column]
        extra_columns["missing_"+feature] = ~np.isfinite(candidate[:, column]) & applies[:, column]
    return pd.concat([panel, pd.DataFrame(extra_columns, index=panel.index, copy=False)], axis=1, copy=False)


def _month_coverage(panel):
    """Summarize one month's forty factors without constructing a history-wide table."""
    group_codes, group_keys = pd.factorize(pd.MultiIndex.from_frame(
        panel[["formation_date", "index_code"]]), sort=True)
    n_groups = len(group_keys)
    n_members = np.bincount(group_codes, minlength=n_groups)
    n_eligible = np.bincount(group_codes, weights=panel.eligible.to_numpy(int), minlength=n_groups).astype(int)
    applicable_counts = np.empty((n_groups, len(FEATURE_IDS)), dtype=np.int64)
    observed_counts = np.empty_like(applicable_counts)
    for column, feature in enumerate(FEATURE_IDS):
        applicable = panel[feature+"__applicable"].to_numpy(bool)
        applicable_counts[:, column] = np.bincount(group_codes, weights=applicable, minlength=n_groups)
        observed_counts[:, column] = np.bincount(group_codes,
            weights=applicable & panel[feature].notna().to_numpy(), minlength=n_groups)
    coverage_values = np.divide(observed_counts, applicable_counts,
        out=np.full(observed_counts.shape, np.nan), where=applicable_counts > 0)
    return pd.DataFrame({
        "formation_date": np.repeat(group_keys.get_level_values(0).to_numpy(), len(FEATURE_IDS)),
        "index_code": np.repeat(group_keys.get_level_values(1).to_numpy(), len(FEATURE_IDS)),
        "feature_id": np.tile(FEATURE_IDS, n_groups),
        "n_members": np.repeat(n_members, len(FEATURE_IDS)),
        "n_eligible": np.repeat(n_eligible, len(FEATURE_IDS)),
        "n_applicable": applicable_counts.ravel(),
        "n_observed_applicable": observed_counts.ravel(),
        "coverage_on_applicable": coverage_values.ravel()})


def build_feature_panel(data, cfg, run_dir, compute_industry_signals=True):
    """Build the full-history, forty-factor panel as bounded monthly Parquets.

    ``panel`` is a MonthlyPanel descriptor; it does not load the whole history.
    Every raw factor, lineage field, membership row and eligibility audit is
    retained under feature_panel_raw/month=YYYY-MM. No RF fitting occurs here.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cache = get_cache_context(cfg, stage="features")
    calendar = data["calendar"]
    industry_dates = data["industry"]["close"].index
    last_by_month = industry_dates.to_series().groupby(industry_dates.to_period("M")).max()
    complete = []
    for date in last_by_month:
        next_position = calendar.searchsorted(date, side="right")
        if next_position < len(calendar) and calendar[next_position].to_period("M") > date.to_period("M") and date <= data["membership_end"]:
            complete.append(date)
    start_date = pd.Timestamp(cfg.get("data", {}).get("formation_start", "2010-01-01"))
    formation_dates = pd.DatetimeIndex([date for date in complete if date >= start_date], name="formation_date")
    if not len(formation_dates):
        raise ValueError("No completed monthly industry formations")
    # Keep only membership keys and the financial-denominator input across all
    # dates. Wide factors and financial lineage are never added to this table.
    rows = []
    for date in formation_dates:
        intervals = data["membership"]
        active = intervals.loc[intervals.start_date.le(date) &
            (intervals.end_date.isna() | intervals.end_date.gt(date)), ["ts_code", "index_code"]].copy()
        if active.ts_code.duplicated().any():
            raise ValueError(f"Overlapping monthly membership on {date}")
        active.insert(0, "formation_date", date)
        rows.append(active)
    base = pd.concat(rows, ignore_index=True).sort_values(
        ["formation_date", "index_code", "ts_code"]).reset_index(drop=True)
    del rows, active
    r = calendar.get_indexer(base.formation_date)
    c = data["codes"].get_indexer(base.ts_code)
    if (r < 0).any() or (c < 0).any():
        raise ValueError("Monthly membership coordinates outside daily market arrays")
    base["market_cap_cny"] = data["total_mv"][r, c]*10000
    del r, c
    block_size = int(cfg.get("runtime", {}).get("stock_batch_size", 32))
    max_month_rows = int(base.groupby("formation_date", sort=False).size().max())
    guard_working_memory(cfg, len(calendar)*block_size*8*30+max_month_rows*2400,
                         "bounded stock-block and single-month feature construction")
    financial_paths = _build_financial_features(base, data, cfg, cache)
    technical_paths, technical_parameters = _technical_features(base, data, cfg, cache)
    raw_directory = run_dir/"feature_panel_raw"
    model_directory = run_dir/"feature_panel_model"
    model_columns = ["formation_date", "ts_code", "index_code", "eligible", "eligibility_reason"]+FEATURE_IDS+[
        feature+"__applicable" for feature in FEATURE_IDS]
    raw_paths, model_paths, row_counts, raw_columns = {}, {}, {}, None
    summaries = []
    coverage_path = run_dir/"feature_coverage_by_industry_month.csv"
    coverage_path.unlink(missing_ok=True)
    offset = 0
    started = time.perf_counter()
    sizes = base.groupby("formation_date", sort=False).size()
    for number, (date, count) in enumerate(sizes.items(), 1):
        stop = offset+int(count)
        key = f"monthly_raw/{date:%Y-%m}"
        panel = cache.load_frame(key)
        reused = panel is not None
        if panel is None:
            panel = _assemble_month(base, financial_paths, technical_paths, offset, stop, data)
            panel = _apply_eligibility(panel, data, cfg)
            cache.save_frame(key, panel)
        expected_keys = base.iloc[offset:stop][["formation_date", "ts_code", "index_code"]].reset_index(drop=True)
        if not panel[["formation_date", "ts_code", "index_code"]].equals(expected_keys):
            raise ValueError(f"Monthly raw feature checkpoint row identity mismatch: {date:%Y-%m}")
        raw_paths[date] = str(write_month_partition(raw_directory, date, panel))
        model_paths[date] = str(write_month_partition(model_directory, date, panel.loc[:, model_columns]))
        row_counts[date] = len(panel)
        raw_columns = panel.columns.tolist()
        coverage = _month_coverage(panel)
        coverage.to_csv(coverage_path, mode="a", header=number == 1, index=False)
        summary = {"formation_date": date, "n_members": len(panel), "n_eligible": int(panel.eligible.sum())}
        summary.update({column.replace("exclude_", "excluded_", 1): int(panel[column].sum())
                        for column in panel.columns if column.startswith("exclude_")})
        summaries.append(summary)
        del panel, coverage, expected_keys
        offset = stop
        release_array_pages({field: data[field] for field in ["total_mv", "circ_mv", "adv_cny",
            "quote_age_days", "observed_price_count", "st_mask", "quote_mask", "vol"]})
        print(f"Monthly factor/lineage output: {number:,}/{len(sizes):,}; {date:%Y-%m}; "
              f"{'reused' if reused else 'saved'}; elapsed {(time.perf_counter()-started)/60:.1f} min", flush=True)
    eligibility_summary = pd.DataFrame(summaries)
    eligibility_summary.to_csv(run_dir/"eligibility_filters.csv", index=False)
    del base
    gc.collect()
    panel = MonthlyPanel(model_paths, row_counts, model_columns)
    raw_panel = MonthlyPanel(raw_paths, row_counts, raw_columns)
    raw_panel_path = raw_directory/"manifest.json"
    atomic_json(raw_panel_path, raw_panel.manifest())
    atomic_json(model_directory/"manifest.json", panel.manifest())
    if compute_industry_signals:
        industry_daily, ci, quality = _industry_signals(data, cfg, run_dir, cache)
        industry_monthly = industry_daily.loc[industry_daily.trade_date.isin(formation_dates)].rename(
            columns={"trade_date": "formation_date"}).copy()
        industry_monthly["industry_rank"] = industry_monthly.sort_values(
            ["industry_score", "index_code"], ascending=[False, True]).groupby(
                "formation_date").industry_score.rank(method="first", ascending=False)
        industry_monthly["selected_industry"] = industry_monthly.industry_rank.le(cfg["portfolio"]["selected_industries"])
    else:
        # V2 stock factors are unchanged; CI and diffusion are not evaluated.
        industry_daily = pd.DataFrame()
        industry_monthly = pd.DataFrame(columns=["formation_date", "index_code"])
        ci = pd.DataFrame()
        quality = pd.DataFrame()
    factor_dictionary_path = Path(cfg["paths"].get("feature_dictionary", data["root"] / "change-in-point_RF-RF_proposal_support" / "proposed_feature_dictionary.csv"))
    if not factor_dictionary_path.is_absolute():
        factor_dictionary_path = data["root"] / factor_dictionary_path
    dictionary = pd.read_csv(factor_dictionary_path)
    dictionary["status"] = "IMPLEMENTED; DISCLOSURE_PROXY; FINANCIAL_VINTAGES_UNVERIFIED"
    dictionary["computation_status"] = "implemented; disclosure-proxy; financial vintages unverified"
    dictionary["runtime_formula"] = dictionary["formula"]
    runtime_formulas = {}
    for identifier, window in enumerate(technical_parameters["momentum_windows"], 26):
        runtime_formulas[f"F{identifier:02d}"] = f"P(t)/P(t-{window})-1; full calendar-aligned window"
    for identifier, window in enumerate(technical_parameters["volatility_windows"], 30):
        runtime_formulas[f"F{identifier:02d}"] = f"std(last {window} daily simple returns,ddof=1)*sqrt({technical_parameters['annualization']})"
    for identifier, window in enumerate(technical_parameters["turnover_windows"], 33):
        runtime_formulas[f"F{identifier:02d}"] = f"mean(turnover_rate over {window} exchange sessions)/100; no activity fill"
    runtime_formulas["F35"] = f"log(mean(amount over {technical_parameters['traded_value_window']} sessions)*1000)"
    for identifier, window in enumerate(technical_parameters["ma_windows"], 36):
        runtime_formulas[f"F{identifier:02d}"] = f"P(t)/SMA_{window}(P)-1"
    runtime_formulas["F38"] = f"Wilder RSI{technical_parameters['rsi_window']}/100; reset after unknown price gaps"
    runtime_formulas["F39"] = f"2*(EMA{technical_parameters['macd_fast']}-EMA{technical_parameters['macd_slow']}-EMA{technical_parameters['macd_signal']}(difference))/P; min {technical_parameters['macd_min_observed_sessions']} observed sessions in current known-price segment"
    runtime_formulas["F40"] = f"P(t)/max(P over {technical_parameters['drawdown_window']} sessions)-1"
    for feature, formula in runtime_formulas.items():
        dictionary.loc[dictionary.feature_id.eq(feature), "runtime_formula"] = formula
    dictionary.to_csv(run_dir / "feature_dictionary.csv", index=False)
    industry_monthly.to_csv(run_dir/"industry_monthly.csv", index=False)
    ci.to_csv(run_dir/"daily_change_point.csv", index_label="trade_date")
    quality.to_csv(run_dir/"industry_constituent_quality.csv", index=False)
    cache.mark_complete("all_features", {"monthly_rows": len(panel), "factors": FEATURE_IDS,
        "industry_days": len(industry_daily), "partitioning": "formation_month"})
    (run_dir/"technical_feature_parameters.json").write_text(json.dumps(technical_parameters, indent=2), encoding="utf-8")
    return {"panel": panel, "industry_daily": industry_daily, "industry_monthly": industry_monthly,
        "feature_dictionary": dictionary, "formation_dates": formation_dates,
        "technical_parameters": technical_parameters, "raw_panel_path": raw_panel_path,
        "raw_panel": raw_panel, "eligibility_summary": eligibility_summary}
