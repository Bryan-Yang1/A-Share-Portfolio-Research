"""Read-only local inputs for the exploratory change-in-point / RF–RF model.

Parquet is read with Polars, including source files incompatible with PyArrow19.
Daily arrays use [calendar position, security position]. Exact quotes and causal
valuation marks have different names; a carried mark never implies a fill.
"""
from __future__ import annotations

from pathlib import Path
import gc
import re
import shutil
import numpy as np
import pandas as pd
import polars as pl

from .storage import (create_array, flush_array, guard_working_memory,
                      iter_stock_blocks, release_array_pages)
from .cache import get_cache_context

STOCK_CODE = r"\d{6}\.(?:SH|SZ|BJ)"
INDEX_CODE = r"CI\d{6}\.WI"
FINANCIAL_FIELDS = {
    "income": ["n_income_attr_p", "n_income", "revenue", "oper_cost"],
    "balancesheet": ["total_hldr_eqy_exc_min_int", "total_assets", "total_liab",
        "total_ncl", "fix_assets", "total_cur_assets", "total_cur_liab", "inventories", "money_cap"],
    "cashflow": ["n_cashflow_act"],
}
MARKET_FIELDS = ["open", "high", "low", "close", "open_hfq", "close_hfq", "adj_factor",
                 "vol", "amount", "turnover_rate", "total_mv", "circ_mv"]


def _date(value):
    text = str(value).strip().removesuffix(".0")
    if re.fullmatch(r"\d{8}", text):
        return pd.to_datetime(text, format="%Y%m%d").normalize()
    return pd.Timestamp(value).normalize()


def _blocks(frame, metadata_row, label):
    starts = [c for c in range(frame.shape[1] - 1) if frame.iat[metadata_row, c] == label]
    codes = [str(frame.iat[metadata_row, c + 1]).strip() for c in starts]
    if len(codes) != 28 or len(set(codes)) != 28 or not all(re.fullmatch(INDEX_CODE, v) for v in codes):
        raise ValueError(f"Expected 28 distinct industry blocks for {label}.")
    return list(zip(starts, codes))


def read_membership(workbook_path):
    """Parse supplied snapshot and calendar-effective additions/removals."""
    with pd.ExcelFile(workbook_path) as workbook:
        snapshot = pd.read_excel(workbook, sheet_name="2010-01-01", header=None)
        history = pd.read_excel(workbook, sheet_name="in-and-out", header=None)
    base_rows, event_rows, ends = [], [], set()
    for column, index_code in _blocks(snapshot, 2, "指数Wind代码"):
        for source_date, code, name, weight, _ in snapshot.iloc[5:, column:column+5].itertuples(index=False, name=None):
            if pd.isna(code):
                continue
            if not re.fullmatch(STOCK_CODE, str(code)):
                raise ValueError(f"Invalid membership identifier: {code!r}")
            base_rows.append((index_code, str(code), weight, _date(source_date), name))
    for column, index_code in _blocks(history, 3, "Wind代码"):
        ends.add(_date(history.iat[2, column+1]))
        for values in history.iloc[6:, column:column+9].itertuples(index=False, name=None):
            event_date, code, name, _, _, _, status, _, _ = values
            if pd.isna(code):
                continue
            if not re.fullmatch(STOCK_CODE, str(code)) or str(status) not in {"纳入", "剔除"}:
                raise ValueError(f"Invalid membership event: {code!r}, {status!r}")
            event_rows.append((index_code, str(code), _date(event_date), str(status), name))
    if len(ends) != 1:
        raise ValueError("Membership query endpoints differ across industries.")
    base = pd.DataFrame(base_rows, columns=["index_code", "ts_code", "base_weight_pct", "source_asof_date", "security_name"])
    events = pd.DataFrame(event_rows, columns=["index_code", "ts_code", "event_date", "status", "security_name"])
    if base.ts_code.duplicated().any() or events.duplicated(["index_code", "ts_code", "event_date"]).any():
        raise ValueError("Duplicate membership snapshot/event identifiers.")
    active = {(r.index_code, r.ts_code): pd.Timestamp("2009-12-31") for r in base.itertuples(index=False)}
    intervals = []
    for row in events.sort_values(["event_date", "index_code", "ts_code"]).itertuples(index=False):
        key = row.index_code, row.ts_code
        if row.status == "纳入":
            if key in active:
                raise ValueError(f"Entry of active constituent: {key}")
            active[key] = row.event_date
        else:
            if key not in active:
                raise ValueError(f"Removal of inactive constituent: {key}")
            intervals.append((*key, active.pop(key), row.event_date))
    intervals.extend((*key, start, pd.NaT) for key, start in active.items())
    intervals = pd.DataFrame(intervals, columns=["index_code", "ts_code", "start_date", "end_date"])
    for code, group in intervals.sort_values("start_date").groupby("ts_code"):
        previous_end = None
        for row in group.itertuples(index=False):
            if previous_end is not None and (pd.isna(previous_end) or row.start_date < previous_end):
                raise ValueError(f"Overlapping industry memberships for {code}")
            previous_end = row.end_date
    return base, events, intervals, ends.pop()


def load_industry_prices(price_dir, industry_codes=None):
    """Read supplied two-row Wind Excel headers; prices are never filled."""
    wanted = None if industry_codes is None else {str(v).removesuffix(".WI") + ".WI" for v in industry_codes}
    panels, names, calendar = {"open": {}, "close": {}}, {}, None
    for path in sorted(Path(price_dir).glob("*.xlsx")):
        raw = pd.read_excel(path, header=None)
        columns = {}
        for field, label in [("open", "开盘价"), ("close", "收盘价")]:
            candidates = [c for c in raw.columns if str(raw.iloc[0, c]).startswith(label)]
            if len(candidates) != 1:
                raise ValueError(f"{path.name}: expected one {label} field")
            columns[field] = candidates[0]
        descriptor = str(raw.iloc[1, columns["close"]])
        match = re.search(INDEX_CODE, descriptor)
        if match is None:
            raise ValueError(f"Missing industry code in {path}")
        code = match.group()
        if wanted is not None and code not in wanted:
            continue
        dates = pd.DatetimeIndex(pd.to_datetime(raw.iloc[2:, 0], errors="coerce")).normalize()
        if dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
            raise ValueError(f"Invalid industry calendar: {path}")
        if calendar is not None and not calendar.equals(dates):
            raise ValueError(f"Industry calendars differ: {path}")
        calendar = dates
        names[code] = descriptor.replace(code, "").strip()
        for field, col in columns.items():
            values = pd.to_numeric(raw.iloc[2:, col], errors="coerce").to_numpy(float)
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"Invalid {field}: {path}")
            panels[field][code] = pd.Series(values, index=dates)
    if not names or (wanted is not None and wanted != set(names)):
        raise ValueError("Missing selected industry price files")
    return {**{k: pd.DataFrame(v).rename_axis("trade_date") for k, v in panels.items()}, "names": names}


def _parquets(path):
    files = sorted(Path(path).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files under {path}")
    return files


def _parse_dates(series):
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return pd.to_datetime(series, errors="coerce").dt.normalize()
    text = series.astype("string").str.replace(r"\.0$", "", regex=True)
    compact = pd.to_datetime(text, format="%Y%m%d", errors="coerce")
    other = pd.to_datetime(text.where(compact.isna()), errors="coerce")
    return compact.fillna(other).dt.normalize()


def _polars_date(column):
    """Parse the source's compact/ISO dates before collecting projected columns."""
    text = pl.col(column).cast(pl.String).str.replace(r"\.0$", "")
    return text.str.strptime(pl.Date, "%Y%m%d", strict=False).fill_null(
        text.str.slice(0, 10).str.strptime(pl.Date, "%Y-%m-%d", strict=False))


def _read_narrow(files, fields, codes=None, date_field=None, start=None, end=None):
    """Project at the source, optionally collecting only covered stock/date rows.

    Invalid identifiers/dates remain in the filtered result so quarantine counts
    and files retain the original audit semantics.  Valid out-of-universe rows
    are filtered in Polars rather than copied into pandas.
    """
    frames = []
    for path in files:
        scan = pl.scan_parquet(str(path), hive_partitioning=False)
        available = set(scan.collect_schema().names())
        scan = scan.select([pl.col(c) if c in available else pl.lit(None).alias(c) for c in fields])
        if codes is not None:
            valid_key = pl.col("ts_code").cast(pl.String).str.contains(r"^" + STOCK_CODE + r"$").fill_null(False)
            selected = pl.col("ts_code").is_in(list(codes))
            if date_field is not None:
                parsed = _polars_date(date_field)
                valid_key = valid_key & parsed.is_not_null()
                if start is not None:
                    selected = selected & (parsed >= pl.lit(pd.Timestamp(start).date()))
                if end is not None:
                    selected = selected & (parsed <= pl.lit(pd.Timestamp(end).date()))
            scan = scan.filter((~valid_key) | selected.fill_null(False))
        frame = scan.collect(engine="streaming")
        frames.append(frame)
    return pl.concat(frames, how="vertical_relaxed").to_pandas()


def _iter_narrow_batches(files, fields, *, cfg, codes=None, date_field=None,
                         start=None, end=None):
    """Yield bounded physical-source-row slices, never a complete annual table.

    Slice precedes the source projection and row filters. Consequently the batch
    size bounds the physical input rows, rather than the number that survive a
    universe/date filter. Polars may retain one Parquet-reader buffer; that buffer
    and simultaneous Polars/pandas/copy buffers are included in the preflight.
    Invalid keys survive filtering so their quarantine audit is not lost.
    """
    runtime = cfg.get("runtime", {})
    batch_rows = int(runtime.get("source_batch_rows", 25_000))
    if batch_rows < 1:
        raise ValueError("runtime.source_batch_rows must be a positive integer")
    selected_codes = None if codes is None else list(codes)
    # String/object columns, Arrow-to-pandas conversion and one clean-key copy.
    bytes_per_row = (len(fields) * 8 + 192) * 4
    reader_bytes = int(float(runtime.get("source_reader_workspace_mb", 64)) * 1024**2)
    for source in files:
        scan = pl.scan_parquet(str(source), hive_partitioning=False)
        available = set(scan.collect_schema().names())
        # A projection of len() is answered from Parquet row-count metadata;
        # it does not collect the annual rows into Python or pandas.
        raw_rows = int(scan.select(pl.len()).collect(engine="streaming").item())
        for offset in range(0, raw_rows, batch_rows):
            n_rows = min(batch_rows, raw_rows-offset)
            components = {"source_dataframe_and_conversion_copies": n_rows * bytes_per_row,
                          "parquet_reader_workspace": reader_bytes}
            telemetry = guard_working_memory(cfg, sum(components.values()),
                f"source rows {source.name}:{offset:,}–{offset+n_rows:,}", components=components)
            batch = scan.slice(offset, n_rows).select([
                pl.col(c) if c in available else pl.lit(None).alias(c) for c in fields])
            if selected_codes is not None:
                valid_key = pl.col("ts_code").cast(pl.String).str.contains(
                    r"^" + STOCK_CODE + r"$").fill_null(False)
                selected = pl.col("ts_code").is_in(selected_codes)
                if date_field is not None:
                    parsed = _polars_date(date_field)
                    valid_key = valid_key & parsed.is_not_null()
                    if start is not None:
                        selected = selected & (parsed >= pl.lit(pd.Timestamp(start).date()))
                    if end is not None:
                        selected = selected & (parsed <= pl.lit(pd.Timestamp(end).date()))
                batch = batch.filter((~valid_key) | selected.fill_null(False))
            collected = batch.collect(engine="streaming")
            frame = collected.to_pandas()
            del collected
            yield source, offset, n_rows, frame, telemetry
            del frame
            gc.collect()


class _YearKeyBitmap:
    """Disk-backed cross-file/chunk uniqueness check for one calendar year.

    At most 366×covered-security boolean keys exist. Validating each incoming
    batch before assignment prevents silent overwrite when duplicate source rows
    lie in different Parquet row slices or different daily files.
    """
    def __init__(self, directory, year, codes, prefix):
        self.n_codes = len(codes)
        self.name = f"{prefix}_seen_keys_{year}"
        self.path = Path(directory) / f"{self.name}.npy"
        self.array = create_array(directory, self.name, (366, self.n_codes), bool,
                                  False, disk_backed=True, overwrite=True)

    def check(self, frame, code_positions, year):
        if frame.empty:
            return
        if not frame.trade_date.dt.year.eq(year).all():
            raise ValueError(f"Source year={year} contains dates outside that year")
        day = frame.trade_date.dt.dayofyear.to_numpy(dtype=np.int64)-1
        keys = day * self.n_codes + code_positions
        if pd.Index(keys).has_duplicates or self.array[day, code_positions].any():
            raise ValueError(f"Duplicate stock/date price records in {year}, including across source batches")
        self.array[day, code_positions] = True
        flush_array(self.array)

    def close(self):
        flush_array(self.array)
        self.array._mmap.close()
        self.path.unlink(missing_ok=True)


def _clean_keys(frame, dataset, run_dir, dates=("trade_date",), *, append_quarantine=False):
    valid = frame.ts_code.astype("string").str.fullmatch(STOCK_CODE, na=False)
    for name in dates:
        frame[name] = _parse_dates(frame[name])
        valid &= frame[name].notna()
    invalid = frame.loc[~valid].copy()
    if len(invalid):
        destination = run_dir / f"quarantine_{dataset}.csv"
        append = append_quarantine and destination.exists()
        invalid.assign(dataset=dataset).to_csv(destination, index=False,
                                               mode="a" if append else "w", header=not append)
    return frame.loc[valid].copy(), len(invalid)


def _past_fill(array):
    """Forward only within an already bounded security block."""
    return pd.DataFrame(array).ffill().to_numpy(copy=False)


def _security_master(root, paths):
    records = []
    for name in ["listed_security_dates", "delisted_security_dates"]:
        path = root / paths[name]
        if not path.is_file():
            continue
        frame = pd.read_excel(path)
        rename = {"证券代码": "ts_code", "证券简称": "security_name", "上市日期": "listing_date", "摘牌日期": "delisting_date"}
        frame = frame.rename(columns=rename)
        if not {"ts_code", "listing_date"}.issubset(frame.columns):
            raise ValueError(f"Unrecognized security master columns: {path}")
        for col in ["listing_date", "delisting_date"]:
            frame[col] = _parse_dates(frame[col]) if col in frame else pd.NaT
        frame["source"] = path.name
        records.append(frame[["ts_code", "security_name", "listing_date", "delisting_date", "source"]])
    if not records:
        raise FileNotFoundError("Listing/delisting dates required for historical eligibility")
    combined = pd.concat(records, ignore_index=True)
    for code, group in combined.groupby("ts_code"):
        if group.listing_date.dropna().nunique() > 1 or group.delisting_date.dropna().nunique() > 1:
            raise ValueError(f"Conflicting security dates for {code}")
    return combined.groupby("ts_code", as_index=False).agg({"security_name": "first", "listing_date": "first", "delisting_date": "first", "source": lambda x: ";".join(sorted(set(x)))})


def _financial_table(root, folder, calendar, run_dir, source_path=None, publication_lag_sessions=1):
    fields = ["ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "comp_type", "update_flag"] + FINANCIAL_FIELDS[folder]
    pieces = []
    for source in _parquets(root / (source_path or folder)):
        piece = _read_narrow([source], fields)
        piece["source_file"] = str(source)
        piece["source_row"] = np.arange(len(piece), dtype=np.int64)
        pieces.append(piece)
    frame = pd.concat(pieces, ignore_index=True)
    # Source chunks have no further role after concatenation. Keeping them alive
    # through parsing/sorting would retain a second raw history unnecessarily.
    del pieces, piece
    gc.collect()
    frame, n_bad = _clean_keys(frame, folder, run_dir, dates=("end_date",))
    for c in ["ann_date", "f_ann_date"]:
        frame[c] = _parse_dates(frame[c])
    frame["disclosure_date"] = frame[["ann_date", "f_ann_date"]].max(axis=1)
    invalid = frame.disclosure_date.isna() | (frame.end_date > frame.disclosure_date)
    if invalid.any():
        frame.loc[invalid].to_csv(run_dir / f"quarantine_{folder}_disclosure.csv", index=False)
    frame = frame.loc[~invalid].copy()
    frame["report_type"] = frame.report_type.astype("string")
    # The current download is type1. Other report types are not silently mixed.
    frame = frame.loc[frame.report_type.eq("1")].copy()
    if int(publication_lag_sessions) != publication_lag_sessions or publication_lag_sessions < 1:
        raise ValueError("publication_lag_sessions must be a positive integer")
    positions = calendar.searchsorted(frame.disclosure_date.to_numpy(), side="right") + int(publication_lag_sessions)-1
    available = np.full(len(frame), np.datetime64("NaT"), dtype="datetime64[ns]")
    allowed = positions < len(calendar)
    available[allowed] = calendar.to_numpy()[positions[allowed]]
    frame["available_at"] = available
    frame["fiscal_quarter"] = frame.end_date.dt.to_period("Q-DEC").astype(str)
    if (~frame.end_date.dt.is_quarter_end).any():
        raise ValueError(f"Non-quarter-end financial periods in {folder}")
    # Same date / same period conflicting values cannot be ordered causally.
    key = ["ts_code", "end_date", "available_at", "report_type"]
    duplicates = frame.loc[frame.duplicated(key, keep=False)]
    if len(duplicates):
        for _, group in duplicates.groupby(key, dropna=False):
            if len(group[FINANCIAL_FIELDS[folder]].drop_duplicates()) > 1:
                raise ValueError(f"Ambiguous simultaneous financial versions in {folder}; inspect source records")
        frame = frame.drop_duplicates(key)
    for c in FINANCIAL_FIELDS[folder]:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    frame.sort_values(["ts_code", "available_at", "end_date"], inplace=True)
    frame["source_vintage_status"] = "UNVERIFIED_LATEST_DOWNLOAD"
    frame.to_parquet(run_dir / f"financial_release_inputs_{folder}.parquet", index=False)
    return frame, {"dataset": folder, "rows": len(frame), "quarantined_ids_or_periods": n_bad, "distinct_stock_periods": frame[["ts_code", "end_date"]].drop_duplicates().shape[0]}


def load_data(root, cfg, run_dir):
    """Load local sources, build aligned arrays and export a source-quality trail.

    Optional ``data`` settings include warmup_start (2007-01-01),
    formation_start (2010-01-01), float_dtype (float64) and
    st_snapshots_verified_complete (False). Runtime batching and memory guards
    are configured under ``runtime``; source-verification gates use ``evidence``.
    Exploration records unverified gates; strict mode rejects them. Daily
    matrices are disk-backed by default and derived in bounded stock blocks.
    Source/config/code identities protect checkpoints from incompatible reuse.
    """
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    paths, options = cfg["paths"], cfg.get("data", {})
    runtime = cfg.get("runtime", {})
    block_size = int(runtime.get("stock_batch_size", 32))
    disk_backed = bool(runtime.get("disk_backed_arrays", True))
    cache = get_cache_context(cfg, stage="data")
    array_dir = cache.directory / "arrays"
    audit_dir = cache.directory / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    if cfg["accounting"].get("primary_scope", "consolidated") != "consolidated":
        raise ValueError("V1 financial construction supports consolidated report_type1 only")
    strict = cfg.get("run", {}).get("mode", cfg.get("mode", "exploratory")) == "strict" or cfg.get("costs", {}).get("strict_executable_mode_enabled", False)
    base, events, intervals, membership_end = read_membership(root / paths["membership_workbook"])
    industry = load_industry_prices(root / paths["industry_prices"], cfg["industry"].get("industry_codes"))
    intervals = intervals.loc[intervals.index_code.isin(industry["close"].columns)].copy()
    codes = pd.Index(sorted(intervals.ts_code.unique()), name="ts_code")
    warmup_start = pd.Timestamp(options.get("warmup_start", "2007-01-01"))
    stock_files = _parquets(root / paths["stock_prices"])
    by_year = {}
    seed_files_by_year = {}
    for path in stock_files:
        match = re.search(r"year=(\d{4})", str(path))
        if match and int(match.group(1)) >= warmup_start.year:
            by_year.setdefault(int(match.group(1)), []).append(path)
        elif match:
            seed_files_by_year.setdefault(int(match.group(1)), []).append(path)
    if not by_year:
        raise ValueError("No stock price partitions after warm-up start")
    date_cache = cache.load_frame("stock_calendar")
    if date_cache is None:
        dates = []
        for year, files in sorted(by_year.items()):
            for source in files:
                # Collect only distinct dates, rather than millions of repeated
                # string dates from every security in the source partition.
                found = pl.scan_parquet(str(source), hive_partitioning=False).select(
                    _polars_date("trade_date").alias("trade_date")).unique().collect(engine="streaming")
                dates.extend(pd.to_datetime(found.to_series().drop_nulls().to_list()))
        calendar = pd.DatetimeIndex(sorted(set(dates)), name="trade_date")
        cache.save_frame("stock_calendar", pd.DataFrame({"trade_date": calendar}))
    else:
        calendar = pd.DatetimeIndex(pd.to_datetime(date_cache.trade_date), name="trade_date")
    calendar = calendar[calendar >= warmup_start]
    # Optional official calendar is crosschecked, not silently extrapolated.
    calendar_source = "UNION_OF_OBSERVED_STOCK_QUOTES; NOT_VERIFIED_OFFICIAL_CALENDAR"
    calendar_path = root / paths.get("official_calendar_required", "trade_cal")
    if calendar_path.exists():
        files = sorted(calendar_path.rglob("*.parquet")) if calendar_path.is_dir() else []
        raw = _read_narrow(files, ["cal_date", "is_open"]) if files else pd.read_csv(calendar_path)
        if not {"cal_date", "is_open"}.issubset(raw.columns):
            raise ValueError("Official calendar needs cal_date and is_open")
        open_dates = pd.DatetimeIndex(_parse_dates(raw.loc[pd.to_numeric(raw.is_open, errors="coerce").eq(1), "cal_date"]).dropna().unique()).sort_values()
        expected = open_dates[(open_dates >= calendar[0]) & (open_dates <= calendar[-1])]
        if not calendar.equals(expected):
            raise ValueError("Stock-union calendar differs from supplied official open-session calendar")
        calendar_source = str(calendar_path)
    dtype = np.dtype(options.get("float_dtype", options.get("array_dtype", "float64")))
    if dtype not in [np.dtype("float32"), np.dtype("float64")]:
        raise ValueError("array_dtype must be float32 or float64")
    shape = len(calendar), len(codes)
    # Disk capacity and resident working-memory budgets are separate quantities.
    # Derived floats: carried close, opening mark, raw close mark, ADV, two limits.
    projected = len(calendar) * len(codes) * (
        (len(MARKET_FIELDS)+6) * dtype.itemsize + 2*np.dtype("int32").itemsize + 3) / 1024**3
    memory_telemetry = []
    if not disk_backed:
        memory_telemetry.append(guard_working_memory(cfg, int(projected * 1024**3 * 1.25),
            "in-memory daily matrices", include_mapped_pages=False))
    memory_telemetry.append(guard_working_memory(cfg,
        len(calendar)*min(block_size, len(codes))*dtype.itemsize*24,
        "daily-array stock block"))
    initialized = cache.completed("arrays_initialized")
    if disk_backed and initialized:
        missing = [field for field in MARKET_FIELDS if not (array_dir / f"{field}.npy").is_file()]
        if missing:
            raise RuntimeError("Completed daily-array cache is missing files: " + ", ".join(missing)
                               + ". Set runtime.force_rebuild=True rather than using partial arrays.")
    market = {field: create_array(array_dir, field, shape, dtype, np.nan,
                                 disk_backed, overwrite=not initialized)
              for field in MARKET_FIELDS}
    if not initialized:
        cache.mark_complete("arrays_initialized", {"shape": shape, "dtype": str(dtype)})
    inventory = []
    if warmup_start.year in by_year:
        seed_files_by_year[warmup_start.year] = by_year[warmup_start.year]
    # Seed only past observations before the configured array calendar. This
    # reproduces long-halt industry MAs without storing 1990–2006 daily arrays.
    # Technical factors still apply their own quote-age and full-window gates.
    seeds = pd.DataFrame(index=codes, columns=["close_hfq", "close", "quote_date"])
    seeds["quote_date"] = pd.NaT
    seed_observed_count = pd.Series(0, index=codes, dtype="int64")
    for year, files in sorted(seed_files_by_year.items()):
        prior = cache.load_frame(f"seed_year_{year}")
        if prior is None:
            (audit_dir / f"quarantine_seed_{year}.csv").unlink(missing_ok=True)
            # The accumulator is one row per covered security, independent of
            # annual source size. Counts retain every observed valid HFQ price.
            latest = pd.DataFrame(index=codes, columns=["trade_date", "close_hfq", "close"])
            latest["trade_date"] = pd.NaT
            counts = np.zeros(len(codes), dtype=np.int64)
            seen = _YearKeyBitmap(cache.directory / "working", year, codes, "seed")
            n_batches = 0
            try:
                for source, offset, raw_count, piece, telemetry in _iter_narrow_batches(
                    files, ["ts_code", "trade_date", "close_hfq", "close"], cfg=cfg,
                    codes=codes, date_field="trade_date", end=calendar[0]-pd.Timedelta(days=1)):
                    n_batches += 1
                    if n_batches == 1:
                        memory_telemetry.append(telemetry)
                    piece, _ = _clean_keys(piece, f"seed_{year}", audit_dir, append_quarantine=True)
                    piece = piece.loc[piece.ts_code.isin(codes) & piece.trade_date.lt(calendar[0])].copy()
                    piece["close_hfq"] = pd.to_numeric(piece.close_hfq, errors="coerce")
                    piece["close"] = pd.to_numeric(piece.close, errors="coerce")
                    piece = piece.loc[np.isfinite(piece.close_hfq) & piece.close_hfq.gt(0)]
                    positions = codes.get_indexer(piece.ts_code)
                    seen.check(piece, positions, year)
                    np.add.at(counts, positions, 1)
                    last = piece.sort_values("trade_date").drop_duplicates("ts_code", keep="last").set_index("ts_code")
                    newer = latest.loc[last.index, "trade_date"].isna() | last.trade_date.gt(
                        latest.loc[last.index, "trade_date"])
                    chosen = last.loc[newer]
                    latest.loc[chosen.index, ["trade_date", "close_hfq", "close"]] = chosen[["trade_date", "close_hfq", "close"]]
                    if n_batches == 1 or n_batches % 20 == 0:
                        print(f"Price seeds {year}: batch {n_batches:,} saved to bounded accumulator", flush=True)
                    del piece, last, chosen, positions
            finally:
                seen.close()
            latest["observed_price_count"] = counts
            prior = latest.loc[latest.trade_date.notna()].rename_axis("ts_code").reset_index()
            cache.save_frame(f"seed_year_{year}", prior)
            print(f"Price seeds {year}: {int(counts.sum()):,} observations; {len(prior):,} securities saved", flush=True)
            del latest, counts
        prior = prior.set_index("ts_code")
        seed_observed_count = seed_observed_count.add(prior.observed_price_count, fill_value=0).reindex(codes).fillna(0).astype("int64")
        seeds.loc[prior.index, "close_hfq"] = prior.close_hfq
        seeds.loc[prior.index, "close"] = prior.close
        seeds.loc[prior.index, "quote_date"] = prior.trade_date
    seeds["close_hfq"] = pd.to_numeric(seeds.close_hfq, errors="coerce")
    seeds["close"] = pd.to_numeric(seeds.close, errors="coerce")
    seeds["quote_date"] = pd.to_datetime(seeds.quote_date)
    seeds["observed_price_count"] = seed_observed_count
    seeds.rename_axis("ts_code").reset_index().to_csv(run_dir / "pre_warmup_price_seeds.csv", index=False)
    for year, files in sorted(by_year.items()):
        year_key = f"stock_year_{year}"
        saved_inventory = cache.load_json(year_key) if disk_backed else None
        if cache.completed(year_key) and saved_inventory is not None:
            inventory.append(saved_inventory)
            print(f"Stock prices {year}: reused completed checkpoint", flush=True)
            continue
        # If interruption left this year half-written, clear the year's rows
        # before replay. No completed year or other source cache is overwritten.
        year_rows = np.flatnonzero(calendar.year == year)
        for field in MARKET_FIELDS:
            for block in iter_stock_blocks(len(codes), block_size):
                market[field][year_rows, block] = np.nan
            flush_array(market[field])
        (audit_dir / f"quarantine_stock_{year}.csv").unlink(missing_ok=True)
        n_bad = n_covered = n_batches = n_source_rows = 0
        seen = _YearKeyBitmap(cache.directory / "working", year, codes, "stock")
        try:
            for source, offset, raw_count, frame, telemetry in _iter_narrow_batches(
                files, ["ts_code", "trade_date"] + MARKET_FIELDS, cfg=cfg,
                codes=codes, date_field="trade_date", start=calendar[0], end=calendar[-1]):
                n_batches += 1
                n_source_rows += raw_count
                if n_batches == 1:
                    memory_telemetry.append(telemetry)
                frame, batch_bad = _clean_keys(frame, f"stock_{year}", audit_dir, append_quarantine=True)
                n_bad += batch_bad
                frame = frame.loc[frame.ts_code.isin(codes) & frame.trade_date.between(calendar[0], calendar[-1])].copy()
                r, c = calendar.get_indexer(frame.trade_date), codes.get_indexer(frame.ts_code)
                seen.check(frame, c, year)
                for field in MARKET_FIELDS:
                    values = pd.to_numeric(frame[field], errors="coerce").to_numpy(dtype=dtype)
                    values[~np.isfinite(values)] = np.nan
                    values[values < 0] = np.nan
                    if field in ["open", "high", "low", "close", "open_hfq", "close_hfq", "adj_factor", "total_mv", "circ_mv"]:
                        values[values <= 0] = np.nan
                    market[field][r, c] = values
                    flush_array(market[field])
                n_covered += len(frame)
                if n_batches == 1 or n_batches % 20 == 0:
                    print(f"Stock prices {year}: {n_batches:,} source batches; "
                          f"{n_covered:,} covered-universe rows written", flush=True)
                del frame, values, r, c
        finally:
            seen.close()
        quality = {"dataset": "stock_prices", "year": year, "rows_in_covered_history": n_covered,
                   "quarantined": n_bad, "files": len(files), "source_rows": n_source_rows,
                   "source_batches": n_batches}
        inventory.append(quality)
        cache.save_json(year_key, quality)
        print(f"Stock prices {year}: {n_covered:,} covered-universe records saved", flush=True)
        gc.collect()
    exact_close = market["close_hfq"]
    market["close_hfq_exact"] = exact_close
    seed_close = seeds.close_hfq.to_numpy(dtype=dtype)
    derived_specs = [("close_hfq_carried", dtype, np.nan), ("mark_open_hfq", dtype, np.nan),
                     ("mark_raw_close", dtype, np.nan), ("quote_mask", bool, False),
                     ("quote_age_days", "int32", 2**30),
                     ("observed_price_count", "int32", 0), ("adv_cny", dtype, np.nan)]
    derived_initialized = cache.completed("derived_arrays_initialized")
    if disk_backed and derived_initialized:
        missing = [name for name, _, _ in derived_specs if not (array_dir / f"{name}.npy").is_file()]
        if missing:
            raise RuntimeError("Completed derived-array cache is missing files: " + ", ".join(missing)
                               + ". Set runtime.force_rebuild=True.")
    derived = {name: create_array(array_dir, name, shape, field_dtype, fill,
                                 disk_backed, overwrite=not derived_initialized)
               for name, field_dtype, fill in derived_specs}
    if not derived_initialized:
        cache.mark_complete("derived_arrays_initialized")
    market.update(derived)
    market["close_hfq"] = market.pop("close_hfq_carried")
    market["mark_close_hfq"] = market["close_hfq"]
    # Unquoted opening valuations use yesterday's causal close, not a stale
    # opening quote and never the current day's later close.
    seed_raw = seeds.close.to_numpy(dtype=dtype)
    day_numbers = calendar.to_numpy().astype("datetime64[D]").astype(np.int32)
    seed_days = seeds.quote_date.to_numpy(dtype="datetime64[D]").astype(np.int64)
    known_seed = seeds.quote_date.notna().to_numpy()
    # Flow/activity arrays retain missing sessions. No ffill or assumed zero volume.
    adv_window = int(cfg["portfolio"].get("liquidity_lookback_sessions", 20))
    seed_counts = seed_observed_count.to_numpy(dtype=np.int32)
    n_blocks = (len(codes)+block_size-1)//block_size
    for block_number, block in enumerate(iter_stock_blocks(len(codes), block_size), 1):
        block_key = f"derived_{block.start}_{block.stop}"
        if disk_backed and cache.completed(block_key):
            if block_number == 1 or block_number % 20 == 0 or block_number == n_blocks:
                print(f"Daily derived arrays {block_number}/{n_blocks}: checkpoint reused", flush=True)
            continue
        guard_working_memory(cfg, len(calendar)*(block.stop-block.start)*dtype.itemsize*24,
                             f"daily derived block {block_number}")
        observed = np.isfinite(exact_close[:, block])
        market["quote_mask"][:, block] = observed
        flush_array(market["quote_mask"])
        seeded = np.array(exact_close[:, block], copy=True)
        flush_array(exact_close)
        replace_first = ~np.isfinite(seeded[0]) & np.isfinite(seed_close[block])
        seeded[0, replace_first] = seed_close[block][replace_first]
        carried = _past_fill(seeded)
        market["close_hfq"][:, block] = carried
        flush_array(market["close_hfq"])
        previous_close = np.empty_like(carried)
        previous_close[0] = seed_close[block]
        previous_close[1:] = carried[:-1]
        exact_open = market["open_hfq"][:, block]
        market["mark_open_hfq"][:, block] = np.where(np.isfinite(exact_open), exact_open, previous_close)
        flush_array(market["mark_open_hfq"])
        flush_array(market["open_hfq"])
        raw_seeded = np.array(market["close"][:, block], copy=True)
        flush_array(market["close"])
        replace_first = ~np.isfinite(raw_seeded[0]) & np.isfinite(seed_raw[block])
        raw_seeded[0, replace_first] = seed_raw[block][replace_first]
        market["mark_raw_close"][:, block] = _past_fill(raw_seeded)
        flush_array(market["mark_raw_close"])
        positions = np.arange(len(calendar), dtype=np.int32)[:, None]
        last_pos = np.maximum.accumulate(np.where(observed, positions, -1), axis=0)
        last_day = np.where(last_pos >= 0, day_numbers[np.maximum(last_pos, 0)],
                            np.where(known_seed[block], seed_days[block], -2**30))
        market["quote_age_days"][:, block] = np.minimum(
            day_numbers[:, None].astype(np.int64)-last_day, 2**30).astype(np.int32)
        flush_array(market["quote_age_days"])
        market["observed_price_count"][:, block] = observed.cumsum(axis=0, dtype=np.int32) + seed_counts[block][None, :]
        flush_array(market["observed_price_count"])
        market["adv_cny"][:, block] = pd.DataFrame(market["amount"][:, block] * 1000).rolling(
            adv_window, min_periods=adv_window).mean().to_numpy(dtype=dtype)
        flush_array(market["adv_cny"])
        flush_array(market["amount"])
        release_array_pages(market)
        cache.mark_complete(block_key, {"first_security": str(codes[block.start]),
                                        "last_security": str(codes[block.stop-1])})
        print(f"Daily derived arrays: block {block_number}/{n_blocks} "
              f"({block.stop:,}/{len(codes):,} securities) saved", flush=True)
        del observed, seeded, carried, previous_close, exact_open, raw_seeded, positions, last_pos, last_day
        gc.collect()
    master = _security_master(root, paths).set_index("ts_code").reindex(codes)
    master.index.name = "ts_code"
    master.reset_index().to_csv(run_dir / "security_master.csv", index=False)
    master.loc[master.listing_date.isna()].reset_index().to_csv(run_dir / "security_identity_gaps.csv", index=False)
    # Positive-list snapshots: known coverage dates are stored separately from ST=true.
    st_raw = _read_narrow(_parquets(root / paths["stock_st"]), ["ts_code", "trade_date", "type"])
    st_raw, _ = _clean_keys(st_raw, "stock_st", run_dir)
    if st_raw.duplicated(["ts_code", "trade_date"]).any():
        raise ValueError("Duplicate ST stock/date snapshots")
    st_coverage = pd.DatetimeIndex(sorted(st_raw.trade_date.unique()))
    st_mask = create_array(array_dir, "st_mask", shape, bool, False,
                           disk_backed, overwrite=True)
    st_selected = st_raw.loc[st_raw.ts_code.isin(codes) & st_raw.trade_date.isin(calendar)]
    st_mask[calendar.get_indexer(st_selected.trade_date), codes.get_indexer(st_selected.ts_code)] = True
    flush_array(st_mask)
    market["st_mask"] = st_mask
    market["st_coverage_known"] = calendar.isin(st_coverage)
    del st_raw, st_selected
    gc.collect()
    financials = {}
    for folder in FINANCIAL_FIELDS:
        actual_folder = paths.get(folder, folder)
        financials[folder], quality = _financial_table(root, folder, calendar, run_dir, actual_folder, cfg["accounting"].get("publication_lag_sessions", 1))
        inventory.append(quality)
    optional = {}
    for key, folder, fields in [("limits", paths.get("price_limits_required", "stk_limit"), ["ts_code", "trade_date", "up_limit", "down_limit"]),
                                ("suspensions", paths.get("suspensions_required", "suspend_d"), ["ts_code", "trade_date", "suspend_type", "suspend_timing"])]:
        path = root / folder
        if path.exists():
            files = _parquets(path) if path.is_dir() else [path]
            f = _read_narrow(files, fields) if files[0].suffix == ".parquet" else pd.read_csv(files[0])
            f, _ = _clean_keys(f, key, run_dir)
            if f.duplicated(["ts_code", "trade_date"]).any() and key == "limits":
                raise ValueError("Duplicate daily price limits")
            optional[key] = f
        else:
            optional[key] = pd.DataFrame(columns=fields)
    market["upper_limit"] = create_array(array_dir, "upper_limit", shape, dtype, np.nan,
                                         disk_backed, overwrite=True)
    market["lower_limit"] = create_array(array_dir, "lower_limit", shape, dtype, np.nan,
                                         disk_backed, overwrite=True)
    limit_rows = optional["limits"].loc[optional["limits"].ts_code.isin(codes) & optional["limits"].trade_date.isin(calendar)]
    if len(limit_rows):
        rr, cc = calendar.get_indexer(limit_rows.trade_date), codes.get_indexer(limit_rows.ts_code)
        for name, field in [("upper_limit", "up_limit"), ("lower_limit", "down_limit")]:
            market[name][rr, cc] = pd.to_numeric(limit_rows[field], errors="coerce").to_numpy(dtype)
            flush_array(market[name])
    market["suspended"] = create_array(array_dir, "suspended", shape, bool, False,
                                       disk_backed, overwrite=True)
    suspension_rows = optional["suspensions"].loc[optional["suspensions"].ts_code.isin(codes) & optional["suspensions"].trade_date.isin(calendar)]
    # This positive flag is an opening-fill exclusion only. It does not assert
    # completeness of no-suspension rows or synthesize activity observations.
    suspended = suspension_rows.loc[suspension_rows.suspend_type.astype(str).str.upper().eq("S")].copy()
    if len(suspended):
        def opening_halt(value):
            if pd.isna(value) or not str(value).strip():
                return True  # vendor full-day suspension convention
            timing = str(value).strip()
            if timing in {"全天", "全天停牌", "all_day"}:
                return True
            matches = re.findall(r"(\d{1,2}):(\d{2})", timing)
            if not matches:
                raise ValueError(f"Unrecognized suspension timing {timing!r}; provide an explicit opening-status map")
            first_start_minutes = int(matches[0][0])*60+int(matches[0][1])
            # A later intraday halt must not block an earlier opening fill.
            # Standard suspend_d intervals begin at09:30 for an opening halt.
            if first_start_minutes > 9*60+30:
                return False
            if len(matches) >= 2:
                first_end_minutes = int(matches[1][0])*60+int(matches[1][1])
                return first_start_minutes <= 9*60+30 < first_end_minutes
            return first_start_minutes <= 9*60+30
        opening_rows = suspended.loc[suspended.suspend_timing.map(opening_halt)]
        market["suspended"][calendar.get_indexer(opening_rows.trade_date), codes.get_indexer(opening_rows.ts_code)] = True
    gates = pd.DataFrame([
        ["financial_release_vintages", bool(cfg.get("evidence", {}).get("original_release_values_verified", options.get("source_vintages_verified", False))), "Latest downloads do not prove originally released values"],
        ["ST_positive_list_completeness", bool(options.get("st_snapshots_verified_complete", False)), "Missing names treated non-ST only on covered snapshot dates in exploratory mode"],
        ["membership_knowledge_dates", bool(cfg.get("evidence", {}).get("membership_knowledge_dates_verified", False)), "Calendar-effective in/out dates do not establish announcement-time availability"],
        ["security_identity_history", bool(cfg.get("evidence", {}).get("security_identities_verified", False)), "Identifier/name/master files are not a verified corporate-identity event history"],
        ["official_exchange_calendar", calendar_source != "UNION_OF_OBSERVED_STOCK_QUOTES; NOT_VERIFIED_OFFICIAL_CALENDAR", calendar_source],
        ["daily_price_limits", len(optional["limits"]) > 0, "Presence still needs source coverage validation"],
        ["daily_suspensions", len(optional["suspensions"]) > 0, "Presence still needs source coverage validation"],
        ["corporate_actions_terminal_outcomes", bool(cfg.get("evidence", {}).get("terminal_outcomes_verified", options.get("corporate_actions_verified", False))), "Adjusted-price research ledger is a proxy until verified"],
        ["historical_cost_schedule", (root / paths.get("dated_cost_schedule_required", "trading_costs.csv")).is_file(), "Illustrative bps assumptions are separate"]
    ], columns=["gate", "verified", "qualification"])
    gates.to_csv(run_dir / "data_readiness_gates.csv", index=False)
    if strict and not gates.verified.all():
        raise ValueError("Strict mode readiness failure: " + ", ".join(gates.loc[~gates.verified, "gate"]))
    pd.DataFrame(inventory).to_csv(run_dir / "input_quality.csv", index=False)
    intervals.to_csv(run_dir / "membership_intervals.csv", index=False)
    events.to_csv(run_dir / "membership_events.csv", index=False)
    file_manifest = []
    for key, value in paths.items():
        if key in {"workspace", "output", "cache"}:
            continue  # Run products and unrelated workspace files are not source inputs.
        p = root / str(value)
        if p.is_file():
            candidates = [p]
        elif p.is_dir():
            candidates = sorted(v for v in p.rglob("*") if v.is_file() and v.suffix in {".parquet", ".xlsx", ".csv", ".json"})
        else:
            candidates = []
        for source in candidates:
            stat = source.stat()
            file_manifest.append({"input": key, "path": str(source), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    pd.DataFrame(file_manifest).to_csv(run_dir / "source_manifest.csv", index=False)
    # Keep each new run reviewable even when expensive array construction was
    # resumed from an exactly matching persistent cache.
    for source in sorted(audit_dir.glob("*.csv")):
        shutil.copy2(source, run_dir / source.name)
    storage_metadata = {"identity": cache.identity, "directory": str(array_dir),
                        "disk_backed": disk_backed, "shape": shape,
                        "array_order": "C: contiguous daily portfolio rows",
                        "float_dtype": str(dtype), "stock_batch_size": block_size,
                        "projected_array_gb": projected,
                        "source_batch_rows": int(runtime.get("source_batch_rows", 25_000)),
                        "source_reader_workspace_mb": float(runtime.get("source_reader_workspace_mb", 64))}
    pd.Series(storage_metadata, dtype="object").to_json(run_dir / "daily_array_storage.json", indent=2)
    pd.Series({"checks": memory_telemetry}, dtype="object").to_json(
        run_dir / "memory_preflight_data.json", indent=2)
    release_array_pages(market)
    aliases = {"raw_open": market["open"], "raw_close": market["close"], "raw_high": market["high"], "raw_low": market["low"]}
    market.update(aliases)
    result = {"root": root, "calendar": calendar, "codes": codes, "market": market, "industry": industry,
        "financials": financials, "membership": intervals, "membership_end": membership_end, "security_master": master,
        "listing_dates": master.listing_date, "delisting_dates": master.delisting_date, "readiness": gates,
        "industry_end": industry["close"].index[-1], "calendar_source": calendar_source, "limits": optional["limits"], "suspensions": optional["suspensions"],
        "projected_array_gb": projected, "array_storage": storage_metadata,
        "memory_telemetry": memory_telemetry}
    result.update(market)
    print(f"Daily arrays: {len(calendar):,} sessions × {len(codes):,} securities; "
          f"approximately {projected:.2f} GiB {'on disk' if disk_backed else 'in memory'}; "
          f"working blocks ≤{block_size} securities", flush=True)
    return result
