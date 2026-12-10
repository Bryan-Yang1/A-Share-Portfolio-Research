"""Bounded reads and explicit availability checks for local index price proxies.

The downloaded universe is inventoried, but the configured universe is fixed:
coverage, returns and historical performance never select index codes here.
Missing observations remain missing. Index volume is not product liquidity.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from portfolio_execution.equity_simulator.core.cache import atomic_json


def _dates(values, description):
    """Parse dates without interpreting integer YYYYMMDD values as nanoseconds."""
    values = pd.Series(values, copy=False)
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        result = pd.to_datetime(values, errors='coerce')
    else:
        text = values.astype('string').str.strip().str.replace(r'\.0$', '', regex=True)
        compact = text.str.fullmatch(r'\d{8}', na=False)
        result = pd.Series(pd.NaT, index=values.index, dtype='datetime64[ns]')
        result.loc[compact] = pd.to_datetime(text.loc[compact], format='%Y%m%d', errors='coerce')
        result.loc[~compact] = pd.to_datetime(text.loc[~compact], format='%Y-%m-%d', errors='coerce')
    if result.isna().any():
        examples = values.loc[result.isna()].head(3).astype(str).tolist()
        raise ValueError(f'Invalid {description}: {examples}')
    if getattr(result.dt, 'tz', None) is not None or not result.eq(result.dt.normalize()).all():
        raise ValueError(f'{description} must be timezone-naive, daily dates')
    return result


def _date_expression():
    text = pl.col('trade_date').cast(pl.String).str.strip_chars().str.replace(r'\.0$', '')
    return pl.coalesce([
        text.str.strptime(pl.Date, '%Y%m%d', strict=False),
        text.str.strptime(pl.Date, '%Y-%m-%d', strict=False),
    ]).alias('_date')


def _iso(value):
    return None if value is None or pd.isna(value) else pd.Timestamp(value).date().isoformat()


def _source_path(cfg):
    path = Path(cfg['indices']['path']).expanduser()
    return (path if path.is_absolute() else Path(cfg['paths']['workspace']) / path).resolve()


def _source_files(path):
    files = [path] if path.is_file() and path.suffix == '.parquet' else sorted(path.rglob('*.parquet'))
    if not files:
        raise FileNotFoundError(f'No Parquet files in indices.path: {path}')
    return files


def index_source_snapshot(cfg):
    """Cheap source identity for run/cache qualification, including file membership."""
    result = []
    for path in _source_files(_source_path(cfg)):
        stat = path.stat()
        result.append({'path': str(path.resolve()), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
    return result


def assert_index_sources_unchanged(cfg, expected_snapshot):
    """Fail if files were added, removed or replaced since a run was qualified.

    Accept either metadata['source_snapshot'] or metadata['source_files']. As
    with the existing cache identity, this checks stats, not file content hashes.
    """
    keys = ('path', 'bytes', 'mtime_ns')
    expected = sorted(({key: item[key] for key in keys} for item in expected_snapshot), key=lambda x: x['path'])
    try:
        current = sorted(index_source_snapshot(cfg), key=lambda x: x['path'])
    except (OSError, FileNotFoundError) as error:
        raise RuntimeError('Index source changed after run initialization; initialize a fresh V2.2 run.') from error
    if current != expected:
        raise RuntimeError('Index source changed after run initialization; initialize a fresh V2.2 run.')


def _inventory_and_quotes(files, codes):
    """Scan projected columns per file; keep only selected OHLC rows in memory."""
    inventory, selected, sources = {}, [], []
    volume_fields, amount_fields = set(), set()
    for path in files:
        schema = pl.read_parquet_schema(path)
        required = {'ts_code', 'trade_date', 'open', 'high', 'low', 'close'}
        if not required.issubset(schema):
            raise ValueError(f'Index file {path} lacks columns: {sorted(required.difference(schema))}')
        volume_fields.update(set(schema).intersection({'vol', 'volume'}))
        amount_fields.update(set(schema).intersection({'amount'}))
        # Native Polars also reads files written by newer Arrow versions that
        # older local pyarrow readers can reject because of histogram metadata.
        base = pl.scan_parquet(path).with_columns(_date_expression())
        summary = base.group_by('ts_code').agg(
            pl.len().alias('rows'), pl.col('_date').min().alias('first_date'),
            pl.col('_date').max().alias('last_date'),
            pl.col('_date').null_count().alias('invalid_date_rows'),
            pl.col('_date').n_unique().alias('distinct_dates_in_file'),
        ).collect()
        stat = path.stat()
        sources.append({'path': str(path.resolve()), 'bytes': stat.st_size,
                        'mtime_ns': stat.st_mtime_ns, 'rows': int(summary['rows'].sum())})
        for row in summary.iter_rows(named=True):
            if row['ts_code'] is None or not str(row['ts_code']).strip():
                raise ValueError(f'Index file {path} contains missing index codes')
            code = str(row['ts_code'])
            item = inventory.setdefault(code, {'rows': 0, 'first_date': None, 'last_date': None,
                                               'files': 0, 'invalid_date_rows': 0,
                                               'duplicate_date_rows_within_files': 0})
            item['rows'] += int(row['rows'])
            item['files'] += 1
            item['invalid_date_rows'] += int(row['invalid_date_rows'])
            item['duplicate_date_rows_within_files'] += int(row['rows'] - row['distinct_dates_in_file'])
            first, last = _iso(row['first_date']), _iso(row['last_date'])
            if first is not None:
                item['first_date'] = min(item['first_date'] or first, first)
                item['last_date'] = max(item['last_date'] or last, last)
        quotes = base.filter(pl.col('ts_code').is_in(codes)).select(
            'ts_code', 'trade_date', 'open', 'high', 'low', 'close').collect()
        if quotes.height:
            selected.append(quotes.to_pandas())
    columns = ['ts_code', 'trade_date', 'open', 'high', 'low', 'close']
    frame = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame(columns=columns)
    return frame, inventory, sources, sorted(volume_fields), sorted(amount_fields)


def load_index_data(cfg, calendar, run_dir):
    """Return exact observed open/close panels on the original stock calendar.

    ``cfg['indices']`` specifies path, a predeclared list of codes, return_basis,
    require_all_codes, allow_backfilled_history and optional per-code live_from.
    Live dates are supplied facts; the first historical quote is never assumed
    to be the index launch date. The caller decides the common research end.
    """
    settings = cfg['indices']
    codes = list(settings['codes'])
    if not codes or any(not isinstance(code, str) or not code.strip() for code in codes):
        raise ValueError('indices.codes must contain nonempty, explicitly selected index codes')
    if len(codes) != len(set(codes)):
        raise ValueError('indices.codes must be unique')
    if settings.get('return_basis', 'price_index') not in {'price_index', 'total_return_index'}:
        raise ValueError('indices.return_basis must explicitly declare price_index or total_return_index')
    dates = pd.DatetimeIndex(_dates(calendar, 'stock calendar'))
    dates.name = getattr(calendar, 'name', None) or 'trade_date'
    if not len(dates) or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError('Original stock calendar must be nonempty, unique and increasing')
    path = _source_path(cfg)
    snapshot = index_source_snapshot(cfg)
    files = [Path(item['path']) for item in snapshot]
    quotes, inventory, sources, volume_fields, amount_fields = _inventory_and_quotes(files, codes)
    assert_index_sources_unchanged(cfg, snapshot)
    audit_dir = Path(run_dir) / 'index_data'
    metadata = {
        'source_path': str(path), 'source_files': sources, 'source_snapshot': snapshot,
        'file_count': len(files), 'universe_code_count': len(inventory),
        'universe_rows': sum(value['rows'] for value in inventory.values()),
        'universe_inventory': dict(sorted(inventory.items())),
        'configured_codes': codes, 'selected_codes': [],
        'volume_fields': volume_fields, 'amount_fields': amount_fields,
        'return_basis': settings.get('return_basis', 'price_index'),
        'dividend_income_included': settings.get('return_basis', 'price_index') == 'total_return_index',
        'volume_capacity_assumption': 'Index volume/amount are not the liquidity or capacity of a tradable tracking product.',
        'instrument_interpretation': 'Synthetic index-price allocation research; no ETF tracking, spreads or investable fills are supplied.',
        'universe_selection': 'Explicit configured codes; no historical-return or coverage ranking selects the universe.',
        'parquet_reader': 'polars_native; projected per-file inventory and selected-OHLC reads',
        'missing_quotes_filled': False,
        'calendar_first': _iso(dates.min()), 'calendar_last': _iso(dates.max()),
        'calendar_sessions': len(dates), 'status': 'inventory_complete_validation_pending',
        'universe_duplicate_audit': 'Within-file counts for all codes; exact cross-file key validation for selected codes.',
    }
    atomic_json(audit_dir / 'inventory.json', metadata)
    try:
        missing = sorted(set(codes).difference(inventory))
        if missing and settings.get('require_all_codes', True):
            raise ValueError(f'Configured indices absent from downloaded universe: {missing}')
        selected_codes = [code for code in codes if code in inventory]
        if not selected_codes:
            raise ValueError('None of the configured indices has observations')
        quotes['trade_date'] = _dates(quotes.trade_date, 'index trade_date')
        if quotes.duplicated(['ts_code', 'trade_date']).any():
            example = quotes.loc[quotes.duplicated(['ts_code', 'trade_date'], keep=False),
                                 ['ts_code', 'trade_date']].head(5).to_dict('records')
            raise ValueError(f'Duplicate selected index/date keys across source files: {example}')
        fields = ['open', 'high', 'low', 'close']
        values = quotes[fields].apply(pd.to_numeric, errors='raise')
        numeric = values.to_numpy(dtype=float)
        if ((~np.isfinite(numeric)) & (~np.isnan(numeric))).any() or values.le(0).any().any():
            raise ValueError('Observed non-null selected index OHLC must be finite and strictly positive')
        # Some supplied early history has closes but no O/H/L. Preserve those
        # missing fields exactly; a missing execution quote cannot be invented.
        metadata['selected_missing_ohlc_fields'] = {
            code: {field: int(values.loc[quotes.ts_code.eq(code), field].isna().sum()) for field in fields}
            for code in selected_codes}
        tolerance = values.abs().max(axis=1).clip(lower=1.0) * 1e-9
        bad = (values.high + tolerance < values[['open', 'close', 'low']].max(axis=1)) | (
            values.low - tolerance > values[['open', 'close', 'high']].min(axis=1))
        if bad.any():
            example = quotes.loc[bad, ['ts_code', 'trade_date'] + fields].head(3).to_dict('records')
            raise ValueError(f'Invalid selected index OHLC ordering: {example}')
        quotes[fields] = values
        live_from = settings.get('live_from') or {}
        unknown = sorted(set(live_from).difference(codes))
        if unknown:
            raise ValueError(f'indices.live_from contains unselected index codes: {unknown}')
        if not settings.get('allow_backfilled_history', True) and any(code not in live_from for code in selected_codes):
            raise ValueError('Disallowing backfilled history requires verified live_from dates for every selected index')
        live_dates = {code: pd.Timestamp(_dates([value], f'{code} live_from').iloc[0])
                      for code, value in live_from.items()}
        quoted = quotes[['open', 'close']].notna().all(axis=1)
        raw_last = {code: _iso(quotes.loc[quotes.ts_code.eq(code) & quoted, 'trade_date'].max()) for code in selected_codes}
        removed = {}
        for code, start in live_dates.items():
            mask = quotes.ts_code.eq(code) & quotes.trade_date.lt(start)
            removed[code] = int(mask.sum())
            quotes = quotes.loc[~mask].copy()
        panels = {}
        for field in ['open', 'close']:
            panel = quotes.pivot(index='trade_date', columns='ts_code', values=field)
            panels[field] = panel.reindex(index=dates, columns=selected_codes).astype(float)
            panels[field].columns.name = None
        coverage = {}
        for code in selected_codes:
            observed = quotes.loc[quotes.ts_code.eq(code) & quotes[['open', 'close']].notna().all(axis=1), 'trade_date']
            available = panels['close'][code].notna()
            on_calendar = dates[available]
            interior = ((dates >= on_calendar.min()) & (dates <= on_calendar.max())) if len(on_calendar) else np.zeros(len(dates), dtype=bool)
            internal_missing = dates[interior & ~available.to_numpy()]
            coverage[code] = {
                'source_first_quote': _iso(observed.min()), 'source_last_quote': _iso(observed.max()),
                'calendar_observations': int(available.sum()),
                'calendar_missing_quotes': int((~available).sum()),
                'calendar_missing_opens': int(panels['open'][code].isna().sum()),
                'internal_missing_sessions': len(internal_missing),
                'internal_missing_examples': [_iso(date) for date in internal_missing[:10]],
                'live_from': _iso(live_dates.get(code)), 'pre_live_rows_removed': removed.get(code, 0),
                'point_in_time_availability': ('gated_by_user_supplied_live_from; date not independently verified'
                                               if code in live_dates else 'launch_date_and_backfilled_history_unverified'),
            }
        metadata.update({
            'status': 'validated', 'selected_codes': selected_codes, 'missing_configured_codes': missing,
            'coverage': coverage, 'raw_code_last_quotes': raw_last,
            'code_last_quotes': {code: value['source_last_quote'] for code, value in coverage.items()},
            'code_first_quotes': {code: value['source_first_quote'] for code, value in coverage.items()},
            'allow_backfilled_history': settings.get('allow_backfilled_history', True),
            'point_in_time_availability_verified': False,
            'source_endpoint': max((v['last_date'] for v in inventory.values() if v['last_date']), default=None),
        })
        atomic_json(audit_dir / 'inventory.json', metadata)
        return {**panels, 'metadata': metadata}
    except Exception as error:
        metadata.update(status='validation_failed', validation_error=f'{type(error).__name__}: {error}')
        atomic_json(audit_dir / 'inventory.json', metadata)
        raise
