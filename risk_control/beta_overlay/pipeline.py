"""Explicit, qualified V2.1 stages. No data or strategy is evaluated on import."""
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
import hashlib
import json
import shutil
import uuid

import numpy as np
import pandas as pd

from data_preparation.archive_sources import verify_source
from portfolio_execution.equity_simulator.alpha import load_market_data, qualify_reuse
from portfolio_execution.equity_simulator.books import DailyBook
from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest, initialize_cache
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel
from portfolio_execution.equity_simulator.core.pipeline import run_stage
from portfolio_execution.equity_simulator.core.runtime import configure_runtime
from .config import validate_config

REQUIRED_STAGES = ('data', 'beta', 'allocation', 'portfolios', 'baseline_parity', 'analysis')


def _json(path):
    return json.loads(Path(path).read_text())


def _dates(values):
    """Accept ISO dates and integer YYYYMMDD without nanosecond inference."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.to_datetime(values, errors='raise').dt.normalize()
    text = values.astype('string').str.replace(r'\.0$', '', regex=True)
    return pd.to_datetime(text, format='mixed', errors='raise').dt.normalize()


def _parse_dates(frame):
    for column in frame:
        if column.endswith('_date') or column in {'date', 'risk_history_end'}:
            frame[column] = _dates(frame[column])
    return frame


def initialize_run(config):
    cfg = validate_config(config)
    cfg.pop('_cache', None)
    resources = configure_runtime(cfg)
    root = Path(cfg['paths']['workspace'])
    source = Path(cfg['hybrid']['source_run'])
    if _json(source / 'run_status.json').get('status') != 'complete':
        raise ValueError('V2.1 requires a completed V2 source run')
    for record in _json(source / 'source_hashes.json'):
        verify_source(root, Path('rf_rf_v2') / record['path'], record['sha256'])
    cfg['v21_alpha_source_identity'] = qualify_reuse(cfg)
    files = [source / relative for relative in [
        'config.json', 'portfolios/daily.csv', 'portfolios/decisions.csv',
        'portfolios/schedule.csv', 'portfolios/targets_manifest.json',
        'reference/daily.csv', 'reference/book_manifest.json', 'risk/daily_forecasts.parquet',
    ]]
    files += [Path(item['path']) for item in _json(source / 'reference/book_manifest.json')['partitions']]
    files += [Path(value) for value in [cfg['beta'].get('benchmark_path'),
                                       cfg['hybrid'].get('industry_total_return_path')] if value]
    cfg['v21_source_artifacts'] = [{'path': str(path), 'bytes': path.stat().st_size,
                                  'mtime_ns': path.stat().st_mtime_ns} for path in files]
    packages = (root / 'portfolio_execution/equity_simulator', Path(__file__).parent)
    hashes = []
    for package in packages:
        hashes += [{'path': str(path.relative_to(root)), 'sha256': file_digest(path)}
                   for path in sorted(package.rglob('*.py'))]
    cfg['v21_implementation_identity'] = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    cfg['v21_versions'] = {name: metadata.version(name) for name in
                          ['numpy', 'pandas', 'polars', 'pyarrow', 'scipy', 'scikit-learn', 'matplotlib']}
    cache = initialize_cache(cfg)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir = root / cfg['paths']['output'] / f'run_{stamp}_{uuid.uuid4().hex[:6]}'
    run_dir.mkdir(parents=True)
    atomic_json(run_dir / 'config.json', cfg)
    atomic_json(run_dir / 'environment.json', {'created_at_utc': stamp,
                'packages': cfg['v21_versions'], 'resources': resources})
    atomic_json(run_dir / 'cache_reference.json', cache)
    atomic_json(run_dir / 'source_hashes.json', hashes)
    atomic_json(run_dir / 'run_status.json', {'status': 'initialized', 'stages': [], 'created_at_utc': stamp})
    for package in packages:
        shutil.copytree(package, run_dir / 'code_snapshot' / package.name,
                        ignore=shutil.ignore_patterns('__pycache__'))
    notebook = root / 'RF-RF_v2_1.ipynb'
    if notebook.is_file():
        shutil.copy2(notebook, run_dir / notebook.name)
    print(f'V2.1 run: {run_dir}\nSynthetic-index research; RF models are not refitted.', flush=True)
    return cfg, run_dir


def _read_frame(path):
    path = Path(path)
    return pd.read_parquet(path) if path.suffix.lower() == '.parquet' else pd.read_csv(path)


def _prepare_industry_data(data, cfg):
    path = cfg['hybrid'].get('industry_total_return_path')
    if not path:
        return
    frame = _read_frame(path)
    required = {'trade_date', 'index_code', 'open', 'close'}
    if required.difference(frame):
        raise ValueError('Industry total-return input requires trade_date,index_code,open,close')
    frame['trade_date'] = _dates(frame.trade_date)
    frame['index_code'] = frame.index_code.astype(str)
    if frame.duplicated(['trade_date', 'index_code']).any():
        raise ValueError('Duplicate industry total-return OHLC keys')
    codes = data['industry']['close'].columns
    dates = data['industry']['close'].index
    if not set(codes).issubset(frame.index_code.unique()):
        raise ValueError('The total-return file must cover every supplied industry code')
    for field in ['open', 'close']:
        values = frame.pivot(index='trade_date', columns='index_code', values=field).reindex(index=dates, columns=codes)
        values = values.apply(pd.to_numeric, errors='raise')
        if not np.isfinite(values.to_numpy()).all() or (values.to_numpy() <= 0).any():
            raise ValueError('Industry total-return OHLC must be complete and positive on the original calendar')
        data['industry'][field] = values


def _prepare_benchmark(data, cfg):
    b = cfg['beta']
    if b['benchmark_mode'] == 'external':
        frame = _read_frame(b['benchmark_path'])
        if not {'trade_date', 'close'}.issubset(frame):
            raise ValueError('External benchmark requires trade_date and close columns')
        frame['trade_date'] = _dates(frame.trade_date)
        if frame.trade_date.duplicated().any():
            raise ValueError('External benchmark dates must be unique')
        prices = pd.Series(pd.to_numeric(frame.close, errors='raise').to_numpy(),
                           index=frame.trade_date).sort_index()
        if not np.isfinite(prices.to_numpy()).all() or prices.le(0).any():
            raise ValueError('External benchmark closes must be finite and positive')
        # Reindex BEFORE differencing: a missing trading session must not turn
        # a multi-session return into an apparently one-session observation.
        returns = prices.reindex(data['calendar']).pct_change(fill_method=None)
        description = 'User-supplied benchmark; close-return basis declared by the input provider'
    else:
        close = data['industry']['close'].reindex(data['calendar'])
        component = close.pct_change(fill_method=None)
        returns = component.mean(axis=1).where(component.notna().all(axis=1))
        description = ('Equal-weight daily-return proxy of all supplied CITIC industry indices; '
                       'not an official broad-market index, investable product or PIT-verified universe')
    data['benchmark_returns'] = returns.rename('benchmark_return')
    label = (str(b['benchmark_path']) if b['benchmark_mode'] == 'external'
             else 'equal_weight_industry_proxy')
    data['benchmark_metadata'] = {'mode': b['benchmark_mode'], 'label': label, 'description': description,
                                  'path': b.get('benchmark_path'), 'missing_returns_filled': False}


def load_saved_assets(cfg, run_dir):
    source = Path(cfg['hybrid']['source_run'])
    data = load_market_data(cfg, run_dir)
    daily = _parse_dates(pd.read_csv(source / 'reference/daily.csv'))
    start = pd.Timestamp(cfg['run']['start_date'])
    end = pd.Timestamp(cfg['run']['end_date']) if cfg['run'].get('end_date') else daily.execution_date.max()
    daily = daily.loc[daily.execution_date.between(start, end)].reset_index(drop=True)
    if daily.empty:
        raise ValueError('Requested execution dates do not intersect the saved RF reference')
    reference = {'book': DailyBook.from_manifest(_json(source / 'reference/book_manifest.json')),
                 'daily': daily,
                 'schedule': _parse_dates(pd.read_csv(source / 'portfolios/schedule.csv')),
                 'monthly_targets': MonthlyPanel.from_manifest(_json(source / 'portfolios/targets_manifest.json'))}
    data['industry_end'] = min(data['industry_end'], daily.execution_date.max())
    _prepare_industry_data(data, cfg)
    _prepare_benchmark(data, cfg)
    data['hybrid_metadata'] = {'mode': 'synthetic_index',
        'industry_return_basis': cfg['hybrid']['index_return_basis'],
        'mixed_return_basis_qualification': cfg['hybrid']['source_return_basis'],
        'index_tradability': 'Assumed quoted index units; no ETF quote, limits, tracking or capacity validation'}
    decisions = _parse_dates(pd.read_csv(source / 'portfolios/decisions.csv'))
    decisions = decisions.loc[decisions.signal_date.isin(daily.signal_date)].reset_index(drop=True)
    saved_daily = _parse_dates(pd.read_csv(source / 'portfolios/daily.csv'))
    atomic_json(Path(run_dir) / 'data_specification.json', {
        'benchmark': data['benchmark_metadata'], 'hybrid': data['hybrid_metadata'],
        'first_execution': daily.execution_date.min(), 'last_execution': daily.execution_date.max(),
        'RF_retrained': False, 'CI_switching_used': False})
    return {'data': data, 'reference': reference, 'saved_daily': saved_daily,
            'saved_decisions': decisions}


def verify_baseline(assets, portfolios, cfg, run_dir):
    old = _json(Path(cfg['hybrid']['source_run']) / 'config.json')
    comparable = all(cfg[section] == old[section] for section in ['costs', 'execution'])
    comparable &= all(cfg['portfolio'][key] == old['portfolio'][key] for key in
                      ['initial_capital_cny', 'liquidity_participation_cap', 'terminal_policy',
                       'cash_annual_rate', 'skipped_rebalance_policy', 'liquidity_lookback_sessions'])
    comparable &= cfg['risk']['retry_buys'] == old['risk']['retry_buys']
    saved = assets['saved_daily'].loc[assets['saved_daily'].portfolio.eq('RF_BASE')].set_index('trade_date').sort_index()
    current = portfolios['daily'].loc[portfolios['daily'].portfolio.eq('RF_ONLY')].set_index('trade_date').sort_index()
    comparable &= current.index.equals(saved.index)
    if not comparable:
        result = {'comparable_to_saved_V2': False, 'pass': None,
                  'reason': 'Date range, fees, capital or execution settings intentionally differ; old NAV is not a parity reference'}
    else:
        ret_error = float((current.net_return - saved.net_return).abs().max())
        nav_error = float((current.nav - saved.nav).abs().max())
        result = {'comparable_to_saved_V2': True, 'observations': len(current),
                  'maximum_daily_return_error': ret_error, 'maximum_nav_error_cny': nav_error,
                  'pass': ret_error <= cfg['hybrid']['baseline_return_tolerance']
                          and nav_error <= cfg['hybrid']['baseline_nav_tolerance_cny']}
    atomic_json(Path(run_dir) / 'baseline_parity.json', result)
    if result['pass'] is False:
        raise AssertionError(f'RF_ONLY no longer reproduces the unchanged V2 baseline: {result}')
    return result


def complete_run(run_dir):
    root = Path(run_dir)
    status = _json(root / 'run_status.json')
    latest = {record['name']: record for record in status['stages']}
    missing = [key for key in REQUIRED_STAGES if latest.get(key, {}).get('status') != 'complete']
    if missing:
        raise RuntimeError(f'Cannot complete V2.1 with unresolved stages: {missing}')
    for record in _json(root / 'config.json')['v21_source_artifacts']:
        path = Path(record['path'])
        if path.stat().st_size != record['bytes'] or path.stat().st_mtime_ns != record['mtime_ns']:
            raise RuntimeError(f'A read-only source changed during the run: {path}')
    status.update(status='complete', completed_at_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(root / 'run_status.json', status)
    print(f'Complete: {root / "analysis" / "readout.md"}', flush=True)
    return root


__all__ = ['initialize_run', 'load_saved_assets', 'verify_baseline', 'complete_run', 'run_stage']
