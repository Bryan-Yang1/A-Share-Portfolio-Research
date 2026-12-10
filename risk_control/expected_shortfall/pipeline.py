"""Explicit V2.2 stages; no fitting, loading or backtest runs on import."""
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
from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest, get_cache_context, initialize_cache
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel
from portfolio_execution.equity_simulator.core.pipeline import run_stage
from portfolio_execution.equity_simulator.core.runtime import configure_runtime
from .config import validate_config
from .index_data import assert_index_sources_unchanged, index_source_snapshot, load_index_data


REQUIRED_STAGES = ('data', 'allocation', 'portfolios', 'baseline_parity', 'analysis')


def _json(path):
    return json.loads(Path(path).read_text())


def _dates(frame):
    for column in frame.columns:
        if column.endswith('_date') or column == 'date':
            values = frame[column]
            if pd.api.types.is_datetime64_any_dtype(values):
                frame[column] = pd.to_datetime(values).dt.normalize()
            else:
                text = values.astype('string').str.replace(r'\.0$', '', regex=True)
                frame[column] = pd.to_datetime(text, format='mixed', errors='raise').dt.normalize()
    return frame


def _artifact_record(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {'path': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def initialize_run(config):
    """Qualify immutable sources, then create only a new V2.2 run/cache."""
    cfg = validate_config(config)
    cfg.pop('_cache', None)
    resources = configure_runtime(cfg)
    root = Path(cfg['paths']['workspace'])
    source = Path(cfg['v22']['source_run'])
    if _json(source / 'run_status.json').get('status') != 'complete':
        raise ValueError('V2.2 requires a completed V2 source run')
    old = _json(source / 'config.json')
    if cfg['run']['start_date'] != old['run']['start_date']:
        raise ValueError('Preserve the saved RF start for calibration and parity; use analysis periods to view later dates')
    for record in _json(source / 'source_hashes.json'):
        verify_source(root, Path('rf_rf_v2') / record['path'], record['sha256'])
    cfg['v22_alpha_source_identity'] = qualify_reuse(cfg)
    files = [source / name for name in [
        'config.json', 'run_status.json', 'source_hashes.json', 'portfolios/daily.csv',
        'portfolios/schedule.csv', 'portfolios/targets_manifest.json',
        'reference/daily.csv', 'reference/book_manifest.json',
    ]]
    for name in ['reference/book_manifest.json', 'portfolios/targets_manifest.json']:
        files.extend(Path(row['path']) for row in _json(source / name)['partitions'])
    cfg['v22_source_artifacts'] = [_artifact_record(path) for path in sorted(set(files))]
    cfg['v22_index_snapshot'] = index_source_snapshot(cfg)
    packages = (root / 'portfolio_execution/equity_simulator', root / 'risk_control/beta_overlay', Path(__file__).parent)
    hashes = []
    for package in packages:
        hashes.extend({'path': str(path.relative_to(root)), 'sha256': file_digest(path)}
                      for path in sorted(package.rglob('*.py')))
    cfg['v22_implementation_identity'] = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    cfg['v22_versions'] = {name: metadata.version(name) for name in [
        'numpy', 'pandas', 'polars', 'pyarrow', 'scipy', 'scikit-learn', 'matplotlib']}
    cache = initialize_cache(cfg)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir = root / cfg['paths']['output'] / f'run_{stamp}_{uuid.uuid4().hex[:6]}'
    run_dir.mkdir(parents=True)
    atomic_json(run_dir / 'config.json', cfg)
    atomic_json(run_dir / 'environment.json', {'created_at_utc': stamp,
                'packages': cfg['v22_versions'], 'resources': resources})
    atomic_json(run_dir / 'cache_reference.json', cache)
    atomic_json(run_dir / 'source_hashes.json', hashes)
    atomic_json(run_dir / 'run_status.json', {'status': 'initialized', 'stages': [], 'created_at_utc': stamp})
    for package in packages:
        shutil.copytree(package, run_dir / 'code_snapshot' / package.name,
                        ignore=shutil.ignore_patterns('__pycache__'))
    notebook = root / 'RF-RF_v2_2.ipynb'
    if notebook.is_file():
        shutil.copy2(notebook, run_dir / notebook.name)
    print(f'V2.2 run: {run_dir}\nFrozen RF + synthetic A-share index allocation; no RF refitting.', flush=True)
    return cfg, run_dir


def load_saved_assets(cfg, run_dir):
    """Load frozen RF maps/books and index quotes; never extend saved RF signals."""
    get_cache_context(cfg, stage='v22_identity_check')
    assert_index_sources_unchanged(cfg, cfg['v22_index_snapshot'])
    source = Path(cfg['v22']['source_run'])
    data = load_market_data(cfg, run_dir)
    indices = load_index_data(cfg, data['calendar'], run_dir)
    full_reference = _dates(pd.read_csv(source / 'reference/daily.csv'))
    saved_daily = _dates(pd.read_csv(source / 'portfolios/daily.csv'))
    calendar = pd.DatetimeIndex(data['calendar'])
    code_last = indices['metadata']['code_last_quotes']
    if any(value is None for value in code_last.values()):
        raise ValueError('Each configured index needs at least one observed open and close on the RF calendar')
    endpoint = min(full_reference.execution_date.max(), pd.Timestamp(data['industry_end']),
                   *(pd.Timestamp(value) for value in code_last.values()))
    if cfg['run'].get('end_date'):
        endpoint = min(endpoint, pd.Timestamp(cfg['run']['end_date']))
    daily = full_reference.loc[full_reference.execution_date.le(endpoint)].copy().reset_index(drop=True)
    if daily.empty:
        raise ValueError('No common saved RF / index execution history')
    if (calendar.get_indexer(daily.signal_date) < 0).any():
        raise ValueError('Saved reference signal dates lie outside the frozen market calendar')
    execution_positions = calendar.get_indexer(daily.execution_date)
    signal_positions = calendar.get_indexer(daily.signal_date)
    if (execution_positions - signal_positions != 1).any():
        raise ValueError('Saved RF source violates the close-to-next-open clock')
    data = dict(data)
    data['industry_end'] = endpoint
    reference = {
        'book': DailyBook.from_manifest(_json(source / 'reference/book_manifest.json')),
        'daily': daily,
        'schedule': _dates(pd.read_csv(source / 'portfolios/schedule.csv')),
        'monthly_targets': MonthlyPanel.from_manifest(_json(source / 'portfolios/targets_manifest.json')),
    }
    atomic_json(Path(run_dir) / 'data_specification.json', {
        'source_rf_run': str(source), 'RF_retrained': False, 'CI_switching_used': False,
        'first_execution': daily.execution_date.min(), 'last_execution': endpoint,
        'source_rf_last_execution': full_reference.execution_date.max(),
        'index_configured_codes': cfg['indices']['codes'],
        'index_code_last_open_and_close': code_last,
        'risk_reference': 'Independent ideal RF reference close-to-close returns including original intended cash; no managed NAV feedback',
        'risk_horizon': 'one_session; budget applied only at monthly decision dates',
        'index_execution': 'Synthetic index units using exact observed opens; no ETF or constituent replication',
        'calendar': 'Inherited RF stock calendar; existing official-calendar qualification applies',
        'return_basis': cfg['indices']['return_basis'],
        'dividend_qualification': 'Price index alternatives omit dividend income; RF HFQ conventions may differ',
        'availability_qualification': 'Historical quote dates do not verify index launch or live publication dates; live_from is optional supplied evidence',
    })
    return {'data': data, 'reference': reference, 'saved_daily': saved_daily, 'indices': indices}


def verify_baseline(assets, portfolios, cfg, run_dir):
    """Stop on changed RF_ONLY results when the execution assumptions match."""
    old = _json(Path(cfg['v22']['source_run']) / 'config.json')
    comparable = all(cfg[key] == old[key] for key in ['costs', 'execution'])
    comparable &= all(cfg['portfolio'][key] == old['portfolio'][key] for key in [
        'initial_capital_cny', 'liquidity_participation_cap', 'terminal_policy',
        'cash_annual_rate', 'skipped_rebalance_policy', 'liquidity_lookback_sessions'])
    comparable &= cfg['risk']['retry_buys'] == old['risk']['retry_buys']
    saved = assets['saved_daily'].loc[assets['saved_daily'].portfolio.eq('RF_BASE')].set_index('trade_date').sort_index()
    current = portfolios['daily'].loc[portfolios['daily'].portfolio.eq('RF_ONLY')].set_index('trade_date').sort_index()
    prefix = saved.loc[saved.index <= current.index.max()] if len(current) else saved.iloc[:0]
    same_grid = len(current) > 0 and not current.index.has_duplicates and current.index.equals(prefix.index)
    if comparable and not same_grid:
        result = {'comparable_to_saved_V2': True, 'pass': False,
                  'reason': 'RF_ONLY must cover an exact nonempty prefix of the saved baseline from the same initial date'}
    elif comparable:
        ret_error = float((current.net_return - prefix.net_return).abs().max())
        nav_error = float((current.nav - prefix.nav).abs().max())
        passed = (np.isfinite(ret_error) and np.isfinite(nav_error)
                  and ret_error <= cfg['v22_execution']['baseline_return_tolerance']
                  and nav_error <= cfg['v22_execution']['baseline_nav_tolerance_cny'])
        result = {'comparable_to_saved_V2': True, 'pass': bool(passed), 'sessions': len(current),
                  'maximum_daily_return_error': ret_error, 'maximum_nav_error_cny': nav_error,
                  'scope': 'Saved baseline or exact prefix from the same initial date/capital'}
    else:
        result = {'comparable_to_saved_V2': False, 'pass': None,
                  'reason': 'Changed execution, capital, fees, cash return, outage policy or calendar; old NAV is not a parity reference'}
    atomic_json(Path(run_dir) / 'baseline_parity.json', result)
    if result['pass'] is False:
        raise AssertionError(f'RF_ONLY no longer reproduces the frozen V2 baseline: {result}')
    return result


def complete_run(run_dir):
    root = Path(run_dir)
    cfg = _json(root / 'config.json')
    status = _json(root / 'run_status.json')
    latest = {record['name']: record for record in status['stages']}
    missing = [name for name in REQUIRED_STAGES if latest.get(name, {}).get('status') != 'complete']
    if missing:
        raise RuntimeError(f'Cannot complete V2.2 with unresolved stages: {missing}')
    assert_index_sources_unchanged(cfg, cfg['v22_index_snapshot'])
    records = cfg['v22_source_artifacts'] + cfg['v22_alpha_source_identity']['consumed_artifacts']
    for record in records:
        if _artifact_record(record['path']) != {key: record[key] for key in ['path', 'bytes', 'mtime_ns']}:
            raise RuntimeError(f'A frozen RF source changed during the run: {record["path"]}')
    for record in _json(root / 'source_hashes.json'):
        if file_digest(Path(cfg['paths']['workspace']) / record['path']) != record['sha256']:
            raise RuntimeError(f'Implementation changed during the run: {record["path"]}')
    status.update(status='complete', completed_at_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(root / 'run_status.json', status)
    print(f'Complete: {root / "analysis" / "readout.md"}', flush=True)
    return root


__all__ = ['initialize_run', 'load_saved_assets', 'verify_baseline', 'complete_run', 'run_stage']
