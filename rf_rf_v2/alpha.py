"""One frozen RF signal stream, either rebuilt once or verified and reused."""
from pathlib import Path
from datetime import datetime, timezone
import gc
import hashlib
import json
import shutil

import numpy as np
import pandas as pd

from .core.archive_paths import relocate_path
from .core.cache import atomic_json, file_digest
from .core.panels import MonthlyPanel
from .core.storage import guard_working_memory


def _source_path(cfg, path):
    workspace = cfg['paths']['workspace']
    return relocate_path(path, workspace, cfg.get('_archive_workspace', workspace)).resolve()


def _source_root(cfg):
    return _source_path(cfg, cfg['alpha']['source_run'])


def _inventory(paths, root):
    records, seen = [], set()
    for key, value in sorted(paths.items()):
        if key in {'workspace', 'output', 'cache', 'feature_dictionary'}:
            continue
        path = (root / str(value)).resolve()
        if not path.exists():
            records.append({'input': key, 'path': str(path), 'exists': False})
            continue
        files = [path] if path.is_file() else sorted(p for p in path.rglob('*')
            if p.is_file() and p.suffix in {'.parquet', '.xlsx', '.csv', '.json'})
        for file in files:
            if file in seen:
                continue
            seen.add(file)
            stat = file.stat()
            records.append({'input': key, 'path': str(file), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
    return records


def qualify_reuse(cfg):
    """Read metadata only; reject changed alpha settings, sources or RF code."""
    if cfg['alpha']['mode'] != 'reuse':
        return {'mode': 'rebuild'}
    if not cfg['alpha'].get('verify_source_metadata', True):
        raise ValueError('Unverified reuse is not supported; rebuild alpha when inputs change')
    source = _source_root(cfg)
    status = json.loads((source / 'run_status.json').read_text())
    if status.get('status') != 'complete':
        raise ValueError('Reuse requires a completed V1 run')
    old = json.loads((source / 'config.json').read_text())
    differences = []
    for section in ['models', 'features', 'preprocessing', 'stock_universe', 'accounting', 'data']:
        for key, value in old[section].items():
            if section == 'models' and key in {'n_jobs', 'save_models'}:
                continue
            if cfg[section].get(key) != value:
                differences.append(f'{section}.{key}')
    for key in ['stock_fraction_within_industry', 'min_eligible_stocks_per_industry',
                'max_stock_target_weight', 'execution_lag_sessions', 'terminal_policy', 'liquidity_lookback_sessions']:
        if cfg['portfolio'].get(key) != old['portfolio'].get(key):
            differences.append(f'portfolio.{key}')
    if cfg['industry'].get('industry_codes') != old['industry'].get('industry_codes'):
        differences.append('industry.industry_codes')
    if differences:
        raise ValueError('RF/source settings changed; set alpha.mode="rebuild": ' + ', '.join(differences))
    if pd.Timestamp(cfg['run']['start_date']) < pd.Timestamp(old['run']['start_date']):
        raise ValueError('Saved RF forecasts do not cover an earlier execution start; use rebuild mode')
    cache_ref = json.loads((source / 'cache_reference.json').read_text())
    cache_root = _source_path(cfg, cache_ref['root'])
    identity_path = cache_root / 'identity.json'
    identity = json.loads(identity_path.read_text())
    if identity['identity'] != cache_ref['identity']:
        raise ValueError('Stored market cache identity differs from the V1 archive reference')
    expected = [{**row, 'path': str(_source_path(cfg, row['path']))}
                for row in identity['sources'] if row['input'] != 'feature_dictionary']
    actual = _inventory(cfg['paths'], Path(cfg['paths']['workspace']))
    if expected != actual:
        raise ValueError('Source paths/files/size/mtime differ from the fixed RF run. Rebuild alpha; old forecasts cannot cover changed data.')
    origins = json.loads((Path(__file__).parent / 'RF_CORE_ORIGIN.json').read_text())
    hashes = {row['file']: row['sha256'] for row in origins['copied_sources']}
    snapshot = source / 'code_snapshot' / 'change_in_point_rf_rf_v1'
    for name in ['models.py', 'features.py', 'data.py']:
        if file_digest(snapshot / name) != hashes[name]:
            raise ValueError(f'RF core {name} differs from the saved run; use rebuild mode')
    if file_digest(Path(cfg['paths']['feature_dictionary'])) != file_digest(snapshot / 'assets' / 'feature_dictionary.csv'):
        raise ValueError('Feature dictionary differs from saved RF run')
    consumed_partitions = []
    for manifest_name in ['feature_panel_model/manifest.json', 'models/prepared_panel_manifest.json',
                          'models/labels_and_outcomes_manifest.json']:
        manifest = json.loads((source / manifest_name).read_text())
        if any(not _source_path(cfg, row['path']).is_file() for row in manifest['partitions']):
            raise FileNotFoundError(f'Reused monthly files are missing: {manifest_name}')
        if manifest_name.startswith('feature_panel_model/'):
            consumed_partitions.extend(_source_path(cfg, row['path']) for row in manifest['partitions'])
    artifacts = ['models/predictions.parquet', 'models/refit_audit.parquet', 'feature_panel_model/manifest.json',
                 'daily_array_storage.json', 'security_master.csv', 'membership_intervals.csv']
    artifact_stats = []
    for name in artifacts:
        path = source / name
        stat = path.stat()
        artifact_stats.append({'file': name, 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
    storage = json.loads((source / 'daily_array_storage.json').read_text())
    consumed_partitions.extend(sorted(_source_path(cfg, storage['directory']).glob('*.npy')))
    consumed_partitions.append(cache_root / 'data' / 'stock_calendar.parquet')
    consumed_stats = []
    for path in consumed_partitions:
        stat = path.stat()
        consumed_stats.append({'path': str(path.resolve()), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
    return {'mode': 'reuse', 'source_run': str(source), 'source_cache': str(cache_root),
            'source_identity': cache_ref['identity'], 'artifacts': artifact_stats, 'consumed_artifacts': consumed_stats,
            'inventory_sha256': hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest(),
            'qualification': 'Fixed source metadata and RF scientific settings; V1 output values remain assumption-dependent.'}


def load_market_data(cfg, run_dir):
    """Reuse completed read-only market maps, or invoke the frozen full reader."""
    root, run_dir = Path(cfg['paths']['workspace']), Path(run_dir)
    if cfg['alpha']['mode'] == 'rebuild':
        from .core.data import load_data
        return load_data(root, cfg, run_dir)
    source = _source_root(cfg)
    qualified = qualify_reuse(cfg)
    storage = json.loads((source / 'daily_array_storage.json').read_text())
    if not storage.get('disk_backed'):
        raise ValueError('Saved RF run lacks reusable disk-backed market arrays; use rebuild mode')
    cache_root = Path(qualified['source_cache'])
    calendar_frame = pd.read_parquet(cache_root / 'data' / 'stock_calendar.parquet')
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar_frame.trade_date), name='trade_date')
    calendar = calendar[calendar >= pd.Timestamp(cfg['data']['warmup_start'])]
    master = pd.read_csv(source / 'security_master.csv', dtype={'ts_code': str})
    master['listing_date'] = pd.to_datetime(master.listing_date, errors='coerce')
    master['delisting_date'] = pd.to_datetime(master.delisting_date, errors='coerce')
    master = master.set_index('ts_code')
    codes = pd.Index(master.index.astype(str), name='ts_code')
    if codes.has_duplicates or not codes.is_monotonic_increasing:
        raise ValueError('Reused security master must preserve the original sorted, unique stock axis')
    saved_membership = pd.read_csv(source / 'membership_intervals.csv', dtype={'ts_code': str, 'index_code': str})
    membership_codes = pd.Index(sorted(saved_membership.ts_code.dropna().unique()), name='ts_code')
    if not membership_codes.equals(codes):
        raise ValueError('Reused membership and security master disagree on the market code axis')
    shape = (len(calendar), len(codes))
    if list(shape) != storage['shape']:
        raise ValueError('Saved market array axes do not match calendar/security master')
    array_dir = _source_path(cfg, storage['directory'])
    market = {}
    required = ['open', 'close', 'high', 'low', 'open_hfq', 'close_hfq', 'close_hfq_carried',
                'mark_open_hfq', 'quote_age_days', 'quote_mask', 'adv_cny', 'upper_limit',
                'lower_limit', 'suspended', 'vol', 'amount', 'turnover_rate', 'total_mv', 'circ_mv']
    for field in required:
        values = np.load(array_dir / f'{field}.npy', mmap_mode='r', allow_pickle=False)
        if values.shape != shape:
            raise ValueError(f'Wrong saved array shape: {field}')
        market[field] = values
    market['close_hfq_exact'] = market['close_hfq']
    market['close_hfq'] = market.pop('close_hfq_carried')
    market['mark_close_hfq'] = market['close_hfq']
    for raw in ['open', 'close', 'high', 'low']:
        market['raw_' + raw] = market[raw]
    from .core.data import load_industry_prices
    industry = load_industry_prices(root / cfg['paths']['industry_prices'], cfg['industry']['industry_codes'])
    membership = saved_membership
    for column in ['start_date', 'end_date']:
        membership[column] = pd.to_datetime(membership[column], errors='coerce')
    readiness = pd.read_csv(source / 'data_readiness_gates.csv')
    for filename in ['data_readiness_gates.csv', 'source_manifest.csv', 'input_quality.csv', 'security_master.csv']:
        shutil.copy2(source / filename, run_dir / filename)
    telemetry = guard_working_memory(cfg, 64 * 1024**2, 'read-only V2 market-map metadata')
    atomic_json(run_dir / 'market_reuse.json', {**qualified, 'arrays_opened_read_only': True,
        'shape': shape, 'array_directory': str(array_dir), 'memory_preflight': telemetry})
    result = {'root': root, 'calendar': calendar, 'codes': codes, 'market': market,
              'industry': industry, 'industry_end': industry['close'].index[-1],
              'membership': membership, 'security_master': master,
              'listing_dates': master.listing_date, 'delisting_dates': master.delisting_date,
              'readiness': readiness, 'financials': {}, 'array_storage': storage,
              'projected_array_gb': storage['projected_array_gb']}
    result.update(market)
    print(f'Reused read-only market maps: {shape[0]:,} sessions × {shape[1]:,} securities', flush=True)
    return result


def build_or_load_alpha(data, cfg, run_dir):
    """Return one shared signal stream, preserving every RF scientific setting."""
    run_dir = Path(run_dir)
    if cfg['alpha']['mode'] == 'reuse':
        qualified = qualify_reuse(cfg)
        source = _source_root(cfg)
        panel = MonthlyPanel.from_manifest(json.loads((source / 'feature_panel_model' / 'manifest.json').read_text()))
        predictions = pd.read_parquet(source / 'models' / 'predictions.parquet')
        audits = pd.read_parquet(source / 'models' / 'refit_audit.parquet')
        for frame in [predictions, audits]:
            frame['formation_date'] = pd.to_datetime(frame.formation_date).dt.normalize()
        atomic_json(run_dir / 'alpha_reuse.json', {**qualified, 'forecast_rows': len(predictions),
            'formation_months': len(audits), 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
            'ci_industry_gating': 'Removed from new baseline target construction; saved RF scores are unchanged.'})
        return {'panel': panel, 'predictions': predictions, 'refit_audit': audits,
                'source_run': str(source), 'feature_dictionary': pd.read_csv(source / 'feature_dictionary.csv')}
    from .core.features import build_feature_panel
    from .core.models import prepare_feature_panel, build_labels, fit_predict_rolling
    features = build_feature_panel(data, cfg, run_dir, compute_industry_signals=False)
    prepared = prepare_feature_panel(features['panel'], cfg, run_dir)
    labels, cohorts = build_labels(data, prepared, cfg, run_dir)
    models = fit_predict_rolling(data, prepared, labels, cohorts, cfg, run_dir)
    data.pop('financials', None)
    gc.collect()
    return {'panel': features['panel'], 'predictions': models['predictions'],
            'refit_audit': models['refit_audit'], 'feature_dictionary': features['feature_dictionary']}
