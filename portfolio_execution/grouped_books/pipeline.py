"""Replay frozen V2 scores with three stock-selection rules and one funded engine."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import platform
import shutil
import uuid

import numpy as np
import pandas as pd

from data_preparation.archive_sources import source_location, verify_source
from portfolio_execution.equity_simulator.alpha import build_or_load_alpha, load_market_data, qualify_reuse
from portfolio_execution.equity_simulator.config import validate_config
from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest, get_cache_context, initialize_cache
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel, write_month_partition
from portfolio_execution.equity_simulator.core.pipeline import run_stage
from portfolio_execution.equity_simulator.core.portfolio import (
    _calendar_and_codes, _load_cost_schedule, _market_array, _materialize_ledger, _terminal_events,
)
from portfolio_execution.equity_simulator.core.runtime import configure_runtime
from portfolio_execution.equity_simulator.execution import _execution_settings, _exposure_decisions, _simulate_one
from portfolio_execution.equity_simulator.reference import TARGET_COLUMNS, build_reference_book

from .grouping import VARIANTS, load_scoreable_pool, select_grouped_targets


_DEFAULT_RUN = 'RF-RF_v2_output/run_20261028T132954Z_c62443'
_REQUIRED_STAGES = ('data', 'targets', 'portfolios', 'analysis')
_SOURCE_MANIFESTS = {
    'original_targets': 'alpha_targets_manifest.json',
    'raw_characteristics': 'feature_panel_raw/manifest.json',
    'label_outcomes': 'models/labels_and_outcomes_manifest.json',
}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _resolve(workspace, path):
    return (workspace / Path(path).expanduser()).resolve()


def default_config(workspace, source_run=None):
    """Start with the exact settings used by the saved funded baseline."""
    workspace = Path(workspace).expanduser().resolve()
    source = _resolve(workspace, source_run or _DEFAULT_RUN)
    cfg = _read_json(source / 'config.json')
    for key in ('_cache', 'implementation_identity', 'alpha_source_identity', 'v2_package_versions'):
        cfg.pop(key, None)
    cfg.setdefault('_archive_workspace', cfg['paths']['workspace'])
    dictionary = workspace / source_location('rf_rf_v2/core/assets/feature_dictionary.csv')
    cfg['paths'].update(workspace=str(workspace), output='RF-RF_v2_11_output', cache='RF-RF_v2_11_cache',
                        feature_dictionary=str(dictionary))
    cfg['v211'] = {'source_run': str(source), 'min_group_size': 10}
    return cfg


def _file_stamp(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {'path': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def _source_snapshot(source, alpha_identity):
    alpha_source = Path(alpha_identity['source_run'])
    paths = {source / item for item in ('config.json', 'run_status.json', 'source_hashes.json',
                                       'portfolios/daily.csv', 'alpha_target_schedule.csv')}
    for kind, name in _SOURCE_MANIFESTS.items():
        manifest_path = (source if kind == 'original_targets' else alpha_source) / name
        paths.add(manifest_path)
        paths.update(Path(row['path']) for row in _read_json(manifest_path)['partitions'])
    paths.update(alpha_source / row['file'] for row in alpha_identity['artifacts'])
    paths.update(Path(row['path']) for row in alpha_identity['consumed_artifacts'])
    return [_file_stamp(path) for path in sorted(paths)]


def _assert_sources_unchanged(cfg):
    for record in cfg['v211_source_artifacts']:
        if _file_stamp(record['path']) != record:
            raise RuntimeError(f'A frozen V2 artifact changed during the experiment: {record["path"]}')


def initialize_run(config):
    """Qualify the frozen V2 run and create a separate V2.11 run folder."""
    cfg = validate_config(config)
    cfg.pop('_cache', None)
    workspace = Path(cfg['paths']['workspace'])
    source = _resolve(workspace, cfg['v211']['source_run'])
    cfg['v211']['source_run'] = str(source)
    minimum = cfg['v211']['min_group_size']
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 1:
        raise ValueError('v211.min_group_size must be a positive integer')
    if _read_json(source / 'run_status.json').get('status') != 'complete':
        raise ValueError('V2.11 requires a completed original V2 source run')
    original = _read_json(source / 'config.json')
    matched_sections = ('run', 'alpha', 'portfolio', 'risk', 'execution', 'costs', 'evidence')
    changed = [section for section in matched_sections if cfg[section] != original[section]]
    if changed or cfg['alpha']['mode'] != 'reuse':
        raise ValueError(f'V2.11 requires the saved V2 alpha, calendar and funding settings: {changed}')
    for record in _read_json(source / 'source_hashes.json'):
        verify_source(workspace, Path('rf_rf_v2') / record['path'], record['sha256'])
    resources = configure_runtime(cfg)
    alpha_identity = qualify_reuse(cfg)
    original_alpha_identity = original['alpha_source_identity']
    for key in ('source_identity', 'source_run', 'artifacts', 'consumed_artifacts', 'inventory_sha256'):
        if alpha_identity[key] != original_alpha_identity[key]:
            raise ValueError(f'The frozen alpha differs from the completed V2 run: {key}')
    cfg['v211_alpha_identity'] = alpha_identity
    cfg['v211_source_artifacts'] = _source_snapshot(source, alpha_identity)
    experiment_package = Path(__file__).resolve().parent
    implementation = {path.name: file_digest(path) for path in sorted(experiment_package.glob('*.py'))}
    cfg['v211_implementation_identity'] = sha256(json.dumps(implementation, sort_keys=True).encode()).hexdigest()
    output = _resolve(workspace, cfg['paths']['output'])
    cache = _resolve(workspace, cfg['paths']['cache'])
    original_locations = [source, Path(alpha_identity['source_run']), Path(alpha_identity['source_cache']),
                          _resolve(workspace, original['paths']['output']),
                          _resolve(workspace, original['paths']['cache'])]
    if output == cache or any(path.is_relative_to(old) for path in (output, cache) for old in original_locations):
        raise ValueError('Use separate V2.11 output and cache directories outside the frozen V2 sources')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir = output / f'run_{stamp}_{uuid.uuid4().hex[:6]}'
    run_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(run_dir / 'config.json', cfg)
    atomic_json(run_dir / 'run_status.json', {'status': 'initialized', 'created_at_utc': stamp, 'stages': []})
    atomic_json(run_dir / 'environment.json', {'python': platform.python_version(), 'resources': resources})
    snapshot = run_dir / 'code_snapshot' / experiment_package.name
    snapshot.mkdir(parents=True)
    for name in implementation:
        shutil.copy2(experiment_package / name, snapshot / name)
    notebook = workspace / 'RF-RF_v2_11.ipynb'
    if notebook.is_file():
        shutil.copy2(notebook, run_dir / notebook.name)
    return cfg, run_dir


def load_inputs(cfg, run_dir):
    """Open the frozen scores, characteristic partitions and read-only market maps."""
    _assert_sources_unchanged(cfg)
    source = Path(cfg['v211']['source_run'])
    data = load_market_data(cfg, run_dir)
    alpha = build_or_load_alpha(data, cfg, run_dir)
    alpha_source = Path(alpha['source_run'])
    raw_panel = MonthlyPanel.from_manifest(_read_json(alpha_source / _SOURCE_MANIFESTS['raw_characteristics']))
    target_panel = MonthlyPanel.from_manifest(_read_json(source / _SOURCE_MANIFESTS['original_targets']))
    schedule = pd.read_csv(source / 'alpha_target_schedule.csv', parse_dates=['formation_date', 'execution_date'])
    saved_daily = pd.read_csv(source / 'portfolios/daily.csv', parse_dates=['trade_date', 'date'])
    saved_daily = saved_daily.loc[saved_daily.portfolio.eq('RF_BASE')].sort_values('trade_date').reset_index(drop=True)
    dates = pd.DatetimeIndex(saved_daily.trade_date)
    calendar = pd.DatetimeIndex(data['calendar'])
    if (dates.empty or dates.has_duplicates
            or not dates.equals(calendar[(calendar >= dates[0]) & (calendar <= dates[-1])])):
        raise ValueError('The saved baseline must cover a continuous period on the frozen execution calendar')
    if (schedule.empty or schedule.formation_date.duplicated().any() or schedule.execution_date.duplicated().any()
            or set(schedule.formation_date) != set(target_panel.months)
            or schedule.execution_date.min() != dates[0] or schedule.execution_date.max() > dates[-1]):
        raise ValueError('The saved V2 target schedule and funded baseline dates do not agree')
    data['industry_end'] = dates[-1]
    return {'data': data, 'alpha': alpha, 'alpha_source_run': alpha_source, 'raw_panel': raw_panel,
            'baseline': {'targets': target_panel, 'schedule': schedule}, 'saved_daily': saved_daily}


def build_targets(inputs, cfg, run_dir):
    """Keep the original formation schedule and change only the order of selection."""
    _assert_sources_unchanged(cfg)
    run_dir = Path(run_dir)
    paths = {arm: {} for arm in VARIANTS}
    counts = {arm: {} for arm in VARIANTS}
    audits, memberships = [], []
    alpha, baseline = inputs['alpha'], inputs['baseline']
    forecasts = alpha['predictions'].groupby('formation_date', sort=False)
    empty = alpha['predictions'].iloc[:0]
    schedule = baseline['schedule'].sort_values('formation_date')
    for row in schedule.itertuples(index=False):
        date = row.formation_date
        saved = baseline['targets'].read(date)
        if not row.success and not saved.empty:
            raise ValueError(f'Failed V2 formation {date.date()} unexpectedly contains stock targets')
        # A failed V2 refit cannot select any stocks, regardless of group membership.
        choices = dict.fromkeys(VARIANTS, saved)
        if row.success:
            predictions = forecasts.get_group(date) if date in forecasts.groups else empty
            pool = load_scoreable_pool(date, alpha['panel'], predictions, inputs['raw_panel'],
                                       require_all_scores=cfg['models']['fit_all_features_control'])
            if len(pool) != row.common_scoreable_stocks:
                raise AssertionError(f'The scoreable universe differs from saved V2 on {date.date()}')
            choices, audit, membership = select_grouped_targets(pool, saved,
                                                               min_group_size=cfg['v211']['min_group_size'])
            audits.append(audit)
            memberships.append(membership)
        for arm, frame in choices.items():
            paths[arm][date] = write_month_partition(run_dir / 'targets' / arm, date, frame)
            counts[arm][date] = len(frame)
    if not memberships:
        raise ValueError('No successful V2 formations with usable characteristics')
    panels = {arm: MonthlyPanel(paths[arm], counts[arm], columns=TARGET_COLUMNS) for arm in VARIANTS}
    for arm, panel in panels.items():
        atomic_json(run_dir / 'targets' / arm / 'manifest.json', panel.manifest())
    grouping_audit = pd.concat(audits, ignore_index=True)
    membership = pd.concat(memberships, ignore_index=True)
    schedule.to_csv(run_dir / 'targets' / 'formation_schedule.csv', index=False)
    grouping_audit.to_csv(run_dir / 'targets' / 'grouping_audit.csv', index=False)
    membership.to_parquet(run_dir / 'targets' / 'group_membership.parquet', index=False)
    return {'targets_by_arm': panels, 'grouping_audit': grouping_audit, 'membership': membership}


def _execution_arrays(data):
    calendar, codes = _calendar_and_codes(data)
    shape = len(calendar), len(codes)
    blank, false = np.broadcast_to(np.nan, shape), np.broadcast_to(False, shape)
    return {name: _market_array(data, columns, shape, fallback) for name, columns, fallback in (
        ('open', ['open_hfq'], None), ('close_exact', ['close_hfq_exact', 'exact_close_hfq'], None),
        ('mark_open', ['mark_open_hfq'], None), ('mark_close', ['mark_close_hfq', 'close_hfq'], None),
        ('raw_open', ['raw_open', 'open'], blank), ('upper', ['upper_limit', 'up_limit'], blank),
        ('lower', ['lower_limit', 'down_limit'], blank), ('suspended', ['suspended', 'is_suspended'], false),
        ('age', ['quote_age_days'], None), ('adv', ['adv_cny'], None),
    )}


def _verify_baseline(saved, replay, run_dir):
    columns = {'net_return': 1e-12, 'nav': 1e-3, 'costs_cash': 1e-5, 'turnover_one_way': 1e-12}
    errors = {name: float(np.abs(replay[name].to_numpy() - saved[name].to_numpy()).max())
              for name in columns}
    passes = all(np.isfinite(error) and error <= columns[name] for name, error in errors.items())
    atomic_json(Path(run_dir) / 'baseline_parity.json', {'pass': passes, 'sessions': len(replay),
                'maximum_absolute_errors': errors, 'absolute_tolerances': columns})
    if not passes:
        raise AssertionError(f'Replayed RF_BASE differs from the completed V2 baseline: {errors}')


def run_funded(inputs, grouped, cfg, run_dir):
    """Use the original V2 funded RF_BASE engine once per independent target book."""
    _assert_sources_unchanged(cfg)
    data, saved = inputs['data'], inputs['saved_daily']
    run_dir = Path(run_dir)
    calendar, _ = _calendar_and_codes(data)
    arrays = _execution_arrays(data)
    fees, terminals = _load_cost_schedule(cfg), _terminal_events(data, cfg)
    schedule = inputs['baseline']['schedule']
    schedule_hash = sha256(schedule.to_csv(index=False).encode()).hexdigest()
    output = {}
    for arm in VARIANTS:
        print(f'{arm}: original V2 close-to-next-open funded execution', flush=True)
        arm_cfg = deepcopy(cfg)
        arm_cfg['v211_arm'] = arm
        # Keep daily aggregates, fills, events and sector P&L. The full per-stock
        # valuation and holdings ledgers are unnecessary for this target experiment.
        arm_cfg['portfolio']['detail_portfolios'] = []
        arm_cfg['risk']['static_exposures'] = {}
        panel = grouped['targets_by_arm'][arm]
        arm_cfg['v211_execution_identity'] = {
            'schedule_sha256': schedule_hash, 'last_session': str(saved.trade_date.iloc[-1].date()),
            'target_partitions': {str(date.date()): file_digest(panel.paths[date]) for date in panel.months},
        }
        cache_info = initialize_cache(arm_cfg)
        folder = run_dir / 'portfolios' / arm
        targets = {'targets': panel, 'schedule': schedule}
        reference = build_reference_book(data, targets, arm_cfg, folder)
        # The V2 interface expects a table of daily caps. RF_BASE only consumes
        # the reference and always applies a 1.0 exposure multiplier.
        neutral = reference['daily'][['signal_date', 'execution_date']].assign(
            cap_vol=1.0, cap_downside=1.0, cap_both=1.0, forecast_ready=False,
            volatility_forecast_annual=np.nan, downside_var_loss=np.nan,
        )
        decisions = _exposure_decisions(reference, {'daily': neutral}, arm_cfg, calendar)
        decisions = decisions.loc[decisions.portfolio.eq('RF_BASE')].copy()
        cache = get_cache_context(arm_cfg, 'execution_v211')
        result = _simulate_one('RF_BASE', data, reference, decisions, arm_cfg, _execution_settings(arm_cfg),
                               arrays, fees, terminals, cache)
        daily = result.pop('daily').sort_values('trade_date').reset_index(drop=True)
        if daily.empty or not daily.trade_date.equals(saved.trade_date):
            raise AssertionError(f'{arm} failed to cover the saved V2 trading sessions exactly')
        if arm == 'RF_BASE':
            _verify_baseline(saved, daily, run_dir)
        for name, ledger in result.items():
            published = _materialize_ledger(ledger, cache.path('ledgers'), folder / 'ledgers' / cache.identity)
            atomic_json(folder / f'{name}_manifest.json', published.manifest())
        atomic_json(folder / 'cache_reference.json', cache_info)
        atomic_json(folder / 'execution_metadata.json', {
            'variant': arm, 'native_ledger_portfolio_label': 'RF_BASE', 'risk_overlays': False,
            'engine': 'Original V2 independently funded close-to-next-open execution',
            'assumptions': {'portfolio': cfg['portfolio'], 'execution': cfg['execution'], 'costs': cfg['costs']},
            'checkpoints': arm_cfg['v211_execution_identity'],
        })
        daily['portfolio'] = arm
        daily.to_csv(folder / 'daily.csv', index=False)
        output[arm] = daily
    pd.concat(output.values(), ignore_index=True).to_parquet(run_dir / 'portfolios' / 'daily.parquet', index=False)
    return output


def complete_run(run_dir):
    """Mark the experiment complete after all notebook stages succeed."""
    root = Path(run_dir)
    cfg = _read_json(root / 'config.json')
    _assert_sources_unchanged(cfg)
    status = _read_json(root / 'run_status.json')
    latest = {row['name']: row['status'] for row in status['stages']}
    pending = [name for name in _REQUIRED_STAGES if latest.get(name) != 'complete']
    if pending:
        raise RuntimeError(f'V2.11 still has unfinished stages: {pending}')
    status.update(status='complete', completed_at_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(root / 'run_status.json', status)
    return root
