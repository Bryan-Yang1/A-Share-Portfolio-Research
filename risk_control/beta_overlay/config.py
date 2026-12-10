"""Editable V2.1 research assumptions, loaded before numerical libraries."""
from copy import deepcopy
import json
import math
from pathlib import Path

from portfolio_execution.equity_simulator.config import validate_config as validate_v2_config

DEFAULT_SOURCE = 'RF-RF_v2_output/run_20261028T132954Z_c62443'


def default_config(workspace, source_run=DEFAULT_SOURCE):
    workspace = Path(workspace).resolve()
    source = Path(source_run)
    source = source if source.is_absolute() else workspace / source
    cfg = deepcopy(json.loads((source / 'config.json').read_text()))
    cfg.pop('_cache', None)
    cfg['paths'].update(workspace=str(workspace), output='RF-RF_v2_1_output', cache='RF-RF_v2_1_cache')
    cfg['beta'] = {
        'lookback_sessions': 252, 'min_observations': 126, 'annualization': 252,
        'benchmark_mode': 'equal_weight_industry_proxy', 'benchmark_path': None,
        'min_direct_weight_coverage': 0.90, 'min_total_weight_coverage': 0.98,
        'allow_industry_history_proxy': True, 'max_stale_calendar_days': 20,
        'max_history_age_sessions': 3, 'min_variance': 1e-10,
        'min_beta_gap': 0.10, 'gap_confidence_z': 1.96,
        'maximum_estimate_carry_sessions': 3,
    }
    cfg['allocation'] = {
        'fixed_rf_fractions': [0.25, 0.50, 0.75],
        'target_mode': 'constant', 'target_beta': 1.0, 'base_beta': 1.0,
        'benchmark_volatility_target': 0.20,
        'target_beta_floor': 0.0, 'target_beta_ceiling': 1.5,
        'fallback_rf_fraction': 0.50,
        'smoothing_alpha': 1.0, 'rf_fraction_band': 0.05, 'equity_multiplier_band': 0.05,
        'max_daily_rf_fraction_increase': 1.0, 'max_daily_rf_fraction_decrease': 1.0,
        'max_daily_equity_increase': 1.0, 'max_daily_equity_decrease': 1.0,
        'include_vol_cash_control': True,
    }
    cfg['hybrid'] = {
        'source_run': str(source.resolve()), 'research_mode': 'synthetic_index',
        'index_prefix': 'IDX::', 'synthetic_index_adv_cny': 1e12,
        'industry_total_return_path': None,
        'index_return_basis': 'supplied_price_index',
        'source_return_basis': 'HFQ adjusted stock prices versus supplied industry price indices',
        'shared_failed_rf_policy': 'inherit_all_buy_gate',
        'common_start': '2013-12-02',
        'baseline_return_tolerance': 1e-10, 'baseline_nav_tolerance_cny': 1e-5,
        'realized_beta_window': 126, 'realized_beta_minimum': 63,
    }
    cfg['portfolio']['detail_portfolios'] = []  # Execution saves bounded monthly detail for all arms.
    cfg['runtime'].update(numerical_threads=1, polars_threads=1, rf_max_workers=1,
                          resume_checkpoints=True, force_rebuild=False, heartbeat_seconds=30)
    return cfg


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')


def validate_config(config):
    cfg = validate_v2_config(config)
    b, a, h = cfg['beta'], cfg['allocation'], cfg['hybrid']
    if cfg['alpha']['mode'] != 'reuse':
        raise ValueError('V2.1 reuses a completed fixed RF stream; it does not refit RF models')
    if not Path(h['source_run']).is_dir():
        raise FileNotFoundError(h['source_run'])
    if h['research_mode'] != 'synthetic_index' or h['shared_failed_rf_policy'] != 'inherit_all_buy_gate':
        raise ValueError('V2.1 implements synthetic index research with the shared V2 failed-RF buy gate')
    if h['index_prefix'] != 'IDX::':
        raise ValueError('The reserved synthetic-index identifier prefix is IDX::')
    for section, keys in [(b, ['lookback_sessions', 'min_observations', 'annualization']),
                          (h, ['realized_beta_window', 'realized_beta_minimum'])]:
        for key in keys:
            if isinstance(section[key], bool) or not isinstance(section[key], int) or section[key] < 2:
                raise ValueError(f'{key} must be an integer of at least two')
    if not 3 <= b['min_observations'] <= b['lookback_sessions']:
        raise ValueError('Beta estimation requires 3 <= minimum observations <= lookback')
    if h['realized_beta_minimum'] > h['realized_beta_window']:
        raise ValueError('Realized-beta minimum cannot exceed its rolling window')
    for key in ['max_stale_calendar_days', 'max_history_age_sessions', 'maximum_estimate_carry_sessions']:
        if isinstance(b[key], bool) or not isinstance(b[key], int) or b[key] < 0:
            raise ValueError(f'beta.{key} must be a nonnegative integer')
    for key in ['min_direct_weight_coverage', 'min_total_weight_coverage']:
        _finite(b[key], 'beta.' + key)
        if not 0 < b[key] <= 1:
            raise ValueError(f'beta.{key} must be in (0,1]')
    if b['min_total_weight_coverage'] < b['min_direct_weight_coverage']:
        raise ValueError('Total coverage cannot be smaller than direct stock coverage')
    for key in ['min_variance', 'min_beta_gap']:
        _finite(b[key], 'beta.' + key)
        if b[key] <= 0:
            raise ValueError(f'beta.{key} must be positive')
    _finite(b['gap_confidence_z'], 'beta.gap_confidence_z')
    if b['gap_confidence_z'] < 0:
        raise ValueError('beta.gap_confidence_z must be nonnegative; zero disables its uncertainty gate')
    if not isinstance(b['allow_industry_history_proxy'], bool):
        raise ValueError('beta.allow_industry_history_proxy must be True or False')
    if b['benchmark_mode'] not in {'equal_weight_industry_proxy', 'external'}:
        raise ValueError('Unsupported beta benchmark mode')
    if b['benchmark_mode'] == 'external' and not b.get('benchmark_path'):
        raise ValueError('An external benchmark requires beta.benchmark_path')
    if a['target_mode'] not in {'constant', 'volatility_scaled'}:
        raise ValueError('Allocation target mode must be constant or volatility_scaled')
    for key in ['target_beta', 'base_beta', 'benchmark_volatility_target', 'target_beta_floor',
                'target_beta_ceiling', 'fallback_rf_fraction', 'smoothing_alpha', 'rf_fraction_band',
                'equity_multiplier_band', 'max_daily_rf_fraction_increase', 'max_daily_rf_fraction_decrease',
                'max_daily_equity_increase', 'max_daily_equity_decrease']:
        _finite(a[key], 'allocation.' + key)
    if not 0 <= a['target_beta_floor'] <= a['target_beta'] <= a['target_beta_ceiling']:
        raise ValueError('Target beta and its bounds must be ordered and nonnegative')
    if a['benchmark_volatility_target'] <= 0 or a['base_beta'] < 0:
        raise ValueError('Benchmark volatility target must be positive; base beta must be nonnegative')
    bounded = ['fallback_rf_fraction', 'rf_fraction_band', 'equity_multiplier_band',
               'max_daily_rf_fraction_increase', 'max_daily_rf_fraction_decrease',
               'max_daily_equity_increase', 'max_daily_equity_decrease']
    if any(not 0 <= a[key] <= 1 for key in bounded) or not 0 < a['smoothing_alpha'] <= 1:
        raise ValueError('Allocation fractions and adjustment limits must be within unlevered bounds')
    if not a['fixed_rf_fractions'] or len(set(a['fixed_rf_fractions'])) != len(a['fixed_rf_fractions']):
        raise ValueError('Declare a nonempty, unique set of fixed RF fractions')
    for fraction in a['fixed_rf_fractions']:
        _finite(fraction, 'fixed RF fraction')
        if not 0 < fraction < 1:
            raise ValueError('Fixed RF fractions must be strictly between zero and one')
    if 0.50 not in a['fixed_rf_fractions']:
        raise ValueError('Keep FIXED_RF_50 as the predeclared primary comparator')
    if not isinstance(a['include_vol_cash_control'], bool):
        raise ValueError('allocation.include_vol_cash_control must be True or False')
    _finite(h['synthetic_index_adv_cny'], 'hybrid.synthetic_index_adv_cny')
    if h['synthetic_index_adv_cny'] <= 0:
        raise ValueError('Synthetic index assumed ADV must be positive')
    for section, key in [(b, 'benchmark_path'), (h, 'industry_total_return_path')]:
        if section.get(key):
            path = Path(section[key])
            path = path if path.is_absolute() else Path(cfg['paths']['workspace']) / path
            if not path.is_file():
                raise FileNotFoundError(path)
            section[key] = str(path.resolve())
    if h.get('industry_total_return_path'):
        h['index_return_basis'] = 'user_supplied_total_return_ohlc'
        h['source_return_basis'] = 'HFQ adjusted stock prices versus user-supplied industry total-return OHLC'
    return cfg
