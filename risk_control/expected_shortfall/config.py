"""V2.2 assumptions, configured before importing numerical libraries."""
from copy import deepcopy
import json
import math
from pathlib import Path

from portfolio_execution.equity_simulator.config import validate_config as validate_v2_config


DEFAULT_SOURCE = 'RF-RF_v2_output/run_20261028T132954Z_c62443'


def default_config(workspace, source_run=DEFAULT_SOURCE):
    root = Path(workspace).resolve()
    source = Path(source_run)
    source = source if source.is_absolute() else root / source
    cfg = deepcopy(json.loads((source / 'config.json').read_text()))
    cfg.pop('_cache', None)
    cfg['paths'].update(workspace=str(root), output='RF-RF_v2_2_output', cache='RF-RF_v2_2_cache')
    cfg['indices'] = {
        'path': str(root / 'index_daily'),
        'codes': ['000300.SH', '000905.SH', '000016.SH'],
        'live_from': {}, 'return_basis': 'price_index',
        'allow_backfilled_history': True, 'require_all_codes': True,
    }
    cfg['v22'] = {
        'source_run': str(source.resolve()),
        'alternative_fractions': [0.0, 0.25, 0.50],
        'primary_alternative_fraction': 0.25, 'primary_portfolio': 'MOM_ES_A25',
        'momentum_sessions': 252, 'top_k': 2,
        'history_sessions': 756, 'min_history_sessions': 504,
        'tail_probability': 0.05, 'min_tail_observations': 20,
        'es_floor': 1e-5, 'budget_mode': 'training_quantile',
        'es_budget': 0.02, 'budget_quantile': 0.25,
        'calibration_start': None, 'calibration_end': '2014-12-31',
        'minimum_calibration_observations': 126,
        'fallback_exposure': 0.0, 'risk_update_frequency': 'monthly',
        'static_index_codes': ['000300.SH', '000905.SH'], 'annualization': 252,
        'make_charts': True,
    }
    cfg['v22_execution'] = {
        'index_prefix': 'IDX::', 'synthetic_index_adv_cny': 1e12,
        'baseline_return_tolerance': 1e-10, 'baseline_nav_tolerance_cny': 1e-5,
        'shared_failed_rf_policy': 'inherit_all_buy_gate',
    }
    cfg['portfolio']['detail_portfolios'] = []
    cfg['portfolio']['shadow_enabled'] = False
    cfg['runtime'].update(numerical_threads=1, polars_threads=1, rf_max_workers=1,
                          resume_checkpoints=True, force_rebuild=False, heartbeat_seconds=30)
    return cfg


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return float(value)


def _integer(section, key, minimum=1):
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{key} must be an integer >= {minimum}')


def validate_config(config):
    cfg = validate_v2_config(config)
    i, s, e = cfg['indices'], cfg['v22'], cfg['v22_execution']
    if cfg['alpha']['mode'] != 'reuse':
        raise ValueError('V2.2 preserves the completed RF stream; alpha.mode must be reuse')
    root = Path(cfg['paths']['workspace'])
    source = Path(s['source_run']).expanduser()
    source = source if source.is_absolute() else root / source
    if not source.is_dir():
        raise FileNotFoundError(source)
    s['source_run'] = str(source.resolve())
    for key in ['output', 'cache']:
        target = (root / cfg['paths'][key]).resolve()
        if not target.is_relative_to(root) or target == root:
            raise ValueError('V2.2 output and cache must be separate folders inside the workspace')
        if target.name != {'output': 'RF-RF_v2_2_output', 'cache': 'RF-RF_v2_2_cache'}[key]:
            raise ValueError('Keep separate V2.2 output/cache folders to preserve older runs')
    if not isinstance(i['codes'], list) or not i['codes'] or len(set(i['codes'])) != len(i['codes']):
        raise ValueError('Declare a nonempty unique list of index codes')
    if any(not isinstance(code, str) or not code.strip() or code.startswith('IDX::') for code in i['codes']):
        raise ValueError('Use raw nonempty index identifiers, without the synthetic IDX:: prefix')
    if len(i['codes']) > 50:
        raise ValueError('V2.2 uses a fixed small universe (at most 50 indices), not a full-universe search')
    path = Path(i['path']).expanduser()
    path = path if path.is_absolute() else root / path
    if not path.exists():
        raise FileNotFoundError(path)
    i['path'] = str(path.resolve())
    if i['return_basis'] not in {'price_index', 'total_return_index'}:
        raise ValueError('Declare index return_basis as price_index or total_return_index')
    for key in ['allow_backfilled_history', 'require_all_codes']:
        if not isinstance(i[key], bool):
            raise ValueError(f'indices.{key} must be boolean')
    if not isinstance(i['live_from'], dict) or set(i['live_from']).difference(i['codes']):
        raise ValueError('indices.live_from must map configured codes to documented availability dates')
    if not i['allow_backfilled_history'] and set(i['live_from']) != set(i['codes']):
        raise ValueError('Supply every live_from date when backfilled index history is prohibited')
    from datetime import date
    for value in i['live_from'].values():
        date.fromisoformat(value)
    for key in ['momentum_sessions', 'top_k', 'history_sessions', 'min_history_sessions',
                'min_tail_observations', 'minimum_calibration_observations', 'annualization']:
        _integer(s, key)
    if not 100 <= s['min_history_sessions'] <= s['history_sessions']:
        raise ValueError('Require 100 <= minimum daily history <= full daily history')
    tail = _finite(s['tail_probability'], 'v22.tail_probability')
    if not 0 < tail < 0.5 or s['min_history_sessions'] * tail < s['min_tail_observations']:
        raise ValueError('The minimum history must supply the declared lower-tail observation mass')
    if s['risk_update_frequency'] != 'monthly':
        raise ValueError('This version implements monthly allocation and risk decisions')
    if s['budget_mode'] not in {'fixed', 'training_quantile'}:
        raise ValueError('budget_mode must be fixed or training_quantile')
    if _finite(s['es_floor'], 'v22.es_floor') <= 0 or _finite(s['es_budget'], 'v22.es_budget') <= 0:
        raise ValueError('ES floor and fixed daily budget must be positive return fractions')
    if not 0 <= _finite(s['budget_quantile'], 'v22.budget_quantile') <= 1:
        raise ValueError('Training budget quantile must be between zero and one')
    if not 0 <= _finite(s['fallback_exposure'], 'v22.fallback_exposure') <= 1:
        raise ValueError('Fallback exposure must remain long-only and unlevered')
    date.fromisoformat(s['calibration_end'])
    if s['calibration_start']:
        date.fromisoformat(s['calibration_start'])
        if s['calibration_start'] > s['calibration_end']:
            raise ValueError('Calibration start cannot follow its end')
    fractions = s['alternative_fractions']
    if not isinstance(fractions, list) or not fractions or len(set(fractions)) != len(fractions):
        raise ValueError('alternative_fractions must be a nonempty unique list')
    for value in fractions:
        if not 0 <= _finite(value, 'alternative fraction') < 1:
            raise ValueError('Alternative fractions must be >=0 and <1; RF remains the primary model')
    if s['primary_alternative_fraction'] not in fractions or s['primary_alternative_fraction'] <= 0:
        raise ValueError('Primary alternative fraction must be a declared positive experiment')
    label = f"{s['primary_alternative_fraction'] * 100:g}".replace('.', 'p')
    if s['primary_portfolio'] != 'MOM_ES_A' + label:
        raise ValueError('Primary portfolio must match the declared primary alternative fraction')
    if not isinstance(s['make_charts'], bool):
        raise ValueError('make_charts must be boolean')
    static = s['static_index_codes']
    if not static or len(static) != len(set(static)) or set(static).difference(i['codes']):
        raise ValueError('Static controls require explicit unique codes from the same index universe')
    if e['index_prefix'] != 'IDX::' or e['shared_failed_rf_policy'] != 'inherit_all_buy_gate':
        raise ValueError('Keep the reserved index prefix and inherited shared RF outage policy')
    for key in ['synthetic_index_adv_cny', 'baseline_return_tolerance', 'baseline_nav_tolerance_cny']:
        if _finite(e[key], 'v22_execution.' + key) <= 0:
            raise ValueError(f'{key} must be positive')
    return cfg
