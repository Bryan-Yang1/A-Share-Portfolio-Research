"""Explicit V2 risk experiments; the RF scientific specification stays frozen."""
from copy import deepcopy
from pathlib import Path
import math

from .core.config import default_config as _rf_defaults, validate_config as _validate_rf

CANDIDATES = ('RF_BASE', 'RF_VOL', 'RF_DOWN', 'RF_BOTH')


def default_config(workspace=None):
    cfg = _rf_defaults(workspace)
    cfg['paths'].update(output='RF-RF_v2_output', cache='RF-RF_v2_cache')
    cfg['alpha'] = {
        'mode': 'reuse',
        'source_run': 'change-in-point_RF-RF_v1_output/run_20261025T115155Z_f59b07',
        'verify_source_metadata': True,
    }
    cfg['risk'] = {
        'candidates': list(CANDIDATES), 'annualization': 252,
        'horizon_sessions': 1, 'history_sessions': 1260,
        'benchmark_window_sessions': 63,
        'min_history_sessions': 750, 'minimum_direct_weight_coverage': 0.75,
        'minimum_total_weight_coverage': 0.98,
        'max_stale_calendar_days': 20, 'industry_proxy_multiplier': 1.5,
        'max_history_age_sessions': 3,
        'ewma_half_life': 20.0, 'volatility_target_annual': 0.20,
        'tail_probability': 0.05, 'downside_loss_budget': 0.02,
        'caviar_beta_upper': 0.995, 'caviar_optimizer_starts': 4,
        'caviar_intercept_upper_pct': 10.0, 'caviar_news_upper': 5.0,
        'caviar_seed_sessions': 63,
        'caviar_optimizer_maxiter': 300, 'caviar_optimizer_ftol': 1e-7,
        'caviar_refit_every_months': 1, 'variance_floor': 1e-10,
        'loss_floor': 1e-5,
        'maximum_forecast_carry_sessions': 3, 'fallback_exposure': 0.50,
        'exposure_floor': 0.0, 'exposure_ceiling': 1.0,
        'smoothing_alpha': 1.0, 'exposure_band': 0.05,
        'max_daily_increase': 1.0, 'max_daily_decrease': 1.0,
        'retry_buys': True,
        'static_exposures': {'STATIC_50': 0.50, 'STATIC_75': 0.75},
        'checkpoint_months': True,
    }
    cfg['portfolio']['detail_portfolios'] = list(CANDIDATES)
    cfg['portfolio']['shadow_enabled'] = False
    cfg['diagnostics'].update(
        common_forecast_period=True, reference_portfolio='RF_BASE',
        risk_exposure_tolerance=0.03, forecast_calibration_bins=10,
    )
    return cfg


def validate_config(config):
    cfg = _validate_rf(deepcopy(config))
    if cfg['alpha']['mode'] not in {'reuse', 'rebuild'}:
        raise ValueError('alpha.mode must be reuse or rebuild')
    if cfg['alpha']['mode'] == 'reuse' and not cfg['alpha'].get('source_run'):
        raise ValueError('alpha.source_run is required for verified reuse')
    r = cfg['risk']
    numeric_keys = [
        'ewma_half_life', 'volatility_target_annual', 'downside_loss_budget',
        'industry_proxy_multiplier', 'variance_floor', 'loss_floor', 'caviar_optimizer_ftol',
        'caviar_intercept_upper_pct', 'caviar_news_upper', 'minimum_direct_weight_coverage',
        'minimum_total_weight_coverage', 'smoothing_alpha', 'caviar_beta_upper',
        'tail_probability', 'exposure_floor', 'fallback_exposure', 'exposure_ceiling',
        'exposure_band', 'max_daily_increase', 'max_daily_decrease',
    ]
    for key in numeric_keys:
        value = r[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'risk.{key} must be a finite number')
    for key in ['retry_buys', 'checkpoint_months']:
        if not isinstance(r[key], bool):
            raise ValueError(f'risk.{key} must be True or False')
    if cfg['portfolio']['execution_lag_sessions'] != 1:
        raise ValueError('V2 implements close signals executed at the next open; execution_lag_sessions must be 1')
    if tuple(r['candidates']) != CANDIDATES:
        raise ValueError(f'The four primary candidates must remain {CANDIDATES}')
    for key in ['annualization', 'horizon_sessions', 'history_sessions', 'min_history_sessions', 'benchmark_window_sessions',
                'caviar_optimizer_starts', 'caviar_optimizer_maxiter', 'caviar_refit_every_months', 'caviar_seed_sessions']:
        if isinstance(r[key], bool) or not isinstance(r[key], int) or r[key] < 1:
            raise ValueError(f'risk.{key} must be a positive integer')
    if r['history_sessions'] < r['min_history_sessions'] or r['min_history_sessions'] < 100:
        raise ValueError('Risk history must exceed the minimum, and the minimum must be at least 100 sessions')
    if r['minimum_total_weight_coverage'] < r['minimum_direct_weight_coverage']:
        raise ValueError('Total history coverage cannot be below direct stock coverage')
    if r['horizon_sessions'] >= r['min_history_sessions']:
        raise ValueError('Risk horizon must be shorter than the minimum estimation history')
    if r['min_history_sessions'] < r['horizon_sessions'] + 101:
        raise ValueError('Risk history must retain at least 100 delayed-news quantile targets')
    for key in ['ewma_half_life', 'volatility_target_annual', 'downside_loss_budget',
                'industry_proxy_multiplier', 'variance_floor', 'loss_floor', 'caviar_optimizer_ftol',
                'caviar_intercept_upper_pct', 'caviar_news_upper']:
        if not isinstance(r[key], (int, float)) or not math.isfinite(r[key]) or r[key] <= 0:
            raise ValueError(f'risk.{key} must be finite and positive')
    for key in ['minimum_direct_weight_coverage', 'minimum_total_weight_coverage',
                'smoothing_alpha', 'caviar_beta_upper']:
        if not 0 < r[key] <= 1:
            raise ValueError(f'risk.{key} must be in (0,1]')
    if r['caviar_beta_upper'] >= 1:
        raise ValueError('CAViaR autoregressive persistence must be strictly below one')
    if r['caviar_intercept_upper_pct'] <= r['loss_floor'] * 100 * (1 - r['caviar_beta_upper']):
        raise ValueError('CAViaR intercept bound must exceed its numerical lower bound')
    if not 0 < r['tail_probability'] < 0.5:
        raise ValueError('risk.tail_probability is the lower-tail probability, e.g. 0.05')
    if not 0 <= r['exposure_floor'] <= r['fallback_exposure'] <= r['exposure_ceiling'] <= 1:
        raise ValueError('Exposure bounds and fallback must be ordered within [0,1]; V2 has no leverage')
    for key in ['exposure_band', 'max_daily_increase', 'max_daily_decrease']:
        if not 0 <= r[key] <= 1:
            raise ValueError(f'risk.{key} must be in [0,1]')
    for key in ['maximum_forecast_carry_sessions', 'max_stale_calendar_days', 'max_history_age_sessions']:
        if isinstance(r[key], bool) or not isinstance(r[key], int) or r[key] < 0:
            raise ValueError(f'risk.{key} must be a nonnegative integer')
    if not isinstance(r['static_exposures'], dict):
        raise ValueError('risk.static_exposures must map control names to predeclared allocations')
    for name, exposure in r['static_exposures'].items():
        if (not isinstance(name, str) or name in CANDIDATES or not name.startswith('STATIC_')
                or isinstance(exposure, bool) or not isinstance(exposure, (int, float))
                or not math.isfinite(exposure) or not 0 <= exposure <= 1):
            raise ValueError('Static controls require unique STATIC_ names and exposures in [0,1]')
    d = cfg['diagnostics']
    for key in ['forecast_calibration_bins', 'bootstrap_block_months', 'bootstrap_resamples', 'minimum_evaluation_months']:
        if isinstance(d[key], bool) or not isinstance(d[key], int) or d[key] < 1:
            raise ValueError(f'diagnostics.{key} must be a positive integer')
    if d['reference_portfolio'] != 'RF_BASE':
        raise ValueError('V2 compares risk overlays against the fixed RF_BASE reference')
    if not isinstance(d['risk_exposure_tolerance'], (int, float)) or not 0 <= d['risk_exposure_tolerance'] <= 1:
        raise ValueError('diagnostics.risk_exposure_tolerance must be in [0,1]')
    cfg['paths']['workspace'] = str(Path(cfg['paths']['workspace']).resolve())
    return cfg
