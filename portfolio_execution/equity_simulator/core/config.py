"""Central, explicit V1 defaults. Edit a returned config; imports never run research."""
from copy import deepcopy
from pathlib import Path


def default_config(workspace=None):
    """Return a fresh nested dictionary; all lookbacks and experiment choices are editable."""
    root = Path.cwd() if workspace is None else Path(workspace)
    return {
        'paths': {
            'workspace': str(root.resolve()), 'industry_prices': 'CITIC_L1_Price',
            'stock_prices': 'stk_factor_pro', 'constituent_weights': 'industry_constituent_weights',
            'membership_workbook': '20100101constituents.xlsx', 'stock_st': 'stock_st',
            'income': 'income', 'balancesheet': 'balancesheet', 'cashflow': 'cashflow',
            'listed_security_dates': '上市股票<=20260913.xlsx',
            'delisted_security_dates': '退市股票>=20100101.xlsx',
            'price_limits_required': 'stk_limit', 'suspensions_required': 'suspend_d',
            'official_calendar_required': 'trade_cal',
            'dated_cost_schedule_required': 'trading_costs.csv',
            'terminal_outcomes_optional': 'terminal_outcomes.csv',
            'feature_dictionary': str(Path(__file__).parent / 'assets' / 'feature_dictionary.csv'),
            'output': 'change-in-point_RF-RF_v1_output',
            'cache': 'change-in-point_RF-RF_v1_cache',
        },
        'run': {
            'mode': 'exploratory', 'start_date': '2012-01-01', 'end_date': None,
            'fail_if_no_successful_refits': True, 'fail_if_no_integrated_trades': True,
        },
        'runtime': {
            'stock_batch_size': 32, 'disk_backed_arrays': True,
            'source_batch_rows': 25_000, 'source_reader_workspace_mb': 64,
            'mapped_page_working_mb': 128,
            'resume_checkpoints': True, 'force_rebuild': False, 'cache_rf_models': True,
            'memory_budget_gb': 2.0, 'memory_reserve_gb': 0.25,
            'reserve_fraction_of_available': 0.10, 'min_available_gb': 0.35,
            'numerical_threads': 1, 'polars_threads': 1, 'rf_max_workers': 1,
            'heartbeat_seconds': 30,
        },
        'evidence': {
            'original_release_values_verified': False,
            'membership_knowledge_dates_verified': False,
            'security_identities_verified': False,
            'official_calendar_verified': False,
            'terminal_outcomes_verified': False,
        },
        'data': {
            'warmup_start': '2007-01-01', 'formation_start': '2010-01-01',
            'float_dtype': 'float64',
            'st_snapshots_verified_complete': False,
        },
        'industry': {
            'industry_codes': None, 'ci_return_window': 20, 'ci_rank_lag': 220,
            'ci_vol_window': 220, 'ci_smooth_window': 20, 'ci_slope_lag': 1,
            'ci_slope_threshold': 0.0, 'ci_rank_method': 'average', 'ci_std_ddof': 1,
            'stock_ma_window': 240,
            'ma_distance_threshold': 0.0, 'diffusion_smooth_window': 20,
            'industry_vol_window': 60, 'industry_vol_ddof': 1,
            'annualize_industry_volatility': False, 'industry_vol_floor': 1e-8,
            'max_stale_calendar_days': 20, 'minimum_eligible_weight_coverage': 0.80,
            'minimum_eligible_constituents': 1, 'include_estimated_weights': True,
            'require_complete_weight_valuation': True, 'reversal_window': 60,
            'top_k': 6, 'annualization': 252,
        },
        'stock_universe': {
            'min_listing_age_calendar_months': 3, 'min_observed_price_sessions': 63,
            'require_same_day_positive_volume_quote_at_formation': True,
            'exclude_ST_at_formation': True, 'max_nonstructural_feature_missing_fraction': 0.40,
        },
        'accounting': {
            'availability_rule': 'first session after max(ann_date,f_ann_date)',
            'publication_lag_sessions': 1, 'max_fiscal_period_age_calendar_days': 550,
            'require_source_vintage_validation_for_strict_mode': True,
            'primary_scope': 'consolidated', 'prohibit_zero_fill_missing_financial_components': True,
            'growth_denominator_floor_cny': 1.0,
        },
        'features': {
            'momentum_windows': [21, 63, 126, 252], 'volatility_windows': [21, 63, 126],
            'turnover_windows': [21, 63], 'traded_value_window': 21,
            'ma_windows': [20, 60], 'rsi_window': 14,
            'macd_fast': 12, 'macd_slow': 26, 'macd_signal': 9, 'macd_warmup': 130,
            'drawdown_window': 63, 'annualization': 252,
            'max_price_stale_calendar_days': 20,
            'enabled_feature_ids': None,  # None enables all40. Exclusions are logged.
        },
        'preprocessing': {
            'winsor_mad_multiplier': 5.0, 'minimum_finite_industry_peers': 5,
            'neutralization': 'none',  # V1 uses industry z-scores; no hidden size regression.
        },
        'models': {
            'mode': 'exploratory', 'training_months': 12, 'inner_train_months': 4,
            'inner_validation_months': 1, 'n_trees_rf1': 100,
            'n_trees_rf2': 100, 'min_samples_leaf': 20, 'max_depth': None,
            'max_features': 'sqrt', 'feature_retention': 0.80,
            'minimum_training_factor_coverage': 0.70, 'importance_repeats': 5,
            'minimum_admitted_factors': 1, 'save_models': False,
            'importance_max_rows_per_month': 250, 'n_jobs': 1, 'random_state': 42,
            'minimum_extreme_class': 30, 'label_tail_fraction': 0.30,
            'exploratory_cohort_coverage': 0.95, 'strict_cohort_coverage': 1.0,
            'exit_proxy_max_calendar_days': 20, 'allow_exit_valuation_proxy': True,
            'terminal_zero_assumption': True,
            'fit_all_features_control': True, 'retrain_every_months': 1,
            'inner_diagnostics_every_refits': 12, 'inner_max_folds': 3,
            'tune_leaf_sizes': False, 'leaf_grid': [10, 20, 50],
            'prediction_group_permutation': True,
        },
        'portfolio': {
            'controls': ['C00', 'C10', 'C01', 'C11', 'RF_NO_SELECTION',
                         'ALWAYS_DIFFUSION', 'ALWAYS_REVERSAL'],
            'selected_industries': 6, 'stock_fraction_within_industry': 0.20,
            'min_eligible_stocks_per_industry': 20, 'max_stock_target_weight': 0.05,
            'execution_lag_sessions': 1, 'liquidity_participation_cap': 0.01,
            'liquidity_lookback_sessions': 20,
            'initial_capital_cny': 10_000_000.0, 'terminal_policy': 'zero_on_delist',
            'shadow_enabled': True, 'save_daily_holdings': True,
            'detail_portfolios': ['C11'], 'cash_annual_rate': 0.0,
            'skipped_rebalance_policy': 'reconcile_last_targets_sells_only',
        },
        'execution': {
            'lot_rounding': False, 'limit_tolerance': 1e-6,
            'reconciliation_tolerance_cny': 0.05,
            'stale_exposure_calendar_days': 20,
        },
        'costs': {
            'commission_bps_per_side_assumption': 3.0,
            'slippage_bps_per_side_assumption': 10.0,
            'sell_tax_bps_assumption': 0.0, 'transfer_bps_per_side_assumption': 0.0,
            'minimum_commission_cny': 0.0, 'strict_executable_mode_enabled': False,
        },
        'diagnostics': {
            'annualization': 252, 'risk_free_rate': 0.0,
            'score_groups': 5, 'minimum_ic_stocks': 10,
            'bootstrap_block_months': 6, 'bootstrap_resamples': 5000,
            'minimum_evaluation_months': 24,
            'evaluation_start': '2022-01-01', 'evaluation_end': None,
            'minimum_net_cagr_improvement_pp': 1.0,
            'max_additional_drawdown_pp': 5.0,
            'maximum_drawdown_episodes': 5, 'factor_spread_fraction': 0.20,
            'style_feature_ids': ['F01', 'F02', 'F05', 'F06', 'F11', 'F17', 'F18', 'F24', 'F25', 'F30'],
            'make_charts': True,
        },
    }


def validate_config(cfg):
    """Fail early for incompatible knobs; do not silently ignore a requested mode."""
    if cfg['run']['mode'] not in {'exploratory', 'strict'}:
        raise ValueError("run.mode must be 'exploratory' or 'strict'")
    cfg['models']['mode'] = cfg['run']['mode']
    for key in ['stock_batch_size', 'source_batch_rows', 'numerical_threads', 'polars_threads', 'rf_max_workers', 'heartbeat_seconds']:
        value = cfg['runtime'][key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'runtime.{key} must be a positive integer')
    if cfg['runtime']['memory_budget_gb'] <= 0 or cfg['runtime']['memory_reserve_gb'] < 0:
        raise ValueError('Runtime working-memory budget must be positive and reserve nonnegative')
    if not 0 <= cfg['runtime']['reserve_fraction_of_available'] < 1 or cfg['runtime']['min_available_gb'] < 0:
        raise ValueError('Runtime reserve fraction must be in [0,1), and minimum available RAM nonnegative')
    for key in ['source_reader_workspace_mb', 'mapped_page_working_mb']:
        if cfg['runtime'][key] < 0:
            raise ValueError(f'runtime.{key} must be nonnegative')
    for section, keys in {
        'models': ['training_months', 'inner_train_months', 'n_trees_rf1', 'n_trees_rf2',
                   'importance_repeats', 'minimum_extreme_class', 'retrain_every_months'],
        'portfolio': ['selected_industries', 'min_eligible_stocks_per_industry', 'execution_lag_sessions',
                      'liquidity_lookback_sessions'],
        'industry': ['ci_return_window', 'ci_rank_lag', 'ci_vol_window', 'ci_smooth_window',
                     'ci_slope_lag', 'stock_ma_window', 'diffusion_smooth_window', 'industry_vol_window',
                     'reversal_window', 'minimum_eligible_constituents'],
        'features': ['traded_value_window', 'rsi_window', 'macd_fast', 'macd_slow',
                     'macd_signal', 'macd_warmup', 'drawdown_window', 'annualization'],
    }.items():
        for key in keys:
            value = cfg[section][key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{section}.{key} must be a positive integer')
    for section, key in [('models', 'feature_retention'), ('models', 'exploratory_cohort_coverage'),
                         ('portfolio', 'stock_fraction_within_industry'),
                         ('portfolio', 'max_stock_target_weight'),
                         ('industry', 'minimum_eligible_weight_coverage')]:
        if not 0 < cfg[section][key] <= 1:
            raise ValueError(f'{section}.{key} must be in (0,1]')
    if not 0 < cfg['models']['label_tail_fraction'] < 0.5:
        raise ValueError('models.label_tail_fraction must be in (0,0.5)')
    if cfg['preprocessing']['neutralization'] != 'none':
        raise ValueError('V1 implements industry scaling only; regression neutralization is not implemented.')
    if cfg['models']['inner_validation_months'] != 1:
        raise ValueError('V1 inner validation is one formation month; change training length/cadence instead.')
    for key, length in [('momentum_windows', 4), ('volatility_windows', 3),
                        ('turnover_windows', 2), ('ma_windows', 2)]:
        values = cfg['features'][key]
        if len(values) != length or any(not isinstance(v, int) or v < 1 for v in values):
            raise ValueError(f'features.{key} must contain {length} positive integer windows')
    if cfg['features']['macd_fast'] >= cfg['features']['macd_slow']:
        raise ValueError('MACD fast span must be shorter than its slow span')
    for ddof, window in [('ci_std_ddof', 'ci_vol_window'), ('industry_vol_ddof', 'industry_vol_window')]:
        if not 0 <= cfg['industry'][ddof] < cfg['industry'][window]:
            raise ValueError(f'industry.{ddof} must be nonnegative and smaller than {window}')
    if len(set(cfg['portfolio']['controls'])) != len(cfg['portfolio']['controls']):
        raise ValueError('Portfolio control names must be unique')
    if cfg['portfolio']['skipped_rebalance_policy'] not in {'reconcile_last_targets_sells_only', 'retain_holdings_cancel_orders'}:
        raise ValueError('Unsupported skipped-rebalance policy')
    for key in ['initial_capital_cny', 'liquidity_participation_cap']:
        if cfg['portfolio'][key] <= 0:
            raise ValueError(f'portfolio.{key} must be positive')
    for section, key in [('industry', 'max_stale_calendar_days'), ('features', 'max_price_stale_calendar_days'),
                         ('execution', 'stale_exposure_calendar_days'), ('models', 'exit_proxy_max_calendar_days'),
                         ('models', 'inner_diagnostics_every_refits')]:
        if not isinstance(cfg[section][key], int) or cfg[section][key] < 0:
            raise ValueError(f'{section}.{key} must be a nonnegative integer')
    folds = cfg['models']['inner_max_folds']
    if folds is not None and (not isinstance(folds, int) or folds < 1):
        raise ValueError('models.inner_max_folds must be positive or None (all eligible folds)')
    cap = cfg['models']['importance_max_rows_per_month']
    if cap is not None and (not isinstance(cap, int) or cap < 4):
        raise ValueError('models.importance_max_rows_per_month must be at least four or None (no cap)')
    valid_ids = {f'F{i:02d}' for i in range(1, 41)}
    for section, key in [('features', 'enabled_feature_ids'), ('diagnostics', 'style_feature_ids')]:
        values = cfg[section][key]
        if values is not None and (not isinstance(values, list) or not values or set(values) - valid_ids):
            raise ValueError(f'{section}.{key} must be a nonempty list of implemented F01–F40 IDs, or None')
    if cfg['diagnostics']['bootstrap_block_months'] < 1 or cfg['diagnostics']['bootstrap_resamples'] < 1:
        raise ValueError('Bootstrap block length and resample count must be positive')
    if cfg['accounting']['publication_lag_sessions'] < 1:
        raise ValueError('accounting.publication_lag_sessions must be at least one')
    if cfg['accounting']['availability_rule'] != 'first session after max(ann_date,f_ann_date)':
        raise ValueError('V1 supports max(ann_date,f_ann_date) availability only; change publication_lag_sessions for a conservative delay.')
    if not cfg['accounting']['prohibit_zero_fill_missing_financial_components']:
        raise ValueError('V1 always preserves missing financial components; financial zero filling is not supported.')
    if not {'C00', 'C10', 'C01', 'C11'}.issubset(cfg['portfolio']['controls']):
        raise ValueError('The four matched controls C00/C10/C01/C11 are required for V1 attribution.')
    if cfg['portfolio']['selected_industries'] != cfg['industry']['top_k']:
        raise ValueError('industry.top_k and portfolio.selected_industries must agree')
    if cfg['models']['fit_all_features_control'] is False and 'RF_NO_SELECTION' in cfg['portfolio']['controls']:
        raise ValueError('Enable models.fit_all_features_control or remove RF_NO_SELECTION control')
    if cfg['portfolio']['terminal_policy'] not in {'zero_on_delist', 'carry_last_mark'}:
        raise ValueError('V1 terminal_policy must be zero_on_delist or carry_last_mark')
    cfg['models']['terminal_zero_assumption'] = cfg['portfolio']['terminal_policy'] == 'zero_on_delist'
    if cfg['execution']['lot_rounding']:
        raise ValueError('V1 uses adjusted-return units; raw-share lot/corporate-action execution is not implemented.')
    if cfg['run']['mode'] == 'strict' or cfg['costs']['strict_executable_mode_enabled']:
        raise ValueError('Strict PIT/raw-share execution is not supported by V1. Use exploratory mode; data gates remain explicit.')
    if cfg['models']['training_months'] <= cfg['models']['inner_train_months'] + 1:
        raise ValueError('Training history must support a maturity gap and at least one inner validation month')
    return deepcopy(cfg)
