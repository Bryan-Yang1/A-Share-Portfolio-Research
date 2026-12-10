"""Evaluation of RF stock versus matched-industry allocations.

This module reads completed forecasts, allocations and funded execution ledgers.
It cannot change model signals or targets. Comparisons remain retrospective:
the industry sleeve is a synthetic price-index exposure rather than an ETF.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.cache import atomic_json
from portfolio_execution.equity_simulator.core.diagnostics import _canonical_daily, _monthly_returns, performance_stats
from portfolio_execution.equity_simulator.diagnostics import _bootstrap_mean, _performance


_DYNAMIC = ('DYNAMIC_BETA', 'DYNAMIC_BETA_CASH')
_EVENTS = (
    ('2015_initial_crash', '2015-06-12', '2015-09-15'),
    ('2015_peak_to_2018_trough', '2015-06-12', '2018-10-18'),
    ('2018_calendar', '2017-12-31', '2018-12-31'),
    ('2024_initial_decline', '2023-11-23', '2024-02-07'),
    ('2024_rebound', '2024-02-07', '2024-05-20'),
    ('2024_renewed_decline', '2024-05-20', '2024-09-18'),
)


def _numeric(frame, name, default=np.nan):
    return pd.to_numeric(frame[name], errors='coerce') if name in frame else pd.Series(default, index=frame.index, dtype=float)


def _frame(result, key):
    value = result.get(key, pd.DataFrame())
    return value.copy() if isinstance(value, pd.DataFrame) else pd.DataFrame()


def _periods(daily, cfg, allocations):
    first, last = daily.trade_date.min(), daily.trade_date.max()
    periods = {'full_history': (first, last)}
    common = max(first, pd.Timestamp(cfg['hybrid'].get('common_start', '2013-12-02')))
    if 'forecast_ready' in allocations:
        ready = allocations.loc[allocations.forecast_ready.fillna(False).astype(bool)].copy()
        ready['execution_date'] = pd.to_datetime(ready.execution_date).dt.normalize()
        boundaries = ready.groupby('portfolio').execution_date.min()
        if not set(daily.portfolio).issubset(boundaries.index):
            return periods
        # Only the initial boundary changes. All subsequent failures stay in.
        common = max(common, boundaries.max())
    if common <= last:
        periods['common_comparison'] = (common, last)
    evaluation = max(first, common, pd.Timestamp(cfg['diagnostics'].get('evaluation_start', '2022-01-01')))
    configured_end = cfg['diagnostics'].get('evaluation_end')
    evaluation_end = min(last, pd.Timestamp(configured_end)) if configured_end else last
    if 'common_comparison' in periods and evaluation <= evaluation_end:
        periods['evaluation'] = (evaluation, evaluation_end)
    return periods


def _assert_daily_grid(daily):
    """Never improve a candidate by dropping its difficult or fallback dates."""
    pivot = daily.pivot(index='trade_date', columns='portfolio', values='net_return')
    if pivot.isna().any().any():
        raise ValueError('Candidates have different calendars or missing returns; use every common funded-ledger session.')
    if not {'RF_ONLY', 'INDUSTRY_ONLY', 'FIXED_RF_50', *_DYNAMIC}.issubset(pivot.columns):
        raise ValueError('Required RF, industry, fixed-blend and dynamic candidate outputs are missing.')
    implied = daily.nav_start * (1 + daily.net_return)
    error = (daily.nav - implied).abs()
    tolerance = np.maximum(1e-6, daily.nav.abs() * 1e-10)
    if error.gt(tolerance).any():
        raise ValueError('Daily NAV and net returns fail accounting reconciliation.')
    return pd.DataFrame([{'check': 'common_candidate_calendar', 'passed': True, 'sessions': len(pivot)},
                         {'check': 'daily_nav_return_identity', 'passed': True, 'maximum_error_cny': error.max()}])


def _baseline_parity(daily, saved_daily, cfg, run_dir):
    saved = _canonical_daily(saved_daily)
    saved = saved.loc[saved.portfolio.eq('RF_BASE')]
    current = daily.loc[daily.portfolio.eq('RF_ONLY')]
    paired = current[['trade_date', 'net_return', 'nav']].merge(
        saved[['trade_date', 'net_return', 'nav']], on='trade_date', how='outer',
        suffixes=('_v21', '_v2'), indicator=True, validate='one_to_one')
    all_dates = bool(paired['_merge'].eq('both').all())
    return_error = (paired.net_return_v21 - paired.net_return_v2).abs()
    nav_error = (paired.nav_v21 - paired.nav_v2).abs()
    nav_relative_error = (paired.nav_v21 / paired.nav_v2 - 1).abs()
    gate = Path(run_dir) / 'baseline_parity.json'
    comparable = bool(json.loads(gate.read_text()).get('comparable_to_saved_V2', True)) if gate.is_file() else True
    passed = (bool(all_dates and return_error.le(cfg['hybrid']['baseline_return_tolerance']).all()
                   and nav_error.le(cfg['hybrid']['baseline_nav_tolerance_cny']).all()) if comparable else np.nan)
    summary = pd.DataFrame([{'check': 'RF_ONLY_matches_saved_RF_BASE', 'passed': passed,
                             'comparable_to_saved_V2': comparable,
                             'same_calendar': all_dates, 'paired_sessions': int(paired['_merge'].eq('both').sum()),
                             'maximum_return_error': return_error.max(),
                             'maximum_nav_error_cny': nav_error.max(),
                             'maximum_relative_nav_error': nav_relative_error.max(),
                             'qualification': ('Same stock model and execution policy; no forecast or index sleeve is active in RF_ONLY.' if comparable
                                               else 'Comparison intentionally unqualified because dates, costs, capital or execution settings differ from saved V2. Same RF signals; old NAV is not a parity reference.')}])
    return summary, paired.drop(columns='_merge')


def _paired_comparisons(daily, periods, calendar, cfg):
    dcfg = cfg['diagnostics']
    rng = np.random.default_rng(int(cfg['models']['random_state']))
    primary = [(name, 'FIXED_RF_50') for name in _DYNAMIC]
    secondary = [(name, control) for name in _DYNAMIC
                 for control in ('RF_ONLY', 'INDUSTRY_ONLY', 'FIXED_RF_25', 'FIXED_RF_75', 'RF_VOL_CASH')]
    rows, monthly_parts, difference_rows = [], [], []
    for label, (start, end) in periods.items():
        current = daily.loc[daily.trade_date.between(start, end)]
        monthly = _monthly_returns(current, calendar)
        monthly_parts.append(monthly.assign(period=label))
        pivot = monthly.loc[monthly.complete_month].pivot(index='month', columns='portfolio', values='net_return')
        for strategy, comparator in primary + secondary:
            if strategy not in pivot or comparator not in pivot:
                continue
            pair = pivot[[strategy, comparator]].dropna()
            values = (pair[strategy] - pair[comparator]).to_numpy(float)
            if not len(values):
                continue
            is_primary = (strategy, comparator) in primary
            confidence = 1 - (0.05 / len(primary) if is_primary else 0.05)
            consecutive = len(values) < 2 or bool(np.all(np.diff(pd.PeriodIndex(pair.index, freq='M').asi8) == 1))
            lower = upper = np.nan
            if consecutive and len(values) >= int(dcfg.get('minimum_evaluation_months', 24)) and int(dcfg.get('bootstrap_resamples', 2000)):
                samples = _bootstrap_mean(values, rng, int(dcfg.get('bootstrap_resamples', 2000)),
                                          min(len(values), int(dcfg.get('bootstrap_block_months', 6))))
                lower, upper = np.quantile(samples, [(1 - confidence) / 2, (1 + confidence) / 2])
            rows.append({'period': label, 'strategy': strategy, 'comparator': comparator,
                         'primary': is_primary, 'complete_months': len(values), 'consecutive_months': consecutive,
                         'mean_monthly_difference': values.mean(), 'positive_month_fraction': (values > 0).mean(),
                         'confidence_level': confidence, 'mean_difference_ci_lower': lower,
                         'mean_difference_ci_upper': upper,
                         'familywise_adjustment': 'Bonferroni over two primary dynamic-versus-50/50 tests' if is_primary else 'Secondary; unadjusted',
                         'qualification': 'Circular block interval for paired mean monthly return difference; not a CAGR interval or causal alpha. Overlapping evaluation periods are descriptive.'})
            difference_rows.extend({'period': label, 'strategy': strategy, 'comparator': comparator,
                                    'month': month, 'return_difference': value} for month, value in zip(pair.index, values))
    return pd.DataFrame(rows), pd.concat(monthly_parts, ignore_index=True), pd.DataFrame(difference_rows)


def _implementation(daily, periods, cfg):
    rows = []
    annual = int(cfg['diagnostics']['annualization'])
    for label, (start, end) in periods.items():
        for name, block in daily.loc[daily.trade_date.between(start, end)].groupby('portfolio', sort=True):
            net = performance_stats(block.net_return, annual)
            gross = performance_stats(block.gross_addback_return, annual)
            record = {'period': label, 'portfolio': name, 'net_cagr': net['cagr'],
                      'same_holdings_cost_addback_cagr': gross['cagr'],
                      'cost_addback_cagr_gap_pp': 100 * (gross['cagr'] - net['cagr']),
                      'costs_cash': _numeric(block, 'costs_cash', 0).sum(),
                      'annual_one_way_turnover': _numeric(block, 'turnover_one_way', 0).sum() * annual / len(block),
                      'mean_cash_weight': _numeric(block, 'cash_weight').mean(),
                      'mean_actual_rf_equity_weight': _numeric(block, 'actual_rf_equity_weight_at_close').mean(),
                      'mean_actual_index_equity_weight': _numeric(block, 'actual_index_equity_weight_at_close').mean(),
                      'mean_actual_rf_fraction_of_equity': _numeric(block, 'actual_rf_fraction_of_equity').mean(),
                      'mean_actual_open_rf_fraction_of_equity': _numeric(block, 'actual_rf_fraction_of_equity_at_open').mean(),
                      'mean_rf_stock_count': _numeric(block, 'rf_stock_count').mean(),
                      'mean_industry_index_count': _numeric(block, 'industry_index_count').mean(),
                      'mean_requested_rf_fraction': _numeric(block, 'applied_stock_fraction').mean(),
                      'mean_requested_exposure_multiplier': _numeric(block, 'risk_exposure_multiplier').mean(),
                      'rf_unavailable_sessions': int((~block.rf_available.fillna(False).astype(bool)).sum()) if 'rf_available' in block else np.nan,
                      'model_blocked_buy_demand_cny': _numeric(block, 'model_unavailability_buy_blocked_notional_cny', 0).sum(),
                      'unfilled_buy_demand_cny': _numeric(block, 'unfilled_buy_notional_cny', 0).sum(),
                      'unfilled_sell_demand_cny': _numeric(block, 'unfilled_sell_notional_cny', 0).sum(),
                      'mean_absolute_open_equity_tracking_gap': _numeric(block, 'execution_tracking_equity_gap_at_open').abs().mean(),
                      'interpretation': 'Stock/index weights use booked close holdings; requested mix is a signal, not a fill guarantee. Cost addback uses identical executed holdings. Repeated retry demand is not distinct lost investment.'}
            for column in ('commission_cny', 'tax_cny', 'transfer_cny', 'slippage_cny'):
                record[column] = _numeric(block, column, 0).sum()
            rows.append(record)
    return pd.DataFrame(rows)


def _sleeve_attribution(sleeve, daily, periods):
    required = {'trade_date', 'portfolio', 'sleeve', 'pnl_cny', 'return_contribution',
                'overnight_pnl', 'intraday_pnl', 'terminal_pnl', 'costs_cash', 'end_weight'}
    if not required.issubset(sleeve):
        raise ValueError(f'Sleeve attribution is incomplete: missing {sorted(required - set(sleeve))}')
    sleeve = sleeve.copy()
    sleeve['trade_date'] = pd.to_datetime(sleeve.trade_date).dt.normalize()
    if sleeve.duplicated(['trade_date', 'portfolio', 'sleeve']).any():
        raise ValueError('Duplicate sleeve daily attribution keys.')
    grouped = sleeve.groupby(['trade_date', 'portfolio'], as_index=False).agg(
        attributed_pnl_cny=('pnl_cny', 'sum'), attributed_return=('return_contribution', 'sum'))
    check = daily[['trade_date', 'portfolio', 'nav_start', 'nav', 'net_return']].merge(
        grouped, on=['trade_date', 'portfolio'], how='left', validate='one_to_one')
    check['pnl_error_cny'] = check.attributed_pnl_cny - (check.nav - check.nav_start)
    check['return_error'] = check.attributed_return - check.net_return
    check['passed'] = check.pnl_error_cny.abs().le(np.maximum(1e-5, check.nav.abs() * 1e-9)) & check.return_error.abs().le(1e-9)
    if not check.passed.all():
        raise ValueError('Actual RF, industry and cash sleeve PnL do not reconcile to funded daily NAV.')
    rows = []
    for label, (start, end) in periods.items():
        block = sleeve.loc[sleeve.trade_date.between(start, end)]
        for (name, component), group in block.groupby(['portfolio', 'sleeve'], sort=True):
            rows.append({'period': label, 'portfolio': name, 'sleeve': component,
                         'pnl_cny': group.pnl_cny.sum(),
                         'sum_daily_return_contribution': group.return_contribution.sum(),
                         'positive_day_contribution_sum': group.return_contribution.clip(lower=0).sum(),
                         'negative_day_contribution_sum': group.return_contribution.clip(upper=0).sum(),
                         'overnight_pnl_cny': group.overnight_pnl.sum(),
                         'intraday_pnl_cny': group.intraday_pnl.sum(),
                         'terminal_pnl_cny': group.terminal_pnl.sum(),
                         'costs_cash': group.costs_cash.sum(), 'mean_close_weight': group.end_weight.mean(),
                         'interpretation': 'Actual booked contribution. Summed daily return contributions are additive across sleeves and days, not compounded alpha or independent strategies.'})
    annual = sleeve.assign(year=sleeve.trade_date.dt.year).groupby(['portfolio', 'year', 'sleeve'], as_index=False).agg(
        pnl_cny=('pnl_cny', 'sum'), sum_daily_return_contribution=('return_contribution', 'sum'),
        costs_cash=('costs_cash', 'sum'), mean_close_weight=('end_weight', 'mean'))
    return pd.DataFrame(rows), annual, check


def _complete_sleeve_grid(sleeve, daily):
    """A genuinely unheld sleeve has zero booked PnL, not an omitted date."""
    sleeve = sleeve.copy()
    sleeve['trade_date'] = pd.to_datetime(sleeve.trade_date).dt.normalize()
    keys = ['trade_date', 'portfolio', 'sleeve']
    if sleeve.duplicated(keys).any() or not set(sleeve.sleeve).issubset({'RF', 'INDEX', 'CASH'}):
        raise ValueError('Unexpected or duplicate actual sleeve labels.')
    base = daily[['trade_date', 'portfolio']].merge(pd.DataFrame({'sleeve': ['RF', 'INDEX', 'CASH']}), how='cross')
    filled = base.merge(sleeve, on=keys, how='outer', indicator=True, validate='one_to_one')
    if filled['_merge'].eq('right_only').any():
        raise ValueError('Sleeve ledger contains a portfolio/date outside the funded daily grid.')
    missing = filled['_merge'].eq('left_only')
    for name in ('pnl_cny', 'net_pnl', 'return_contribution', 'overnight_pnl', 'intraday_pnl',
                 'terminal_pnl', 'costs_cash', 'end_weight', 'end_value', 'opening_weight', 'instrument_count'):
        if name in filled:
            filled.loc[missing, name] = 0.0
    return filled.drop(columns='_merge').sort_values(keys).reset_index(drop=True)


def _event_returns(daily):
    rows = []
    for event, start, end in _EVENTS:
        # The interval starts at the preceding observed close, so exclude start-day returns.
        for name, block in daily.loc[daily.trade_date.gt(pd.Timestamp(start)) & daily.trade_date.le(pd.Timestamp(end))].groupby('portfolio', sort=True):
            if block.empty:
                continue
            rows.append({'event': event, 'portfolio': name, 'requested_start_close': start,
                         'requested_end_close': end, 'first_return_date': block.trade_date.min(),
                         'last_return_date': block.trade_date.max(), 'sessions': len(block),
                         'net_return': float((1 + block.net_return).prod() - 1),
                         'mean_cash_weight': _numeric(block, 'cash_weight').mean(),
                         'mean_rf_fraction_of_equity': _numeric(block, 'actual_rf_fraction_of_equity').mean(),
                         'qualification': 'Predeclared retrospective episodes; selected dates are not independent out-of-sample evidence.'})
    return pd.DataFrame(rows)


def _beta_implementation(beta, allocations, daily, periods):
    rows = []
    for label, (start, end) in periods.items():
        current = beta.loc[pd.to_datetime(beta.execution_date).between(start, end)]
        if current.empty:
            continue
        record = {'period': label, 'observations': len(current)}
        for column in current.columns:
            if pd.api.types.is_bool_dtype(current[column]):
                record[f'{column}_fraction'] = current[column].fillna(False).mean()
            elif column.endswith('_status') or column in ('status', 'estimate_status'):
                for status, count in current[column].fillna('missing').value_counts().items():
                    rows.append({'period': label, 'record_type': 'status_frequency', 'field': column,
                                 'status': str(status), 'observations': int(count), 'fraction': count / len(current)})
            elif pd.api.types.is_numeric_dtype(current[column]) and not column.endswith('_date'):
                record[f'{column}_mean'] = pd.to_numeric(current[column], errors='coerce').mean()
                record[f'{column}_median'] = pd.to_numeric(current[column], errors='coerce').median()
        rows.append(dict(record, record_type='estimation_summary'))
    merged = daily.copy()
    fields = [name for name in ('stock_fraction', 'target_beta', 'estimated_beta', 'estimated_portfolio_beta',
                               'requested_beta', 'beta_target', 'projected_beta', 'exposure_multiplier', 'allocation_status',
                               'beta_target_feasible', 'beta_allocation_reason', 'beta_gap_weak') if name in allocations]
    if fields:
        decisions = allocations[['portfolio', 'execution_date', *fields]].rename(columns={'execution_date': 'trade_date'})
        decisions['trade_date'] = pd.to_datetime(decisions.trade_date).dt.normalize()
        merged = merged.merge(decisions, on=['portfolio', 'trade_date'], how='left', validate='one_to_one', suffixes=('', '_decision'))
    merged['rf_fraction_tracking_gap'] = _numeric(merged, 'actual_rf_fraction_of_equity') - _numeric(merged, 'applied_stock_fraction')
    merged['rf_fraction_tracking_gap_at_open'] = _numeric(merged, 'actual_rf_fraction_of_equity_at_open') - _numeric(merged, 'applied_stock_fraction')
    # The close mix drifts after opening orders; this difference is descriptive rather than a pure fill error.
    tracking = []
    for label, (start, end) in periods.items():
        for name, block in merged.loc[merged.trade_date.between(start, end)].groupby('portfolio', sort=True):
            tracking.append({'period': label, 'portfolio': name,
                             'mean_rf_fraction_tracking_gap': block.rf_fraction_tracking_gap.mean(),
                             'mean_absolute_rf_fraction_tracking_gap': block.rf_fraction_tracking_gap.abs().mean(),
                             'mean_absolute_open_rf_fraction_tracking_gap': block.rf_fraction_tracking_gap_at_open.abs().mean(),
                             'interpretation': 'Actual post-order open and close stock fractions minus requested close-signal fraction; includes execution, opening gaps, cash, drift and failed-RF policy.'})
    return pd.DataFrame(rows), pd.DataFrame(tracking), merged


def _realized_beta(daily, benchmark, cfg):
    """Observed rolling net-return beta; never used by the allocation engine."""
    if benchmark.empty:
        return pd.DataFrame()
    if not {'trade_date', 'benchmark_return'}.issubset(benchmark):
        raise ValueError('Benchmark audit requires trade_date and benchmark_return columns.')
    market = benchmark[['trade_date', 'benchmark_return']].copy()
    market['trade_date'] = pd.to_datetime(market.trade_date).dt.normalize()
    if market.trade_date.duplicated().any():
        raise ValueError('Duplicate dates in the beta benchmark.')
    window = int(cfg['hybrid'].get('realized_beta_window', cfg['beta'].get('lookback_sessions', 126)))
    minimum = min(window, max(2, int(cfg['hybrid'].get('realized_beta_minimum', 63))))
    rows = []
    for name, block in daily.groupby('portfolio', sort=True):
        current = block[['trade_date', 'net_return']].merge(market, on='trade_date', how='left', validate='one_to_one')
        covariance = current.net_return.rolling(window, min_periods=minimum).cov(current.benchmark_return)
        variance = current.benchmark_return.rolling(window, min_periods=minimum).var()
        current['realized_rolling_beta'] = covariance / variance.where(variance.gt(1e-12))
        current['portfolio'] = name
        current['measurement'] = 'Trailing net close-to-close portfolio beta against the common benchmark; differs from ex-ante current-basket scenarios and intended weights.'
        rows.append(current)
    return pd.concat(rows, ignore_index=True)


def _allocation_summary(allocations, periods):
    rows = []
    for label, (start, end) in periods.items():
        current = allocations.loc[pd.to_datetime(allocations.execution_date).between(start, end)]
        for name, block in current.groupby('portfolio', sort=True):
            row = {'period': label, 'portfolio': name, 'sessions': len(block),
                   'mean_requested_rf_fraction': _numeric(block, 'rf_fraction').mean(),
                   'mean_requested_equity_multiplier': _numeric(block, 'exposure_multiplier').mean(),
                   'mean_target_beta': _numeric(block, 'beta_target').mean(),
                   'mean_projected_beta': _numeric(block, 'projected_beta').mean(),
                   'mean_absolute_projected_target_beta_gap': _numeric(block, 'beta_target_gap').abs().mean(),
                   'estimate_carried_fraction': _numeric(block, 'beta_estimate_carry_sessions', 0).gt(0).mean()}
            if 'beta_target_feasible' in block:
                row['raw_target_feasible_fraction'] = block.beta_target_feasible.astype('boolean').mean()
            if 'beta_allocation_reason' in block:
                for reason, count in block.beta_allocation_reason.fillna('missing').value_counts().items():
                    rows.append({'period': label, 'portfolio': name, 'record_type': 'allocation_reason',
                                 'reason': str(reason), 'sessions': int(count), 'fraction': count / len(block)})
            rows.append(dict(row, record_type='allocation_summary'))
    return pd.DataFrame(rows)


def _beta_target_tracking(realized, allocations, periods):
    if realized.empty:
        return pd.DataFrame(), pd.DataFrame()
    desired = allocations[['portfolio', 'execution_date', 'beta_target', 'projected_beta']].rename(columns={'execution_date': 'trade_date'})
    desired['trade_date'] = pd.to_datetime(desired.trade_date).dt.normalize()
    detail = realized.merge(desired, on=['portfolio', 'trade_date'], how='left', validate='one_to_one')
    detail['observed_beta_minus_requested'] = detail.realized_rolling_beta - detail.beta_target
    detail['observed_beta_minus_projected'] = detail.realized_rolling_beta - detail.projected_beta
    rows = []
    for label, (start, end) in periods.items():
        for name, block in detail.loc[detail.trade_date.between(start, end)].groupby('portfolio', sort=True):
            finite = block.loc[np.isfinite(block.realized_rolling_beta) & np.isfinite(block.beta_target)]
            rows.append({'period': label, 'portfolio': name, 'paired_observations': len(finite),
                         'mean_realized_rolling_beta': finite.realized_rolling_beta.mean(),
                         'mean_requested_beta': finite.beta_target.mean(),
                         'mean_projected_beta': finite.projected_beta.mean(),
                         'mean_observed_minus_requested': finite.observed_beta_minus_requested.mean(),
                         'rms_observed_minus_requested': np.sqrt(finite.observed_beta_minus_requested.pow(2).mean()),
                         'qualification': 'Observed beta summarizes a changing trailing executed portfolio; target/projected beta concerns current intended weights. Diagnostic differences are not pure forecast errors.'})
    return pd.DataFrame(rows), detail


def _active_returns(daily, benchmark, periods, cfg):
    pivot = daily.pivot(index='trade_date', columns='portfolio', values='net_return')
    detail = pivot[['RF_ONLY', 'INDUSTRY_ONLY']].rename(columns={'RF_ONLY': 'rf_net_return', 'INDUSTRY_ONLY': 'industry_net_return'})
    detail['active_net_return_difference'] = detail.rf_net_return - detail.industry_net_return
    detail = detail.reset_index()
    if not benchmark.empty:
        detail = detail.merge(benchmark, on='trade_date', how='left', validate='one_to_one')
    annual = int(cfg['diagnostics']['annualization'])
    summaries = []
    for label, (start, end) in periods.items():
        period = detail.loc[detail.trade_date.between(start, end)]
        phases = {'all_days': np.ones(len(period), dtype=bool),
                  'industry_positive_days': period.industry_net_return.gt(0),
                  'industry_negative_days': period.industry_net_return.lt(0)}
        for phase, mask in phases.items():
            block = period.loc[mask]
            active = block.active_net_return_difference
            deviation = active.std(ddof=1) * np.sqrt(annual)
            row = {'period': label, 'phase': phase, 'sessions': len(block),
                   'sum_daily_active_difference': active.sum(), 'mean_active_difference': active.mean(),
                   'annualized_mean_active_difference': active.mean() * annual,
                   'active_tracking_error_annual': deviation,
                   'active_information_ratio': active.mean() * annual / deviation if deviation > 0 else np.nan,
                   'rf_industry_return_correlation': block.rf_net_return.corr(block.industry_net_return),
                   'positive_active_day_fraction': active.gt(0).mean(),
                   'qualification': 'Matched funded net-return difference includes stock selection, factor exposures, execution, cash, costs and mixed return definitions. Positive/negative phases are selected after outcomes; not trading rules or causal alpha.'}
            if 'benchmark_return' in block and phase == 'all_days':
                complete = block[['rf_net_return', 'industry_net_return', 'benchmark_return']].dropna()
                market = complete.benchmark_return.to_numpy(float)
                if len(complete) >= 20 and np.var(market) > 1e-12:
                    design = np.column_stack([np.ones(len(market)), market])
                    for leg, column in [('rf', 'rf_net_return'), ('industry', 'industry_net_return')]:
                        coefficients = np.linalg.lstsq(design, complete[column].to_numpy(float), rcond=None)[0]
                        residual = complete[column].to_numpy(float) - design @ coefficients
                        row[f'{leg}_observed_beta'] = coefficients[1]
                        row[f'{leg}_annualized_regression_intercept'] = coefficients[0] * annual
                        row[f'{leg}_residual_vol_annual'] = np.std(residual, ddof=1) * np.sqrt(annual)
                    row['regression_observations'] = len(complete)
            summaries.append(row)
    return detail, pd.DataFrame(summaries)


def _markdown(frame, columns, percentages=()):
    selected = [column for column in columns if column in frame]
    if frame.empty or not selected:
        return 'No observations for this table.'
    x = frame[selected].copy()
    for name in x:
        if name in percentages:
            x[name] = x[name].map(lambda value: f'{value:.2%}' if pd.notna(value) else '')
        elif pd.api.types.is_float_dtype(x[name]):
            x[name] = x[name].map(lambda value: f'{value:.4f}' if pd.notna(value) else '')
    header = '| ' + ' | '.join(selected) + ' |'
    rule = '| ' + ' | '.join(['---'] * len(selected)) + ' |'
    return '\n'.join([header, rule, *['| ' + ' | '.join(str(value).replace('|', '/') for value in row) + ' |' for row in x.itertuples(index=False, name=None)]])


def _numerical_findings(performance, comparisons, period):
    current = performance.loc[performance.period.eq(period)].set_index('portfolio')
    lines = []
    if 'FIXED_RF_50' not in current.index:
        return lines
    control = current.loc['FIXED_RF_50']
    for name in _DYNAMIC:
        if name not in current.index:
            continue
        row = current.loc[name]
        cagr_gap = 100 * (row.cagr - control.cagr)
        drawdown_improvement = 100 * (abs(control.max_drawdown) - abs(row.max_drawdown))
        underwater_gap = row.maximum_underwater_sessions - control.maximum_underwater_sessions
        lines.append(f'{name} versus FIXED_RF_50: CAGR difference {cagr_gap:+.2f} percentage points; '
                     f'MDD-magnitude reduction {drawdown_improvement:+.2f} percentage points; '
                     f'longest-underwater difference {underwater_gap:+.0f} sessions. '
                     'A positive MDD reduction means a shallower drawdown; a negative underwater difference means a shorter observed duration.')
        paired = (comparisons.loc[comparisons.period.eq(period) & comparisons.strategy.eq(name)
                                  & comparisons.comparator.eq('FIXED_RF_50')]
                  if not comparisons.empty else comparisons)
        if len(paired):
            estimate = paired.iloc[0]
            if np.isfinite(estimate.mean_difference_ci_lower) and np.isfinite(estimate.mean_difference_ci_upper):
                contains_zero = estimate.mean_difference_ci_lower <= 0 <= estimate.mean_difference_ci_upper
                lines.append(f'{name}: the adjusted paired mean-monthly-return interval '
                             f'{"includes" if contains_zero else "excludes"} zero. '
                             'This interval addresses average return differences, not drawdown improvement or a guaranteed future advantage.')
    return lines


def _charts(daily, realized, sleeve, folder, common_start):
    import matplotlib.pyplot as plt

    paths = []
    view = daily.loc[daily.trade_date.ge(common_start)]
    figure, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    for name, block in view.groupby('portfolio', sort=True):
        wealth = (1 + block.net_return).cumprod()
        drawdown = wealth / np.maximum.accumulate(np.r_[1.0, wealth])[1:] - 1
        axes[0].plot(block.trade_date, wealth, label=name, linewidth=1.3)
        axes[1].plot(block.trade_date, drawdown * 100, linewidth=1.1)
    axes[0].set(yscale='log', ylabel='Net wealth; log scale', title='Stock–industry allocation: common-period funded results')
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].set(ylabel='Drawdown (%)', xlabel='Date')
    for axis in axes:
        axis.grid(alpha=.2)
    figure.tight_layout()
    path = folder / 'wealth_drawdown.png'
    figure.savefig(path, dpi=150)
    plt.close(figure)
    paths.append(str(path))
    figure, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for name in _DYNAMIC:
        block = view.loc[view.portfolio.eq(name)]
        axes[0].plot(block.trade_date, _numeric(block, 'applied_stock_fraction'), label=f'{name} requested RF mix', linewidth=1)
        axes[0].plot(block.trade_date, _numeric(block, 'actual_rf_fraction_of_equity'), label=f'{name} actual RF mix', linewidth=.8, alpha=.65)
        axes[1].plot(block.trade_date, _numeric(block, 'cash_weight'), label=f'{name} actual cash')
    axes[0].set(ylabel='RF fraction of equity', title='Requested allocation and achieved funded exposure')
    axes[1].set(ylabel='Cash weight', xlabel='Date')
    for axis in axes:
        axis.legend(fontsize=8)
        axis.grid(alpha=.2)
    figure.tight_layout()
    path = folder / 'allocation_cash.png'
    figure.savefig(path, dpi=150)
    plt.close(figure)
    paths.append(str(path))
    if not realized.empty:
        figure, axis = plt.subplots(figsize=(13, 5))
        for name, block in realized.loc[realized.trade_date.ge(common_start)].groupby('portfolio', sort=True):
            if name in (*_DYNAMIC, 'RF_ONLY', 'INDUSTRY_ONLY', 'FIXED_RF_50'):
                axis.plot(block.trade_date, block.realized_rolling_beta, label=name, linewidth=1)
        axis.set(title='Observed trailing net-return beta; diagnostic measurement', ylabel='Rolling beta', xlabel='Date')
        axis.legend(ncol=3, fontsize=8)
        axis.grid(alpha=.2)
        figure.tight_layout()
        path = folder / 'realized_beta.png'
        figure.savefig(path, dpi=150)
        plt.close(figure)
        paths.append(str(path))
    if not sleeve.empty:
        figure, axis = plt.subplots(figsize=(13, 5))
        current = sleeve.loc[sleeve.trade_date.ge(common_start) & sleeve.portfolio.isin(_DYNAMIC)].copy()
        for (name, component), block in current.groupby(['portfolio', 'sleeve'], sort=True):
            axis.plot(block.trade_date, block.return_contribution.cumsum(), label=f'{name}: {component}', linewidth=1)
        axis.set(title='Cumulative sum of actual daily sleeve contributions; not compounded alpha', ylabel='Summed return contribution', xlabel='Date')
        axis.legend(ncol=3, fontsize=8)
        axis.grid(alpha=.2)
        figure.tight_layout()
        path = folder / 'sleeve_contributions.png'
        figure.savefig(path, dpi=150)
        plt.close(figure)
        paths.append(str(path))
    return paths


def analyze_results(data, reference, beta_result, allocation_result, portfolios, saved_daily, cfg, run_dir):
    """Write complete evaluation tables without fitting, selecting or rerunning any strategy."""
    folder = Path(run_dir) / 'analysis'
    folder.mkdir(parents=True, exist_ok=True)
    daily = _canonical_daily(portfolios['daily'])
    if 'nav_start' not in daily:
        raise ValueError('Funded daily ledger must include nav_start.')
    calendar = pd.DatetimeIndex(data['calendar'])
    checks = _assert_daily_grid(daily)
    parity, parity_detail = _baseline_parity(daily, saved_daily, cfg, run_dir)
    parity.to_csv(folder / 'baseline_parity.csv', index=False)
    if parity.passed.eq(False).any():
        parity_detail.to_parquet(folder / 'baseline_parity_daily.parquet', index=False)
        raise ValueError(f'RF_ONLY does not reproduce saved RF_BASE. Inspect {folder / "baseline_parity.csv"} before interpreting new allocations.')
    beta = _frame(beta_result, 'daily')
    allocations = _frame(allocation_result, 'daily')
    if beta.empty or allocations.empty or 'execution_date' not in beta:
        raise ValueError('Daily beta estimates and allocation audit are required for interpretation.')
    periods = _periods(daily, cfg, allocations)
    performance, annual, episodes = _performance(daily, periods, calendar, cfg)
    comparisons, monthly, differences = _paired_comparisons(daily, periods, calendar, cfg)
    sleeve = _complete_sleeve_grid(portfolios['sleeve_daily'], daily)
    attribution, annual_attribution, sleeve_checks = _sleeve_attribution(sleeve, daily, periods)
    beta_summary, mix_tracking, allocation_daily = _beta_implementation(beta, allocations, daily, periods)
    benchmark_series = beta_result.get('benchmark_returns')
    if isinstance(benchmark_series, pd.Series):
        benchmark = benchmark_series.rename('benchmark_return').rename_axis('trade_date').reset_index()
        benchmark['trade_date'] = pd.to_datetime(benchmark.trade_date).dt.normalize()
    else:
        benchmark = _frame(beta_result, 'benchmark')
    realized = _realized_beta(daily, benchmark, cfg)
    beta_target_summary, beta_target_daily = _beta_target_tracking(realized, allocations, periods)
    active_detail, active_summary = _active_returns(daily, benchmark, periods, cfg)
    implementation = _implementation(daily, periods, cfg)
    tables = {'performance_summary': performance, 'annual_performance': annual,
              'drawdown_episodes': episodes, 'paired_comparisons': comparisons,
              'monthly_returns': monthly, 'monthly_paired_differences': differences,
              'implementation_summary': implementation, 'sleeve_attribution': attribution,
              'annual_sleeve_attribution': annual_attribution, 'sleeve_reconciliation': sleeve_checks,
              'baseline_parity': parity, 'baseline_parity_daily': parity_detail,
              'accounting_checks': checks, 'event_returns': _event_returns(daily),
              'beta_estimation_summary': beta_summary, 'stock_mix_tracking': mix_tracking,
              'allocation_daily_audit': allocation_daily, 'allocation_summary': _allocation_summary(allocations, periods),
              'realized_rolling_beta': realized, 'beta_target_tracking': beta_target_summary,
              'beta_target_daily': beta_target_daily, 'matched_active_returns': active_detail,
              'matched_active_return_summary': active_summary}
    for key in ('history_audit', 'fit_audit', 'coverage_audit', 'active_returns', 'active_return_summary', 'specification_audit'):
        frame = _frame(beta_result, key)
        if not frame.empty:
            tables[f'beta_{key}'] = frame
    for key in ('audit', 'summary', 'candidate_specs'):
        frame = _frame(allocation_result, key)
        if not frame.empty:
            tables[f'allocation_{key}'] = frame
    paths = {}
    large = {'allocation_daily_audit', 'sleeve_reconciliation', 'baseline_parity_daily', 'realized_rolling_beta',
             'beta_target_daily', 'matched_active_returns'}
    for name, frame in tables.items():
        path = folder / f'{name}.{"parquet" if name in large else "csv"}'
        if name in large:
            frame.to_parquet(path, index=False)
        else:
            frame.to_csv(path, index=False)
        paths[name] = str(path)
    headline = 'common_comparison' if 'common_comparison' in periods else 'full_history'
    headline_start = periods[headline][0]
    charts = _charts(daily, realized, sleeve, folder, headline_start) if cfg['diagnostics'].get('make_charts', True) else []
    perf_view = performance.loc[performance.period.eq(headline)]
    primary = comparisons.loc[comparisons.period.eq(headline) & comparisons.primary] if not comparisons.empty else comparisons
    benchmark_label = ', '.join(sorted(beta.beta_benchmark.dropna().astype(str).unique())) if 'beta_benchmark' in beta else 'See data_specification.json'
    return_basis = cfg['hybrid'].get('source_return_basis', 'HFQ adjusted stock prices versus supplied industry price indices')
    lines = [
        '# RF–industry dynamic allocation: V2.1 results',
        f'Headline period: {headline_start.date()} to {periods[headline][1].date()}. '
        'Every candidate uses the same dates. Missing estimates, carried signals, fallback decisions and RF-unavailable sessions remain in performance.',
        f'Common beta benchmark: {benchmark_label}. Target mode: {cfg["allocation"]["target_mode"]}; '
        f'configured constant target: {cfg["allocation"]["target_beta"]:g}. Return basis: {return_basis}. '
        'When the benchmark is the equal-weight industry proxy, beta is exposure to that proxy and must not be described as beta to a broad capitalization-weighted market index.',
        '## Main comparison',
        _markdown(perf_view, ['portfolio', 'cagr', 'volatility', 'max_drawdown', 'maximum_underwater_sessions', 'unrecovered_episodes'],
                  ['cagr', 'volatility', 'max_drawdown']),
        *_numerical_findings(performance, comparisons, headline),
        ('RF_ONLY reproduces the saved V2 RF_BASE on every session within strict numerical tolerance. '
         if parity.comparable_to_saved_V2.all() else
         'RF_ONLY versus saved V2 RF_BASE parity is not applicable because the edited date, cost, capital or execution assumptions differ; inspect baseline_parity.csv. ') +
        'The fixed blends are predeclared controls. Primary comparisons ask whether dynamic allocation improves on FIXED_RF_50 after all modeled costs.',
        '## Paired primary comparisons',
        _markdown(primary, ['strategy', 'comparator', 'complete_months', 'mean_monthly_difference',
                            'mean_difference_ci_lower', 'mean_difference_ci_upper', 'confidence_level'],
                  ['mean_monthly_difference', 'mean_difference_ci_lower', 'mean_difference_ci_upper', 'confidence_level']),
        'The two primary tests use Bonferroni-adjusted 97.5% circular block-bootstrap intervals. Secondary comparisons use unadjusted 95% intervals. '
        'Intervals describe paired mean monthly returns and do not establish causality. Period slices reuse historical data and are not fresh holdouts.',
        '## Actual sleeve contributions',
        _markdown(attribution.loc[attribution.period.eq(headline)], ['portfolio', 'sleeve', 'sum_daily_return_contribution', 'costs_cash', 'mean_close_weight'],
                  ['sum_daily_return_contribution', 'mean_close_weight']),
        'RF, industry and cash PnL reconcile to daily funded NAV. Overnight gaps, intraday marks, terminal events and costs are booked in the sleeves. '
        'Nominal CNY PnL depends on changing capital; sums of daily return contributions are not compounded alpha. '
        'The industry return and RF-minus-industry return are useful descriptive mechanisms, not an assumption that selection alpha is risk free.',
        _markdown(active_summary.loc[active_summary.period.eq(headline)], ['phase', 'sessions', 'mean_active_difference',
                  'active_tracking_error_annual', 'active_information_ratio', 'rf_industry_return_correlation'],
                  ['mean_active_difference', 'active_tracking_error_annual']),
        '## Costs, cash and execution',
        _markdown(implementation.loc[implementation.period.eq(headline)], ['portfolio', 'cost_addback_cagr_gap_pp', 'annual_one_way_turnover',
                  'mean_cash_weight', 'mean_actual_rf_fraction_of_equity', 'mean_absolute_open_equity_tracking_gap', 'rf_unavailable_sessions'],
                  ['mean_cash_weight', 'mean_actual_rf_fraction_of_equity', 'mean_absolute_open_equity_tracking_gap']),
        'The same failed-RF buy gate and monthly nominal-reset policy apply to every arm, including INDUSTRY_ONLY. '
        'That is a matched execution control rather than an unconditional passive-index investment. '
        'The sleeve substitution changes securities while preserving intended industry budgets; filled industry exposures can differ because of stock limits, suspensions, fees and cash.',
        '## How to judge the beta rule',
        'Read beta_estimation_summary, allocation_daily_audit and stock_mix_tracking before crediting the forecast. '
        'A fully invested blend can reach only betas inside its estimated RF–industry beta interval. '
        'A weak beta difference makes the inverse-weight formula unstable; the audit retains uncertainty, carry and fallback decisions. '
        'DYNAMIC_BETA_CASH may retain additional cash when the target is below the lower estimated beta, but the two equity sleeves alone cannot meet such a target. '
        'Actual orders, gaps and model error can make achieved beta differ from the requested target.',
        'Observed rolling net-return beta is a separate trailing diagnostic against the same benchmark. '
        'It measures a changing, executed close-to-close portfolio, while ex-ante estimates use causal current-basket close-to-close scenarios and intended weights. '
        'Their difference is not a pure forecasting error or proof of target compliance.',
        'All recovered and unrecovered drawdowns appear in drawdown_episodes. Use both depth and underwater duration; a shallower loss need not recover sooner. '
        'The event table includes the 2015 crash and subsequent trough, the 2018 decline, and the 2024 crash/rebound/renewed decline. These are descriptive stress episodes.',
        '## Research limitations',
        'The industry sleeve is a synthetic exposure to downloaded price indices, with modeled costs; it is not an investable ETF backtest. '
        f'This run uses {return_basis}. Supplied price-index series can exclude dividends; differences can therefore contain return-definition effects. '
        'An investable extension needs suitable instruments, dividend-consistent data, tracking error and instrument-specific execution. '
        'The RF model, financial vintages, source availability, adjusted-unit accounting and historical tradability limitations are inherited from V2. '
        'No RF refit, feature recalculation or CI/industry-selection gate is introduced by this comparison.',
    ]
    report = folder / 'readout.md'
    if 'common_comparison' not in periods:
        lines.append('**No date exists on which every required estimate/control had reached its initial ready state. Full-history fallback results cannot establish the value of beta targeting.**')
    report.write_text('\n\n'.join(lines) + '\n', encoding='utf-8')
    paths['readout'] = str(report)
    atomic_json(folder / 'analysis_manifest.json', {'periods': periods, 'tables': paths, 'charts': charts,
                'baseline_parity_pass': bool(parity.passed.all()) if parity.comparable_to_saved_V2.all() else None,
                'sleeve_reconciliation_pass': bool(sleeve_checks.passed.all()),
                'performance_calendar_policy': 'Every candidate and all later fallback/unavailable sessions retained',
                'primary_family': [f'{name} versus FIXED_RF_50' for name in _DYNAMIC],
                'industry_sleeve': 'Synthetic price-index research exposure; not an ETF backtest'})
    return {'tables': tables, 'charts': charts, 'report': str(report), 'paths': paths}
