"""Read-only evaluation of completed V2.2 RF/index/cash funded ledgers.

No model fitting, parameter selection, market loading or backtesting occurs on
import. Historical evaluation is retrospective research, with synthetic index
units and the stock engine's shared failed-RF buy gate explicitly qualified.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.cache import atomic_json
from portfolio_execution.equity_simulator.core.diagnostics import _canonical_daily, _monthly_returns, performance_stats
from portfolio_execution.equity_simulator.diagnostics import _bootstrap_mean, _performance
from risk_control.beta_overlay.analysis import _complete_sleeve_grid, _sleeve_attribution

from .signals import empirical_expected_shortfall


_EVENTS = (
    ('2015_initial_crash', '2015-06-12', '2015-09-15'),
    ('2015_peak_to_2018_trough', '2015-06-12', '2018-10-18'),
    ('2018_calendar', '2017-12-31', '2018-12-31'),
    ('2020_initial_decline', '2020-01-22', '2020-03-23'),
    ('2024_initial_decline', '2023-11-23', '2024-02-07'),
    ('2024_rebound', '2024-02-07', '2024-05-20'),
    ('2024_renewed_decline', '2024-05-20', '2024-09-18'),
)


def _numeric(frame, name, default=np.nan):
    if name in frame:
        return pd.to_numeric(frame[name], errors='coerce')
    return pd.Series(default, index=frame.index, dtype=float)


def _validate_daily(daily, allocations, calendar):
    required = {'nav_start', 'gross_addback_return', 'cash_weight'}
    if required.difference(daily):
        raise ValueError(f'Funded daily ledger lacks {sorted(required.difference(daily))}')
    if not np.isfinite(daily.nav_start).all() or daily.nav_start.le(0).any():
        raise ValueError('Funded opening NAV must be finite and positive')
    if not np.isfinite(daily.gross_addback_return).all():
        raise ValueError('Same-holdings cost-addback returns must be finite')
    names = set(allocations.portfolio)
    if 'RF_ONLY' not in names or set(daily.portfolio) != names:
        raise ValueError('Every configured allocation arm, including RF_ONLY, requires funded daily results')
    pivot = daily.pivot(index='trade_date', columns='portfolio', values='net_return')
    expected = calendar[(calendar >= pivot.index.min()) & (calendar <= pivot.index.max())]
    if pivot.isna().any().any() or not pivot.index.equals(expected):
        raise ValueError('Candidate calendars differ, omit stock sessions, or contain missing returns; no fallback dates may be dropped')
    error = (daily.nav - daily.nav_start * (1 + daily.net_return)).abs()
    if error.gt(np.maximum(1e-6, daily.nav.abs() * 1e-10)).any():
        raise ValueError('Daily NAV/net-return accounting reconciliation failed')
    previous_nav = daily.sort_values(['portfolio', 'trade_date']).groupby('portfolio', sort=False).nav.shift()
    continuity_error = (daily.nav_start - previous_nav).abs().dropna()
    if continuity_error.gt(np.maximum(1e-6, daily.loc[continuity_error.index, 'nav_start'].abs() * 1e-10)).any():
        raise ValueError('Funded NAV continuity failed between consecutive sessions')
    return pd.DataFrame([
        {'check': 'all_candidate_full_session_grid', 'passed': True, 'sessions': len(pivot)},
        {'check': 'daily_nav_return_identity', 'passed': True, 'maximum_error_cny': float(error.max())},
        {'check': 'funded_NAV_continuity', 'passed': True,
         'maximum_error_cny': float(continuity_error.max()) if len(continuity_error) else 0.},
    ])


def _periods(daily, allocations, cfg):
    first, last = daily.trade_date.min(), daily.trade_date.max()
    periods = {'full_history': (first, last)}
    forecast_ready = allocations.forecast_ready.fillna(False).astype(bool)
    managed = allocations.risk_managed.fillna(False).astype(bool)
    budget_ready = allocations.budget_available.fillna(False).astype(bool)
    ready = allocations.loc[forecast_ready & (~managed | budget_ready)]
    boundaries = ready.groupby('portfolio').execution_date.min()
    raw_boundaries = allocations.loc[forecast_ready].groupby('portfolio').execution_date.min()
    records = []
    for name in sorted(daily.portfolio.unique()):
        records.append({'portfolio': name,
                        'first_forecast_ready_execution': raw_boundaries.get(name, pd.NaT),
                        'first_usable_allocation_execution': boundaries.get(name, pd.NaT)})
    audit = pd.DataFrame(records)
    if audit.first_usable_allocation_execution.isna().any():
        return periods, audit
    start = max(first, pd.Timestamp('2015-01-01'), audit.first_usable_allocation_execution.max())
    settings = cfg.get('v22', {})
    if settings.get('budget_mode', 'training_quantile') == 'training_quantile':
        start = max(start, pd.Timestamp(settings.get('calibration_end', '2014-12-31')) + pd.Timedelta(days=1))
    if start <= last:
        periods['post_calibration'] = (start, last)
    return periods, audit


def _fractional_realized_es(performance, annual, daily, periods, probability):
    """Make reported realized ES use the same empirical definition as signals."""
    for frame in (performance, annual):
        for index, row in frame.iterrows():
            start, end = periods[row['period']]
            mask = daily.portfolio.eq(row['portfolio']) & daily.trade_date.between(start, end)
            if 'year' in row:
                mask &= daily.trade_date.dt.year.eq(int(row['year']))
            values = daily.loc[mask, 'net_return'].to_numpy(float)
            frame.loc[index, 'empirical_expected_shortfall_loss'] = empirical_expected_shortfall(values, probability)


def _comparison_pairs(cfg, names):
    settings = cfg.get('v22', {})
    primary_fraction = float(settings.get('primary_alternative_fraction', .25))
    label = f'{primary_fraction * 100:g}'.replace('.', 'p')
    primary = settings.get('primary_portfolio', 'MOM_ES_A' + label)
    controls = ['FIXED_A' + label, 'MOM_A' + label, 'RF_ES_CASH']
    required = {primary, *controls}
    if required.difference(names):
        raise ValueError(f'Predeclared primary comparisons require {sorted(required.difference(names))}')
    pairs = [(primary, control, True) for control in controls]
    pairs += [(primary, 'RF_ONLY', False), ('RF_ES_CASH', 'RF_ONLY', False)]
    for name in sorted(names):
        if not name.startswith('MOM_ES_A') or name == primary:
            continue
        fraction = name.removeprefix('MOM_ES_A')
        pairs.extend((name, control, False)
                     for control in ['FIXED_A' + fraction, 'MOM_A' + fraction, 'RF_ES_CASH', 'RF_ONLY']
                     if control in names)
    return primary, pairs


def _comparisons(daily, periods, calendar, cfg):
    settings = cfg.get('diagnostics', {})
    samples = int(settings.get('bootstrap_resamples', 2000))
    block = int(settings.get('bootstrap_block_months', 6))
    minimum = int(settings.get('minimum_evaluation_months', 24))
    if samples < 0 or block < 1 or minimum < 1:
        raise ValueError('Bootstrap counts and minimum evaluation months are invalid')
    _, pairs = _comparison_pairs(cfg, set(daily.portfolio))
    rng = np.random.default_rng(int(cfg.get('models', {}).get('random_state', 42)))
    rows, month_parts, differences = [], [], []
    annualization = int(settings.get('annualization', 252))
    for label, (start, end) in periods.items():
        current = daily.loc[daily.trade_date.between(start, end)]
        monthly = _monthly_returns(current, calendar)
        month_parts.append(monthly.assign(period=label))
        pivot = monthly.loc[monthly.complete_month].pivot(index='month', columns='portfolio', values='net_return')
        for strategy, comparator, primary in pairs:
            if strategy not in pivot or comparator not in pivot:
                continue
            pair = pivot[[strategy, comparator]].dropna()
            if pair.empty:
                continue
            values = (pair[strategy] - pair[comparator]).to_numpy(float)
            consecutive = len(values) < 2 or bool(np.all(np.diff(pd.PeriodIndex(pair.index, freq='M').asi8) == 1))
            confidence = 1 - .05 / 3 if primary else .95
            lower = upper = np.nan
            inference = label == 'post_calibration' and len(values) >= minimum and consecutive and samples > 0
            if inference:
                boot = _bootstrap_mean(values, rng, samples, min(len(values), block))
                lower, upper = np.quantile(boot, [(1 - confidence) / 2, (1 + confidence) / 2])
            selected = current.loc[current.trade_date.dt.to_period('M').astype(str).isin(pair.index)]
            a, b = [performance_stats(selected.loc[selected.portfolio.eq(name), 'net_return'], annualization)
                    for name in [strategy, comparator]]
            rows.append({
                'period': label, 'strategy': strategy, 'comparator': comparator, 'primary': primary,
                'first_month': pair.index.min(), 'last_month': pair.index.max(), 'complete_months': len(pair),
                'consecutive_months': consecutive, 'mean_monthly_difference': float(values.mean()),
                'positive_month_fraction': float((values > 0).mean()), 'confidence_level': confidence,
                'mean_difference_ci_lower': lower, 'mean_difference_ci_upper': upper,
                'interval_computed': inference,
                'familywise_adjustment': 'Bonferroni over 3 predeclared primary comparisons' if primary else 'secondary unadjusted',
                'cagr_difference_matched_months_pp': 100 * (a['cagr'] - b['cagr']),
                'drawdown_improvement_matched_months_pp': 100 * (abs(b['max_drawdown']) - abs(a['max_drawdown'])),
                'qualification': 'Retrospective circular-block interval for paired mean monthly return difference; full-history rows descriptive only; neither CAGR interval nor causal alpha',
            })
            differences.extend({'period': label, 'strategy': strategy, 'comparator': comparator,
                                'month': month, 'net_return_difference': float(value)}
                               for month, value in zip(pair.index, values))
    return pd.DataFrame(rows), pd.concat(month_parts, ignore_index=True), pd.DataFrame(differences)


def _implementation(daily, allocations, periods, cfg):
    rows, risks = [], []
    annualization = int(cfg['diagnostics']['annualization'])
    for label, (start, end) in periods.items():
        for name, block in daily.loc[daily.trade_date.between(start, end)].groupby('portfolio', sort=True):
            net = performance_stats(block.net_return, annualization)
            gross = performance_stats(block.gross_addback_return, annualization)
            record = {
                'period': label, 'portfolio': name, 'sessions': len(block), 'net_cagr': net['cagr'],
                'same_holdings_cost_addback_cagr': gross['cagr'],
                'cost_addback_cagr_gap_pp': 100 * (gross['cagr'] - net['cagr']),
                'annual_one_way_turnover': _numeric(block, 'turnover_one_way', 0).sum() * annualization / len(block),
                'mean_cash_weight': _numeric(block, 'cash_weight').mean(),
                'mean_actual_rf_equity_weight': _numeric(block, 'actual_rf_equity_weight_at_close').mean(),
                'mean_actual_index_equity_weight': _numeric(block, 'actual_index_equity_weight_at_close').mean(),
                'mean_requested_rf_capital_fraction': _numeric(block, 'applied_rf_capital_fraction').mean(),
                'mean_requested_exposure_multiplier': _numeric(block, 'risk_exposure_multiplier').mean(),
                'mean_rf_stock_count': _numeric(block, 'rf_stock_count').mean(),
                'mean_alternative_index_count': _numeric(block, 'alternative_index_count').mean(),
                'mean_absolute_open_equity_tracking_gap': _numeric(block, 'execution_tracking_equity_gap_at_open').abs().mean(),
                'rf_unavailable_sessions': int((~block.rf_available.fillna(False).astype(bool)).sum()) if 'rf_available' in block else np.nan,
                'qualification': 'Achieved holdings can differ from requested budgets. Cost addback holds executed units fixed; repeated blocked/retry demand is not distinct lost investment.',
            }
            for column in ['commission_cny', 'tax_cny', 'transfer_cny', 'slippage_cny', 'costs_cash',
                           'unfilled_buy_notional_cny', 'unfilled_sell_notional_cny',
                           'model_unavailability_buy_blocked_notional_cny']:
                record[column] = _numeric(block, column, 0).sum()
            rows.append(record)
        subset = allocations.loc[allocations.execution_date.between(start, end)]
        for name, block in subset.groupby('portfolio', sort=True):
            decisions = block.loc[block.allocation_rebalance.astype(bool)]
            risks.append({
                'period': label, 'portfolio': name, 'daily_signal_rows': len(block),
                'monthly_decisions': len(decisions),
                'forecast_ready_day_fraction': block.forecast_ready.fillna(False).mean(),
                'budget_available_day_fraction': block.budget_available.fillna(False).mean(),
                'mean_daily_held_multiplier': block.exposure_multiplier.mean(),
                'cash_fallback_months': int(decisions.risk_decision_reason.isin(
                    ['training_budget_not_yet_available', 'insufficient_joint_history']).sum()),
                'mean_unscaled_portfolio_es': _numeric(decisions, 'portfolio_es').mean(),
                'mean_usable_history_observations': _numeric(decisions, 'history_observations').mean(),
                'minimum_usable_tail_mass': _numeric(decisions, 'tail_observation_mass').min(),
                'qualification': 'ES is a one-session estimate held from a monthly signal; it is not a monthly loss cap or forecast of funded execution PnL.',
            })
    return pd.DataFrame(rows), pd.DataFrame(risks)


def _stress_periods(daily):
    rows = []
    for event, start, end in _EVENTS:
        subset = daily.loc[daily.trade_date.gt(pd.Timestamp(start)) & daily.trade_date.le(pd.Timestamp(end))]
        for name, block in subset.groupby('portfolio', sort=True):
            rows.append({
                'event': event, 'portfolio': name, 'requested_start_close': start, 'requested_end_close': end,
                'first_return_date': block.trade_date.min(), 'last_return_date': block.trade_date.max(),
                'sessions': len(block), 'net_return': float((1 + block.net_return).prod() - 1),
                'mean_cash_weight': _numeric(block, 'cash_weight').mean(),
                'mean_actual_index_weight': _numeric(block, 'actual_index_equity_weight_at_close').mean(),
                'qualification': 'Predeclared historical episode; start-close return excluded; available overlap only; selected events are descriptive, not independent evidence.',
            })
    return pd.DataFrame(rows)


def _markdown(frame, columns, percentages=()):
    if frame.empty:
        return 'No eligible observations.'
    rows = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---'] * len(columns)) + ' |']
    for _, record in frame.iterrows():
        values = []
        for column in columns:
            value = record.get(column, np.nan)
            if pd.isna(value):
                values.append('NA')
            elif column in percentages:
                values.append(f'{float(value):.2%}')
            elif isinstance(value, (float, np.floating)):
                values.append(f'{value:.3g}')
            else:
                values.append(str(value))
        rows.append('| ' + ' | '.join(values) + ' |')
    return '\n'.join(rows)


def _charts(daily, allocations, primary, cfg, folder, start):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    paths = []
    primary_name, pairs = _comparison_pairs(cfg, set(daily.portfolio))
    names = {primary_name, 'RF_ONLY', *(control for strategy, control, is_primary in pairs if is_primary)}
    view = daily.loc[daily.trade_date.ge(start)]
    figure = Figure(figsize=(12, 8))
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 1, sharex=True)
    for name, block in view.loc[view.portfolio.isin(names)].groupby('portfolio', sort=True):
        wealth = (1 + block.net_return).cumprod()
        drawdown = wealth.to_numpy() / np.maximum.accumulate(np.r_[1., wealth])[1:] - 1
        axes[0].plot(block.trade_date, wealth, label=name, linewidth=1.2)
        axes[1].plot(block.trade_date, drawdown * 100, linewidth=1.1)
    axes[0].set(yscale='log', ylabel='Net wealth (log scale)', title='RF/index/cash: common-period funded results')
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].set(ylabel='Drawdown (%)', xlabel='Date')
    for axis in axes:
        axis.grid(alpha=.2)
    figure.tight_layout()
    path = folder / 'wealth_drawdown.png'
    figure.savefig(path, dpi=150)
    paths.append(str(path.resolve()))
    actual = view.loc[view.portfolio.eq(primary)]
    signals = allocations.loc[allocations.portfolio.eq(primary) & allocations.execution_date.ge(start)]
    figure = Figure(figsize=(12, 10))
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 1, sharex=True)
    axes[0].stackplot(actual.trade_date,
                      *[_numeric(actual, field).to_numpy() for field in
                        ['actual_rf_equity_weight_at_close', 'actual_index_equity_weight_at_close', 'cash_weight']],
                      labels=['RF equities', 'Index proxies', 'Cash'], alpha=.85)
    axes[0].set(ylabel='Achieved close weight', ylim=(0, 1.02), title=primary + ': funded exposures and monthly risk decisions')
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].step(signals.execution_date, signals.exposure_multiplier, where='post', label='Requested risk multiplier')
    axes[1].set(ylabel='Multiplier', ylim=(0, 1.02))
    axes[1].legend(fontsize=8)
    axes[2].step(signals.execution_date, signals.portfolio_es, where='post', label='Unscaled one-session ES')
    axes[2].step(signals.execution_date, signals.es_budget, where='post', label='Training/fixed ES budget')
    axes[2].set(ylabel='Daily loss fraction', xlabel='Date')
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.grid(alpha=.2)
    figure.tight_layout()
    path = folder / 'allocation_risk.png'
    figure.savefig(path, dpi=150)
    paths.append(str(path.resolve()))
    monthly = signals.loc[signals.allocation_rebalance.astype(bool)]
    weights = pd.DataFrame([json.loads(value) for value in monthly.final_index_weights_json],
                           index=pd.DatetimeIndex(monthly.execution_date)).fillna(0.)
    figure = Figure(figsize=(12, 5))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    if len(weights.columns):
        for code in sorted(weights.columns):
            axis.step(weights.index, weights[code], where='post', label=code)
        axis.legend(ncol=3, fontsize=8)
    else:
        axis.text(.5, .5, 'No positive index target in this period',
                  ha='center', va='center', transform=axis.transAxes)
    axis.set(title=primary + ': requested index selections after ES scaling',
             ylabel='Capital fraction', xlabel='Execution date')
    axis.grid(alpha=.2)
    figure.tight_layout()
    path = folder / 'index_picks.png'
    figure.savefig(path, dpi=150)
    paths.append(str(path.resolve()))
    return paths


def run_analysis(assets, allocation_result, portfolios, cfg, run_dir):
    """Export evaluation tables and charts without modifying any strategy state."""
    folder = Path(run_dir) / 'analysis'
    folder.mkdir(parents=True, exist_ok=True)
    daily = _canonical_daily(portfolios['daily'])
    allocations = allocation_result['daily'].copy()
    allocations['execution_date'] = pd.to_datetime(allocations.execution_date).dt.normalize()
    calendar = pd.DatetimeIndex(assets['data']['calendar']).normalize()
    checks = _validate_daily(daily, allocations, calendar)
    periods, readiness = _periods(daily, allocations, cfg)
    metric_cfg = {**cfg, 'risk': {**cfg.get('risk', {}),
                               'tail_probability': cfg.get('v22', {}).get('tail_probability', .05)}}
    performance, annual, episodes = _performance(daily, periods, calendar, metric_cfg)
    _fractional_realized_es(performance, annual, daily, periods, metric_cfg['risk']['tail_probability'])
    comparisons, monthly, differences = _comparisons(daily, periods, calendar, cfg)
    primary, _ = _comparison_pairs(cfg, set(daily.portfolio))
    sleeve = _complete_sleeve_grid(portfolios['sleeve_daily'], daily)
    attribution, annual_attribution, sleeve_checks = _sleeve_attribution(sleeve, daily, periods)
    implementation, risk_summary = _implementation(daily, allocations, periods, cfg)
    tables = {
        'performance_summary': performance, 'annual_performance': annual, 'drawdown_episodes': episodes,
        'paired_comparisons': comparisons, 'monthly_returns': monthly, 'monthly_paired_differences': differences,
        'implementation_summary': implementation, 'risk_allocation_summary': risk_summary,
        'sleeve_attribution': attribution, 'annual_sleeve_attribution': annual_attribution,
        'sleeve_reconciliation': sleeve_checks, 'accounting_checks': checks,
        'comparison_readiness': readiness, 'stress_periods': _stress_periods(daily),
    }
    selection = allocation_result.get('index_selection')
    if isinstance(selection, pd.DataFrame):
        tables['index_selection'] = selection
    paths = {}
    for name, frame in tables.items():
        suffix = 'parquet' if name == 'sleeve_reconciliation' else 'csv'
        path = folder / f'{name}.{suffix}'
        frame.to_parquet(path, index=False) if suffix == 'parquet' else frame.to_csv(path, index=False)
        paths[name] = str(path.resolve())
    headline = 'post_calibration' if 'post_calibration' in periods else 'full_history'
    charts = (_charts(daily, allocations, primary, cfg, folder, periods[headline][0])
              if cfg.get('v22', {}).get('make_charts', cfg.get('diagnostics', {}).get('make_charts', True)) else [])
    metadata = assets['indices'].get('metadata', {})
    return_basis = metadata.get('return_basis', cfg.get('indices', {}).get('return_basis', 'price_index'))
    source_codes = metadata.get('selected_codes', list(assets['indices']['close'].columns.astype(str)))
    specification = {
        'research_classification': 'retrospective; no fresh holdout claimed',
        'periods': {name: {'start': str(start.date()), 'end': str(end.date())} for name, (start, end) in periods.items()},
        'period_rule': 'post_calibration begins after training, at or after 2015-01-01 and every candidate first usable execution; managed arms require both forecast and budget availability; all subsequent failures remain',
        'primary_portfolio': primary, 'primary_comparisons': 3,
        'source_index_codes': list(source_codes), 'index_return_basis': return_basis,
        'index_metadata': metadata, 'execution_metadata': portfolios.get('metadata', {}),
        'calibration': allocation_result.get('calibration', {}),
        'source_limitations': [
            'Synthetic index allocations are not ETF execution or verified product capacity.',
            'Price-index legs omit dividend income; RF adjusted-price conventions differ.',
            'Launch dates/backfilled history require separate point-in-time verification.',
            'The inherited failed-RF gate also blocks new index buys; controls share that implementation policy.',
            'One-session ES is updated monthly and does not guarantee a monthly loss or drawdown limit.',
        ],
    }
    atomic_json(folder / 'specification.json', specification)
    view = performance.loc[performance.period.eq(headline)]
    primary_rows = (comparisons.loc[comparisons.period.eq(headline) & comparisons.primary]
                    if len(comparisons) else comparisons)
    lines = [
        '# RF/index/cash V2.2 research results',
        f'Headline period: {headline} ({periods[headline][0].date()} to {periods[headline][1].date()}). '
        'Every funded candidate uses the same sessions. Managed arms must have both a ready forecast and an available budget at the initial boundary. '
        'Only that initial boundary changes; subsequent missing estimates, RF failures, cash fallbacks and blocked orders remain in performance.',
        'This is retrospective research. No fresh holdout or guaranteed future advantage is claimed.',
        '## Performance',
        _markdown(view, ['portfolio', 'cagr', 'volatility', 'max_drawdown', 'maximum_underwater_sessions',
                         'empirical_expected_shortfall_loss'],
                  ['cagr', 'volatility', 'max_drawdown', 'empirical_expected_shortfall_loss']),
        '## Predeclared comparisons',
        f'The primary arm is {primary}. Its three comparisons isolate the full rule against a fixed RF/index mix, momentum without ES, and RF ES scaling with cash.',
        _markdown(primary_rows, ['strategy', 'comparator', 'complete_months', 'mean_monthly_difference',
                                'mean_difference_ci_lower', 'mean_difference_ci_upper'],
                  ['mean_monthly_difference', 'mean_difference_ci_lower', 'mean_difference_ci_upper']),
        'Post-calibration primary intervals use Bonferroni-adjusted 98.33% circular block bootstrap confidence levels over three tests. '
        'They address paired mean monthly return differences, using complete consecutive months. They are not intervals for CAGR, drawdown improvement or causal alpha. '
        'Full-history comparisons are descriptive; alternative sleeve fractions are secondary. Reusing historical periods does not create new holdouts.',
        '## Implementation and attribution',
        _markdown(implementation.loc[implementation.period.eq(headline)],
                  ['portfolio', 'cost_addback_cagr_gap_pp', 'annual_one_way_turnover', 'mean_cash_weight',
                   'mean_actual_index_equity_weight', 'rf_unavailable_sessions'],
                  ['mean_cash_weight', 'mean_actual_index_equity_weight']),
        'RF, index and cash booked contributions reconcile to funded NAV. Sleeve totals are sums of daily return contributions and nominal CNY PnL, not compounded standalone sleeve alpha. '
        'Costs, opening gaps, constraints and the inherited failed-RF buy gate affect achieved allocations. RF sleeve budgets include the RF reference’s internal cash.',
        '## Data interpretation',
        f'Configured index codes: {", ".join(map(str, source_codes))}. Return basis: {return_basis}. '
        'Index level units represent synthetic allocations. Index volume/amount do not establish ETF liquidity, capacity, spreads or tracking error. '
        'Price indices omit dividends; the stock sleeve retains its original HFQ convention. Launch-date/backfill verification and any user-supplied live-date gates are recorded in specification.json.',
        'Historical ES uses aligned completed close-to-close RF reference and index returns. It is a daily tail-loss estimate updated monthly, with a fixed training-derived or ex-ante budget. '
        'The training budget is known inclusively at the calibration-end close, so a scheduled formation at that close may execute at the next open. '
        'It does not cap a realized monthly loss or maximum drawdown. RF scenarios use an independent ideal reference history rather than the managed portfolios’ NAVs.',
        'Read annual_performance, drawdown_episodes, risk_allocation_summary, stress_periods and sleeve_attribution together before selecting parameters. '
        'Stress windows are selected descriptive historical episodes and may overlap.',
    ]
    if headline == 'full_history':
        lines.insert(3, 'No common post-calibration first-ready period is available; headline performance includes training/warmup and cannot support a post-calibration comparison.')
    path = folder / 'readout.md'
    path.write_text('\n\n'.join(lines) + '\n', encoding='utf-8')
    atomic_json(folder / 'manifest.json', {'tables': paths, 'charts': charts,
                                          'readout': str(path.resolve()), 'specification': str((folder / 'specification.json').resolve())})
    return {'tables': tables, 'paths': paths, 'charts': charts,
            'readout_path': str(path.resolve()), 'periods': periods}
