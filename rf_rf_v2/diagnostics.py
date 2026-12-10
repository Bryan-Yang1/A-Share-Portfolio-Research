"""Post-run performance, risk calibration and implementation diagnostics.

Evaluation never changes forecasts, targets, model states or exposure decisions.
Detailed PnL ledgers are grouped lazily before collecting compact report tables.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from .core.cache import atomic_json
from .core.diagnostics import (
    _accounting_reconciliation, _canonical_daily, _monthly_returns, performance_stats,
)

_MANAGED = ('RF_VOL', 'RF_DOWN', 'RF_BOTH')


def _periods(daily, forecasts, cfg):
    """A first-ready boundary; subsequent failures and fallback days stay in."""
    first, last = daily.trade_date.min(), daily.trade_date.max()
    ready = forecasts.loc[forecasts.forecast_ready.fillna(False).astype(bool)]
    common = pd.to_datetime(ready.execution_date).min() if not ready.empty else pd.NaT
    periods = {'full_history': (first, last)}
    if pd.notna(common):
        common = max(first, pd.Timestamp(common).normalize())
        periods['common_forecast'] = (common, last)
        start = max(common, pd.Timestamp(cfg['diagnostics']['evaluation_start']).normalize())
        end = cfg['diagnostics'].get('evaluation_end')
        end = min(last, pd.Timestamp(end).normalize()) if end else last
        if start <= end:
            periods['evaluation'] = (start, end)
    return periods


def _drawdown_episodes(frame, calendar, period):
    """Every peak-to-recovery episode, including the final unrecovered episode."""
    records = []
    for name, block in frame.groupby('portfolio', sort=True):
        block = block.sort_values('trade_date')
        first_position = calendar.searchsorted(block.trade_date.iloc[0])
        initial_date = calendar[max(first_position - 1, 0)]
        dates = pd.DatetimeIndex([initial_date, *block.trade_date])
        nav = np.r_[float(block.nav_start.iloc[0]), block.nav.to_numpy(float)]
        peak, active = 0, None
        for position in range(1, len(nav)):
            if nav[position] >= nav[peak] - max(1e-8, abs(nav[peak]) * 1e-12):
                if active is not None:
                    active.update(recovery_date=dates[position], recovered=True,
                                  underwater_sessions=position - active['_peak_position'],
                                  trough_to_recovery_sessions=position - active['_trough_position'],
                                  observed_end_date=dates[position])
                    records.append(active)
                    active = None
                peak = position
            else:
                depth = float(nav[position] / nav[peak] - 1)
                if active is None:
                    active = {'portfolio': name, 'period': period, 'peak_date': dates[peak],
                              'peak_nav': nav[peak], 'trough_date': dates[position], 'trough_nav': nav[position],
                              'depth': depth, '_peak_position': peak, '_trough_position': position,
                              'recovery_date': pd.NaT, 'recovered': False}
                elif depth < active['depth']:
                    active.update(depth=depth, trough_date=dates[position], trough_nav=nav[position],
                                  _trough_position=position)
        if active is not None:
            active.update(underwater_sessions=len(nav) - 1 - active['_peak_position'],
                          trough_to_recovery_sessions=np.nan, observed_end_date=dates[-1])
            records.append(active)
    columns = ['portfolio', 'period', 'peak_date', 'peak_nav', 'trough_date', 'trough_nav',
               'depth', 'recovery_date', 'recovered', 'underwater_sessions',
               'trough_to_recovery_sessions', 'observed_end_date']
    result = pd.DataFrame(records)
    if result.empty:
        return pd.DataFrame(columns=columns + ['underwater_calendar_days', 'trough_to_recovery_calendar_days'])
    result['underwater_calendar_days'] = (result.observed_end_date - result.peak_date).dt.days
    result['trough_to_recovery_calendar_days'] = (result.recovery_date - result.trough_date).dt.days
    return result.drop(columns=['_peak_position', '_trough_position']).sort_values(['period', 'portfolio', 'depth'])


def _metric(frame, cfg):
    returns = frame.net_return.to_numpy(float)
    annual = int(cfg['diagnostics']['annualization'])
    risk_free = float(cfg['diagnostics']['risk_free_rate'])
    result = performance_stats(returns, annual, risk_free)
    threshold = (1 + risk_free) ** (1 / annual) - 1
    downside = np.sqrt(np.mean(np.minimum(returns - threshold, 0) ** 2) * annual)
    wealth = np.r_[1.0, np.cumprod(1 + returns)]
    drawdown = wealth[1:] / np.maximum.accumulate(wealth)[1:] - 1
    quantile = np.quantile(returns, cfg['risk']['tail_probability'])
    tail = returns[returns <= quantile]
    result.update(sortino=(returns.mean() - threshold) * annual / downside if downside > 0 else np.nan,
                  empirical_var_loss=-float(quantile), empirical_expected_shortfall_loss=-float(tail.mean()),
                  ulcer_index=float(np.sqrt(np.mean(drawdown ** 2))), underwater_fraction=float((drawdown < -1e-12).mean()),
                  first_date=frame.trade_date.min(), last_date=frame.trade_date.max())
    return result


def _performance(daily, periods, calendar, cfg):
    summaries, annual, episode_parts = [], [], []
    for label, (start, end) in periods.items():
        current = daily.loc[daily.trade_date.between(start, end)]
        episodes = _drawdown_episodes(current, calendar, label)
        episode_parts.append(episodes)
        for name, block in current.groupby('portfolio', sort=True):
            own = episodes.loc[episodes.portfolio.eq(name)]
            recovered = own.loc[own.recovered.astype(bool)]
            summaries.append({'period': label, 'portfolio': name, **_metric(block, cfg),
                              'maximum_underwater_sessions': own.underwater_sessions.max() if len(own) else 0,
                              'unrecovered_episodes': int((~own.recovered.astype(bool)).sum()),
                              'mean_recovered_trough_to_recovery_sessions': recovered.trough_to_recovery_sessions.mean()})
        for (name, year), block in current.groupby(['portfolio', current.trade_date.dt.year], sort=True):
            annual.append({'period': label, 'portfolio': name, 'year': year, **_metric(block, cfg),
                           'partial_year': block.trade_date.min() > calendar[calendar.year == year].min()
                           or block.trade_date.max() < calendar[calendar.year == year].max()
                           or calendar[-1] < pd.Timestamp(year=year, month=12, day=31)})
    return pd.DataFrame(summaries), pd.DataFrame(annual), pd.concat(episode_parts, ignore_index=True)


def _bootstrap_mean(values, rng, samples, block):
    """Bound the resampling buffer regardless of the configured sample count."""
    n = len(values)
    means = np.empty(samples)
    blocks = int(np.ceil(n / block))
    for offset in range(0, samples, 256):
        count = min(256, samples - offset)
        starts = rng.integers(0, n, size=(count, blocks))
        indices = (starts[:, :, None] + np.arange(block)) % n
        means[offset:offset + count] = values[indices.reshape(count, -1)[:, :n]].mean(axis=1)
    return means


def _comparisons(daily, periods, calendar, cfg):
    rows, monthly_parts, differences = [], [], []
    d = cfg['diagnostics']
    rng = np.random.default_rng(int(cfg['models']['random_state']))
    pairs = [(name, 'RF_BASE', True) for name in _MANAGED]
    pairs += [('RF_BOTH', name, False) for name in ['RF_VOL', 'RF_DOWN']]
    for static in cfg['risk'].get('static_exposures', {}):
        pairs += [(name, static, False) for name in (*_MANAGED, 'RF_BASE')]
    for label, (start, end) in periods.items():
        if label == 'full_history':
            continue
        current = daily.loc[daily.trade_date.between(start, end)]
        monthly = _monthly_returns(current, calendar)
        monthly_parts.append(monthly.assign(period=label))
        pivot = monthly.loc[monthly.complete_month].pivot(index='month', columns='portfolio', values='net_return')
        for strategy, comparator, primary in pairs:
            if strategy not in pivot or comparator not in pivot:
                continue
            matched = pivot[[strategy, comparator]].dropna()
            values = (matched[strategy] - matched[comparator]).to_numpy(float)
            n = len(values)
            if not n:
                continue
            consecutive = n < 2 or bool(np.all(np.diff(pd.PeriodIndex(matched.index, freq='M').asi8) == 1))
            enough = n >= int(d['minimum_evaluation_months']) and consecutive
            confidence = 1 - (0.05 / 3 if primary else 0.05)
            lower = upper = np.nan
            if enough and int(d['bootstrap_resamples']) > 0:
                samples = _bootstrap_mean(values, rng, int(d['bootstrap_resamples']),
                                          min(n, int(d['bootstrap_block_months'])))
                lower, upper = np.quantile(samples, [(1 - confidence) / 2, (1 + confidence) / 2])
            selected = current.loc[current.trade_date.dt.to_period('M').astype(str).isin(matched.index)]
            a, b = [_metric(selected.loc[selected.portfolio.eq(name)], cfg) for name in [strategy, comparator]]
            rows.append({'period': label, 'strategy': strategy, 'comparator': comparator, 'primary': primary,
                         'first_month': matched.index.min(), 'last_month': matched.index.max(), 'complete_months': n,
                         'consecutive_months': consecutive, 'mean_monthly_difference': values.mean(),
                         'mean_difference_ci_lower': lower, 'mean_difference_ci_upper': upper,
                         'confidence_level': confidence, 'familywise_adjustment': 'Bonferroni over 3 primary comparisons' if primary else 'secondary unadjusted',
                         'cagr_difference_pp': 100 * (a['cagr'] - b['cagr']),
                         'drawdown_improvement_pp': 100 * (abs(b['max_drawdown']) - abs(a['max_drawdown'])),
                         'positive_month_fraction': float((values > 0).mean()),
                         'qualification': 'Circular block bootstrap; retrospective tests; CI targets mean monthly return difference, not CAGR or causality'})
            differences.extend({'period': label, 'month': month, 'strategy': strategy, 'comparator': comparator,
                                'net_return_difference': value} for month, value in zip(matched.index, values))
    return (pd.DataFrame(rows), pd.concat(monthly_parts, ignore_index=True) if monthly_parts else pd.DataFrame(),
            pd.DataFrame(differences))


def _implementation(daily, periods, cfg):
    records = []
    for label, (start, end) in periods.items():
        for name, block in daily.loc[daily.trade_date.between(start, end)].groupby('portfolio', sort=True):
            net = _metric(block, cfg)
            gross = performance_stats(block.gross_addback_return, cfg['diagnostics']['annualization'])
            unavailable = ~block.rf_available.astype(bool)
            consecutive = unavailable.groupby(unavailable.ne(unavailable.shift()).cumsum()).sum()
            records.append({'period': label, 'portfolio': name, 'net_cagr': net['cagr'],
                            'same_executed_holdings_gross_addback_cagr': gross['cagr'],
                            'cost_addback_cagr_gap_pp': 100 * (gross['cagr'] - net['cagr']),
                            'commission_cny': block.commission_cny.sum(), 'slippage_cny': block.slippage_cny.sum(),
                            'tax_cny': block.tax_cny.sum(), 'transfer_cny': block.transfer_cny.sum(),
                            'total_costs_cny': block.costs_cash.sum(),
                            'annual_one_way_turnover': block.turnover_one_way.sum() * cfg['diagnostics']['annualization'] / len(block),
                            'mean_cash_weight': block.cash_weight.mean(),
                            'mean_baseline_planned_cash_weight': block.baseline_planned_cash_weight.mean(),
                            'mean_risk_reserved_cash_weight': block.risk_reserved_cash_weight.mean(),
                            'mean_signed_cash_tracking_gap': block.execution_tracking_cash_gap_weight.mean(),
                            'mean_absolute_open_equity_tracking_gap': block.execution_tracking_equity_gap_at_open.abs().mean(),
                            'tracking_tolerance_breach_fraction': block.execution_tracking_equity_gap_at_open.abs().gt(cfg['diagnostics']['risk_exposure_tolerance']).mean(),
                            'rf_unavailable_sessions': int(unavailable.sum()),
                            'longest_rf_unavailable_run_sessions': int(consecutive.max()),
                            'model_blocked_buy_demand_cny': block.model_unavailability_buy_blocked_notional_cny.sum(),
                            'unfilled_buy_demand_cny': block.unfilled_buy_notional_cny.sum(),
                            'unfilled_sell_demand_cny': block.unfilled_sell_notional_cny.sum(),
                            'interpretation': 'Nominal costs/demand use changing capital; repeated retry demand is not distinct lost investment. Cash gaps include drift, costs, model policy and execution; not causal components'})
    return pd.DataFrame(records)


def _risk_structure(risk, periods, cfg):
    records = []
    risk = risk.copy()
    risk['execution_date'] = pd.to_datetime(risk.execution_date)
    for label, (start, end) in periods.items():
        block = risk.loc[risk.execution_date.between(start, end)]
        if block.empty:
            continue
        finite = np.isfinite(block.volatility_forecast_annual) & np.isfinite(block.downside_var_loss)
        known = block.loc[finite]
        horizon_vol = known.volatility_forecast_annual * np.sqrt(cfg['risk']['horizon_sessions'] / cfg['risk']['annualization'])
        ratio = known.downside_var_loss / horizon_vol.replace(0, np.nan)
        records.append({'period': label, 'sessions': len(block), 'forecast_ready_fraction': block.forecast_ready.astype(bool).mean(),
                        'vol_cap_binding_fraction': block.cap_vol.lt(1 - 1e-10).mean(),
                        'downside_cap_binding_fraction': block.cap_downside.lt(1 - 1e-10).mean(),
                        'vol_tighter_fraction': block.cap_vol.lt(block.cap_downside - 1e-10).mean(),
                        'downside_tighter_fraction': block.cap_downside.lt(block.cap_vol - 1e-10).mean(),
                        'equal_cap_fraction': np.isclose(block.cap_vol, block.cap_downside, atol=1e-10).mean(),
                        'vol_downside_forecast_correlation': known.volatility_forecast_annual.corr(known.downside_var_loss),
                        'cap_correlation': block.cap_vol.corr(block.cap_downside),
                        'median_downside_to_horizon_vol_ratio': ratio.median(),
                        'downside_to_horizon_vol_ratio_std': ratio.std(),
                        'interpretation': 'Forecast dependence and binding budgets; does not establish independent alpha'})
    return pd.DataFrame(records)


def _frozen_basket_mechanism(risk_result, portfolios, periods):
    outcomes = risk_result.get('outcome_evaluation', pd.DataFrame())
    if outcomes.empty:
        return pd.DataFrame(), pd.DataFrame()
    outcomes = outcomes[['signal_date', 'execution_date', 'outcome_end_date', 'realized_reference_return',
                         'outcome_status', 'outcome_direct_coverage', 'outcome_total_coverage']].copy()
    for column in ['signal_date', 'execution_date', 'outcome_end_date']:
        outcomes[column] = pd.to_datetime(outcomes[column])
    decisions = portfolios['decisions'][['portfolio', 'signal_date', 'execution_date', 'exposure_multiplier']]
    detail = decisions.merge(outcomes, on=['signal_date', 'execution_date'], how='left', validate='many_to_one')
    detail = detail.loc[detail.portfolio.isin(_MANAGED)].copy()
    reduced = 1 - detail.exposure_multiplier
    realized = detail.realized_reference_return
    detail['frozen_basket_avoided_loss'] = -reduced * realized.clip(upper=0)
    detail['frozen_basket_missed_upside'] = reduced * realized.clip(lower=0)
    detail['frozen_basket_return_difference'] = (detail.exposure_multiplier - 1) * realized
    detail['within_backtest_endpoint'] = detail.outcome_end_date.le(portfolios['daily'].trade_date.max())
    detail['interpretation'] = ('Applied signal-close controller, next-open frozen-basket outcome; descriptive hypothetical return difference, '
                                'not executed NAV/PnL or causal alpha; excludes costs/cash interest; proxies and overlapping horizons remain explicit')
    summaries = []
    for label, (start, end) in periods.items():
        current = detail.loc[detail.execution_date.between(start, end)].copy()
        matured = current.outcome_end_date.le(end)
        for column in ['realized_reference_return', 'frozen_basket_avoided_loss',
                       'frozen_basket_missed_upside', 'frozen_basket_return_difference']:
            current.loc[~matured, column] = np.nan
        summary = current.groupby('portfolio', as_index=False).agg(
            evaluated_outcomes=('realized_reference_return', 'count'),
            mean_avoided_loss=('frozen_basket_avoided_loss', 'mean'),
            mean_missed_upside=('frozen_basket_missed_upside', 'mean'),
            mean_frozen_basket_return_difference=('frozen_basket_return_difference', 'mean'),
            proxy_outcomes=('outcome_status', lambda x: int(x.eq('proxy').sum())),
            missing_or_not_yet_mature_outcomes=('realized_reference_return', lambda x: int(x.isna().sum())),
            mean_direct_coverage=('outcome_direct_coverage', 'mean'),
        )
        summaries.append(summary.assign(period=label))
    return detail, pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()


def _collect(scan):
    return scan.collect(engine='streaming').to_pandas()


def _ledger_summaries(portfolios, episodes):
    tables = {}
    for key, identity in [('sector_pnl', 'index_code'), ('stock_pnl', 'ts_code')]:
        ledger = portfolios[key]
        if ledger.empty:
            tables[key + '_contributions'] = pd.DataFrame()
            continue
        tables[key + '_contributions'] = _collect(ledger.scan().group_by(['portfolio', identity]).agg(
            pl.col('net_pnl').sum(), pl.col('overnight_pnl').sum(), pl.col('intraday_pnl').sum(),
            pl.col('terminal_pnl').sum(), pl.col('costs_cash').sum(), pl.col('return_contribution').sum(),
        )).sort_values(['portfolio', 'net_pnl'], ascending=[True, False])
    events = portfolios['events']
    tables['execution_events'] = (_collect(events.scan().group_by(['portfolio', 'event_type', 'reason', 'side']).agg(
        pl.len().alias('events'), pl.col('requested_notional_cny').sum(), pl.col('filled_notional_cny').sum(),
    )) if not events.empty else pd.DataFrame())
    drivers = []
    full = episodes.loc[episodes.period.eq('full_history')]
    for _, episode in full.sort_values('depth').groupby('portfolio', sort=False).head(3).iterrows():
        ledger = portfolios['sector_pnl']
        if ledger.empty:
            break
        grouped = _collect(ledger.scan().filter(
            (pl.col('portfolio') == episode.portfolio) & (pl.col('trade_date') > episode.peak_date)
            & (pl.col('trade_date') <= episode.trough_date)).group_by('index_code').agg(pl.col('net_pnl').sum()))
        grouped['portfolio'], grouped['peak_date'], grouped['trough_date'] = episode.portfolio, episode.peak_date, episode.trough_date
        grouped['pnl_fraction_of_peak_nav'] = grouped.net_pnl / episode.peak_nav
        drivers.append(grouped)
    tables['drawdown_industry_drivers'] = pd.concat(drivers, ignore_index=True) if drivers else pd.DataFrame()
    return tables


def _legacy_bridge(daily, cfg):
    if cfg['alpha']['mode'] != 'reuse':
        return pd.DataFrame()
    source = Path(cfg['alpha']['source_run'])
    source = source if source.is_absolute() else Path(cfg['paths']['workspace']) / source
    path = source / 'portfolios' / 'daily.csv'
    if not path.is_file():
        return pd.DataFrame()
    legacy = _collect(pl.scan_csv(path, try_parse_dates=True).filter(pl.col('portfolio') == 'C01')
                      .select(['trade_date', 'net_return', 'nav', 'cash_weight', 'costs_cash']))
    legacy['trade_date'] = pd.to_datetime(legacy.trade_date)
    current = daily.loc[daily.portfolio.eq('RF_BASE'), ['trade_date', 'net_return', 'nav', 'cash_weight', 'costs_cash']]
    bridge = current.merge(legacy, on='trade_date', suffixes=('_v2', '_old_C01'), validate='one_to_one')
    bridge['daily_return_difference'] = bridge.net_return_v2 - bridge.net_return_old_C01
    bridge['interpretation'] = 'Same reused RF forecasts; target-gate and V2 execution-policy bridge, not risk-overlay alpha or a causal isolated policy effect'
    return bridge


def _charts(daily, periods, folder):
    import matplotlib.pyplot as plt
    period = 'common_forecast' if 'common_forecast' in periods else 'full_history'
    start, end = periods[period]
    frame = daily.loc[daily.trade_date.between(start, end) & daily.portfolio.isin(['RF_BASE', *_MANAGED])]
    paths = {}
    for kind in ['performance', 'drawdown', 'exposure']:
        figure, axis = plt.subplots(figsize=(12, 5))
        for name, block in frame.groupby('portfolio', sort=True):
            wealth = (1 + block.net_return).cumprod()
            values = wealth if kind == 'performance' else (wealth / np.maximum.accumulate(np.r_[1.0, wealth])[1:] - 1
                     if kind == 'drawdown' else block.achieved_equity_weight_at_open)
            axis.plot(block.trade_date, values, label=name, linewidth=1)
        axis.set(title=f'V2 {kind} — {period}', ylabel={'performance': 'Rebased NAV', 'drawdown': 'Drawdown', 'exposure': 'Achieved opening equity weight'}[kind])
        axis.legend(ncol=4)
        axis.grid(alpha=0.2)
        figure.tight_layout()
        path = folder / f'{kind}.png'
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths[kind] = str(path)
    return paths


def _markdown(frame, columns, percentage_columns=()):
    if frame.empty:
        return '_No observations available._'
    selected = frame.loc[:, columns].copy()
    for column in selected:
        if column in percentage_columns:
            selected[column] = selected[column].map(lambda x: f'{x:.2%}' if pd.notna(x) else '')
        elif pd.api.types.is_float_dtype(selected[column]):
            selected[column] = selected[column].map(lambda x: f'{x:.4f}' if pd.notna(x) else '')
    rows = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---'] * len(columns)) + ' |']
    rows += ['| ' + ' | '.join(str(value) for value in row) + ' |' for row in selected.itertuples(index=False, name=None)]
    return '\n'.join(rows)


def analyze_results(data, reference, risk_result, portfolios, cfg, run_dir):
    """Write auditable reports after every candidate and forecast is fixed."""
    folder = Path(run_dir) / 'analysis'
    folder.mkdir(parents=True, exist_ok=True)
    daily = _canonical_daily(portfolios['daily'])
    calendar = pd.DatetimeIndex(data['calendar']).normalize()
    periods = _periods(daily, risk_result['daily'], cfg)
    performance, annual, episodes = _performance(daily, periods, calendar, cfg)
    comparisons, monthly, differences = _comparisons(daily, periods, calendar, cfg)
    mechanism, mechanism_summary = _frozen_basket_mechanism(risk_result, portfolios, periods)
    reconciliation = _accounting_reconciliation(daily, portfolios, cfg)
    if not reconciliation.reconciliation_pass.all():
        raise AssertionError('Detailed accounting reports failed NAV/PnL reconciliation; inspect portfolio ledgers')
    tables = {'performance_summary': performance, 'annual_performance': annual, 'drawdown_episodes': episodes,
              'paired_comparisons': comparisons, 'matched_monthly_returns': monthly, 'monthly_differences': differences,
              'implementation_summary': _implementation(daily, periods, cfg),
              'risk_structure': _risk_structure(risk_result['daily'], periods, cfg),
              'frozen_basket_mechanism': mechanism, 'frozen_basket_mechanism_summary': mechanism_summary,
              'accounting_reconciliation': reconciliation, 'legacy_C01_execution_bridge': _legacy_bridge(daily, cfg)}
    tables.update(_ledger_summaries(portfolios, episodes))
    for key in ['fit_audit', 'forecast_evaluation', 'calibration']:
        tables['risk_' + key] = risk_result.get(key, pd.DataFrame()).copy()
    bridge = tables['legacy_C01_execution_bridge']
    bridge_summary = []
    if not bridge.empty:
        for suffix in ['v2', 'old_C01']:
            bridge_summary.append({'portfolio': suffix, **performance_stats(bridge['net_return_' + suffix], cfg['diagnostics']['annualization']),
                                   'first_date': bridge.trade_date.min(), 'last_date': bridge.trade_date.max(),
                                   'mean_cash_weight': bridge['cash_weight_' + suffix].mean(),
                                   'costs_cny': bridge['costs_cash_' + suffix].sum()})
    tables['legacy_C01_execution_bridge_summary'] = pd.DataFrame(bridge_summary)
    paths = {}
    for name, frame in tables.items():
        path = folder / (name + ('.parquet' if name == 'frozen_basket_mechanism' else '.csv'))
        if path.suffix == '.parquet':
            frame.to_parquet(path, index=False)
        else:
            frame.to_csv(path, index=False)
        paths[name] = str(path)
    charts = _charts(daily, periods, folder) if cfg['diagnostics'].get('make_charts', True) else {}
    headline = ('common_forecast' if cfg['diagnostics'].get('common_forecast_period', True)
                and 'common_forecast' in periods else 'full_history')
    selected = performance.loc[performance.period.eq(headline)]
    readout = [
        '# RF–RF V2 results',
        f'Primary displayed period: **{headline}**. Boundaries: {periods[headline][0]:%Y-%m-%d} to {periods[headline][1]:%Y-%m-%d}.',
        'The common period starts at the first forecast-ready execution date and retains every subsequent RF outage, fallback forecast and execution failure. Full history is reported separately.',
        _markdown(selected, ['portfolio', 'cagr', 'volatility', 'sharpe', 'sortino', 'max_drawdown', 'ulcer_index', 'maximum_underwater_sessions'],
                  ['cagr', 'volatility', 'max_drawdown', 'ulcer_index']),
        '## Paired complete-month evidence',
        _markdown(comparisons.loc[comparisons.period.eq(headline)] if not comparisons.empty else comparisons,
                  ['strategy', 'comparator', 'complete_months', 'cagr_difference_pp', 'drawdown_improvement_pp', 'mean_difference_ci_lower', 'mean_difference_ci_upper']),
        'Three primary managed-versus-baseline tests use Bonferroni-adjusted 98.333% two-sided circular-block intervals. Secondary tests use 95%; intervals describe mean monthly differences. All results remain retrospective and assumption-dependent.',
        '## Costs, cash and implementation',
        _markdown(tables['implementation_summary'].loc[tables['implementation_summary'].period.eq(headline)],
                  ['portfolio', 'cost_addback_cagr_gap_pp', 'annual_one_way_turnover', 'mean_cash_weight',
                   'mean_risk_reserved_cash_weight', 'mean_absolute_open_equity_tracking_gap', 'rf_unavailable_sessions'],
                  ['mean_cash_weight', 'mean_risk_reserved_cash_weight', 'mean_absolute_open_equity_tracking_gap']),
        '## Protection and opportunity cost',
        _markdown(mechanism_summary.loc[mechanism_summary.period.eq(headline)] if not mechanism_summary.empty else mechanism_summary,
                  ['portfolio', 'evaluated_outcomes', 'mean_avoided_loss', 'mean_missed_upside', 'mean_frozen_basket_return_difference'],
                  ['mean_avoided_loss', 'mean_missed_upside', 'mean_frozen_basket_return_difference']),
        '## What helped and what hurt',
        'Use frozen_basket_mechanism_summary to compare avoided losses with missed upside using applied close signals and subsequent open-to-open frozen-basket outcomes. This is a descriptive mechanism check, not executed portfolio PnL or causal alpha. Proxy outcomes are identified, and longer horizons overlap.',
        'Use implementation_summary for fees, turnover, planned risk cash, signed execution tracking gaps and RF outages. Cost addback uses the same executed holdings; it is not a second costless strategy. Repeated retry demand is not distinct lost investment.',
        'Industry and stock contribution tables reconcile booked PnL. Nominal CNY contributions and summed daily return contributions are not compounded alpha. Drawdown industry drivers divide booked peak-to-trough PnL by actual peak NAV.',
        'All recovered and unrecovered drawdown episodes appear in drawdown_episodes. Completed-recovery averages condition on recovery; unrecovered episodes remain visible rather than receiving a false recovery date.',
        'Static controls have predeclared exposure budgets. Compare them before crediting forecasts for a drawdown reduction obtainable by holding less equity.',
        'The legacy C01 bridge measures shared-signal target/execution-policy differences versus the original run. It is distinct from risk-overlay results.',
        'Risk forecasts use an independent reference basket, without managed-NAV feedback. Forecast calibration and fit audits retain separate forward-outcome evaluation. Historical financial vintages, missing authoritative trading-status inputs and adjusted-unit accounting remain limitations.',
    ]
    if 'common_forecast' not in periods:
        readout.append('**No forecast-ready execution date exists. Risk models have not reached a common evaluable start; full-history fallback results cannot establish forecast value.**')
    report = folder / 'results_readout.md'
    report.write_text('\n\n'.join(readout) + '\n', encoding='utf-8')
    paths['readout'] = str(report)
    atomic_json(folder / 'analysis_manifest.json', {'periods': periods, 'tables': paths, 'charts': charts,
                'common_period_policy': 'First both-ready execution date; retain all subsequent outages/fallbacks',
                'accounting_pass': bool(reconciliation.reconciliation_pass.all())})
    return {'tables': tables, 'paths': paths, 'charts': charts, 'report': str(report)}
