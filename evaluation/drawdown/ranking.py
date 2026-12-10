"""Diagnose the frozen V2 scores on their original forward-return windows."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.panels import MonthlyPanel, read_months
from portfolio_execution.equity_simulator.core.portfolio import _market_array
from portfolio_execution.grouped_books.grouping import KEYS, load_scoreable_pool


_FACTORS = {
    'F02': 'book_to_market',
    'F11': 'liabilities_to_assets',
    'F28': 'momentum_126',
    'F33': 'mean_turnover_21',
}
_BASE_EXPOSURES = ('beta_60', 'volatility_60', 'market_cap_cny', 'adv_cny')
_EXACT_OPEN = 'exact_adjusted_open_proxy'
_OUTCOME_FIELDS = [*KEYS, 'index_code', 'target_entry_at', 'target_exit_at', 'label_available_at',
                   'forward_return', 'return_status', 'is_outcome_assumption',
                   'cohort_passed', 'cohort_outcome_coverage']
_IC_FIELDS = ('raw_rank_ic', 'industry_relative_rank_ic', 'mean_within_industry_rank_ic',
              'exact_open_raw_rank_ic', 'exact_open_industry_relative_rank_ic',
              'exact_open_mean_within_industry_rank_ic')


def _positive_return(history, entry, exit):
    levels = history.reindex([entry, exit])
    return levels.iloc[1].where(levels.iloc[1].gt(0)) / levels.iloc[0].where(levels.iloc[0].gt(0)) - 1


def _spearman(score, outcome, minimum):
    valid = np.isfinite(score) & np.isfinite(outcome)
    x, y = score[valid], outcome[valid]
    if len(x) < minimum or x.nunique() < 2 or y.nunique() < 2:
        return np.nan
    return x.rank().corr(y.rank())


def _score_deciles(pool):
    """Decile 10 is highest. Freeze membership before seeing the outcomes."""
    ordered = pool.sort_values(['score', 'ts_code'], ascending=[False, True], kind='stable').copy()
    ordered['score_decile'] = 10 - (np.arange(len(ordered)) * 10 // len(ordered))
    return ordered


def _trailing_risk(prices, benchmark_returns, date_index, positions):
    """Use only consecutive observed adjusted closes through the formation close."""
    price_block = prices[max(0, date_index - 60):date_index + 1, positions]
    level_valid = np.isfinite(price_block) & (price_block > 0)
    returns = np.full((len(price_block) - 1, len(positions)), np.nan)
    np.divide(price_block[1:], price_block[:-1], out=returns,
              where=level_valid[1:] & level_valid[:-1])
    returns -= 1
    market = benchmark_returns[max(1, date_index - 59):date_index + 1, None]
    paired = np.isfinite(returns) & np.isfinite(market)
    n_pairs = paired.sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        market_mean = np.where(paired, market, 0).sum(axis=0) / n_pairs
        stock_mean = np.where(paired, returns, 0).sum(axis=0) / n_pairs
        market_centered = np.where(paired, market - market_mean, 0)
        stock_centered = np.where(paired, returns - stock_mean, 0)
        beta = (market_centered * stock_centered).sum(axis=0) / (market_centered ** 2).sum(axis=0)
        n_quotes = np.isfinite(returns).sum(axis=0)
        average = np.where(np.isfinite(returns), returns, 0).sum(axis=0) / n_quotes
        annual_volatility = np.sqrt(252 * np.nansum((returns - average) ** 2, axis=0) / (n_quotes - 1))
    return pd.DataFrame({'beta_60': np.where(n_pairs >= 45, beta, np.nan),
                         'volatility_60': np.where(n_quotes >= 45, annual_volatility, np.nan),
                         'beta_60_pairs': n_pairs, 'volatility_60_returns': n_quotes})


def _attach_outcomes(pool, labels, row, portfolio_end, market_open, industry_open):
    labels['formation_date'] = pd.to_datetime(labels['formation_date']).dt.normalize()
    labels['ts_code'] = labels['ts_code'].astype(str)
    for field in ('target_entry_at', 'target_exit_at', 'label_available_at'):
        labels[field] = pd.to_datetime(labels[field], errors='raise')
    targets = labels[['target_entry_at', 'target_exit_at']].drop_duplicates()
    if len(targets) != 1:
        raise ValueError(f'Expected one saved outcome interval at {row.formation_date.date()}')
    entry_at, exit_at = targets.iloc[0]
    if pd.isna(entry_at) or entry_at.normalize() != row.execution_date:
        raise ValueError(f'RF outcome clock differs from saved V2 execution at {row.formation_date.date()}')
    block = pool.merge(labels.rename(columns={'index_code': 'label_industry'}), on=KEYS,
                       how='left', validate='one_to_one', indicator=True)
    if not block['_merge'].eq('both').all() or not block.index_code.eq(block.label_industry).all():
        raise ValueError(f'Saved labels and scoreable stocks disagree at {row.formation_date.date()}')
    complete = pd.notna(exit_at) and exit_at <= portfolio_end
    observable = complete & block.label_available_at.le(portfolio_end) & np.isfinite(block.forward_return)
    entry = entry_at.normalize()
    exit = exit_at.normalize() if pd.notna(exit_at) else pd.NaT
    block['observed_return'] = block.forward_return.where(observable)
    block['exact_open_return'] = block.observed_return.where(block.return_status.eq(_EXACT_OPEN))
    market_return = np.nan
    block['industry_return'] = np.nan
    if complete:
        market_return = float(_positive_return(market_open.to_frame(), entry, exit).iloc[0])
        block['industry_return'] = block.index_code.map(_positive_return(industry_open, entry, exit))
    block['industry_relative_return'] = block.observed_return - block.industry_return
    block['exact_open_industry_relative_return'] = block.exact_open_return - block.industry_return
    block['market_relative_return'] = block.observed_return - market_return
    bounds = {'target_entry_at': entry_at, 'target_exit_at': exit_at, 'complete_horizon': complete,
              'market_return': market_return}
    return block, bounds


def _phase_overlap(monthly, calendar, windows):
    """Count intersecting sessions; assign focus phase by the largest overlap."""
    rows = []
    for row in monthly.loc[monthly.complete_horizon].itertuples(index=False):
        entry, exit = row.target_entry_at.normalize(), row.target_exit_at.normalize()
        sessions = calendar[calendar.slice_indexer(entry, exit)]
        for window in windows.itertuples(index=False):
            overlap = ((sessions >= window.start_date) & (sessions <= window.end_date)).sum()
            if overlap:
                rows.append({'formation_date': row.formation_date, 'episode_id': window.episode_id,
                             'phase': window.phase, 'is_focus': window.is_focus,
                             'window_kind': getattr(window, 'window_kind', 'primary'),
                             'overlap_sessions': int(overlap), 'holding_sessions': len(sessions),
                             'overlap_share': overlap / len(sessions)})
    columns = ['formation_date', 'episode_id', 'phase', 'is_focus', 'window_kind', 'overlap_sessions',
                'holding_sessions', 'overlap_share']
    return pd.DataFrame(rows, columns=columns)


def _summarize_month(block, formation, minimum, exposures):
    industry_rows, decile_rows, sector_rows, factor_rows = [], [], [], []
    for industry, stocks in block.groupby('index_code', sort=True):
        industry_rows.append({'formation_date': formation, 'index_code': industry, 'scoreable_stocks': len(stocks),
                              'observed_stocks': stocks.observed_return.count(),
                              'observed_mean_return': stocks.observed_return.mean(),
                              'industry_return': stocks.industry_return.iloc[0],
                              'rank_ic': _spearman(stocks.score, stocks.observed_return, minimum),
                              'exact_open_rank_ic': _spearman(stocks.score, stocks.exact_open_return, minimum)})
    market = block.market_relative_return
    for decile, stocks in block.groupby('score_decile', sort=True):
        decile_rows.append({'formation_date': formation, 'score_decile': decile, 'scoreable_stocks': len(stocks),
                            'observed_stocks': stocks.observed_return.count(),
                            'observed_coverage': stocks.observed_return.notna().mean(),
                            'exact_open_stocks': stocks.exact_open_return.count(),
                            'observed_mean_return': stocks.observed_return.mean(),
                            'exact_open_mean_return': stocks.exact_open_return.mean(),
                            'mean_industry_relative_return': stocks.industry_relative_return.mean(),
                            'mean_market_relative_return': market.loc[stocks.index].mean(),
                            'mean_score': stocks.score.mean(), 'mean_beta_60': stocks.beta_60.mean(),
                            'mean_volatility_60': stocks.volatility_60.mean(),
                            'mean_beta_60_pairs': stocks.beta_60_pairs.mean(),
                            'mean_volatility_60_returns': stocks.volatility_60_returns.mean()})
        for industry, group in stocks.groupby('index_code', sort=True):
            sector_rows.append({'formation_date': formation, 'score_decile': decile, 'index_code': industry,
                                'scoreable_stocks': len(group), 'share_of_decile': len(group) / len(stocks),
                                'observed_stocks': group.observed_return.count(),
                                'observed_mean_return': group.observed_return.mean(),
                                'mean_industry_relative_return': group.industry_relative_return.mean()})
        for feature in exposures:
            values = stocks[feature].where(np.isfinite(stocks[feature]))
            factor_rows.append({'formation_date': formation, 'score_decile': decile, 'exposure': feature,
                                'scoreable_stocks': len(stocks), 'available_stocks': values.count(),
                                'coverage': values.notna().mean(), 'median': values.median() if values.count() else np.nan,
                                'mean': values.mean()})
    industries = pd.DataFrame(industry_rows)
    deciles = pd.DataFrame(decile_rows).set_index('score_decile')
    top, bottom = deciles.loc[10], deciles.loc[1]
    observed = block.observed_return.notna()
    summary = {'observed_stocks': int(observed.sum()), 'observed_coverage': observed.mean(),
               'exact_open_stocks': block.exact_open_return.count(),
               'exact_open_coverage': block.exact_open_return.notna().mean(),
               'assumption_stocks': int((observed & block.is_outcome_assumption.eq(True)).sum()),
               'industry_relative_stocks': block.industry_relative_return.count(),
               'saved_cohort_qualified': bool(block.cohort_passed.iloc[0]),
               'saved_cohort_coverage': block.cohort_outcome_coverage.iloc[0],
               'raw_rank_ic': _spearman(block.score, block.observed_return, minimum),
               'industry_relative_rank_ic': _spearman(block.score, block.industry_relative_return, minimum),
               'mean_within_industry_rank_ic': industries.rank_ic.mean(),
               'within_industry_ic_count': industries.rank_ic.count(),
               'exact_open_raw_rank_ic': _spearman(block.score, block.exact_open_return, minimum),
               'exact_open_industry_relative_rank_ic': _spearman(block.score, block.exact_open_industry_relative_return, minimum),
               'exact_open_mean_within_industry_rank_ic': industries.exact_open_rank_ic.mean(),
               'top_decile_return': top.observed_mean_return, 'bottom_decile_return': bottom.observed_mean_return,
               'top_decile_market_relative_return': top.mean_market_relative_return,
               'top_minus_bottom_return': top.observed_mean_return - bottom.observed_mean_return}
    status = (block.groupby(['score_decile', 'return_status'], dropna=False)
              .agg(stocks=('ts_code', 'size'), observed_stocks=('observed_return', 'count'))
              .reset_index().assign(formation_date=formation))
    return summary, industries, decile_rows, sector_rows, factor_rows, status


def _plot_ranking(monthly, deciles, focus_year, windows, destination):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    focus = monthly.loc[monthly.execution_date.dt.year.between(focus_year - 1, focus_year + 2)]
    high_low = deciles.loc[deciles.score_decile.isin([1, 10])].merge(
        focus[['formation_date', 'execution_date']], on='formation_date', validate='many_to_one')
    figure, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True, layout='constrained')
    if 'window_kind' in windows:
        initial_decline = windows.loc[windows.is_focus & windows.phase.eq(f'{focus_year}_peak_to_local_trough')]
        for row in initial_decline.itertuples(index=False):
            for axis in axes:
                axis.axvspan(row.start_date, row.end_date, color='0.8', alpha=0.3, zorder=0)
    for name, label in [('raw_rank_ic', 'Raw'), ('industry_relative_rank_ic', 'Industry relative'),
                        ('mean_within_industry_rank_ic', 'Mean within industry')]:
        axes[0].plot(focus.execution_date, focus[name], label=label, linewidth=1.2)
    low_coverage = focus.loc[focus.saved_cohort_qualified.eq(False)]
    axes[0].scatter(low_coverage.execution_date, low_coverage.raw_rank_ic, facecolors='none',
                    edgecolors='black', label='Saved cohort failed coverage gate', zorder=4)
    axes[0].set_ylabel('Monthly rank IC')
    axes[0].legend(loc='best', ncol=2)
    axes[1].plot(focus.execution_date, focus.top_minus_bottom_return, label='Top minus bottom decile')
    axes[1].plot(focus.execution_date, focus.top_decile_market_relative_return, label='Top decile minus market')
    axes[1].set_ylabel('Return difference')
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(loc='best')
    for decile, name in [(10, 'Top decile'), (1, 'Bottom decile')]:
        group = high_low.loc[high_low.score_decile.eq(decile)].sort_values('execution_date')
        axes[2].plot(group.execution_date, group.mean_beta_60, label=name)
        axes[3].plot(group.execution_date, group.mean_volatility_60, label=name)
    axes[2].set_ylabel('Formation beta (60d)')
    axes[3].set_ylabel('Formation volatility (60d)')
    axes[3].yaxis.set_major_formatter(PercentFormatter(1))
    axes[3].set_xlabel('First execution session of forecast window')
    for axis in axes[:2]:
        axis.axhline(0, c='0.5', linewidth=0.8)
    for axis in axes[2:]:
        axis.legend(loc='best')
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    figure.suptitle('Frozen RF ranking during the drawdown review window')
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def run_ranking(inputs, cfg, run_dir, windows, benchmark):
    """Export monthly rank diagnostics without changing training or executing portfolios."""
    destination = Path(run_dir) / 'ranking'
    destination.mkdir(parents=True, exist_ok=True)
    source = Path(inputs['alpha_source_run'])
    manifest = source / 'models' / 'labels_and_outcomes_manifest.json'
    labels = MonthlyPanel.from_manifest(json.loads(manifest.read_text(encoding='utf-8')))
    alpha, raw_panel = inputs['alpha'], inputs['raw_panel']
    forecasts = alpha['predictions'].groupby('formation_date', sort=False)
    data = inputs['data']
    calendar = pd.DatetimeIndex(data['calendar'])
    codes = pd.Index(data['codes']).astype(str)
    market_open = benchmark.market_open
    industry_open = data['industry']['open']
    market_daily = benchmark.market_return.reindex(calendar).to_numpy(float)
    prices = _market_array(data, ['close_hfq_exact'], (len(calendar), len(codes)))
    portfolio_end = inputs['saved_daily'].trade_date.max().normalize() + pd.Timedelta(hours=16)
    schedule = inputs['baseline']['schedule'].sort_values('formation_date')
    minimum = max(3, int(cfg.get('diagnostics', {}).get('minimum_ic_stocks', 10)))
    require_all_scores = cfg.get('models', {}).get('fit_all_features_control', True)
    exposures = [field for field in _BASE_EXPOSURES if field in {'beta_60', 'volatility_60'} or field in raw_panel]
    factors = {field: label for field, label in _FACTORS.items() if field in raw_panel}
    monthly_rows, decile_rows, industry_rows, sector_rows, factor_rows, coverage_rows = [], [], [], [], [], []

    for row in schedule.itertuples(index=False):
        date = row.formation_date
        record = {'formation_date': date, 'execution_date': row.execution_date, 'refit_ready': row.success,
                  'scoreable_stocks': row.common_scoreable_stocks, 'complete_horizon': False}
        if not row.success:
            monthly_rows.append(record)
            continue
        pool = load_scoreable_pool(date, alpha['panel'], forecasts.get_group(date), raw_panel,
                                   require_all_scores=require_all_scores)
        if len(pool) != row.common_scoreable_stocks or len(pool) < 10:
            raise ValueError(f'V2 scoreable universe cannot form matched deciles at {date.date()}')
        extra_factors = [field for field in factors if field not in pool]
        if extra_factors:
            raw = read_months(raw_panel, date, columns=[*KEYS, *extra_factors])
            raw['formation_date'] = pd.to_datetime(raw['formation_date']).dt.normalize()
            raw['ts_code'] = raw['ts_code'].astype(str)
            pool = pool.merge(raw, on=KEYS, how='left', validate='one_to_one')
        pool = _score_deciles(pool.rename(columns=factors)).reset_index(drop=True)
        positions = codes.get_indexer(pool.ts_code)
        position = calendar.get_indexer([date])[0]
        if position < 1 or (positions < 0).any():
            raise ValueError(f'Risk history axes do not match the RF scores at {date.date()}')
        pool = pd.concat([pool, _trailing_risk(prices, market_daily, position, positions)], axis=1)
        actual = labels.read(date, columns=_OUTCOME_FIELDS)
        block, bounds = _attach_outcomes(pool, actual, row, portfolio_end, market_open, industry_open)
        summary, sector_ic, deciles, sectors, characteristics, coverage = _summarize_month(
            block, date, minimum, [*exposures, *factors.values()])
        monthly_rows.append({**record, **bounds, **summary})
        decile_rows.extend(deciles)
        industry_rows.append(sector_ic)
        factor_rows.extend(characteristics)
        sector_rows.extend(sectors)
        coverage_rows.append(coverage)

    if not decile_rows:
        raise ValueError('The saved V2 source contains no usable RF forecast windows')
    monthly = pd.DataFrame(monthly_rows)
    phase_overlap = _phase_overlap(monthly, calendar, windows)
    focus = (phase_overlap.loc[phase_overlap.is_focus & phase_overlap.window_kind.eq('primary')]
             .sort_values(['formation_date', 'overlap_sessions', 'phase'], ascending=[True, False, True])
             .drop_duplicates('formation_date').set_index('formation_date'))
    monthly['focus_phase'] = monthly.formation_date.map(focus.phase).fillna('outside_focus')
    monthly['focus_phase_overlap_share'] = monthly.formation_date.map(focus.overlap_share)
    phase_fields = [*_IC_FIELDS, 'observed_coverage', 'exact_open_coverage', 'top_decile_market_relative_return',
                    'top_minus_bottom_return']
    phase_ic = (monthly.loc[monthly.complete_horizon].groupby('focus_phase')[phase_fields]
                .agg(['mean', 'count']).rename_axis(columns=[None, None]))
    phase_ic.columns = ['_'.join(column) for column in phase_ic.columns]
    window_ic = (phase_overlap.merge(monthly[['formation_date', *phase_fields]], on='formation_date',
                                     validate='many_to_one')
                 .loc[lambda frame: frame.overlap_share.ge(0.5)]
                 .groupby(['episode_id', 'window_kind', 'phase', 'is_focus'])[phase_fields]
                 .agg(['mean', 'count']))
    window_ic.columns = ['_'.join(column) for column in window_ic.columns]
    tables = {
        'monthly_ic': monthly,
        'score_deciles': pd.DataFrame(decile_rows),
        'industry_ic': pd.concat(industry_rows, ignore_index=True),
        'decile_industry': pd.DataFrame(sector_rows),
        'decile_exposures': pd.DataFrame(factor_rows),
        'outcome_coverage': pd.concat(coverage_rows, ignore_index=True),
        'phase_overlap': phase_overlap,
        'phase_ic': phase_ic.reset_index(),
        'window_ic': window_ic.reset_index(),
    }
    for name, table in tables.items():
        if 'score_decile' in table.columns or name == 'industry_ic':
            table['focus_phase'] = table.formation_date.map(focus.phase).fillna('outside_focus')
        table.to_csv(destination / f'{name}.csv', index=False)

    method = {
        'outcome_source': str(manifest),
        'horizon': 'Saved V2 next open to the following rebalance open. Partial final horizons are excluded.',
        'market_and_sector': 'Price-index open to open for the same horizon and formation-time industry. '
                             'Vendor stock adjustment and index dividend treatment can differ.',
        'sample': 'V2 scoreable stocks. Deciles are fixed before reading outcomes; score ties use stock code.',
        'proxies': 'Observed estimates use exact adjusted opens plus the saved stale-exit and delisting assumptions. '
                   'Separate exact-open estimates exclude these assumptions. Both can omit unresolved names. '
                   'The legacy coverage gate is displayed and does not suppress observed estimates.',
        'decile_returns': 'Equal-weighted cross-sectional name outcomes, conditional on observed labels. '
                          'These are predictive diagnostics. Execution, cash, and costs are evaluated separately.',
        'exposures': 'Snapshot factors as of the formation close. Beta uses matched exact-close returns and '
                     'volatility uses exact-close stock returns, each with at least 45 observations in 60 sessions.',
        'phase': 'Focus phase maximizes trading-session overlap across primary phases including both endpoint '
                 'sessions. Ties use phase name. Full overlap counts are saved for each episode and phase. '
                 'Window summaries require at least half the holding sessions inside the window.',
    }
    (destination / 'method.json').write_text(json.dumps(method, indent=2), encoding='utf-8')
    figure = destination / 'rf_rank_diagnostics.png'
    _plot_ranking(monthly, tables['score_deciles'], int(cfg.get('drawdown', {}).get('focus_year', 2015)),
                  windows, figure)
    return {**tables, 'figure': figure, 'method': method}
