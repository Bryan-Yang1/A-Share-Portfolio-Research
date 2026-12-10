"""Attribute the frozen funded RF book without changing its execution ledger."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from risk_control.expected_shortfall.index_data import _date_expression
from portfolio_execution.equity_simulator.core.cache import atomic_json


COMPONENTS = [
    'market', 'industry_allocation', 'stock_selection', 'unmapped_stock',
    'cash', 'interval_alignment', 'terminal', 'trading_cost',
]
UNCLASSIFIED = 'UNCLASSIFIED'
_STOCK_COLUMNS = ['trade_date', 'ts_code', 'begin_value', 'end_value',
                  'overnight_pnl', 'intraday_pnl', 'terminal_pnl', 'costs_cash']
_DRIVER_COLUMNS = ['overnight_pnl', 'intraday_pnl', 'terminal_pnl', 'trading_cost_pnl']


def benchmark_daily(inputs, cfg):
    """Read exact CNY index observations on the frozen stock calendar."""
    settings = cfg['drawdown']
    primary = settings.get('benchmark', '000300.SH')
    sensitivity = settings.get('sensitivity_benchmark_code', '000985.CSI')
    codes = list(dict.fromkeys(code for code in (primary, sensitivity) if code))
    root = Path(cfg['paths']['workspace']) / settings.get('benchmark_path', 'index_daily')
    sources = [root] if root.is_file() else sorted(root.rglob('*.parquet'))
    if not sources:
        raise FileNotFoundError(f'No daily benchmark parquet files under {root}')
    quotes = (pl.scan_parquet(sources, hive_partitioning=False)
              .filter(pl.col('ts_code').is_in(codes))
              .select('ts_code', _date_expression(), 'open', 'close')
              .collect().to_pandas())
    quotes['_date'] = pd.to_datetime(quotes['_date'])
    if quotes['_date'].isna().any() or quotes.duplicated(['_date', 'ts_code']).any():
        raise ValueError('Daily index observations contain duplicate keys or invalid dates')
    observed = quotes[['open', 'close']].to_numpy(dtype=float)
    if ((~np.isnan(observed)) & ((~np.isfinite(observed)) | (observed <= 0))).any():
        raise ValueError('Observed index levels must be positive and finite')
    calendar = pd.DatetimeIndex(inputs['data']['calendar'], name='trade_date')
    frame = pd.DataFrame(index=calendar)
    for code, prefix in [(primary, 'market'), (sensitivity, 'sensitivity_market')]:
        if not code:
            continue
        series = quotes.loc[quotes.ts_code.eq(code)].set_index('_date').reindex(calendar)
        if series['close'].notna().sum() == 0:
            raise ValueError(f'Benchmark {code} has no data on the stock calendar')
        opening, close = series['open'], series['close']
        frame[f'{prefix}_open'] = opening
        frame[f'{prefix}_close'] = close
        frame[f'{prefix}_return'] = close / close.shift() - 1
        frame[f'{prefix}_overnight_return'] = opening / close.shift() - 1
        frame[f'{prefix}_intraday_return'] = close / opening - 1
    return frame


def date_effective_industry(rows, membership, *, date_col='trade_date'):
    """Map each stock to the effective classification on a stated session."""
    if rows.empty:
        return pd.Series(index=rows.index, dtype='string')
    left = pd.DataFrame({'ts_code': rows['ts_code'].astype(str).to_numpy(),
                         'as_of_date': pd.to_datetime(rows[date_col]).to_numpy(),
                         'row': np.arange(len(rows))})
    if left.as_of_date.isna().any():
        raise ValueError('An industry attribution row has no valid session')
    right = membership[['ts_code', 'index_code', 'start_date', 'end_date']].copy()
    right['ts_code'] = right['ts_code'].astype(str)
    right['start_date'] = pd.to_datetime(right['start_date'])
    right['end_date'] = pd.to_datetime(right['end_date'])
    matches = pd.merge_asof(left.sort_values('as_of_date'), right.sort_values('start_date'),
                            left_on='as_of_date', right_on='start_date', by='ts_code', direction='backward')
    known = matches.end_date.isna() | matches.as_of_date.lt(matches.end_date)
    labels = matches.index_code.where(known).fillna(UNCLASSIFIED)
    return pd.Series(labels.iloc[np.argsort(matches.row.to_numpy())].array, index=rows.index, dtype='string')


def _industry_leg_returns(data):
    calendar = pd.DatetimeIndex(data['calendar'])
    closing = data['industry']['close'].reindex(calendar)
    opening = data['industry']['open'].reindex(index=calendar, columns=closing.columns)
    return opening / closing.shift() - 1, closing / opening - 1


def _lookup_return(panel, dates, codes):
    date_positions = panel.index.get_indexer(dates)
    code_positions = panel.columns.get_indexer(codes)
    found = (date_positions >= 0) & (code_positions >= 0)
    result = np.full(len(dates), np.nan)
    result[found] = panel.to_numpy()[date_positions[found], code_positions[found]]
    return result


def _assign_stock_legs(stock, previous_session, data, industry_overnight, industry_intraday):
    prior_date = stock.trade_date.map(previous_session)
    stock['overnight_industry'] = date_effective_industry(
        stock.assign(prior_date=prior_date), data['membership'], date_col='prior_date')
    stock['intraday_industry'] = date_effective_industry(stock, data['membership'])
    stock['open_value'] = stock.end_value - stock.intraday_pnl
    if stock.open_value.min() < -1e-6:
        raise ValueError('The end value and intraday P&L imply a negative opening value')
    legs = []
    for leg, value, returns in [('overnight', 'begin_value', industry_overnight),
                                ('intraday', 'open_value', industry_intraday)]:
        block = stock[['trade_date', 'ts_code', f'{leg}_industry', value, f'{leg}_pnl']].rename(columns={
            f'{leg}_industry': 'index_code', value: 'capital', f'{leg}_pnl': 'stock_pnl'})
        block['industry_return'] = _lookup_return(returns, block.trade_date, block.index_code)
        block['covered'] = np.isfinite(block.industry_return)
        block['leg'] = leg
        legs.append(block)
    return pd.concat(legs, ignore_index=True)


def _daily_bridge(daily, legs, benchmark, prefix):
    market = benchmark.reindex(daily.index)
    gap, intraday = (market[f'{prefix}_{leg}_return'] for leg in ('overnight', 'intraday'))
    close = market[f'{prefix}_return']
    if not np.isfinite(np.column_stack([gap, intraday, close])).all():
        missing = market.index[~np.isfinite(np.column_stack([gap, intraday, close])).all(axis=1)]
        raise ValueError(f'{prefix} benchmark lacks complete open/close support on {len(missing)} RF sessions')

    nav = daily.nav_start
    result = pd.DataFrame(index=daily.index)
    result['market'] = close
    result[['industry_allocation', 'stock_selection', 'unmapped_stock']] = 0.0
    for leg, market_return in [('overnight', gap), ('intraday', intraday)]:
        block = legs.loc[legs.leg.eq(leg)].copy()
        true_market_pnl = block.capital * block.trade_date.map(market_return)
        industry_pnl = block.capital * block.industry_return
        covered = block.covered
        block['industry_allocation'] = (industry_pnl - true_market_pnl).where(covered, 0.0)
        block['stock_selection'] = (block.stock_pnl - industry_pnl).where(covered, 0.0)
        block['unmapped_stock'] = (block.stock_pnl - true_market_pnl).where(~covered, 0.0)
        block['unclassified_capital'] = block.capital.where(block.index_code.eq(UNCLASSIFIED), 0.0)
        block['missing_industry_return_capital'] = block.capital.where(
            ~covered & block.index_code.ne(UNCLASSIFIED), 0.0)
        fields = ['capital', 'stock_pnl', 'industry_allocation', 'stock_selection', 'unmapped_stock',
                  'unclassified_capital', 'missing_industry_return_capital']
        sums = block.groupby('trade_date')[fields].sum().reindex(daily.index, fill_value=0.0)
        for component in ['industry_allocation', 'stock_selection', 'unmapped_stock']:
            result[component] += sums[component] / nav
        result[f'{leg}_equity_weight_nav_start'] = sums.capital / nav
        result[f'{leg}_unclassified_weight_nav_start'] = sums.unclassified_capital / nav
        result[f'{leg}_industry_quote_gap_weight_nav_start'] = sums.missing_industry_return_capital / nav
        result[f'{leg}_equity_pnl_reconciliation'] = (sums.stock_pnl - daily[f'{leg}_pnl']) / nav

    opening_cash = daily.cash / nav
    opening_equity = result.intraday_equity_weight_nav_start
    prior_cash = 1.0 - result.overnight_equity_weight_nav_start
    interest = daily.cash_interest / nav
    result['cash'] = interest - prior_cash * gap - opening_cash * intraday
    # Intraday weights are over prior portfolio NAV, while the standalone index
    # compounds the intraday leg over its own post-gap value.
    result['interval_alignment'] = (opening_equity + opening_cash - (1.0 + gap)) * intraday
    result['terminal'] = daily.terminal_pnl / nav
    result['trading_cost'] = -daily.costs_cash / nav
    result['net_return'] = daily.net_return
    result['reconciliation_error'] = result[COMPONENTS].sum(axis=1) - result.net_return
    checks = ['reconciliation_error', 'overnight_equity_pnl_reconciliation', 'intraday_equity_pnl_reconciliation']
    if result[checks].abs().max().max() > 1e-8:
        raise AssertionError(f'{prefix} daily attribution fails funded NAV reconciliation: {result[checks].abs().max().to_dict()}')
    return result


def _link(block, nav_start):
    """Geometrically link arithmetic returns using each day's opening wealth."""
    if block.empty:
        return dict.fromkeys([*COMPONENTS, 'net_return', 'benchmark_compounded_return', 'reconciliation_error'], np.nan)
    values = block[COMPONENTS].mul(nav_start / nav_start.iloc[0], axis=0).sum().to_dict()
    values['net_return'] = (1 + block.net_return).prod() - 1
    values['benchmark_compounded_return'] = (1 + block.market).prod() - 1
    values['reconciliation_error'] = sum(values[c] for c in COMPONENTS) - values['net_return']
    if abs(values['reconciliation_error']) > 1e-8:
        raise AssertionError('Cumulative attribution failed geometric linking')
    return values


def _phase_rows(bridge, daily, windows):
    rows = []
    for window in windows.to_dict('records'):
        selected = bridge.loc[window['start_date']:window['end_date']]
        values = _link(selected, daily.nav_start.reindex(selected.index))
        rows.append({**window, 'sessions': len(selected), **values})
    return pd.DataFrame(rows)


def _driver_inputs(stock):
    stock['trading_cost_pnl'] = -stock.costs_cash
    overnight = stock[['trade_date', 'overnight_industry', 'overnight_pnl']].rename(
        columns={'overnight_industry': 'index_code'})
    day = stock[['trade_date', 'intraday_industry', 'intraday_pnl', 'terminal_pnl', 'trading_cost_pnl']].rename(
        columns={'intraday_industry': 'index_code'})
    return {'stock': ('ts_code', stock), 'industry': ('index_code', pd.concat([overnight, day], ignore_index=True))}


def _save_drivers(parts, key, windows, daily):
    records = []
    for position, slices in parts.items():
        window = windows.iloc[position].to_dict()
        start = daily.loc[window['start_date']:window['end_date'], 'nav_start']
        if start.empty or (key == 'ts_code' and not slices):
            continue
        aggregate = pd.DataFrame(columns=_DRIVER_COLUMNS, dtype=float)
        if slices:
            aggregate = pd.concat(slices).groupby(level=0).sum() / start.iloc[0]
        aggregate.columns = [field.removesuffix('_pnl') + '_contribution' for field in aggregate.columns]
        total = float(aggregate.sum().sum())
        cash = daily.loc[start.index, 'cash_interest'].sum() / start.iloc[0]
        net = daily.loc[start.index, 'nav'].iloc[-1] / start.iloc[0] - 1
        if abs(total + cash - net) > 1e-8:
            raise AssertionError(f'{key} event contributions fail to reconcile to funded NAV')
        aggregate['net_contribution'] = aggregate.sum(axis=1)
        if key == 'index_code':
            aggregate.loc['CASH', 'cash_interest_contribution'] = cash
            aggregate.loc['CASH', 'net_contribution'] = cash
            aggregate = aggregate.fillna(0.0)
        records.append(aggregate.rename_axis(key).reset_index().assign(**window))
    if not records:
        return pd.DataFrame(columns=[*windows.columns, key, 'net_contribution'])
    return (pd.concat(records, ignore_index=True)
            .sort_values(['episode_id', 'phase', 'net_contribution'], kind='stable'))


def _figures(monthly, phases, output):
    import matplotlib.pyplot as plt

    focus = phases.loc[phases['is_focus']] if 'is_focus' in phases else phases
    cols = ['market', 'industry_allocation', 'stock_selection', 'cash',
            'unmapped_stock', 'interval_alignment', 'terminal', 'trading_cost']
    labels = ['Market', 'Industry allocation', 'Stock selection', 'Cash effect',
              'Unmapped stock', 'Open/close alignment', 'Terminal', 'Costs']
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), layout='constrained')
    start, end = ('2014-01', '2017-12')
    focus_months = monthly.loc[monthly.month.between(start, end)].set_index('month')
    if focus_months.empty:
        focus_months = monthly.set_index('month')
    focus_months[cols].mul(100).set_axis(labels, axis=1).plot.bar(stacked=True, ax=axes[0], width=.85, legend=False)
    axes[0].set_title('Monthly funded RF attribution, 2014–2017')
    axes[0].set_ylabel('Contribution (percentage points)')
    axes[0].set_xlabel('')
    axes[0].set_xticks(range(0, len(focus_months), 3), focus_months.index[::3], rotation=45)
    if not focus.empty:
        display_phases = focus.set_index('phase')[cols].mul(100).set_axis(labels, axis=1)
        display_phases.index = display_phases.index.str.replace('_', ' ').str.wrap(21)
        display_phases.plot.bar(stacked=True, ax=axes[1], width=.7, legend=False)
        axes[1].set_title('Linked attribution by focal drawdown phase')
        axes[1].set_ylabel('Contribution (percentage points)')
        axes[1].set_xlabel('')
        axes[1].tick_params(axis='x', labelrotation=0)
    for axis in axes:
        axis.axhline(0, color='0.35', linewidth=.7)
    axes[0].legend(ncols=4, fontsize=8, loc='lower center', bbox_to_anchor=(.5, 1.09), frameon=False)
    fig.savefig(output / 'attribution.png', dpi=150)
    plt.close(fig)


def run_attribution(inputs, cfg, run_dir, windows, *, benchmark=None):
    """Write exact funded attribution and loss drivers for the requested windows."""
    output = Path(run_dir) / 'attribution'
    output.mkdir(parents=True, exist_ok=True)
    source = Path(cfg['drawdown']['source_run'])
    saved_ledgers = inputs.get('baseline_ledgers')
    if saved_ledgers is None:
        paths = (source / 'portfolio_ledgers' / 'stock_pnl' / 'portfolio=RF_BASE').glob('year=*/*.parquet')
    else:
        paths = map(Path, saved_ledgers['stock_pnl'].paths)
    stock_paths = {path.stem: path for path in paths}
    daily = inputs['saved_daily'].set_index('trade_date').sort_index()
    data = inputs['data']
    calendar = pd.DatetimeIndex(data['calendar'])
    previous_session = pd.Series(calendar, index=calendar).shift()
    if benchmark is None:
        benchmark = benchmark_daily(inputs, cfg)
    industry_overnight, industry_intraday = _industry_leg_returns(data)
    bridges, alternatives = [], []
    drivers = {kind: {i: [] for i in range(len(windows))} for kind in ('stock', 'industry')}
    for month, block in daily.groupby(daily.index.to_period('M'), sort=True):
        file = stock_paths.get(str(month))
        if file is not None:
            stock = pl.read_parquet(file, columns=_STOCK_COLUMNS).to_pandas()
            stock = stock.loc[stock.trade_date.isin(block.index)].copy()
        elif block.stock_count.max() == 0 and block[['overnight_pnl', 'intraday_pnl', 'terminal_pnl', 'costs_cash']].eq(0).all().all():
            stock = pd.DataFrame({name: pd.Series(dtype='float64') for name in _STOCK_COLUMNS})
            stock['trade_date'] = pd.Series(dtype='datetime64[ns]')
            stock['ts_code'] = pd.Series(dtype='string')
        else:
            raise FileNotFoundError(f'Missing frozen funded RF stock-P&L ledger for {month}')
        if stock.duplicated(['trade_date', 'ts_code']).any():
            raise ValueError(f'RF stock-P&L ledger has duplicate stock/session keys: {file}')
        sums = stock.groupby('trade_date')[['end_value', 'terminal_pnl', 'costs_cash']].sum().reindex(block.index, fill_value=0.0)
        expected = block[['terminal_pnl', 'costs_cash']].assign(end_value=block.nav - block.cash)[sums.columns]
        if ((sums - expected).abs().div(block.nav_start, axis=0).max().max() > 1e-8):
            raise AssertionError(f'{month} stock ledger values fail funded NAV reconciliation')
        legs = _assign_stock_legs(stock, previous_session, data, industry_overnight, industry_intraday)
        bridges.append(_daily_bridge(block, legs, benchmark, 'market'))
        if 'sensitivity_market_return' in benchmark:
            alternatives.append(_daily_bridge(block, legs, benchmark, 'sensitivity_market'))
        for name, (key, details) in _driver_inputs(stock).items():
            for position, window in enumerate(windows.itertuples(index=False)):
                if window.start_date > block.index[-1] or window.end_date < block.index[0]:
                    continue
                subset = details.loc[details.trade_date.between(window.start_date, window.end_date)]
                if not subset.empty:
                    drivers[name][position].append(subset.groupby(key)[_DRIVER_COLUMNS].sum())

    bridge = pd.concat(bridges).rename_axis('trade_date')
    monthly_rows = []
    for month, block in bridge.groupby(bridge.index.to_period('M'), sort=True):
        monthly_rows.append({'month': str(month), 'sessions': len(block),
                             **_link(block, daily.loc[block.index, 'nav_start'])})
    monthly = pd.DataFrame(monthly_rows)
    phases = _phase_rows(bridge, daily, windows)
    coverage_cols = [col for col in bridge if col.endswith('_weight_nav_start') or col.endswith('_reconciliation')]
    coverage = bridge[coverage_cols + ['reconciliation_error']].copy()
    actual_stock = _save_drivers(drivers['stock'], 'ts_code', windows, daily)
    actual_industry = _save_drivers(drivers['industry'], 'index_code', windows, daily)
    sensitivity_phases = _phase_rows(pd.concat(alternatives), daily, windows) if alternatives else pd.DataFrame()
    tables = {'daily': bridge, 'monthly': monthly, 'phases': phases, 'coverage': coverage,
              'stock_contributions': actual_stock, 'industry_contributions': actual_industry,
              'sensitivity_phases': sensitivity_phases}
    for name, table in tables.items():
        table.to_csv(output / f'{name}.csv', index=name in {'daily', 'coverage'})
    benchmark.loc[daily.index].to_csv(output / 'benchmark_daily.csv')
    settings = cfg['drawdown']
    atomic_json(output / 'methodology.json', {
        'market_benchmark': settings.get('benchmark', '000300.SH'),
        'sensitivity_market_benchmark': settings.get('sensitivity_benchmark_code', '000985.CSI'),
        'benchmark_basis': ('CNY price indices for the market and CITIC industries. '
                            'HFQ stock marks follow the original adjusted-price ledger. Dividend conventions may differ.'),
        'stock_legs': ('Overnight uses previous-close holdings; intraday uses post-execution opening holdings. '
                       'Both are scaled by previous-close portfolio NAV.'),
        'industry_labels': ('Previous-session effective industry for overnight P&L and same-session effective industry '
                            'for intraday P&L. The historical dates are effective dates; announcement vintages are unverified.'),
        'unmapped_stock': 'Stock P&L relative to market for legs lacking a dated industry label or industry index quote.',
        'cash': 'Interest and forgone market P&L on actual cash during each return leg.',
        'interval_alignment': 'Market intraday return applied to the difference in post-gap portfolio and market wealth.',
        'linking': ('Multiply each arithmetic daily component by daily NAV start divided by phase NAV start. '
                    'The market component is a linked attribution term. Standalone market wealth compounds its own returns.'),
        'loss_drivers': ('Actual stock and industry P&L includes trading costs and terminal effects. '
                         'Cash interest is a separate CASH industry row.'),
    })
    if cfg['drawdown'].get('make_charts', True):
        _figures(monthly, phases, output)
    return tables
