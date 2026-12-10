"""CI-free RF allocations and an independent, causal reference portfolio.

The reference book describes the unscaled RF basket used by every risk model.
It is deliberately independent of managed-candidate NAVs. Its ideal adjusted
units omit costs and liquidity constraints; the funded execution ledgers model
those effects separately. No strategy work occurs on import.
"""
from __future__ import annotations

from pathlib import Path
import os
import shutil
import uuid

import numpy as np
import pandas as pd

from .books import BOOK_COLUMNS, DailyBook, book_frame
from .core.cache import atomic_json, get_cache_context
from .core.panels import MonthlyPanel, read_months
from .core.portfolio import _calendar_and_codes, _industry_end, _market_array, _security_dates
from .core.storage import guard_working_memory, release_array_pages


TARGET_COLUMNS = (
    'portfolio', 'formation_date', 'execution_date', 'ts_code', 'index_code',
    'target_weight', 'score', 'score_source',
)


def _target_frame(records=()):
    frame = pd.DataFrame.from_records(records, columns=TARGET_COLUMNS)
    for column in ['portfolio', 'ts_code', 'index_code', 'score_source']:
        frame[column] = frame[column].astype('string')
    for column in ['formation_date', 'execution_date']:
        frame[column] = pd.to_datetime(frame[column])
    for column in ['target_weight', 'score']:
        frame[column] = frame[column].astype('float64')
    return frame


def _expose_partition(source, destination):
    """Expose a completed V2 cache file without materializing its rows."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() == destination.resolve():
        return destination
    temporary = destination.with_name(destination.name + '.part-' + uuid.uuid4().hex)
    try:
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def _target_settings(cfg):
    portfolio = cfg.get('portfolio', {})
    result = {
        'fraction': float(portfolio.get('stock_fraction_within_industry', 0.20)),
        'min_sector': int(portfolio.get('min_eligible_stocks_per_industry', 20)),
        'max_weight': float(portfolio.get('max_stock_target_weight', 0.05)),
        'lag': int(portfolio.get('execution_lag_sessions', 1)),
        'require_all_scores': bool(cfg.get('models', {}).get('fit_all_features_control', True)),
    }
    if not 0 < result['fraction'] <= 1 or not 0 < result['max_weight'] <= 1:
        raise ValueError('RF stock fraction and stock cap must be in (0,1]')
    if result['min_sector'] < 1 or result['lag'] < 1:
        raise ValueError('RF minimum industry size and execution lag must be positive')
    return result


def _normalize_dates(frame, column='formation_date'):
    frame[column] = pd.to_datetime(frame[column], errors='raise').dt.normalize()
    if frame[column].isna().any():
        raise ValueError(f'Null {column} in RF inputs')
    return frame


def build_alpha_targets(data, alpha_result, cfg, run_dir):
    """Freeze equal-industry-budget RF targets, without a CI or industry gate.

    The scoreable pool matches the frozen V1 C01 pool: eligible stocks with
    finite selected-feature RF scores, and finite all-feature scores when that
    matched control was fitted. Each covered industry keeps its 1/N budget.
    An undersized industry or capped position leaves its residual in cash.
    Failed RF attempts remain explicit schedule rows, with empty target files.
    """
    settings = _target_settings(cfg)
    calendar, codes = _calendar_and_codes(data)
    panel = alpha_result['panel']
    identity_columns = ['formation_date', 'ts_code', 'index_code', 'eligible']
    missing = set(identity_columns).difference(panel.columns)
    if missing:
        raise ValueError(f'RF panel lacks {sorted(missing)}')
    prediction_columns = ['formation_date', 'ts_code', 'score']
    if settings['require_all_scores']:
        prediction_columns.append('score_all_features')
    predictions = alpha_result['predictions']
    missing = set(prediction_columns).difference(predictions.columns)
    if missing:
        raise ValueError(f'RF forecasts lack {sorted(missing)}')
    predictions = _normalize_dates(predictions.loc[:, prediction_columns].copy())
    predictions['ts_code'] = predictions['ts_code'].astype(str)
    if predictions.duplicated(['formation_date', 'ts_code']).any():
        raise ValueError('Duplicate RF forecasts at a formation close')
    refits = _normalize_dates(alpha_result['refit_audit'].copy())
    if refits.duplicated('formation_date').any():
        raise ValueError('Duplicate RF refit attempts at a formation close')
    if 'success' not in refits:
        if 'status' not in refits:
            raise ValueError('RF refit audit requires success or status')
        refits['success'] = refits['status'].isin(['success', 'reused'])
    refits['success'] = refits['success'].fillna(False).astype(bool)
    industries = sorted(str(code) for code in data['industry']['close'].columns)
    if not industries or len(industries) != len(set(industries)):
        raise ValueError('Covered industry identifiers must be nonempty and unique')
    start = pd.Timestamp(cfg.get('run', {}).get('start_date', '2012-01-01')).normalize()
    endpoint = _industry_end(data)
    if cfg.get('run', {}).get('end_date'):
        endpoint = min(endpoint, pd.Timestamp(cfg['run']['end_date']).normalize())
    available_panel_dates = set(panel.months) if isinstance(panel, MonthlyPanel) else None
    cache = get_cache_context(cfg, 'targets_v2')
    paths, counts, decisions, schedule = {}, {}, [], []
    budget = 1.0 / len(industries)
    for record in refits.sort_values('formation_date').to_dict('records'):
        formation = pd.Timestamp(record['formation_date'])
        position = calendar.get_indexer([formation])[0]
        if position < 0:
            raise ValueError(f'RF formation is absent from the calendar: {formation:%Y-%m-%d}')
        execution_position = position + settings['lag']
        if execution_position >= len(calendar):
            continue
        execution = calendar[execution_position]
        if execution < start or execution > endpoint:
            continue
        if available_panel_dates is not None and formation not in available_panel_dates:
            month = pd.DataFrame(columns=identity_columns)
        else:
            month = read_months(panel, formation, columns=identity_columns)
        month = _normalize_dates(month)
        if month.duplicated(['formation_date', 'ts_code']).any():
            raise ValueError(f'Duplicate RF membership/feature identities at {formation:%Y-%m-%d}')
        month['ts_code'] = month['ts_code'].astype(str)
        forecasts = predictions.loc[predictions['formation_date'].eq(formation)]
        pool = month.merge(forecasts, on=['formation_date', 'ts_code'], how='left', validate='one_to_one')
        scoreable = pool['eligible'].fillna(False).astype(bool)
        for column in prediction_columns[2:]:
            pool[column] = pd.to_numeric(pool[column], errors='coerce')
            scoreable &= np.isfinite(pool[column])
        pool = pool.loc[scoreable].copy()
        pool['index_code'] = pool['index_code'].astype(str)
        if not pool['ts_code'].isin(codes).all():
            raise ValueError('A scoreable RF stock is absent from the price axis')
        if not pool['index_code'].isin(industries).all():
            raise ValueError('A scoreable RF stock has an uncovered industry')
        reason = '' if record['success'] else 'failed_refit'
        if not reason and pool.empty:
            reason = 'no_common_scoreable_stocks'
        target_records, cash_slots = [], 0
        for industry in industries:
            candidates = pool.loc[pool['index_code'].eq(industry)]
            number = len(candidates)
            target_count, target_weight = 0, 0.0
            if reason:
                status = 'skipped_' + reason
            elif number < settings['min_sector']:
                status = 'budget_in_cash_insufficient_stocks'
                cash_slots += 1
            else:
                status = 'selected'
                target_count = int(np.ceil(settings['fraction'] * number))
                selected = candidates.sort_values(
                    ['score', 'ts_code'], ascending=[False, True], kind='mergesort',
                ).head(target_count)
                target_weight = min(budget / target_count, settings['max_weight'])
                target_records.extend({
                    'portfolio': 'RF_BASE', 'formation_date': formation, 'execution_date': execution,
                    'ts_code': stock['ts_code'], 'index_code': industry, 'target_weight': target_weight,
                    'score': float(stock['score']), 'score_source': 'score',
                } for stock in selected.to_dict('records'))
            decisions.append({
                'portfolio': 'RF_BASE', 'formation_date': formation, 'execution_date': execution,
                'index_code': industry, 'industry_rule': 'equal_all_covered',
                'eligible_scoreable_stocks': number, 'target_stocks': target_count,
                'industry_budget': budget, 'invested_target_budget': target_count * target_weight,
                'residual_cash_budget': budget - target_count * target_weight, 'status': status,
            })
        target_frame = _target_frame(target_records)
        weight_sum = float(target_frame['target_weight'].sum())
        if weight_sum > 1 + 1e-10 or (target_frame['target_weight'] > settings['max_weight'] + 1e-10).any():
            raise AssertionError('RF target budget or stock-cap violation')
        key = f'targets-{formation:%Y-%m-%d}'
        cached_path = cache.save_frame(key, target_frame)
        destination = Path(run_dir) / 'alpha_targets' / f'month={formation:%Y-%m}' / 'part.parquet'
        paths[formation] = _expose_partition(cached_path, destination)
        counts[formation] = len(target_frame)
        schedule.append({
            'portfolio': 'RF_BASE', 'formation_date': formation, 'execution_date': execution,
            'success': not bool(reason), 'status': 'ready' if not reason else 'skipped',
            'reason': reason, 'common_scoreable_stocks': len(pool),
            'selected_industries': '|'.join(industries), 'target_stocks': len(target_frame),
            'target_weight_sum': weight_sum if not reason else np.nan,
            'target_cash_weight': 1 - weight_sum if not reason else np.nan,
            'cash_industry_slots': cash_slots,
        })
    schedule_frame = pd.DataFrame(schedule)
    if schedule_frame.empty:
        raise ValueError('No RF formation/execution dates fall within the configured run period')
    targets = MonthlyPanel(paths, counts, columns=TARGET_COLUMNS)
    decision_frame = pd.DataFrame(decisions)
    root = Path(run_dir)
    atomic_json(root / 'alpha_targets_manifest.json', targets.manifest())
    decision_frame.to_csv(root / 'alpha_target_decisions.csv', index=False)
    schedule_frame.to_csv(root / 'alpha_target_schedule.csv', index=False)
    return {'targets': targets, 'schedule': schedule_frame, 'decisions': decision_frame}


def _reference_arrays(data, shape):
    return {
        'open': _market_array(data, ['open_hfq'], shape),
        'mark_open': _market_array(data, ['mark_open_hfq'], shape),
        'mark_close': _market_array(data, ['mark_close_hfq', 'close_hfq'], shape),
    }


def _restore_state(record, size):
    state = {
        'units': np.asarray(record['units'], dtype=float),
        'last_close': np.asarray(record['last_close'], dtype=float),
        'nominal_targets': np.asarray(record['nominal_targets'], dtype=float),
        'sector': np.asarray(record['sector'], dtype=object),
        'terminal_done': np.asarray(record['terminal_done'], dtype=bool),
        'terminal_carry': np.asarray(record['terminal_carry'], dtype=float),
        'cash': float(record['cash']), 'previous_nav': float(record['previous_nav']),
        'previous_date': pd.Timestamp(record['previous_date']),
        'rf_formation': pd.Timestamp(record['rf_formation']) if record['rf_formation'] else pd.NaT,
        'last_success': pd.Timestamp(record['last_success']) if record['last_success'] else pd.NaT,
        'last_execution': pd.Timestamp(record['last_execution']) if record['last_execution'] else pd.NaT,
        'rf_available': bool(record['rf_available']),
    }
    for key in ['units', 'last_close', 'nominal_targets', 'sector', 'terminal_done', 'terminal_carry']:
        if state[key].shape != (size,):
            raise RuntimeError('Reference checkpoint price axis changed; initialize a fresh run')
    return state


def _serialize_state(state):
    record = {}
    for key, value in state.items():
        if isinstance(value, np.ndarray):
            record[key] = value.tolist()
        elif isinstance(value, pd.Timestamp) or value is pd.NaT:
            record[key] = None if pd.isna(value) else str(value)
        else:
            record[key] = value
    return record


def _load_nominal_targets(targets, formation, codes):
    rows = read_months(targets, formation, columns=['ts_code', 'index_code', 'target_weight'])
    positions = codes.get_indexer(rows['ts_code'].astype(str))
    if (positions < 0).any():
        raise ValueError('An RF target is absent from the reference price axis')
    return rows, positions


def _open_reference(state, record, targets, codes, open_marks, forbidden, skip_policy):
    """Apply a previously known RF schedule to ideal units at today's open."""
    if record is None:
        return
    opening_nav = state['cash'] + float(np.dot(state['units'], open_marks))
    if record['success']:
        rows, positions = _load_nominal_targets(targets, pd.Timestamp(record['formation_date']), codes)
        weights = np.zeros(len(codes), dtype=float)
        weights[positions] = rows['target_weight'].to_numpy(dtype=float)
        state['sector'][positions] = rows['index_code'].astype(str).to_numpy()
        state['nominal_targets'] = weights
        desired = np.divide(opening_nav * weights, open_marks, out=np.zeros(len(codes)), where=open_marks > 0)
        desired[forbidden] = 0.0
        state['units'] = desired
        state['cash'] = opening_nav - float(np.dot(desired, open_marks))
        state['last_execution'] = pd.Timestamp(record['execution_date'])
    elif skip_policy == 'reconcile_last_targets_sells_only':
        desired = np.divide(
            opening_nav * state['nominal_targets'], open_marks,
            out=np.zeros(len(codes)), where=open_marks > 0,
        )
        desired[forbidden] = 0.0
        reductions = np.maximum(state['units'] - desired, 0.0)
        state['units'] -= reductions
        state['cash'] += float(np.dot(reductions, open_marks))


def build_reference_book(data, alpha_targets, cfg, run_dir):
    """Build causal daily unscaled baskets and an ideal reference NAV.

    At a successful formation close the exported basket is the newly announced
    next-open allocation. That close's NAV still belongs to the existing book.
    The new ideal units are first valued using the opening prices when that
    execution date actually arrives. On all other closes, weights drift with
    frozen units and observed/carried marks. No future price enters a signal.

    Checkpoints commit one month at a time, including typed all-cash partitions
    and O(number-of-securities) state. They never store dense historical weights.
    """
    calendar, codes = _calendar_and_codes(data)
    settings = _target_settings(cfg)
    targets = alpha_targets['targets']
    schedule = _normalize_dates(alpha_targets['schedule'].copy())
    schedule['execution_date'] = pd.to_datetime(schedule['execution_date']).dt.normalize()
    schedule = schedule.sort_values('formation_date')
    if schedule.empty or schedule.duplicated('formation_date').any() or schedule.duplicated('execution_date').any():
        raise ValueError('Reference RF schedule must be nonempty with unique formation/execution dates')
    endpoint = _industry_end(data)
    if cfg.get('run', {}).get('end_date'):
        endpoint = min(endpoint, pd.Timestamp(cfg['run']['end_date']).normalize())
    valid_positions = np.flatnonzero(calendar <= endpoint)
    if not len(valid_positions):
        raise ValueError('No reference calendar remains before the configured endpoint')
    endpoint_position = int(valid_positions[-1])
    first = pd.Timestamp(schedule['formation_date'].min())
    first_position = calendar.get_indexer([first])[0]
    last_signal_position = endpoint_position - settings['lag']
    if first_position < 0 or first_position > last_signal_position:
        raise ValueError('No reference signal close has a valid subsequent execution date')
    positions = np.arange(first_position, last_signal_position + 1)
    dates = calendar[positions]
    size = len(codes)
    arrays = _reference_arrays(data, (len(calendar), size))
    delist_dates = _security_dates(data, codes)
    policy = cfg.get('portfolio', {}).get('terminal_policy', 'zero_on_delist')
    skip_policy = cfg.get('portfolio', {}).get('skipped_rebalance_policy', 'reconcile_last_targets_sells_only')
    if policy not in {'zero_on_delist', 'carry_last_mark'}:
        raise ValueError('Unsupported reference terminal policy')
    if skip_policy not in {'reconcile_last_targets_sells_only', 'retain_holdings_cancel_orders'}:
        raise ValueError('Unsupported reference failed-refit policy')
    cash_rate = float(cfg.get('portfolio', {}).get('cash_annual_rate', 0.0))
    if cash_rate <= -1:
        raise ValueError('Annual cash rate must exceed -1')
    by_formation = {pd.Timestamp(row['formation_date']): row for row in schedule.to_dict('records')}
    by_execution = {pd.Timestamp(row['execution_date']): row for row in schedule.to_dict('records')}
    state = {
        'units': np.zeros(size), 'last_close': np.zeros(size), 'nominal_targets': np.zeros(size),
        'sector': np.full(size, 'UNKNOWN', dtype=object), 'terminal_done': np.zeros(size, dtype=bool),
        'terminal_carry': np.zeros(size), 'cash': 1.0, 'previous_nav': 1.0,
        'previous_date': calendar[max(first_position - 1, 0)], 'rf_formation': pd.NaT,
        'last_success': pd.NaT, 'last_execution': pd.NaT, 'rf_available': False,
    }
    cache = get_cache_context(cfg, 'reference_v2')
    root = Path(run_dir) / 'reference'
    peak_targets = max(getattr(targets, 'row_counts', {None: size}).values(), default=0)
    components = {
        'reference_state_and_json_buffers': size * 192,
        'one_month_book_and_dataframe': min(size, max(1, peak_targets * 2)) * 31 * 320,
    }
    telemetry = guard_working_memory(
        cfg, sum(components.values()), 'V2 reference book month', components=components,
    )
    atomic_json(root / 'memory_preflight.json', telemetry)
    paths, row_counts, daily_parts = {}, {}, []
    monthly_periods = dates.to_period('M')
    use_checkpoints = bool(cfg.get('risk', {}).get('checkpoint_months', True))
    for month in monthly_periods.unique():
        month_positions = positions[monthly_periods == month]
        expected_dates = calendar[month_positions]
        key = f'{month}'
        checkpoint = cache.load_json('state-' + key) if use_checkpoints else None
        if checkpoint is not None:
            cached_dates = pd.DatetimeIndex(pd.to_datetime(checkpoint.get('signal_dates', [])))
            if not cached_dates.equals(expected_dates):
                raise RuntimeError('Reference checkpoint calendar differs; initialize a fresh configuration')
            cached_book = cache.load_frame('book-' + key)
            cached_daily = cache.load_frame('daily-' + key)
            if cached_book is None or cached_daily is None:
                raise RuntimeError('Reference checkpoint is incomplete; set runtime.force_rebuild=True')
            state = _restore_state(checkpoint['state'], size)
            book_count = len(cached_book)
            del cached_book
            daily_parts.append(cached_daily)
        else:
            book_records, daily_records = [], []
            for position in month_positions:
                date = calendar[position]
                previous_marks = state['last_close']
                known_open = np.asarray(arrays['mark_open'][position], dtype=float)
                opening = np.where(np.isfinite(known_open) & (known_open > 0), known_open, previous_marks)
                exact_open = np.asarray(arrays['open'][position], dtype=float)
                opening = np.where(np.isfinite(exact_open) & (exact_open > 0), exact_open, opening)
                known_close = np.asarray(arrays['mark_close'][position], dtype=float)
                closing = np.where(np.isfinite(known_close) & (known_close > 0), known_close, opening)
                terminal = (~pd.isna(delist_dates)) & (delist_dates <= date.to_datetime64())
                newly_terminal = terminal & ~state['terminal_done']
                if policy == 'zero_on_delist':
                    state['units'][newly_terminal] = 0.0
                else:
                    freeze = newly_terminal & (state['units'] > 0)
                    state['terminal_carry'][freeze] = np.where(
                        previous_marks[freeze] > 0, previous_marks[freeze], opening[freeze],
                    )
                    frozen = state['terminal_carry'] > 0
                    opening[frozen] = state['terminal_carry'][frozen]
                    closing[frozen] = state['terminal_carry'][frozen]
                state['terminal_done'] |= terminal
                state['cash'] *= (1 + cash_rate) ** ((date - state['previous_date']).days / 365.0)
                forbidden = terminal | state['terminal_done']
                _open_reference(state, by_execution.get(date), targets, codes, opening, forbidden, skip_policy)
                if ((state['units'] > 0) & ((closing <= 0) | ~np.isfinite(closing))).any():
                    raise AssertionError('A reference holding lacks a causal close valuation mark')
                values = state['units'] * closing
                nav = state['cash'] + float(values.sum())
                if not np.isfinite(nav) or nav <= 0 or state['cash'] < -1e-10:
                    raise AssertionError('Invalid reference NAV or negative unlevered cash balance')
                marked_weights = values / nav
                weights = marked_weights
                formation_record = by_formation.get(date)
                book_source = 'drifted_adjusted_units'
                if formation_record is not None:
                    state['rf_formation'] = date
                    state['rf_available'] = bool(formation_record['success'])
                    if state['rf_available']:
                        rows, target_positions = _load_nominal_targets(targets, date, codes)
                        weights = np.zeros(size)
                        weights[target_positions] = rows['target_weight'].to_numpy(dtype=float)
                        state['sector'][target_positions] = rows['index_code'].astype(str).to_numpy()
                        state['last_success'] = date
                        book_source = 'announced_future_open_targets'
                positive = np.flatnonzero(weights > 0)
                weight_sum = float(weights[positive].sum())
                if weight_sum > 1 + 1e-10 or (weights < -1e-12).any():
                    raise AssertionError('Reference portfolio violates its unlevered weight budget')
                book_records.extend({
                    'signal_date': date, 'ts_code': codes[index],
                    'index_code': str(state['sector'][index]), 'reference_weight': float(weights[index]),
                } for index in positive)
                daily_records.append({
                    'signal_date': date, 'execution_date': calendar[position + settings['lag']],
                    'rf_available': state['rf_available'], 'monthly_rebalance': formation_record is not None,
                    'rf_formation_date': state['rf_formation'],
                    'latest_successful_formation_date': state['last_success'],
                    'last_reference_execution_date': state['last_execution'],
                    'reference_equity_weight': weight_sum, 'reference_cash_weight': max(0.0, 1 - weight_sum),
                    'reference_marked_equity_weight': float(marked_weights.sum()),
                    'reference_marked_cash_weight': float(state['cash'] / nav),
                    'reference_nav': nav, 'reference_return': nav / state['previous_nav'] - 1,
                    'book_source': book_source, 'reference_holdings': len(positive),
                    'monthly_refit_reason': '' if formation_record is None else formation_record.get('reason', ''),
                })
                state['last_close'] = closing
                state['previous_nav'], state['previous_date'] = nav, date
            month_book = book_frame(book_records)
            month_daily = pd.DataFrame(daily_records)
            for column in ['signal_date', 'execution_date', 'rf_formation_date',
                           'latest_successful_formation_date', 'last_reference_execution_date']:
                month_daily[column] = pd.to_datetime(month_daily[column])
            cache.save_frame('book-' + key, month_book)
            cache.save_frame('daily-' + key, month_daily)
            cache.save_json('state-' + key, {
                'signal_dates': [str(date) for date in expected_dates], 'state': _serialize_state(state),
            })
            book_count = len(month_book)
            daily_parts.append(month_daily)
            del month_book, book_records, daily_records
        paths[month] = _expose_partition(
            cache.path('book-' + key, '.parquet'),
            root / 'book' / f'year={month.year:04d}' / f'month={month.month:02d}' / 'part.parquet',
        )
        row_counts[month] = book_count
        _expose_partition(
            cache.path('daily-' + key, '.parquet'),
            root / 'daily' / f'year={month.year:04d}' / f'month={month.month:02d}' / 'part.parquet',
        )
        atomic_json(root / 'checkpoints' / f'{month}.json', {
            'cache_identity': cache.identity, 'month': str(month), 'book_rows': book_count,
            'last_signal_date': str(expected_dates[-1]),
            'cache_state_path': str(cache.path('state-' + key, '.json')),
        })
        release_array_pages(arrays)
        print(f'Reference {month}: {len(expected_dates):,} signal closes saved', flush=True)
    daily = pd.concat(daily_parts, ignore_index=True)
    book = DailyBook(paths, row_counts, columns=BOOK_COLUMNS, signal_dates=daily['signal_date'], attrs={
        'construction': 'Independent ideal adjusted-return-unit RF reference; no managed NAV feedback',
        'monthly_signal_convention': 'New announced target basket at formation close; units change only on scheduled open',
        'intramonth_signal_convention': 'Fixed units drift through causal observed/carried close marks',
        'execution_assumptions': 'No fees or liquidity constraints; this book is a risk input, not an investable backtest',
        'terminal_policy': policy, 'failed_refit_policy': skip_policy,
        'external_terminal_settlements': 'Reference omits optional post-delisting recoveries; funded ledgers handle them separately',
    })
    atomic_json(root / 'book_manifest.json', book.manifest())
    daily.to_csv(root / 'daily.csv', index=False)
    return {'book': book, 'daily': daily, 'schedule': schedule, 'monthly_targets': targets,
            'decisions': alpha_targets.get('decisions', pd.DataFrame())}
