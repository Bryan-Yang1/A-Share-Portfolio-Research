"""Causal current-basket forecasts, exposure budgets and forecast diagnostics.

Historical scenarios use today's known RF weights and earlier opening returns.
They estimate today's basket risk; they are never historical alpha returns.
Managed portfolio NAVs are deliberately absent from this module.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np
import pandas as pd
from scipy.special import ndtri

from .core.cache import atomic_json, get_cache_context
from .core.portfolio import _industry_end
from .core.storage import guard_working_memory, release_array_pages
from .forecasting import caviar_forecast, ewma_variance, fit_caviar, quantile_loss


def _save_frame(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.part-'+uuid.uuid4().hex)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _basket_identity(frame, formation_date):
    records = frame[['ts_code', 'index_code']].sort_values(['ts_code', 'index_code']).to_dict('records')
    return hashlib.sha256(json.dumps([str(formation_date), records], sort_keys=True).encode()).hexdigest()


class _MonthScenarios:
    """One bounded month of code axes and at most one risk window of returns."""

    def __init__(self, data, book, dates, cfg):
        self.cfg = cfg
        self.calendar = pd.DatetimeIndex(data['calendar'])
        self.codes = pd.Index(sorted(book.ts_code.astype(str).unique()))
        self.code_positions = pd.Index(data['codes']).get_indexer(self.codes)
        if (self.code_positions < 0).any():
            raise ValueError('Reference book includes stocks absent from the market code axis')
        horizon = int(cfg['risk']['horizon_sessions'])
        signal_positions = self.calendar.get_indexer(pd.DatetimeIndex(dates))
        if (signal_positions < 0).any():
            raise ValueError('Risk signal dates must belong to the market calendar')
        first_start = max(0, int(signal_positions.min())-int(cfg['risk']['history_sessions'])-horizon+1)
        last_start = int(signal_positions.max())-horizon
        self.starts = np.arange(first_start, max(first_start, last_start+1), dtype=int)
        self.ends = self.starts+horizon
        shape = len(self.starts), len(self.codes)
        block_size = int(cfg['runtime']['stock_batch_size'])
        components = {'stock_return_matrix': int(np.prod(shape))*8,
                      'narrow_source_block_buffers': len(self.starts)*min(block_size, len(self.codes))*80,
                      'aggregation_and_proxy_buffers': len(self.starts)*8*128,
                      'monthly_book': max(len(book), 1)*160}
        self.memory = guard_working_memory(cfg, sum(components.values()), 'V2 monthly risk scenarios',
                                           components=components)
        self.returns = np.full(shape, np.nan, dtype=np.float64)
        stale = int(cfg['risk']['max_stale_calendar_days'])
        for offset in range(0, len(self.codes), block_size):
            columns = self.code_positions[offset:offset+block_size]
            left = np.asarray(data['open_hfq'][np.ix_(self.starts, columns)], dtype=float)
            right = np.asarray(data['open_hfq'][np.ix_(self.ends, columns)], dtype=float)
            valid = np.isfinite(left) & np.isfinite(right) & (left > 0.0) & (right > 0.0)
            for rows in [self.starts, self.ends]:
                valid &= np.asarray(data['quote_mask'][np.ix_(rows, columns)], dtype=bool)
                activity = np.asarray(data['vol'][np.ix_(rows, columns)], dtype=float)
                valid &= np.isfinite(activity) & (activity > 0.0)
                valid &= np.asarray(data['quote_age_days'][np.ix_(rows, columns)]) <= stale
            destination = self.returns[:, offset:offset+len(columns)]
            np.divide(right, left, out=destination, where=valid)
            destination[valid] -= 1.0
            destination[~valid] = np.nan
            del left, right, valid, activity
        industry_open = data['industry']['open'].reindex(self.calendar)
        self.proxies = {}
        multiplier = float(cfg['risk']['industry_proxy_multiplier'])
        for code in sorted(book.index_code.astype(str).unique()):
            if code not in industry_open:
                self.proxies[code] = np.full(len(self.starts), np.nan)
                continue
            values = industry_open[code].to_numpy(dtype=float)
            left, right = values[self.starts], values[self.ends]
            valid = np.isfinite(left) & np.isfinite(right) & (left > 0) & (right > 0)
            proxy = np.full(len(self.starts), np.nan)
            # The conservative multiplier cannot create losses larger than the
            # entire unlevered stock position on long configurable horizons.
            proxy[valid] = np.maximum(-1.0, (right[valid]/left[valid]-1.0)*multiplier)
            self.proxies[code] = proxy
        release_array_pages({key: data[key] for key in ['open_hfq', 'quote_mask', 'vol', 'quote_age_days']})

    def history(self, basket, signal_date):
        """Reweight only completed historical scenarios; unknown returns stay unknown.

        Missing stock scenarios use amplified same-industry returns. A small
        remaining unknown share is excluded and the known risky weights are
        explicitly renormalized, only when configured coverage gates pass.
        Direct and total weight coverage are reported before renormalization.
        """
        cutoff = self.calendar.get_loc(pd.Timestamp(signal_date))
        eligible = np.flatnonzero(self.ends <= cutoff)[-int(self.cfg['risk']['history_sessions']):]
        total_weight = float(basket.reference_weight.sum())
        if total_weight <= 0 or not len(eligible):
            return self._empty_history(len(eligible), total_weight)
        numerator = np.zeros(len(eligible), dtype=float)
        direct_weight = np.zeros(len(eligible), dtype=float)
        covered_weight = np.zeros(len(eligible), dtype=float)
        block_size = int(self.cfg['runtime']['stock_batch_size'])
        for industry, group in basket.groupby('index_code', sort=True):
            industry_direct = np.zeros(len(eligible), dtype=float)
            industry_weight = float(group.reference_weight.sum())
            for offset in range(0, len(group), block_size):
                selected = group.iloc[offset:offset+block_size]
                positions = self.codes.get_indexer(selected.ts_code.astype(str))
                values = self.returns[np.ix_(eligible, positions)]
                valid = np.isfinite(values)
                weights = selected.reference_weight.to_numpy(dtype=float)
                # nansum is accompanied by explicit coverage and renormalization;
                # an unknown stock return is never assumed to be a zero return.
                numerator += np.nansum(values*weights[None, :], axis=1)
                industry_direct += valid @ weights
            direct_weight += industry_direct
            covered_weight += industry_direct
            missing_weight = np.maximum(0.0, industry_weight-industry_direct)
            proxy = self.proxies[str(industry)][eligible]
            known_proxy = np.isfinite(proxy)
            numerator[known_proxy] += missing_weight[known_proxy]*proxy[known_proxy]
            covered_weight[known_proxy] += missing_weight[known_proxy]
        direct_coverage = direct_weight/total_weight
        total_coverage = covered_weight/total_weight
        settings = self.cfg['risk']
        valid = ((direct_coverage >= float(settings['minimum_direct_weight_coverage']))
                 & (total_coverage >= float(settings['minimum_total_weight_coverage']))
                 & (covered_weight > 0))
        scenario_returns = np.full(len(eligible), np.nan)
        scenario_returns[valid] = total_weight*numerator[valid]/covered_weight[valid]
        valid &= np.isfinite(scenario_returns)
        ends = self.calendar[self.ends[eligible]]
        return {'returns': scenario_returns[valid], 'end_dates': ends[valid],
                'direct_coverage': direct_coverage[valid], 'total_coverage': total_coverage[valid],
                'candidate_rows': len(eligible), 'skipped_rows': int((~valid).sum()),
                'equity_weight': total_weight,
                'age_sessions': int(cutoff-self.ends[eligible][valid][-1]) if valid.any() else None}

    @staticmethod
    def _empty_history(candidate_rows, equity_weight):
        return {'returns': np.array([], dtype=float), 'end_dates': pd.DatetimeIndex([]),
                'direct_coverage': np.array([], dtype=float), 'total_coverage': np.array([], dtype=float),
                'candidate_rows': candidate_rows, 'skipped_rows': candidate_rows,
                'equity_weight': equity_weight, 'age_sessions': None}


def _fallback(state, key, signal_position, cfg, reason):
    previous = state.get('last_'+key)
    age = signal_position-int(previous['position']) if previous else None
    if previous and 0 <= age <= int(cfg['risk']['maximum_forecast_carry_sessions']):
        return float(previous['value']), 'carried:'+reason, age
    return np.nan, 'fallback:'+reason, age


def _exposure(value, budget, settings):
    if not np.isfinite(value) or value <= 0:
        return float(settings['fallback_exposure'])
    return float(np.clip(float(budget)/value, settings['exposure_floor'], settings['exposure_ceiling']))


def _forecast_one(row, basket, history, state, cfg):
    settings = cfg['risk']
    signal = pd.Timestamp(row.signal_date)
    signal_position = int(row['_signal_position'])
    values = history['returns']
    equity = history['equity_weight']
    fit_record = None
    identity = _basket_identity(basket, row.rf_formation_date)
    history_end = history['end_dates'][-1] if len(values) else pd.NaT
    history_age = history['age_sessions']
    enough = (len(values) >= int(settings['min_history_sessions']) and history_age is not None
              and history_age <= int(settings['max_history_age_sessions']))
    fresh_history = enough and history_age == 0
    variance, downside = np.nan, np.nan
    benchmark_variance = benchmark_historical = benchmark_normal = np.nan
    vol_age, downside_age = 0, 0
    if equity <= 1e-12:
        volatility, downside = 0.0, 0.0
        variance = 0.0
        vol_status = downside_status = 'zero_equity'
        vol_cap = downside_cap = float(settings['exposure_ceiling'])
    else:
        if enough:
            variance = ewma_variance(values, settings['ewma_half_life'], settings['variance_floor'])
            volatility = float(np.sqrt(variance*settings['annualization']/settings['horizon_sessions']))
            vol_status = 'valid'
            state['last_vol'] = {'value': volatility, 'position': signal_position}
            benchmark_window = int(settings['benchmark_window_sessions'])
            benchmark_variance = max(float(np.mean(values[-benchmark_window:]**2)), settings['variance_floor'])
            benchmark_historical = max(float(-np.quantile(values, settings['tail_probability'])), settings['loss_floor'])
            benchmark_normal = max(float(-ndtri(settings['tail_probability'])*np.sqrt(variance)), settings['loss_floor'])
        else:
            reason = 'insufficient_history' if len(values) < int(settings['min_history_sessions']) else 'stale_history'
            volatility, vol_status, vol_age = _fallback(state, 'vol', signal_position, cfg, reason)
            if np.isfinite(volatility):
                variance = volatility**2*settings['horizon_sessions']/settings['annualization']
        elapsed_months = (signal.to_period('M').ordinal-int(state.get('fit_month_ordinal', -100000)))
        fit_key = identity+':'+str(signal.to_period('M'))
        failed_fit = state.get('failed_fit_key') == fit_key
        should_fit = fresh_history and not failed_fit and (
            state.get('coefficients') is None or state.get('basket_identity') != identity
            or elapsed_months >= int(settings['caviar_refit_every_months']))
        if should_fit:
            result = fit_caviar(values, settings, state.get('coefficients'))
            fit_record = {'signal_date': signal, 'basket_identity': identity,
                          'history_rows': len(values), 'risk_history_end': history['end_dates'][-1],
                          'success': bool(result['success']), 'message': result['message'],
                          'attempts_json': json.dumps(result['attempts'], ensure_ascii=False),
                          'coefficients_json': json.dumps(result['coefficients']),
                          'initial_loss': result['initial_loss'], 'burn_in_rows': result['burn_in_rows'],
                          'news_lag_sessions': result['news_lag_sessions'],
                          'parameter_bounds_json': json.dumps(result['bounds']),
                          'bound_hits_json': json.dumps({'lower': result.get('bound_hits'),
                                                        'upper': result.get('upper_bound_hits')}),
                          'reason': 'basket_change' if state.get('basket_identity') != identity else 'scheduled_refit'}
            if result['success']:
                state.update(coefficients=result['coefficients'], initial_loss=result['initial_loss'],
                             basket_identity=identity, fit_month_ordinal=signal.to_period('M').ordinal,
                             fit_date=signal.isoformat())
                state.pop('failed_fit_key', None)
            else:
                failed_fit = True
                # One failed scheduled fit per basket/month is sufficient; do
                # not launch the same multistart optimizer every trading day.
                state['failed_fit_key'] = fit_key
        if fresh_history and state.get('coefficients') is not None and state.get('basket_identity') == identity and not failed_fit:
            downside = caviar_forecast(values, state['coefficients'], state['initial_loss'], settings['loss_floor'],
                                      int(settings['horizon_sessions'])+1)
            downside_status = 'valid'
            state['last_downside'] = {'value': downside, 'position': signal_position}
        else:
            reason = 'optimizer_failed' if failed_fit else (
                'latest_historical_scenario_unavailable' if enough and not fresh_history else 'unavailable_fit_or_history')
            downside, downside_status, downside_age = _fallback(state, 'downside', signal_position, cfg, reason)
        vol_cap = _exposure(volatility, settings['volatility_target_annual'], settings)
        downside_cap = _exposure(downside, settings['downside_loss_budget'], settings)
    valid_status = {'valid', 'zero_equity'}
    record = {'signal_date': signal, 'execution_date': row.execution_date,
              'rf_available': bool(row.rf_available), 'monthly_rebalance': bool(row.monthly_rebalance),
              'rf_formation_date': row.rf_formation_date,
              'variance_forecast_horizon': variance, 'volatility_forecast_annual': volatility,
              'downside_var_loss': downside, 'vol_status': vol_status, 'downside_status': downside_status,
              'cap_vol': vol_cap, 'cap_downside': downside_cap, 'cap_both': min(vol_cap, downside_cap),
              'forecast_ready': bool(vol_status in valid_status and downside_status in valid_status
                                     and equity > 1e-12 and row.rf_available),
              'risk_history_end': history_end, 'risk_history_age_sessions': history_age,
              'history_rows': len(values), 'history_candidate_rows': history['candidate_rows'],
              'history_skipped_rows': history['skipped_rows'],
              'history_direct_coverage': float(history['direct_coverage'].mean()) if len(values) else np.nan,
              'history_min_direct_coverage': float(history['direct_coverage'].min()) if len(values) else np.nan,
              'history_total_coverage': float(history['total_coverage'].mean()) if len(values) else np.nan,
              'reference_equity_weight': equity, 'vol_carry_age_sessions': vol_age,
              'downside_carry_age_sessions': downside_age,
              'caviar_fit_date': state.get('fit_date'), 'basket_identity': identity,
              'benchmark_variance_trailing': benchmark_variance,
              'benchmark_downside_historical': benchmark_historical,
              'benchmark_downside_normal': benchmark_normal,
              'horizon_sessions': int(settings['horizon_sessions']),
              'caviar_news_lag_sessions': int(settings['horizon_sessions'])+1}
    return record, fit_record


def generate_risk_forecasts(data, reference, cfg, run_dir):
    """Generate/cache forecasts first, then evaluate their separate future outcomes."""
    directory = Path(run_dir)/'risk'
    directory.mkdir(parents=True, exist_ok=True)
    cache = get_cache_context(cfg, 'risk_v2')
    daily = reference['daily'].copy()
    daily['signal_date'] = pd.to_datetime(daily.signal_date)
    daily.sort_values('signal_date', inplace=True)
    if daily.signal_date.duplicated().any():
        raise ValueError('Reference daily dates must be unique')
    daily['_signal_position'] = pd.DatetimeIndex(data['calendar']).get_indexer(daily.signal_date)
    if (daily['_signal_position'] < 0).any():
        raise ValueError('Reference signal date outside data calendar')
    state, forecast_frames, fit_frames, memory_rows = {}, [], [], []
    book_months = iter(reference['book'].iter_months())
    book_lookup = next(book_months, None)
    for period, month_daily in daily.groupby(daily.signal_date.dt.to_period('M'), sort=True):
        while book_lookup is not None and pd.Period(book_lookup[0], freq='M') < period:
            book_lookup = next(book_months, None)
        if book_lookup is not None and pd.Period(book_lookup[0], freq='M') == period:
            month_book = book_lookup[1].copy()
        else:
            month_book = pd.DataFrame(columns=['signal_date', 'ts_code', 'index_code', 'reference_weight'])
        month_book['signal_date'] = pd.to_datetime(month_book.signal_date)
        if month_book.duplicated(['signal_date', 'ts_code']).any():
            raise ValueError('Duplicate stocks in a reference signal basket')
        if len(month_book) and ((~np.isfinite(month_book.reference_weight)) | (month_book.reference_weight < 0)).any():
            raise ValueError('Reference basket weights must be finite and nonnegative')
        key = 'month_'+str(period)
        resume = cache.load_json(key+'_state') if cfg['risk']['checkpoint_months'] else None
        month_forecasts = cache.load_frame(key+'_forecasts') if resume else None
        month_fits = cache.load_frame(key+'_fits') if resume else None
        if resume is not None and month_forecasts is not None and month_fits is not None:
            if not pd.DatetimeIndex(month_forecasts.signal_date).equals(pd.DatetimeIndex(month_daily.signal_date)):
                raise RuntimeError('Risk checkpoint dates do not match the qualified reference book')
            state = resume['state']
            memory_rows.append(resume['memory'])
            print(f'Risk forecasts {period}: checkpoint reused', flush=True)
        else:
            scenarios = _MonthScenarios(data, month_book, month_daily.signal_date, cfg)
            memory = {'month': str(period), **scenarios.memory}
            memory_rows.append(memory)
            forecast_records, fit_records = [], []
            groups = {pd.Timestamp(date): frame for date, frame in month_book.groupby('signal_date', sort=False)}
            for _, source in month_daily.iterrows():
                basket = groups.get(pd.Timestamp(source.signal_date), month_book.iloc[:0])
                if float(basket.reference_weight.sum()) > 1.0+1e-8:
                    raise ValueError('Unlevered reference risky weights cannot exceed one')
                history = scenarios.history(basket, source.signal_date)
                record, fit_record = _forecast_one(source, basket, history, state, cfg)
                forecast_records.append(record)
                if fit_record is not None:
                    fit_records.append(fit_record)
            month_forecasts = pd.DataFrame(forecast_records)
            month_fits = pd.DataFrame(fit_records, columns=['signal_date', 'basket_identity', 'history_rows',
                'risk_history_end', 'success', 'message', 'attempts_json', 'coefficients_json', 'initial_loss',
                'burn_in_rows', 'news_lag_sessions', 'parameter_bounds_json', 'bound_hits_json', 'reason'])
            if cfg['risk']['checkpoint_months']:
                cache.save_frame(key+'_forecasts', month_forecasts)
                cache.save_frame(key+'_fits', month_fits)
                cache.save_json(key+'_state', {'state': state, 'memory': memory})
            print(f'Risk forecasts {period}: {len(month_forecasts):,} signals, {len(month_fits)} fits', flush=True)
            del scenarios, groups
            gc.collect()
        forecast_frames.append(month_forecasts)
        fit_frames.append(month_fits)
        _save_frame(directory/'forecasts'/f'month={period}'/'part.parquet', month_forecasts)
    forecasts = pd.concat(forecast_frames, ignore_index=True) if forecast_frames else pd.DataFrame()
    fits = pd.concat(fit_frames, ignore_index=True) if fit_frames else pd.DataFrame()
    _save_frame(directory/'daily_forecasts.parquet', forecasts)
    _save_frame(directory/'fit_audit.parquet', fits)
    atomic_json(directory/'memory_preflight.json', memory_rows)
    # This is intentionally a second pass. No outcome enters model fitting,
    # exposure calculation, checkpoint state or any saved forecast.
    outcomes = evaluate_forecast_outcomes(data, reference, forecasts, cfg)
    evaluation, calibration = forecast_diagnostics(outcomes, cfg)
    _save_frame(directory/'forecast_outcomes.parquet', outcomes)
    evaluation.to_csv(directory/'forecast_evaluation.csv', index=False)
    calibration.to_csv(directory/'forecast_calibration.csv', index=False)
    atomic_json(directory/'specification.json', {
        'historical_scenarios': 'Current known RF basket reweighted over earlier exact observed HFQ open pairs; not historical alpha',
        'maturity': 'Every historical pair ends no later than signal close; forecast starts at execution open',
        'variance': 'EWMA zero-mean horizon-return variance; constant-conditional-variance projection across execution gap; annualization/horizon_sessions',
        'downside': 'Restricted delayed-news asymmetric absolute-value CAViaR; lag=H+1 and H+1-step deterministic recursion use only shocks observable at each target signal close',
        'downside_constraints': 'Deterministic bounded multistart; nonnegative gain/loss news coefficients; beta<1; not an expected-shortfall forecast',
        'latest_history': 'EWMA requires configured maximum history age; CAViaR additionally requires a valid scenario ending at current signal open, otherwise carry/fallback',
        'unknown_returns': 'Amplified same-industry proxy; explicitly renormalize remaining known weight only after coverage gates',
        'proxy_loss_bound': 'Amplified industry scenario losses are bounded at -100%, consistent with unlevered limited liability',
        'gaps': 'Rows failing coverage gates are omitted; candidate, retained and omitted history counts are saved',
        'fallback': 'Carry last valid forecast up to configured session age, then use fallback_exposure; ready=False',
        'combined_cap': 'min(cap_vol, cap_downside)',
        'schema': {key: str(dtype) for key, dtype in forecasts.dtypes.items()}})
    return {'daily': forecasts, 'fit_audit': fits, 'outcome_evaluation': outcomes,
            'forecast_evaluation': evaluation, 'calibration': calibration,
            'memory_telemetry': memory_rows}


def _future_basket_return(data, basket, execution_date, cfg):
    calendar = pd.DatetimeIndex(data['calendar'])
    start = calendar.get_indexer([pd.Timestamp(execution_date)])[0]
    end = start+int(cfg['risk']['horizon_sessions'])
    empty = {'realized_reference_return': np.nan, 'outcome_direct_coverage': np.nan,
             'outcome_total_coverage': np.nan, 'outcome_status': 'not_mature', 'outcome_end_date': pd.NaT}
    if start < 0 or end >= len(calendar):
        return empty
    equity = float(basket.reference_weight.sum())
    if equity <= 1e-12:
        return {**empty, 'realized_reference_return': 0.0, 'outcome_direct_coverage': 1.0,
                'outcome_total_coverage': 1.0, 'outcome_status': 'zero_equity', 'outcome_end_date': calendar[end]}
    codes = pd.Index(data['codes']).get_indexer(basket.ts_code)
    if (codes < 0).any():
        raise ValueError('Unknown stock in outcome basket')
    left = np.asarray(data['open_hfq'][start, codes], dtype=float)
    right = np.asarray(data['open_hfq'][end, codes], dtype=float)
    valid = np.isfinite(left) & np.isfinite(right) & (left > 0) & (right > 0)
    for position in [start, end]:
        valid &= np.asarray(data['quote_mask'][position, codes], dtype=bool)
        volume = np.asarray(data['vol'][position, codes], dtype=float)
        valid &= np.isfinite(volume) & (volume > 0)
        valid &= np.asarray(data['quote_age_days'][position, codes]) <= cfg['risk']['max_stale_calendar_days']
    returns = np.full(len(basket), np.nan)
    returns[valid] = right[valid]/left[valid]-1.0
    weights = basket.reference_weight.to_numpy(dtype=float)
    direct = float(weights[valid].sum()/equity)
    industry_open = data['industry']['open']
    proxy_used = False
    for industry, group in basket.assign(_position=np.arange(len(basket))).groupby('index_code', sort=False):
        positions = group._position.to_numpy(dtype=int)
        missing = positions[~valid[positions]]
        if not len(missing) or industry not in industry_open:
            continue
        prices = industry_open[industry].reindex(calendar[[start, end]]).to_numpy(dtype=float)
        if np.isfinite(prices).all() and (prices > 0).all():
            # Evaluation proxies are unamplified: amplification is a conservative
            # estimation assumption, not an observed future investment return.
            returns[missing] = prices[1]/prices[0]-1.0
            proxy_used = True
    known = np.isfinite(returns)
    total = float(weights[known].sum()/equity)
    sufficient = (direct >= cfg['risk']['minimum_direct_weight_coverage']
                  and total >= cfg['risk']['minimum_total_weight_coverage'])
    realized = float(equity*np.dot(returns[known], weights[known])/weights[known].sum()) if sufficient else np.nan
    return {'realized_reference_return': realized, 'outcome_direct_coverage': direct,
            'outcome_total_coverage': total, 'outcome_status': ('proxy' if proxy_used else 'direct') if sufficient else 'insufficient_coverage',
            'outcome_end_date': calendar[end]}


def evaluate_forecast_outcomes(data, reference, forecasts, cfg):
    """Evaluate only after forecasts are fixed; outcomes never mutate risk state."""
    lookup = {pd.Timestamp(row.signal_date): row for _, row in forecasts.iterrows()}
    records = []
    covered_dates = set()
    for _, month_book in reference['book'].iter_months():
        for date, basket in month_book.groupby('signal_date', sort=True):
            date = pd.Timestamp(date)
            if date not in lookup:
                continue
            forecast = lookup[date]
            outcome = _future_basket_return(data, basket, forecast.execution_date, cfg)
            records.append({**forecast.to_dict(), **outcome})
            covered_dates.add(date)
    empty_basket = pd.DataFrame(columns=['ts_code', 'index_code', 'reference_weight'])
    for date in sorted(set(lookup)-covered_dates):
        forecast = lookup[date]
        records.append({**forecast.to_dict(), **_future_basket_return(data, empty_basket, forecast.execution_date, cfg)})
    if not records:
        return pd.DataFrame()
    result = pd.DataFrame(records).sort_values('signal_date').reset_index(drop=True)
    endpoint = _industry_end(data)
    if cfg.get('run', {}).get('end_date'):
        endpoint = min(endpoint, pd.Timestamp(cfg['run']['end_date']).normalize())
    result['portfolio_endpoint'] = endpoint
    result['primary_complete_period'] = result.outcome_end_date.notna() & result.outcome_end_date.le(endpoint)
    result['post_portfolio_endpoint'] = result.outcome_end_date.notna() & result.outcome_end_date.gt(endpoint)
    return result


def forecast_diagnostics(outcomes, cfg):
    """Calibration includes coverage gates and overlapping-horizon disclosure."""
    rows, bins = [], []
    if outcomes.empty:
        return pd.DataFrame(), pd.DataFrame()
    alpha = float(cfg['risk']['tail_probability'])
    ready = outcomes.forecast_ready.astype(bool) & outcomes.realized_reference_return.notna()
    ready &= outcomes.reference_equity_weight.gt(1e-12)
    ready &= outcomes.primary_complete_period.astype(bool)
    primary = outcomes[ready]
    groups = [('all', primary), ('all_direct_outcomes', primary[primary.outcome_status.eq('direct')]),
              ('all_proxy_outcomes', primary[primary.outcome_status.eq('proxy')])]
    groups.extend((str(year), group) for year, group in primary.groupby(primary.signal_date.dt.year))
    for period_name, group in groups:
        if group.empty:
            continue
        returns = group.realized_reference_return.to_numpy(dtype=float)
        variance = np.maximum(group.variance_forecast_horizon.to_numpy(dtype=float), cfg['risk']['variance_floor'])
        losses = group.downside_var_loss.to_numpy(dtype=float)
        trailing_variance = np.maximum(group.benchmark_variance_trailing.to_numpy(dtype=float), cfg['risk']['variance_floor'])
        historical_loss = group.benchmark_downside_historical.to_numpy(dtype=float)
        normal_loss = group.benchmark_downside_normal.to_numpy(dtype=float)
        breach = returns < -losses
        independent = group.iloc[::int(cfg['risk']['horizon_sessions'])]
        independent_returns = independent.realized_reference_return.to_numpy(dtype=float)
        independent_loss = independent.downside_var_loss.to_numpy(dtype=float)
        lag_breaches = breach[:-1]
        conditional = float(breach[1:][lag_breaches].mean()) if lag_breaches.any() else np.nan
        rows.append({'period': period_name, 'observations': len(group),
                     'variance_qlike': float(np.mean(np.log(variance)+returns**2/variance)),
                     'variance_qlike_trailing_benchmark': float(np.mean(np.log(trailing_variance)+returns**2/trailing_variance)),
                     'variance_mse': float(np.mean((returns**2-variance)**2)),
                     'downside_quantile_loss': float(quantile_loss(returns, losses, alpha).mean()),
                     'downside_quantile_loss_historical_benchmark': float(quantile_loss(returns, historical_loss, alpha).mean()),
                     'downside_quantile_loss_normal_benchmark': float(quantile_loss(returns, normal_loss, alpha).mean()),
                     'expected_breach_rate': alpha, 'observed_breach_rate': float(breach.mean()),
                     'historical_benchmark_breach_rate': float((returns < -historical_loss).mean()),
                     'normal_benchmark_breach_rate': float((returns < -normal_loss).mean()),
                     'breach_rate_after_breach': conditional,
                     'mean_loss_when_breached': float(-returns[breach].mean()) if breach.any() else np.nan,
                     'nonoverlap_observations': len(independent),
                     'nonoverlap_breach_rate': float((independent_returns < -independent_loss).mean()),
                     'mean_outcome_direct_coverage': float(group.outcome_direct_coverage.mean()),
                     'proxy_outcome_share': float(group.outcome_status.eq('proxy').mean()),
                     'horizon_sessions': int(cfg['risk']['horizon_sessions'])})
    for field, target in [('volatility_forecast_annual', 'variance'), ('downside_var_loss', 'downside')]:
        group = outcomes[ready].copy()
        if len(group) < 2:
            continue
        count = min(int(cfg['diagnostics']['forecast_calibration_bins']), len(group))
        group['bin'] = pd.qcut(group[field], q=count, labels=False, duplicates='drop')
        for number, part in group.groupby('bin', observed=True):
            realized = part.realized_reference_return.to_numpy(dtype=float)
            bins.append({'forecast': target, 'bin': int(number), 'observations': len(part),
                         'mean_forecast': float(part[field].mean()),
                         'realized_rms_annual': float(np.sqrt(np.mean(realized**2)*cfg['risk']['annualization']/cfg['risk']['horizon_sessions'])),
                         'realized_breach_rate': float((realized < -part.downside_var_loss.to_numpy()).mean()),
                         'realized_lower_quantile': float(np.quantile(realized, alpha))})
    return pd.DataFrame(rows), pd.DataFrame(bins)
