"""Causal stock-versus-industry beta estimates and allocation decisions.

Every estimate reweights completed historical close-to-close returns with the
current, known, unscaled RF reference basket. These are current-basket risk
scenarios, never reconstructed historical alpha returns. No managed NAV enters
the estimates, and importing this module performs no research or file writes.
"""
from __future__ import annotations

import gc
import os
from pathlib import Path
import uuid

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.cache import atomic_json
from portfolio_execution.equity_simulator.core.storage import guard_working_memory, release_array_pages


_ESTIMATE_COLUMNS = (
    'beta_rf', 'beta_industry', 'beta_rf_se', 'beta_industry_se',
    'beta_gap', 'beta_gap_se', 'benchmark_vol_annual',
    'rf_vol_annual', 'industry_vol_annual',
    'rf_residual_vol_annual', 'industry_residual_vol_annual',
    'rf_r_squared', 'industry_r_squared',
    'rf_benchmark_correlation', 'industry_benchmark_correlation',
    'rf_industry_correlation', 'active_tracking_error_annual',
)


def _save_frame(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.part-' + uuid.uuid4().hex)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _industry_returns(data, calendar):
    prices = data['industry']['close'].copy()
    prices.index = pd.DatetimeIndex(prices.index).normalize()
    prices.columns = prices.columns.astype(str)
    if prices.index.has_duplicates or prices.columns.has_duplicates:
        raise ValueError('Industry price dates and identifiers must be unique')
    prices = prices.reindex(calendar).astype(float)
    valid = np.isfinite(prices) & (prices > 0)
    prices = prices.where(valid)
    # Explicit division avoids any pandas version's default missing-value fill.
    return prices.div(prices.shift(1)).sub(1.0)


def _benchmark_returns(data, industry_returns, cfg):
    calendar = pd.DatetimeIndex(data['calendar'])
    supplied = data.get('benchmark_returns')
    if supplied is not None:
        series = supplied.copy()
        if not isinstance(series, pd.Series):
            raise TypeError('data[benchmark_returns] must be a dated return Series')
        series.index = pd.DatetimeIndex(series.index).normalize()
        if series.index.has_duplicates:
            raise ValueError('Benchmark return dates must be unique')
        series = pd.to_numeric(series, errors='raise').reindex(calendar)
        metadata = data.get('benchmark_metadata', {})
        label = metadata.get('label', metadata.get('description', 'supplied_benchmark_returns'))
        return series.where(np.isfinite(series) & (series >= -1.0)), label
    settings = cfg['beta'].get('benchmark', {})
    source = settings.get('source', cfg['beta'].get('benchmark_mode', 'equal_weight_industry_proxy'))
    if source == 'external':
        path = Path(settings.get('path', cfg['beta'].get('benchmark_path', ''))).expanduser()
        frame = pd.read_parquet(path) if path.suffix.lower() in {'.parquet', '.pq'} else pd.read_csv(path)
        date_column = settings.get('date_column', 'trade_date')
        price_column = settings.get('price_column', 'close')
        dates = pd.to_datetime(frame[date_column].astype(str), errors='raise').dt.normalize()
        if dates.duplicated().any():
            raise ValueError('External benchmark dates must be unique')
        values = pd.Series(pd.to_numeric(frame[price_column], errors='raise').to_numpy(), index=dates)
        values = values.reindex(calendar).where(lambda x: np.isfinite(x) & (x > 0))
        return values.div(values.shift(1)).sub(1.0), str(path.resolve())
    if source != 'equal_weight_industry_proxy':
        raise ValueError(f'Unknown beta benchmark source: {source}')
    # A missing industry cannot silently disappear and change proxy composition.
    # The equal-weight basket requires every supplied industry's daily return.
    complete = industry_returns.notna().all(axis=1)
    return industry_returns.mean(axis=1).where(complete), 'equal_weight_industry_proxy'


class _MonthHistory:
    """One month of stocks and one bounded history window, never a full panel."""

    def __init__(self, data, month_book, dates, industry_returns, benchmark, cfg):
        self.cfg = cfg
        self.calendar = pd.DatetimeIndex(data['calendar'])
        self.codes = pd.Index(sorted(month_book.ts_code.astype(str).unique()))
        source_codes = pd.Index(data['codes']).astype(str)
        self.code_positions = source_codes.get_indexer(self.codes)
        if (self.code_positions < 0).any():
            raise ValueError('A reference stock is missing from the market array axis')
        positions = self.calendar.get_indexer(pd.DatetimeIndex(dates))
        if (positions < 0).any():
            raise ValueError('Beta signal dates are absent from the market calendar')
        lookback = int(cfg['beta']['lookback_sessions'])
        first_end = max(1, int(positions.min()) - lookback + 1)
        last_end = int(positions.max())
        self.ends = np.arange(first_end, max(first_end, last_end + 1), dtype=int)
        self.starts = self.ends - 1
        block_size = int(cfg['runtime']['stock_batch_size'])
        components = {
            'bounded_stock_returns': len(self.ends) * len(self.codes) * 8,
            'quote_block_buffers': len(self.ends) * min(block_size, len(self.codes)) * 80,
            'weighted_aggregation_buffers': len(self.ends) * 8 * 64,
            'monthly_reference_book': max(len(month_book), 1) * 160,
        }
        self.memory = guard_working_memory(
            cfg, sum(components.values()), 'V2.1 monthly beta histories', components=components,
        )
        self.stock_returns = np.full((len(self.ends), len(self.codes)), np.nan, dtype=np.float64)
        close = data.get('close_hfq_exact')
        if close is None:
            close = data.get('close_hfq_observed')
        if close is None:
            raise KeyError('Exact observed HFQ closes are required as close_hfq_exact')
        stale = int(cfg['beta'].get('max_stale_calendar_days', 20))
        for offset in range(0, len(self.codes), block_size):
            columns = self.code_positions[offset:offset + block_size]
            left = np.asarray(close[np.ix_(self.starts, columns)], dtype=float)
            right = np.asarray(close[np.ix_(self.ends, columns)], dtype=float)
            valid = np.isfinite(left) & np.isfinite(right) & (left > 0) & (right > 0)
            for rows in [self.starts, self.ends]:
                valid &= np.asarray(data['quote_mask'][np.ix_(rows, columns)], dtype=bool)
                volume = np.asarray(data['vol'][np.ix_(rows, columns)], dtype=float)
                valid &= np.isfinite(volume) & (volume > 0)
                valid &= np.asarray(data['quote_age_days'][np.ix_(rows, columns)]) <= stale
            destination = self.stock_returns[:, offset:offset + len(columns)]
            np.divide(right, left, out=destination, where=valid)
            destination[valid] -= 1.0
            destination[~valid] = np.nan
        self.industry_returns = industry_returns.iloc[self.ends]
        self.benchmark = benchmark.iloc[self.ends].to_numpy(dtype=float)
        release_array_pages({key: data[key] for key in ['quote_mask', 'vol', 'quote_age_days']})
        release_array_pages({'close_hfq_exact': close})

    def scenarios(self, basket, signal_date):
        settings = self.cfg['beta']
        cutoff = self.calendar.get_loc(pd.Timestamp(signal_date))
        eligible = np.flatnonzero(self.ends <= cutoff)[-int(settings['lookback_sessions']):]
        equity = float(basket.reference_weight.sum())
        count = len(eligible)
        if equity <= 1e-12 or count == 0:
            return {'rf': np.array([]), 'industry': np.array([]), 'benchmark': np.array([]),
                    'end_dates': pd.DatetimeIndex([]), 'direct': np.array([]),
                    'total': np.array([]), 'industry_coverage': np.array([]),
                    'candidate_rows': count, 'equity': equity, 'age_sessions': None}
        numerator = np.zeros(count)
        direct_weight = np.zeros(count)
        covered_weight = np.zeros(count)
        industry_numerator = np.zeros(count)
        industry_covered = np.zeros(count)
        block_size = int(self.cfg['runtime']['stock_batch_size'])
        for industry, group in basket.groupby('index_code', sort=True):
            industry = str(industry)
            group_weight = float(group.reference_weight.sum())
            group_direct = np.zeros(count)
            for offset in range(0, len(group), block_size):
                selected = group.iloc[offset:offset + block_size]
                columns = self.codes.get_indexer(selected.ts_code.astype(str))
                values = self.stock_returns[np.ix_(eligible, columns)]
                weights = selected.reference_weight.to_numpy(dtype=float)
                valid = np.isfinite(values)
                numerator += np.nansum(values * weights[None, :], axis=1)
                group_direct += valid @ weights
            direct_weight += group_direct
            covered_weight += group_direct
            proxy = (self.industry_returns[industry].to_numpy(dtype=float)[eligible]
                     if industry in self.industry_returns else np.full(count, np.nan))
            known_proxy = np.isfinite(proxy)
            industry_numerator[known_proxy] += group_weight * proxy[known_proxy]
            industry_covered[known_proxy] += group_weight
            if settings.get('allow_industry_history_proxy', True):
                missing_weight = np.maximum(0, group_weight - group_direct)
                numerator[known_proxy] += missing_weight[known_proxy] * proxy[known_proxy]
                covered_weight[known_proxy] += missing_weight[known_proxy]
        direct = direct_weight / equity
        total = covered_weight / equity
        industry_coverage = industry_covered / equity
        retained = ((direct >= float(settings['min_direct_weight_coverage']))
                    & (total >= float(settings['min_total_weight_coverage']))
                    & (industry_coverage >= float(settings['min_total_weight_coverage']))
                    & (covered_weight > 0) & (industry_covered > 0)
                    & np.isfinite(self.benchmark[eligible]))
        rf = np.full(count, np.nan)
        industry = np.full(count, np.nan)
        # Preserve the current reference's intended cash. Only the small unknown
        # risky weight is renormalized, after the explicit coverage gates pass.
        rf[retained] = equity * numerator[retained] / covered_weight[retained]
        industry[retained] = equity * industry_numerator[retained] / industry_covered[retained]
        retained &= np.isfinite(rf) & np.isfinite(industry)
        ends = self.calendar[self.ends[eligible]]
        return {'rf': rf[retained], 'industry': industry[retained],
                'benchmark': self.benchmark[eligible][retained], 'end_dates': ends[retained],
                'direct': direct[retained], 'total': total[retained],
                'industry_coverage': industry_coverage[retained], 'candidate_rows': count,
                'equity': equity,
                'age_sessions': int(cutoff - self.ends[eligible][retained][-1]) if retained.any() else None}


def _ols_statistics(history, settings):
    """OLS slopes on exactly the same retained dates, with descriptive SEs."""
    x = history['benchmark']
    rf, industry = history['rf'], history['industry']
    annualization = float(settings.get('annualization', 252))
    x_centered = x - x.mean()
    sum_xx = float(x_centered @ x_centered)
    variance = float(np.var(x, ddof=1))
    if variance <= float(settings['min_variance']) or sum_xx <= 0:
        return None
    results = {'benchmark_vol_annual': float(np.sqrt(variance * annualization))}
    residuals = {}
    for name, values in [('rf', rf), ('industry', industry)]:
        centered = values - values.mean()
        beta = float((x_centered @ centered) / sum_xx)
        residual = centered - beta * x_centered
        total_sum = float(centered @ centered)
        residual_sum = float(residual @ residual)
        results.update({
            'beta_' + name: beta,
            'beta_' + name + '_se': float(np.sqrt(residual_sum / (len(x) - 2) / sum_xx)),
            name + '_vol_annual': float(np.std(values, ddof=1) * np.sqrt(annualization)),
            name + '_residual_vol_annual': float(np.std(residual, ddof=1) * np.sqrt(annualization)),
            name + '_r_squared': 1 - residual_sum / total_sum if total_sum > 0 else np.nan,
            name + '_benchmark_correlation': float(np.corrcoef(values, x)[0, 1]) if total_sum > 0 else np.nan,
        })
        residuals[name] = residual
    gap_residual = residuals['rf'] - residuals['industry']
    results['beta_gap'] = results['beta_rf'] - results['beta_industry']
    results['beta_gap_se'] = float(np.sqrt((gap_residual @ gap_residual) / (len(x) - 2) / sum_xx))
    results['rf_industry_correlation'] = (float(np.corrcoef(rf, industry)[0, 1])
                                           if np.std(rf) > 0 and np.std(industry) > 0 else np.nan)
    results['active_tracking_error_annual'] = float(np.std(rf - industry, ddof=1) * np.sqrt(annualization))
    return results


def estimate_beta_panel(data, reference, cfg, run_dir):
    """Estimate both leg betas from past data and save a transparent daily audit."""
    directory = Path(run_dir) / 'beta'
    directory.mkdir(parents=True, exist_ok=True)
    calendar = pd.DatetimeIndex(data['calendar'])
    daily = reference['daily'].copy()
    daily['signal_date'] = pd.to_datetime(daily.signal_date).dt.normalize()
    daily = daily.sort_values('signal_date')
    if daily.empty:
        raise ValueError('Beta estimation requires at least one reference signal')
    if daily.signal_date.duplicated().any():
        raise ValueError('Reference signal dates must be unique')
    industry_returns = _industry_returns(data, calendar)
    benchmark, benchmark_label = _benchmark_returns(data, industry_returns, cfg)
    records, audit, memory = [], [], []
    book_months = iter(reference['book'].iter_months())
    book_lookup = next(book_months, None)
    for period, month_daily in daily.groupby(daily.signal_date.dt.to_period('M'), sort=True):
        while book_lookup is not None and pd.Period(book_lookup[0], freq='M') < period:
            book_lookup = next(book_months, None)
        if book_lookup is not None and pd.Period(book_lookup[0], freq='M') == period:
            month_book = book_lookup[1].copy()
        else:
            month_book = pd.DataFrame(columns=['signal_date', 'ts_code', 'index_code', 'reference_weight'])
        month_book['signal_date'] = pd.to_datetime(month_book.signal_date).dt.normalize()
        if month_book.duplicated(['signal_date', 'ts_code']).any():
            raise ValueError('A beta reference basket contains duplicate stocks')
        if len(month_book) and ((~np.isfinite(month_book.reference_weight)) | (month_book.reference_weight < 0)).any():
            raise ValueError('Reference weights must be finite and nonnegative')
        histories = _MonthHistory(data, month_book, month_daily.signal_date, industry_returns, benchmark, cfg)
        memory.append({'month': str(period), **histories.memory})
        baskets = {pd.Timestamp(date): group for date, group in month_book.groupby('signal_date', sort=False)}
        for source in month_daily.to_dict('records'):
            signal = pd.Timestamp(source['signal_date'])
            basket = baskets.get(signal, month_book.iloc[:0])
            history = histories.scenarios(basket, signal)
            if history['equity'] > 1 + 1e-8:
                raise ValueError('The unlevered RF reference cannot have more than 100% equity')
            enough = len(history['rf']) >= int(cfg['beta']['min_observations'])
            fresh = history['age_sessions'] is not None and history['age_sessions'] <= int(cfg['beta'].get('max_history_age_sessions', 3))
            statistics = _ols_statistics(history, cfg['beta']) if enough and fresh else None
            ready = statistics is not None and history['equity'] > 1e-12
            status = ('valid' if ready else 'zero_reference_equity' if history['equity'] <= 1e-12
                      else 'insufficient_history' if not enough else 'stale_history' if not fresh else 'benchmark_variance_too_small')
            record = {**source, **dict.fromkeys(_ESTIMATE_COLUMNS, np.nan), **(statistics or {}),
                      'estimation_ready': bool(ready), 'beta_status': status,
                      'beta_history_end': history['end_dates'][-1] if len(history['rf']) else pd.NaT,
                      'beta_history_rows': len(history['rf']),
                      'beta_history_candidate_rows': history['candidate_rows'],
                      'beta_history_skipped_rows': history['candidate_rows'] - len(history['rf']),
                      'beta_history_age_sessions': history['age_sessions'],
                      'beta_direct_weight_coverage': float(history['direct'].mean()) if enough else np.nan,
                      'beta_min_direct_weight_coverage': float(history['direct'].min()) if enough else np.nan,
                      'beta_total_weight_coverage': float(history['total'].mean()) if enough else np.nan,
                      'beta_industry_weight_coverage': float(history['industry_coverage'].mean()) if enough else np.nan,
                      'beta_reference_equity_weight': history['equity'],
                      'beta_benchmark': benchmark_label}
            records.append(record)
            audit.append({key: value for key, value in record.items() if key.startswith('beta_') or key in {'signal_date', 'execution_date', 'estimation_ready'}})
        print(f'Beta histories {period}: {len(month_daily):,} causal close signals', flush=True)
        del histories, baskets, month_book
        gc.collect()
    result = pd.DataFrame.from_records(records)
    history_audit = pd.DataFrame.from_records(audit)
    _save_frame(directory / 'daily.parquet', result)
    history_audit.to_csv(directory / 'history_audit.csv', index=False)
    atomic_json(directory / 'memory_preflight.json', memory)
    atomic_json(directory / 'specification.json', {
        'benchmark': benchmark_label,
        'benchmark_proxy': cfg['beta'].get('benchmark_mode', 'equal_weight_industry_proxy') == 'equal_weight_industry_proxy',
        'returns': 'Current reference stock weights and matching industry weights reweight completed historical close-to-close returns',
        'cash': 'Both legs retain the same intended RF cash; cash return is zero in the beta estimation only',
        'timing': 'All retained return endpoints are no later than the signal close; execution occurs at the following open',
        'missing_quotes': 'Exact stock pairs require positive volume and valid quotes at both endpoints; same-industry history proxies are separately flagged through coverage',
        'same_sample': 'RF, matching industry basket and benchmark use exactly the same retained historical dates',
        'standard_errors': 'OLS homoskedastic descriptive slope SEs, including the paired beta difference; not robust confidence guarantees',
        'gap_gate': 'A configurable minimum beta difference and descriptive uncertainty gate prevent unstable division',
        'alpha_claim': 'Historical scenarios describe the known current basket and must not be interpreted as past alpha returns',
        'managed_nav': 'No managed-candidate NAV is consumed by beta estimation',
    })
    return {'daily': result, 'history_audit': history_audit, 'memory_telemetry': memory,
            'benchmark_returns': benchmark, 'industry_returns': industry_returns,
            'calendar': calendar}


def _target_beta(row, settings):
    if settings.get('target_mode', 'constant') == 'constant':
        return float(settings['target_beta'])
    if settings['target_mode'] != 'volatility_scaled':
        raise ValueError(f"Unknown beta target mode: {settings['target_mode']}")
    volatility = float(row.get('benchmark_vol_annual', np.nan))
    if not np.isfinite(volatility) or volatility <= 0:
        return np.nan
    value = float(settings.get('base_beta', 1.0)) * float(settings.get('benchmark_volatility_target', .20)) / volatility
    return float(np.clip(value, settings.get('target_beta_floor', 0), settings.get('target_beta_ceiling', 1.5)))


def _raw_beta_mix(row, settings, beta_settings, allow_cash):
    """Solve the beta blend, explicitly recording infeasible target betas."""
    target = _target_beta(row, settings)
    fallback = float(settings.get('fallback_rf_fraction', .5))
    result = {'raw_rf_fraction': fallback, 'raw_exposure_multiplier': 1.0,
              'beta_target': target, 'beta_unconstrained_rf_fraction': np.nan,
              'beta_target_feasible': False, 'beta_allocation_reason': 'unavailable_estimate'}
    if not bool(row.get('estimation_ready', False)) or not np.isfinite(target):
        return result
    rf, industry = float(row['beta_rf']), float(row['beta_industry'])
    gap = rf - industry
    gap_se = float(row.get('beta_gap_se', np.nan))
    confidence = float(beta_settings.get('gap_confidence_z', 1.96))
    stable = abs(gap) > float(beta_settings.get('min_beta_gap', .10))
    if confidence > 0:
        stable &= np.isfinite(gap_se) and abs(gap) > confidence * gap_se
    low, high = min(rf, industry), max(rf, industry)
    feasible = low - 1e-12 <= target <= high + 1e-12
    result['beta_target_feasible'] = bool(feasible)
    if allow_cash and 0 <= target < low and low > 0:
        # Cash supplies the missing beta range. Pick the endpoint that requires
        # the least equity reduction; never assume the industry leg is safer.
        result.update(raw_rf_fraction=1.0 if rf <= industry else 0.0,
                      raw_exposure_multiplier=float(np.clip(target / low, 0, 1)),
                      beta_target_feasible=True, beta_allocation_reason='cash_needed_below_equity_beta_hull')
        return result
    if not stable:
        result['beta_allocation_reason'] = 'insufficient_beta_gap_use_fixed_blend'
        return result
    unconstrained = (target - industry) / gap
    result['beta_unconstrained_rf_fraction'] = unconstrained
    if feasible:
        result.update(raw_rf_fraction=float(np.clip(unconstrained, 0, 1)),
                      beta_allocation_reason='solved_beta_target')
    else:
        closest_rf = abs(rf - target) <= abs(industry - target)
        result.update(raw_rf_fraction=1.0 if closest_rf else 0.0,
                      beta_allocation_reason='target_outside_equity_beta_hull_choose_nearest_endpoint')
    return result


def _smooth(raw, previous, settings, kind):
    if previous is None:
        return float(np.clip(raw, 0, 1))
    value = previous + float(settings.get('smoothing_alpha', 1)) * (raw - previous)
    value = np.clip(value,
                    previous - float(settings.get('max_daily_' + kind + '_decrease', 1)),
                    previous + float(settings.get('max_daily_' + kind + '_increase', 1)))
    band = float(settings.get('rf_fraction_band' if kind == 'rf_fraction' else 'equity_multiplier_band', .05))
    if abs(value - previous) < band:
        value = previous
    return float(np.clip(value, 0, 1))


def _candidate_specifications(settings):
    specifications = [
        {'portfolio': 'RF_ONLY', 'kind': 'fixed', 'rf_fraction': 1., 'equity_multiplier': 1., 'description': 'Fixed RF stock-selection baseline'},
        {'portfolio': 'INDUSTRY_ONLY', 'kind': 'fixed', 'rf_fraction': 0., 'equity_multiplier': 1., 'description': 'Industry basket with the same RF industry budgets'},
        {'portfolio': 'DYNAMIC_BETA', 'kind': 'dynamic', 'rf_fraction': np.nan, 'equity_multiplier': 1., 'description': 'Target beta within the fully invested stock/index blend'},
        {'portfolio': 'DYNAMIC_BETA_CASH', 'kind': 'dynamic_cash', 'rf_fraction': np.nan, 'equity_multiplier': np.nan, 'description': 'Target beta with cash when below both positive leg betas'},
        {'portfolio': 'RF_VOL_CASH', 'kind': 'saved_volatility', 'rf_fraction': 1., 'equity_multiplier': np.nan, 'description': 'Original V2 RF_VOL exposure decisions reused unchanged'},
    ]
    for fraction in settings.get('fixed_rf_fractions', [.25, .50, .75]):
        fraction = float(fraction)
        if not np.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError('Fixed RF fractions must lie strictly between zero and one')
        label = format(100 * fraction, '.15g').replace('.', 'p').replace('-', 'm').replace('+', '')
        specifications.insert(-3, {
            'portfolio': f'FIXED_RF_{label}', 'kind': 'fixed',
            'rf_fraction': fraction, 'equity_multiplier': 1.,
            'description': f'{100 * fraction:g}% RF / {100 * (1 - fraction):g}% matching industry basket',
        })
    names = [item['portfolio'] for item in specifications]
    if len(names) != len(set(names)):
        raise ValueError('Fixed fractions produce indistinguishable candidate labels; use fewer distinct fractions')
    requested = settings.get('candidates', [item['portfolio'] for item in specifications])
    if not settings.get('include_vol_cash_control', True):
        requested = [name for name in requested if name != 'RF_VOL_CASH']
    if not requested:
        raise ValueError('At least one stock/index allocation candidate is required')
    unknown = set(requested).difference(item['portfolio'] for item in specifications)
    if unknown or len(requested) != len(set(requested)):
        raise ValueError(f'Unknown or duplicate allocation candidates: {sorted(unknown)}')
    by_name = {item['portfolio']: item for item in specifications}
    return pd.DataFrame([by_name[name] for name in requested])


def build_allocation_decisions(beta_result, reference, saved_decisions, cfg, run_dir):
    """Freeze stock/index/cash orders using only information at each signal close."""
    ref = reference['daily'].copy()
    betas = beta_result['daily'].copy()
    for frame in [ref, betas]:
        for key in ['signal_date', 'execution_date']:
            frame[key] = pd.to_datetime(frame[key], errors='raise').dt.normalize()
        if frame.signal_date.duplicated().any() or frame.execution_date.duplicated().any():
            raise ValueError('Allocation signal and execution dates must be unique')
    if set(ref.signal_date) != set(betas.signal_date):
        raise ValueError('Beta estimates and reference dates must match exactly')
    beta_columns = [key for key in betas if key.startswith('beta_') or key in {
        'estimation_ready', 'benchmark_vol_annual', 'rf_vol_annual', 'industry_vol_annual',
        'rf_residual_vol_annual', 'industry_residual_vol_annual', 'active_tracking_error_annual',
        'rf_industry_correlation', 'rf_r_squared', 'industry_r_squared',
    }]
    common = ref.merge(betas[['signal_date', 'execution_date'] + beta_columns],
                       on='signal_date', suffixes=('', '_beta'), validate='one_to_one')
    if not common.execution_date.eq(common.execution_date_beta).all():
        raise ValueError('Beta and reference execution dates disagree')
    common = common.drop(columns='execution_date_beta').sort_values('signal_date')
    if not (common.execution_date > common.signal_date).all():
        raise ValueError('Allocation trades must occur after their signal closes')
    specifications = _candidate_specifications(cfg['allocation'])
    saved_vol = None
    if 'RF_VOL_CASH' in set(specifications.portfolio):
        if saved_decisions is None:
            raise ValueError('RF_VOL_CASH requires saved V2 RF_VOL execution decisions')
        saved_vol = saved_decisions.loc[saved_decisions.portfolio.eq('RF_VOL')].copy()
        for key in ['signal_date', 'execution_date']:
            saved_vol[key] = pd.to_datetime(saved_vol[key], errors='raise').dt.normalize()
        if saved_vol.signal_date.duplicated().any() or set(saved_vol.signal_date) != set(common.signal_date):
            raise ValueError('Saved RF_VOL decisions must cover each new reference signal exactly once')
        saved_vol = saved_vol.set_index('signal_date')
    settings = cfg['allocation']
    carry_limit = int(cfg['beta'].get('maximum_estimate_carry_sessions', 3))
    calendar = pd.DatetimeIndex(beta_result.get('calendar', common.signal_date))
    positions = calendar.get_indexer(common.signal_date)
    # Use the market calendar, not row count: a missing signal row must not
    # extend a carry's actual age in trading sessions.
    if (positions < 0).any():
        raise ValueError('Allocation signals are outside the configured calendar')
    records = []
    for spec in specifications.to_dict('records'):
        previous_w = previous_e = None
        last_valid = None
        for position, row in zip(positions, common.to_dict('records')):
            name, kind = spec['portfolio'], spec['kind']
            details = {'beta_target': np.nan, 'beta_unconstrained_rf_fraction': np.nan,
                       'beta_target_feasible': False, 'beta_allocation_reason': kind,
                       'beta_estimate_carry_sessions': 0}
            if kind == 'fixed':
                raw_w, raw_e = float(spec['rf_fraction']), float(spec['equity_multiplier'])
            elif kind == 'saved_volatility':
                source = saved_vol.loc[row['signal_date']]
                if pd.Timestamp(source.execution_date) != row['execution_date']:
                    raise ValueError('Saved RF_VOL execution date differs from the V2.1 reference')
                raw_w = 1.0
                raw_e = float(source.exposure_multiplier)
                details['beta_allocation_reason'] = 'reuse_original_volatility_execution_decision'
                for key in ['forecast_ready', 'volatility_forecast_annual', 'vol_status', 'risk_history_end']:
                    if key in source:
                        details[key] = source[key]
            else:
                details.update(_raw_beta_mix(row, settings, cfg['beta'], kind == 'dynamic_cash'))
                raw_w = float(details.pop('raw_rf_fraction'))
                raw_e = float(details.pop('raw_exposure_multiplier'))
                missing = not bool(row['estimation_ready']) or not np.isfinite(details['beta_target'])
                if not missing:
                    last_valid = {'position': int(position), 'rf_fraction': raw_w,
                                  'equity_multiplier': raw_e, 'beta_target': details['beta_target']}
                elif last_valid is not None and int(position) - last_valid['position'] <= carry_limit:
                    raw_w, raw_e = last_valid['rf_fraction'], last_valid['equity_multiplier']
                    details.update(beta_estimate_carry_sessions=int(position) - last_valid['position'],
                                   beta_allocation_reason='carry_previous_allocation_unavailable_estimate')
                else:
                    details['beta_allocation_reason'] = 'fallback_fixed_blend_unavailable_estimate'
            if not np.isfinite(raw_w) or not np.isfinite(raw_e) or not 0 <= raw_w <= 1 or not 0 <= raw_e <= 1:
                raise ValueError(f'Invalid unlevered allocation for {name} at {row["signal_date"]}')
            if kind in {'fixed', 'saved_volatility'}:
                weight, equity = raw_w, raw_e
            else:
                weight = _smooth(raw_w, previous_w, settings, 'rf_fraction')
                equity = _smooth(raw_e, previous_e, settings, 'equity')
            changed_w = previous_w is None or abs(weight - previous_w) > 1e-12
            changed_e = previous_e is None or abs(equity - previous_e) > 1e-12
            rf_beta, industry_beta = float(row['beta_rf']), float(row['beta_industry'])
            raw_beta = raw_e * (raw_w * rf_beta + (1 - raw_w) * industry_beta)
            projected = equity * (weight * rf_beta + (1 - weight) * industry_beta)
            target = details['beta_target']
            records.append({**row, **details, 'portfolio': name,
                            'raw_rf_fraction': raw_w, 'rf_fraction': weight, 'stock_fraction': weight,
                            'raw_exposure_multiplier': raw_e, 'exposure_multiplier': equity,
                            'rf_fraction_changed': changed_w, 'equity_multiplier_changed': changed_e,
                            'allocation_changed': bool(changed_w or changed_e),
                            'exposure_changed': bool(changed_w or changed_e),
                            'beta_raw_projected': raw_beta, 'projected_beta': projected,
                            'beta_target_gap': projected - target if np.isfinite(target) else np.nan,
                            'forecast_ready': bool(details.get('forecast_ready', row['estimation_ready'])) and bool(row['rf_available']),
                            'success': bool(row['rf_available']), 'formation_date': row['rf_formation_date']})
            previous_w, previous_e = weight, equity
    decisions = pd.DataFrame.from_records(records)
    directory = Path(run_dir) / 'allocation'
    directory.mkdir(parents=True, exist_ok=True)
    _save_frame(directory / 'decisions.parquet', decisions)
    specifications.to_csv(directory / 'candidate_specs.csv', index=False)
    atomic_json(directory / 'specification.json', {
        'dynamic_beta': 'Long-only mix of the RF basket and matching industry basket; same intended RF cash remains',
        'formula': 'w=(target_beta-beta_industry)/(beta_rf-beta_industry)',
        'infeasible_target': 'Select whichever equity endpoint has beta closest to the target; record target gap instead of claiming target achieved',
        'cash_extension': 'If the nonnegative target is below both positive estimated betas, use the lower-beta endpoint and scale equity by target/minimum_beta',
        'weak_beta_difference': 'Use the configured fixed RF/index blend when the slope gap is too small or uncertain',
        'missing_estimates': 'Carry the last raw allocation for a bounded number of signal sessions, then return to the configured fixed RF/index blend',
        'smoothing': 'Bounds, smoothing, trading bands and daily change limits act after raw beta targeting and may leave a target gap',
        'saved_volatility': 'RF_VOL_CASH reuses the completed V2 applied exposure schedule without estimating a new volatility model',
        'industry_budgets': 'Every allocation uses the same current unscaled RF industry budgets; no industry rotation or change-in-point filter',
        'execution': 'Signals are frozen at close and implemented at the following open; estimated beta is not realized beta or a guaranteed loss bound',
    })
    return {'decisions': decisions, 'daily': decisions, 'candidate_specs': specifications}
