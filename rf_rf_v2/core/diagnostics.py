"""Performance, matched-control attribution and loss-driver research diagnostics.

All forward returns are consumed here for evaluation only. None are fed back to
feature construction, industry selection or portfolio targets. Accounting PnL,
matched counterfactuals and predictive diagnostics are labelled separately.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score

from .panels import MonthlyPanel, read_months, iter_months, write_month_partition
from .cache import atomic_json


def _lazy_ledger(frame):
    return frame.scan() if hasattr(frame, 'scan') else pl.from_pandas(frame).lazy()


def _collect_small(scan):
    """Collect only projected, grouped report outputs, never the full ledger."""
    return scan.collect(engine='streaming').to_pandas()


def _save(folder, name, frame, large=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if isinstance(frame, MonthlyPanel):
        path = folder / f'{name}_manifest.json'
        atomic_json(path, frame.manifest())
        return str(path)
    if large:
        path = folder / f'{name}.parquet'
        pl.from_pandas(frame.reset_index(drop=True)).write_parquet(path)
    else:
        path = folder / f'{name}.csv'
        frame.to_csv(path, index=False)
    return str(path)


def _column(frame, candidates, default=None):
    for name in candidates:
        if name in frame:
            return frame[name]
    if default is not None:
        return pd.Series(default, index=frame.index)
    raise KeyError(f'Required output column missing; expected one of {candidates}')


def _canonical_daily(frame):
    x = frame.copy()
    x['trade_date'] = pd.to_datetime(_column(x, ['trade_date', 'date'])).dt.normalize()
    x['net_return'] = pd.to_numeric(_column(x, ['net_return', 'return_net', 'daily_return']), errors='coerce')
    x['nav'] = pd.to_numeric(_column(x, ['nav', 'net_nav', 'portfolio_value']), errors='coerce')
    x['costs_cash'] = pd.to_numeric(_column(x, ['costs_cash', 'cost_cash', 'costs', 'transaction_cost'], 0.0), errors='coerce')
    x['gross_addback_return'] = pd.to_numeric(_column(x, ['gross_addback_return', 'gross_return'], np.nan), errors='coerce')
    if not np.isfinite(x.net_return).all() or not np.isfinite(x.nav).all() or x.nav.le(0).any():
        raise ValueError('Daily performance contains missing/nonfinite returns or nonpositive NAV; do not silently drop these observations.')
    if x.duplicated(['trade_date', 'portfolio']).any():
        raise ValueError('Duplicate portfolio/daily-result keys')
    return x.sort_values(['portfolio', 'trade_date'])


def performance_stats(returns, annualization=252, risk_free_rate=0.0):
    r = pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if r.empty:
        return {'observations': 0, 'total_return': np.nan, 'cagr': np.nan, 'volatility': np.nan,
                'sharpe': np.nan, 'max_drawdown': np.nan, 'calmar': np.nan}
    if (r < -1 - 1e-8).any():
        raise ValueError('A reported portfolio daily return is below -100%')
    wealth = np.r_[1.0, np.cumprod(1 + r.to_numpy())]
    total = wealth[-1] - 1
    cagr = wealth[-1] ** (annualization / len(r)) - 1 if wealth[-1] > 0 else -1.0
    vol = r.std(ddof=1) * np.sqrt(annualization) if len(r) > 1 else np.nan
    rf_daily = (1 + risk_free_rate) ** (1 / annualization) - 1
    sharpe = (r.mean() - rf_daily) * annualization / vol if vol > 0 else np.nan
    max_dd = float(np.min(wealth / np.maximum.accumulate(wealth) - 1))
    return {'observations': len(r), 'total_return': total, 'cagr': cagr, 'volatility': vol,
            'sharpe': sharpe, 'max_drawdown': max_dd,
            'calmar': cagr / abs(max_dd) if max_dd < 0 else np.nan}


def _monthly_returns(daily, calendar):
    x = daily.copy()
    x['month'] = x.trade_date.dt.to_period('M')
    calendar = pd.DatetimeIndex(calendar)
    expected = pd.DataFrame({'date': calendar, 'month': calendar.to_period('M')}).groupby('month').date.agg(['min', 'max'])
    rows = []
    for (portfolio, month), g in x.groupby(['portfolio', 'month'], sort=True):
        expected_dates = calendar[calendar.to_period('M') == month]
        complete = (month in expected.index and len(g) == len(expected_dates) and
                    g.trade_date.min() == expected.loc[month, 'min'] and g.trade_date.max() == expected.loc[month, 'max'])
        # An unconfirmed terminal calendar month remains partial.
        complete = bool(complete and calendar[-1] >= month.end_time.normalize())
        rows.append({'portfolio': portfolio, 'month': str(month), 'trade_date': g.trade_date.max(),
                     'first_date': g.trade_date.min(), 'complete_month': complete,
                     'net_return': float((1 + g.net_return).prod() - 1),
                     'gross_addback_return': float((1 + g.gross_addback_return).prod() - 1),
                     'costs_cash': g.costs_cash.sum(), 'ending_nav': g.nav.iloc[-1]})
    return pd.DataFrame(rows)


def _paired_comparisons(monthly, cfg, daily=None):
    dcfg = cfg['diagnostics']
    if int(dcfg['bootstrap_block_months']) < 1 or int(dcfg['bootstrap_resamples']) < 0:
        raise ValueError('Bootstrap block months must be positive and resamples nonnegative.')
    start = pd.Timestamp(dcfg['evaluation_start']).to_period('M')
    end = None if dcfg.get('evaluation_end') is None else pd.Timestamp(dcfg['evaluation_end']).to_period('M')
    m = monthly.loc[monthly.complete_month].copy()
    periods = pd.PeriodIndex(m.month, freq='M')
    m = m.loc[(periods >= start) & (True if end is None else periods <= end)]
    pivot = m.pivot(index='month', columns='portfolio', values='net_return')
    pairs = [('C11', 'C10', 'RF conditional on selected industries'),
             ('C11', 'C01', 'Industry selection plus concentration conditional on RF'),
             ('C11', 'C00', 'Integrated versus broad matched universe'),
             ('C11', 'RF_NO_SELECTION', 'Value of RF1 feature selection'),
             ('C11', 'ALWAYS_DIFFUSION', 'Switching versus always diffusion'),
             ('C11', 'ALWAYS_REVERSAL', 'Switching versus always reversal')]
    rng = np.random.default_rng(cfg['models']['random_state'])
    rows, diffs = [], []
    for a, b, label in pairs:
        if a not in pivot or b not in pivot:
            continue
        matched = pivot[[a, b]].dropna()
        values = (matched[a] - matched[b]).to_numpy()
        n = len(values)
        if not n:
            continue
        lower = upper = np.nan
        n_boot = int(dcfg['bootstrap_resamples'])
        block = min(int(dcfg['bootstrap_block_months']), n)
        month_ordinals = pd.PeriodIndex(matched.index, freq='M').asi8
        contiguous = len(month_ordinals) < 2 or bool(np.all(np.diff(month_ordinals) == 1))
        if n >= int(dcfg['minimum_evaluation_months']) and n_boot > 0 and contiguous:
            starts = rng.integers(0, n, size=(n_boot, int(np.ceil(n / block))))
            idx = (starts[:, :, None] + np.arange(block)) % n
            samples = values[idx.reshape(n_boot, -1)[:, :n]].mean(axis=1)
            # Two primary comparisons: per-comparison97.5% interval => familywise>=95%.
            lower, upper = np.quantile(samples, [0.0125, 0.9875])
        # Acceptance drawdown must include intramonth losses. Monthly closing
        # returns are used for paired inference, never as a daily drawdown proxy.
        risk_basis = 'monthly_closing_returns_only; daily risk criterion unavailable'
        if daily is not None:
            matched_months = set(matched.index)
            risk = daily.loc[daily.portfolio.isin([a, b]) &
                             daily.trade_date.dt.to_period('M').astype(str).isin(matched_months)]
            risk = risk.pivot(index='trade_date', columns='portfolio', values='net_return').dropna()
            sa = performance_stats(risk[a], annualization=dcfg['annualization'])
            sb = performance_stats(risk[b], annualization=dcfg['annualization'])
            risk_basis = 'daily_returns_in_the_matched_complete_evaluation_months'
        else:
            sa = performance_stats(matched[a], annualization=12)
            sb = performance_stats(matched[b], annualization=12)
        primary = (a, b) in {('C11', 'C10'), ('C11', 'C01')}
        cagr_diff_pp = (sa['cagr'] - sb['cagr']) * 100
        dd_worse_pp = (abs(sa['max_drawdown']) - abs(sb['max_drawdown'])) * 100
        enough = n >= int(dcfg['minimum_evaluation_months']) and contiguous
        rows.append({'strategy': a, 'comparator': b, 'question': label, 'primary': primary,
                     'first_month': matched.index.min(), 'last_month': matched.index.max(),
                     'complete_months': n, 'mean_monthly_difference': values.mean(),
                     'consecutive_calendar_months': contiguous, 'risk_metric_basis': risk_basis,
                     'positive_difference_fraction': (values > 0).mean(),
                     'cagr_difference_pp': cagr_diff_pp, 'additional_drawdown_pp': dd_worse_pp,
                     'mean_difference_ci_lower': lower, 'mean_difference_ci_upper': upper,
                     'confidence': '97.5% two-sided circular moving-block bootstrap',
                     'economic_threshold_met': enough and cagr_diff_pp >= dcfg['minimum_net_cagr_improvement_pp'],
                     'drawdown_threshold_met': enough and daily is not None and dd_worse_pp <= dcfg['max_additional_drawdown_pp'],
                     'statistical_threshold_met': enough and np.isfinite(lower) and lower > 0,
                     'qualification': 'Retrospective, assumption-dependent; prior research exposure remains.'})
        diffs.extend({'month': month, 'strategy': a, 'comparator': b, 'difference': v}
                     for month, v in zip(matched.index, values))
    if {'C00', 'C10', 'C01', 'C11'}.issubset(pivot):
        q = pivot[['C00', 'C10', 'C01', 'C11']].dropna()
        interaction = ((q.C11 - q.C10) - (q.C01 - q.C00)).rename('interaction').reset_index()
    else:
        interaction = pd.DataFrame(columns=['month', 'interaction'])
    return pd.DataFrame(rows), pd.DataFrame(diffs), interaction


def _known_regimes(data, features, daily, cfg):
    m = features['industry_monthly'].copy()
    m['formation_date'] = pd.to_datetime(m.formation_date)
    m = m.groupby('formation_date', as_index=False).regime.first()
    cal = pd.DatetimeIndex(data['calendar'])
    lag = cfg['portfolio']['execution_lag_sessions']
    events = []
    for row in m.itertuples(index=False):
        pos = cal.get_indexer([row.formation_date])[0]
        if pos >= 0 and pos + lag < len(cal):
            events.append({'known_at': cal[pos + lag], 'regime': row.regime})
    if not events:
        return pd.DataFrame(columns=['trade_date', 'regime'])
    dates = pd.DataFrame({'trade_date': sorted(daily.trade_date.unique())})
    return pd.merge_asof(dates, pd.DataFrame(events).sort_values('known_at'),
                         left_on='trade_date', right_on='known_at', direction='backward')


def _prediction_diagnostics(predictions, labels, features, portfolio_end, cfg, folder):
    """Evaluate one complete formation cohort at a time, retaining compact reports."""
    raw_panel = features['panel']
    paths, counts, summaries = {}, {}, {}
    for date, forecast in predictions.groupby('formation_date', sort=True):
        date = pd.Timestamp(date)
        outcomes = read_months(labels, [date])
        raw = read_months(raw_panel, [date])
        part = _prediction_diagnostics_frame(forecast, outcomes, {'panel': raw}, portfolio_end, cfg)
        detailed = part.pop('prediction_outcomes')
        paths[date] = write_month_partition(Path(folder) / 'prediction_outcomes', date, detailed)
        counts[date] = len(detailed)
        for name, frame in part.items():
            summaries.setdefault(name, []).append(frame)
        del raw, outcomes, detailed, part
    result = {name: pd.concat(frames, ignore_index=True) for name, frames in summaries.items()}
    for name in ['predictive_monthly', 'predictive_cohort_coverage', 'predictive_industry_monthly',
                 'score_quantiles', 'group_permutation_sensitivity', 'raw_factor_spreads']:
        result.setdefault(name, pd.DataFrame())
    result['prediction_outcomes'] = MonthlyPanel(paths, counts)
    return result


def _prediction_diagnostics_frame(predictions, labels, features, portfolio_end, cfg):
    keys = ['formation_date', 'ts_code']
    p = predictions.copy(deep=False)
    l = labels.copy(deep=False)
    for x in [p, l]:
        x['formation_date'] = pd.to_datetime(x.formation_date)
    label_columns = [c for c in ['target_entry_at', 'target_exit_at', 'label_available_at', 'forward_return',
                                'label', 'return_status', 'cohort_passed', 'cohort_outcome_coverage',
                                'is_outcome_assumption', 'label_population', 'outcome_source_at'] if c in l]
    x = p.merge(l[keys + label_columns], on=keys, how='left', validate='one_to_one')
    end_at = pd.Timestamp(portfolio_end).normalize() + pd.Timedelta(hours=16)
    x['primary_complete_period'] = pd.to_datetime(x.target_exit_at).le(end_at)
    x['outcome_available_by_portfolio_end'] = pd.to_datetime(x.label_available_at).le(end_at)
    x['post_portfolio_outcome'] = pd.to_datetime(x.target_exit_at).gt(end_at)
    x['primary_outcome_cohort_qualified'] = (x.primary_complete_period & x.outcome_available_by_portfolio_end &
                                              x.cohort_passed.fillna(False))
    valid = x.loc[x.primary_outcome_cohort_qualified & np.isfinite(x.forward_return) & np.isfinite(x.score)].copy()
    score_cols = [c for c in valid if c == 'score' or c == 'score_all_features' or c.startswith('score_permuted_')]
    metric_rows, sector_rows, quantiles, permutation_rows = [], [], [], []
    minimum = cfg['diagnostics']['minimum_ic_stocks']
    groups = cfg['diagnostics']['score_groups']
    if minimum < 2 or groups < 2:
        raise ValueError('Prediction diagnostics require at least two stocks and two score groups.')
    for date, g in valid.groupby('formation_date', sort=True):
        for score_col in score_cols:
            h = g.loc[np.isfinite(g[score_col])]
            extreme = h.loc[h.label.notna()]
            auc = roc_auc_score(extreme.label.astype(int), extreme[score_col]) if extreme.label.nunique() == 2 else np.nan
            ic = h[score_col].corr(h.forward_return, method='spearman') if len(h) >= minimum and h[score_col].nunique() > 1 else np.nan
            inside = []
            for industry, sub in h.groupby('index_code'):
                sic = sub[score_col].corr(sub.forward_return, method='spearman') if len(sub) >= minimum and sub[score_col].nunique() > 1 and sub.forward_return.nunique() > 1 else np.nan
                sector_rows.append({'formation_date': date, 'index_code': industry, 'score_variant': score_col,
                                    'stocks': len(sub), 'within_industry_rank_ic': sic})
                if np.isfinite(sic):
                    inside.append(sic)
            metric_rows.append({'formation_date': date, 'score_variant': score_col, 'stocks': len(h),
                                'extreme_labeled_stocks': len(extreme), 'extreme_auc': auc,
                                'global_rank_ic': ic, 'equal_industry_rank_ic': np.mean(inside) if inside else np.nan,
                                'outcome_coverage': h.cohort_outcome_coverage.iloc[0] if len(h) else np.nan})
        for industry, sub in g.groupby('index_code'):
            if len(sub) < max(minimum, groups):
                continue
            ordered = sub.sort_values(['score', 'ts_code'], kind='stable').copy()
            ordered['group'] = np.minimum(np.arange(len(ordered)) * groups // len(ordered) + 1, groups)
            for group, block in ordered.groupby('group'):
                quantiles.append({'formation_date': date, 'index_code': industry, 'score_group': group,
                                  'stocks': len(block), 'forward_return': block.forward_return.mean()})
    metrics = pd.DataFrame(metric_rows)
    if len(metrics):
        baseline = metrics.loc[metrics.score_variant.eq('score'), ['formation_date', 'equal_industry_rank_ic', 'extreme_auc']]
        for variant in [c for c in score_cols if c.startswith('score_permuted_')]:
            alt = metrics.loc[metrics.score_variant.eq(variant)].merge(baseline, on='formation_date', suffixes=('_permuted', '_baseline'))
            for row in alt.itertuples(index=False):
                permutation_rows.append({'formation_date': row.formation_date, 'group': variant.removeprefix('score_permuted_'),
                    'baseline_minus_permuted_within_industry_ic': row.equal_industry_rank_ic_baseline - row.equal_industry_rank_ic_permuted,
                    'baseline_minus_permuted_auc': row.extreme_auc_baseline - row.extreme_auc_permuted,
                    'interpretation': 'Same-model group permutation sensitivity; not causal portfolio alpha.'})
    q = pd.DataFrame(quantiles)
    quantile_month = q.groupby(['formation_date', 'score_group'], as_index=False).agg(
        mean_industry_forward_return=('forward_return', 'mean'), industry_count=('index_code', 'nunique')) if len(q) else q
    # Raw-factor gross spreads support investigation, never model/parameter selection.
    raw = features['panel']
    feature_cols = [c for c in raw if len(c) == 3 and c.startswith('F') and c[1:].isdigit()]
    outcomes = valid[keys + ['index_code', 'forward_return']]
    factor_rows = []
    frac = cfg['diagnostics']['factor_spread_fraction']
    if not 0 < frac <= 0.5:
        raise ValueError('diagnostics.factor_spread_fraction must be in (0, .5].')
    for feature in feature_cols:
        # Work on one factor at a time: copying the full 40-column join on
        # every iteration needlessly multiplies peak working memory.
        y = outcomes.merge(raw[keys + [feature]], on=keys, validate='one_to_one')
        z = y.loc[np.isfinite(y[feature])].copy()
        z = z.sort_values(['formation_date', 'index_code', feature, 'ts_code'], kind='stable')
        grp = z.groupby(['formation_date', 'index_code'], sort=False)
        z['_n'] = grp[feature].transform('size')
        z['_rank'] = grp.cumcount()
        z['_k'] = np.floor(z['_n'] * frac).astype(int)
        z = z.loc[(z['_n'] >= minimum) & (z['_k'] > 0)]
        z['_tail'] = np.where(z._rank < z._k, 'low', np.where(z._rank >= z._n - z._k, 'high', 'middle'))
        means = z.loc[z._tail.ne('middle')].groupby(['formation_date', 'index_code', '_tail']).forward_return.mean().unstack('_tail')
        if {'high', 'low'}.issubset(means):
            spread = (means.high - means.low).groupby('formation_date').mean()
            factor_rows.extend({'formation_date': date, 'feature_id': feature,
                                'high_minus_low_gross_return': value,
                                'interpretation': 'Equal-industry raw-factor tail spread on observed outcomes; no costs, not RF alpha.'}
                               for date, value in spread.items())
    coverage_rows = []
    for date, block in x.groupby('formation_date', sort=True):
        coverage_rows.append({'formation_date': date, 'predicted_stocks': int(np.isfinite(block.score).sum()),
            'original_forecast_rows': len(block), 'resolved_outcomes': int(np.isfinite(block.forward_return).sum()),
            'complete_period_by_portfolio_end': bool(block.primary_complete_period.all()),
            'cohort_passed': bool(block.cohort_passed.fillna(False).all()),
            'primary_evaluable_stocks': int((block.primary_outcome_cohort_qualified &
                                           np.isfinite(block.score) & np.isfinite(block.forward_return)).sum()),
            'original_cohort_outcome_coverage': block.cohort_outcome_coverage.iloc[0] if len(block) else np.nan})
    return {'prediction_outcomes': x, 'predictive_monthly': metrics,
            'predictive_cohort_coverage': pd.DataFrame(coverage_rows),
            'predictive_industry_monthly': pd.DataFrame(sector_rows),
            'score_quantiles': quantile_month,
            'group_permutation_sensitivity': pd.DataFrame(permutation_rows),
            'raw_factor_spreads': pd.DataFrame(factor_rows)}


def _input_reliance(predictions, raw_panel, cfg, folder):
    paths, counts, switches = {}, {}, []
    for date, forecast in predictions.groupby('formation_date', sort=True):
        date = pd.Timestamp(date)
        raw = read_months(raw_panel, [date])
        missing, changed = _input_reliance_frame(forecast, raw, cfg)
        if len(missing):
            paths[date] = write_month_partition(Path(folder) / 'raw_missingness_score_association', date, missing)
            counts[date] = len(missing)
        if len(changed):
            switches.append(changed)
        del raw, missing, changed
    return MonthlyPanel(paths, counts), pd.concat(switches, ignore_index=True) if switches else pd.DataFrame()


def _input_reliance_frame(predictions, raw_panel, cfg):
    """Current-score perturbations and raw missingness associations, without fitting.

    Permutation effects are model sensitivities. Missingness comparisons are
    descriptive associations; they do not identify a factor's causal PnL.
    """
    keys = ['formation_date', 'ts_code']
    variants = [c for c in predictions if c.startswith('score_permuted_')]
    score_fields = keys + ['index_code', 'score'] + variants
    predictions = predictions.loc[np.isfinite(predictions.score), score_fields].copy()
    predictions['formation_date'] = pd.to_datetime(predictions.formation_date)
    feature_columns = [f'F{i:02d}' for i in range(1, 41)]
    applicable_columns = [f'{f}__applicable' for f in feature_columns]
    raw_columns = keys + feature_columns + applicable_columns
    raw_column_positions = raw_panel.columns.get_indexer(raw_columns)
    if (raw_column_positions < 0).any():
        raise ValueError('Missing raw-factor applicability columns for input-reliance diagnostics')
    missing_rows, switch_rows = [], []
    minimum = int(cfg['diagnostics']['minimum_ic_stocks'])
    fraction = float(cfg['portfolio']['stock_fraction_within_industry'])
    # The full-horizon 80-column join can add hundreds of MB. Each formation
    # can be diagnosed independently with identical same-date comparisons.
    for formation, current in predictions.groupby('formation_date', sort=True):
        raw = read_months(raw_panel, [formation], columns=raw_columns)
        raw['formation_date'] = pd.to_datetime(raw.formation_date)
        x = current.merge(raw, on=keys, how='left', validate='one_to_one')
        for (date, industry), group in x.groupby(['formation_date', 'index_code'], sort=True):
            for variant in variants:
                block = group.loc[np.isfinite(group[variant])]
                if not len(block):
                    continue
                count = max(1, int(np.ceil(fraction * len(block))))
                baseline = set(block.sort_values(['score', 'ts_code'], ascending=[False, True]).head(count).ts_code)
                perturbed = set(block.sort_values([variant, 'ts_code'], ascending=[False, True]).head(count).ts_code)
                correlation = block.score.corr(block[variant], method='spearman') if block.score.nunique() > 1 and block[variant].nunique() > 1 else np.nan
                switch_rows.append({'formation_date': date, 'index_code': industry,
                    'input_group': variant.removeprefix('score_permuted_'), 'stocks': len(block),
                    'selected_count': count, 'top_selection_retention_fraction': len(baseline & perturbed) / count,
                    'mean_absolute_score_change': (block.score - block[variant]).abs().mean(),
                    'score_rank_correlation': correlation,
                    'interpretation': 'Same-model current-score perturbation, before outcomes/constraints; not causal alpha.'})
            if len(group) < minimum:
                continue
            for factor in feature_columns:
                applies = group[factor + '__applicable'].fillna(False).astype(bool)
                finite = np.isfinite(pd.to_numeric(group[factor], errors='coerce'))
                for name, flag, comparison in [
                    ('statistical_missing', applies & ~finite, applies & finite),
                    ('structural_inapplicability', ~applies, applies & finite),
                ]:
                    n_flag, n_comparison = int(flag.sum()), int(comparison.sum())
                    if not n_flag or not n_comparison:
                        continue
                    missing_rows.append({'formation_date': date, 'index_code': industry, 'feature_id': factor,
                        'missingness_kind': name, 'flagged_stocks': n_flag, 'observed_comparison_stocks': n_comparison,
                        'flagged_mean_score': group.loc[flag, 'score'].mean(),
                        'observed_mean_score': group.loc[comparison, 'score'].mean(),
                        'missing_minus_observed_score': group.loc[flag, 'score'].mean() - group.loc[comparison, 'score'].mean(),
                        'interpretation': 'Raw-input missingness/score association; not isolated model-flag importance or causal PnL.'})
    return pd.DataFrame(missing_rows), pd.DataFrame(switch_rows)


def _accounting_reconciliation(daily, portfolio_result, cfg):
    keys = ['portfolio', 'trade_date']
    fields = keys + ['nav', 'net_return', 'net_pnl', 'cash_interest', 'nav_reconciliation_error_cny']
    x = daily[[c for c in fields if c in daily]].copy()
    x['nav_start'] = daily.nav_start if 'nav_start' in daily else daily.nav / (1 + daily.net_return)
    x['nav_change_minus_booked_net_pnl_cash'] = x.nav - x.nav_start - x.net_pnl
    sectors = portfolio_result.get('sector_pnl', pd.DataFrame())
    if len(sectors):
        sums = _collect_small(_lazy_ledger(sectors).group_by(keys).agg(
            pl.col('net_pnl').sum().alias('sector_cash_net_pnl'),
            pl.col('return_contribution').sum().alias('sector_cash_return_contribution')))
        sums['trade_date'] = pd.to_datetime(sums.trade_date).dt.normalize()
        x = x.merge(sums, on=keys, how='left', validate='one_to_one')
        x['sector_cash_minus_booked_net_pnl_cash'] = x.sector_cash_net_pnl - x.net_pnl
        x['sector_cash_minus_daily_return'] = x.sector_cash_return_contribution - x.net_return
    stocks = portfolio_result.get('stock_pnl', pd.DataFrame())
    if len(stocks):
        sums = _collect_small(_lazy_ledger(stocks).group_by(keys).agg(pl.col('net_pnl').sum().alias('stock_net_pnl')))
        sums['trade_date'] = pd.to_datetime(sums.trade_date).dt.normalize()
        x = x.merge(sums, on=keys, how='left', validate='one_to_one')
        detail_portfolios = set(sums.portfolio.unique())
        x.loc[x.portfolio.isin(detail_portfolios), 'stock_net_pnl'] = x.loc[x.portfolio.isin(detail_portfolios), 'stock_net_pnl'].fillna(0)
        x['stock_plus_cash_interest_minus_booked_net_pnl_cash'] = x.stock_net_pnl + x.cash_interest - x.net_pnl
    error_columns = [c for c in x if c.endswith('_cash') or c == 'nav_reconciliation_error_cny']
    if 'sector_cash_minus_daily_return' in x:
        x['sector_return_error_as_cash'] = x.sector_cash_minus_daily_return * x.nav_start
        error_columns.append('sector_return_error_as_cash')
    x['maximum_absolute_reconciliation_error_cash'] = x[error_columns].abs().max(axis=1)
    tolerance = float(cfg['execution']['reconciliation_tolerance_cny'])
    x['reconciliation_pass'] = x.maximum_absolute_reconciliation_error_cash.le(tolerance)
    return x


def _target_style_exposures(targets, raw_panel, cfg):
    """Known-at-formation target characteristics; unfilled holdings can differ."""
    selected = cfg['diagnostics'].get('style_feature_ids',
        ['F01', 'F02', 'F05', 'F06', 'F11', 'F17', 'F18', 'F24', 'F25', 'F30'])
    if selected is None:
        selected = [f'F{i:02d}' for i in range(1, 41)]
    if len(selected) != len(set(selected)) or any(not isinstance(f, str) or f not in raw_panel or
        not (len(f) == 3 and f.startswith('F') and f[1:].isdigit()) for f in selected):
        raise ValueError('diagnostics.style_feature_ids must name implemented factor IDs')
    if targets.empty or not selected:
        return pd.DataFrame(), pd.DataFrame()
    keys = ['formation_date', 'ts_code']
    raw_columns = keys + ['index_code', 'eligible'] + selected
    rows = []
    for formation, current_targets in iter_months(targets):
        source = read_months(raw_panel, [formation], columns=raw_columns)
        source = source.loc[source.eligible, keys + ['index_code'] + selected].copy()
        source['formation_date'] = pd.to_datetime(source.formation_date)
        percentiles = source.groupby(['formation_date', 'index_code'])[selected].rank(method='average', pct=True)
        percentiles.columns = [c + '__percentile' for c in selected]
        source = pd.concat([source.drop(columns='index_code'), percentiles], axis=1)
        target = current_targets.copy()
        target['formation_date'] = pd.to_datetime(target.formation_date)
        target = target.merge(source, on=keys, how='left', validate='many_to_one')
        for (portfolio, date), block in target.groupby(['portfolio', 'formation_date'], sort=True):
            weights = block.target_weight.to_numpy(dtype=float)
            total = weights.sum()
            for feature in selected:
                raw = block[feature].to_numpy(dtype=float)
                ranks = block[feature + '__percentile'].to_numpy(dtype=float)
                finite = np.isfinite(raw) & np.isfinite(ranks)
                mass = weights[finite].sum()
                rows.append({'portfolio': portfolio, 'formation_date': date, 'feature_id': feature,
                    'invested_target_weight': total, 'feature_observed_target_weight': mass,
                    'coverage_of_invested_target_weight': mass / total if total > 0 else np.nan,
                    'weighted_raw_mean_on_observed': np.dot(weights[finite], raw[finite]) / mass if mass > 0 else np.nan,
                    'weighted_within_industry_percentile': np.dot(weights[finite], ranks[finite]) / mass if mass > 0 else np.nan,
                    'interpretation': 'Pre-execution target exposure, conditional on observed factors; not realized holdings or causal alpha.'})
    exposures = pd.DataFrame(rows)
    active = []
    if len(exposures):
        for comparator in ['C00', 'C10', 'C01']:
            baseline = exposures.loc[exposures.portfolio.eq(comparator), ['formation_date', 'feature_id', 'weighted_within_industry_percentile']]
            main = exposures.loc[exposures.portfolio.eq('C11')].merge(baseline, on=['formation_date', 'feature_id'], suffixes=('_main', '_comparator'))
            for row in main.itertuples(index=False):
                active.append({'formation_date': row.formation_date, 'feature_id': row.feature_id, 'comparator': comparator,
                    'active_within_industry_percentile': row.weighted_within_industry_percentile_main - row.weighted_within_industry_percentile_comparator,
                    'interpretation': 'Matched target-characteristic difference; does not attribute realized alpha.'})
    return exposures, pd.DataFrame(active)


def _drawdown_episodes(daily, limit):
    main = daily.loc[daily.portfolio.eq('C11')].sort_values('trade_date')
    if main.empty:
        return pd.DataFrame()
    initial = main.nav.iloc[0] / (1 + main.net_return.iloc[0])
    peak_value, peak_date, peak_is_initial_nav = initial, main.trade_date.iloc[0], True
    active, episodes = None, []
    for row in main.itertuples(index=False):
        if row.nav >= peak_value - 1e-8:
            if active is not None:
                active['recovery_date'] = row.trade_date
                episodes.append(active)
                active = None
            peak_value, peak_date, peak_is_initial_nav = row.nav, row.trade_date, False
        else:
            dd = row.nav / peak_value - 1
            if active is None:
                active = {'peak_date': peak_date, 'trough_date': row.trade_date,
                          'depth': dd, 'peak_nav': peak_value, 'trough_nav': row.nav,
                          'recovery_date': pd.NaT, 'peak_is_initial_nav': peak_is_initial_nav}
            elif dd < active['depth']:
                active.update(trough_date=row.trade_date, depth=dd, trough_nav=row.nav)
    if active is not None:
        episodes.append(active)
    return pd.DataFrame(episodes).sort_values('depth').head(limit) if episodes else pd.DataFrame(columns=['peak_date', 'trough_date', 'depth', 'recovery_date'])


def analyze_results(data, features, model_result, portfolio_result, labels, cohorts, cfg, run_dir):
    """Write reproducible performance/attribution reports after a user's research run."""
    folder = Path(run_dir) / 'analysis'
    folder.mkdir(parents=True, exist_ok=True)
    daily = _canonical_daily(portfolio_result['daily'])
    if daily.empty or not daily.portfolio.eq('C11').any():
        raise RuntimeError('No integrated portfolio results; inspect refit_audit and cohort_quality, not a fabricated performance table.')
    dcfg = cfg['diagnostics']
    print('Diagnostics: portfolio performance and matched-control comparisons', flush=True)
    summary_rows, annual_rows = [], []
    for portfolio, g in daily.groupby('portfolio'):
        stats = performance_stats(g.net_return, dcfg['annualization'], dcfg['risk_free_rate'])
        gross = performance_stats(g.gross_addback_return, dcfg['annualization'], dcfg['risk_free_rate'])
        summary_rows.append({'portfolio': portfolio, **stats, 'cost_addback_cagr': gross['cagr'],
                             'costs_cash': g.costs_cash.sum(), 'first_date': g.trade_date.min(), 'last_date': g.trade_date.max(),
                             'return_basis': 'Exploratory adjusted-return units; not certified raw-share fills.'})
        for year, block in g.groupby(g.trade_date.dt.year):
            annual_rows.append({'portfolio': portfolio, 'year': year,
                                **performance_stats(block.net_return, dcfg['annualization'], dcfg['risk_free_rate']),
                                'costs_cash': block.costs_cash.sum()})
    monthly = _monthly_returns(daily, data['calendar'])
    pairs, pair_returns, interaction = _paired_comparisons(monthly, cfg, daily)
    regimes = _known_regimes(data, features, daily, cfg)
    enriched = daily.merge(regimes[['trade_date', 'regime']], on='trade_date', how='left', suffixes=('', '_known'))
    regime_col = 'regime_known' if 'regime_known' in enriched else 'regime'
    regime_rows = []
    for (portfolio, regime), g in enriched.groupby(['portfolio', regime_col], dropna=False):
        regime_rows.append({'portfolio': portfolio, 'known_regime': regime,
                            **performance_stats(g.net_return, dcfg['annualization'], dcfg['risk_free_rate']),
                            'interpretation': 'Conditional known-regime observations; noncontiguous CAGR is descriptive.'})
    print('Diagnostics: monthly predictions, factor spreads and input sensitivity', flush=True)
    prediction = _prediction_diagnostics(model_result['predictions'], labels, features, daily.trade_date.max(), cfg, folder)
    missingness, input_switches = _input_reliance(model_result['predictions'], features['panel'], cfg, folder)
    style, active_style = _target_style_exposures(portfolio_result.get('targets', pd.DataFrame()), features['panel'], cfg)
    importance = model_result.get('feature_importance', pd.DataFrame()).copy()
    refit_audit = model_result.get('refit_audit', pd.DataFrame())
    if len(importance) and len(refit_audit):
        successful_dates = pd.to_datetime(refit_audit.loc[refit_audit.success & refit_audit.status.eq('success'), 'formation_date'])
        importance = importance.loc[pd.to_datetime(importance.formation_date).isin(successful_dates)].copy()
    dictionary = features.get('feature_dictionary', pd.DataFrame())
    if len(importance) and 'feature_id' not in importance:
        feature_key = next((c for c in ['factor', 'feature'] if c in importance), None)
        if feature_key is None:
            raise KeyError('RF factor importance has no factor/feature_id key')
        importance = importance.rename(columns={feature_key: 'feature_id'})
    if len(importance) and 'feature_id' in importance and 'feature_id' in dictionary:
        keep = [c for c in ['feature_id', 'name', 'group'] if c in dictionary]
        importance = importance.merge(dictionary[keep].drop_duplicates('feature_id'), on='feature_id', how='left')
    selection, stability, selection_periods = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    if len(importance):
        selected_col = next((c for c in ['selected', 'is_selected'] if c in importance), None)
        mean_col = next((c for c in ['importance_mean', 'importance', 'mean_auc_decrease'] if c in importance), None)
        if selected_col and mean_col:
            total_refits = importance.formation_date.nunique()
            selection = importance.groupby('feature_id').agg(admitted_refits=('feature_id', 'size'),
                selected_refits=(selected_col, 'sum'), selection_fraction_when_admitted=(selected_col, 'mean'),
                mean_oob_auc_decrease=(mean_col, 'mean')).reset_index()
            selection['total_successful_refits'] = total_refits
            selection['selection_fraction'] = selection.selected_refits / total_refits
            selection['admission_fraction'] = selection.admitted_refits / total_refits
            if 'feature_id' in dictionary:
                selection = dictionary[['feature_id']].drop_duplicates().merge(selection, on='feature_id', how='left')
                for column in ['admitted_refits', 'selected_refits', 'selection_fraction', 'admission_fraction']:
                    selection[column] = selection[column].fillna(0)
                selection['total_successful_refits'] = total_refits
            regime_lookup = features['industry_monthly'].groupby('formation_date').regime.first()
            importance['formation_date'] = pd.to_datetime(importance.formation_date)
            importance['year'] = importance.formation_date.dt.year
            importance['regime'] = importance.formation_date.map(regime_lookup)
            selection_periods = importance.groupby(['year', 'regime', 'feature_id'], dropna=False).agg(
                admitted_refits=('feature_id', 'size'), selected_refits=(selected_col, 'sum'),
                mean_oob_auc_decrease=(mean_col, 'mean')).reset_index()
            denominator = importance.groupby(['year', 'regime'], dropna=False).formation_date.nunique().rename('period_refits')
            selection_periods = selection_periods.merge(denominator.reset_index(), on=['year', 'regime'], how='left')
            selection_periods['selection_fraction'] = selection_periods.selected_refits / selection_periods.period_refits
            stability_rows, previous = [], None
            for date, block in importance.groupby('formation_date', sort=True):
                selected = set(block.loc[block[selected_col], 'feature_id'])
                union = selected | previous if previous is not None else set()
                stability_rows.append({'formation_date': date, 'selected_count': len(selected),
                    'jaccard_vs_previous_refit': len(selected & previous) / len(union) if union else np.nan,
                    'newly_selected_count': len(selected - previous) if previous is not None else np.nan,
                    'selected_feature_ids': json.dumps(sorted(selected))})
                previous = selected
            stability = pd.DataFrame(stability_rows)
    tables = {'performance_summary': pd.DataFrame(summary_rows), 'annual_performance': pd.DataFrame(annual_rows),
              'monthly_returns': monthly, 'matched_comparisons': pairs, 'matched_monthly_differences': pair_returns,
              'monthly_interaction': interaction, 'regime_performance': pd.DataFrame(regime_rows),
              'drawdown_episodes': _drawdown_episodes(daily, dcfg['maximum_drawdown_episodes']),
              'factor_selection_summary': selection, 'feature_importance_with_groups': importance,
              'factor_selection_by_year_regime': selection_periods, 'factor_selection_stability': stability,
              'raw_missingness_score_association': missingness, 'current_group_permutation_selection_sensitivity': input_switches,
              'target_style_exposures': style, 'active_target_style_exposures': active_style,
              'accounting_reconciliation': _accounting_reconciliation(daily, portfolio_result, cfg),
              **prediction}
    # Implementation penalties are accounting facts/counterfactuals, not mislabeled factor alpha.
    penalty_rows = []
    c00 = daily.loc[daily.portfolio.eq('C00')].set_index('trade_date').net_return
    for portfolio, g in daily.groupby('portfolio'):
        g = g.sort_values('trade_date')
        prev = g.nav_start if 'nav_start' in g else g.nav / (1 + g.net_return)
        cash = pd.to_numeric(_column(g, ['cash_weight', 'cash_fraction'], np.nan), errors='coerce')
        if cash.isna().all() and 'cash' in g:
            cash = g['cash'] / g.nav
        beginning_cash = g.cash.shift(1) if 'cash' in g else (cash * g.nav).shift(1)
        beginning_cash.iloc[0] = cfg['portfolio']['initial_capital_cny']
        beginning_cash_weight = beginning_cash / prev
        # Previous end cash is available before today's return. This estimate
        # remains approximate because opening trades change intraday exposure.
        cash_opportunity = float((beginning_cash_weight.to_numpy() * c00.reindex(g.trade_date).to_numpy()).sum())
        row = {'portfolio': portfolio, 'costs_cash': g.costs_cash.sum(),
                             'arithmetic_daily_cost_drag': float((g.costs_cash / prev).sum()),
                             'average_cash_weight': cash.mean(), 'average_beginning_cash_weight': beginning_cash_weight.mean(),
                             'cash_opportunity_arithmetic_estimate': cash_opportunity,
                             'interpretation': 'Costs are booked; cash opportunity uses beginning cash × C00 daily returns, ignores intraday cash changes, and is not additive causal alpha.'}
        sum_columns = ['commission_cny', 'slippage_cny', 'tax_cny', 'transfer_cny', 'terminal_pnl', 'cash_interest',
                       'attempted_buys', 'attempted_sells', 'filled_buys', 'filled_sells',
                       'unfilled_buy_count', 'unfilled_sell_count', 'partially_filled_buy_count', 'partially_filled_sell_count',
                       'unfilled_buy_notional_cny', 'unfilled_sell_notional_cny', 'gross_traded_notional_cny']
        for column in sum_columns:
            if column in g:
                row['total_' + column] = pd.to_numeric(g[column], errors='coerce').sum()
        for column in ['stale_exposure_weight', 'delisted_carry_exposure_weight', 'outstanding_sell_value', 'stock_count']:
            if column in g:
                row['average_' + column], row['maximum_' + column] = g[column].mean(), g[column].max()
        for column in ['max_participation', 'max_stock_weight']:
            if column in g:
                row['maximum_' + column] = g[column].max()
        if 'turnover_one_way' in g:
            row['annualized_one_way_turnover'] = g.turnover_one_way.mean() * dcfg['annualization']
        if {'rebalance_scheduled', 'rebalance_success'}.issubset(g):
            row['scheduled_rebalances'] = int(g.rebalance_scheduled.sum())
            row['skipped_rebalances'] = int((g.rebalance_scheduled & ~g.rebalance_success).sum())
        if 'stock_count' in g:
            row['zero_stock_days'] = int(g.stock_count.eq(0).sum())
        penalty_rows.append(row)
    tables['implementation_penalties'] = pd.DataFrame(penalty_rows)
    # Copy small execution audit tables; detailed ledgers remain in portfolio outputs.
    for key in ['execution_drag', 'events', 'decisions', 'schedule']:
        value = portfolio_result.get(key)
        if isinstance(value, pd.DataFrame):
            table_name = key if key.startswith('execution_') else f'execution_{key}'
            if len(value) <= 100000:
                tables[table_name] = value
            else:
                _save(folder, table_name, value, large=True)
    order_events = portfolio_result.get('events', pd.DataFrame())
    if len(order_events):
        tables['execution_order_rejection_summary'] = _collect_small(
            _lazy_ledger(order_events).group_by(['portfolio', 'event_type', 'reason', 'side']).agg(
                pl.len().alias('event_count'),
                pl.col('requested_notional_cny').sum().alias('requested_notional_cny'),
                pl.col('filled_notional_cny').sum().alias('filled_notional_cny')))
    stock_pnl = portfolio_result.get('stock_pnl', pd.DataFrame())
    sector_pnl = portfolio_result.get('sector_pnl', pd.DataFrame())
    for kind, frame, key in [('stock', stock_pnl, 'ts_code'), ('industry', sector_pnl, 'index_code')]:
        if not len(frame) or key not in frame:
            continue
        print(f"Diagnostics: {kind} contributions from {len(frame):,} ledger rows (projected disk scans)", flush=True)
        scan = _lazy_ledger(frame)
        schema = scan.collect_schema()
        net_col = next((c for c in ['net_pnl', 'pnl_net', 'total_pnl', 'pnl'] if c in schema), None)
        if net_col is None:
            raise KeyError(f'{kind} PnL has no net contribution column; attribution cannot be fabricated')
        numeric = [c for c, dtype in schema.items() if dtype.is_numeric() and
                   ('pnl' in c or 'cost' in c or c in ['cash_interest', 'commission_cny', 'slippage_cny', 'tax_cny', 'transfer_cny'])]
        sums = [pl.col(c).sum() for c in numeric]
        aggregates = _collect_small(scan.group_by(['portfolio', key]).agg(sums))
        aggregates['net_contribution_of_initial_nav'] = aggregates[net_col] / cfg['portfolio']['initial_capital_cny']
        tables[f'{kind}_pnl_contributions'] = aggregates.sort_values(net_col, ascending=False)
        for period_name, frequency, pattern in [('monthly', 'M', '%Y-%m'), ('annual', 'Y', '%Y')]:
            period_pnl = _collect_small(scan.with_columns(pl.col('trade_date').dt.strftime(pattern).alias('period'))
                                       .group_by(['portfolio', 'period', key]).agg(sums))
            starts = daily.assign(period=daily.trade_date.dt.to_period(frequency).astype(str)).copy()
            starts['period_start_nav'] = starts.nav_start if 'nav_start' in starts else starts.nav / (1 + starts.net_return)
            starts = starts.groupby(['portfolio', 'period'], as_index=False).period_start_nav.first()
            period_pnl = period_pnl.merge(starts, on=['portfolio', 'period'], how='left', validate='many_to_one')
            period_pnl['period_return_contribution'] = period_pnl[net_col] / period_pnl.period_start_nav
            period_pnl['net_contribution_of_initial_nav'] = period_pnl[net_col] / cfg['portfolio']['initial_capital_cny']
            tables[f'{kind}_{period_name}_pnl_contributions'] = period_pnl
        if kind == 'industry':
            # Matched controls have equal initial capital; dollar differences
            # reconcile total-return differences with cash recorded separately.
            piv = aggregates.pivot(index=key, columns='portfolio', values=net_col).fillna(0)
            active_rows = []
            for comparator in ['C00', 'C10', 'C01']:
                if 'C11' in piv and comparator in piv:
                    for code, value in (piv.C11 - piv[comparator]).items():
                        active_rows.append({'index_code': code, 'strategy': 'C11', 'comparator': comparator,
                                            'active_pnl_cash': value,
                                            'active_total_return_contribution': value / cfg['portfolio']['initial_capital_cny']})
            tables['active_industry_contributions'] = pd.DataFrame(active_rows)
        episodes = tables['drawdown_episodes']
        episode_rows = []
        for episode_id, episode in episodes.reset_index(drop=True).iterrows():
            peak = pd.Timestamp(episode.peak_date).to_pydatetime()
            trough = pd.Timestamp(episode.trough_date).to_pydatetime()
            after_peak = pl.col('trade_date').ge(peak) if episode.get('peak_is_initial_nav', False) else pl.col('trade_date').gt(peak)
            sub = scan.filter((pl.col('portfolio') == 'C11') & after_peak & pl.col('trade_date').le(trough))
            grouped = _collect_small(sub.group_by(key).agg(sums))
            grouped['episode'] = episode_id + 1
            grouped['peak_date'], grouped['trough_date'] = episode.peak_date, episode.trough_date
            grouped['drawdown_contribution_of_peak_nav'] = grouped[net_col] / episode.peak_nav
            episode_rows.append(grouped)
        tables[f'drawdown_{kind}_drivers'] = (pd.concat(episode_rows, ignore_index=True)
            .sort_values(['episode', net_col], ascending=[True, True]) if episode_rows else pd.DataFrame())
    paths = {name: _save(folder, name, table) for name, table in tables.items()}
    failures = tables['accounting_reconciliation'].loc[~tables['accounting_reconciliation'].reconciliation_pass]
    if len(failures):
        examples = failures[['portfolio', 'trade_date', 'maximum_absolute_reconciliation_error_cash']].head(5).to_dict('records')
        raise RuntimeError(f"Daily accounting reconciliation failed for {len(failures)} portfolio-days. "
                           f"Inspect {paths['accounting_reconciliation']} before interpreting any performance or attribution. "
                           f"First failures: {examples}")
    print('Diagnostics: contribution tables saved; charts and final readout', flush=True)
    chart_paths = _charts(daily, tables, folder, cfg) if dcfg['make_charts'] else []
    summary = _write_readout(tables, model_result, cohorts, cfg, folder, chart_paths)
    return {'tables': tables, 'paths': paths, 'charts': chart_paths, 'report': str(summary)}


def _charts(daily, tables, folder, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chart_dir = folder / 'charts'
    chart_dir.mkdir(exist_ok=True)
    paths = []
    plt.rcParams.update({'figure.dpi': 130, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True, sharex=True)
    for name, g in daily.groupby('portfolio'):
        wealth = (1 + g.net_return).cumprod()
        axes[0].plot(g.trade_date, wealth, label=name, lw=1.7 if name == 'C11' else 0.9)
        if name == 'C11':
            axes[1].fill_between(g.trade_date, wealth / np.maximum.accumulate(np.r_[1., wealth.to_numpy()])[1:] - 1, 0, alpha=.35)
    axes[0].set(title='V1 matched portfolios — exploratory assumptions', ylabel='Net wealth / initial wealth')
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].set(ylabel='C11 drawdown', xlabel='Date')
    path = chart_dir / 'performance_and_drawdown.png'
    fig.savefig(path, dpi=150); plt.close(fig); paths.append(str(path))
    differences = tables['matched_monthly_differences']
    if len(differences):
        fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
        for comp, g in differences.loc[differences.comparator.isin(['C10', 'C01', 'RF_NO_SELECTION'])].groupby('comparator'):
            ax.plot(pd.to_datetime(g.month), g.difference.cumsum(), label=f'C11 minus {comp}')
        ax.axhline(0, color='black', lw=.7)
        ax.set(title='Arithmetic sum of matched monthly return differences (not a wealth curve)', ylabel='Sum of return differences')
        ax.legend()
        path = chart_dir / 'incremental_return_diagnostics.png'
        fig.savefig(path, dpi=150); plt.close(fig); paths.append(str(path))
    score = tables['score_quantiles']
    if len(score):
        means = score.groupby('score_group').mean_industry_forward_return.mean()
        fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
        ax.bar(means.index.astype(str), means.to_numpy())
        ax.set(title='Within-industry RF score groups: mean full-period gross returns', xlabel='Low score → high score', ylabel='Mean forward return')
        path = chart_dir / 'score_monotonicity.png'
        fig.savefig(path, dpi=150); plt.close(fig); paths.append(str(path))
    selected = tables['factor_selection_summary']
    if len(selected):
        top = selected.sort_values('selection_fraction').tail(20)
        key = 'feature_id' if 'feature_id' in top else top.columns[0]
        fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
        ax.barh(top[key], top.selection_fraction)
        ax.set(title='RF1 factor selection frequency; predictive diagnostic', xlabel='Fraction of refits')
        path = chart_dir / 'factor_selection_frequency.png'
        fig.savefig(path, dpi=150); plt.close(fig); paths.append(str(path))
    return paths


def _write_readout(tables, model_result, cohorts, cfg, folder, charts):
    performance = tables['performance_summary'].set_index('portfolio')
    main = performance.loc['C11']
    comparisons = tables['matched_comparisons']
    primary = comparisons.loc[comparisons.primary] if len(comparisons) else comparisons
    if len(primary) < 2 or primary.mean_difference_ci_lower.isna().any():
        verdict = 'Inconclusive: insufficient matched complete evaluation months for the proposed criteria.'
    elif (primary.economic_threshold_met & primary.drawdown_threshold_met & primary.statistical_threshold_met).all():
        verdict = 'The proposed numerical thresholds are met retrospectively under the configured approximations; this is not validated live alpha.'
    elif not primary.economic_threshold_met.any():
        verdict = 'The proposed economic improvement threshold is not met for either primary comparison.'
    else:
        verdict = 'Mixed: inspect both matched comparisons and their uncertainty; do not select settings to force a pass.'
    reconciliation = tables['accounting_reconciliation']
    failed_reconciliation_days = int((~reconciliation.reconciliation_pass).sum())
    if failed_reconciliation_days:
        verdict = 'Accounting reconciliation failed on one or more portfolio-days; performance must not be accepted until resolved.'
    refits = model_result.get('refit_audit', pd.DataFrame())
    successes = int(refits.success.sum()) if len(refits) else 0
    failures = int((~refits.success).sum()) if len(refits) else 0
    lines = ['# Integrated RF–RF V1 research results', '',
             '**Exploratory adjusted-return-unit backtest. Financial vintages and execution evidence remain unverified.**', '',
             f"C11 CAGR: {main.cagr:.2%}; max drawdown: {main.max_drawdown:.2%}; Sharpe: {main.sharpe:.3f}.",
             '', verdict,
             f'Forecast months with usable models: {successes}; failed/skipped forecast months: {failures}. Accounting reconciliation failures: {failed_reconciliation_days}.',
             '', '## Where incremental return comes from', '',
             '- `matched_comparisons.csv`: C11−C10 tests stock selection conditional on industries; C11−C01 includes industry selection and concentration conditional on RF.',
             '- `monthly_interaction.csv`: difference-in-differences; a high standalone CAGR does not demonstrate complementarity.',
             '- `industry_pnl_contributions.csv`, `active_industry_contributions.csv`, `stock_pnl_contributions.csv`: booked contributions and differences, with cash/other components separate.',
             '- `feature_importance_with_groups.csv`, `factor_selection_summary.csv`, `group_permutation_sensitivity.csv`: predictive reliance and stability, not causal PnL alpha.',
             '- `factor_selection_stability.csv` and `factor_selection_by_year_regime.csv`: changing factor sets and selection behavior; selection frequencies use all successful refits as their denominator.',
             '- `current_group_permutation_selection_sensitivity.csv`: score and top-stock selection changes when fundamental, size or market inputs are permuted within industry.',
             '- `raw_missingness_score_association_manifest.json` and its monthly Parquet partitions: descriptive score differences for missing versus observed inputs, distinct from isolated missing-flag importance.',
             '- `target_style_exposures.csv` and `active_target_style_exposures.csv`: known-at-formation size/value/quality and other characteristics, with coverage. These are targets; unfilled actual holdings can differ.',
             '', '## What penalizes the strategy', '',
             '- `implementation_penalties.csv` and portfolio execution diagnostics: booked fees/slippage, cash, unfilled orders, participation constraints and stale marks.',
             '- `execution_drag` / frictionless C11 shadow: descriptive implementation gap on the same data; it is not a certified executable alternative.',
             '- `drawdown_episodes.csv` and `drawdown_*_drivers.csv`: worst periods and the stocks/industries responsible for their accounting losses.',
             '- `accounting_reconciliation.csv`: daily NAV changes, sector plus cash contributions, and detailed stock plus cash-interest PnL. Monthly/annual PnL tables use period-beginning NAV for period contributions.',
             '- Cohort and eligibility tables: missing reports, ST/listing filters, unavailable outcomes and skipped refits. None may be silently changed into zero returns.',
             '', '## Interpretation limits', '',
             'The optional terminal zero-recovery policy is an assumption; positive carried valuations in its alternative are unverified too. HFQ units approximate adjusted economic returns rather than an exact raw-share dividend ledger. Absent limit/suspension/tax inputs are explicitly logged; default zero tax is not an all-in cost claim.',
             'Observed-subset ranks change the original cohort. Primary prediction IC requires a qualified outcome cohort and outcome availability by the portfolio endpoint; post-endpoint outcomes remain separately flagged. Predictive cohort coverage exposes excluded months.',
             'Partial calendar months are excluded from paired monthly inference. Paired bootstrap intervals use complete consecutive monthly differences; acceptance drawdown is computed from daily returns within those same months.',
             '2022 onward is retrospectively exposed research data, not a pristine holdout. OOB/permutation metrics and factor-tail spreads do not establish causal investment alpha.',
             '', '## Files to inspect first', '',
             '1. `performance_summary.csv` and `annual_performance.csv`.',
             '2. `matched_comparisons.csv` and `monthly_interaction.csv`.',
             '3. `implementation_penalties.csv` plus the saved execution ledgers.',
             '4. `drawdown_industry_drivers.csv` / `drawdown_stock_drivers.csv`.',
             '5. `predictive_monthly.csv`, `score_quantiles.csv`, `factor_selection_summary.csv`.',
             '', 'All settings and source-code fingerprints are saved in the run folder.']
    path = Path(folder) / 'results_readout.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    return path
