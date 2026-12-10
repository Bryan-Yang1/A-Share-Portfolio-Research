"""Causal RF/index/cash allocation targets and historical expected shortfall.

The RF scenario leg is the independent reference book's realized close-to-close
return, including its intended cash. It is neither today's stock basket
backcast through history nor any managed candidate's NAV. Index observations
are aligned to the same market calendar without forward filling. Importing the
module does not load market data, fit models, or run a strategy.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.cache import atomic_json


def empirical_expected_shortfall(returns, tail_probability=0.05):
    """Average the worst empirical loss mass, with a fractional boundary row.

    Loss is minus return. A tail containing gains has zero downside risk.
    Invalid observations are rejected rather than silently removed here; the
    aligned-history caller explicitly audits which scenario rows are usable.
    """
    values = np.asarray(returns, dtype=float)
    probability = float(tail_probability)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Expected shortfall requires a finite nonempty return vector')
    if not 0 < probability <= 1:
        raise ValueError('Tail probability must be in (0, 1]')
    losses = np.sort(-values)[::-1]
    mass = len(losses) * probability
    whole = int(np.floor(mass))
    fraction = mass - whole
    numerator = float(losses[:whole].sum())
    if fraction > 1e-12:
        numerator += fraction * float(losses[whole])
    return max(0.0, numerator / mass)


def _settings(cfg):
    settings = dict(cfg.get('v22', {}))
    defaults = {
        'alternative_fractions': [0.0, 0.25, 0.5],
        'primary_alternative_fraction': 0.25, 'momentum_sessions': 252,
        'top_k': 2, 'history_sessions': 756, 'min_history_sessions': 504,
        'tail_probability': 0.05, 'min_tail_observations': 20,
        'es_floor': 1e-5, 'budget_mode': 'training_quantile',
        'es_budget': 0.02, 'budget_quantile': 0.25,
        'calibration_start': None, 'calibration_end': '2014-12-31',
        'minimum_calibration_observations': 126,
        'fallback_exposure': 0.0, 'risk_update_frequency': 'monthly',
        'static_index_codes': [], 'annualization': 252,
    }
    for key, value in defaults.items():
        settings.setdefault(key, value)
    for key in ['momentum_sessions', 'top_k', 'history_sessions',
                'min_history_sessions', 'min_tail_observations',
                'minimum_calibration_observations']:
        if int(settings[key]) != settings[key] or int(settings[key]) < 1:
            raise ValueError(f'v22.{key} must be a positive integer')
        settings[key] = int(settings[key])
    if settings['min_history_sessions'] > settings['history_sessions']:
        raise ValueError('Minimum history exceeds the scenario window')
    if not 0 < float(settings['tail_probability']) <= 1:
        raise ValueError('v22.tail_probability must be in (0, 1]')
    if settings['history_sessions'] * float(settings['tail_probability']) < settings['min_tail_observations']:
        raise ValueError('Scenario window cannot supply the minimum empirical tail mass')
    if settings['budget_mode'] not in {'fixed', 'training_quantile'}:
        raise ValueError('v22.budget_mode must be fixed or training_quantile')
    if settings['risk_update_frequency'] != 'monthly':
        raise ValueError('V2.2 currently supports monthly risk updates only')
    if not 0 <= float(settings['fallback_exposure']) <= 1:
        raise ValueError('Fallback exposure must be in [0, 1]')
    if not np.isfinite(float(settings['es_floor'])) or float(settings['es_floor']) <= 0:
        raise ValueError('v22.es_floor must be finite and positive')
    fractions = sorted(set(float(value) for value in settings['alternative_fractions']))
    if any(not np.isfinite(value) or value < 0 or value > 1 for value in fractions):
        raise ValueError('Alternative fractions must be in [0, 1]')
    labels = [f'{value * 100:g}'.replace('.', 'p') for value in fractions]
    if len(set(labels)) != len(labels):
        raise ValueError('Alternative fractions produce duplicate portfolio labels')
    settings['alternative_fractions'] = fractions
    return settings


def _dates(index, label):
    result = pd.DatetimeIndex(pd.to_datetime(index, errors='raise')).normalize()
    if result.hasnans or result.has_duplicates or not result.is_monotonic_increasing:
        raise ValueError(f'{label} must be unique, increasing, non-null dates')
    return result


def _return_panel(assets):
    calendar = _dates(assets['data']['calendar'], 'Market calendar')
    daily = assets['reference']['daily'].copy()
    required = {'signal_date', 'execution_date', 'reference_return', 'monthly_rebalance'}
    if not required.issubset(daily.columns):
        raise ValueError(f'Reference daily lacks {sorted(required.difference(daily.columns))}')
    daily['signal_date'] = pd.to_datetime(daily.signal_date).dt.normalize()
    daily['execution_date'] = pd.to_datetime(daily.execution_date).dt.normalize()
    daily = daily.sort_values('signal_date').reset_index(drop=True)
    dates = _dates(daily.signal_date, 'Reference signal dates')
    if not len(daily) or (calendar.get_indexer(dates) < 0).any():
        raise ValueError('Reference dates must be nonempty members of the market calendar')
    if (daily.execution_date <= daily.signal_date).any():
        raise ValueError('Allocation execution must follow its signal close')
    close = assets['indices']['close'].copy()
    close.index = _dates(close.index, 'Index close dates')
    close.columns = close.columns.astype(str)
    if close.columns.has_duplicates or not len(close.columns):
        raise ValueError('Index universe must have unique, nonempty identifiers')
    close = close.reindex(calendar).apply(pd.to_numeric, errors='raise')
    close = close.where(np.isfinite(close) & (close > 0))
    index_returns = close.div(close.shift(1)).sub(1.0)
    rf = pd.Series(pd.to_numeric(daily.reference_return, errors='raise').to_numpy(), index=dates)
    if ((rf < -1) & np.isfinite(rf)).any():
        raise ValueError('RF reference return cannot be below -100%')
    index_returns.insert(0, '__RF__', rf.reindex(calendar).where(np.isfinite(rf.reindex(calendar))))
    return calendar, daily, close, index_returns


def _cash_returns(calendar, cfg):
    rate = float(cfg.get('portfolio', {}).get('cash_annual_rate', 0.0))
    if not np.isfinite(rate) or rate <= -1:
        raise ValueError('Cash annual rate must be finite and above -100%')
    elapsed = calendar.to_series().diff().dt.days.fillna(1).to_numpy(dtype=float)
    return pd.Series(np.power(1 + rate, elapsed / 365.0) - 1, index=calendar)


def _history(panel, cash_returns, date, rf_fraction, index_weights, settings):
    columns, weights = [], []
    if rf_fraction > 0:
        columns.append('__RF__')
        weights.append(float(rf_fraction))
    for code, weight in sorted(index_weights.items()):
        if weight > 0:
            columns.append(code)
            weights.append(float(weight))
    end = panel.index.get_loc(pd.Timestamp(date))
    window = panel.iloc[max(0, end - settings['history_sessions'] + 1):end + 1]
    selected = window[columns]
    valid = np.isfinite(selected.to_numpy(dtype=float)).all(axis=1)
    retained = selected.loc[valid]
    residual_cash = max(0.0, 1 - sum(weights))
    values = retained.to_numpy(dtype=float) @ np.asarray(weights, dtype=float)
    values += residual_cash * cash_returns.reindex(retained.index).to_numpy(dtype=float)
    count = len(values)
    tail_mass = count * float(settings['tail_probability'])
    ready = count >= settings['min_history_sessions'] and tail_mass >= settings['min_tail_observations']
    return {
        'portfolio_es': (empirical_expected_shortfall(values, settings['tail_probability'])
                         if ready else np.nan),
        'forecast_ready': bool(ready), 'history_observations': count,
        'history_candidate_sessions': len(window), 'tail_observation_mass': tail_mass,
        'history_start': retained.index.min() if count else pd.NaT,
        'history_end': retained.index.max() if count else pd.NaT,
        'history_asof': pd.Timestamp(date),
    }


def _calibrate(panel, cash_returns, daily, settings):
    mode = settings['budget_mode']
    if mode == 'fixed':
        budget = float(settings['es_budget'])
        if not np.isfinite(budget) or budget <= 0:
            raise ValueError('Fixed daily ES budget must be finite and positive')
        return {'mode': mode, 'es_budget': budget, 'available_from_signal_close': None,
                'observations': 0, 'horizon': 'one_session',
                'source': 'user_configured_ex_ante_daily_return_fraction'}, pd.DataFrame()
    end = pd.Timestamp(settings['calibration_end']).normalize()
    if pd.isna(end):
        raise ValueError('Training-quantile calibration requires an explicit end date')
    start = (pd.Timestamp(settings['calibration_start']).normalize()
             if settings['calibration_start'] else daily.signal_date.min())
    if start > end:
        raise ValueError('Calibration start follows calibration end')
    quantile = float(settings['budget_quantile'])
    if not np.isfinite(quantile) or not 0 <= quantile <= 1:
        raise ValueError('Budget quantile must be in [0, 1]')
    records = []
    dates = daily.loc[daily.signal_date.between(start, end), 'signal_date']
    for date in dates:
        estimate = _history(panel, cash_returns, date, 1.0, {}, settings)
        records.append({'signal_date': date, **estimate})
    calibration = pd.DataFrame(records)
    valid = (calibration.loc[calibration.forecast_ready, 'portfolio_es']
             if len(calibration) else pd.Series(dtype=float))
    if len(valid) < settings['minimum_calibration_observations']:
        raise ValueError(
            f'Only {len(valid)} usable RF ES calibration estimates through {end:%Y-%m-%d}; '
            f'{settings["minimum_calibration_observations"]} required. Extend the documented '
            'training interval or choose a fixed ex-ante daily ES budget. No full-sample '
            'or automatic forward calibration is permitted.'
        )
    budget = max(float(valid.quantile(quantile)), float(settings['es_floor']))
    return {
        'mode': mode, 'es_budget': budget, 'available_from_signal_close': end.strftime('%Y-%m-%d'),
        'availability_rule': 'inclusive calibration-end close; all training returns through that close are known before next-open execution',
        'calibration_start': start.strftime('%Y-%m-%d'),
        'calibration_end': end.strftime('%Y-%m-%d'), 'observations': len(valid),
        'budget_quantile': quantile, 'horizon': 'one_session',
        'source': 'independent_unscaled_RF_realized_reference_close_to_close',
        'reference_limitations': 'ideal units; intended RF cash included; fees/liquidity limits omitted',
    }, calibration


def _candidates(settings):
    records = [
        {'portfolio': 'RF_ONLY', 'fraction': 0.0, 'selection': 'none', 'managed': False, 'rf': 1.0},
        {'portfolio': 'STATIC_RF_75', 'fraction': 0.0, 'selection': 'none', 'managed': False, 'rf': 0.75},
        {'portfolio': 'STATIC_RF_50', 'fraction': 0.0, 'selection': 'none', 'managed': False, 'rf': 0.50},
        {'portfolio': 'RF_ES_CASH', 'fraction': 0.0, 'selection': 'none', 'managed': True, 'rf': 1.0},
    ]
    for fraction in settings['alternative_fractions']:
        if fraction <= 0:
            continue
        label = f'{fraction * 100:g}'.replace('.', 'p')
        for selection, prefix in [('fixed', 'FIXED'), ('momentum', 'MOM')]:
            for managed in [False, True]:
                records.append({
                    'portfolio': prefix + ('_ES' if managed else '') + '_A' + label,
                    'fraction': fraction, 'selection': selection, 'managed': managed, 'rf': 1 - fraction,
                })
    return records


def _select(close, date, settings, static_codes):
    position = close.index.get_loc(date)
    lookback = settings['momentum_sessions']
    present = close.iloc[position]
    past = close.iloc[position - lookback] if position >= lookback else present * np.nan
    momentum = present.div(past).sub(1.0)
    valid = np.isfinite(present) & (present > 0) & np.isfinite(past) & (past > 0)
    eligible = momentum.loc[valid & momentum.gt(0)]
    # Stable lexical tie breaking makes results independent of file order.
    ranked = pd.DataFrame({'code': eligible.index, 'momentum': eligible.to_numpy()})
    selected = ranked.sort_values(['momentum', 'code'], ascending=[False, True]).head(settings['top_k'])
    chosen = set(selected.code)
    fixed_available = {code: bool(np.isfinite(present[code]) and present[code] > 0) for code in static_codes}
    audit = [{
        'signal_date': date, 'index_code': code,
        'momentum': float(momentum[code]) if np.isfinite(momentum[code]) else np.nan,
        'momentum_history_ready': bool(valid[code]),
        'positive_momentum': bool(valid[code] and momentum[code] > 0),
        'momentum_selected': code in chosen,
        'fixed_universe_member': code in static_codes,
        'current_close_available': bool(np.isfinite(present[code]) and present[code] > 0),
        'momentum_start_date': close.index[position - lookback] if position >= lookback else pd.NaT,
    } for code in close.columns]
    return list(selected.code), fixed_available, audit


def build_allocations(assets, cfg, run_dir):
    """Build raw sleeve budgets, causal risk multipliers and allocation audits.

    ``rf_fraction`` and ``index_weights_json`` are UNSCALED sleeve budgets;
    execution applies ``exposure_multiplier`` once. The RF sleeve retains its
    own internal cash. Joint books drift between allocation rebalances, while
    daily rows repeat decision targets for an auditable signal interface.
    """
    settings = _settings(cfg)
    calendar, daily, close, panel = _return_panel(assets)
    cash_returns = _cash_returns(calendar, cfg)
    static_codes = [str(code) for code in settings['static_index_codes']]
    if not static_codes:
        static_codes = list(close.columns[:settings['top_k']])
    if len(static_codes) != len(set(static_codes)) or set(static_codes).difference(close.columns):
        raise ValueError('Static index codes must be unique members of the configured index universe')
    calibration, calibration_daily = _calibrate(panel, cash_returns, daily, settings)
    candidates = _candidates(settings)
    previous = {}
    records, selection_records = [], []
    for source in daily.to_dict('records'):
        date = pd.Timestamp(source['signal_date'])
        monthly = bool(source['monthly_rebalance'])
        risk_day = monthly
        if monthly:
            momentum_codes, fixed_available, audit = _select(close, date, settings, static_codes)
            selection_records.extend(audit)
        for candidate in candidates:
            name = candidate['portfolio']
            state = previous.get(name)
            if state is None or monthly:
                if candidate['selection'] == 'momentum' and monthly:
                    index_weights = {code: candidate['fraction'] / settings['top_k'] for code in momentum_codes}
                elif candidate['selection'] == 'fixed' and monthly:
                    index_weights = {code: candidate['fraction'] / len(static_codes)
                                     for code in static_codes if fixed_available[code]}
                else:
                    index_weights = {}
                state = {'index_weights': index_weights, 'rf_fraction': candidate['rf'],
                         'allocation_signal_date': date, 'exposure_multiplier': 1.0}
            raw_rf = float(state['rf_fraction'])
            index_weights = state['index_weights']
            if raw_rf + sum(index_weights.values()) > 1 + 1e-12:
                raise AssertionError('Raw sleeve budgets exceed unlevered capital')
            old_multiplier = previous.get(name, {}).get('exposure_multiplier', np.nan)
            if risk_day or 'estimate' not in state:
                estimate = _history(panel, cash_returns, date, raw_rf, index_weights, settings)
                available_from = calibration['available_from_signal_close']
                budget_known = available_from is None or date >= pd.Timestamp(available_from)
                if not candidate['managed']:
                    multiplier, reason = 1.0, 'unmanaged_control'
                elif not budget_known:
                    multiplier, reason = float(settings['fallback_exposure']), 'training_budget_not_yet_available'
                elif not estimate['forecast_ready']:
                    multiplier, reason = float(settings['fallback_exposure']), 'insufficient_joint_history'
                else:
                    multiplier = min(1.0, calibration['es_budget'] / max(estimate['portfolio_es'], settings['es_floor']))
                    reason = 'risk_budget_scaled' if multiplier < 1 else 'within_risk_budget'
                state.update({'estimate': estimate, 'exposure_multiplier': multiplier,
                              'risk_decision_reason': reason, 'budget_known': budget_known})
            multiplier = float(state['exposure_multiplier'])
            final_index = {code: weight * multiplier for code, weight in index_weights.items()}
            final_rf = raw_rf * multiplier
            row = dict(source)
            row.update({
                'portfolio': name, 'allocation_rebalance': monthly,
                'risk_rebalance': bool(risk_day), 'risk_managed': candidate['managed'],
                'alternative_fraction': candidate['fraction'], 'selection_rule': candidate['selection'],
                'rf_fraction': raw_rf, 'rf_fraction_before_scaling': raw_rf,
                'index_weights_json': json.dumps(index_weights, sort_keys=True),
                'final_rf_fraction': final_rf,
                'final_index_weights_json': json.dumps(final_index, sort_keys=True),
                'cash_fraction': max(0.0, 1 - final_rf - sum(final_index.values())),
                'exposure_multiplier': multiplier,
                'exposure_changed': bool(not np.isfinite(old_multiplier) or abs(multiplier - old_multiplier) > 1e-12),
                'allocation_signal_date': state['allocation_signal_date'],
                'es_budget': calibration['es_budget'] if state['budget_known'] else np.nan,
                'budget_available': state['budget_known'],
                'risk_decision_reason': state['risk_decision_reason'],
                'scenario_source': 'independent_RF_reference_and_aligned_index_close_returns',
                'risk_horizon': 'one_session', **state['estimate'],
            })
            records.append(row)
            previous[name] = state
    result = pd.DataFrame(records)
    monthly_rows = result.loc[result.allocation_rebalance].reset_index(drop=True)
    selection = pd.DataFrame(selection_records)
    root = Path(run_dir) / 'allocation'
    root.mkdir(parents=True, exist_ok=True)
    result.to_parquet(root / 'daily.parquet', index=False)
    result.to_csv(root / 'daily.csv', index=False)
    monthly_rows.to_csv(root / 'monthly.csv', index=False)
    selection.to_csv(root / 'index_selection.csv', index=False)
    calibration_daily.to_csv(root / 'calibration_daily.csv', index=False)
    atomic_json(root / 'calibration.json', calibration)
    atomic_json(root / 'methodology.json', {
        'settings': settings, 'static_index_codes': static_codes,
        'candidate_names': [candidate['portfolio'] for candidate in candidates],
        'scenario_clock': 'completed same-date close-to-close returns; no missing-price fill',
        'RF_scenario_source': 'independent ideal RF reference realized history including RF cash; no managed NAV feedback',
        'ES_definition': 'one-session empirical worst-tail loss mean with fractional boundary mass, floored at zero',
        'training_rule': 'shared RF-only ES budget; available inclusively at the configured calibration-end signal close, before next-open execution; thereafter fixed',
        'momentum_rule': 'positive exact endpoint lookback return; top K; every slot gets alternative_fraction/K; unused slots cash',
        'fixed_rule': 'equal predeclared index slots; missing current closes leave slot cash',
        'weight_convention': 'raw rf_fraction/index_weights_json; execution applies exposure_multiplier once; RF internal cash retained',
    })
    return {'daily': result, 'monthly': monthly_rows, 'calibration': calibration,
            'calibration_daily': calibration_daily, 'index_selection': selection}
