"""Small, deterministic risk estimators; no research work runs on import.

The asymmetric CAViaR recursion forecasts a positive lower-tail loss quantile.
Its nonnegative news coefficients are an explicit restricted specification:
losses and gains can have different effects, while the loss forecast stays
positive without clipping a recursive path. Return units are converted to
percentage points inside the optimizer for numerical conditioning.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter


def ewma_variance(returns, half_life, variance_floor):
    """Zero-mean conditional variance after the final observed return."""
    values = np.asarray(returns, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("EWMA requires a finite, nonempty return vector")
    decay = float(np.exp(np.log(0.5) / float(half_life)))
    weights = np.power(decay, np.arange(len(values)-1, -1, -1, dtype=float))
    return max(float(np.dot(weights, values*values) / weights.sum()), float(variance_floor))


def _loss_path(percentage_returns, coefficients, initial_loss, news_lag, forecast_steps=0):
    """L[i] uses r[i-news_lag], observable at the target's signal close.

    With a next-open H-session target, news_lag=H+1. Extending the recursion
    exactly news_lag steps needs only the observed input returns, including the
    final known opening return; it never inserts a future shock or zero return.
    """
    intercept, persistence, loss_news, gain_news = np.asarray(coefficients, dtype=float)
    if news_lag < 1 or forecast_steps < 0 or forecast_steps > news_lag:
        raise ValueError('Invalid delayed-news recursion horizon')
    forcing = np.full(len(percentage_returns)+forecast_steps, intercept, dtype=float)
    forcing[0] = float(initial_loss)
    if len(forcing) > news_lag:
        previous = percentage_returns[:len(forcing)-news_lag]
        forcing[news_lag:] = (intercept + loss_news*np.maximum(-previous, 0.0)
                             + gain_news*np.maximum(previous, 0.0))
    return lfilter([1.0], [1.0, -persistence], forcing)


def quantile_loss(returns, forecast_loss, tail_probability):
    """Pinball loss for the return quantile q=-forecast_loss."""
    residual = np.asarray(returns, dtype=float) + np.asarray(forecast_loss, dtype=float)
    return residual*(float(tail_probability)-(residual < 0.0))


def caviar_forecast(returns, coefficients, initial_loss, loss_floor, news_lag):
    """Forecast the delayed execution target with only today's known shocks."""
    values = np.asarray(returns, dtype=float)*100.0
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("CAViaR requires a finite, nonempty return vector")
    parameters = np.asarray(coefficients, dtype=float)
    path = _loss_path(values, parameters, float(initial_loss)*100.0,
                      int(news_lag), forecast_steps=int(news_lag))
    prediction = path[-1]/100.0
    if not np.isfinite(prediction) or prediction <= 0.0:
        raise ValueError("CAViaR produced an invalid loss forecast")
    return max(float(prediction), float(loss_floor))


def fit_caviar(returns, settings, previous=None):
    """Fit a bounded asymmetric CAViaR by deterministic multistart optimization.

    Only successful, finite optimizer solutions are admitted. All attempts and
    their convergence status are returned for the fit audit. This function is
    called by the user-run pipeline, never during authoring or import.
    """
    values = np.asarray(returns, dtype=float)
    if values.ndim != 1 or len(values) < 100 or not np.isfinite(values).all():
        raise ValueError("CAViaR fitting requires at least 100 finite returns")
    alpha = float(settings['tail_probability'])
    floor = float(settings['loss_floor'])
    news_lag = int(settings['horizon_sessions'])+1
    seed_count = min(int(settings['caviar_seed_sessions']), max(1, len(values)-100))
    initial_loss = max(float(-np.quantile(values[:seed_count], alpha)), floor)
    percentage_returns = values*100.0
    burn = max(news_lag, seed_count)
    if len(values)-burn < 100:
        raise ValueError('CAViaR requires at least 100 targets after delayed-news burn-in')
    persistence_limit = float(settings['caviar_beta_upper'])
    bounds = [(floor*100.0*(1.0-persistence_limit), float(settings['caviar_intercept_upper_pct'])),
              (0.0, persistence_limit), (0.0, float(settings['caviar_news_upper'])),
              (0.0, float(settings['caviar_news_upper']))]
    empirical_loss = max(float(-np.quantile(values, alpha)), floor)*100.0

    def objective(parameters):
        path = _loss_path(percentage_returns, parameters, initial_loss*100.0, news_lag)
        if not np.isfinite(path).all() or (path <= 0).any():
            return 1e20
        return float(quantile_loss(percentage_returns[burn:], path[burn:], alpha).mean())

    starts = []
    if previous is not None:
        prior = np.asarray(previous, dtype=float)
        if prior.shape == (4,) and np.isfinite(prior).all():
            starts.append(np.clip(prior, np.array(bounds)[:, 0], np.array(bounds)[:, 1]))
    count = int(settings['caviar_optimizer_starts'])
    for number in range(count):
        persistence = min(persistence_limit*0.99, [0.80, 0.95, 0.50, 0.20][number % 4])
        loss_news = [0.10, 0.04, 0.20, 0.30][number % 4]
        gain_news = [0.03, 0.06, 0.08, 0.15][number % 4]
        if number >= 4:
            persistence = persistence_limit*(0.1+0.85*((number*0.61803398875) % 1.0))
            loss_news = 0.02+0.35*((number*0.41421356237) % 1.0)
            gain_news = 0.01+0.15*((number*0.73205080757) % 1.0)
        mean_news = np.mean(loss_news*np.maximum(-percentage_returns, 0.0)
                            + gain_news*np.maximum(percentage_returns, 0.0))
        intercept = np.clip(empirical_loss*(1-persistence)-mean_news, bounds[0][0], bounds[0][1])
        starts.append(np.clip(np.array([intercept, persistence, loss_news, gain_news]),
                              np.array(bounds)[:, 0], np.array(bounds)[:, 1]))
    attempts, admitted = [], []
    for number, start in enumerate(starts[:count], 1):
        try:
            result = minimize(objective, start, method='L-BFGS-B', bounds=bounds,
                              options={'maxiter': int(settings['caviar_optimizer_maxiter']),
                                       'ftol': float(settings['caviar_optimizer_ftol']),
                                       'maxls': 40})
        except (FloatingPointError, ValueError, RuntimeError) as exc:
            attempts.append({'start': number, 'success': False, 'optimizer_success': False,
                             'status': -999, 'message': f'{type(exc).__name__}: {exc}',
                             'iterations': 0, 'objective_percentage_points': None,
                             'coefficients': None})
            continue
        valid = bool(result.success and np.isfinite(result.fun) and np.isfinite(result.x).all())
        attempts.append({'start': number, 'success': valid, 'optimizer_success': bool(result.success),
                         'status': int(result.status), 'message': str(result.message),
                         'iterations': int(result.nit), 'objective_percentage_points': float(result.fun),
                         'coefficients': result.x.tolist()})
        if valid:
            admitted.append(result)
    if not admitted:
        return {'success': False, 'attempts': attempts, 'message': 'No converged finite solution',
                'initial_loss': initial_loss, 'burn_in_rows': burn, 'coefficients': None,
                'bounds': bounds, 'news_lag_sessions': news_lag}
    best = min(admitted, key=lambda result: result.fun)
    prediction = caviar_forecast(values, best.x, initial_loss, floor, news_lag)
    return {'success': True, 'coefficients': best.x.tolist(), 'initial_loss': initial_loss,
            'forecast_loss': prediction, 'objective_percentage_points': float(best.fun),
            'burn_in_rows': burn, 'attempts': attempts, 'message': str(best.message),
            'bounds': bounds, 'bound_hits': np.isclose(best.x, np.array(bounds)[:, 0], atol=1e-6).tolist(),
            'upper_bound_hits': np.isclose(best.x, np.array(bounds)[:, 1], atol=1e-6).tolist(),
            'news_lag_sessions': news_lag,
            'specification': 'restricted delayed-news asymmetric absolute-value CAViaR, nonnegative news coefficients'}
