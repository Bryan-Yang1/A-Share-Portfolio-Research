"""Replay the V5 cohort-coverage outage with a causal replacement policy."""

from contextlib import redirect_stdout
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from release_workspace import read_archived_json, stock_configuration
from portfolio_execution.equity_simulator.alpha import load_market_data
from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel, write_month_partition
from portfolio_execution import stock_book as portfolio
from stock_selection.model import (
    ARMS,
    _admission_rows,
    _indexed_cohorts,
    _score_fit,
    _settings,
    _training_fingerprint,
    _training_partition,
    _training_window,
)
from data_preparation.global_inputs import prepare_inputs
from risk_control.volatility import M4_SOURCE_ARM, m4_arm_name


V5_RUN = 'run_20261115T185230Z_ef1b97'
V53_RUN = 'run_20261122T164447298521Z'
STOCK_ARM = 'EXPANDED_RF_RF'
CAP = 0.18
REPLACEMENT_ARM = 'PRIOR_VALID_COHORT'


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _replacement_windows(life, archived_refits, settings):
    count = int(settings['training_months'])
    threshold = float(settings['exploratory_cohort_coverage'])
    for row in archived_refits.loc[archived_refits['reason'].eq('cohort_gate_failure')].itertuples(index=False):
        formation = row.formation_date
        original, reason, _ = _training_window(life, formation, count, threshold)
        if reason != 'cohort_gate_failure' or original['formation_date'].dt.strftime('%Y-%m-%d').tolist() != json.loads(row.train_months_json):
            raise ValueError(f'Coverage failure disagrees with archive on {formation.date()}')
        cutoff = formation + pd.Timedelta(hours=16)
        mature = life.loc[life.index <= original.index[-1]]
        valid = mature.loc[
            mature['passed'].eq(True)
            & mature['outcome_coverage'].ge(threshold - 1e-12)
            & mature['target_entry_at'].gt(mature['formation_date'])
            & mature['target_exit_at'].gt(mature['target_entry_at'])
            & mature['label_available_at'].ge(mature['target_exit_at'])
            & mature['label_available_at'].le(cutoff)
        ].tail(count)
        added = valid.index.difference(original.index)
        omitted = original.index.difference(valid.index)
        if len(valid) != count or added.empty or (added >= original.index[0]).any():
            raise ValueError(f'Cannot form a mature {count}-cohort replacement on {formation.date()}')
        yield formation, valid, added, omitted


def _fit_one(formation, window, added, omitted, prepared, labels, settings, destination, identity):
    metadata_path = destination / 'fit.json'
    score_path = destination / 'part.parquet'
    if metadata_path.is_file() and score_path.is_file():
        cached = _json(metadata_path)
        if cached['identity'] == identity and cached['score_sha256'] == file_digest(score_path):
            return cached

    pool, select = ARMS[STOCK_ARM]
    data = [_training_partition(prepared, labels, row) for _, row in window.iterrows()]
    train = pd.concat([part[0] for part in data], ignore_index=True)
    observed = np.sum([part[1] for part in data], axis=0)
    applicable = np.sum([part[2] for part in data], axis=0)
    admitted, _ = _admission_rows(
        STOCK_ARM, formation, pool, observed, applicable, float(settings['minimum_training_factor_coverage']),
    )
    if len(admitted) < settings['minimum_admitted_factors']:
        raise ValueError(f'Insufficient admitted factors on {formation.date()}')
    current = prepared.read(formation, eligible_only=True)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / 'fit.log').open('w', encoding='utf-8') as log, redirect_stdout(log):
        scores, choices, _ = _score_fit(train, current, admitted, select, settings)
    write_month_partition(destination.parent, formation, scores)
    result = {
        'formation_date': str(formation.date()),
        'removed_cohorts': ', '.join(map(str, omitted)),
        'added_cohorts': ', '.join(map(str, added)),
        'training_cohorts': ', '.join(map(str, window.index)),
        'latest_label_available_at': str(window['label_available_at'].max()),
        'n_training_rows': len(train),
        'n_scored': len(scores),
        'admitted_factors': ', '.join(admitted),
        'selected_factors': ', '.join(choices),
        'identity': identity,
        'score_sha256': file_digest(score_path),
    }
    atomic_json(metadata_path, result)
    return result


def _fit_repaired_scores(workspace, v5, cfg, output, n_jobs):
    models = v5 / 'models'
    archived = MonthlyPanel.from_manifest(read_archived_json(workspace, models / 'predictions' / STOCK_ARM / 'manifest.json'))
    prepared = MonthlyPanel.from_manifest(read_archived_json(workspace, models / 'prepared_panel_manifest.json'))
    labels = MonthlyPanel.from_manifest(read_archived_json(workspace, models / 'labels_and_outcomes_manifest.json'))
    refits = pd.read_csv(models / 'refit_audit.csv', parse_dates=['formation_date'])
    refits = refits.loc[refits['arm'].eq(STOCK_ARM)]
    life = _indexed_cohorts(pd.read_csv(models / 'label_cohort_quality.csv'))
    settings = _settings(cfg)
    # Process-level parallelism keeps each archived model fit single-threaded.
    windows = list(_replacement_windows(life, refits, settings))
    if not windows or any(archived.row_counts[date] for date, *_ in windows):
        raise ValueError('Archived coverage-failure score partitions must be empty')

    cohort_dates = {date for _, window, *_ in windows for date in window['formation_date']}
    relevant_dates = cohort_dates | {date for date, *_ in windows}
    prepared_hashes = {date: file_digest(prepared.paths[date]) for date in relevant_dates}
    label_hashes = {date: file_digest(labels.paths[date]) for date in cohort_dates}
    implementation = (
        file_digest(workspace / 'stock_selection' / 'model.py')
        + file_digest(workspace / 'portfolio_execution' / 'equity_simulator' / 'core' / 'models.py')
        + version('scikit-learn') + version('numpy')
    )
    score_root = output / 'repaired_scores'
    jobs = []
    for date, window, added, omitted in windows:
        identity = sha256((implementation + _training_fingerprint(
            window, date, prepared_hashes, label_hashes, settings,
        )).encode()).hexdigest()
        jobs.append(delayed(_fit_one)(
            date, window, added, omitted, prepared, labels, settings, score_root / f'month={date:%Y-%m}', identity,
        ))
    print(f'V5 cohort replacement: {len(jobs)} affected formations', flush=True)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        fit_audit = pd.DataFrame(list(Parallel(n_jobs=n_jobs, return_as='generator_unordered', verbose=10)(jobs)))
    fit_audit['formation_date'] = pd.to_datetime(fit_audit['formation_date'])
    fit_audit = fit_audit.sort_values('formation_date', ignore_index=True)
    fit_audit.to_csv(output / 'fit_audit.csv', index=False)
    paths, counts = archived.paths.copy(), archived.row_counts.copy()
    for row in fit_audit.itertuples(index=False):
        paths[row.formation_date] = score_root / f'month={row.formation_date:%Y-%m}' / 'part.parquet'
        counts[row.formation_date] = row.n_scored
    return MonthlyPanel(paths, counts, archived.columns), fit_audit


def _replay_stocks(v5, cfg, market_cfg, scores, fit_audit, output):
    market_dir = output / 'market'
    market_dir.mkdir(exist_ok=True)
    market = load_market_data(market_cfg, market_dir)
    stock_archive = pd.read_parquet(v5 / 'portfolios' / STOCK_ARM / 'daily.parquet')
    cfg['run']['end_date'] = str(stock_archive['trade_date'].max().date())
    cfg['paths']['cache'] = str(output / 'execution_cache')
    target = portfolio.build_targets({REPLACEMENT_ARM: scores}, market, cfg, output)
    archived_schedule = pd.read_csv(
        v5 / 'targets' / STOCK_ARM / 'formation_schedule.csv',
        parse_dates=portfolio.SCHEDULE_KEYS,
    )
    candidate = target[REPLACEMENT_ARM]['schedule']
    pd.testing.assert_frame_equal(candidate[portfolio.SCHEDULE_KEYS], archived_schedule[portfolio.SCHEDULE_KEYS])
    repaired = candidate['formation_date'].isin(fit_audit['formation_date'])
    if not candidate['success'].eq(archived_schedule['success'] | repaired).all():
        raise AssertionError('Stock authorization changed outside the identified coverage failures')
    last_target = candidate.loc[repaired, 'execution_date'].max()
    start = candidate.loc[repaired, 'execution_date'].min()
    first_restored = candidate.loc[candidate['execution_date'].gt(last_target), 'execution_date'].iloc[0]
    outage_end = stock_archive.loc[stock_archive['trade_date'].lt(first_restored), 'trade_date'].iloc[-1]
    result = portfolio.run_portfolios(target, market, cfg, output)[REPLACEMENT_ARM]['daily']
    pd.testing.assert_series_equal(result['trade_date'], stock_archive['trade_date'])
    before = result['trade_date'].lt(start)
    columns = ['nav', 'cash', 'net_return', 'turnover_one_way']
    pd.testing.assert_frame_equal(result.loc[before, columns], stock_archive.loc[before, columns], rtol=1e-10, atol=1e-10)
    return stock_archive, result, start, outage_end


def _sample_summary(daily, initial_nav, outage_start, outage_end):
    records = []
    for policy, rows in daily.groupby('policy', sort=False):
        dates = rows['trade_date']
        previous_nav = rows['nav'].shift(fill_value=initial_nav)
        for period, keep in (
            ('full', dates.notna()),
            ('coverage_outage', dates.between(outage_start, outage_end)),
        ):
            sample = rows.loc[keep]
            basis = previous_nav.loc[keep].iloc[0]
            wealth = sample['nav'] / basis
            records.append({
                'policy': policy,
                'period': period,
                'start_date': sample['trade_date'].iloc[0],
                'end_date': sample['trade_date'].iloc[-1],
                'sessions': len(sample),
                'total_return': wealth.iloc[-1] - 1,
                'cagr': wealth.iloc[-1] ** (252 / len(wealth)) - 1,
                'annualized_volatility': sample['net_return'].std() * np.sqrt(252),
                'max_drawdown': (wealth / wealth.cummax().clip(lower=1.0) - 1).min(),
                'mean_stock_weight': sample['achieved_equity_weight_at_close'].mean(),
                'unavailable_sessions': (~sample['rf_available']).sum(),
                'filled_buys': sample['filled_buys'].sum(),
                'filled_sells': sample['filled_sells'].sum(),
            })
    return pd.DataFrame(records)


def _replay_allocation(workspace, v53, repaired, outage_start, outage_end):
    from asset_allocation.workflow import run_m3, run_m4

    manifest = read_archived_json(workspace, v53 / 'run_manifest.json')
    if manifest['v5_run'] != V5_RUN or manifest['v5_arm'] != STOCK_ARM:
        raise ValueError('The V5.3 allocation archive does not match the V5 source arm')
    market = workspace / 'outputs' / 'v5_global_assets' / manifest['market_data_run']
    parity = pd.read_csv(v53 / 'decision_fx.csv', usecols=['fx_date', 'cny_per_usd', 'available_at_utc', 'source'])
    parity = parity.drop_duplicates().rename(columns={'fx_date': 'date'})
    inputs = prepare_inputs(market, STOCK_ARM, parity)
    original_levels = inputs.valuation_levels['V5']
    repaired_indexed = repaired.set_index('trade_date', verify_integrity=True)
    if not original_levels.index[1:].equals(repaired_indexed.index):
        raise ValueError('Repaired V5 returns must share the archived Shanghai valuation calendar')
    repaired_levels = inputs.valuation_levels.copy()
    repaired_levels['V5'] = (1 + repaired_indexed['net_return']).cumprod().reindex(original_levels.index, fill_value=1)
    repaired_inputs = replace(inputs, valuation_levels=repaired_levels)
    m2_targets = pd.read_csv(v53 / 'targets.csv', parse_dates=['date'])
    common = {
        'overlay_cost_bps': manifest['transaction_cost_bps'],
        'v5_resize_cost_bps': manifest['m3']['base_resize_fee_bps'],
    }
    raw_arms = (M4_SOURCE_ARM, m4_arm_name(CAP))
    summary, daily, targets, risk, outage_metrics = [], [], [], [], []
    for policy, path in (('archived', inputs), ('replacement', repaired_inputs)):
        m3 = run_m3(
            path, m2_targets, **common,
            short_lookback_months=manifest['m3']['v5_short_lookback_months'],
            long_lookback_months=manifest['m3']['v5_long_lookback_months'],
        )
        m4 = run_m4(
            path, m3['targets'], **common, target_volatilities=(CAP,),
            vol_com=manifest['volatility_center_of_mass_sessions'],
        )
        for key, frames in (('summary', summary), ('portfolio_daily', daily), ('targets', targets)):
            table = m4[key].loc[m4[key]['arm'].isin(raw_arms)].copy()
            frames.append(table.assign(policy=policy, cap=table['arm'].map({raw_arms[0]: 'uncapped', raw_arms[1]: '18% cap'})))
        risk.append(m4['risk_audit'].assign(policy=policy))
        for arm, path_daily in daily[-1].groupby('arm', sort=False):
            in_outage = path_daily['date'].between(outage_start, outage_end)
            nav = path_daily['nav']
            basis = nav.shift().loc[in_outage].iloc[0]
            wealth = nav.loc[in_outage] / basis
            outage_metrics.append({
                'policy': policy, 'arm': arm, 'cap': path_daily['cap'].iloc[0],
                'total_return': wealth.iloc[-1] - 1,
                'cagr': wealth.iloc[-1] ** (252 / len(wealth)) - 1,
                'annualized_volatility': path_daily.loc[in_outage, 'daily_return'].std() * np.sqrt(252),
                'max_drawdown': (wealth / wealth.cummax().clip(lower=1.0) - 1).min(),
                'observations': len(wealth), 'start_date': outage_start, 'end_date': outage_end,
            })
    saved = pd.read_csv(v53 / 'm4_portfolio_daily.csv', parse_dates=['date'])
    compare = ['nav', 'daily_return', 'equity_weight', 'overlay_weight']
    control = saved.loc[saved['arm'].isin(raw_arms)].set_index(['date', 'arm']).sort_index()[compare]
    parity_test = [table.set_index(['date', 'arm']).sort_index()[compare] for table in daily]
    pd.testing.assert_frame_equal(parity_test[0], control, rtol=1e-10, atol=1e-10)
    pre_outage = control.index.get_level_values('date') < outage_start
    pd.testing.assert_frame_equal(parity_test[0].loc[pre_outage], parity_test[1].loc[pre_outage], rtol=1e-10, atol=1e-10)
    summary = pd.concat(summary, ignore_index=True)
    outage = pd.DataFrame(outage_metrics)
    metrics = ['cagr', 'annualized_volatility', 'max_drawdown', 'total_return']
    interaction = []
    for period, table in (('full', summary), ('coverage_outage', outage)):
        values = table.set_index(['policy', 'cap'])[metrics]
        cap_archived = values.loc[('archived', '18% cap')] - values.loc[('archived', 'uncapped')]
        cap_replacement = values.loc[('replacement', '18% cap')] - values.loc[('replacement', 'uncapped')]
        interaction.append(pd.DataFrame({
            'period': period,
            'cap_effect_archived': cap_archived,
            'cap_effect_replacement': cap_replacement,
            'cap_effect_change': cap_replacement - cap_archived,
        }).rename_axis('metric').reset_index())
    return {
        'allocation_summary': summary,
        'allocation_daily': pd.concat(daily, ignore_index=True),
        'allocation_targets': pd.concat(targets, ignore_index=True),
        'risk_audit': pd.concat(risk, ignore_index=True),
        'outage_allocation_summary': outage,
        'interaction': pd.concat(interaction, ignore_index=True),
    }


def run_refit_evaluation(workspace, output_dir, *, n_jobs=7):
    """Replay replacement-policy stock trades and both V5.3 cap variants on common dates."""
    workspace = Path(workspace).resolve()
    output = (workspace / output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    v5 = workspace / 'outputs' / 'v5' / V5_RUN
    v53 = workspace / 'outputs' / 'v5_3' / V53_RUN
    cfg, market_cfg = stock_configuration(workspace, v5)
    scores, fit_audit = _fit_repaired_scores(workspace, v5, cfg, output, n_jobs)
    archive, repaired, outage_start, outage_end = _replay_stocks(v5, cfg, market_cfg, scores, fit_audit, output)
    stock_daily = pd.concat([
        archive.assign(policy='archived'), repaired.assign(policy='replacement'),
    ], ignore_index=True)
    result = {
        'fit_audit': fit_audit,
        'stock_daily': stock_daily,
        'stock_summary': _sample_summary(stock_daily, cfg['portfolio']['initial_capital_cny'], outage_start, outage_end),
        **_replay_allocation(workspace, v53, repaired, outage_start, outage_end),
    }
    for name, table in result.items():
        table.to_csv(output / f'{name}.csv', index=False)
    return result
