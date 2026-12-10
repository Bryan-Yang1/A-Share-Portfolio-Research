"""Compare issuer filing values with the frozen V5 financial release rows."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl


FEATURE_RUN = Path('feature_construction_output/run_20261115T155655Z_f1da5d')
V5_RUN = Path('outputs/v5/run_20261115T185230Z_ef1b97')
FILING_VALUES = Path('inputs/filer_audit/original_release_values.csv')


def _following_session(calendar, date):
    index = calendar.searchsorted(date, side='right')
    if index == len(calendar):
        raise ValueError(f'No archived exchange session follows {date.date()}')
    return calendar[index]


def _matches(left, right):
    return bool(np.isclose(left, right, rtol=0, atol=0.0051))


def _frozen_rows(workspace, filings):
    sections = {}
    for statement, group in filings.groupby('statement'):
        path = workspace / FEATURE_RUN / f'financial_release_inputs_{statement}_54.parquet'
        rows = (
            pl.scan_parquet(path)
            .filter(pl.col('ts_code').is_in(group['ts_code'].unique().tolist()))
            .collect().to_pandas()
        )
        rows['frozen_release_path'] = str(path.relative_to(workspace))
        sections[statement] = rows.set_index(['ts_code', 'end_date'], verify_integrity=True)
    return sections


def _compare(workspace, filings, calendar, formations):
    frozen = _frozen_rows(workspace, filings)
    archive = {}
    records = []
    for case in filings.itertuples(index=False):
        selected = frozen[case.statement].loc[(case.ts_code, case.end_date)]
        if selected['report_type'] != '1' or selected['comp_type'] != '1':
            raise ValueError(f'{case.case} does not match the consolidated general-company statement scope')
        frozen_value = float(selected[case.field])
        path = workspace / case.statement / f'year={case.end_date.year}' / f'{case.end_date.year}.parquet'
        if path not in archive:
            keep = ['ts_code', 'end_date', 'report_type', 'ann_date', 'f_ann_date', 'update_flag']
            fields = filings.loc[filings['statement'].eq(case.statement), 'field'].unique().tolist()
            archive[path] = pl.read_parquet(path, columns=keep + fields).to_pandas()
        raw = archive[path]
        raw = raw.loc[
            raw['ts_code'].eq(case.ts_code)
            & raw['end_date'].eq(case.end_date.strftime('%Y%m%d'))
            & raw['report_type'].eq('1')
        ]
        if len(raw) != 1 or not _matches(raw[case.field].iloc[0], frozen_value):
            raise ValueError(f'{case.case} raw vendor value disagrees with frozen {case.field}')
        for field in ('ann_date', 'f_ann_date'):
            if pd.Timestamp(raw[field].iloc[0]) != selected[field]:
                raise ValueError(f'{case.case} raw vendor date disagrees with frozen {field}')
        original_ready = _following_session(calendar, case.first_report_date)
        frozen_ready = selected['available_at']
        if frozen_ready != _following_session(calendar, max(selected['ann_date'], selected['f_ann_date'])):
            raise ValueError(f'{case.case} does not follow the frozen release-date convention')
        corrected_ready = (
            _following_session(calendar, case.correction_date) if pd.notna(case.correction_date) else pd.NaT
        )
        matches_first = _matches(frozen_value, case.first_value_cny)
        matches_corrected = _matches(frozen_value, case.corrected_value_cny)
        if matches_first:
            if frozen_ready > original_ready:
                finding = 'first_value_delayed'
            elif frozen_ready < original_ready:
                finding = 'first_value_date_precedes_filing'
            elif pd.notna(case.corrected_value_cny) and not matches_corrected:
                finding = 'first_release_retained'
            else:
                finding = 'first_release_match'
        elif matches_corrected:
            finding = ('corrected_value_gated' if frozen_ready >= corrected_ready
                       else 'corrected_value_precedes_documented_correction')
        else:
            finding = 'unreconciled_value'
        records.append({
            **case._asdict(),
            'scope': 'consolidated',
            'currency': 'CNY',
            'raw_archive_path': str(path.relative_to(workspace)),
            'frozen_release_path': selected['frozen_release_path'],
            'frozen_raw_source_row': selected['source_row'],
            'frozen_report_type': selected['report_type'],
            'frozen_update_flag': selected['update_flag'],
            'frozen_vintage_status': selected['source_vintage_status'],
            'frozen_ann_date': selected['ann_date'],
            'frozen_f_ann_date': selected['f_ann_date'],
            'first_available_at': original_ready,
            'frozen_available_at': frozen_ready,
            'corrected_available_at': corrected_ready,
            'delay_calendar_days': (frozen_ready - original_ready).days,
            'missed_formation_cutoffs': int(((formations >= original_ready) & (formations < frozen_ready)).sum()),
            'frozen_value_cny': frozen_value,
            'raw_vendor_value_cny': raw[case.field].iloc[0],
            'frozen_minus_first_cny': round(frozen_value - case.first_value_cny, 2),
            'finding': finding,
        })
    return pd.DataFrame.from_records(records)


def _maoming_fcf(workspace, comparisons):
    company = '000637.SZ'
    fields = ['n_cashflow_act', 'c_pay_acq_const_fiolta', 'revenue']
    rows = comparisons.loc[comparisons['ts_code'].eq(company)]
    statement = rows.pivot(index='end_date', columns='field', values='first_value_cny')
    annual = statement.loc['2024-12-31', fields].to_numpy()
    quarter = statement.loc['2025-03-31', fields].to_numpy()
    # Comparative January–March 2024 values already public in the April 2025 report.
    prior_quarter = np.array([42_303_774.67, 29_721_074.09, 1_193_726_277.45])
    if not np.isfinite(np.r_[annual, quarter, prior_quarter]).all():
        raise ValueError('The published Maoming values are incomplete')
    availability = rows.groupby('end_date')['first_available_at'].max()
    q4_ready = availability.loc['2024-12-31']
    q1_ready = max(q4_ready, availability.loc['2025-03-31'])
    parts = [
        ('2024Q4', 'FY2024', q4_ready, annual),
        ('2025Q1', 'FY2024 + 2025Q1 - 2024Q1', q1_ready, annual + quarter - prior_quarter),
    ]
    records = []
    for period, date in [('2025-04', '2025-04-30'), ('2025-05', '2025-05-30')]:
        path = workspace / FEATURE_RUN / 'feature_panel_raw' / f'month={period}' / 'part.parquet'
        columns = ['formation_date', 'market_cap_cny', 'F42', 'F43', 'F42__missing_reason', 'F43__missing_reason']
        frame = pl.scan_parquet(path).filter(pl.col('ts_code') == company).select(columns).collect()
        if frame.height != 1:
            raise ValueError(f'Could not identify the 000637.SZ formation stock row in {period}')
        row = frame.row(0, named=True)
        if row['formation_date'].date().isoformat() != date or row['market_cap_cny'] <= 0:
            raise ValueError(f'Unexpected 000637.SZ feature identity or market cap in {period}')
        for anchor, basis, ready, inputs in parts:
            if pd.Timestamp(date) < ready:
                raise ValueError(f'Maoming {anchor} was unavailable at the {date} formation')
            op_cash, capex, revenue = inputs
            free_cash = op_cash - capex
            records.append({
                'ts_code': company, 'formation_date': date, 'anchor_period': anchor,
                'ttm_input_basis': basis, 'first_available_at': ready,
                'ttm_operating_cash_flow_cny': round(op_cash, 2), 'ttm_capex_cny': round(capex, 2),
                'ttm_revenue_cny': round(revenue, 2), 'ttm_free_cash_flow_cny': round(free_cash, 2),
                'market_cap_cny': row['market_cap_cny'],
                'implied_f42': free_cash / row['market_cap_cny'], 'implied_f43': free_cash / revenue,
                'archived_f42': row['F42'], 'archived_f43': row['F43'],
                'archived_f42_missing_reason': row['F42__missing_reason'],
                'archived_f43_missing_reason': row['F43__missing_reason'],
                'feature_panel_path': str(path.relative_to(workspace)),
                'fy_cash_flow_url': 'https://static.cninfo.com.cn/finalpage/2025-04-29/1223369814.PDF#page=122',
                'fy_revenue_url': 'https://static.cninfo.com.cn/finalpage/2025-04-29/1223369814.PDF#page=7',
                'q1_cash_flow_url': 'https://static.cninfo.com.cn/finalpage/2025-04-29/1223369848.PDF#page=12',
                'q1_revenue_url': 'https://static.cninfo.com.cn/finalpage/2025-04-29/1223369848.PDF#page=2',
                'q1_cash_flow_locator': 'Consolidated current and prior-year comparative cash-flow columns',
                'scope': 'Published-value arithmetic with specified fiscal anchor',
            })
    return pd.DataFrame.from_records(records)


def run_original_release_audit(workspace, output_dir):
    """Run the documented filing pilot against the raw and frozen statement snapshots."""
    workspace = Path(workspace).resolve()
    output = (workspace / output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    filings = pd.read_csv(workspace / FILING_VALUES, parse_dates=['end_date', 'first_report_date', 'correction_date'])
    stock_run = workspace / V5_RUN
    deployed = pd.read_parquet(
        stock_run / 'portfolios/EXPANDED_RF_RF/daily.parquet', columns=['trade_date'],
    )
    calendar = pd.DatetimeIndex(deployed['trade_date'])
    refits = pd.read_csv(stock_run / 'models/refit_audit.csv', parse_dates=['formation_date'])
    formations = pd.DatetimeIndex(refits.loc[refits['arm'].eq('EXPANDED_RF_RF'), 'formation_date'])
    comparisons = _compare(workspace, filings, calendar, formations)
    summary = comparisons.pivot_table(index='case', columns='finding', values='field', aggfunc='size', fill_value=0)
    summary['fields_compared'] = summary.sum(axis=1)
    result = {
        'field_comparisons': comparisons,
        'summary': summary.rename_axis(columns=None).reset_index(),
        'maoming_fcf_reconstruction': _maoming_fcf(workspace, comparisons),
    }
    for name, table in result.items():
        table.to_csv(output / f'{name}.csv', index=False)
    return result
