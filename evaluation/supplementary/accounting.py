"""Audit archived statement vintages and test additions in a common linear model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.special import expit
from threadpoolctl import threadpool_limits

from release_workspace import read_archived_json, stock_configuration
from portfolio_execution.equity_simulator.core.cache import atomic_json
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel, write_month_partition
from stock_selection.model import EXPANDED_IDS, KEYS, ORIGINAL_IDS, SCORE_COLUMNS, _eligible_columns, _indexed_cohorts, _prepare_month, _training_window
from portfolio_execution.stock_book import _portfolio_settings, _select_targets


STOCK_RUN = Path("outputs/v5/run_20261115T185230Z_ef1b97")
ADDITIONS = EXPANDED_IDS[len(ORIGINAL_IDS):]
MASKS = tuple(f"{factor}__missing" for factor in EXPANDED_IDS)
DESIGN = (*EXPANDED_IDS, *MASKS)
PENALTY = 0.01


def _panel(workspace, path):
    return MonthlyPanel.from_manifest(read_archived_json(workspace, path))


def audit_statement_vintages(workspace):
    """Inventory report types and whether a firm-period has paired observations."""
    rows = []
    for source in ("income", "balancesheet", "cashflow"):
        paths = sorted((workspace / source).glob("year=*/*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No raw {source} statement partitions")
        fields = ["ts_code", "end_date", "report_type", "update_flag"]
        frames = [pl.read_parquet(path, columns=fields).select(pl.all().cast(pl.String)) for path in paths]
        data = pl.concat(frames).to_pandas()
        relevant = data.loc[data["end_date"].between("20100101", "20260917")]
        all_keys = ["ts_code", "end_date"]
        rows.append({
            "source": source, "archive_files": len(paths), "archive_rows": len(data),
            "study_period_rows": len(relevant),
            "report_types": ", ".join(sorted(data["report_type"].dropna().unique())),
            "study_period_update_flag_0": int(relevant["update_flag"].eq("0").sum()),
            "study_period_update_flag_1": int(relevant["update_flag"].eq("1").sum()),
            "study_period_pre_adjustment_type_5_rows": int(relevant["report_type"].eq("5").sum()),
            "study_period_repeated_company_periods": len(relevant.loc[relevant.duplicated(all_keys, keep=False), all_keys].drop_duplicates()),
        })
    return pd.DataFrame(rows)


def _design(frame):
    values = frame.loc[:, list(EXPANDED_IDS)].rank(pct=True).to_numpy(dtype=np.float64) - 0.5
    masks = frame.loc[:, list(MASKS)].to_numpy(dtype=np.float64)
    return np.column_stack((values, masks))


def _training_statistics(frame, outcomes):
    labeled = outcomes["label"].notna()
    y = outcomes.loc[labeled, "label"].to_numpy(dtype=np.float64)
    x = _design(frame)[labeled.to_numpy()]
    observed = frame[[f"{factor}__observed" for factor in EXPANDED_IDS]].sum().to_numpy()
    applicable = frame[[f"{factor}__applicable" for factor in EXPANDED_IDS]].sum().to_numpy()
    return len(y), x.sum(axis=0), x.T @ x, y.sum(), x.T @ y, observed, applicable


def _coefficients(statistics, indices):
    n = sum(row[0] for row in statistics)
    mean = sum(row[1][indices] for row in statistics) / n
    cross = sum(row[2][np.ix_(indices, indices)] for row in statistics) / n - np.outer(mean, mean)
    target_mean = sum(row[3] for row in statistics) / n
    with_target = sum(row[4][indices] for row in statistics) / n - mean * target_mean
    scale = np.sqrt(np.maximum(np.diag(cross), 0))
    scale[scale < 1.0e-8] = 1.0
    standardized = cross / np.outer(scale, scale)
    standardized.flat[::len(indices) + 1] += PENALTY
    beta = np.linalg.solve(standardized, with_target / scale) / scale
    return target_mean - mean @ beta, beta


def _verified_join(frame, outcomes):
    frame = frame.sort_values("ts_code").reset_index(drop=True)
    outcomes = outcomes.sort_values("ts_code").reset_index(drop=True)
    if not frame[KEYS].astype(str).equals(outcomes[KEYS].astype(str)):
        raise ValueError("Archived prepared features and outcomes disagree on stock identities")
    return frame, outcomes


def _performance(name, scores, outcomes, date, stock_count, industry_limit):
    observed = np.isfinite(outcomes["forward_return"])
    ordered = scores.sort_values(["score", "ts_code"], ascending=[False, True])
    target = _select_targets(ordered, date, date, stock_count, industry_limit)
    picked = outcomes["ts_code"].isin(target["ts_code"]) & observed
    rank_ic = scores.loc[observed, "score"].rank().corr(outcomes.loc[observed, "forward_return"].rank())
    exact = observed & ~outcomes["is_outcome_assumption"].astype(bool)
    exact_rank_ic = scores.loc[exact, "score"].rank().corr(outcomes.loc[exact, "forward_return"].rank())
    return {
        "formation_date": date, "arm": name, "resolved_stocks": int(observed.sum()),
        "rank_ic": rank_ic, "exact_open_rank_ic": exact_rank_ic,
        "target_coverage": int(picked.sum()) / len(target),
        "gross_target_return": outcomes.loc[picked, "forward_return"].mean(),
        "gross_target_minus_universe": outcomes.loc[picked, "forward_return"].mean() - outcomes.loc[observed, "forward_return"].mean(),
    }


def _contrasts(monthly, pairs=None):
    if pairs is None:
        pairs = [
            ("RIDGE_ADDITION_MASKS", "RIDGE_BASELINE"),
            ("RIDGE_EXPANDED", "RIDGE_BASELINE"),
            ("RIDGE_EXPANDED", "RIDGE_ADDITION_MASKS"),
        ]
    rows = []
    for metric in ("rank_ic", "exact_open_rank_ic", "gross_target_minus_universe"):
        panel = monthly.pivot(index="formation_date", columns="arm", values=metric).sort_index()
        for arm, control in pairs:
            delta = (panel[arm] - panel[control]).dropna().to_numpy()
            rng = np.random.default_rng(42)
            starts = rng.integers(0, len(delta), size=(2_000, (len(delta) + 5) // 6))
            indices = ((starts[:, :, None] + np.arange(6)) % len(delta)).reshape(2_000, -1)
            sampled = delta[indices[:, :len(delta)]].mean(axis=1)
            lower, upper = np.quantile(sampled, [0.025, 0.975])
            rows.append({"arm": arm, "control": control, "metric": metric, "paired_formations": len(delta),
                         "mean_delta": delta.mean(), "block_ci_low": lower, "block_ci_high": upper,
                         "positive_share": (delta > 0).mean()})
    return pd.DataFrame(rows)


def _delay_additions(frame, source_path, previous_path, date, cfg):
    """Carry only accounting snapshots; reprice F42 using current capitalization."""
    source = pd.read_parquet(source_path)
    source = source.loc[source["eligible"], _eligible_columns(source)].sort_values("ts_code").reset_index(drop=True)
    if not source[KEYS].astype(str).equals(frame[KEYS].astype(str)):
        raise ValueError(f"Eligible inputs disagree with prepared features at {date.date()}")
    prior_columns = ["ts_code", "market_cap_cny"]
    for feature in ADDITIONS:
        prior_columns.extend([feature, f"{feature}__observed", f"{feature}__anchor_period"])
    if previous_path is None:
        previous = pd.DataFrame(columns=prior_columns).set_index("ts_code").reindex(frame["ts_code"])
    else:
        previous = pd.read_parquet(previous_path, columns=prior_columns).set_index("ts_code", verify_integrity=True)
        previous = previous.reindex(frame["ts_code"])
    previous = previous.reset_index(drop=True)
    # The eligibility archive has the cutoffs and raw features. The feature
    # archive separately stores formation-close market cap for the FCF yield.
    raw_dir = Path(cfg["v5"]["feature_run"]) / "feature_panel_raw"
    cap_path = raw_dir / f"month={date:%Y-%m}" / "part.parquet"
    market_cap = pd.read_parquet(cap_path, columns=["ts_code", "market_cap_cny"]).set_index("ts_code", verify_integrity=True)
    current_cap = market_cap["market_cap_cny"].reindex(frame["ts_code"]).reset_index(drop=True)
    max_age = cfg["accounting"]["max_fiscal_period_age_calendar_days"]
    for feature in ADDITIONS:
        observed = previous[f"{feature}__observed"].eq(True)
        anchor = pd.to_datetime(previous[f"{feature}__anchor_period"])
        stale = (date - anchor).dt.days.gt(max_age)
        values = pd.to_numeric(previous[feature], errors="coerce")
        if feature == "F42":
            prior_cap = pd.to_numeric(previous["market_cap_cny"], errors="coerce")
            values = (values * prior_cap / current_cap).where(prior_cap.gt(0) & current_cap.gt(0))
        source[feature] = values.where(observed & ~stale)
        source[f"{feature}__missing_reason"] = np.where(stale, "stale_report", "")
    delayed, _ = _prepare_month(source, date, cfg.get("preprocessing", {}))
    delayed_columns = [column for column in delayed if column.split("__")[0] in ADDITIONS]
    frame[delayed_columns] = delayed[delayed_columns]
    return frame


def run_accounting_study(workspace, output_dir, *, delay_formations=0, persist_scores=True):
    """Use the frozen V5 clock and 70% admission for three matched ridge arms."""
    workspace = Path(workspace).resolve()
    output = workspace / output_dir
    output.mkdir(parents=True, exist_ok=True)
    run = workspace / STOCK_RUN
    cfg, _ = stock_configuration(workspace, run)
    models = run / "models"
    prepared = _panel(workspace, models / "prepared_panel_manifest.json")
    labels = _panel(workspace, models / "labels_and_outcomes_manifest.json")
    archive = _panel(workspace, models / "predictions/EXPANDED_RF_RF/manifest.json")
    cohorts = _indexed_cohorts(pd.read_csv(models / "label_cohort_quality.csv"))
    fits = pd.read_csv(models / "refit_audit.csv", parse_dates=["formation_date"]).query("arm == 'EXPANDED_RF_RF'").set_index("formation_date")
    evaluation = pd.read_csv(run / "evaluation/predictive_by_formation.csv", parse_dates=["formation_date"])
    comparable = set(evaluation.loc[evaluation["arm"].eq("EXPANDED_RF_RF") & evaluation["rank_ic"].notna(), "formation_date"])
    count = int(cfg["models"]["training_months"])
    minimum = cfg["models"]["exploratory_cohort_coverage"]
    admission_floor = cfg["models"]["minimum_training_factor_coverage"]
    stocks, _, industry_limit = _portfolio_settings(cfg)
    if not isinstance(delay_formations, int) or delay_formations < 0:
        raise ValueError("The snapshot delay must be a nonnegative integer number of formations")
    if delay_formations and persist_scores:
        raise ValueError("Delayed scores are diagnostics and cannot replace the archived ridge comparator")

    vintage = audit_statement_vintages(workspace)
    stats, monthly, paths, rows, admission = {}, [], {}, {}, []
    with threadpool_limits(limits=1, user_api="blas"):
        dates = prepared.months
        raw = Path(cfg["v5"]["feature_run"]) / "feature_panel_raw"
        for position, date in enumerate(dates):
            if persist_scores and date in archive.paths and not archive.row_counts[date]:
                paths[date] = write_month_partition(output / "expanded_ridge_scores", date, archive.read(date))
                rows[date] = 0
            frame, outcomes = _verified_join(prepared.read(date), labels.read(date))
            if delay_formations:
                previous = dates[position - delay_formations] if position >= delay_formations else None
                if previous is not None and date.to_period("M") - delay_formations != previous.to_period("M"):
                    raise ValueError(f"Historical feature panel skips a monthly snapshot before {date.date()}")
                previous_path = None if previous is None else raw / f"month={previous:%Y-%m}" / "part.parquet"
                current_path = run / "eligible_panel" / f"month={date:%Y-%m}" / "part.parquet"
                frame = _delay_additions(frame, current_path, previous_path, date, cfg)
            if date in archive.paths and archive.row_counts[date]:
                window, reason, _ = _training_window(cohorts, date, count, minimum)
                expected = list(pd.to_datetime(json.loads(fits.loc[date, "train_months_json"])))
                if reason or list(window["formation_date"]) != expected or len(frame) != archive.row_counts[date]:
                    raise ValueError(f"Ridge input calendar differs from archived V5 fit at {date.date()}")
                training = [stats[month] for month in expected]
                observed = sum(item[5] for item in training)
                applicable = sum(item[6] for item in training)
                coverage = np.divide(observed, applicable, out=np.zeros(len(EXPANDED_IDS)), where=applicable > 0)
                eligible = set(np.asarray(EXPANDED_IDS)[coverage >= admission_floor])
                base = [feature for feature in ORIGINAL_IDS if feature in eligible]
                add = [feature for feature in ADDITIONS if feature in eligible]
                base_columns = base + [f"{feature}__missing" for feature in base]
                full_columns = base_columns + [f"{feature}__missing" for feature in add]
                specifications = {"RIDGE_BASELINE": base_columns, "RIDGE_ADDITION_MASKS": full_columns,
                                  "RIDGE_EXPANDED": full_columns + add}
                design = _design(frame)
                admission.append({"formation_date": date, "baseline_factors": len(base), "expanded_additions": len(add)})
                for arm, columns in specifications.items():
                    indices = [DESIGN.index(column) for column in columns]
                    intercept, beta = _coefficients(training, indices)
                    scores = frame[KEYS].assign(score=expit(intercept + design[:, indices] @ beta))
                    if persist_scores and arm == "RIDGE_EXPANDED":
                        paths[date] = write_month_partition(output / "expanded_ridge_scores", date, scores)
                        rows[date] = len(scores)
                    if date in comparable:
                        monthly.append(_performance(arm, scores, outcomes, date, stocks, industry_limit))
            if outcomes["label"].notna().any():
                stats[date] = _training_statistics(frame, outcomes)

    if persist_scores:
        if set(rows) != set(archive.paths):
            raise ValueError("Ridge score manifest does not cover the archived V5 forecast calendar")
        atomic_json(output / "expanded_ridge_manifest.json", MonthlyPanel(paths, rows, SCORE_COLUMNS).manifest())
    monthly = pd.DataFrame(monthly)
    if set(monthly["formation_date"]) != comparable:
        raise ValueError("Ridge accounting tests lost a comparable V5 formation")
    summary = monthly.groupby("arm", sort=False).agg(
        formations=("formation_date", "size"), stock_months=("resolved_stocks", "sum"),
        mean_rank_ic=("rank_ic", "mean"), mean_exact_open_rank_ic=("exact_open_rank_ic", "mean"),
        gross_target_return=("gross_target_return", "mean"), gross_target_minus_universe=("gross_target_minus_universe", "mean"),
        mean_target_coverage=("target_coverage", "mean"),
    ).reset_index()
    result = {"vintage_inventory": vintage, "accounting_monthly": monthly, "accounting_summary": summary,
              "accounting_contrasts": _contrasts(monthly), "accounting_admission": pd.DataFrame(admission)}
    for name, table in result.items():
        table.to_csv(output / f"{name}.csv", index=False)
    return result


def run_accounting_timing_study(workspace, output_dir):
    """Evaluate one- and three-formation lagged vintages of the archived snapshots."""
    workspace = Path(workspace).resolve()
    output = workspace / output_dir
    previous = workspace / "outputs/v5_further_evaluation/accounting/accounting_monthly.csv"
    if previous.is_file():
        reference = pd.read_csv(previous, parse_dates=["formation_date"])
    else:
        reference = run_accounting_study(workspace, output / "as_archived", persist_scores=False)["accounting_monthly"]
    full = reference.loc[reference["arm"].isin(["RIDGE_BASELINE", "RIDGE_EXPANDED"])]
    expanded = full.loc[full["arm"].eq("RIDGE_EXPANDED")]
    expected = set(expanded["formation_date"])
    monthly = [full]
    counts = []
    for delay in (1, 3):
        result = run_accounting_study(workspace, output / f"delay_{delay}", delay_formations=delay, persist_scores=False)
        delayed = result["accounting_monthly"]
        base = delayed.loc[delayed["arm"].eq("RIDGE_BASELINE")]
        pd.testing.assert_frame_equal(full.loc[full["arm"].eq("RIDGE_BASELINE")].reset_index(drop=True),
                                      base.reset_index(drop=True), check_exact=False, atol=1e-13)
        delayed = delayed.loc[delayed["arm"].eq("RIDGE_EXPANDED")].copy()
        if set(delayed["formation_date"]) != expected:
            raise ValueError("Delayed and original accounting tests must share all outcome formations")
        delayed["arm"] = f"RIDGE_DELAY_{delay}"
        monthly.append(delayed)
        counts.append(result["accounting_admission"].assign(delay_formations=delay))
    monthly = pd.concat(monthly, ignore_index=True)
    comparisons = [(arm, control) for arm in ("RIDGE_EXPANDED", "RIDGE_DELAY_1", "RIDGE_DELAY_3")
                   for control in ("RIDGE_BASELINE", "RIDGE_EXPANDED") if arm != control]
    summary = monthly.groupby("arm", sort=False).agg(
        formations=("formation_date", "size"), mean_rank_ic=("rank_ic", "mean"),
        exact_open_rank_ic=("exact_open_rank_ic", "mean"),
        gross_target_minus_universe=("gross_target_minus_universe", "mean"),
    ).reset_index()
    timing = monthly.loc[monthly["arm"].ne("RIDGE_BASELINE")].copy()
    timing["formation_group"] = np.where(timing["formation_date"].dt.month.isin((4, 8, 10)),
                                        "April, August, or October formation", "Other formations")
    by_group = timing.groupby(["arm", "formation_group"], sort=False).agg(
        formations=("formation_date", "size"), mean_rank_ic=("rank_ic", "mean"),
        gross_target_minus_universe=("gross_target_minus_universe", "mean"),
    ).reset_index()
    tables = {"timing_summary": summary, "timing_contrasts": _contrasts(monthly, comparisons),
              "timing_monthly": monthly, "timing_admission": pd.concat(counts, ignore_index=True),
              "timing_by_formation_group": by_group}
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    atomic_json(output / "run_manifest.json", {
        "stock_run": STOCK_RUN, "scored_formations": len(expected), "delays_formations": [1, 3],
        "substitution": "Retain V5 baseline features, outcomes and cohort clock. Replace F42–F54 with earlier archived accounting snapshots. "
                        "Recompute the F42 yield on current market capitalization and rerun the original preprocessing and admission.",
        "qualification": "Timing sensitivity on unverified vendor vintages. The quarterly smoothing and availability effects remain combined.",
    })
    return tables


def trace_accounting_inputs(workspace, stock, features, first_month, last_month):
    """Locate the accounting values actually available to the archived V5 model."""
    workspace = Path(workspace).resolve()
    run = workspace / STOCK_RUN
    cfg, _ = stock_configuration(workspace, run)
    raw = Path(cfg["v5"]["feature_run"]) / "feature_panel_raw"
    records = []
    for month in pd.period_range(first_month, last_month, freq="M"):
        partition = f"month={month}"
        eligible = pd.read_parquet(run / "eligible_panel" / partition / "part.parquet",
                                   columns=["ts_code", "eligible"], filters=[("ts_code", "=", stock)])
        fields = ["ts_code", "formation_date", "market_cap_cny"]
        for feature in features:
            fields.extend([feature, f"{feature}__anchor_period", f"{feature}__observed",
                           f"{feature}__missing_reason", f"{feature}__component_source_row_ids"])
        row = pd.read_parquet(raw / partition / "part.parquet", columns=fields, filters=[("ts_code", "=", stock)])
        if row.empty and eligible.empty:
            continue
        if len(row) != 1 or len(eligible) != 1:
            raise ValueError(f"Expected one record for {stock} in {month}")
        row = row.iloc[0]
        for feature in features:
            records.append({"stock": stock, "formation_date": row["formation_date"],
                            "eligible_in_v5": eligible["eligible"].item(), "feature": feature,
                            "observed": row[f"{feature}__observed"], "value": row[feature],
                            "anchor_period": row[f"{feature}__anchor_period"],
                            "missing_reason": row[f"{feature}__missing_reason"],
                            "source_row_ids": row[f"{feature}__component_source_row_ids"]})
    return pd.DataFrame(records)
