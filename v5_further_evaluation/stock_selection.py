"""Compare V5 stock selection on aligned formations and funded execution."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from release_workspace import archived_path, read_archived_json, stock_configuration
from rf_rf_v2.core.cache import atomic_json, file_digest
from rf_rf_v2.core.diagnostics import performance_stats
from rf_rf_v2.core.panels import MonthlyPanel, write_month_partition
from rf_rf_v5.inputs import load_inputs
from rf_rf_v5.model import KEYS, SCORE_COLUMNS
from rf_rf_v5.portfolio import build_targets, run_portfolios


SOURCE_RUN = Path("outputs/v5/run_20261115T185230Z_ef1b97")
OUTPUT_DIR = Path("outputs/v5_further_evaluation/stock_selection")
RF = "EXPANDED_RF_RF"
RF2 = "EXPANDED_RF2"
STYLE = "STYLE_MATCHED"
RIDGE = "EXPANDED_RIDGE"
STYLES = {"F24": "log_market_cap", "adv_cny": "adv_20_cny",
          "F27": "momentum_63", "F31": "volatility_63"}
EXACT = "exact_adjusted_open_proxy"


def _panel(workspace, source):
    if isinstance(source, MonthlyPanel):
        return source
    return MonthlyPanel.from_manifest(read_archived_json(workspace, source))


def _paths(workspace, output_dir, source_run=None):
    workspace = Path(workspace).resolve()
    source = workspace / archived_path(workspace, source_run or SOURCE_RUN)
    output = (workspace / (output_dir or OUTPUT_DIR)).resolve()
    if output.is_relative_to(source.resolve()):
        raise ValueError("Use an output folder outside the archived V5 run")
    output.mkdir(parents=True, exist_ok=True)
    return source, output


def _fix_calendar(scores, baseline):
    if not scores.months.equals(baseline.months):
        raise ValueError("Comparator and RF forecasts must cover the same formation calendar")
    if scores.row_counts != baseline.row_counts:
        raise ValueError("Comparator and RF must use the same scoreable counts and no-fit dates")
    for date, count in scores.row_counts.items():
        if count:
            actual = scores.read(date, columns=KEYS).sort_values("ts_code").reset_index(drop=True)
            expected = baseline.read(date, columns=KEYS).sort_values("ts_code").reset_index(drop=True)
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def _match_styles(raw, rf_target, date):
    raw = raw.sort_values("ts_code").set_index("ts_code", drop=False)
    picked = rf_target.sort_values("ts_code")
    ranks = raw[list(STYLES)].rank(pct=True)
    missing = ranks.isna()
    values = ranks.fillna(0.5)
    pair_rows = []
    for industry, group in picked.groupby("index_code", sort=True):
        reference = group["ts_code"].tolist()
        candidates = raw.index[raw["index_code"].eq(industry)]
        distance = cdist(values.loc[reference], values.loc[candidates], "sqeuclidean")
        mismatch = cdist(missing.loc[reference].astype(float), missing.loc[candidates].astype(float), "hamming")
        # Retain as few RF names as possible even when an industry has too few
        # non-picks. Subject to that, minimize total rank and missingness distance.
        penalty = (len(STYLES) + 1) * (len(reference) + 1)
        cost = distance + mismatch + penalty * candidates.isin(reference)
        row, col = linear_sum_assignment(cost)
        if len(row) != len(reference):
            raise ValueError(f"Insufficient eligible controls for {industry} on {date.date()}")
        for i, j in zip(row, col, strict=True):
            original, control = reference[i], candidates[j]
            pair = {"formation_date": date, "index_code": industry, "rf_code": original,
                    "control_code": control, "retained_rf_name": control in reference,
                    "rank_distance": np.sqrt(distance[i, j])}
            for field, label in STYLES.items():
                pair[f"rf_{label}_rank"] = ranks.at[original, field]
                pair[f"control_{label}_rank"] = ranks.at[control, field]
            pair_rows.append(pair)
    pairs = pd.DataFrame(pair_rows)
    if len(pairs) != len(picked) or pairs.control_code.duplicated().any():
        raise AssertionError(f"Style controls did not preserve unique portfolio slots on {date.date()}")
    # Binary scores solely encode the selected allocation for the original target builder.
    return raw[KEYS].assign(score=raw.index.isin(pairs.control_code).astype(float)), pairs


def _style_book(source, output, baseline, reference):
    partitions, counts, match_rows = {}, {}, []
    for date in baseline.months:
        selected = baseline.read(date)
        if selected.empty:
            scores = selected
        else:
            path = source / "eligible_panel" / f"month={date:%Y-%m}" / "part.parquet"
            raw = pd.read_parquet(path, columns=[*KEYS, "eligible", *STYLES])
            raw = raw.loc[raw.eligible]
            selected_keys = selected[KEYS].sort_values("ts_code").reset_index(drop=True)
            raw_keys = raw[KEYS].sort_values("ts_code").reset_index(drop=True)
            pd.testing.assert_frame_equal(raw_keys, selected_keys, check_dtype=False)
            scores, pairs = _match_styles(raw, reference.read(date), date)
            match_rows.append(pairs)
        partitions[date] = write_month_partition(output / "scores" / STYLE, date, scores[SCORE_COLUMNS])
        counts[date] = len(scores)
    style = MonthlyPanel(partitions, counts, SCORE_COLUMNS)
    atomic_json(output / "scores" / STYLE / "manifest.json", style.manifest())
    pairs = pd.concat(match_rows, ignore_index=True)
    pairs.to_parquet(output / "style_pairs.parquet", index=False)
    balance = [{"field": label,
                "mean_rf_percentile": pairs[f"rf_{label}_rank"].mean(),
                "mean_control_percentile": pairs[f"control_{label}_rank"].mean(),
                "mean_absolute_paired_percentile_gap": (
                    pairs[f"rf_{label}_rank"] - pairs[f"control_{label}_rank"]).abs().mean(),
                "comparable_pairs": int(pairs[[f"rf_{label}_rank", f"control_{label}_rank"]].notna().all(axis=1).sum()),
                "pairs": len(pairs), "retained_rf_name_fraction": pairs.retained_rf_name.mean()}
               for label in STYLES.values()]
    pd.DataFrame(balance).to_csv(output / "style_balance.csv", index=False)
    return style, pairs


def _verify_targets(built, archived):
    if not built.months.equals(archived.months):
        raise AssertionError("Reconstructed RF schedule differs from the archive")
    columns = ["ts_code", "index_code", "target_weight"]
    for date in built.months:
        before = archived.read(date, columns).sort_values("ts_code").reset_index(drop=True)
        after = built.read(date, columns).sort_values("ts_code").reset_index(drop=True)
        pd.testing.assert_frame_equal(before, after, check_dtype=False, atol=1e-14, rtol=0)


def _prepare_books(workspace, source, output, scores):
    cfg, market_cfg = stock_configuration(workspace, source)
    evidence = read_archived_json(workspace, source / "source_manifest.json")
    implementation = {**evidence["reused_module_sha256"],
                      "rf_rf_v5/portfolio.py": evidence["v5_source_sha256"]["portfolio.py"]}
    # Accept only the exact archived implementation or this reviewed path-relocation revision.
    relocation_revision = (
        "rf_rf_v2/alpha.py",
        "fdf46b368827c825055b5e325003b368a9e4b7175386f316976e748f545be355",
        "9906f686705de5c844a6536205cd4c9c34cafdaaec0bac8f0b59abb3fbc70afb",
    )
    for name, digest in implementation.items():
        actual = file_digest(workspace / name)
        if actual != digest and (name, digest, actual) != relocation_revision:
            raise ValueError(f"The V5 execution source differs from the frozen implementation: {name}")
    cfg["paths"]["cache"] = str(output / "execution_cache")
    market, _ = load_inputs(cfg, market_cfg, output)
    books = build_targets(scores, market, cfg, output)
    return books, market, cfg, market_cfg


def replay_books(workspace, output_dir, scores, *, source_run=None):
    """Build 120/18 targets and run the unchanged funded engine for score panels."""
    workspace = Path(workspace).resolve()
    source, output = _paths(workspace, output_dir, source_run)
    books, market, cfg, _ = _prepare_books(workspace, source, output, scores)
    return {arm: result["daily"] for arm, result in run_portfolios(books, market, cfg, output).items()}


def _gross_outputs(labels, scores, books, pairs, cutoff, output):
    forecast_rows, gross_rows, style_rows = [], [], []
    for date in scores[RF].months:
        if not scores[RF].row_counts[date]:
            continue
        outcome = labels.read(date, [*KEYS, "forward_return", "label", "label_available_at",
                                     "target_exit_at", "return_status"])
        if not outcome.target_exit_at.le(cutoff).all():
            continue
        observed = outcome.forward_return.notna() & outcome.label_available_at.le(cutoff)
        for sample, usable in (("resolved", observed), ("exact_open", observed & outcome.return_status.eq(EXACT))):
            names = outcome.loc[usable, [*KEYS, "forward_return", "label"]]
            universe_mean = names.forward_return.mean()
            realized_top_120 = set(names.sort_values(["forward_return", "ts_code"], ascending=[False, True])
                                   .head(120).ts_code)
            for arm, panel in scores.items():
                if arm != STYLE:
                    comparable = names.merge(panel.read(date), on=KEYS, validate="one_to_one")
                    if len(comparable) != len(names):
                        raise ValueError(f"{arm} score coverage differs from the outcome panel at {date.date()}")
                    tail = comparable.label.notna()
                    forecast_rows.append({
                        "formation_date": date, "arm": arm, "sample": sample, "stock_months": len(comparable),
                        "rank_ic": spearmanr(comparable.score, comparable.forward_return).statistic,
                        "tail_auc": (roc_auc_score(comparable.loc[tail, "label"], comparable.loc[tail, "score"])
                                     if comparable.loc[tail, "label"].nunique() == 2 else np.nan),
                    })
                target = books[arm]["targets"].read(date, KEYS)
                realized = target.merge(names, on=KEYS, validate="one_to_one")
                gross_rows.append({
                    "formation_date": date, "arm": arm, "sample": sample, "target_count": len(target),
                    "outcome_coverage": len(realized) / len(target),
                    "gross_target_return": realized.forward_return.mean(), "universe_return": universe_mean,
                    "target_minus_universe": realized.forward_return.mean() - universe_mean,
                    "precision_realized_top_30pct": realized.label.eq(1).fillna(False).mean(),
                    "precision_realized_top_120": realized.ts_code.isin(realized_top_120).mean(),
                })
            lookup = names.set_index("ts_code").forward_return
            matches = pairs.loc[pairs.formation_date.eq(date)].assign(
                rf_return=lambda x: x.rf_code.map(lookup), control_return=lambda x: x.control_code.map(lookup),
            )
            usable_pairs = matches.dropna(subset=["rf_return", "control_return"])
            style_rows.append({"formation_date": date, "sample": sample, "pairs": len(matches),
                               "resolved_pairs": len(usable_pairs),
                               "mean_paired_rf_minus_style": (usable_pairs.rf_return - usable_pairs.control_return).mean()})
    forecast = pd.DataFrame(forecast_rows)
    gross = pd.DataFrame(gross_rows)
    style = pd.DataFrame(style_rows)
    forecast.to_csv(output / "forecast_by_formation.csv", index=False)
    gross.to_csv(output / "gross_by_formation.csv", index=False)
    style.to_csv(output / "style_pair_returns_by_formation.csv", index=False)
    forecast_summary = forecast.groupby(["arm", "sample"], as_index=False).agg(
        months=("formation_date", "size"), stock_months=("stock_months", "sum"),
        mean_rank_ic=("rank_ic", "mean"), mean_tail_auc=("tail_auc", "mean"),
    )
    gross_columns = ["target_count", "outcome_coverage", "gross_target_return", "universe_return",
                     "target_minus_universe", "precision_realized_top_30pct", "precision_realized_top_120"]
    gross_summary = gross.groupby(["arm", "sample"], as_index=False)[gross_columns].mean()
    gross_summary["months"] = gross.groupby(["arm", "sample"]).size().to_numpy()
    style_summary = style.groupby("sample", as_index=False).agg(
        months=("formation_date", "size"), total_pairs=("pairs", "sum"),
        resolved_pairs=("resolved_pairs", "sum"), mean_paired_rf_minus_style=("mean_paired_rf_minus_style", "mean"),
    )
    for name, frame in (("forecast", forecast_summary), ("gross", gross_summary), ("style_pair_returns", style_summary)):
        frame.to_csv(output / f"{name}_summary.csv", index=False)
    return {"forecast": forecast_summary, "gross": gross_summary, "style_pair_returns": style_summary}


def _funded_outputs(source, output, funded):
    armed = {**{arm: pd.read_parquet(source / "portfolios" / arm / "daily.parquet") for arm in (RF, RF2)}, **funded}
    baseline = armed[RF]
    summary, monthly = [], []
    for arm, daily in armed.items():
        if not daily.trade_date.equals(baseline.trade_date) or not daily.rf_available.equals(baseline.rf_available):
            raise AssertionError(f"{arm} funded calendar or buy authorization differs from V5")
        net = daily.net_return
        stats = performance_stats(net)
        summary.append({"arm": arm, "sessions": len(daily), "start": daily.trade_date.iloc[0],
                        "end": daily.trade_date.iloc[-1],
                        **{f"net_{name}": stats[name] for name in ("cagr", "volatility", "sharpe", "max_drawdown", "total_return")},
                        "annualized_one_way_turnover": daily.turnover_one_way.mean() * 252,
                        "total_cost_cny": daily.costs_cash.sum(), "mean_cash_weight": daily.cash_weight.mean()})
        months = daily.trade_date.dt.to_period("M")
        grouped = (1 + net).groupby(months).prod() - 1
        monthly.append(grouped.rename(arm))
    result = pd.DataFrame(summary)
    baseline_cagr = result.loc[result.arm.eq(RF), "net_cagr"].item()
    result["cagr_delta_vs_screened_rf"] = result.net_cagr - baseline_cagr
    result.to_csv(output / "funded_summary.csv", index=False)
    monthly = pd.concat(monthly, axis=1).rename_axis("month").reset_index()
    monthly["fully_covered_calendar_month"] = monthly.month.lt(monthly.month.max())
    monthly.to_csv(output / "funded_paired_monthly.csv", index=False)
    return result


def write_paired_comparisons(output, *, include_funded=True):
    """Save descriptive six-month paired block intervals on monthly differences."""
    output = Path(output)
    gross = pd.read_csv(output / "gross_by_formation.csv", parse_dates=["formation_date"])
    pairs = pd.read_csv(output / "style_pair_returns_by_formation.csv", parse_dates=["formation_date"])
    tests = []
    for sample, frame in gross.groupby("sample", sort=True):
        pivot = frame.pivot(index="formation_date", columns="arm", values="gross_target_return")
        for comparator in pivot.columns.drop(RF):
            tests.append((f"gross_{sample}", comparator, pivot.index, pivot[RF] - pivot[comparator]))
    for sample, frame in pairs.groupby("sample", sort=True):
        tests.append((f"gross_pair_{sample}", STYLE, frame.formation_date, frame.mean_paired_rf_minus_style))
    if include_funded:
        funded = pd.read_csv(output / "funded_paired_monthly.csv")
        funded = funded.loc[funded.fully_covered_calendar_month].set_index("month")
        for comparator in funded.columns.drop([RF, "fully_covered_calendar_month"]):
            tests.append(("net_funded", comparator, funded.index, funded[RF] - funded[comparator]))
    rows = []
    for sample, comparator, dates, delta in tests:
        index = pd.PeriodIndex(dates, freq="M")
        grid = pd.Series(delta.to_numpy(), index=index).reindex(pd.period_range(index.min(), index.max(), freq="M"))
        observed = grid.dropna()
        rng = np.random.default_rng(42)
        starts = rng.integers(len(grid), size=(4000, (len(grid) + 5) // 6))
        blocks = (starts[:, :, None] + np.arange(6)) % len(grid)
        indices = blocks.reshape(4000, -1)[:, :len(grid)]
        simulations = grid.to_numpy()[indices]
        counts = np.isfinite(simulations).sum(axis=1)
        sample_means = np.divide(np.nansum(simulations, axis=1), counts,
                                 out=np.full(len(counts), np.nan), where=counts > 0)
        low, high = np.nanquantile(sample_means, [0.025, 0.975])
        rows.append({"sample": sample, "arm": RF, "comparator": comparator,
                     "calendar_months": len(grid), "paired_months": len(observed),
                     "mean_monthly_rf_minus_control": observed.mean(), "wins_fraction": observed.gt(0).mean(),
                     "unadjusted_ci95_lower": low, "unadjusted_ci95_upper": high})
    result = pd.DataFrame(rows)
    result.to_csv(output / "paired_comparisons.csv", index=False)
    return result


def run_stock_selection(workspace, output_dir=None, *, ridge_manifest=None, replay=True):
    """Test a style-controlled benchmark and, if supplied, a causal ridge model."""
    workspace = Path(workspace).resolve()
    source, output = _paths(workspace, output_dir)
    if read_archived_json(workspace, source / "run_status.json")["status"] != "completed_with_source_limits":
        raise ValueError("The stock comparison requires the completed V5 source run")
    baseline, all_factors = (
        _panel(workspace, source / "models" / "predictions" / arm / "manifest.json") for arm in (RF, RF2)
    )
    labels = _panel(workspace, source / "models" / "labels_and_outcomes_manifest.json")
    reference = _panel(workspace, source / "targets" / RF / "manifest.json")
    style, pairs = _style_book(source, output, baseline, reference)
    scores = {RF: baseline, RF2: all_factors, STYLE: style}
    if ridge_manifest is not None:
        if not isinstance(ridge_manifest, MonthlyPanel):
            ridge_manifest = workspace / archived_path(workspace, ridge_manifest)
        scores[RIDGE] = _panel(workspace, ridge_manifest)
        _fix_calendar(scores[RIDGE], baseline)
    books, market, cfg, _ = _prepare_books(workspace, source, output, scores)
    _verify_targets(books[RF]["targets"], reference)
    _verify_targets(books[RF2]["targets"], _panel(workspace, source / "targets" / RF2 / "manifest.json"))
    for row in books[STYLE]["schedule"].itertuples():
        if row.success:
            target = books[STYLE]["targets"].read(row.formation_date)
            controls = pairs.loc[pairs.formation_date.eq(row.formation_date), "control_code"]
            if set(target.ts_code) != set(controls):
                raise AssertionError(f"Style target changed matching slots for {row.formation_date.date()}")
    baseline_daily = pd.read_parquet(source / "portfolios" / RF / "daily.parquet", columns=["trade_date"])
    cutoff = baseline_daily.trade_date.max() + pd.Timedelta(hours=16)
    result = _gross_outputs(labels, scores, books, pairs, cutoff, output)
    if replay:
        funded = run_portfolios({arm: books[arm] for arm in scores if arm in (STYLE, RIDGE)}, market, cfg, output)
        result["funded"] = _funded_outputs(source, output, {arm: value["daily"] for arm, value in funded.items()})
    result["paired_comparisons"] = write_paired_comparisons(output, include_funded=replay)
    atomic_json(output / "run_manifest.json", {
        "source_run": source, "source_config_sha256": file_digest(source / "config.json"),
        "source_outcome_manifest_sha256": file_digest(source / "models" / "labels_and_outcomes_manifest.json"),
        "source_rf_score_manifest_sha256": file_digest(source / "models" / "predictions" / RF / "manifest.json"),
        "arms": list(scores), "label_cutoff": cutoff, "matching_features": STYLES, "style_pairs": len(pairs),
        "style_rule": "Same dated industry count, optimal unique assignment by contemporaneous cross-sectional "
                      "percentile distance with missingness penalty. RF names may be retained only when needed.",
        "ridge_manifest": ridge_manifest if isinstance(ridge_manifest, (str, Path)) else None,
        "outage_policy": "All arms share archived V5 fresh-score dates; archived sell-only policy on outage dates.",
        "reference_parity": "For both archived RF arms, regenerated target stock, industry and weight parity passed.",
        "engine_parity": "The reused V2/V5 execution implementation SHA-256 checks matched the frozen source run or the reviewed path relocation.",
        "intervals": "Descriptive unadjusted 95% circular moving-block bootstrap, six calendar-month blocks, "
                     "4,000 draws, seed 42, unavailable forecast months retained as calendar holes.",
        "funded_replay": replay, "qualification": "Retrospective with archived V5 adjusted-unit and execution limits.",
    })
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ridge-manifest", type=Path)
    parser.add_argument("--gross-only", action="store_true")
    args = parser.parse_args()
    report = run_stock_selection(args.workspace, args.output, ridge_manifest=args.ridge_manifest,
                                 replay=not args.gross_only)
    for table, frame in report.items():
        print(f"\n{table}\n{frame.to_string(index=False)}")
