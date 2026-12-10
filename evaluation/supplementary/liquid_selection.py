"""Replay fixed V5 stock rankings in the more liquid half of each formation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from release_workspace import archived_path, read_archived_json
from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest
from portfolio_execution.equity_simulator.core.diagnostics import performance_stats
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel, write_month_partition
from data_preparation.stock_inputs import load_inputs
from stock_selection.model import KEYS, SCORE_COLUMNS
from portfolio_execution.stock_book import _select_targets, run_portfolios
from evaluation.supplementary.stock_selection import (
    EXACT, RF, RF2, RIDGE, STYLE, STYLES, OUTPUT_DIR as STOCK_OUTPUT,
    _match_styles, _panel, _paths, _prepare_books, _verify_targets,
)


OUTPUT_DIR = Path("outputs/v5_further_evaluation/liquid_selection")
RIDGE_MANIFEST = Path("outputs/v5_further_evaluation/accounting/expanded_ridge_manifest.json")
LIQUID = {arm: f"LIQUID_{arm}" for arm in (RF, RF2, RIDGE, STYLE)}
TARGET_COUNT = 120
INDUSTRY_COUNT_CAP = 18


def _prior_books(workspace, source, prior):
    return {arm: _panel(workspace, root / "targets" / arm / "manifest.json")
            for arm, root in ((RF, source), (RF2, source), (RIDGE, prior), (STYLE, prior))}


def _load_scores(workspace, source, ridge_path):
    return {RF: _panel(workspace, source / "models" / "predictions" / RF / "manifest.json"),
            RF2: _panel(workspace, source / "models" / "predictions" / RF2 / "manifest.json"),
            RIDGE: _panel(workspace, ridge_path)}


def _screen(source, scores, previous, output):
    months = scores[RF].months
    if any(not panel.months.equals(months) or panel.row_counts != scores[RF].row_counts for panel in scores.values()):
        raise ValueError("The frozen model arms must share formation and scoreability calendars")
    paths = {arm: {} for arm in LIQUID.values()}
    counts = {arm: {} for arm in LIQUID.values()}
    universes, screen_rows, style_pairs = {}, [], []
    for date in months:
        raw_path = source / "eligible_panel" / f"month={date:%Y-%m}" / "part.parquet"
        raw = pd.read_parquet(raw_path, columns=[*KEYS, "eligible", "formation_at", *STYLES])
        raw = raw.loc[raw.eligible].copy()
        if (raw.ts_code.duplicated().any() or not raw.formation_date.eq(date).all()
                or not raw.formation_at.dt.normalize().eq(date).all()
                or not np.isfinite(raw.adv_cny).all() or not raw.adv_cny.gt(0).all()):
            raise ValueError(f"Invalid formation-date ADV inputs for {date.date()}")
        liquid = raw.sort_values(["adv_cny", "ts_code"], ascending=[False, True]).head((len(raw) + 1) // 2)
        universes[date] = raw.assign(liquid_eligible=raw.ts_code.isin(liquid.ts_code))
        is_fresh = bool(scores[RF].row_counts[date])
        screen_rows.append({"formation_date": date, "fresh_forecasts": is_fresh,
                            "baseline_eligible": len(raw), "liquid_eligible": len(liquid),
                            "minimum_included_adv_cny": liquid.adv_cny.min(),
                            "median_eligible_adv_cny": raw.adv_cny.median(),
                            "median_liquid_eligible_adv_cny": liquid.adv_cny.median()})
        filtered = {}
        for arm, panel in scores.items():
            month = panel.read(date, SCORE_COLUMNS)
            if is_fresh:
                expected = raw[KEYS].sort_values("ts_code").reset_index(drop=True)
                actual = month[KEYS].sort_values("ts_code").reset_index(drop=True)
                pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
                month = month.loc[month.ts_code.isin(liquid.ts_code)]
            filtered[arm] = month
        filtered[STYLE] = filtered[RF]
        if is_fresh:
            prior_rf = previous[RF].read(date)
            execution, = prior_rf.execution_date.unique()
            ranked = filtered[RF].sort_values(["score", "ts_code"], ascending=[False, True])
            rf_target = _select_targets(ranked, date, execution, TARGET_COUNT, INDUSTRY_COUNT_CAP)
            if len(rf_target) != TARGET_COUNT:
                raise ValueError(f"The liquid candidate universe could not fill 120 slots on {date.date()}")
            filtered[STYLE], pairs = _match_styles(liquid, rf_target, date)
            style_pairs.append(pairs)
        for arm, month in filtered.items():
            liquid_arm = LIQUID[arm]
            paths[liquid_arm][date] = write_month_partition(output / "scores" / liquid_arm, date, month[SCORE_COLUMNS])
            counts[liquid_arm][date] = len(month)
    panels = {}
    for arm in LIQUID.values():
        panels[arm] = MonthlyPanel(paths[arm], counts[arm], SCORE_COLUMNS)
        atomic_json(output / "scores" / arm / "manifest.json", panels[arm].manifest())
    screen = pd.DataFrame(screen_rows)
    screen.to_csv(output / "liquidity_screen_by_formation.csv", index=False)
    pairs = pd.concat(style_pairs, ignore_index=True)
    pairs.to_parquet(output / "style_pairs.parquet", index=False)
    balance = [{"field": label, "mean_rf_percentile": pairs[f"rf_{label}_rank"].mean(),
                "mean_style_percentile": pairs[f"control_{label}_rank"].mean(),
                "mean_absolute_paired_gap": (pairs[f"rf_{label}_rank"] - pairs[f"control_{label}_rank"]).abs().mean(),
                "observed_pairs": pairs[[f"rf_{label}_rank", f"control_{label}_rank"]].notna().all(axis=1).sum(),
                "total_pairs": len(pairs), "retained_rf_names": int(pairs.retained_rf_name.sum())}
               for label in STYLES.values()]
    pd.DataFrame(balance).to_csv(output / "style_balance.csv", index=False)
    return panels, universes, pairs


def _target_outputs(previous, books, universes, pairs, output):
    style_picks = {date: frozenset(rows.control_code) for date, rows in pairs.groupby("formation_date")}
    rows = []
    panel_by_arm = {**previous, **{arm: book["targets"] for arm, book in books.items()}}
    for arm, panel in panel_by_arm.items():
        broad_arm = next((key for key, value in LIQUID.items() if arm == value), arm)
        for date in panel.months:
            target = panel.read(date)
            if target.empty:
                continue
            raw = universes[date]
            matched = target.merge(raw, on=KEYS, validate="one_to_one")
            primary = arm in LIQUID.values()
            if (len(target) != TARGET_COUNT or len(matched) != len(target)
                    or target.index_code.value_counts().max() > INDUSTRY_COUNT_CAP
                    or not np.allclose(target.target_weight, 1 / TARGET_COUNT)
                    or (primary and not matched.liquid_eligible.all())):
                raise AssertionError(f"Invalid target or liquid-universe control at {arm} {date.date()}")
            if arm == LIQUID[STYLE] and set(target.ts_code) != style_picks[date]:
                raise AssertionError("Liquid style match did not survive capped target construction")
            broad_codes = target.ts_code if not primary else previous[broad_arm].read(date, ["ts_code"]).ts_code
            rows.append({"formation_date": date, "arm": arm, "target_count": len(target),
                         "number_of_industries": target.index_code.nunique(),
                         "largest_industry_weight": target.groupby("index_code").target_weight.sum().max(),
                         "median_target_adv_cny": matched.adv_cny.median(),
                         "p10_target_adv_cny": matched.adv_cny.quantile(.10),
                         "fraction_targets_in_liquid_half": matched.liquid_eligible.mean(),
                         "fraction_same_targets_as_broad_arm": target.ts_code.isin(broad_codes).mean(),
                         "median_target_market_cap_cny": np.exp(matched.F24.median()),
                         "mean_target_momentum_63": matched.F27.mean(),
                         "mean_target_volatility_63": matched.F31.mean()})
    exposure = pd.DataFrame(rows)
    exposure.to_csv(output / "target_exposure_by_formation.csv", index=False)
    summary = exposure.drop(columns="formation_date").groupby("arm", as_index=False).mean()
    summary.to_csv(output / "target_exposure_summary.csv", index=False)
    return panel_by_arm, summary


def _gross(workspace, source, output, targets, panels, universes, pairs, cutoff):
    labels = _panel(workspace, source / "models" / "labels_and_outcomes_manifest.json")
    records, rank_rows, paired_rows = [], [], []
    for date, count in panels[LIQUID[RF]].row_counts.items():
        if not count:
            continue
        outcome = labels.read(date, [*KEYS, "forward_return", "label_available_at", "target_exit_at", "return_status"])
        if not outcome.target_exit_at.le(cutoff).all():
            continue
        day_targets = {arm: panel.read(date, KEYS) for arm, panel in targets.items()}
        day_scores = {arm: panel.read(date, SCORE_COLUMNS) for arm, panel in panels.items() if arm != LIQUID[STYLE]}
        universe = universes[date]
        liquid_codes = universe.loc[universe.liquid_eligible, "ts_code"]
        resolved = outcome.forward_return.notna() & outcome.label_available_at.le(cutoff)
        day_pairs = pairs.loc[pairs.formation_date.eq(date)]
        for sample, usable in (("resolved", resolved), ("exact_open", resolved & outcome.return_status.eq(EXACT))):
            names = outcome.loc[usable, [*KEYS, "forward_return"]]
            liquid_names = names.loc[names.ts_code.isin(liquid_codes)]
            liquid_mean = liquid_names.forward_return.mean()
            broad_mean = names.forward_return.mean()
            for arm, table in day_targets.items():
                actual = table.merge(names, on=KEYS, validate="one_to_one")
                gross = actual.forward_return.mean()
                records.append({"formation_date": date, "sample": sample, "arm": arm,
                                "target_count": len(table), "outcome_coverage": len(actual) / len(table),
                                "gross_target_return": gross, "liquid_universe_return": liquid_mean,
                                "broad_universe_return": broad_mean,
                                "gross_minus_own_universe": gross - (liquid_mean if arm in LIQUID.values() else broad_mean)})
            for arm, month_scores in day_scores.items():
                joined = liquid_names.merge(month_scores, on=KEYS, validate="one_to_one")
                if len(joined) != len(liquid_names):
                    raise AssertionError("A liquid ranked arm omitted resolved names")
                rank_rows.append({"formation_date": date, "sample": sample, "arm": arm, "stock_months": len(joined),
                                  "rank_ic": spearmanr(joined.score, joined.forward_return).statistic})
            returns = liquid_names.set_index("ts_code").forward_return
            pair_delta = day_pairs.rf_code.map(returns) - day_pairs.control_code.map(returns)
            paired_rows.append({"formation_date": date, "sample": sample, "pairs": len(pair_delta),
                                "covered_pairs": pair_delta.notna().sum(), "mean_paired_gap": pair_delta.mean()})
    monthly = pd.DataFrame(records)
    ranked = pd.DataFrame(rank_rows)
    style = pd.DataFrame(paired_rows)
    monthly.to_csv(output / "gross_by_formation.csv", index=False)
    ranked.to_csv(output / "forecast_by_formation.csv", index=False)
    style.to_csv(output / "style_pair_returns_by_formation.csv", index=False)
    summary = monthly.drop(columns="formation_date").groupby(["sample", "arm"], as_index=False).mean()
    summary["months"] = monthly.groupby(["sample", "arm"]).size().to_numpy()
    summary.to_csv(output / "gross_summary.csv", index=False)
    ranked.groupby(["sample", "arm"], as_index=False).agg(
        months=("formation_date", "size"), stock_months=("stock_months", "sum"), mean_rank_ic=("rank_ic", "mean"),
    ).to_csv(output / "forecast_summary.csv", index=False)
    return monthly, style, summary


def _replay_worker(arm, book, output, cfg, market_cfg):
    destination = output / "replays" / arm
    destination.mkdir(parents=True, exist_ok=True)
    market, _ = load_inputs(cfg, market_cfg, destination)
    funded = run_portfolios({arm: book}, market, cfg, destination)
    return funded[arm]["daily"]


def _funded(source, prior, output, books, market, cfg, market_cfg, jobs):
    if jobs == 1:
        replays = run_portfolios(books, market, cfg, output)
        liquid = {arm: details["daily"] for arm, details in replays.items()}
    else:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
            queued = {arm: pool.submit(_replay_worker, arm, book, output, cfg, market_cfg)
                      for arm, book in books.items()}
            liquid = {arm: future.result() for arm, future in queued.items()}
    roots = {RF: source, RF2: source, RIDGE: prior, STYLE: prior}
    daily_by_arm = {**{arm: pd.read_parquet(root / "portfolios" / arm / "daily.parquet")
                       for arm, root in roots.items()}, **liquid}
    baseline = daily_by_arm[RF]
    rows, monthly, daily_tables = [], [], []
    for arm, daily in daily_by_arm.items():
        if (not daily.trade_date.equals(baseline.trade_date) or not daily.rf_available.equals(baseline.rf_available)
                or daily.loc[~daily.rf_available, ["attempted_buys", "filled_buys"]].ne(0).any().any()):
            raise ValueError(f"{arm} differs from the baseline calendar or buy schedule")
        net = daily.net_return
        stats = performance_stats(net)
        turnover = daily.turnover_one_way.mean() * 252
        gross = performance_stats(daily.gross_addback_return)
        if not np.allclose(net + daily.cost_return, daily.gross_addback_return, rtol=1e-10, atol=1e-12):
            raise AssertionError(f"{arm} same-fill gross and modeled costs did not reconcile")
        rows.append({"arm": arm, "sessions": len(daily), "first_trade_date": daily.trade_date.iloc[0],
                     "last_trade_date": daily.trade_date.iloc[-1],
                     **{f"net_{key}": stats[key] for key in ("cagr", "volatility", "sharpe", "max_drawdown", "total_return")},
                     "same_fill_gross_cagr": gross["cagr"], "annual_one_way_turnover": turnover,
                     "annual_arithmetic_modeled_cost_return": daily.cost_return.mean() * 252,
                     "mean_cash_weight": daily.cash_weight.mean(), "mean_names_held": daily.stock_count.mean(),
                     "mean_close_equity_weight": daily.achieved_equity_weight_at_close.mean(),
                     "mean_stale_exposure_weight": daily.stale_exposure_weight.mean(),
                     "maximum_realized_participation": daily.max_participation.max(),
                     "attempted_buys": daily.attempted_buys.sum(), "unfilled_buy_count": daily.unfilled_buy_count.sum(),
                     "attempted_sells": daily.attempted_sells.sum(), "unfilled_sell_count": daily.unfilled_sell_count.sum()})
        month = daily.trade_date.dt.to_period("M")
        monthly.append(((1 + net).groupby(month).prod() - 1).rename(arm))
        daily_tables.append(daily.assign(arm=arm)[[
            "trade_date", "arm", "net_return", "nav", "cash_weight", "stock_count", "turnover_one_way",
            "cost_return", "rf_available", "max_participation", "stale_exposure_weight",
        ]])
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "funded_summary.csv", index=False)
    aligned = pd.concat(monthly, axis=1).rename_axis("month").reset_index()
    aligned["complete_month"] = aligned.month.lt(aligned.month.max())
    aligned.to_csv(output / "funded_matched_monthly.csv", index=False)
    pd.concat(daily_tables, ignore_index=True).to_parquet(output / "funded_daily.parquet", index=False)
    return aligned.loc[aligned.complete_month].set_index("month"), summary


def _paired(output, gross, style, funded):
    contrasts = [(LIQUID[RF], LIQUID[arm]) for arm in (RF2, RIDGE, STYLE)]
    contrasts.extend((liquid, broad) for broad, liquid in LIQUID.items())
    panels = {f"gross_{sample}": frame.pivot(index="formation_date", columns="arm", values="gross_target_return")
              for sample, frame in gross.groupby("sample", sort=True)}
    for sample, frame in style.groupby("sample", sort=True):
        panels[f"gross_matched_pair_{sample}"] = frame.set_index("formation_date")[["mean_paired_gap"]]
    if funded is not None:
        panels["net_funded"] = funded
    rows = []
    for sample, panel in panels.items():
        pairs = [(LIQUID[RF], LIQUID[STYLE])] if "matched_pair" in sample else contrasts
        index = pd.PeriodIndex(panel.index, freq="M")
        calendar = pd.period_range(index.min(), index.max(), freq="M")
        rng = np.random.default_rng(42)
        starts = rng.integers(len(calendar), size=(4000, (len(calendar) + 5) // 6))
        indices = ((starts[:, :, None] + np.arange(6)) % len(calendar)).reshape(4000, -1)[:, :len(calendar)]
        for arm, control in pairs:
            delta = panel.mean_paired_gap if "matched_pair" in sample else panel[arm] - panel[control]
            grid = pd.Series(delta.to_numpy(), index=index).reindex(calendar)
            sims = grid.to_numpy()[indices]
            n = np.isfinite(sims).sum(axis=1)
            draws = np.divide(np.nansum(sims, axis=1), n, out=np.full(len(n), np.nan), where=n > 0)
            low, high = np.nanquantile(draws, [.025, .975])
            observed = grid.dropna()
            rows.append({"sample": sample, "arm": arm, "comparator": control,
                         "calendar_months": len(calendar), "paired_months": len(observed),
                         "mean_monthly_arm_minus_comparator": observed.mean(), "wins_fraction": observed.gt(0).mean(),
                         "unadjusted_ci95_lower": low, "unadjusted_ci95_upper": high})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "paired_comparisons.csv", index=False)
    return frame


def run_liquid_selection(workspace, output_dir=None, *, ridge_manifest=RIDGE_MANIFEST, replay=True, jobs=1):
    """Use identical top-half ADV eligibility for each frozen forecast and style control."""
    workspace = Path(workspace).resolve()
    source, output = _paths(workspace, output_dir or OUTPUT_DIR)
    prior = workspace / STOCK_OUTPUT
    if output.is_relative_to(prior.resolve()):
        raise ValueError("Use a separate output directory from the original stock-selection study")
    ridge_path = workspace / archived_path(workspace, ridge_manifest)
    archived_cfg = read_archived_json(workspace, source / "config.json")
    if archived_cfg["v5"]["target_holdings"] != TARGET_COUNT or archived_cfg["v5"]["industry_weight_cap"] != .15:
        raise ValueError("The study requires the original V5 120-stock, 15% industry setup")
    prior_targets = _prior_books(workspace, source, prior)
    scores = _load_scores(workspace, source, ridge_path)
    panels, universes, pairs = _screen(source, scores, prior_targets, output)
    all_books, market, cfg, market_cfg = _prepare_books(workspace, source, output, {RF: scores[RF], **panels})
    _verify_targets(all_books[RF]["targets"], prior_targets[RF])
    books = {arm: all_books[arm] for arm in panels}
    targets, exposure = _target_outputs(prior_targets, books, universes, pairs, output)
    cutoff = pd.read_parquet(source / "portfolios" / RF / "daily.parquet", columns=["trade_date"]).trade_date.max()
    gross, style, summary = _gross(workspace, source, output, targets, panels, universes, pairs,
                                   cutoff + pd.Timedelta(hours=16))
    result = {"gross": summary, "exposure": exposure}
    funded = None
    if replay:
        funded, result["funded"] = _funded(source, prior, output, books, market, cfg, market_cfg, jobs)
    result["paired"] = _paired(output, gross, style, funded)
    atomic_json(output / "run_manifest.json", {
        "source_run": source, "prior_baseline_study": prior, "ridge_score_manifest": ridge_path,
        "source_config_sha256": file_digest(source / "config.json"), "ridge_manifest_sha256": file_digest(ridge_path),
        "rule": "Each formation, sort all original eligible stocks by formation-known 20-session ADV descending and "
                "ticker ascending; keep the larger half when odd. Apply to fixed model scores before picking targets.",
        "style_rule": "Within each industry, match the liquid screened RF target to the nearest distinct available "
                      "liquid candidates on formation size, ADV, momentum and volatility percentiles, preserving slots.",
        "target_count": TARGET_COUNT, "industry_count_cap": INDUSTRY_COUNT_CAP,
        "outage_rule": "All arms share archived unavailable forecasts and sell-only authorization in those months.",
        "comparison_clock": "Gross outcomes mature by 2026-09-17 close. Funded uses every archived V5 session. "
                            "Matched net inference uses complete calendar months only.",
        "inference": "Exploratory 95% unadjusted six-calendar-month circular block intervals (4,000 draws), "
                     "retaining absent forecast months in the resampling grid.",
        "capacity_scope": "Formation ADV restriction at original CNY 10m starting capital and modeled 1% ADV limit. "
                          "Evidence is conditional on the archival adjusted-price and friction assumptions.",
        "funded_replayed": replay, "funded_worker_count": jobs if replay else 0,
    })
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ridge-manifest", type=Path, default=RIDGE_MANIFEST)
    parser.add_argument("--gross-only", action="store_true")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=1)
    args = parser.parse_args()
    for name, frame in run_liquid_selection(
            args.workspace, args.output, ridge_manifest=args.ridge_manifest, replay=not args.gross_only, jobs=args.jobs).items():
        print(f"\n{name}\n{frame.to_string(index=False)}")
