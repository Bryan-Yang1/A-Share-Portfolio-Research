"""Reuse frozen V2 RF scores and replay matched fixed-count portfolios."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import shutil
import uuid

import numpy as np
import pandas as pd
import polars as pl

from data_preparation.archive_sources import verify_source
from portfolio_execution.equity_simulator.alpha import qualify_reuse
from portfolio_execution.equity_simulator.config import validate_config
from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest, get_cache_context, initialize_cache
from portfolio_execution.equity_simulator.core.ledgers import ParquetLedger
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel, write_month_partition
from portfolio_execution.equity_simulator.core.portfolio import (
    _calendar_and_codes, _load_cost_schedule, _materialize_ledger, _terminal_events,
)
from portfolio_execution.equity_simulator.core.runtime import configure_runtime
from portfolio_execution.equity_simulator.execution import _execution_settings, _exposure_decisions, _simulate_one
from portfolio_execution.equity_simulator.reference import TARGET_COLUMNS, _target_frame, build_reference_book
from portfolio_execution.grouped_books.grouping import load_scoreable_pool
from portfolio_execution.grouped_books.pipeline import (
    _execution_arrays, _file_stamp, _source_snapshot, _verify_baseline,
    default_config as _v211_config,
    load_inputs as _load_frozen_v2_inputs,
)

STOCK_COUNTS = (10, 20, 30, 50, 100)
PORTFOLIOS = ("RF_BASE", *(f"TOP_{count}" for count in STOCK_COUNTS))
BASELINE_LEDGER_TYPES = ("holdings", "stock_pnl", "trades", "events", "sector_pnl")
DAILY_DATE_COLUMNS = ("trade_date", "date", "formation_date", "signal_date", "risk_forecast_signal_date")
EXECUTION_AUDITS = ("month_end_industry_weights", "monthly_execution_events", "monthly_order_data_coverage")


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _resolve(workspace, value):
    return (Path(workspace) / Path(value).expanduser()).resolve()


def _normalize_daily_dates(daily):
    """Use the same nullable timestamp columns for CSV and engine results."""
    return daily.assign(**{column: pd.to_datetime(daily[column]) for column in DAILY_DATE_COLUMNS})


def default_config(workspace, source_run=None):
    cfg = _v211_config(workspace, source_run)
    source = cfg.pop("v211")["source_run"]
    cfg["paths"].update(output="RF-RF_v2_drawdown_output", cache="RF-RF_v2_drawdown_cache")
    cfg["drawdown"] = {
        "source_run": source,
        "benchmark": "000300.SH",
        "replay_baseline": False,
        "baseline_parity_run": "RF-RF_v2_11_output/run_20261113T073202Z_8cb279",
    }
    return cfg


def _baseline_ledgers(source):
    ledgers = {}
    for name in BASELINE_LEDGER_TYPES:
        manifest = _json(source / "portfolios" / f"{name}_manifest.json")
        # The V2 manifests cover every arm. Filter at file selection to leave
        # unrelated holdings and trades off disk scans.
        paths = tuple(str(Path(path).resolve()) for path in manifest["paths"]
                      if "portfolio=RF_BASE" in Path(path).parts)
        if not paths:
            raise ValueError(f"The original RF_BASE is missing its {name} ledger")
        scan = pl.scan_parquet(paths, hive_partitioning=False)
        rows = int(scan.select(pl.len()).collect().item())
        ledgers[name] = ParquetLedger(paths, rows)
    return ledgers


def _find_prior_baseline(cfg, alpha_identity):
    requested = cfg["drawdown"].get("baseline_parity_run")
    if cfg["drawdown"]["replay_baseline"] or not requested:
        return None
    root = _resolve(cfg["paths"]["workspace"], requested)
    output = root / "portfolios" / "RF_BASE" / "daily.csv"
    needed = (output, root / "config.json", root / "run_status.json", root / "baseline_parity.json")
    if not all(path.is_file() for path in needed):
        return None
    previous = _json(root / "config.json")
    if (_json(root / "run_status.json").get("status") == "complete"
            and _json(root / "baseline_parity.json").get("pass") is True
            and previous.get("v211", {}).get("source_run") == cfg["drawdown"]["source_run"]
            and previous.get("v211_alpha_identity", {}).get("source_identity")
            == alpha_identity["source_identity"]
            and all(previous.get(key) == cfg[key] for key in ("portfolio", "execution", "costs", "run"))):
        return output
    return None


def initialize_run(config):
    """Qualify inputs, then make a fresh output folder with its own cache."""
    cfg = validate_config(config)
    cfg.pop("_cache", None)
    paths = cfg["paths"]
    selection = cfg["drawdown"]
    if not isinstance(selection["replay_baseline"], bool):
        raise ValueError("drawdown.replay_baseline must be True or False")
    source = _resolve(paths["workspace"], selection["source_run"])
    selection["source_run"] = str(source)
    if _json(source / "run_status.json").get("status") != "complete":
        raise ValueError("The diagnosis requires a completed original V2 source run")
    original = _json(source / "config.json")
    immutable_sections = ("run", "alpha", "portfolio", "risk", "execution", "costs", "evidence")
    changed = [section for section in immutable_sections if cfg[section] != original[section]]
    if cfg["alpha"]["mode"] != "reuse" or changed:
        raise ValueError(f"The diagnostic requires saved V2 alpha and execution settings: {changed}")
    package = Path(__file__).resolve().parent
    workspace = Path(paths["workspace"])
    for record in _json(source / "source_hashes.json"):
        verify_source(workspace, Path("rf_rf_v2") / record["path"], record["sha256"])
    resources = configure_runtime(cfg)
    alpha_identity = qualify_reuse(cfg)
    old_identity = original["alpha_source_identity"]
    for key in ("source_identity", "source_run", "artifacts", "consumed_artifacts", "inventory_sha256"):
        if alpha_identity[key] != old_identity[key]:
            raise ValueError(f"Frozen alpha differs from original V2 at {key}")
    saved_ledgers = _baseline_ledgers(source)
    previous = _find_prior_baseline(cfg, alpha_identity)
    source_paths = {Path(row["path"]) for row in _source_snapshot(source, alpha_identity)}
    for name, ledger in saved_ledgers.items():
        source_paths.add(source / "portfolios" / f"{name}_manifest.json")
        source_paths.update(map(Path, ledger.paths))
    source_paths.update(source / name for name in (
        "portfolio_accounting_metadata.json", "data_readiness_gates.csv",
    ))
    if previous is not None:
        source_paths.add(previous)
    cfg["drawdown_source_artifacts"] = [_file_stamp(path) for path in sorted(source_paths)]
    cfg["drawdown_prior_baseline_replay"] = str(previous) if previous is not None else None
    implementation = {path.name: file_digest(path) for path in sorted(package.glob("*.py"))}
    grouped_books = workspace / "portfolio_execution/grouped_books"
    implementation["v2_11_pipeline.py"] = file_digest(grouped_books / "pipeline.py")
    implementation["v2_11_grouping.py"] = file_digest(grouped_books / "grouping.py")
    cfg["drawdown_implementation"] = implementation

    output, cache = (_resolve(paths["workspace"], paths[name]) for name in ("output", "cache"))
    protected = (source, Path(alpha_identity["source_run"]), Path(alpha_identity["source_cache"]),
                 _resolve(paths["workspace"], original["paths"]["output"]),
                 _resolve(paths["workspace"], original["paths"]["cache"]))
    if output == cache or any(path.is_relative_to(old) for path in (output, cache) for old in protected):
        raise ValueError("Use dedicated drawdown output and cache folders outside the frozen inputs")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output / f"run_{stamp}_{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(run_dir / "config.json", cfg)
    atomic_json(run_dir / "run_status.json", {"status": "initialized", "created_at_utc": stamp, "stages": []})
    atomic_json(run_dir / "environment.json", {"resources": resources})
    snapshot = run_dir / "code_snapshot" / package.name
    snapshot.mkdir(parents=True)
    for path in package.glob("*.py"):
        shutil.copy2(path, snapshot / path.name)
    notebook = Path(paths["workspace"]) / "RF-RF_v2_drawdown_diagnostic.ipynb"
    if notebook.is_file():
        shutil.copy2(notebook, run_dir / notebook.name)
    return cfg, run_dir


def assert_sources_unchanged(cfg):
    for record in cfg["drawdown_source_artifacts"]:
        if _file_stamp(record["path"]) != record:
            raise RuntimeError(f"A frozen V2 input changed: {record['path']}")


def load_inputs(cfg, run_dir):
    """Load the baseline ledger handles, score panel, and read-only market maps."""
    assert_sources_unchanged(cfg)
    source = Path(cfg["drawdown"]["source_run"])
    compatible = {
        **cfg, "v211": {"source_run": str(source)},
        "v211_source_artifacts": cfg["drawdown_source_artifacts"],
    }
    inputs = _load_frozen_v2_inputs(compatible, Path(run_dir))
    inputs["saved_daily"] = _normalize_daily_dates(inputs["saved_daily"])
    inputs["source_run"] = source
    inputs["baseline_ledgers"] = _baseline_ledgers(source)
    accounting = _json(source / "portfolio_accounting_metadata.json")
    gates = inputs["data"]["readiness"].set_index("gate")["verified"]
    inputs["baseline_accounting"] = accounting
    audit = inputs["alpha"]["refit_audit"].drop(columns="success", errors="ignore")
    schedule = inputs["baseline"]["schedule"]
    audit = schedule.merge(audit, on="formation_date", how="left", validate="one_to_one")
    audit.to_csv(Path(run_dir) / "rf_formation_and_refit_audit.csv", index=False)
    atomic_json(Path(run_dir) / "execution_qualification.json", {
        "model_retrained": False,
        "valuation": accounting["accounting_convention"],
        "missing_execution_state": accounting["missing_status_policy"],
        "financial_release_vintages_verified": bool(gates.get("financial_release_vintages", False)),
        "membership_announcement_dates_verified": bool(gates.get("membership_knowledge_dates", False)),
        "price_limit_source_verified": bool(gates.get("daily_price_limits", False)),
        "suspension_source_verified": bool(gates.get("daily_suspensions", False)),
        "market_calendar_verified": bool(gates.get("official_exchange_calendar", False)),
        "terminal_outcomes_verified": bool(gates.get("corporate_actions_terminal_outcomes", False)),
        "dated_cost_schedule_present": accounting["dated_cost_schedule_present"],
        "portfolio_setup": "Long-only; fixed-N fully invested targets on successful formations.",
        "cash": "Realized cash reflects costs, unfilled orders, and the original failed-refit policy.",
        "failed_refit_rule": accounting["failed_refit_buy_gate"],
        "baseline_targets": "Original V2 equal-industry budgets; small industry budgets can stay in cash.",
    })
    return inputs


def _build_targets(inputs, cfg, directory):
    directory.mkdir(parents=True, exist_ok=True)
    baseline = inputs["baseline"]
    schedules = {arm: baseline["schedule"].copy() for arm in PORTFOLIOS[1:]}
    paths = {arm: {} for arm in PORTFOLIOS[1:]}
    counts = {arm: {} for arm in PORTFOLIOS[1:]}
    alpha = inputs["alpha"]
    forecasts = alpha["predictions"].groupby("formation_date", sort=False)
    source_rows = baseline["schedule"].sort_values("formation_date")
    audits, industry_details = [], []
    for row in source_rows.itertuples(index=False):
        formation = row.formation_date
        original = baseline["targets"].read(formation)
        if row.success:
            pool = load_scoreable_pool(
                formation, alpha["panel"], forecasts.get_group(formation), inputs["raw_panel"],
                require_all_scores=cfg["models"]["fit_all_features_control"],
            )
            if len(pool) != row.common_scoreable_stocks:
                raise ValueError(f"Saved V2 eligibility count disagrees at {formation.date()}")
            saved_scores = pool.set_index("ts_code").loc[original["ts_code"], "score"]
            if not np.array_equal(saved_scores.to_numpy(float), original["score"].to_numpy(float)):
                raise ValueError(f"Frozen scores disagree with original targets at {formation.date()}")
            if len(pool) < max(STOCK_COUNTS):
                raise ValueError(f"Only {len(pool)} eligible RF scores at {formation.date()}; 100 required")
            ranked = pool.sort_values(["score", "ts_code"], ascending=[False, True], kind="stable")
        else:
            if not original.empty:
                raise ValueError(f"Failed V2 refit has stock targets at {formation.date()}")
            ranked = None
        for arm in PORTFOLIOS:
            if arm == "RF_BASE":
                requested = np.nan
                targets = original
            else:
                requested = int(arm.removeprefix("TOP_"))
                targets = _target_frame()
                if ranked is not None:
                    targets = (ranked.head(requested)
                               .assign(portfolio="RF_BASE", execution_date=row.execution_date,
                                       target_weight=1 / requested, score_source="score")
                               .loc[:, list(TARGET_COLUMNS)])
                paths[arm][formation] = write_month_partition(directory / arm, formation, targets)
                counts[arm][formation] = len(targets)
                at_date = schedules[arm]["formation_date"].eq(formation)
                schedules[arm].loc[at_date, "target_stocks"] = len(targets)
                schedules[arm].loc[at_date, "target_weight_sum"] = 1.0 if row.success else np.nan
                schedules[arm].loc[at_date, "target_cash_weight"] = 0.0 if row.success else np.nan
                schedules[arm].loc[at_date, "selected_industries"] = "|".join(sorted(targets["index_code"].unique()))
                schedules[arm].loc[at_date, "cash_industry_slots"] = 0
            by_industry = targets.groupby("index_code")["target_weight"].sum()
            equity = float(by_industry.sum())
            audit = {
                "portfolio": arm, "formation_date": formation, "execution_date": row.execution_date,
                "success": row.success, "reason": row.reason, "eligible_scores": row.common_scoreable_stocks,
                "requested_count": requested, "target_count": len(targets), "target_industries": len(by_industry),
                "target_cash_weight": max(0.0, 1 - equity) if row.success else np.nan,
                "largest_stock_weight": targets["target_weight"].max(),
                "target_industry_hhi": float(((by_industry / equity) ** 2).sum()) if equity else np.nan,
                "count_shared_with_rf_base": int(targets["ts_code"].isin(original["ts_code"]).sum()),
            }
            audits.append(audit)
            industry_details.extend({"portfolio": arm, "formation_date": formation, "index_code": index_code,
                                     "target_weight": weight} for index_code, weight in by_industry.items())
    for arm, schedule in schedules.items():
        path = directory / arm
        panel = MonthlyPanel(paths[arm], counts[arm], columns=TARGET_COLUMNS)
        atomic_json(path / "manifest.json", panel.manifest())
        schedule.to_csv(path / "formation_schedule.csv", index=False)
    pd.DataFrame(audits).to_csv(directory / "target_audit.csv", index=False)
    pd.DataFrame(industry_details).to_csv(directory / "target_industry_weights.csv", index=False)
    return {
        "RF_BASE": baseline,
        **{arm: {"targets": MonthlyPanel(paths[arm], counts[arm], columns=TARGET_COLUMNS),
                 "schedule": schedules[arm]} for arm in schedules},
    }


def _replay_arm(arm, cfg, root, inputs, targets, arrays, fees, terminals):
    print(f"{arm} | Running the original monthly V2 funded engine", flush=True)
    arm_cfg = deepcopy(cfg)
    arm_cfg.pop("_cache", None)
    arm_cfg["drawdown_execution_arm"] = arm
    arm_cfg["drawdown_execution_schedule_sha256"] = sha256(
        targets["schedule"].to_csv(index=False).encode()
    ).hexdigest()
    arm_cfg["drawdown_execution_target_sha256"] = {
        str(date.date()): file_digest(path) for date, path in targets["targets"].paths.items()
    }
    arm_cfg["risk"]["static_exposures"] = {}
    # The original baseline details already exist. The optional parity replay
    # only needs aggregate accounting, whereas each new arm needs holdings.
    arm_cfg["portfolio"]["detail_portfolios"] = [] if arm == "RF_BASE" else ["RF_BASE"]
    cache_info = initialize_cache(arm_cfg)
    data = inputs["data"]
    reference = build_reference_book(data, targets, arm_cfg, root)
    neutral = reference["daily"][["signal_date", "execution_date"]].assign(
        cap_vol=1.0, cap_downside=1.0, cap_both=1.0, forecast_ready=False,
        volatility_forecast_annual=np.nan, downside_var_loss=np.nan,
    )
    calendar, _ = _calendar_and_codes(data)
    decisions = _exposure_decisions(reference, {"daily": neutral}, arm_cfg, calendar)
    decisions = decisions.loc[decisions["portfolio"].eq("RF_BASE")]
    cache = get_cache_context(arm_cfg, "execution_drawdown")
    result = _simulate_one(
        "RF_BASE", data, reference, decisions, arm_cfg, _execution_settings(arm_cfg),
        arrays, fees, terminals, cache,
    )
    daily = result.pop("daily").sort_values("trade_date").reset_index(drop=True)
    if not daily["trade_date"].equals(inputs["saved_daily"]["trade_date"]):
        raise AssertionError(f"{arm} does not match original RF_BASE trading sessions")
    ledgers = {
        name: _materialize_ledger(ledger, cache.path("ledgers"), root / "ledgers" / cache.identity)
        for name, ledger in result.items()
    }
    for name, ledger in ledgers.items():
        atomic_json(root / f"{name}_manifest.json", ledger.manifest())
    atomic_json(root / "cache_reference.json", cache_info)
    daily["portfolio"] = arm
    return daily, ledgers


def _month_end_industry_weights(arm, daily, holdings):
    month_end = daily.groupby(daily["trade_date"].dt.to_period("M"))["trade_date"].max()
    frame = (holdings.scan()
             .select("trade_date", "index_code", "weight")
             .filter(pl.col("trade_date").dt.date().is_in(month_end.dt.date.tolist()))
             .group_by("trade_date", "index_code")
             .agg(pl.col("weight").sum(), pl.len().alias("stock_count"))
             .sort("trade_date", "index_code")
             .collect()
             .to_pandas())
    frame.insert(0, "portfolio", arm)
    return frame


def _execution_events(arm, ledgers):
    if ledgers["events"].empty:
        return pd.DataFrame()
    frame = (ledgers["events"].scan()
             .with_columns(pl.col("trade_date").dt.strftime("%Y-%m").alias("month"))
             .group_by("month", "side", "event_type", "reason")
             .agg(pl.len().alias("event_count"), pl.col("requested_notional_cny").sum(),
                  pl.col("filled_notional_cny").sum())
             .sort("month", "side", "event_type", "reason")
             .collect()
             .to_pandas())
    frame.insert(0, "portfolio", arm)
    return frame


def _limit_coverage(arm, ledgers, data, arrays):
    """Count order-days with an observed opening quote and price-limit boundary."""
    calendar, codes = _calendar_and_codes(data)
    columns = ["trade_date", "ts_code", "side"]
    trade_paths = ledgers["trades"].paths
    event_paths = ledgers["events"].paths
    trade_files = {Path(path).stem: path for path in trade_paths}
    event_files = {Path(path).stem: path for path in event_paths}
    records = []
    for month in sorted(trade_files.keys() | event_files.keys()):
        segments = []
        if month in trade_files:
            segments.append(pd.read_parquet(trade_files[month], columns=columns))
        if month in event_files:
            events = pd.read_parquet(event_files[month], columns=[*columns, "event_type"])
            segments.append(events.loc[events["event_type"].isin({"unfilled_order", "partially_filled_order"}),
                                       columns])
        attempts = pd.concat(segments, ignore_index=True).drop_duplicates()
        for side, rows in attempts.groupby("side"):
            if side not in {"buy", "sell"}:
                continue
            day = calendar.get_indexer(rows["trade_date"])
            stock = codes.get_indexer(rows["ts_code"])
            if (day < 0).any() or (stock < 0).any():
                raise ValueError(f"Unrecognized stock or calendar session in the {arm} ledger")
            prices = arrays["open"][day, stock]
            limit = arrays["upper" if side == "buy" else "lower"][day, stock]
            observed = np.isfinite(prices) & (prices > 0)
            bounds = np.isfinite(limit) & (limit > 0)
            halted = arrays["suspended"][day, stock].astype(bool)
            records.append({
                "portfolio": arm, "month": month, "side": side, "unique_stock_order_days": len(rows),
                "observed_open_count": int(observed.sum()), "missing_open_count": int((~observed).sum()),
                "known_limit_boundary_count": int(bounds.sum()),
                "explicit_suspension_flag_count": int(halted.sum()),
            })
    return pd.DataFrame(records)


def _export_daily_results(output, folder):
    daily = pd.concat((_normalize_daily_dates(frame) for frame in output.values()), ignore_index=True)
    daily.to_parquet(folder / "daily.parquet", index=False)
    daily = daily.assign(month=daily["trade_date"].dt.to_period("M").astype(str))
    cash = (daily.groupby(["portfolio", "month"], sort=False)
            .agg(mean_cash_weight=("cash_weight", "mean"),
                 max_cash_weight=("cash_weight", "max"),
                 month_end_cash_weight=("cash_weight", "last"),
                 mean_baseline_planned_cash_weight=("baseline_planned_cash_weight", "mean"),
                 month_end_stock_count=("stock_count", "last"),
                 days_rf_available=("rf_available", "sum"),
                 sessions=("trade_date", "size"))
            .reset_index())
    cash.to_csv(folder / "monthly_cash_and_breadth.csv", index=False)


def recover_fixed_n_exports(inputs, cfg, run_dir):
    """Finish the combined export after all individual portfolios were saved."""
    assert_sources_unchanged(cfg)
    folder = Path(run_dir) / "portfolios"
    if not _json(folder.parent / "baseline_parity.json").get("pass"):
        raise ValueError("Recovery requires a verified baseline replay")
    for name in EXECUTION_AUDITS:
        if not (folder / f"{name}.csv").is_file():
            raise FileNotFoundError(f"Execution audit is missing: {name}.csv")
    saved = _normalize_daily_dates(inputs["saved_daily"])
    output = {}
    for arm in PORTFOLIOS:
        daily = _normalize_daily_dates(pd.read_csv(folder / arm / "daily.csv", float_precision="round_trip"))
        if (not daily["trade_date"].equals(saved["trade_date"])
                or not daily["portfolio"].eq(arm).all()
                or not np.isfinite(daily[["nav", "net_return"]]).all().all()):
            raise ValueError(f"Incomplete or inconsistent saved results for {arm}")
        output[arm] = daily
    pd.testing.assert_frame_equal(output["RF_BASE"], saved, check_dtype=False, rtol=1e-13, atol=1e-13)
    _export_daily_results(output, folder)
    return output


def run_fixed_n(inputs, cfg, run_dir):
    """Run the funded arms, or finish exporting their saved results on a retry."""
    run_dir = Path(run_dir)
    folder = run_dir / "portfolios"
    saved_results = [run_dir / "baseline_parity.json",
                     *(folder / arm / "daily.csv" for arm in PORTFOLIOS),
                     *(folder / f"{name}.csv" for name in EXECUTION_AUDITS)]
    if all(path.is_file() for path in saved_results):
        output = recover_fixed_n_exports(inputs, cfg, run_dir)
        print("Reused saved results for all six portfolios.", flush=True)
        return output

    assert_sources_unchanged(cfg)
    data, saved = inputs["data"], inputs["saved_daily"]
    targets = _build_targets(inputs, cfg, run_dir / "targets")
    arrays = _execution_arrays(data)
    fees, terminals = _load_cost_schedule(cfg), _terminal_events(data, cfg)
    output, industry_weights, execution_events, coverage = {}, [], [], []
    for arm in PORTFOLIOS:
        root = run_dir / "portfolios" / arm
        root.mkdir(parents=True, exist_ok=True)
        if arm == "RF_BASE":
            prior = cfg["drawdown_prior_baseline_replay"]
            if prior:
                replay = pd.read_csv(prior, parse_dates=["trade_date", "date"])
                replay = replay.sort_values("trade_date").reset_index(drop=True)
            else:
                replay, _ = _replay_arm(arm, cfg, root, inputs, targets[arm], arrays, fees, terminals)
            if not replay["trade_date"].equals(saved["trade_date"]):
                raise ValueError("The funded baseline parity replay covers different trading sessions")
            _verify_baseline(saved, replay, run_dir)
            atomic_json(run_dir / "baseline_parity_source.json", {
                "source": prior if prior else "Fresh original V2 funded replay in this diagnostic.",
                "diagnostic_baseline": str(inputs["source_run"] / "portfolios" / "daily.csv"),
            })
            daily = saved.copy()
            ledgers = inputs["baseline_ledgers"]
        else:
            daily, ledgers = _replay_arm(arm, cfg, root, inputs, targets[arm], arrays, fees, terminals)
        daily.to_csv(root / "daily.csv", index=False)
        industry_weights.append(_month_end_industry_weights(arm, daily, ledgers["holdings"]))
        execution_events.append(_execution_events(arm, ledgers))
        coverage.append(_limit_coverage(arm, ledgers, data, arrays))
        output[arm] = daily
    pd.concat(industry_weights, ignore_index=True).to_csv(folder / "month_end_industry_weights.csv", index=False)
    pd.concat(execution_events, ignore_index=True).to_csv(folder / "monthly_execution_events.csv", index=False)
    pd.concat(coverage, ignore_index=True).to_csv(folder / "monthly_order_data_coverage.csv", index=False)
    _export_daily_results(output, folder)
    assert_sources_unchanged(cfg)
    return output
