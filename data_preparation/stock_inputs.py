"""Qualify V5 data, preserve the original RF reference, and construct signal-date inputs."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import uuid

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
import yaml

from portfolio_execution.equity_simulator.alpha import load_market_data
from portfolio_execution.equity_simulator.core.archive_paths import relocate_path
from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest
from portfolio_execution.equity_simulator.core.models import build_labels
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel, write_month_partition
from evaluation.drawdown.attribution import benchmark_daily


FEATURE_IDS = tuple(f"F{index:02d}" for index in range(1, 55))
KEYS = ["formation_date", "ts_code", "index_code"]
MODEL_COLUMNS = [*KEYS, "eligible", "eligibility_reason", *FEATURE_IDS,
                 *(f"{factor}__applicable" for factor in FEATURE_IDS)]
SIGNAL_EXCLUSIONS = [
    "exclude_unknown_listing_date", "exclude_listing_age", "exclude_already_delisted",
    "exclude_insufficient_observed_history", "exclude_missing_same_day_quote",
    "exclude_nonpositive_or_unknown_volume", "exclude_ST", "exclude_unknown_ST_snapshot",
]
LEGACY_COVERAGE = "exclude_insufficient_fixed_library_coverage"


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _register(path, expected=None):
    path = Path(path).resolve()
    before = path.stat()
    checksum = file_digest(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Source changed during verification: {path}")
    if expected is not None and checksum != expected:
        raise ValueError(f"Frozen source checksum differs: {path}")
    return {"path": str(path), "bytes": after.st_size, "mtime_ns": after.st_mtime_ns,
            "sha256": checksum, "matched_saved_checksum": expected is not None}


def open_feature_run(cfg):
    """Open the validated revised feature library with paths relative to its own archive."""
    root = Path(cfg["v5"]["feature_run"])
    if not root.is_dir():
        raise FileNotFoundError(f"Set feature_run to a completed revised feature construction run: {root}")
    copy_manifest = root / "snapshot_copy_manifest.json"
    expected = ({item["file"]: item["archived_sha256"] for item in _read_json(copy_manifest)["files"]}
                if copy_manifest.is_file() else {})
    provenance = []

    def register(path):
        relative = str(path.relative_to(root))
        if expected and relative not in expected:
            raise ValueError(f"Feature artifact missing from the snapshot checksum inventory: {relative}")
        provenance.append(_register(path, expected.get(relative)))
        return path

    status = _read_json(register(root / "run_status.json"))
    spec = _read_json(register(root / "feature_specification.json"))
    if (status.get("status") != "completed_with_source_limits" or
        spec.get("version") != "RF_RF_V5_54_20261115_R1" or
        spec.get("feature_ids") != list(FEATURE_IDS) or spec.get("unavailable_feature_ids") != ["F41"]):
        raise ValueError("V5 requires the validated revised panel with canonical F41 unavailable.")
    validation = pd.read_csv(register(root / "feature_validation_matrix.csv"))
    if validation.empty or validation.status.eq("FAIL").any() or not validation.status.eq("PASS").any():
        raise ValueError("Feature construction did not pass structural validation.")
    dictionary_path = register(root / "feature_dictionary_v5_54.csv")
    if provenance[-1]["sha256"] != spec["feature_dictionary_sha256"]:
        raise ValueError("Feature dictionary differs from the validated specification.")
    register(root / "baseline_40_manifest.json")
    panels = {}
    for kind in ("model", "raw"):
        directory = root / f"feature_panel_{kind}"
        manifest = _read_json(register(directory / "manifest.json"))
        counts = {pd.Timestamp(item["formation_date"]): item["rows"] for item in manifest["partitions"]}
        if not counts or len(counts) != len(manifest["partitions"]) or sum(counts.values()) != manifest["rows"]:
            raise ValueError(f"Invalid archived {kind} panel manifest.")
        partitions = {date: register(directory / f"month={date:%Y-%m}" / "part.parquet") for date in counts}
        panels[kind] = MonthlyPanel(partitions, counts, manifest["columns"])
    model, raw = panels["model"], panels["raw"]
    if (model.columns.tolist() != MODEL_COLUMNS or model.row_counts != raw.row_counts or
            len(model) != status["rows"] or len(model.months) != status["months"]):
        raise ValueError("Model and raw feature partitions disagree with the validated schema or row counts.")
    val = validation.loc[validation.test.eq("FROZEN_F01_F40_MODEL_EXACT_PARITY"), ["formation_date", "status"]]
    if len(val) != len(model.months) or not val.status.eq("PASS").all() or set(pd.to_datetime(val.formation_date)) != set(model.months):
        raise ValueError("The feature run lacks passing F01–F40 model parity at each formation.")
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    return {"model": model, "raw": raw, "specification": spec, "dictionary": dictionary_path,
            "provenance": provenance, "fingerprint": fingerprint}


def archive_original_reference(cfg, market_cfg, run_dir):
    """Freeze original archived C11 evidence without refitting the historical model."""
    reference = Path(cfg["v5"]["v4_reference_run"])
    workspace = Path(market_cfg["paths"]["workspace"])
    archive_workspace = market_cfg.get("_archive_workspace", workspace)
    baseline = relocate_path(market_cfg["alpha"]["source_run"], workspace, archive_workspace)
    folder = Path(run_dir) / "baseline"
    folder.mkdir(parents=True, exist_ok=True)
    if _read_json(reference / "run_status.json")["status"] != "complete" or _read_json(baseline / "run_status.json")["status"] != "complete":
        raise ValueError("Baseline reproduction needs both completed archived runs.")
    v4_manifest = reference / "source_manifest.json"
    frozen = {
        relocate_path(item["path"], workspace, archive_workspace).resolve(): item["sha256"]
        for item in _read_json(v4_manifest)["sources"].values()
    }
    inputs = [_register(v4_manifest)]

    def register(path, require_saved_checksum=False):
        expected = frozen.get(path.resolve())
        if require_saved_checksum and expected is None:
            raise ValueError(f"Required V1 artifact is absent from V4's archived inputs: {path}")
        inputs.append(_register(path, expected))
        return path

    raw_scores = register(baseline / "models" / "predictions.parquet", True)
    saved_scores = folder / "baseline_v1_scores.parquet"
    shutil.copyfile(raw_scores, saved_scores)
    if file_digest(saved_scores) != inputs[-1]["sha256"]:
        raise ValueError("Baseline score copy does not match the archived artifact.")
    old_cfg = _read_json(register(baseline / "config.json", True))
    (folder / "baseline_v1_config.yaml").write_text(yaml.safe_dump(old_cfg, sort_keys=False), encoding="utf-8")
    performance = pd.read_csv(register(baseline / "analysis" / "performance_summary.csv"))
    c11 = performance.loc[performance.portfolio.eq("C11")]
    if len(c11) != 1:
        raise ValueError("Original RF–RF C11 performance row is missing or duplicated.")
    atomic_json(folder / "baseline_v1_metrics.json", json.loads(c11.to_json(orient="records"))[0])
    manifest = _read_json(register(baseline / "portfolio_ledger_manifest.json"))
    holding_paths = [register(relocate_path(path, workspace, archive_workspace)) for path in manifest["holdings"]["paths"]
                     if "portfolio=C11" in Path(path).parts]
    if not holding_paths:
        raise ValueError("Original RF–RF C11 holdings are absent.")
    expected_rows = sum(pq.ParquetFile(path).metadata.num_rows for path in holding_paths)
    holdings_file = folder / "baseline_v1_holdings.parquet"
    temporary = holdings_file.with_name(f".{holdings_file.name}-{uuid.uuid4().hex[:8]}")
    try:
        pl.scan_parquet(holding_paths, hive_partitioning=False).sink_parquet(temporary)
        if pq.ParquetFile(temporary).metadata.num_rows != expected_rows:
            raise ValueError("Archived C11 holdings row count changed during export.")
        os.replace(temporary, holdings_file)
    finally:
        temporary.unlink(missing_ok=True)
    for name in ("feature_admission.parquet", "feature_importance.parquet", "refit_audit.csv"):
        shutil.copyfile(register(baseline / "models" / name), folder / f"baseline_v1_{name}")
    parity = pd.read_csv(register(reference / "audits" / "score_parity.csv"))
    compared = parity.loc[parity.check.eq("frozen_v2_month")]
    if compared.empty or not compared.archived_score_parity.eq(True).all():
        raise ValueError("The prior V2/V4 archival baseline score parity did not pass.")
    manifest = {"source_run": str(baseline), "portfolio": "C11", "status": "archived_reference_verified",
                "method": "Saved V1 scores and C11 holdings with V2/V4 historical score-parity evidence",
                "archived_score_parity_months": len(compared), "archived_holdings_rows": expected_rows,
                "source_files": inputs, "outputs": [_register(path) for path in sorted(folder.iterdir())
                                                       if path.is_file() and path.name != "baseline_manifest.json"]}
    atomic_json(folder / "baseline_manifest.json", manifest)
    return manifest


def load_inputs(cfg, market_cfg, run_dir):
    """Read the V4 market arrays with their original qualification configuration."""
    directory = Path(run_dir) / "market"
    directory.mkdir(parents=True, exist_ok=True)
    market = load_market_data(market_cfg, directory)
    benchmark = benchmark_daily({"data": market}, cfg)
    if not benchmark.index.equals(pd.DatetimeIndex(market["calendar"], name="trade_date")):
        raise ValueError("Market benchmark is misaligned with the qualified session calendar.")
    benchmark.reset_index().to_parquet(Path(run_dir) / "benchmark.parquet", index=False)
    return market, benchmark


def prepare_universe(source, cfg, run_dir):
    """Evaluate only signal-date stock filters across all 28 covered CITIC industries."""
    model, raw = source["model"], source["raw"]
    required = [*KEYS, "eligible", "formation_at", "adv_cny", "comp_type", *SIGNAL_EXCLUSIONS, LEGACY_COVERAGE]
    reasons = [f"{feature}__missing_reason" for feature in FEATURE_IDS if f"{feature}__missing_reason" in raw.columns]
    floor = cfg["v5"]["liquidity_min_adv_cny"]
    directory = Path(run_dir) / "eligible_panel"
    paths, counts, audits, groups = {}, {}, [], []
    for date in model.months:
        frame, evidence = model.read(date), raw.read(date, columns=[*required, *reasons])
        pd.testing.assert_frame_equal(frame[[*KEYS, "eligible"]], evidence[[*KEYS, "eligible"]], check_exact=True)
        if (frame[KEYS].isna().any().any() or frame.ts_code.duplicated().any() or
                not frame.formation_date.eq(date).all() or not frame.F41.isna().all()):
            raise ValueError(f"Invalid archived identities or unavailable dividend values on {date.date()}")
        exclusion_flags = evidence[[*SIGNAL_EXCLUSIONS, LEGACY_COVERAGE]]
        if exclusion_flags.isna().any().any() or not all(pd.api.types.is_bool_dtype(dtype) for dtype in exclusion_flags.dtypes):
            raise ValueError(f"Incomplete signal-date exclusion evidence on {date.date()}")
        legacy_eligible = frame.pop("eligible")
        if not legacy_eligible.eq(~exclusion_flags.any(axis=1)).all():
            raise ValueError(f"Archived eligibility is inconsistent with its dated exclusions on {date.date()}")
        flags = exclusion_flags[SIGNAL_EXCLUSIONS].copy()
        adv = evidence.adv_cny.to_numpy(float)
        flags["exclude_formation_adv_below_floor"] = ~np.isfinite(adv) | (adv < floor)
        frame["eligible"] = ~flags.any(axis=1)
        frame["eligibility_reason"] = flags.apply(
            lambda row: ";".join(name.removeprefix("exclude_") for name, excluded in row.items() if excluded) or "eligible",
            axis=1)
        frame = pd.concat([frame, evidence[["formation_at", "adv_cny", "comp_type", *reasons]], flags], axis=1)
        paths[date] = write_month_partition(directory, date, frame)
        counts[date] = len(frame)
        audits.append({"formation_date": date, "candidates": len(frame), "legacy_eligible": int(legacy_eligible.sum()),
                       "eligible": int(frame.eligible.sum()), "legacy_ineligible_now_eligible": int((~legacy_eligible & frame.eligible).sum()),
                       "legacy_eligible_now_ineligible": int((legacy_eligible & ~frame.eligible).sum()),
                       "formation_adv_floor_cny": floor, **flags.sum().to_dict()})
        exposure = frame.groupby("index_code", sort=True).eligible.agg(candidates="size", eligible="sum").reset_index()
        groups.append(exposure.assign(formation_date=date))
    panel = MonthlyPanel(paths, counts, frame.columns)
    atomic_json(directory / "manifest.json", panel.manifest())
    audit = pd.DataFrame(audits)
    audit.to_csv(Path(run_dir) / "signal_universe_audit.csv", index=False)
    pd.concat(groups, ignore_index=True).to_csv(Path(run_dir) / "signal_universe_by_industry.csv", index=False)
    return panel, audit


def build_outcomes(panel, market, benchmark, cfg, run_dir):
    """Share causal global tail labels across arms and record same-window market excess returns."""
    labels, cohorts = build_labels(market, panel, cfg, run_dir)
    market_open = benchmark["market_open"]
    paths, counts = {}, {}
    market_gaps = []
    for date, frame in labels.iter_months():
        frame_entry = pd.to_datetime(frame.target_entry_at).dt.normalize().map(market_open)
        frame_exit = pd.to_datetime(frame.target_exit_at).dt.normalize().map(market_open)
        valid = frame_entry.gt(0) & frame_exit.gt(0)
        frame["market_forward_return"] = frame_exit.div(frame_entry).sub(1).where(valid)
        frame["excess_return"] = frame.forward_return.sub(frame.market_forward_return)
        market_gaps.append({"formation_date": date, "resolved_stock_outcomes": int(frame.forward_return.notna().sum()),
                            "resolved_market_relative_outcomes": int(frame.excess_return.notna().sum())})
        paths[date] = write_month_partition(Path(run_dir) / "market_relative_outcomes", date, frame)
        counts[date] = len(frame)
    output = MonthlyPanel(paths, counts, frame.columns)
    atomic_json(Path(run_dir) / "market_relative_outcomes" / "manifest.json", output.manifest())
    pd.DataFrame(market_gaps).to_csv(Path(run_dir) / "market_relative_outcome_coverage.csv", index=False)
    return output, cohorts
