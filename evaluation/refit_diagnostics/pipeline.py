"""Load the original evidence into an isolated diagnostic run."""
from __future__ import annotations

from importlib import metadata
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil

import pandas as pd

from data_preparation.archive_sources import source_location
from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel
from evaluation.drawdown import execution


DIAGNOSTIC_KEY = "refit_diagnostic"
NOTEBOOK_NAME = "RF-RF_v2_refit_failure_diagnostic.ipynb"


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def default_config(workspace):
    workspace = Path(workspace).resolve()
    cfg = execution.default_config(workspace)
    cfg["paths"].update(output="RF-RF_v2_refit_diagnostic_output", cache="RF-RF_v2_refit_diagnostic_cache")
    cfg[DIAGNOSTIC_KEY] = {
        "drawdown_run": str(workspace / "RF-RF_v2_drawdown_output" / "run_20261114T131642Z_87fc3e"),
        "plan_path": str(workspace.parent.parent / "Downloads" / "RF_RF_Refit_Failure_Diagnostic_Plan.md"),
        "archive_zip": str(workspace / "RF-RF_v2_drawdown_output.zip"),
        "last_good_max_age_months": None,
        "fit_cohort_alternatives": True,
        "run_fully_invested": True,
        "later_evaluation_start": "2017-01-01",
    }
    return cfg


def initialize_run(config):
    """Reuse frozen-run validation, then record the additional evidence inventory."""
    settings = config[DIAGNOSTIC_KEY]
    original = Path(config["drawdown"]["source_run"])
    archived = Path(settings["drawdown_run"])
    archive_config = _read_json(archived / "config.json")
    if (Path(archive_config["drawdown"]["source_run"]).resolve() != original.resolve()
            or _read_json(archived / "run_status.json").get("status") != "complete"):
        raise ValueError("Choose a completed drawdown diagnostic for the original V2 baseline")
    alpha = _read_json(original / "alpha_reuse.json")
    source, cache = Path(alpha["source_run"]), Path(alpha["source_cache"])
    models = source / "models"
    snapshot = source / "code_snapshot"
    training_source = snapshot / "change_in_point_rf_rf_v1/models.py"
    if not training_source.is_file():
        training_source = snapshot / "baseline/models.py"
    workspace = Path(config["paths"]["workspace"])
    live = workspace / source_location("rf_rf_v2/core/models.py")
    if file_digest(training_source) != file_digest(live):
        raise ValueError("The working RF model code does not match the frozen training revision")
    artifacts = {
        "original_rf_source": training_source,
        "working_rf_source": live,
        "funded_v2_configuration": original / "config.json",
        "original_rf_configuration": source / "config.json",
        "original_rf_environment": source / "environment.json",
        "funded_v2_environment": original / "environment.json",
        "archived_drawdown_configuration": archived / "config.json",
        "cohort_quality": models / "label_cohort_quality.csv",
        "label_manifest": models / "labels_and_outcomes_manifest.json",
        "prepared_manifest": models / "prepared_panel_manifest.json",
        "refit_audit": models / "refit_audit.parquet",
        "formation_execution_audit": archived / "rf_formation_and_refit_audit.csv",
        "execution_qualification": archived / "execution_qualification.json",
        "execution_events": archived / "portfolios" / "monthly_execution_events.csv",
        "monthly_cash": archived / "portfolios" / "monthly_cash_and_breadth.csv",
        "execution_coverage": archived / "portfolios" / "monthly_order_data_coverage.csv",
        "funded_comparison_ledger": archived / "portfolios" / "daily.parquet",
        "baseline_drawdown_windows": archived / "reconstruction" / "five_largest_drawdowns.csv",
    }
    for key, value in (("research_plan", settings.get("plan_path")), ("archive_zip", settings.get("archive_zip"))):
        if value and Path(value).is_file():
            artifacts[key] = Path(value)
    july = cache / "models" / "refits" / "20150731"
    for name in ("state.json", "state.complete.json", "model_state.joblib", "forecasts.parquet"):
        if (july / name).is_file():
            artifacts[f"july_checkpoint_{name}"] = july / name
    for name, path in (
        ("july_refit_completion", july.with_suffix(".complete.json")),
        ("july_fit_metadata", models / "refits" / "20150731" / "fitted_model_metadata.json"),
    ):
        if path.is_file():
            artifacts[name] = path
    # The manifests describe paths and row counts. The data itself determines
    # the repair scores and must participate in evidence and cache validation.
    for name in ("label_manifest", "prepared_manifest"):
        for partition in _read_json(artifacts[name])["partitions"]:
            artifacts[f"{name}_{partition['formation_date']}"] = Path(partition["path"])
    evidence = {name: {"path": str(path), "sha256": file_digest(path), "bytes": path.stat().st_size}
                for name, path in artifacts.items()}
    cfg, run_dir = execution.initialize_run(config)
    root = run_dir / "00_original_evidence"
    root.mkdir()
    versions = {name: metadata.version(name) for name in ("numpy", "pandas", "pyarrow", "polars",
                                                          "scikit-learn", "joblib", "matplotlib")}
    atomic_json(root / "evidence.json", {
        "sources": evidence, "v2_run": original.name, "historical_rf_run": source.name,
        "drawdown_run": archived.name, "python": platform.python_version(), "versions": versions,
        "random_seed": cfg["models"]["random_state"],
        "archive": ("Original ZIP hashed in place" if "archive_zip" in evidence
                    else "Used the original local run directory. The configured ZIP was unavailable or disabled."),
    })
    for name in ("funded_v2_configuration", "original_rf_configuration", "original_rf_environment",
                 "funded_v2_environment", "archived_drawdown_configuration", "execution_qualification"):
        shutil.copy2(artifacts[name], root / f"{name}.json")
    if "research_plan" in artifacts:
        shutil.copy2(artifacts["research_plan"], root / "research_plan.md")
    snapshot = run_dir / "code_snapshot" / Path(__file__).parent.name
    snapshot.mkdir()
    implementation = {}
    for path in sorted(Path(__file__).parent.glob("*.py")):
        shutil.copy2(path, snapshot / path.name)
        implementation[path.name] = file_digest(path)
    cfg["refit_diagnostic_implementation"] = implementation
    cfg["refit_diagnostic_evidence"] = evidence
    atomic_json(run_dir / "config.json", cfg)
    notebook = workspace / NOTEBOOK_NAME
    if notebook.is_file():
        shutil.copy2(notebook, run_dir / NOTEBOOK_NAME)
    return cfg, run_dir


def load_inputs(cfg, run_dir):
    inputs = execution.load_inputs(cfg, run_dir)
    source = Path(inputs["alpha_source_run"])
    models = source / "models"
    quality = pd.read_csv(models / "label_cohort_quality.csv", float_precision="round_trip")
    for name in ("formation_date", "target_entry_at", "target_exit_at", "label_available_at"):
        quality[name] = pd.to_datetime(quality[name], format="mixed")
    if quality["formation_date"].duplicated().any():
        raise ValueError("The frozen label-quality table contains duplicate cohorts")
    inputs.update(
        drawdown_run=Path(cfg[DIAGNOSTIC_KEY]["drawdown_run"]),
        alpha_source_cache=Path(_read_json(source / "cache_reference.json")["root"]),
        prepared=MonthlyPanel.from_manifest(_read_json(models / "prepared_panel_manifest.json")),
        labels=MonthlyPanel.from_manifest(_read_json(models / "labels_and_outcomes_manifest.json")),
        cohorts=quality,
        training_source=Path(cfg["refit_diagnostic_evidence"]["original_rf_source"]["path"]),
    )
    return inputs


def verify_evidence(cfg):
    execution.assert_sources_unchanged(cfg)
    for record in cfg["refit_diagnostic_evidence"].values():
        if file_digest(record["path"]) != record["sha256"]:
            raise RuntimeError(f"Frozen source changed during diagnosis: {record['path']}")


def complete_run(run_dir):
    path = Path(run_dir) / "run_status.json"
    state = _read_json(path)
    latest = {row["name"]: row["status"] for row in state["stages"]}
    expected = ("evidence", "cohort", "execution_impact", "repair_signals", "execution_checks",
                "funded_replays", "report")
    pending = [name for name in expected if latest.get(name) != "complete"]
    if pending:
        raise RuntimeError(f"Unfinished refit diagnostic stages: {pending}")
    state.update(status="complete", completed_at_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(path, state)
