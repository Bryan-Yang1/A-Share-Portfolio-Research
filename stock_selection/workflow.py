"""Run metadata and source identities for the V5 notebook."""
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
import hashlib
import json
import platform
import shutil
import uuid

from data_preparation.archive_sources import source_location
from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest, initialize_cache


MODEL_SOURCES = ("__init__.py", "config.py", "evaluation.py", "inputs.py", "model.py", "portfolio.py", "workflow.py")


def start_run(cfg, notebook_path, config_path):
    workspace = Path(cfg["paths"]["workspace"])
    root = (workspace / cfg["paths"]["output"]).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = root / f"run_{stamp}_{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(run_dir / "config.json", cfg)
    atomic_json(run_dir / "run_status.json", {
        "strategy": "V5", "status": "initialized", "created_at_utc": stamp, "stages": [],
    })
    shutil.copyfile(notebook_path, run_dir / Path(notebook_path).name)
    shutil.copyfile(config_path, run_dir / Path(config_path).name)
    snapshot = run_dir / "code_snapshot"
    packages = ["numpy", "pandas", "polars", "pyarrow", "scikit-learn", "joblib", "threadpoolctl", "PyYAML"]
    implementation = {}
    for name in MODEL_SOURCES:
        location = source_location(Path("rf_rf_v5") / name)
        copy = snapshot / location
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(workspace / location, copy)
        implementation[name] = file_digest(copy)
    atomic_json(run_dir / "environment.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: metadata.version(name) for name in packages}, "v5_source_sha256": implementation,
    })
    print(f"V5 run folder: {run_dir}", flush=True)
    return run_dir


def initialize_run_cache(cfg, market_cfg, source, run_dir):
    run_dir = Path(run_dir)
    environment = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    workspace = Path(cfg["paths"]["workspace"])
    reused_modules = {
        "rf_rf_v2/alpha.py", "rf_rf_v2/execution.py", "rf_rf_v2/reference.py",
        "rf_rf_v2_11/pipeline.py",
        "rf_rf_v2_drawdown/attribution.py", "rf_rf_v2_drawdown/execution.py",
        "rf_rf_v2_2/index_data.py",
    }
    sources = {
        "feature_archive_fingerprint": source["fingerprint"],
        "feature_artifacts": source["provenance"],
        "frozen_market_and_execution_config_sha256": hashlib.sha256(
            json.dumps(market_cfg, sort_keys=True).encode()).hexdigest(),
        "v5_source_sha256": environment["v5_source_sha256"],
        "reused_module_sha256": {name: file_digest(workspace / source_location(name))
                                 for name in sorted(reused_modules)},
    }
    atomic_json(run_dir / "source_manifest.json", sources)
    cfg["v5"]["source_manifest_sha256"] = file_digest(run_dir / "source_manifest.json")
    reference = initialize_cache(cfg)
    atomic_json(run_dir / "config.json", cfg)
    atomic_json(run_dir / "cache_reference.json", reference)
    print(f"V5 resumable cache: {reference['root']}", flush=True)
    return reference


def finish_run(run_dir, model_result, portfolios):
    status_path = Path(run_dir) / "run_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(
        status="completed_with_source_limits",
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        fits_by_arm=model_result["refits"].loc[lambda rows: rows.status.eq("fresh_fit")].groupby("arm").size().to_dict(),
        common_funded_sessions=len(next(iter(portfolios.values()))["daily"]),
        unavailable_feature_ids=["F41"],
        source_limits=["original_release_vintages_unverified", "exploratory_adjusted_units_execution"],
    )
    atomic_json(status_path, status)
    return status
