"""Validate and publish the stock-side archives used by the evaluation notebooks."""

import json
import os
from pathlib import Path

import release_workspace as workspace
from portfolio_execution.equity_simulator.core.archive_paths import relocate_path


FEATURE_RUN = Path("feature_construction_output") / workspace.FEATURE_RUN
STOCK_RUN = Path("outputs/v5") / workspace.STOCK_RUN
BASELINE_RUN = Path("change-in-point_RF-RF_v1_output") / workspace.V1_RUN
V4_REFERENCE = Path("outputs/runs") / workspace.V4_RUN
STOCK_FIT = STOCK_RUN.parent / "stock_fit_ready.json"


def require_run_slot(path):
    """Check that rebuilding a run cannot replace an existing archive."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"The release path already exists: {path}. Rebuild in a workspace with this slot empty.")


def publish_run(run_dir, canonical):
    """Publish the completed run by linking it into the fixed release layout."""
    require_run_slot(canonical)
    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    if status["status"] != "completed_with_source_limits":
        raise ValueError(f"Cannot publish an incomplete run: {run_dir}")
    canonical.symlink_to(os.path.relpath(run_dir, canonical.parent), target_is_directory=True)
    return canonical


def save_stock_fit(root, run_dir):
    """Record the completed scoring run for the execution notebook."""
    from portfolio_execution.equity_simulator.core.cache import atomic_json

    root = Path(root).resolve()
    run_dir = Path(run_dir).resolve(strict=True)
    if run_dir.parent != root / STOCK_RUN.parent or run_dir.name == STOCK_RUN.name:
        raise ValueError("The scoring handoff must point to a locally rebuilt stock run.")
    atomic_json(root / STOCK_FIT, {"run": run_dir.name})


def load_stock_fit(root):
    """Open a completed fit through its published monthly panel manifests."""
    import pandas as pd

    from portfolio_execution.equity_simulator.core.panels import MonthlyPanel
    from stock_selection.model import ARMS

    root = Path(root).resolve()
    marker = root / STOCK_FIT
    if not marker.is_file():
        raise FileNotFoundError("Run the stock ranker notebook before simulating funded execution.")
    name = json.loads(marker.read_text(encoding="utf-8"))["run"]
    run_dir = root / STOCK_RUN.parent / name
    if Path(name).name != name or run_dir.is_symlink() or run_dir == root / STOCK_RUN:
        raise ValueError("The scoring handoff must point to a locally rebuilt stock run.")

    cfg, market_cfg = workspace.stock_configuration(root, run_dir)
    models_dir = run_dir / "models"
    labels = MonthlyPanel.from_manifest(workspace.read_archived_json(
        root, run_dir / "market_relative_outcomes" / "manifest.json",
    ))
    predictions = {
        arm: MonthlyPanel.from_manifest(workspace.read_archived_json(
            root, models_dir / "predictions" / arm / "manifest.json",
        ))
        for arm in ARMS
    }
    refits = pd.read_csv(models_dir / "refit_audit.csv", parse_dates=["formation_date", "fit_date"])
    return run_dir, cfg, market_cfg, {"predictions": predictions, "refits": refits}, labels


def audit_feature_archive(root):
    from data_preparation.stock_inputs import open_feature_run

    source = open_feature_run({"v5": {"feature_run": str(root / FEATURE_RUN)}})
    if len(source["model"]) != 692_124 or len(source["model"].months) != 200:
        raise ValueError("The feature archive does not cover the 200 release formations.")
    return source


def audit_stock_archive(root, run_dir=None):
    """Check the released stock run's completion, reported fits and monthly payloads."""
    import pandas as pd
    import pyarrow.parquet as pq

    from stock_selection.model import ARMS

    run_dir = run_dir or root / STOCK_RUN
    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    if status["status"] != "completed_with_source_limits":
        raise ValueError(f"The stock run is incomplete: {run_dir}")
    audit = pd.read_csv(run_dir / "models" / "refit_audit.csv")
    fitted = audit.loc[audit["status"].eq("fresh_fit")].groupby("arm").size().to_dict()
    if fitted != status["fits_by_arm"] or fitted != dict.fromkeys(ARMS, 151):
        raise ValueError("Refit counts differ from the V5 release.")

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    archive_workspace = config["paths"]["workspace"]
    manifests = ["prepared_panel_manifest.json", "labels_and_outcomes_manifest.json"]
    manifests.extend(f"predictions/{arm}/manifest.json" for arm in ARMS)
    for name in manifests:
        path = run_dir / "models" / name
        manifest = json.loads(path.read_text(encoding="utf-8"))
        rows = 0
        for item in manifest["partitions"]:
            partition = relocate_path(item["path"], root, archive_workspace)
            count = pq.ParquetFile(partition).metadata.num_rows
            if count != item["rows"]:
                raise ValueError(f"Stored row count changed: {partition}")
            rows += count
        if rows != manifest["rows"]:
            raise ValueError(f"Total row count differs from the stock manifest: {path}")

    funded = pd.read_csv(run_dir / "evaluation" / "funded_daily.csv", usecols=["arm", "trade_date"])
    funded_count = funded.groupby("arm")["trade_date"].nunique().to_dict()
    if funded_count != dict.fromkeys(ARMS, 3_537) or status["common_funded_sessions"] != 3_537:
        raise ValueError("The funded stock result does not cover the release calendar.")
    predictive = pd.read_csv(run_dir / "evaluation" / "predictive_summary.csv")
    performance = pd.read_csv(run_dir / "evaluation" / "funded_performance.csv")
    return predictive, performance
