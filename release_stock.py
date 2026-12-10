"""Validate and publish the stock-side archives used by the evaluation notebooks."""

import json
import os
from pathlib import Path

import release_workspace as workspace
from rf_rf_v2.core.archive_paths import relocate_path


FEATURE_RUN = Path("feature_construction_output") / workspace.FEATURE_RUN
STOCK_RUN = Path("outputs/v5") / workspace.STOCK_RUN
BASELINE_RUN = Path("change-in-point_RF-RF_v1_output") / workspace.V1_RUN
V4_REFERENCE = Path("outputs/runs") / workspace.V4_RUN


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


def audit_feature_archive(root):
    from rf_rf_v5.inputs import open_feature_run

    source = open_feature_run({"v5": {"feature_run": str(root / FEATURE_RUN)}})
    if len(source["model"]) != 692_124 or len(source["model"].months) != 200:
        raise ValueError("The feature archive does not cover the 200 release formations.")
    return source


def audit_stock_archive(root, run_dir=None):
    """Check the released stock run's completion, reported fits and monthly payloads."""
    import pandas as pd
    import pyarrow.parquet as pq

    from rf_rf_v5.model import ARMS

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
