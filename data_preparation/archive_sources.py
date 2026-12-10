"""Resolve code named in frozen manifests against the current module layout."""

from hashlib import file_digest
import json
from pathlib import Path


SOURCE_DIRECTORIES = {
    "change_in_point_rf_rf_v1": "stock_selection/baseline",
    "rf_rf_v2": "portfolio_execution/equity_simulator",
    "rf_rf_v2_1": "risk_control/beta_overlay",
    "rf_rf_v2_2": "risk_control/expected_shortfall",
    "rf_rf_v2_11": "portfolio_execution/grouped_books",
    "rf_rf_v2_drawdown": "evaluation/drawdown",
    "rf_rf_v2_refit_diagnostic": "evaluation/refit_diagnostics",
    "rf_rf_v4": "stock_selection/cohort_repair",
    "rf_rf_v5": "stock_selection",
    "rf_rf_v5_1": "asset_allocation",
    "rf_rf_v5_3": "asset_allocation",
    "v5_3_paper_suite": "evaluation/paper_analysis",
    "v5_further_evaluation": "evaluation/supplementary",
}

SOURCE_FILES = {
    "rf_rf_v5/inputs.py": "data_preparation/stock_inputs.py",
    "rf_rf_v5/portfolio.py": "portfolio_execution/stock_book.py",
    "rf_rf_v5/evaluation.py": "evaluation/stock_performance.py",
    "rf_rf_v5_1/backtest.py": "portfolio_execution/reference_allocation.py",
    "rf_rf_v5_1/inputs.py": "data_preparation/mark_alignment.py",
    "rf_rf_v5_1/evaluation.py": "evaluation/portfolio_metrics.py",
    "rf_rf_v5_3/evaluation.py": "asset_allocation/workflow.py",
    "rf_rf_v5_3/inputs.py": "data_preparation/global_inputs.py",
    "rf_rf_v5_3/fx.py": "data_preparation/currency.py",
    "rf_rf_v5_3/signals.py": "asset_allocation/satellite_signals.py",
    "rf_rf_v5_3/ledger.py": "portfolio_execution/allocation_ledger.py",
    "rf_rf_v5_3/risk.py": "risk_control/volatility.py",
    "rf_rf_v5_3/v5_timing.py": "risk_control/equity_timing.py",
    "rf_rf_v5_3/residual.py": "evaluation/selection_residuals.py",
    "v5_further_evaluation/original_release_values.csv": "inputs/filer_audit/original_release_values.csv",
    "configs/v2_frozen.json": "configs/frozen_reference.json",
    "configs/v4_experiment.json": "configs/cohort_repair.json",
    "configs/v5_experiment.json": "configs/stock_model.json",
}


def source_location(path):
    """Translate a repository-relative source path recorded by an earlier run."""
    path = Path(path)
    if path.as_posix() in SOURCE_FILES:
        return Path(SOURCE_FILES[path.as_posix()])
    if path.parts and path.parts[0] in SOURCE_DIRECTORIES:
        return Path(SOURCE_DIRECTORIES[path.parts[0]], *path.parts[1:])
    return path


def verify_source(root, path, expected_digest):
    """Check a live file against a frozen digest or its reviewed relocation."""
    root = Path(root)
    location = root / source_location(path)
    with location.open("rb") as handle:
        actual = file_digest(handle, "sha256").hexdigest()
    if actual == expected_digest:
        return
    manifest = root / "configs" / "relocated_source_sha256.json"
    revisions = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    revision = revisions.get(Path(path).as_posix(), {})
    if actual != revision.get("current") or expected_digest not in revision.get("archived", ()):
        raise ValueError(f"The execution source differs from the frozen implementation: {path}")
