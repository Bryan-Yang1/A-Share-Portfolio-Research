"""Freeze V2 inputs and qualify an isolated V4 run."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import shutil

import pandas as pd

from data_preparation.archive_sources import source_location
from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest
from evaluation.refit_diagnostics import pipeline as diagnostic

from .quote_evidence import DISCLOSURES, write_june_evidence


NOTEBOOK = "RF_RF_v4.ipynb"
POLICIES = {"A0_original", "A2_valid_only", "A3_prior_valid_replacement"}
STAGES = ("inputs", "cohorts", "validation", "training", "targets", "replay", "evaluation", "decision")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def default_config(workspace):
    root = Path(workspace).resolve()
    paths = root / "configs"
    frozen = _read(paths / "frozen_reference.json")
    source = (root / frozen["source_run"]).resolve()
    if file_digest(source / "config.json") != frozen["config_sha256"]:
        raise ValueError("The V2 configuration differs from the frozen reference")
    cfg = diagnostic.default_config(root)
    cfg["paths"].update(output="outputs/runs", cache="RF_RF_v4_cache")
    cfg["drawdown"]["source_run"] = str(source)
    cfg["refit_diagnostic"]["drawdown_run"] = str(root / frozen["drawdown_run"])
    cfg["refit_diagnostic"]["plan_path"] = str(root.parent.parent / "Downloads" /
                                               "RF_RF_V4_Model_Revision_Implementation_Plan.md")
    cfg["v4"] = _read(paths / "cohort_repair.json")
    return cfg


def validate(config):
    cfg = deepcopy(config)
    v4 = cfg["v4"]
    if (cfg["models"]["training_months"] != 12 or cfg["models"]["exploratory_cohort_coverage"] != .95
            or cfg["models"]["tune_leaf_sizes"] or cfg["models"]["retrain_every_months"] != 1
            or cfg["portfolio"]["stock_fraction_within_industry"] != .20
            or cfg["portfolio"]["max_stock_target_weight"] != .05):
        raise ValueError("V4 requires the frozen V2 monthly RF, 95% gate, and stock-selection settings")
    if tuple(v4["effective_max_age_months"]) != (1, 2, 3):
        raise ValueError("The prespecified fallback ages are one, two, and three months")
    if (v4["minimum_valid_months"] != 11 or v4["earlier_extension_max_months"] != 12
            or not isinstance(v4["minimum_labeled_rows"], int)
            or v4["minimum_labeled_rows"] < 2 * 11 * cfg["models"]["minimum_extreme_class"]):
        raise ValueError("Keep the predeclared A2/A3 cohort bounds and enforce the minimum label count")
    required = {"V2_A0", "V4_B0", "V4_A2", "V4_A3", "V4_A2_A1", "V4_A3_A1"}
    if not required.issubset(v4["arms"]):
        raise ValueError("The primary V4 matrix requires all six named comparisons")
    for name, arm in v4["arms"].items():
        if arm["cohort_policy"] not in POLICIES:
            raise ValueError(f"Unknown cohort policy for {name}")
        if arm["model_fallback"] == "none":
            if arm["max_age_months"] is not None:
                raise ValueError(f"{name} declares an age for a disabled fallback")
        elif (arm["model_fallback"] != "A1_last_good_bounded"
              or arm["max_age_months"] not in v4["effective_max_age_months"]):
            raise ValueError(f"{name} requires a prespecified bounded fallback")
        if arm["target_budget"] not in {"v2_original", "stock_only_full_target"}:
            raise ValueError(f"Unknown target budget for {name}")
        if arm["unavailable_target_policy"] not in {
            "sell_only", "eligible_prior_targets", "predeclared_eligible_stock_contingency",
        }:
            raise ValueError(f"Unknown target contingency for {name}")
    a0 = v4["arms"]["V2_A0"]
    if a0 != {"cohort_policy": "A0_original", "model_fallback": "none", "max_age_months": None,
              "target_budget": "v2_original", "unavailable_target_policy": "sell_only"}:
        raise ValueError("V2_A0 must use the exact original V2 policy")
    common = {key: v4["arms"]["V4_B0"][key] for key in ("target_budget", "unavailable_target_policy")}
    if common != {"target_budget": "stock_only_full_target",
                   "unavailable_target_policy": "predeclared_eligible_stock_contingency"}:
        raise ValueError("V4_B0 is the common full-stock-budget control")
    for name in required - {"V2_A0"}:
        if any(v4["arms"][name][key] != value for key, value in common.items()):
            raise ValueError(f"{name} must match the common budget and contingency")
    for name, cohort in {"V4_B0": "A0_original", "V4_A2": "A2_valid_only",
                         "V4_A3": "A3_prior_valid_replacement"}.items():
        arm = v4["arms"][name]
        if arm["cohort_policy"] != cohort or arm["model_fallback"] != "none":
            raise ValueError(f"{name} must isolate {cohort} with fallback disabled")
    for variant in ("A2", "A3"):
        cohort = v4["arms"][f"V4_{variant}"]["cohort_policy"]
        for age, suffix in ((1, "_AGE1"), (2, "_AGE2"), (3, "")):
            name = f"V4_{variant}_A1{suffix}"
            expected = {**common, "cohort_policy": cohort, "model_fallback": "A1_last_good_bounded",
                        "max_age_months": age}
            if v4["arms"].get(name) != expected:
                raise ValueError(f"{name} must isolate the prespecified {age}-month age cap")
    if pd.Timestamp(v4["injection_start"]) > pd.Timestamp(v4["injection_end"]):
        raise ValueError("The prespecified injection interval is reversed")
    root = Path(cfg["paths"]["workspace"]).resolve()
    protected = [
        Path(cfg["refit_diagnostic"]["drawdown_run"]).resolve().parent,
        root / "RF-RF_v2_refit_diagnostic_output", root / "RF-RF_v2_refit_diagnostic_cache",
        root / "RF-RF_v2_drawdown_cache",
    ]
    for key in ("output", "cache"):
        path = (root / cfg["paths"][key]).resolve()
        if any(path.is_relative_to(source) for source in protected):
            raise ValueError(f"V4 {key} must be separate from the frozen diagnostics")
    return cfg


def initialize_run(config):
    cfg, run_dir = diagnostic.initialize_run(validate(config))
    root = Path(cfg["paths"]["workspace"])
    if (root / NOTEBOOK).is_file():
        shutil.copy2(root / NOTEBOOK, run_dir / NOTEBOOK)
    sources = dict(cfg["refit_diagnostic_evidence"])
    package = Path(__file__).parent
    snapshot = run_dir / "code_snapshot" / package.name
    snapshot.mkdir()
    for path in sorted(package.glob("*.py")):
        shutil.copy2(path, snapshot / path.name)
        sources[f"v4/{path.name}"] = {"path": str(path), "sha256": file_digest(path)}
    source_run = Path(cfg["drawdown"]["source_run"])
    v1_source = Path(cfg["refit_diagnostic_evidence"]["original_rf_source"]["path"]).parents[2]
    v1_cache = Path(_read(v1_source / "cache_reference.json")["root"])
    upstream_paths = [root / source_location(Path("rf_rf_v2") / row["path"])
                      for row in _read(source_run / "source_hashes.json")]
    for package_name in ("portfolio_execution/grouped_books", "evaluation/drawdown", "evaluation/refit_diagnostics"):
        upstream_paths.extend((root / package_name).glob("*.py"))
    frozen_paths = [
        root / "configs" / "frozen_reference.json", root / "configs" / "cohort_repair.json",
        root / DISCLOSURES,
        v1_cache / "identity.json", v1_source / "cache_reference.json",
        *upstream_paths, *(Path(item["path"]) for item in cfg["drawdown_source_artifacts"]),
        *(path for path in (root / cfg["paths"]["stock_prices"] / "year=2015").glob("*.parquet")),
    ]
    if (root / NOTEBOOK).is_file():
        frozen_paths.append(root / NOTEBOOK)
    refits = v1_source / "models" / "refits"
    for filename in ("fitted_model_metadata.json", "forecasts.parquet"):
        frozen_paths.extend(refits.glob(f"*/{filename}"))
    cache_refits = v1_cache / "models" / "refits"
    for filename in ("model_state.joblib", "state.json", "forecasts.parquet", "*.complete.json"):
        frozen_paths.extend(cache_refits.glob(f"*/{filename}"))
    frozen_paths.extend(cache_refits.glob("*.complete.json"))
    recorded = {Path(record["path"]).resolve() for record in sources.values()}
    for path in sorted({path.resolve() for path in frozen_paths} - recorded):
        sources[str(path)] = {"path": str(path), "sha256": file_digest(path), "bytes": path.stat().st_size}
    for folder in ("audits", "predictions", "targets", "portfolios", "figures", "report"):
        (run_dir / folder).mkdir(exist_ok=True)
    cfg["v4_source_manifest"] = sources
    cfg["v4_source_sha256"] = sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    atomic_json(run_dir / "source_manifest.json", {
        "sources": sources, "frozen_file_stamps": cfg["drawdown_source_artifacts"],
        "random_seed": cfg["models"]["random_state"], "v2_run": source_run.name,
        "original_v2_science": _read(source_run / "config.json")["models"],
    })
    cfg["v4_configuration_sha256"] = _configuration_digest(cfg)
    atomic_json(run_dir / "config_frozen.json", cfg)
    atomic_json(run_dir / "config.json", cfg)
    return cfg, run_dir


def _configuration_digest(cfg):
    unlocked = {key: value for key, value in cfg.items()
                if not key.startswith("_") and key != "v4_configuration_sha256"}
    return sha256(json.dumps(unlocked, sort_keys=True, default=str).encode()).hexdigest()


def verify_configuration(cfg):
    if _configuration_digest(cfg) != cfg["v4_configuration_sha256"]:
        raise RuntimeError("V4 configuration changed after freezing. Initialize a new run.")


def verify_inputs(cfg):
    verify_configuration(cfg)
    diagnostic.execution.assert_sources_unchanged(cfg)
    verified = set()
    for record in cfg["v4_source_manifest"].values():
        path = Path(record["path"]).resolve()
        if path not in verified:
            if file_digest(path) != record["sha256"]:
                raise RuntimeError(f"V4 source integrity failed for {path}")
            verified.add(path)


def load_inputs(cfg, run_dir):
    verify_inputs(cfg)
    inputs = diagnostic.load_inputs(cfg, run_dir)
    prepared, labels = inputs["prepared"], inputs["labels"]
    required = {"formation_date", "ts_code", "index_code", "eligible"}
    if not required.issubset(prepared.columns):
        raise ValueError("The prepared RF panel has no valid dated eligibility schema")
    if set(prepared.months) != set(labels.months):
        raise ValueError("Prepared features and label panels disagree on their formation dates")
    forecasts = inputs["alpha"]["predictions"]
    if forecasts.duplicated(["formation_date", "ts_code"]).any():
        raise ValueError("Frozen RF scores contain duplicate formation/stock identities")
    from portfolio_execution.equity_simulator.core.models import _columns
    feature_ids = inputs["alpha"]["feature_dictionary"]["feature_id"].tolist()
    feature_count = len(feature_ids)
    if feature_count != 40 or not set(_columns(feature_ids)).issubset(prepared.columns):
        raise ValueError("The V4 prepared panel does not preserve the original 40-factor schema")
    panel_audit = _audit_panel_keys(inputs)
    panel_audit.to_csv(Path(run_dir) / "audits" / "monthly_input_integrity.csv", index=False)
    gates = inputs["data"]["readiness"].copy()
    checks = pd.DataFrame([
        {"gate": "frozen_forecast_keys", "verified": True, "qualification": f"{len(forecasts):,} unique rows"},
        {"gate": "prepared_label_calendar", "verified": True, "qualification": f"{len(prepared.months)} months"},
        {"gate": "monthly_eligible_identity_and_label_counts", "verified": True,
         "qualification": f"{panel_audit.eligible_stocks.sum():,} dated eligible stock rows"},
        {"gate": "rf_factor_schema", "verified": True, "qualification": "40 original factors and missing-value flags"},
    ])
    pd.concat([checks, gates], ignore_index=True).to_csv(Path(run_dir) / "audits" / "input_integrity.csv", index=False)
    inputs["integrity"] = pd.concat([checks, gates], ignore_index=True)
    write_june_evidence(inputs, cfg, Path(run_dir) / "audits")
    return inputs


def _audit_panel_keys(inputs):
    prepared, labels = inputs["prepared"], inputs["labels"]
    quality = inputs["cohorts"].set_index("formation_date")
    if not prepared.months.equals(pd.DatetimeIndex(quality.index).sort_values()):
        raise ValueError("The dated cohort quality table and feature panels disagree")
    keys = ["ts_code", "index_code"]
    audit = []
    for date, features in prepared.iter_months(columns=["formation_date", *keys, "eligible"]):
        cohort = quality.loc[date]
        outcomes = labels.read(date, columns=["formation_date", *keys, "forward_return", "label"])
        for frame in (features, outcomes):
            if (frame["ts_code"].isna().any() or frame["ts_code"].duplicated().any()
                    or not frame["formation_date"].eq(date).all()):
                raise ValueError(f"Invalid monthly input identity on {date.date()}")
        eligible = features.loc[features["eligible"].eq(True), keys].sort_values(keys).reset_index(drop=True)
        saved = outcomes[keys].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(eligible, saved, check_dtype=False)
        resolved = int(outcomes["forward_return"].notna().sum())
        labeled = int(outcomes["label"].notna().sum())
        if (len(outcomes) != cohort.n_original or resolved != cohort.n_resolved
                or labeled != (2 * cohort.n_per_extreme_class if cohort.passed else 0)):
            raise ValueError(f"Monthly label coverage or class counts changed on {date.date()}")
        audit.append({"formation_date": date, "prepared_stocks": len(features), "eligible_stocks": len(eligible),
                      "resolved_outcomes": resolved, "binary_labels": labeled, "coverage": cohort.outcome_coverage,
                      "target_exit_at": cohort.target_exit_at, "label_available_at": cohort.label_available_at})
    return pd.DataFrame(audit)


def complete_run(run_dir):
    path = Path(run_dir) / "run_status.json"
    state = _read(path)
    last = {row["name"]: row["status"] for row in state["stages"]}
    if any(last.get(stage) != "complete" for stage in STAGES):
        raise RuntimeError("Complete every V4 stage before finalizing its run")
    state.update(status="complete", completed_at_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(path, state)
