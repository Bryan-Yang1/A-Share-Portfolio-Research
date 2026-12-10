"""Walk-forward feature selection and stock ranking for V5."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest, get_cache_context
from portfolio_execution.equity_simulator.core.models import _columns, _forest, _oob_importance, _positive_probability
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel, write_month_partition
from portfolio_execution.equity_simulator.core.storage import guard_working_memory


KEYS = ["formation_date", "ts_code", "index_code"]
SCORE_COLUMNS = [*KEYS, "score"]
ORIGINAL_IDS = tuple(f"F{i:02d}" for i in range(1, 41))
EXPANDED_IDS = (*ORIGINAL_IDS, *(f"F{i:02d}" for i in range(42, 55)))
ARMS = {
    "ORIGINAL_RF2": (ORIGINAL_IDS, False),
    "ORIGINAL_RF_RF": (ORIGINAL_IDS, True),
    "EXPANDED_RF2": (EXPANDED_IDS, False),
    "EXPANDED_RF_RF": (EXPANDED_IDS, True),
}
ADMISSION_COLUMNS = [
    "formation_date", "arm", "factor", "applicable_training_rows", "observed_training_rows",
    "coverage", "enabled", "admitted", "reason",
]
IMPORTANCE_COLUMNS = [
    "formation_date", "arm", "factor", "importance_mean", "importance_std",
    "oob_baseline_month_equal_auc", "oob_row_coverage", "oob_evaluation_rows",
    "oob_min_trees_per_row", "oob_mean_trees_per_row", "selection_rank", "selected",
]


def _settings(cfg):
    settings = {
        "training_months": 24, "exploratory_cohort_coverage": .95,
        "minimum_training_factor_coverage": .70, "minimum_admitted_factors": 1,
        "n_trees": 100, "n_trees_rf1": 100, "n_trees_rf2": 500, "max_depth": 10,
        "min_samples_leaf": 50, "max_features": "sqrt", "random_state": 42,
        "feature_retention": .80, "importance_repeats": 3,
        "importance_max_rows_per_month": 100, "n_jobs": 1,
        "progress_interval_seconds": cfg.get("runtime", {}).get("heartbeat_seconds", 30),
    }
    settings.update(cfg.get("models", {}))
    for key in ("training_months", "n_trees_rf1", "n_trees_rf2", "min_samples_leaf",
                "minimum_admitted_factors", "importance_repeats"):
        if int(settings[key]) != settings[key] or settings[key] < 1:
            raise ValueError(f"V5 models.{key} must be a positive integer")
    for key in ("exploratory_cohort_coverage", "minimum_training_factor_coverage", "feature_retention"):
        if not 0 < float(settings[key]) <= 1:
            raise ValueError(f"V5 models.{key} must be in (0, 1]")
    if settings["importance_max_rows_per_month"] is not None and settings["importance_max_rows_per_month"] < 4:
        raise ValueError("V5 RF1 OOB sampling requires room for at least two rows per class")
    return settings


def _prepare_month(raw, date, preprocessing):
    """Clip by market MAD and impute eligible peers using this formation alone."""
    multiplier = float(preprocessing.get("winsor_mad_multiplier", 5))
    min_peers = int(preprocessing.get("minimum_finite_industry_peers", 5))
    if not np.isfinite(multiplier) or multiplier <= 0 or min_peers < 1:
        raise ValueError("V5 preprocessing requires a positive MAD multiplier and at least one industry peer")
    rows = raw.sort_values("ts_code", kind="stable").reset_index(drop=True)
    if rows["ts_code"].duplicated().any() or rows[KEYS].isna().any().any() or not rows["formation_date"].eq(date).all():
        raise ValueError(f"Invalid eligible feature identities at {date.date()}")
    groups = rows.groupby("index_code", sort=False, observed=True).indices
    columns = {key: rows[key] for key in KEYS}
    columns["eligible"] = np.ones(len(rows), dtype=bool)
    audit = []
    for factor in EXPANDED_IDS:
        value = pd.to_numeric(rows[factor], errors="coerce").to_numpy(dtype=float, na_value=np.nan, copy=True)
        applicable = rows[f"{factor}__applicable"]
        if applicable.isna().any() or not pd.api.types.is_bool_dtype(applicable):
            raise ValueError(f"Invalid applicability flag for {factor} on {date.date()}")
        applicable = applicable.to_numpy(dtype=bool)
        reason_column = f"{factor}__missing_reason"
        stale = (rows[reason_column].eq("stale_report").fillna(False).to_numpy(dtype=bool)
                 if reason_column in rows else np.zeros(len(rows), dtype=bool))
        observed = applicable & ~stale & np.isfinite(value) & (np.abs(value) <= np.finfo(np.float32).max)
        observed_values = value[observed]
        median = float(np.median(observed_values)) if observed_values.size else np.nan
        mad = float(np.median(np.abs(observed_values - median))) if observed_values.size else np.nan
        if np.isfinite(mad) and mad > 0:
            value[observed] = np.clip(observed_values, median - multiplier * mad, median + multiplier * mad)
        # A market-median placeholder keeps RF inputs finite. The paired missing
        # indicator stays on for imputed, stale, and structurally inapplicable rows.
        values = np.full(len(rows), median if np.isfinite(median) else 0.0, dtype=np.float32)
        values[observed] = value[observed]
        permissible = applicable & ~stale & ~observed
        n_industry_filled = 0
        for positions in groups.values():
            to_fill = positions[permissible[positions]]
            valid_peers = positions[observed[positions]]
            if to_fill.size and valid_peers.size >= min_peers:
                values[to_fill] = np.median(value[valid_peers])
                n_industry_filled += len(to_fill)
        columns.update({
            factor: values, f"{factor}__applicable": applicable,
            f"{factor}__observed": observed, f"{factor}__missing": ~observed,
        })
        audit.append({
            "formation_date": date, "factor": factor, "n_eligible": len(rows),
            "n_applicable": int(applicable.sum()), "n_observed": int(observed.sum()),
            "n_industry_median": n_industry_filled,
            "n_market_median": int(permissible.sum()) - n_industry_filled if np.isfinite(median) else 0,
            "n_no_finite_peers": int(permissible.sum()) if not np.isfinite(median) else 0,
            "n_stale_placeholder": int((applicable & stale).sum()),
            "n_structural_placeholder": int((~applicable).sum()),
            "median_raw": median, "mad_raw": mad,
        })
    return pd.DataFrame(columns), pd.DataFrame(audit)


def _eligible_columns(panel):
    required = [*KEYS, "eligible", *EXPANDED_IDS, *(f"{factor}__applicable" for factor in EXPANDED_IDS)]
    if absent := set(required).difference(panel.columns):
        raise ValueError(f"V5 feature panel is missing required columns: {sorted(absent)}")
    reasons = [f"{factor}__missing_reason" for factor in EXPANDED_IDS if f"{factor}__missing_reason" in panel]
    return required + reasons


def prepare_features(panel, cfg, run_dir):
    """Persist a month-partitioned training transform and missingness audit."""
    columns = _eligible_columns(panel)
    cache = get_cache_context(cfg, stage="v5_prepared")
    implementation = file_digest(__file__)
    output = Path(run_dir) / "models"
    paths, counts, diagnostics = {}, {}, []
    for number, date in enumerate(panel.months, 1):
        source_sha = file_digest(panel.paths[date])
        key = f"{implementation}/{date:%Y-%m}/{source_sha}"
        frame = cache.load_frame(f"{key}/data")
        stats = cache.load_frame(f"{key}/statistics") if frame is not None else None
        if frame is None or stats is None:
            raw = panel.read(date, columns, eligible_only=True)
            frame, stats = _prepare_month(raw, date, cfg.get("preprocessing", {}))
            if cache.enabled:
                cache.save_frame(f"{key}/data", frame)
                cache.save_frame(f"{key}/statistics", stats)
        paths[date] = write_month_partition(output / "prepared", date, frame)
        counts[date] = len(frame)
        diagnostics.append(stats)
        if number == 1 or number % 12 == 0 or number == len(panel.months):
            print(f"V5 preprocessing {number}/{len(panel.months)} through {date.date()}", flush=True)
    prepared = MonthlyPanel(paths, counts)
    atomic_json(output / "prepared_panel_manifest.json", prepared.manifest())
    if diagnostics:
        pd.concat(diagnostics, ignore_index=True).to_csv(output / "preprocessing_audit.csv", index=False)
    return prepared


def _indexed_cohorts(cohorts):
    required = {
        "formation_date", "target_entry_at", "target_exit_at", "label_available_at",
        "passed", "outcome_coverage", "n_original", "n_per_extreme_class", "gate_reason",
    }
    if absent := required.difference(cohorts.columns):
        raise ValueError(f"V5 outcome cohort audit is missing columns: {sorted(absent)}")
    life = cohorts[list(sorted(required))].copy()
    for field in ("formation_date", "target_entry_at", "target_exit_at", "label_available_at"):
        life[field] = pd.to_datetime(life[field], errors="raise")
    return life.set_index(life["formation_date"].dt.to_period("M"), verify_integrity=True).sort_index()


def _training_window(life, formation, count, threshold):
    cutoff = formation + pd.Timedelta(hours=16)
    # A cohort formed in t-2 exits at the first open of month t. A formation
    # in t-1 still has its scheduled exit in month t+1.
    expected = pd.period_range(end=formation.to_period("M") - 2, periods=count, freq="M")
    selected = life.reindex(expected)
    missing = selected["formation_date"].isna()
    if missing.any():
        return selected, "missing_consecutive_cohorts", ", ".join(expected[missing.to_numpy()].astype(str))
    chronological = (
        selected["target_entry_at"].gt(selected["formation_date"])
        & selected["target_exit_at"].gt(selected["target_entry_at"])
        & selected["target_exit_at"].le(cutoff)
    )
    if not chronological.all():
        return selected, "cohorts_not_calendar_mature", ", ".join(expected[~chronological.to_numpy()].astype(str))
    ready = selected["passed"].eq(True) & selected["outcome_coverage"].ge(threshold - 1e-12)
    if not ready.all():
        failures = selected.loc[~ready, ["outcome_coverage", "gate_reason"]]
        return selected, "cohort_gate_failure", "; ".join(
            f"{month} ({row.outcome_coverage:.2%}): {row.gate_reason}" for month, row in failures.iterrows()
        )
    causal = selected["label_available_at"].ge(selected["target_exit_at"]) & selected["label_available_at"].le(cutoff)
    if not causal.all():
        return selected, "labels_not_yet_available", ", ".join(expected[~causal.to_numpy()].astype(str))
    return selected, "", ""


def _training_partition(prepared, labels, cohort):
    date = cohort["formation_date"]
    current = prepared.read(date, eligible_only=True)
    fields = [*KEYS, "label", "label_available_at", "target_entry_at", "target_exit_at", "forward_return"]
    outcomes = labels.read(date, fields).sort_values("ts_code", kind="stable").reset_index(drop=True)
    if (len(current) != int(cohort["n_original"]) or not outcomes[KEYS].astype(str).equals(current[KEYS].astype(str))):
        raise ValueError(f"V5 feature and label identities differ on {date.date()}")
    observed = current[[f"{factor}__observed" for factor in EXPANDED_IDS]].sum(axis=0).to_numpy()
    applicable = current[[f"{factor}__applicable" for factor in EXPANDED_IDS]].sum(axis=0).to_numpy()
    labeled = outcomes["label"].notna()
    rows = outcomes.loc[labeled]
    counts = rows["label"].value_counts()
    count = int(cohort["n_per_extreme_class"])
    if set(counts.index) != {0, 1} or not counts.eq(count).all():
        raise ValueError(f"V5 extreme labels disagree with the cohort audit on {date.date()}")
    if not (rows["target_entry_at"].eq(cohort["target_entry_at"]).all()
            and rows["target_exit_at"].eq(cohort["target_exit_at"]).all()
            and rows["label_available_at"].ge(rows["target_exit_at"]).all()
            and rows["label_available_at"].le(cohort["label_available_at"]).all()
            and np.isfinite(rows["forward_return"].to_numpy(dtype=float)).all()):
        raise ValueError(f"V5 labeled rows have invalid outcome timing or returns on {date.date()}")
    sample = current.loc[labeled, ["formation_date", *_columns(EXPANDED_IDS)]].copy()
    sample["label"] = rows["label"].astype(np.int8)
    return sample, observed, applicable


def _admission_rows(arm, date, pool, observed, applicable, threshold):
    audit, admitted = [], []
    for factor, n_observed, n_applicable in zip(EXPANDED_IDS, observed, applicable, strict=True):
        if factor not in pool:
            continue
        coverage = n_observed / n_applicable if n_applicable else np.nan
        keep = bool(n_applicable and coverage >= threshold)
        audit.append([date, arm, factor, int(n_applicable), int(n_observed), coverage, True, keep,
                      "" if keep else "insufficient_observed_training_coverage"])
        if keep:
            admitted.append(factor)
    if pool == EXPANDED_IDS:
        audit.append([date, arm, "F41", None, 0, np.nan, False, False, "unqualified_dividend_event_source"])
    return admitted, pd.DataFrame(audit, columns=ADMISSION_COLUMNS)


def _score_fit(train, current, admitted, select, settings):
    y = train["label"].to_numpy(dtype=np.int8)
    seed = int(settings["random_state"])
    leaf = settings["min_samples_leaf"]
    choices = admitted
    importance = pd.DataFrame(columns=IMPORTANCE_COLUMNS[2:])
    x = train[_columns(admitted)].to_numpy(dtype=np.float32)
    if select:
        rf1 = _forest(settings, seed, leaf, stage=1)
        rf1.fit(x, y)
        importance, choices, _, _ = _oob_importance(
            rf1, x, y, train["formation_date"].to_numpy(), admitted, settings, seed
        )
        del rf1
        x = train[_columns(choices)].to_numpy(dtype=np.float32)
    rf2 = _forest(settings, seed, leaf, stage=2)
    rf2.fit(x, y)
    scores = current[KEYS].copy()
    scores["score"] = (_positive_probability(rf2, current[_columns(choices)].to_numpy(dtype=np.float32))
                       if len(current) else np.empty(0, dtype=float))
    if not np.isfinite(scores["score"]).all() or not scores["score"].between(0, 1).all():
        raise ValueError("V5 RF2 produced invalid stock scores")
    return scores, choices, importance


def _empty_scores():
    return pd.DataFrame({
        "formation_date": pd.Series(dtype="datetime64[ns]"),
        "ts_code": pd.Series(dtype="string"), "index_code": pd.Series(dtype="string"),
        "score": pd.Series(dtype=float),
    })


def _training_fingerprint(window, formation, prepared_hashes, label_hashes, settings):
    dates = window["formation_date"].tolist()
    qualified = {
        "current": [formation, prepared_hashes[formation]],
        "training": [(date, prepared_hashes[date], label_hashes[date]) for date in dates],
        "settings": settings,
    }
    return sha256(json.dumps(qualified, sort_keys=True, default=str).encode()).hexdigest()


def run_models(panel, labels, cohorts, cfg, run_dir, prepared=None):
    """Fit four arms on the same causal cohort windows and publish monthly scores."""
    settings = _settings(cfg)
    if prepared is None:
        prepared = prepare_features(panel, cfg, run_dir)
    life = _indexed_cohorts(cohorts)
    if (not panel.months.equals(prepared.months) or not panel.months.equals(labels.months)
            or not panel.months.equals(pd.DatetimeIndex(life["formation_date"], name="formation_date"))):
        raise ValueError("V5 feature, prepared, label and cohort calendars must agree")
    cfg_run = cfg.get("run", {})
    formations = panel.months
    if cfg_run.get("start_date"):
        first_signal_month = pd.Timestamp(cfg_run["start_date"]).to_period("M") - 1
        formations = formations[formations.to_period("M") >= first_signal_month]
    if cfg_run.get("end_date"):
        formations = formations[formations <= pd.Timestamp(cfg_run["end_date"])]
    if formations.empty:
        raise ValueError("No V5 formation dates fall in the configured strategy interval")

    model_root = Path(run_dir) / "models"
    model_root.mkdir(parents=True, exist_ok=True)
    cache = get_cache_context(cfg, stage="v5_refits")
    implementation = file_digest(__file__)
    prepared_hashes = {date: file_digest(path) for date, path in prepared.paths.items()}
    label_hashes = {date: file_digest(path) for date, path in labels.paths.items()}
    paths = {arm: {} for arm in ARMS}
    counts = {arm: {} for arm in ARMS}
    refit_records, admission_records, importance_records = [], [], []

    @lru_cache(maxsize=int(settings["training_months"]))
    def training_month(date):
        return _training_partition(prepared, labels, life.loc[date.to_period("M")])

    for number, date in enumerate(formations, 1):
        window, reason, details = _training_window(
            life, date, int(settings["training_months"]), float(settings["exploratory_cohort_coverage"]),
        )
        expected_dates = window["formation_date"].dropna().tolist()
        latest_available = window["label_available_at"].max()
        if not reason and prepared.row_counts[date] == 0:
            reason = "no_eligible_current_stocks"
        if not reason:
            required_rows = int(window["n_original"].sum())
            guard_working_memory(cfg, max(1, required_rows) * len(EXPANDED_IDS) * 2 * 4 * 4, "V5 rolling RF fit")
            partitions = [training_month(month) for month in expected_dates]
            observed = np.sum([partition[1] for partition in partitions], axis=0)
            applicable = np.sum([partition[2] for partition in partitions], axis=0)
            train = pd.concat([partition[0] for partition in partitions], ignore_index=True)
            current = prepared.read(date, eligible_only=True)
            identity = _training_fingerprint(window, date, prepared_hashes, label_hashes, settings)
            del partitions
        print(f"V5 formation {number}/{len(formations)} {date.date()}: {reason or 'causal window ready'}", flush=True)

        monthly_refits = []
        for arm, (pool, select) in ARMS.items():
            admitted, choices = [], []
            scores = _empty_scores()
            status, failure = "training_unavailable", reason
            resumed = False
            if not reason:
                admitted, audit = _admission_rows(
                    arm, date, pool, observed, applicable, float(settings["minimum_training_factor_coverage"]),
                )
                admission_records.append(audit)
                if len(admitted) < int(settings["minimum_admitted_factors"]):
                    failure = "insufficient_admitted_factors"
                else:
                    print(f"  {arm}, {len(train):,} labeled rows, {len(admitted)} admitted factors", flush=True)
                    key = f"{implementation}/{date:%Y-%m}/{arm}/{identity}"
                    saved_choices = cache.load_json(f"{key}/selected")
                    saved_scores = cache.load_frame(f"{key}/scores") if saved_choices is not None else None
                    saved_importance = cache.load_frame(f"{key}/importance") if saved_scores is not None and select else None
                    if saved_scores is not None and (saved_importance is not None or not select):
                        scores, choices, importance = saved_scores, saved_choices, saved_importance
                        resumed = True
                    else:
                        scores, choices, importance = _score_fit(train, current, admitted, select, settings)
                        if cache.enabled:
                            cache.save_frame(f"{key}/scores", scores)
                            if select:
                                cache.save_frame(f"{key}/importance", importance)
                            cache.save_json(f"{key}/selected", choices)
                    same_keys = scores[KEYS].astype(str).equals(current[KEYS].astype(str))
                    if (not same_keys or not choices or not set(choices).issubset(admitted)
                            or not scores["score"].between(0, 1).all()):
                        raise ValueError(f"Invalid V5 scores or checkpoint on {date.date()} in {arm}")
                    if select:
                        importance_records.append(importance.assign(formation_date=date, arm=arm))
                    status = "fresh_fit"
            paths[arm][date] = write_month_partition(model_root / "predictions" / arm, date, scores[SCORE_COLUMNS])
            counts[arm][date] = len(scores)
            selection_json = json.dumps(list(choices))
            monthly_refits.append({
                "formation_date": date, "arm": arm, "fit_date": date if status == "fresh_fit" else pd.NaT,
                "status": status, "reason": failure, "details": details, "restored_from_checkpoint": resumed,
                "train_months_json": json.dumps([str(month.date()) for month in expected_dates]),
                "n_labeled_training_rows": len(train) if not reason else 0,
                "latest_training_label_available_at": latest_available,
                "n_scored": len(scores), "admitted_factors": json.dumps(admitted),
                "selected_factors": selection_json, "selected_feature_ids": selection_json,
            })
        refit_records.extend(monthly_refits)
        pd.DataFrame(refit_records).to_csv(model_root / "refit_audit.csv", index=False)
        if not reason:
            del train, current

    predictions = {arm: MonthlyPanel(paths[arm], counts[arm], SCORE_COLUMNS) for arm in ARMS}
    for arm, scores in predictions.items():
        atomic_json(model_root / "predictions" / arm / "manifest.json", scores.manifest())
    refits = pd.DataFrame.from_records(refit_records)
    admission = (pd.concat(admission_records, ignore_index=True) if admission_records
                 else pd.DataFrame(columns=ADMISSION_COLUMNS))
    importance = (pd.concat(importance_records, ignore_index=True) if importance_records
                  else pd.DataFrame(columns=IMPORTANCE_COLUMNS))
    admission.to_parquet(model_root / "feature_admission.parquet", index=False)
    importance.to_parquet(model_root / "feature_importance.parquet", index=False)
    return {"predictions": predictions, "refits": refits, "admission": admission, "importance": importance}
