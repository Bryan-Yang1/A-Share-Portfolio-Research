"""Replay monthly RF scoring decisions using verified V2 models and causal V4 fits."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from portfolio_execution.equity_simulator.core import models as rf
from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest, get_cache_context
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel, write_month_partition
from evaluation.refit_diagnostics.repairs import _compare_checkpoint, _score_current

from .cohort_selector import build_inner_folds
from .model_state import (
    FRESH_FIT, LAST_GOOD_CURRENT_FEATURES, MODEL_UNAVAILABLE, SYSTEM_ERROR,
    ModelSystemError, ScoringCheckpoint, TrainingIdentity,
    read_verified_forest, resolve_fallback, training_information, write_forest,
)


_GATE_ERROR = "ValueError: One or more mandatory recent cohorts fail the label gate:"
_SCORE_FIELDS = ["score", "score_all_features"]
_KEY_FIELDS = ["formation_date", "ts_code", "index_code"]
_TARGET_INPUTS = [*_KEY_FIELDS, *_SCORE_FIELDS, "model_success", "model_fit_formation"]


class UntrainableSelection(ValueError):
    """An expected training sample quality failure before either forest is fit."""


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _frozen_hashes(cfg):
    return {str(Path(item["path"]).resolve()): item["sha256"]
            for item in cfg.get("v4_source_manifest", {}).values()}


def _digest(path, frozen_hashes):
    actual = file_digest(path)
    expected = frozen_hashes.get(str(Path(path).resolve()))
    if expected is not None and actual != expected:
        raise ModelSystemError(f"Frozen RF artifact changed: {path}")
    return actual


def _forest_config(settings):
    # The frozen audit uses this exact settings digest. The fitted leaf was
    # fixed in V2, and its chosen value is checked when importing metadata.
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()


def _archive_checkpoint(inputs, archived, settings, frozen_hashes):
    date = pd.Timestamp(archived["formation_date"])
    fit_date = pd.Timestamp(archived["model_fit_formation"])
    if fit_date != date:
        raise ModelSystemError(f"Expected archived monthly new fit on {date.date()}")
    source = Path(inputs["alpha_source_run"]) / "models" / "refits" / f"{fit_date:%Y%m%d}"
    metadata_path = source / "fitted_model_metadata.json"
    _digest(metadata_path, frozen_hashes)
    metadata = _json(metadata_path)
    months = tuple(pd.Timestamp(value) for value in metadata["training_months"])
    latest = pd.Timestamp(metadata["max_training_label_available_at"])
    if (pd.Timestamp(metadata["formation_date"]) != fit_date
            or metadata["configuration_sha256"] != archived["configuration_sha256"]
            or metadata["configuration_sha256"] != _forest_config(settings)
            or metadata["training_matrix_sha256"] != archived["training_matrix_sha256"]
            or latest != pd.Timestamp(archived["max_training_label_available_at"])
            or metadata["min_samples_leaf"] != settings["min_samples_leaf"]
            or tuple(json.loads(archived["train_months_json"])) != tuple(metadata["training_months"])
            or int(archived["n_admitted_factors"]) != len(metadata["admitted_factors"])
            or int(archived["n_selected_factors"]) != len(metadata["selected_factors"])):
        raise ModelSystemError(f"Archived RF metadata disagrees with the frozen audit on {date.date()}")
    effective, _ = training_information(date, latest)
    path = (Path(inputs["alpha_source_cache"]) / "models" / "refits" / f"{fit_date:%Y%m%d}" / "model_state.joblib")
    return ScoringCheckpoint(
        TrainingIdentity(months, metadata["training_matrix_sha256"], metadata["configuration_sha256"]),
        fit_date, latest, effective, path, frozen_hashes.get(str(path.resolve())),
        tuple(metadata["admitted_factors"]), tuple(metadata["selected_factors"]), "archived_v2",
    )


def _qualified_forest(checkpoint, inputs, originals, settings, frozen_hashes, parity):
    if checkpoint.origin != "archived_v2":
        return read_verified_forest(checkpoint)
    date = checkpoint.fit_date
    root, refit = checkpoint.path.parent.parent, checkpoint.path.parent
    marker_path = root / f"{refit.name}.complete.json"
    state_path = refit / "state.json"
    state_marker_path = refit / "state.complete.json"
    for path in (marker_path, state_path, state_marker_path):
        _digest(path, frozen_hashes)
    marker, state = _json(marker_path), _json(state_path)
    state_marker = _json(state_marker_path)
    record = state["record"]
    if (marker["status"] != "complete" or marker["identity"] != Path(inputs["alpha_source_cache"]).name
            or state_marker["status"] != "complete" or state_marker["identity"] != marker["identity"]
            or state_marker["metadata"]["sha256"] != file_digest(state_path)
            or pd.Timestamp(marker["metadata"]["model_fit_formation"]) != date
            or state["model_state_key"] != f"refits/{date:%Y%m%d}/model_state"
            or record["status"] != "success"
            or pd.Timestamp(record["model_fit_formation"]) != date
            or record["configuration_sha256"] != checkpoint.identity.fitting_sha256
            or record["training_matrix_sha256"] != checkpoint.identity.matrix_sha256
            or pd.Timestamp(record["max_training_label_available_at"]) != checkpoint.latest_label_at):
        raise ModelSystemError(f"Archived scoring checkpoint has inconsistent provenance on {date.date()}")
    checksum = checkpoint.artifact_sha256 or file_digest(checkpoint.path)
    model = read_verified_forest(checkpoint, checksum)
    if date not in parity:
        check = _compare_checkpoint(model, inputs["prepared"], originals, date, settings["fit_all_features_control"])
        parity[date] = {**check, "model_artifact_sha256": checksum, "model_artifact": str(checkpoint.path)}
    return model


def _inner_diagnostics(inputs, selection, settings, cfg, fit_dir, due):
    folds, audit = build_inner_folds(inputs["cohorts"], selection, settings)
    # V2 leaf tuning is disabled; the original cadence controls the diagnostic
    # fits, while every new training window gets the fold eligibility trace.
    records = []
    leaf = int(settings["min_samples_leaf"])
    for i, (validation_date, months) in enumerate(folds):
        row = {"validation_formation_date": validation_date,
               "training_months": json.dumps([str(date.date()) for date in months]),
               "status": "deferred_original_cadence"}
        if due:
            rf._rf_memory_preflight(inputs["prepared"], inputs["cohorts"], list(months), settings, cfg, leaf,
                                    fit_dir / f"memory_preflight_inner_{validation_date:%Y%m%d}.json",
                                    validation_month=validation_date)
            all_rows, train = _causal_training_rows(inputs, months, validation_date, settings)
            keys = ["formation_date", "ts_code"]
            validation = inputs["prepared"].read(validation_date, eligible_only=True).merge(
                inputs["labels"].read(validation_date, columns=[*keys, "label", "target_entry_at"]),
                on=keys, how="left", validate="one_to_one",
            ).dropna(subset=["label"])
            if train["target_exit_at"].max() > validation["target_entry_at"].min():
                raise ModelSystemError("Training labels overlap the held-out inner fold")
            if validation["label"].nunique() != 2:
                row.update(status="skipped", reason="validation_missing_extreme_class")
            else:
                fitted = rf._fit_pair(all_rows, train, settings, settings["random_state"] + i * 1009, leaf)
                values = validation[rf._columns(fitted["selected_factors"])].to_numpy(dtype=np.float32)
                scores = rf._positive_probability(fitted["rf2"], values)
                label = validation["label"].astype(int)
                row.update(status="success", auc=roc_auc_score(label, scores),
                           balanced_accuracy=balanced_accuracy_score(label, scores >= .5),
                           max_training_label_available_at=train["label_available_at"].max(),
                           n_training=len(train), n_validation=len(validation))
                del fitted
            del all_rows, train, validation
            gc.collect()
        records.append(row)
    return audit, records


def _causal_training_rows(inputs, months, formation, settings):
    all_rows, labeled = rf._labeled_rows(inputs["prepared"], inputs["labels"], list(months), formation)
    cutoff = formation.normalize() + pd.Timedelta(hours=16)
    entry = pd.to_datetime(labeled["target_entry_at"])
    exit_at = pd.to_datetime(labeled["target_exit_at"])
    available = pd.to_datetime(labeled["label_available_at"])
    if (not (entry.gt(labeled["formation_date"]) & entry.le(exit_at)
             & exit_at.le(available) & available.le(cutoff)).all()
            or not np.isfinite(labeled["forward_return"]).all()):
        raise ModelSystemError("Training row has incomplete, unresolved or noncausal outcome evidence")
    metadata = inputs["cohorts"].set_index("formation_date").loc[list(months)]
    class_sizes = labeled.groupby(["formation_date", "label"], observed=True).size().unstack(fill_value=0)
    class_sizes = class_sizes.reindex(metadata.index, fill_value=0)
    if (set(class_sizes.columns) != {0, 1} or not class_sizes.eq(metadata["n_per_extreme_class"], axis=0).all().all()
            or not all_rows.groupby("formation_date").size().reindex(metadata.index).eq(metadata["n_original"]).all()
            or not labeled.groupby("formation_date")["label_available_at"].max()
            .reindex(metadata.index).eq(metadata["label_available_at"]).all()):
        raise ModelSystemError("Training rows disagree with archived cohort population, classes or availability")
    if class_sizes.min().min() < settings["minimum_extreme_class"]:
        raise UntrainableSelection("insufficient_valid_training_rows_or_extreme_classes")
    return all_rows, labeled


def _materialize_training(inputs, months, formation, settings, cfg, preflight):
    rf._rf_memory_preflight(inputs["prepared"], inputs["cohorts"], list(months), settings, cfg,
                            settings["min_samples_leaf"], preflight)
    all_rows, labeled = _causal_training_rows(inputs, months, formation, settings)
    if len(labeled) < cfg["v4"]["minimum_labeled_rows"]:
        raise UntrainableSelection("insufficient_valid_training_rows_or_extreme_classes")
    try:
        admitted, _ = rf._admit_features(all_rows, settings)
    except ValueError as exc:
        # This helper raises ValueError only when the original minimum number
        # of finite/applicable training factors is not admitted.
        if "factors meet training coverage" not in str(exc):
            raise
        raise UntrainableSelection("insufficient_factor_coverage") from exc
    inputs_matrix = labeled[rf._columns(admitted)].to_numpy(dtype=np.float32)
    if not np.isfinite(inputs_matrix).all():
        raise ModelSystemError("Nonfinite values in the original prepared training schema")
    digest = hashlib.sha256()
    for values in (inputs_matrix, labeled["label"].to_numpy(dtype=int), rf._class_month_weights(labeled)):
        digest.update(memoryview(np.ascontiguousarray(values)).cast("B"))
    return all_rows, labeled, digest.hexdigest()


def _checkpoint_from_state(state, path, identity, formation):
    if (state["training_identity_sha256"] != identity.sha256
            or state["training_matrix_sha256"] != identity.matrix_sha256
            or state["fitting_sha256"] != identity.fitting_sha256
            or pd.Timestamp(state["fit_date"]) != formation):
        raise ModelSystemError(f"V4 checkpoint state disagrees with selected training on {formation.date()}")
    latest = pd.Timestamp(state["latest_training_label_available_at"])
    effective, _ = training_information(formation, latest)
    return ScoringCheckpoint(identity, formation, latest, effective, path, state["model_artifact_sha256"],
                             tuple(state["admitted_factors"]), tuple(state["selected_factors"]), "v4_fit")


def _fit_checkpoint(inputs, selection, formation, settings, cfg, cache, fit_dir, due):
    fit_dir.mkdir(parents=True, exist_ok=True)
    months = selection.selected_months
    all_rows, labeled, matrix_hash = _materialize_training(
        inputs, months, formation, settings, cfg, fit_dir / "memory_preflight_outer.json")
    identity = TrainingIdentity(months, matrix_hash, _forest_config(settings))
    latest = labeled["label_available_at"].max()
    key = f"fits/{formation:%Y%m%d}/{identity.sha256}"
    artifact = cache.path(f"{key}/scoring", ".joblib")
    state_key = f"{key}/state"
    state = cache.load_json(state_key)
    if state is None and cache.enabled and cache.path(state_key, ".complete.json").exists():
        raise ModelSystemError(f"Invalid completed V4 checkpoint state for {formation.date()}")
    if state is not None:
        checkpoint = _checkpoint_from_state(state, artifact, identity, formation)
        if checkpoint.latest_label_at != latest:
            raise ModelSystemError("V4 checkpoint training-label timestamp disagrees with the current evidence")
        for name in ("inner_fold_qualification", "inner_chronological_validation",
                     "genuine_oob_factor_importance", "training_factor_admission"):
            evidence = cache.load_frame(f"{key}/{name}")
            if evidence is None:
                raise ModelSystemError(f"Missing completed V4 {name} for {formation.date()}")
            evidence.to_csv(fit_dir / f"{name}.csv", index=False)
        atomic_json(fit_dir / "fitted_model_metadata.json", state)
        return checkpoint, read_verified_forest(checkpoint), state
    if due:
        # Inner fitting must not overlap retention of the outer training frame.
        del all_rows, labeled
        gc.collect()
    folds, inner = _inner_diagnostics(inputs, selection, settings, cfg, fit_dir, due)
    if due:
        all_rows, labeled, reread_hash = _materialize_training(
            inputs, months, formation, settings, cfg, fit_dir / "memory_preflight_outer.json")
        if reread_hash != matrix_hash:
            raise ModelSystemError("Training matrix changed during inner validation")
    trained = rf._fit_pair(all_rows, labeled, settings, settings["random_state"], int(settings["min_samples_leaf"]))
    if trained["training_matrix_sha256"] != matrix_hash:
        raise ModelSystemError("Original fitting helper returned a different labeled training matrix")
    for name, evidence in {
        "inner_fold_qualification": pd.DataFrame(folds), "inner_chronological_validation": pd.DataFrame(inner),
        "genuine_oob_factor_importance": trained["importance"], "training_factor_admission": trained["admission"],
    }.items():
        evidence.to_csv(fit_dir / f"{name}.csv", index=False)
        cache.save_frame(f"{key}/{name}", evidence)
    state = {
        "fit_date": formation, "training_identity_sha256": identity.sha256,
        "training_matrix_sha256": matrix_hash, "fitting_sha256": identity.fitting_sha256,
        "training_labeled_rows": len(labeled), "training_eligible_rows": len(all_rows),
        "selected_factors": trained["selected_factors"], "admitted_factors": trained["admitted_factors"],
        "latest_training_label_available_at": latest,
        "model_artifact_sha256": write_forest(artifact, trained), "model_artifact": str(artifact),
    }
    checkpoint = _checkpoint_from_state(state, artifact, identity, formation)
    cache.save_json(state_key, state)
    atomic_json(fit_dir / "fitted_model_metadata.json", state)
    # RF1 and its OOB inputs are training diagnostics. A1 only needs the two
    # RF2 forests and their immutable ordered feature lists.
    model = {key: trained[key] for key in ("rf2", "rf2_all_features", "admitted_factors", "selected_factors")}
    return checkpoint, model, state


def _score(month, model, checkpoint, original, settings):
    if month.duplicated(["formation_date", "ts_code"]).any():
        raise ModelSystemError("Duplicate identities in the current prepared features")
    current, count = _score_current(model, month, settings["fit_all_features_control"])
    if not current[_KEY_FIELDS].reset_index(drop=True).equals(original[_KEY_FIELDS].reset_index(drop=True)):
        raise ModelSystemError("Current scoring universe differs from dated V2 eligibility or membership")
    scored = original.copy()
    scored[_SCORE_FIELDS] = current[_SCORE_FIELDS].to_numpy()
    valid = scored["score"].notna()
    scored["model_success"] = valid
    scored["model_fit_formation"] = pd.NaT
    scored.loc[valid, "model_fit_formation"] = checkpoint.fit_date
    permuted = [column for column in scored if column.startswith("score_permuted_")]
    scored[permuted] = np.nan
    if count and settings["prediction_group_permutation"]:
        formation = current["formation_date"].iloc[0]
        seed = int(settings["random_state"]) + int(formation.strftime("%Y%m"))
        # Permutations exchange donors across the full eligible current month.
        # Ineligible input rows must never become donors or get a score.
        for name, values in rf._group_permuted_scores(
                model["rf2"], month.loc[valid.to_numpy()], model["selected_factors"], seed).items():
            scored.loc[valid, name] = values
    return scored, count


def _model_record(arm, date, selection, status, reason, count, eligible, checkpoint=None, repeated=False):
    effective, age = (pd.NaT, None) if checkpoint is None else training_information(
        date, checkpoint.latest_label_at, checkpoint.effective_information_date, True)
    return {
        "arm": arm, "formation_date": date, "scoring_date": date,
        "causal_cutoff": selection.causal_cutoff,
        "cohort_policy": selection.policy, "cohort_status": selection.status,
        "cohort_reason": selection.reason, "training_window_hash": selection.training_window_hash,
        "model_status": status, "fallback_reason": reason,
        "model_authorizes_rf_orders": status in {FRESH_FIT, LAST_GOOD_CURRENT_FEATURES} and count > 0,
        "n_scored_stocks": count, "n_current_eligible": eligible,
        "score_coverage": count / eligible if eligible else np.nan,
        "fit_date": checkpoint.fit_date if checkpoint else pd.NaT,
        "newest_training_cohort_date": checkpoint.identity.months[-1] if checkpoint else pd.NaT,
        "latest_training_label_available_at": checkpoint.latest_label_at if checkpoint else pd.NaT,
        "effective_information_date": effective, "effective_age_months": age,
        "training_matrix_sha256": checkpoint.identity.matrix_sha256 if checkpoint else None,
        "training_identity_sha256": checkpoint.identity.sha256 if checkpoint else None,
        "model_artifact": str(checkpoint.path) if checkpoint else None,
        "model_artifact_sha256": checkpoint.artifact_sha256 if checkpoint else None,
        "selected_factors": json.dumps(checkpoint.selected_factors) if checkpoint else None,
        "admitted_factors": json.dumps(checkpoint.admitted_factors) if checkpoint else None,
        "model_origin": checkpoint.origin if checkpoint else None,
        "repeated_training_information": repeated,
    }


def _qualification_frame(archive_checks, checkpoint_checks):
    return pd.DataFrame([
        *(dict(row, check="frozen_v2_month") for row in archive_checks),
        *(dict(row, check="scoring_checkpoint_reproduction") for row in checkpoint_checks.values()),
    ])


def run_training(inputs, cfg, run_dir, cohorts_plan):
    """Return matched RF signals and write monthly states, partitions and checksums."""
    settings = rf._settings(cfg)
    if settings["tune_leaf_sizes"] or settings["retrain_every_months"] != 1 or not settings["fit_all_features_control"]:
        raise ValueError("V4 uses the original monthly fixed-leaf RF with its all-feature control")
    root = Path(run_dir)
    folder, audits = root / "predictions", root / "audits"
    folder.mkdir(parents=True, exist_ok=True)
    audits.mkdir(parents=True, exist_ok=True)
    cache = get_cache_context(deepcopy(cfg), "v4_scoring_checkpoints")
    frozen_hashes = _frozen_hashes(cfg)
    originals = inputs["alpha"]["predictions"]
    archived = inputs["alpha"]["refit_audit"].sort_values("formation_date")
    by_date = originals.groupby("formation_date", sort=False)
    arms = cfg["v4"]["arms"]
    previous = dict.fromkeys(arms)
    records, archive_checks, parity = [], [], {}
    paths = {arm: {} for arm in arms}
    counts = {arm: {} for arm in arms}
    changed = {arm: {} for arm in arms}
    fit_number = 0
    for old in archived.to_dict("records"):
        date = pd.Timestamp(old["formation_date"])
        original = (by_date.get_group(date).sort_values("ts_code").reset_index(drop=True)
                    if date in by_date.groups else originals.iloc[:0].copy())
        try:
            scored_count = int(np.isfinite(original["score"]).sum())
            if (scored_count != int(old["n_predictions"])
                    or len(original) != int(old["n_current_eligible"])
                    or not np.array_equal(np.isfinite(original["score"]), original["model_success"].to_numpy())):
                raise ModelSystemError(f"Frozen scores differ from the refit audit on {date.date()}")
            archived_checkpoint = _archive_checkpoint(inputs, old, settings, frozen_hashes) if old["success"] else None
            coverage_failure = str(old.get("error", "")).startswith(_GATE_ERROR)
            if not old["success"] and not coverage_failure and old["status"] != "skipped_no_eligible":
                raise ModelSystemError(f"Original RF failed outside the approved cohort-coverage branch: {old['error']}")
            archived_forecasts = Path(inputs["alpha_source_run"]) / "models" / "refits" / f"{date:%Y%m%d}" / "forecasts.parquet"
            if archived_forecasts.is_file():
                monthly_archive = pd.read_parquet(archived_forecasts).sort_values("ts_code").reset_index(drop=True)
                pd.testing.assert_frame_equal(monthly_archive, original, check_dtype=False, check_exact=True)
            elif frozen_hashes:
                raise ModelSystemError(f"Missing archived date-level forecast evidence on {date.date()}")
            archive_checks.append({"formation_date": date, "model_fit_formation": old["model_fit_formation"],
                                   "archived_score_parity": True, "rows": len(original),
                                   "n_scored_stocks": scored_count, "monthly_artifact_compared": archived_forecasts.is_file()})
            if archived_checkpoint:
                reference_model = _qualified_forest(archived_checkpoint, inputs, originals, settings, frozen_hashes, parity)
                del reference_model
                archived_checkpoint = replace(
                    archived_checkpoint, artifact_sha256=parity[date]["model_artifact_sha256"])
        except Exception as exc:
            for arm, policy in arms.items():
                selection = cohorts_plan[(date, policy["cohort_policy"])]
                records.append(_model_record(arm, date, selection, SYSTEM_ERROR,
                                             f"{type(exc).__name__}: {exc}", 0, len(original)))
            pd.DataFrame(records).to_csv(audits / "model_state_audit.csv", index=False)
            _qualification_frame(archive_checks, parity).to_csv(audits / "score_parity.csv", index=False)
            raise
        fresh_models, scoring_results, loaded = {}, {}, {}

        def load_fallback(checkpoint):
            if checkpoint.path not in loaded:
                loaded[checkpoint.path] = _qualified_forest(checkpoint, inputs, originals, settings, frozen_hashes, parity)
            return loaded[checkpoint.path]

        pending = {}
        current = None
        diag_every = int(settings["inner_diagnostics_every_refits"])
        due = diag_every > 0 and fit_number % diag_every == 0
        fit_number += int(old["n_current_eligible"] > 0)
        for arm, policy in arms.items():
            selection = cohorts_plan[(date, policy["cohort_policy"])]
            checkpoint, reason, repeat = None, "", False
            scored, count, status = original, int(old["n_predictions"]), MODEL_UNAVAILABLE
            try:
                if archived_checkpoint is not None:
                    if selection.status != "READY" or selection.selected_months != archived_checkpoint.identity.months:
                        raise ModelSystemError("V4 selection diverges from the original successful V2 window")
                    checkpoint, status = archived_checkpoint, FRESH_FIT
                elif coverage_failure:
                    if selection.status == "READY":
                        if current is None:
                            current = inputs["prepared"].read(date, eligible_only=True).sort_values("ts_code").reset_index(drop=True)
                        months_key = selection.selected_months
                        if months_key not in fresh_models:
                            try:
                                fit_dir = root / "models" / policy["cohort_policy"] / f"{date:%Y%m%d}"
                                fresh_models[months_key] = _fit_checkpoint(inputs, selection, date, settings, cfg,
                                                                           cache, fit_dir, due)
                            except UntrainableSelection as quality:
                                fresh_models[months_key] = str(quality)
                        fit = fresh_models[months_key]
                        if isinstance(fit, str):
                            reason = fit
                        else:
                            checkpoint, model, _ = fit
                            status = FRESH_FIT
                    if checkpoint is None:
                        old_checkpoint = previous[arm]
                        limit = policy.get("max_age_months")
                        if policy["model_fallback"] == "none":
                            model, refusal = None, "fallback_disabled"
                        else:
                            model, refusal = resolve_fallback(
                                date, old_checkpoint, limit, recoverable=selection.recoverable, load_forest=load_fallback)
                        if model is not None:
                            checkpoint = old_checkpoint
                            status = LAST_GOOD_CURRENT_FEATURES
                            reason = reason or selection.reason
                        else:
                            detail = reason or selection.reason
                            reason = ";".join(filter(None, [detail, refusal]))
                    if checkpoint is not None:
                        if current is None:
                            current = inputs["prepared"].read(date, eligible_only=True).sort_values("ts_code").reset_index(drop=True)
                        key = (checkpoint.identity.sha256, checkpoint.fit_date)
                        if key not in scoring_results:
                            scored_month, score_count = _score(current, model, checkpoint, original, settings)
                            scoring_results[key] = scored_month, score_count
                        scored, count = scoring_results[key]
                        if not count:
                            status, reason = MODEL_UNAVAILABLE, "no_current_rows_match_qualified_scoring_features"
                else:
                    reason = "no_originally_eligible_current_stocks"
                last = previous[arm]
                if checkpoint is not None and last is not None and status == FRESH_FIT:
                    repeat = checkpoint.identity == last.identity
                    if repeat:
                        training_information(date, checkpoint.latest_label_at, last.effective_information_date, True)
                if status == FRESH_FIT:
                    previous[arm] = checkpoint
                record = _model_record(arm, date, selection, status, reason, count, len(original), checkpoint, repeat)
            except Exception as exc:
                record = _model_record(arm, date, selection, SYSTEM_ERROR, f"{type(exc).__name__}: {exc}",
                                       0, len(original))
                records.append(record)
                pd.DataFrame(records).to_csv(audits / "model_state_audit.csv", index=False)
                _qualification_frame(archive_checks, parity).to_csv(audits / "score_parity.csv", index=False)
                raise
            records.append(record)
            if scored is original:
                partition_key = "frozen_v2"
            else:
                partition_key = f"qualified_{checkpoint.identity.sha256[:12]}_{checkpoint.fit_date:%Y%m%d}"
                changed[arm][date] = scored[_TARGET_INPUTS]
            if partition_key not in pending:
                pending[partition_key] = write_month_partition(folder / partition_key, date, scored)
            paths[arm][date], counts[arm][date] = pending[partition_key], len(scored)
        del fresh_models, loaded, scoring_results, current
        model = fit = None
        gc.collect()
    state = pd.DataFrame(records)
    state.to_csv(audits / "model_state_audit.csv", index=False)
    parity_frame = _qualification_frame(archive_checks, parity)
    parity_frame.to_csv(audits / "score_parity.csv", index=False)
    manifests, signals, forecasts_by_identity = {}, {}, {}
    partition_hashes = {}
    for arm, months in paths.items():
        panel = MonthlyPanel(months, counts[arm], originals.columns)
        manifest = panel.manifest()
        for info in manifest["partitions"]:
            path = info["path"]
            if path not in partition_hashes:
                partition_hashes[path] = file_digest(path)
            info["sha256"] = partition_hashes[path]
        manifests[arm] = folder / f"{arm}_manifest.json"
        atomic_json(manifests[arm], manifest)
        signature = tuple(paths[arm].values())
        if signature not in forecasts_by_identity:
            patches = changed[arm]
            forecasts_by_identity[signature] = (
                pd.concat([originals.loc[~originals["formation_date"].isin(patches), _TARGET_INPUTS],
                           *patches.values()], ignore_index=True) if patches else originals
            )
        refit = state.loc[state["arm"].eq(arm), ["formation_date", "model_authorizes_rf_orders", "model_status"]]
        refit = refit.rename(columns={"model_authorizes_rf_orders": "success", "model_status": "status"})
        signals[arm] = {"panel": inputs["alpha"]["panel"], "predictions": forecasts_by_identity[signature],
                        "refit_audit": refit.reset_index(drop=True)}
    return {"signals": signals, "model_state_audit": state, "state_audit": state,
            "score_parity": parity_frame, "prediction_manifests": manifests}
