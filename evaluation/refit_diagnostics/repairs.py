"""Point-in-time signal repairs for a failed rolling RF label-coverage gate."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core import models as rf
from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest, get_cache_context


REPAIR_ARMS = ("A0", "A1", "A2", "A3")
GATE_ERROR = "ValueError: One or more mandatory recent cohorts fail the label gate:"
FORECAST_FIELDS = ["formation_date", "ts_code", "index_code"]
SCORE_FIELDS = ["score", "score_all_features"]


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_dates(dates):
    return json.dumps([str(pd.Timestamp(date).date()) for date in dates])


def _prepare_cohort_metadata(cohorts):
    table = cohorts.copy()
    for column in ("formation_date", "target_exit_at", "label_available_at"):
        table[column] = pd.to_datetime(table[column], errors="raise")
    if table["formation_date"].isna().any() or table["formation_date"].duplicated().any():
        raise ValueError("Training cohort dates must be populated and unique")
    return table.sort_values("formation_date")


def _coverage_only(reason):
    pieces = str(reason).split("; ")
    return bool(pieces) and all(piece.startswith("outcome_coverage_") for piece in pieces)


def _mandatory_window(cohorts, formation, count):
    cutoff = pd.Timestamp(formation).normalize() + pd.Timedelta(hours=16)
    mature = cohorts.loc[cohorts["target_exit_at"].le(cutoff)]
    window = mature.tail(count)
    periods = pd.PeriodIndex(window["formation_date"], freq="M").asi8
    calendar_ok = len(window) == count and np.all(np.diff(periods) == 1)
    return cutoff, mature, window, bool(calendar_ok)


def _known_at(table, cutoff):
    return table["label_available_at"].notna() & table["label_available_at"].le(cutoff)


def _repair_months(cohorts, formation, count, min_months, extension):
    """Select training cohorts only after the original coverage-only branch."""
    cutoff, mature, mandatory, calendar_ok = _mandatory_window(cohorts, formation, count)
    if not calendar_ok:
        raise ValueError("The required mature calendar window is incomplete")
    rejected = mandatory.loc[~mandatory["passed"]]
    if rejected.empty or not rejected["gate_reason"].map(_coverage_only).all():
        raise ValueError("The mandatory window does not have a coverage-only failure")
    good = mandatory.loc[mandatory["passed"]]
    if not _known_at(good, cutoff).all():
        raise ValueError("A retained mandatory cohort has unavailable labels")
    if len(good) < min_months:
        return {"A2": None, "A3": None, "rejected": rejected["formation_date"].tolist(),
                "training_unavailable": f"Only {len(good)} valid mandatory cohorts meet minimum {min_months}"}
    first = mandatory["formation_date"].iloc[0]
    older = mature.loc[mature["formation_date"].lt(first)
                       & mature["formation_date"].dt.to_period("M").ge(first.to_period("M") - extension)
                       & mature["passed"] & _known_at(mature, cutoff)]
    replacements = older["formation_date"].tail(len(rejected)).tolist()
    keep = good["formation_date"].tolist()
    extended = [*replacements, *keep] if len(replacements) == len(rejected) else None
    return {"A2": keep, "A3": extended, "rejected": rejected["formation_date"].tolist(),
            "training_unavailable": "Earlier valid window cannot meet its predeclared bound"}


def _score_current(model, current, use_control):
    """Score finite prepared predictors and keep incomplete current rows explicit."""
    selected = rf._columns(model["selected_factors"])
    admitted = rf._columns(model["admitted_factors"]) if use_control else []
    required = list(dict.fromkeys([*selected, *admitted]))
    if not selected or not set(required).issubset(current.columns):
        raise ValueError("Current prepared factors do not match the stored RF schema")
    if use_control and (not admitted or model["rf2_all_features"] is None):
        raise ValueError("The matched all-feature scoring forest is missing")
    matrix = current[required].to_numpy(dtype=np.float32)
    valid = np.isfinite(matrix).all(axis=1)
    # Original within-month preprocessing deliberately imputes permitted raw
    # values and records missing flags. Missing prepared inputs stay unscored.
    scores = current[FORECAST_FIELDS].copy()
    scores["score"] = np.nan
    scores["score_all_features"] = np.nan
    if valid.any():
        eligible = current.loc[valid]
        scores.loc[valid, "score"] = rf._positive_probability(
            model["rf2"], eligible[selected].to_numpy(dtype=np.float32))
        if use_control:
            scores.loc[valid, "score_all_features"] = rf._positive_probability(
                model["rf2_all_features"], eligible[admitted].to_numpy(dtype=np.float32))
        checked = SCORE_FIELDS if use_control else SCORE_FIELDS[:1]
        if not np.isfinite(scores.loc[valid, checked]).all().all():
            raise ValueError("The fitted RF produced nonfinite probabilities")
    return scores, int(valid.sum())


def _training_frames(inputs, settings, cfg, cohorts, months, fit_date, leaf, minimum_rows, preflight):
    rf._rf_memory_preflight(inputs["prepared"], cohorts, months, settings, cfg, leaf, preflight)
    all_rows, labeled = rf._labeled_rows(inputs["prepared"], inputs["labels"], months, fit_date)
    per_class = labeled.groupby(["formation_date", "label"]).size()
    if (len(per_class) != 2 * len(months)
            or set(labeled["label"].unique()) != {0, 1}
            or per_class.min() < settings["minimum_extreme_class"]):
        raise ValueError("A retained cohort lacks the minimum size for both extreme classes")
    if len(labeled) < minimum_rows:
        raise ValueError(f"Only {len(labeled)} training rows meet the cutoff, below {minimum_rows}")
    return all_rows, labeled


def _fit_repair(inputs, settings, cfg, cohorts, months, fit_date, leaf, minimum_rows, preflight):
    all_rows, labeled = _training_frames(
        inputs, settings, cfg, cohorts, months, fit_date, leaf, minimum_rows, preflight)
    fitted = rf._fit_pair(all_rows, labeled, settings, settings["random_state"], leaf)
    scoring_keys = ("rf2", "rf2_all_features", "admitted_factors", "selected_factors")
    evidence = {
        "train_months_json": _json_dates(months),
        "training_labeled_rows": len(labeled),
        "training_eligible_rows": len(all_rows),
        "max_training_label_available_at": labeled["label_available_at"].max(),
        "training_matrix_sha256": fitted["training_matrix_sha256"],
        "min_samples_leaf": leaf,
        "n_admitted_factors": len(fitted["admitted_factors"]),
        "n_selected_factors": len(fitted["selected_factors"]),
    }
    return {key: fitted[key] for key in scoring_keys}, evidence


def _compare_checkpoint(model, prepared, prediction, date, use_control):
    current = prepared.read(date, eligible_only=True).sort_values("ts_code", kind="stable")
    regenerated, count = _score_current(model, current, use_control)
    fields = SCORE_FIELDS if use_control else SCORE_FIELDS[:1]
    expected = prediction.loc[prediction["formation_date"].eq(date), ["ts_code", *fields]]
    regenerated = regenerated[["ts_code", *fields]]
    if (count != len(expected) or len(expected) != len(regenerated)
            or set(expected["ts_code"]) != set(regenerated["ts_code"])):
        raise ValueError(f"Checkpoint scoreable universe differs from the archive on {date.date()}")
    matched = regenerated.merge(expected, on="ts_code", suffixes=("", "_archived"), validate="one_to_one")
    maximum_errors = {}
    for field in fields:
        actual = matched[field].to_numpy()
        archived = matched[f"{field}_archived"].to_numpy()
        if not np.isfinite(archived).all() or not np.array_equal(actual, archived):
            raise ValueError(f"Checkpoint replay differs from frozen {field} on {date.date()}")
        maximum_errors[f"max_absolute_error_{field}"] = float(np.max(np.abs(actual - archived)))
    return {"model_fit_formation": date, "archived_score_parity": True, "rows": count, **maximum_errors}


def _original_model(inputs, settings, cfg, cohorts, prior, minimum_rows, folder, prediction):
    """Verify the local V1 checkpoint or reconstruct the original fit deterministically."""
    fit_date = pd.Timestamp(prior["model_fit_formation"])
    if fit_date != pd.Timestamp(prior["formation_date"]):
        raise ValueError("A1 expects an archived successful new fit under the monthly source cadence")
    months = [pd.Timestamp(month) for month in json.loads(prior["train_months_json"])]
    if months != rf._training_months(cohorts, fit_date, settings["training_months"]):
        raise ValueError("The archived training list differs from the original mature-window selector")
    cutoff = fit_date.normalize() + pd.Timedelta(hours=16)
    if pd.isna(prior["max_training_label_available_at"]) or prior["max_training_label_available_at"] > cutoff:
        raise ValueError("A1 model checkpoint has an unavailable training label at its original fit")
    source = Path(inputs["alpha_source_run"])
    fit_metadata_file = source / "models" / "refits" / f"{fit_date:%Y%m%d}" / "fitted_model_metadata.json"
    metadata = _read_json(fit_metadata_file)
    if metadata["training_matrix_sha256"] != prior["training_matrix_sha256"]:
        raise ValueError("Source fitted-model metadata does not match the archived refit")
    cache = Path(inputs["alpha_source_cache"])
    model_root = cache / "models" / "refits"
    slot = model_root / f"{fit_date:%Y%m%d}"
    checkpoint = slot / "model_state.joblib"
    evidence = {key: prior[key] for key in (
        "train_months_json", "training_labeled_rows", "training_eligible_rows",
        "max_training_label_available_at", "training_matrix_sha256", "min_samples_leaf",
        "n_admitted_factors", "n_selected_factors",
    )}
    if checkpoint.is_file():
        marker = _read_json(model_root / f"{fit_date:%Y%m%d}.complete.json")
        state = _read_json(slot / "state.json")
        record = state["record"]
        if (marker["status"] != "complete" or marker["identity"] != cache.name
                or pd.Timestamp(marker["metadata"]["model_fit_formation"]) != fit_date
                or state["model_state_key"] != f"refits/{fit_date:%Y%m%d}/model_state"
                or record["status"] != "success"
                or pd.Timestamp(record["model_fit_formation"]) != fit_date
                or record["configuration_sha256"] != prior["configuration_sha256"]
                or record["training_matrix_sha256"] != prior["training_matrix_sha256"]):
            raise ValueError(f"Stored checkpoint provenance disagrees with the frozen refit for {fit_date.date()}")
        model = joblib.load(checkpoint)  # Only the qualified local frozen run's fitted state.
        evidence["model_artifact"] = str(checkpoint)
        evidence["model_artifact_sha256"] = file_digest(checkpoint)
    else:
        model, rebuilt = _fit_repair(
            inputs, settings, cfg, cohorts, months, fit_date, int(prior["min_samples_leaf"]),
            minimum_rows, folder / f"A1_{fit_date:%Y%m%d}.json")
        if rebuilt["training_matrix_sha256"] != prior["training_matrix_sha256"]:
            raise ValueError("The reconstructed original RF used a different training matrix")
        evidence["model_artifact"] = "reconstructed_with_original_fit_and_archived_training_months"
    for field in ("admitted_factors", "selected_factors"):
        if list(model[field]) != metadata[field]:
            raise ValueError(f"Archived forest factor order disagrees with the original {field}")
    check = _compare_checkpoint(model, inputs["prepared"], prediction, fit_date, settings["fit_all_features_control"])
    check.update(model_artifact=evidence["model_artifact"],
                 model_artifact_sha256=evidence.get("model_artifact_sha256"))
    return model, evidence, check


def _apply_scores(predictions, date, scores, model_fit):
    current = predictions.loc[predictions["formation_date"].eq(date)].copy()
    if (len(current) != len(scores) or set(current["ts_code"]) != set(scores["ts_code"])
            or not scores["formation_date"].eq(date).all() or scores["ts_code"].duplicated().any()):
        raise ValueError(f"Repair score identities differ from the frozen eligible universe on {date.date()}")
    scores = scores.set_index("ts_code")
    if not current["ts_code"].map(scores["index_code"]).eq(current["index_code"]).all():
        raise ValueError(f"Repair industry identifiers differ from the frozen prediction pool on {date.date()}")
    for name in SCORE_FIELDS:
        predictions.loc[current.index, name] = current["ts_code"].map(scores[name]).to_numpy()
    predictions.loc[current.index, "model_success"] = current["ts_code"].map(scores["score"]).notna().to_numpy()
    accepted = current.index[predictions.loc[current.index, "model_success"].to_numpy()]
    predictions.loc[accepted, "model_fit_formation"] = model_fit


def _gate_sensitivity(cohorts, attempts, count):
    rows = []
    for item in attempts.itertuples(index=False):
        cutoff, _, window, calendar_ok = _mandatory_window(cohorts, item.formation_date, count)
        noncoverage_failure = (~window["passed"]) & ~window["gate_reason"].map(_coverage_only)
        for threshold in (0.90, 0.95, 0.975):
            failed = noncoverage_failure | window["outcome_coverage"].add(1e-12).lt(threshold)
            gate = calendar_ok and not failed.any() and _known_at(window, cutoff).all()
            rows.append({"arm": "A4", "formation_date": item.formation_date,
                         "original_refit_success": bool(item.success), "coverage_threshold": threshold,
                         "gate_would_pass": gate, "calendar_mature_window_valid": calendar_ok,
                         "mandatory_months": _json_dates(window["formation_date"]),
                         "gate_failed_months": _json_dates(window.loc[failed, "formation_date"]),
                         "lowest_mandatory_coverage": window["outcome_coverage"].min(),
                         "threshold_test_only": True})
    return pd.DataFrame(rows)


def _outage_ic(arm, date, scores, labels):
    outcomes = labels.read(date, columns=["ts_code", "forward_return", "return_status",
                                          "target_entry_at", "target_exit_at"])
    matched = scores.merge(outcomes, on="ts_code", how="left", validate="one_to_one")
    scored = matched["score"].notna()
    observed = scored & matched["forward_return"].notna()
    exact = observed & matched["return_status"].eq("exact_adjusted_open_proxy")

    def spearman(use):
        ranks = matched.loc[use, ["score", "forward_return"]].rank()
        return ranks["score"].corr(ranks["forward_return"]) if len(ranks) > 1 else np.nan

    return {"arm": arm, "formation_date": date, "eligible_rows": len(matched),
            "scored_rows": int(scored.sum()), "observed_matches": int(observed.sum()),
            "exact_open_matches": int(exact.sum()), "raw_rank_ic": spearman(observed),
            "raw_rank_ic_exact_open": spearman(exact),
            "target_entry_at": matched["target_entry_at"].max(), "target_exit_at": matched["target_exit_at"].max()}


def _repaired_scores(inputs, settings, cfg, cohorts, months, date, current, minimum_rows, preflight, cache, arm):
    """Checkpoint validated scores for each expensive policy refit."""
    key = f"{arm}/{date:%Y%m%d}"
    state = cache.load_json(f"{key}/result")
    if state is not None:
        scores = cache.load_frame(f"{key}/scores")
        if scores is None:
            raise RuntimeError(f"Completed repair checkpoint has no scores for {arm} on {date.date()}")
        training = state["training"]
        training["max_training_label_available_at"] = pd.Timestamp(training["max_training_label_available_at"])
        if training["train_months_json"] != _json_dates(months):
            raise RuntimeError(f"Completed repair checkpoint has different cohorts for {arm} on {date.date()}")
        return scores, int(scores["score"].notna().sum()), training
    fitted, training = _fit_repair(
        inputs, settings, cfg, cohorts, months, date, int(settings["min_samples_leaf"]), minimum_rows, preflight)
    scores, count = _score_current(fitted, current, settings["fit_all_features_control"])
    if training["max_training_label_available_at"] > date + pd.Timedelta(hours=16):
        raise AssertionError("Repair training used a label before it was available")
    if cache.enabled:
        cache.save_frame(f"{key}/scores", scores)
        cache.save_json(f"{key}/result", {"training": training})
    return scores, count, training


def _settings(cfg):
    original = rf._settings(cfg)
    window = int(original["training_months"])
    options = cfg.get("refit_diagnostic", {})
    minimum = int(options.get("valid_cohort_min_months", window - 1))
    extension = int(options.get("earlier_extension_max_months", 12))
    age = options.get("last_good_max_age_months")
    lower_bound = minimum * 2 * int(original["minimum_extreme_class"])
    rows = int(options.get("valid_cohort_min_labeled_rows", lower_bound))
    if (not 1 <= minimum < window or extension < 1 or rows < lower_bound
            or (age is not None and (not isinstance(age, int) or isinstance(age, bool) or age < 1))):
        raise ValueError("Invalid repair window, class sample, or last-good age setting")
    if rf._strict(cfg) or original["retrain_every_months"] != 1 or original["tune_leaf_sizes"]:
        raise ValueError("The repair comparison expects the original exploratory monthly fixed-leaf model")
    return original, window, minimum, extension, age, rows


def _age_in_months(formation, fit_date):
    return formation.to_period("M").ordinal - fit_date.to_period("M").ordinal


def _a1_allowed(formation, prior, age_limit):
    if prior is None:
        return False
    fit = pd.Timestamp(prior["model_fit_formation"])
    age = _age_in_months(formation, fit)
    return fit < formation and (age_limit is None or age <= age_limit)


def _policy_validation():
    """Deterministic policy and tradability checks without training a forest."""
    from portfolio_execution.equity_simulator.core.portfolio import _tradability

    dates = pd.date_range("2014-01-31", periods=13, freq="ME")
    cohorts = pd.DataFrame({"formation_date": dates, "target_exit_at": dates + pd.Timedelta(days=5),
                            "label_available_at": dates + pd.Timedelta(days=5), "passed": True,
                            "outcome_coverage": 1.0, "gate_reason": ""})
    formation = dates[-1] + pd.Timedelta(days=10)
    good_window = rf._training_months(cohorts, formation, 12)
    cohorts.loc[2, ["passed", "outcome_coverage", "gate_reason"]] = [
        False, 2016 / 2136, "outcome_coverage_0.9438_below_0.9500"]
    try:
        rf._training_months(cohorts, formation, 12)
    except ValueError as exc:
        baseline_failed = "mandatory recent cohorts fail the label gate" in str(exc)
    else:
        baseline_failed = False
    chosen = _repair_months(cohorts, formation, 12, 11, 12)
    prior = {"model_fit_formation": pd.Timestamp("2015-07-31")}

    class IdentityModel:
        classes_ = np.array([0, 1])

        def predict_proba(self, values):
            return np.column_stack((1 - values[:, 0], values[:, 0]))

    current = pd.DataFrame({"formation_date": [formation, formation], "ts_code": ["A", "B"],
                            "index_code": ["X", "X"], "F01": [0.7, np.nan], "F01__missing": [0, 1]})
    model = {"selected_factors": ["F01"], "rf2": IdentityModel()}
    scores, n = _score_current(model, current, use_control=False)
    trade_arrays = {
        "open": np.array([[10.0, np.nan, 10.0]]), "raw_open": np.array([[10.0, np.nan, 10.0]]),
        "suspended": np.array([[True, False, False]]), "upper": np.array([[11.0, 11.0, 10.0]]),
        "lower": np.array([[9.0, 9.0, 9.0]]),
    }
    allowed, reasons = _tradability(np.arange(3), 0, "buy", trade_arrays, np.zeros(3, dtype=bool), 1e-12)
    pre_recovery = not _a1_allowed(pd.Timestamp("2016-08-31"), prior, age_limit=12)
    recovery = rf._training_months(cohorts.loc[cohorts["passed"]], formation, 1) == [dates[-1]]
    tests = {
        "valid_unchanged_window": good_window == dates[1:].tolist(),
        "coverage_failure_2016_over_2136": baseline_failed and np.isclose(2016 / 2136, .9438202247191011),
        "one_bad_cohort_A2_omits_A3_extends": (len(chosen["A2"]) == 11 and len(chosen["A3"]) == 12
                                              and chosen["A3"][0] == dates[0] and dates[2] not in chosen["A3"]),
        "consecutive_A1_failures_and_model_age": (
            _a1_allowed(pd.Timestamp("2015-08-31"), prior, age_limit=1)
            and not _a1_allowed(pd.Timestamp("2015-09-30"), prior, age_limit=1)
            and _a1_allowed(pd.Timestamp("2015-09-30"), prior, age_limit=None)
            and not _a1_allowed(pd.Timestamp("2015-06-30"), prior, age_limit=None)),
        "missing_prepared_predictor_is_unscored": n == 1 and np.isclose(scores["score"].iloc[0], 0.7)
                                                   and pd.isna(scores["score"].iloc[1]),
        "original_execution_checks_suspension_missing_open_and_limit": (
            not allowed.any() and reasons.tolist() == ["explicit_suspension", "no_exact_open", "opening_upper_limit"]),
        "successful_gate_recovers_after_outage": pre_recovery and recovery,
    }
    result = pd.DataFrame([{"test": name, "passed": bool(passed)} for name, passed in tests.items()])
    if not result["passed"].all():
        raise AssertionError(f"Repair functional checks failed: {result.loc[~result['passed'], 'test'].tolist()}")
    return result


def _fresh_record(archived, arm, date, state):
    return {"arm": arm, "formation_date": date, "original_refit_success": bool(archived["success"]),
            "original_error": archived.get("error"), "policy_state": state,
            "success": bool(archived["success"]), "n_predictions": int(archived["n_predictions"]),
            "model_fit_formation": archived["model_fit_formation"],
            "model_age_months": (_age_in_months(date, pd.Timestamp(archived["model_fit_formation"]))
                                 if pd.notna(archived["model_fit_formation"]) else np.nan),
            "training_matrix_sha256": archived.get("training_matrix_sha256"),
            "train_months_json": archived.get("train_months_json"),
            "max_training_label_available_at": archived.get("max_training_label_available_at"),
            "qualification_reason": "", "changed_signal": False}


def run_repairs(inputs, cfg, run_dir):
    """Build comparable A0–A3 signals over the saved monthly formation history."""
    root = Path(run_dir)
    folder = root / "04_counterfactual_replays" / "signal_repair"
    validation = root / "05_validation"
    folder.mkdir(parents=True, exist_ok=True)
    validation.mkdir(parents=True, exist_ok=True)
    functional_checks = _policy_validation()
    functional_checks.to_csv(validation / "signal_policy_functional_tests.csv", index=False)
    settings, window, minimum, extension, age_limit, minimum_rows = _settings(cfg)
    cache = get_cache_context(deepcopy(cfg), stage="refit_policy_scores")
    arms = REPAIR_ARMS if cfg["refit_diagnostic"].get("fit_cohort_alternatives", True) else REPAIR_ARMS[:2]
    cohorts = _prepare_cohort_metadata(inputs["cohorts"])
    alpha = inputs["alpha"]
    original_predictions = alpha["predictions"]
    original_audit = alpha["refit_audit"].sort_values("formation_date")
    if original_audit["formation_date"].duplicated().any():
        raise ValueError("Frozen refit audit contains duplicate formation dates")
    model_fields = list(original_audit.columns)
    signals = {
        arm: {"panel": alpha["panel"],
              "predictions": original_predictions if arm == "A0" else original_predictions.copy(),
              "refit_audit": original_audit if arm == "A0" else original_audit.copy().set_index("formation_date", drop=False)}
        for arm in arms
    }
    audit_rows, parity_rows, ic_rows = [], [], []
    prior, active_last_good = None, None
    for archived in original_audit.to_dict("records"):
        date = pd.Timestamp(archived["formation_date"])
        known_at = date + pd.Timedelta(hours=16)
        original_ok = bool(archived["success"])
        trigger = not original_ok and str(archived.get("error", "")).startswith(GATE_ERROR)
        state = "frozen_success" if original_ok else "original_failure"
        records = {arm: _fresh_record(archived, arm, date, state) for arm in arms}
        if original_ok:
            prior, active_last_good = archived, None
        if trigger:
            chosen = _repair_months(cohorts, date, window, minimum, extension)
            current = inputs["prepared"].read(date, eligible_only=True).sort_values("ts_code", kind="stable")
            records["A0"]["rejected_mandatory_cohorts"] = _json_dates(chosen["rejected"])
            for arm in arms[1:]:
                record = records[arm]
                record.update(policy_state="fallback_unavailable",
                              rejected_mandatory_cohorts=_json_dates(chosen["rejected"]),
                              current_eligible_rows=len(current))
                if arm == "A1":
                    if not _a1_allowed(date, prior, age_limit):
                        record["qualification_reason"] = "No dated last-good fit within the model-age rule"
                        continue
                    if active_last_good is None:
                        active_last_good = _original_model(
                            inputs, settings, cfg, cohorts, prior, minimum_rows, folder, original_predictions)
                        parity_rows.append(active_last_good[2])
                    model, training, _ = active_last_good
                    fit_date = pd.Timestamp(prior["model_fit_formation"])
                    policy = "last_good_rf_current_features"
                    scores, count = _score_current(model, current, settings["fit_all_features_control"])
                else:
                    months = chosen[arm]
                    if months is None:
                        record["qualification_reason"] = chosen["training_unavailable"]
                        continue
                    fit_date = date
                    try:
                        scores, count, training = _repaired_scores(
                            inputs, settings, cfg, cohorts, months, date, current, minimum_rows,
                            folder / f"{arm}_{date:%Y%m%d}.json", cache, arm)
                    except ValueError as exc:
                        record["qualification_reason"] = f"RF validation or training rejected: {exc}"
                        continue
                    policy = "valid_mandatory_cohorts" if arm == "A2" else "nearest_earlier_valid_extension"
                if training["max_training_label_available_at"] > fit_date + pd.Timedelta(hours=16) or fit_date > date:
                    raise AssertionError("Repair would use an unavailable label or a later model")
                record.update(**training, current_invalid_prepared_rows=len(current) - count)
                if not count:
                    record["qualification_reason"] = "No current eligible rows match the finite RF feature schema"
                    continue
                _apply_scores(signals[arm]["predictions"], date, scores, fit_date)
                updates = {key: value for key, value in training.items() if key in model_fields}
                updates.update(success=True, status=policy, error=None, n_predictions=count, model_fit_formation=fit_date)
                for key, value in updates.items():
                    signals[arm]["refit_audit"].at[date, key] = value
                record.update(policy_state=policy, success=True, changed_signal=True, n_predictions=count,
                              model_fit_formation=fit_date, model_age_months=_age_in_months(date, fit_date))
                ic_rows.append(_outage_ic(arm, date, scores, inputs["labels"]))
        for record in records.values():
            record["formation_information_cutoff"] = known_at
            record["coverage_repair_eligible"] = trigger
            record["previous_frozen_fit"] = prior["model_fit_formation"] if prior else pd.NaT
            audit_rows.append(record)

    normal_dates = original_audit.loc[original_audit["success"], "formation_date"]
    unchanged = original_predictions["formation_date"].isin(normal_dates)
    for arm in arms[1:]:
        alpha_result = signals[arm]
        alpha_result["refit_audit"] = alpha_result["refit_audit"].reset_index(drop=True)
        pd.testing.assert_frame_equal(alpha_result["predictions"].loc[unchanged], original_predictions.loc[unchanged])

    signal_audit = pd.DataFrame(audit_rows)
    gate_sensitivity = _gate_sensitivity(cohorts, original_audit, window)
    score_validation = pd.DataFrame(parity_rows)
    rank_ic = pd.DataFrame(ic_rows)
    signal_audit.to_csv(folder / "repair_signal_audit.csv", index=False)
    gate_sensitivity.to_csv(folder / "A4_gate_sensitivity.csv", index=False)
    rank_ic.to_csv(folder / "repair_outage_rank_ic.csv", index=False)
    score_validation.to_csv(validation / "archived_score_parity.csv", index=False)
    atomic_json(folder / "signal_policy.json", {
        "arms": {"A0": "frozen original", "A1": "last frozen successful forest on current features",
                 "A2": "drop failed coverage-only mandatory months",
                 "A3": "fill A2 exclusions from nearest earlier eligible months",
                 "A4": "hypothetical gate only, fixed observed outcomes and all other gate rules"},
        "configuration": {"last_good_max_age_months": age_limit, "valid_cohort_min_months": minimum,
                          "valid_cohort_min_labeled_rows": minimum_rows, "earlier_extension_max_months": extension,
                          "evaluated_signal_arms": list(arms),
                          "minimum_extreme_class_per_cohort": settings["minimum_extreme_class"],
                          "seed": settings["random_state"], "failed_fit_leaf_size": settings["min_samples_leaf"]},
        "normal_months": "All archived successful formation scores are reused exactly. No repaired forest flows into later original fits.",
        "features": "Frozen prepared features and original formation eligibility. Permitted imputation and missing flags are unchanged.",
        "outcomes": "A2/A3 use the original saved binary labels and require matured availability. Unresolved outcomes are excluded without fabrication.",
        "A4_limit": "Alternative gates are reported without relabeling or fitting, so a hypothetical pass does not imply a tradable prediction.",
        "ranking": "Outage Rank IC uses the original next-open holding horizons as a post-score diagnostic. Exact adjusted opens are shown separately.",
    })
    return {"signals": signals, "signal_audit": signal_audit, "gate_sensitivity": gate_sensitivity,
            "score_validation": score_validation, "policy_validation": functional_checks, "outage_rank_ic": rank_ic}
