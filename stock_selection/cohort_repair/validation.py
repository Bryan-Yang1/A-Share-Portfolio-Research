"""Deterministic V4 integrity checks and outcome-independent failure scenarios."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from portfolio_execution.equity_simulator.core.portfolio import _tradability
from portfolio_execution.equity_simulator.reference import _target_frame

from . import model_state
from .cohort_selector import (
    A0, A2, A3, READY, TRAINING_UNAVAILABLE, _select, build_inner_folds, prepare_cohort_table,
)
from .model_state import (
    FRESH_FIT, LAST_GOOD_CURRENT_FEATURES, MODEL_UNAVAILABLE, SYSTEM_ERROR,
    ModelSystemError, ScoringCheckpoint, TrainingIdentity, fallback_reason,
    read_verified_forest, resolve_fallback, training_information, write_forest,
)


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _expect(exception, operation):
    try:
        operation()
    except exception:
        return
    classes = exception if isinstance(exception, tuple) else (exception,)
    names = ", ".join(cls.__name__ for cls in classes)
    raise AssertionError(f"Expected {names} was not raised")


def _checkpoint(fit_date, latest_label, path=Path("simulated-checkpoint"), artifact_sha=None):
    dates = (pd.Timestamp(latest_label).normalize(),)
    info, _ = training_information(fit_date, latest_label)
    return ScoringCheckpoint(
        TrainingIdentity(dates, "matrix", "settings"), pd.Timestamp(fit_date), pd.Timestamp(latest_label),
        info, path, artifact_sha, ("F01",), ("F01",), "synthetic_validation",
    )


def _quote_test():
    assets = np.arange(5)
    prices = np.array([[10.0, np.nan, 10.0, 10.0, 10.0]])
    limits = np.array([[12.0, 12.0, 12.0, 10.0, 12.0]])
    suspensions = np.array([[False, False, True, False, False]])
    actual, reasons = _tradability(
        assets, 0, "buy", {"open": prices, "raw_open": prices, "upper": limits, "suspended": suspensions},
        np.array([False, False, False, False, True]), 1e-6,
    )
    _require(actual.tolist() == [True, False, False, False, False], "Original execution let an invalid quote fill")
    _require(reasons.tolist() == ["", "no_exact_open", "explicit_suspension", "opening_upper_limit",
                                    "on_or_after_delisting"], "Execution refusal reasons differ")
    from .replay import _fill_safety

    day = pd.Timestamp("2015-09-01")
    calendar, codes = pd.DatetimeIndex([day]), pd.Index(["stock"])
    arrays = {"open": np.array([[10.0]]), "raw_open": np.array([[10.0]]),
              "upper": np.array([[12.0]]), "lower": np.array([[8.0]]), "suspended": np.array([[False]])}
    trades = pd.DataFrame({
        "trade_date": [day], "ts_code": ["stock"], "side": ["buy"], "reference_open_hfq": [10.0],
        "notional_cny": [10.0], "adjusted_units": [1.0], "adv_cny_known_before_open": [1000.0],
        "capacity_asof": [day - pd.Timedelta(days=1)],
    })
    cfg = {"portfolio": {"liquidity_participation_cap": .01}, "execution": {"limit_tolerance": 1e-6}}
    _fill_safety(trades, {}, arrays, calendar, codes, cfg)
    _expect(AssertionError, lambda: _fill_safety(
        trades.assign(adv_cny_known_before_open=100.0), {}, arrays, calendar, codes, cfg))
    return "Exact opening quote, suspension, price-limit, delisting and pre-session capacity guards"


def _state_tests():
    last = _checkpoint("2015-07-31", "2015-07-01 09:30")
    august, september = pd.Timestamp("2015-08-31"), pd.Timestamp("2015-09-30")
    info, age = training_information(august, last.latest_label_at, last.effective_information_date, True)
    _require(info == last.effective_information_date and age == 1, "Equivalent refit reset information age")
    _require(fallback_reason(august, last, 1, recoverable=True) is None, "Age 1 should be permitted")
    for limit in (1, 2, 3):
        boundary = august + pd.offsets.MonthEnd(limit - 1)
        _require(fallback_reason(boundary, last, limit, recoverable=True) is None,
                 f"Declared cap {limit} rejected an in-age model")
        expired = boundary + pd.offsets.MonthEnd(1)
        _require(fallback_reason(expired, last, limit, recoverable=True) == "effective_information_age_exceeded",
                 f"Declared cap {limit} did not reject an out-of-age model")
    _require(fallback_reason(september, last, 3, recoverable=False) is not None, "Noncoverage error used fallback")
    _require(fallback_reason(september, None, 3, recoverable=True) is not None, "Absent model used fallback")
    _expect(ModelSystemError, lambda: training_information(august, "2015-09-01 09:30"))
    _expect(ModelSystemError, lambda: fallback_reason(last.fit_date, last, 3, recoverable=True))
    return "Same-input refit preserved information date and declared 1/2/3-month caps expired as specified"


def _system_tests():
    def resource_failure(*_args, **_kwargs):
        raise MemoryError("simulated RF resource exhaustion")

    compatible = SimpleNamespace(n_features_in_=2, classes_=(0, 1))
    incompatible = SimpleNamespace(n_features_in_=1, classes_=(0, 1))
    with TemporaryDirectory(prefix="rf-v4-validation-") as folder:
        path = Path(folder) / "test.joblib"
        model = {"rf2": compatible, "rf2_all_features": compatible,
                 "selected_factors": ("F01",), "admitted_factors": ("F01",)}
        checksum = write_forest(path, model)
        checkpoint = _checkpoint("2015-07-31", "2015-07-01", path, checksum)
        _require(read_verified_forest(checkpoint)["rf2"].n_features_in_ == 2, "Valid checkpoint did not load")
        def recover():
            return resolve_fallback("2015-08-31", checkpoint, 1, recoverable=True, load_forest=read_verified_forest)

        with patch.object(model_state.joblib, "load", side_effect=resource_failure):
            _expect((MemoryError, ModelSystemError), recover)
        path.write_bytes(path.read_bytes() + b"test")
        _expect(ModelSystemError, recover)
        checksum = write_forest(path, dict(model, rf2=incompatible))
        _expect(ModelSystemError, lambda: read_verified_forest(checkpoint, checksum))
        path.unlink()
        _expect(ModelSystemError, lambda: read_verified_forest(checkpoint))
    return "Absent, tampered, incompatible and resource-exhausted checkpoint paths fail explicitly"


def _current_feature_test():
    from .training import _score

    fit_date, scoring_date = pd.Timestamp("2015-07-31"), pd.Timestamp("2015-08-31")
    x = np.column_stack((np.repeat([0., 1.], 30), np.zeros(60)))
    forest = RandomForestClassifier(n_estimators=7, max_depth=3, random_state=42, n_jobs=1).fit(x, x[:, 0])
    model = {"rf2": forest, "rf2_all_features": forest, "selected_factors": ("F01",), "admitted_factors": ("F01",)}
    current = pd.DataFrame({"formation_date": scoring_date, "ts_code": ["A", "B"], "index_code": ["sector", "sector"],
                            "F01": [1., 0.], "F01__missing": [0., 0.]})
    archived = current[["formation_date", "ts_code", "index_code"]].assign(
        score=[0., 1.], score_all_features=[0., 1.], model_success=True, model_fit_formation=fit_date,
    )
    with TemporaryDirectory(prefix="rf-v4-fallback-") as folder:
        artifact = Path(folder) / "forest.joblib"
        checkpoint = _checkpoint(fit_date, "2015-07-01", artifact, write_forest(artifact, model))
        restored, refusal = resolve_fallback(scoring_date, checkpoint, 1, recoverable=True,
                                            load_forest=read_verified_forest)
        options = {"fit_all_features_control": True, "prediction_group_permutation": False}
        scores, count = _score(current, restored, checkpoint, archived, options)
        _require(refusal is None and count == len(current) and scores["score"].tolist() == [1., 0.],
                 "The qualified fallback did not score the current feature matrix")
        _expect(ValueError, lambda: _score(current.drop(columns="F01"), restored, checkpoint, archived, options))
        fallback, expired = resolve_fallback("2015-09-30", checkpoint, 1, recoverable=True,
                                             load_forest=lambda _: _require(False, "Expired checkpoint was loaded"))
        _require(fallback is None and expired == "effective_information_age_exceeded", "Expired forest was accepted")
    return "Production checkpoint verification and current-feature RF scoring, with schema and expiry refusal"


def _fixture_targets(formation, execute):
    names = [f"stock_{index:02d}" for index in range(25)]
    eligible = pd.DataFrame({"index_code": "Industry"}, index=pd.Index(names, name="ts_code"))
    targets = _target_frame([{
        "portfolio": "RF_BASE", "formation_date": formation, "execution_date": execute,
        "ts_code": name, "index_code": "Industry", "target_weight": .02,
        "score": .8, "score_source": "score",
    } for name in names])
    return targets, eligible


def _target_test():
    from .targets import authorize_target

    formation, execute = pd.Timestamp("2015-08-31"), pd.Timestamp("2015-09-01")
    targets, eligible = _fixture_targets(formation, execute)
    prior_formation = formation - pd.offsets.MonthEnd(1)
    prior, _ = _fixture_targets(prior_formation, prior_formation + pd.Timedelta(days=1))

    def authorize(model, policy, available, names, target=targets):
        return authorize_target(
            target, prior, names, model_status=model, rf_orders_authorized=available,
            target_budget="stock_only_full_target", unavailable_target_policy=policy,
            name_cap=.05, formation_date=formation, execution_date=execute,
        )

    fresh, fresh_status = authorize(FRESH_FIT, "sell_only", True, eligible)
    _require(fresh_status["stock_orders_authorized"] and np.isclose(fresh["target_weight"].sum(), 1),
             "Feasible fresh RF portfolio was not funded")
    fallback, status = authorize(LAST_GOOD_CURRENT_FEATURES, "sell_only", True, eligible)
    _require(status["target_source"] == "fallback_rf" and fallback["target_weight"].le(.05).all(),
             "Fallback RF provenance or cap did not hold")
    no_target, status = authorize(MODEL_UNAVAILABLE, "sell_only", False, eligible, _target_frame())
    _require(no_target.empty and not status["stock_orders_authorized"], "Unavailable RF granted sell-only buys")
    continuation, status = authorize(MODEL_UNAVAILABLE, "eligible_prior_targets", False, eligible, _target_frame())
    _require(status["stock_orders_authorized"] and np.isclose(continuation["target_weight"].sum(), 1)
             and status["target_source_formation_date"] == prior_formation
             and continuation["score"].isna().all(), "Independent contingency borrowed RF scores")
    new_eligible = eligible.rename(index=lambda code: f"new_{code}")
    universe, status = authorize(MODEL_UNAVAILABLE, "predeclared_eligible_stock_contingency",
                                 False, new_eligible, _target_frame())
    _require(status["target_source"] == "eligible_universe_contingency" and status["stock_orders_authorized"]
             and status["target_source_formation_date"] == formation and universe["score"].isna().all()
             and set(universe["ts_code"]) == set(new_eligible.index), "Universe contingency had stale stock identities")
    infeasible, status = authorize(MODEL_UNAVAILABLE, "eligible_prior_targets", False,
                                   eligible.iloc[:19], _target_frame())
    _require(infeasible.empty and not status["budget_feasible"] and not status["stock_orders_authorized"],
             "Infeasible budget exceeded the cap or authorized trading")
    try:
        target, status = authorize(SYSTEM_ERROR, "eligible_prior_targets", False, eligible, _target_frame())
    except (ModelSystemError, ValueError, RuntimeError):
        pass
    else:
        _require(target.empty and not status["stock_orders_authorized"], "System error authorized a buy")
    return "Fresh and fallback RF, independent target contingency, sell-only control and infeasible name cap"


def _inject_coverage(table, dates, threshold):
    table = table.copy()
    mask = table["formation_date"].isin(dates)
    coverage = threshold - .006
    table.loc[mask, "passed"] = False
    table.loc[mask, "outcome_coverage"] = coverage
    table.loc[mask, "n_per_extreme_class"] = 0
    table.loc[mask, "gate_reason"] = f"outcome_coverage_{coverage:.4f}_below_{threshold:.4f}"
    return table


def _selector_tests(table, cfg, archived):
    june = pd.Timestamp("2015-06-30")
    blocked = archived.loc[
        archived["formation_date"].between("2015-08-31", "2016-07-29"), "formation_date"].tolist()
    focus = table.set_index("formation_date").loc[june]
    _require(focus["n_resolved"] == 2016 and focus["n_original"] == 2136
             and np.isclose(focus["outcome_coverage"], 2016 / 2136), "Frozen June outcome gate is inconsistent")
    _require(len(blocked) == 12, "Frozen low-coverage window must contain twelve formations")
    notes = []
    for date in blocked:
        base, short, replacement = [_select(table, date, policy, cfg) for policy in (A0, A2, A3)]
        _require(base.status == TRAINING_UNAVAILABLE and base.rejected_months == (june,) and base.recoverable,
                 "A0 did not reproduce the archived June gate outage")
        _require(short.repaired and len(short.selected_months) == 11 and june not in short.selected_months,
                 "A2 failed to produce eleven causal months")
        _require(replacement.repaired and len(replacement.selected_months) == 12
                 and replacement.replacement_months[0] < base.mandatory_months[0],
                 "A3 failed to produce a causal earlier replacement")
        for selected in (short, replacement):
            required = table.set_index("formation_date").loc[list(selected.selected_months)]
            _require(required["passed"].all() and required["target_exit_at"].le(selected.causal_cutoff).all()
                     and required["label_available_at"].le(selected.causal_cutoff).all(),
                     "A repaired cohort was unavailable")
            _require(set(required.index).issubset(set(base.mandatory_months) | set(selected.replacement_months)),
                     "Repair drew training data from an unintended window")
            folds, audit = build_inner_folds(table, selected, cfg["models"])
            _require(folds and any(row["status"] == "skipped" for row in audit), "Inner folds omitted selection audit")
            for val, months in folds:
                train_rows = required.loc[list(months)]
                _require(train_rows["target_exit_at"].le(required.loc[val, "target_entry_at"]).all()
                         and train_rows["label_available_at"].le(val + pd.Timedelta(hours=16)).all(),
                         "Inner fold overlaps the held-out outcome interval")
        notes.append(replacement)
    _require(_select(table, "2016-08-31", A0, cfg).status == READY, "Original RF did not recover at boundary")
    first = notes[0]
    _require(first.selected_months == _select(table, "2015-07-31", A0, cfg).selected_months,
             "First A3 no longer repeats the July training set")
    return "Exact 2015 outcome denominator and 12 blocked A0 formations, verified A2/A3 windows and inner chronology"


def _selector_refusal_tests(table, cfg):
    formation, bad = pd.Timestamp("2015-08-31"), pd.Timestamp("2015-06-30")
    unavailable = table.copy()
    unavailable.loc[unavailable["formation_date"].eq(bad), "label_available_at"] = pd.Timestamp("2015-09-01 09:30")
    other_reason = table.copy()
    other_reason.loc[other_reason["formation_date"].eq(bad), "gate_reason"] = "bad_source_vintage"
    interior = pd.Timestamp("2015-05-29")
    missing = table.loc[~table["formation_date"].eq(interior)].copy()
    for modified, reason in (
        (unavailable, "mandatory_label_unavailable_at_cutoff"),
        (other_reason, "mandatory_noncoverage_failure"),
        (missing, "missing_mature_calendar_month"),
    ):
        for policy in (A0, A2, A3):
            outcome = _select(modified, formation, policy, cfg)
            _require(outcome.status == TRAINING_UNAVAILABLE and outcome.reason == reason and not outcome.recoverable,
                     f"Unsafe {policy} acceptance for {reason}")
    missing_latest = table.loc[~table["formation_date"].eq(bad)]
    _require(_select(missing_latest, formation, A0, cfg).status == READY,
             "A0 should reproduce its original backward window behavior")
    for policy in (A2, A3):
        outcome = _select(missing_latest, formation, policy, cfg)
        _require(outcome.reason == "missing_latest_mature_calendar_month" and not outcome.recoverable,
                 f"{policy} implicitly shifted its window after a missing latest cohort")
    return "Missing mandatory month, unavailable label timestamps, and noncoverage rejection fail visibly"


def run_failure_injection(cohorts, archived, cfg, run_dir):
    """Exercise dated coverage faults with archived outcomes left untouched."""
    from .targets import authorize_target

    table = prepare_cohort_table(cohorts)
    settings = cfg["v4"]
    seed = int(settings["injection_seed"])
    dates = archived.loc[
        archived["success"] & archived["formation_date"].between(settings["injection_start"], settings["injection_end"]),
        "formation_date"].sort_values().reset_index(drop=True)
    if len(dates) < 18:
        raise ValueError("Use a predeclared injection block with at least 18 healthy archived formations")
    generator = np.random.default_rng(seed)
    # Prespecified fault widths. Choose candidate cohorts through month order,
    # never stock or portfolio return, then leave the quality mask in place so
    # its full original 12-month effect and eventual recovery are visible.
    scenarios = []
    for width in (1, 3):
        position = int(generator.integers(2, len(dates) - 14))
        onset = dates.iloc[position]
        fault_months = tuple(
            _select(table, formation, A0, cfg).selected_months[-1]
            for formation in dates.iloc[position:position + width]
        )
        _require(len(set(fault_months)) == width, "Injection cohorts must mature in distinct healthy formations")
        modified = _inject_coverage(table, fault_months, cfg["models"]["exploratory_cohort_coverage"])
        for policy in (A0, A2, A3):
            for limit in (None, *settings["effective_max_age_months"]):
                previous_date = dates.iloc[position - 1]
                prior = _select(table, previous_date, A0, cfg)
                checkpoint = _checkpoint(previous_date, prior.label_available_max)
                prior_targets, _ = _fixture_targets(previous_date, previous_date + pd.Timedelta(days=1))
                states = []
                for formation in dates.iloc[position:position + 15]:
                    decision = _select(modified, formation, policy, cfg)
                    allowed = False
                    refusal = ""
                    if decision.status == READY:
                        state = FRESH_FIT
                        checkpoint = _checkpoint(formation, decision.label_available_max)
                        allowed = True
                    else:
                        refusal = fallback_reason(formation, checkpoint, limit, recoverable=decision.recoverable)
                        state = LAST_GOOD_CURRENT_FEATURES if refusal is None else MODEL_UNAVAILABLE
                        allowed = refusal is None
                    _, age = training_information(formation, checkpoint.latest_label_at)
                    _require(state != LAST_GOOD_CURRENT_FEATURES or (limit is not None and age <= limit),
                             "Injected failure bypassed fallback age")
                    _require(allowed == (state in (FRESH_FIT, LAST_GOOD_CURRENT_FEATURES)),
                             "Model state diverged from synthetic authorization")
                    execute = formation + pd.Timedelta(days=1)
                    current_targets, eligible = _fixture_targets(formation, execute)
                    target_options = {
                        "model_status": state, "rf_orders_authorized": allowed, "name_cap": .05,
                        "formation_date": formation, "execution_date": execute,
                    }
                    if not allowed:
                        current_targets = _target_frame()
                    _, original_orders = authorize_target(
                        current_targets, prior_targets, eligible, target_budget="v2_original",
                        unavailable_target_policy="sell_only", **target_options,
                    )
                    _, full_stock_orders = authorize_target(
                        current_targets, prior_targets, eligible, target_budget="stock_only_full_target",
                        unavailable_target_policy="predeclared_eligible_stock_contingency", **target_options,
                    )
                    _require(original_orders["stock_orders_authorized"] == allowed
                             and full_stock_orders["stock_orders_authorized"],
                             "Injected model state produced inconsistent stock-order authorization")
                    if allowed:
                        prior_targets = current_targets
                    states.append(state)
                    scenarios.append({
                        "scenario": f"coverage_failure_{width}_cohorts",
                        "injection_seed": seed, "injection_start": onset,
                        "coverage_masked_cohorts": ",".join(f"{month:%Y-%m-%d}" for month in fault_months),
                        "formation_date": formation, "cohort_policy": policy, "age_cap_months": limit,
                        "cohort_status": decision.status, "selection_reason": decision.reason,
                        "model_status": state, "effective_age_months": age, "fallback_refusal": refusal,
                        "model_authorizes_rf_orders": allowed,
                        "original_stock_orders_authorized": original_orders["stock_orders_authorized"],
                        "full_stock_orders_authorized": full_stock_orders["stock_orders_authorized"],
                        "full_stock_target_source": full_stock_orders["target_source"],
                        "evaluation": "operational_scenario_no_fit_or_trade",
                    })
                _require(states[-1] == FRESH_FIT, "Injected selector has not recovered after its bad cohort exited")
                if policy == A0 and limit is None:
                    _require(states.count(MODEL_UNAVAILABLE) == int(cfg["models"]["training_months"]) + width - 1,
                             "Injected A0 outage length does not reflect rolling cohort residence")
                if policy == A3 or (policy == A2 and width == 1):
                    _require(all(state == FRESH_FIT for state in states),
                             "Injected qualified repair failed to maintain scoring continuity")
    result = pd.DataFrame(scenarios)
    result.to_csv(Path(run_dir) / "audits" / "failure_injection_audit.csv", index=False)
    return result


def run_validation(inputs, cfg, run_dir):
    """Collect all hard functional checks without training forests or replaying portfolios."""
    folder = Path(run_dir) / "audits"
    folder.mkdir(parents=True, exist_ok=True)
    table = prepare_cohort_table(inputs["cohorts"])
    archived = inputs["alpha"]["refit_audit"].copy()
    archived["formation_date"] = pd.to_datetime(archived["formation_date"])
    tasks = (
        ("frozen_gate_and_gap_aware_inner_validation", "cohort", lambda: _selector_tests(table, cfg, archived)),
        ("invalid_cohort_quality_and_chronology", "cohort", lambda: _selector_refusal_tests(table, cfg)),
        ("aged_and_repeated_model_state", "model", _state_tests),
        ("checkpoint_verification_and_explicit_system_errors", "model", _system_tests),
        ("fallback_scores_current_features", "model", _current_feature_test),
        ("budget_feasibility_and_buy_authorization", "targets", _target_test),
        ("opening_execution_eligibility", "execution", _quote_test),
        ("one_and_multi_month_failure_injection", "injection",
         lambda: f"{len(run_failure_injection(table, archived, cfg, run_dir))} dated scenario states"),
    )
    records = []
    for name, category, callable_test in tasks:
        try:
            detail = callable_test()
            status = "passed"
        except Exception as error:
            detail = f"{type(error).__name__}: {error}"
            status = "failed"
        records.append({"test": name, "category": category, "status": status, "detail": detail})
    matrix = pd.DataFrame(records)
    matrix.to_csv(folder / "validation_matrix.csv", index=False)
    return matrix
