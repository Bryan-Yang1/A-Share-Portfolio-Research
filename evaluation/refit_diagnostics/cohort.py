"""Reconstruct the saved RF label gate, refit window and model state."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from portfolio_execution.equity_simulator.core.models import _opening_session, _settings, _strict, _training_months


FOCUS = pd.Timestamp("2015-06-30")
FOCUS_START = pd.Timestamp("2015-05-29")
FOCUS_END = pd.Timestamp("2016-10-31")
EXPECTED_START = pd.Timestamp("2015-08-31")
EXPECTED_END = pd.Timestamp("2016-07-29")
EXPECTED_RESUME = pd.Timestamp("2016-08-31")
THRESHOLDS = (0.90, 0.95, 0.975)


def _readiness(data, gate):
    rows = data["readiness"]
    match = rows.loc[rows["gate"].eq(gate), "verified"]
    return len(match) == 1 and bool(match.iloc[0])


def _positive(value):
    return np.isfinite(value) & (value > 0)


def _dates_json(dates):
    return json.dumps([pd.Timestamp(date).date().isoformat() for date in dates])


def _quote_evidence(frame, data, times):
    calendar = pd.DatetimeIndex(data["calendar"])
    codes = pd.Index(data["codes"].astype(str))
    positions = codes.get_indexer(frame["ts_code"].astype(str))
    if (positions < 0).any():
        raise ValueError("June formation panel contains stocks absent from the frozen market code axis.")
    entry, exit_index = (int(calendar.get_loc(time.normalize())) for time in times)
    market = data["market"]
    for side, pos in (("entry", entry), ("exit", exit_index)):
        frame[f"{side}_open_hfq"] = market["open_hfq"][pos, positions]
        frame[f"{side}_raw_open"] = market["raw_open"][pos, positions]
        frame[f"{side}_volume"] = market["vol"][pos, positions]
        frame[f"{side}_suspension_flag"] = market["suspended"][pos, positions].astype(bool)
        for direction in ("upper", "lower"):
            frame[f"{side}_{direction}_limit"] = market[f"{direction}_limit"][pos, positions]
    frame["prior_close_mark_hfq"] = market["mark_close_hfq"][exit_index - 1, positions]
    prior_age = market["quote_age_days"][exit_index - 1, positions]
    frame["prior_close_age_at_exit_days"] = prior_age + (calendar[exit_index] - calendar[exit_index - 1]).days
    frame["prior_close_mark_at"] = (
        calendar[exit_index - 1] - pd.to_timedelta(pd.Series(prior_age).where(np.isfinite(prior_age)), unit="D")
        + pd.Timedelta(hours=16)
    ).to_numpy()
    frame["delisting_date"] = frame["ts_code"].map(data["delisting_dates"])
    frame["suspension_source_verified"] = _readiness(data, "daily_suspensions")
    frame["limit_source_verified"] = _readiness(data, "daily_price_limits")
    return frame


def _rebuild_june(inputs, cfg, cohorts):
    settings = _settings(cfg)
    strict = _strict(cfg)
    quality = cohorts.set_index("formation_date").loc[FOCUS]
    panel = inputs["alpha"]["panel"].read(
        FOCUS, columns=["formation_date", "ts_code", "index_code", "eligible", "eligibility_reason"]
    )
    raw = inputs["raw_panel"].read(
        FOCUS, columns=["ts_code", "formation_at", "market_cap_cny", "observed_price_sessions"]
    )
    labels = inputs["labels"].read(FOCUS).rename(columns={"entry_open_hfq": "saved_entry_open_hfq"})
    labels = labels.rename(columns={"index_code": "label_industry"})
    frame = (panel.merge(raw, on="ts_code", validate="one_to_one")
             .merge(labels, on=["formation_date", "ts_code"], how="left", validate="one_to_one", indicator=True)
             .sort_values("ts_code", kind="stable").reset_index(drop=True))
    frame["eligible_for_label"] = frame.pop("eligible").fillna(False).astype(bool)
    included, excluded = frame.eligible_for_label, ~frame.eligible_for_label
    if not frame["_merge"].eq("both").equals(included):
        raise AssertionError("The saved label rows differ from the pre-outcome model eligibility denominator.")
    if not frame.loc[included, "label_industry"].equals(frame.loc[included, "index_code"]):
        raise AssertionError("Original industry keys differ between the feature and label rows.")
    if len(frame) != len(panel) or len(labels) != int(included.sum()):
        raise AssertionError("Candidate or saved label identities were lost in the diagnostic join.")

    calendar = pd.DatetimeIndex(inputs["data"]["calendar"])
    lag = int(cfg["portfolio"].get("execution_lag_sessions", 1)) - 1
    next_month_end = (FOCUS.to_period("M") + 1).end_time.normalize()
    dates = tuple(calendar[_opening_session(calendar, cutoff) + lag] + pd.Timedelta(hours=9, minutes=30)
                  for cutoff in (FOCUS, next_month_end))
    if dates != (quality.target_entry_at, quality.target_exit_at):
        raise AssertionError("Historical entry and exit sessions do not match the frozen label gate.")
    frame = _quote_evidence(frame, inputs["data"], dates)
    frame["entry_date"], frame["exit_date"] = dates
    frame["entry_open_available"] = good_entry = _positive(frame.entry_open_hfq)
    frame["exit_open_available"] = good_exit = _positive(frame.exit_open_hfq)
    frame["delisted_by_exit"] = (pd.to_datetime(frame.delisting_date).notna()
                                  & pd.to_datetime(frame.delisting_date).le(dates[1].normalize()))
    exact = included & good_entry & good_exit
    missing_exit = included & good_entry & ~good_exit
    mark_ok = _positive(frame.prior_close_mark_hfq)
    age = frame.prior_close_age_at_exit_days
    proxy = (missing_exit & ~frame.delisted_by_exit & mark_ok
             & age.le(settings["exit_proxy_max_calendar_days"])
             & bool(settings["allow_exit_valuation_proxy"] and not strict))
    terminal = missing_exit & frame.delisted_by_exit & bool(settings["terminal_zero_assumption"] and not strict)
    statuses = np.select(
        [excluded, ~good_entry, exact, proxy, terminal],
        ["formation_ineligible", "missing_entry_open", "exact_adjusted_open_proxy",
         "prior_close_exit_valuation_proxy", "assumed_zero_terminal_recovery"],
        default="missing_exit_open",
    )
    frame["price_source_or_proxy"] = statuses
    frame["reconstructed_exit_value_hfq"] = np.select(
        [exact, proxy, terminal], [frame.exit_open_hfq, frame.prior_close_mark_hfq, 0.0], default=np.nan
    )
    frame["reconstructed_forward_return"] = (
        frame.reconstructed_exit_value_hfq / frame.entry_open_hfq.where(good_entry) - 1
    )
    frame["release_or_availability_timestamp"] = frame["label_available_at"]
    frame["outcome_available"] = frame.reconstructed_forward_return.notna()
    frame["binary_training_label_available"] = frame.label.notna()
    frame["training_label_status"] = np.select(
        [excluded, ~frame.outcome_available,
         frame.outcome_available & ~frame.cohort_passed.eq(True), frame.binary_training_label_available],
        ["excluded_at_formation", "unresolved_outcome", "resolved_but_cohort_gate_failed", "assigned_extreme_class"],
        default="resolved_middle_rank",
    )
    np.testing.assert_allclose(frame.loc[included, "entry_open_hfq"], frame.loc[included, "saved_entry_open_hfq"],
                               equal_nan=True)
    np.testing.assert_allclose(frame.loc[included, "reconstructed_forward_return"],
                               frame.loc[included, "forward_return"], rtol=0, atol=1e-12, equal_nan=True)
    if not frame.loc[included, "price_source_or_proxy"].eq(frame.loc[included, "return_status"]).all():
        raise AssertionError("At least one reconstructed label branch differs from the preserved label row.")

    problem_side = np.where(good_entry, "exit", "entry")
    documented_suspension = np.where(good_entry, frame.exit_suspension_flag, frame.entry_suspension_flag)
    raw_open_available = _positive(pd.Series(np.where(good_entry, frame.exit_raw_open, frame.entry_raw_open)))
    volume = np.where(good_entry, frame.exit_volume, frame.entry_volume)
    frame["prior_close_proxy_rejection"] = np.select(
        [~missing_exit, frame.delisted_by_exit, np.full(len(frame), not settings["allow_exit_valuation_proxy"] or strict),
         ~mark_ok, ~np.isfinite(age), age.gt(settings["exit_proxy_max_calendar_days"])],
        ["not_requested", "delisting_branch", "proxy_disabled", "no_positive_carried_mark",
         "unknown_prior_quote_age", "prior_close_older_than_limit"],
        default="accepted",
    )
    frame["missing_reason"] = np.select(
        [excluded, frame.outcome_available, ~good_entry & documented_suspension & frame.suspension_source_verified,
         missing_exit & documented_suspension & frame.suspension_source_verified,
         missing_exit & frame.delisted_by_exit, raw_open_available, np.isfinite(volume) & (volume <= 0),
         problem_side == "entry"],
        ["formation_ineligible", "resolved", "documented_entry_suspension", "documented_exit_suspension",
         "delisting_unresolved", np.char.add(problem_side, "_raw_open_without_positive_hfq_open"),
         np.char.add(problem_side, "_open_missing_with_nonpositive_reported_volume"),
         "entry_open_gap_unverified_cause"],
        default="exit_open_gap_unverified_cause",
    )
    counts = frame.loc[included, "price_source_or_proxy"].value_counts()
    n = int(included.sum())
    resolved = int(frame.outcome_available.sum())
    threshold = 1.0 if strict else float(settings["exploratory_cohort_coverage"])
    minimum = math.ceil(n * (threshold - 1e-12))
    stats = {
        "formation_date": FOCUS.date().isoformat(), "candidate_rows": len(frame),
        "eligible_rows": n, "resolved_outcomes": resolved, "unresolved_outcomes": n - resolved,
        "coverage": resolved / n, "threshold": threshold, "passed": bool(quality.passed),
        "gate_reason": quality.gate_reason, "required_resolved_outcomes": minimum,
        "additional_outcomes_needed": max(0, minimum - resolved),
        "missing_entry_open": int(counts.get("missing_entry_open", 0)),
        "missing_exit_open": int(counts.get("missing_exit_open", 0)),
        "missing_exit_stale_prior_close": int(
            (frame.price_source_or_proxy.eq("missing_exit_open")
             & frame.prior_close_proxy_rejection.eq("prior_close_older_than_limit")).sum()
        ),
        "exact_outcomes": int(exact.sum()), "prior_close_outcomes": int(proxy.sum()), "terminal_zero_outcomes": int(terminal.sum()),
        "binary_training_labels": int(frame.binary_training_label_available.sum()),
        "potential_labels_per_tail": math.floor(settings["label_tail_fraction"] * resolved),
        "minimum_labels_per_tail": int(settings["minimum_extreme_class"]),
        "entry_date": dates[0].isoformat(), "exit_date": dates[1].isoformat(),
    }
    if ((n, resolved) != (int(quality.n_original), int(quality.n_resolved))
            or not math.isclose(stats["coverage"], quality.outcome_coverage, rel_tol=0, abs_tol=1e-14)):
        raise AssertionError("Computed coverage numerator or denominator differs from the frozen cohort gate.")
    if not math.isclose(stats["coverage"], 0.9438202247191011, rel_tol=0, abs_tol=1e-14):
        raise AssertionError("This run does not reproduce the specific June 2015 cohort cited in the plan.")
    by_reason = (frame.groupby(["eligible_for_label", "missing_reason", "price_source_or_proxy"], dropna=False)
                 .size().rename("stocks").reset_index())
    by_industry = (frame.loc[included].groupby("index_code")
                   .agg(eligible_stocks=("ts_code", "size"), resolved=("outcome_available", "sum"),
                        entry_open_observed=("entry_open_available", "sum"), exit_open_observed=("exit_open_available", "sum")))
    by_industry["unresolved"] = by_industry.eligible_stocks - by_industry.resolved
    by_industry["missing_fraction"] = by_industry.unresolved / by_industry.eligible_stocks
    by_industry = by_industry.sort_values("missing_fraction", ascending=False)
    endpoint_rows = []
    for month in inputs["labels"].months[(inputs["labels"].months >= "2015-04-01")
                                      & (inputs["labels"].months <= "2015-10-31")]:
        rows = inputs["labels"].read(month, columns=["target_entry_at", "target_exit_at", "return_status"])
        for side in ("entry", "exit"):
            missing = rows.return_status.eq(f"missing_{side}_open")
            at = rows[f"target_{side}_at"].iloc[0] if len(rows) else pd.NaT
            endpoint_rows.append({"formation_date": month, "endpoint": side, "endpoint_at": at,
                                  "eligible": len(rows), "unresolved_at_endpoint": int(missing.sum()),
                                  "unresolved_fraction_of_eligible": missing.mean()})
    frame = frame.drop(columns="_merge").rename(columns={"ts_code": "stock_code", "formation_date": "cohort_formation"})
    return frame, stats, by_reason, by_industry, pd.DataFrame(endpoint_rows)


def _state_cache(cache, date):
    if pd.isna(date):
        return False
    base = Path(cache) / "models" / "refits"
    month = base / pd.Timestamp(date).strftime("%Y%m%d")
    marker = month.with_name(f"{month.name}.complete.json")
    if not all(path.is_file() for path in (marker, month / "model_state.joblib", month / "state.json")):
        return False
    record = json.loads((month / "state.json").read_text(encoding="utf-8"))
    completion = json.loads(marker.read_text(encoding="utf-8"))
    return (completion.get("status") == "complete"
            and completion.get("identity") == Path(cache).name
            and pd.Timestamp(record["record"]["model_fit_formation"]) == pd.Timestamp(date)
            and record["record"]["status"] == "success"
            and Path(record["model_state_key"]).parent.name == month.name)


def _period_distance(left, right):
    return left.to_period("M").ordinal - right.to_period("M").ordinal


def _make_timeline(inputs, cohorts, settings):
    path = Path(inputs["drawdown_run"]) / "rf_formation_and_refit_audit.csv"
    archive = pd.read_csv(path, parse_dates=["formation_date", "execution_date", "model_fit_formation"])
    archive = archive.sort_values("formation_date").reset_index(drop=True)
    actual = inputs["alpha"]["refit_audit"].set_index("formation_date")
    forecasts = inputs["alpha"]["predictions"].groupby("formation_date", sort=False)
    previous = pd.NaT
    records = []
    for row in archive.itertuples(index=False):
        date = row.formation_date
        cutoff = date + pd.Timedelta(hours=16)
        available = cohorts.loc[cohorts.target_exit_at.le(cutoff)].sort_values("formation_date")
        mandatory = available.tail(settings["training_months"])
        candidate_fails = mandatory.loc[~mandatory.passed]
        try:
            selected = _training_months(cohorts, date, settings["training_months"])
            gate_exception = ""
        except ValueError as error:
            selected = []
            gate_exception = f"ValueError: {error}"
        source = actual.loc[date]
        if pd.notna(source.train_months_json) and json.loads(source.train_months_json) != json.loads(_dates_json(selected)):
            raise AssertionError(f"Saved months do not equal reconstructed mandatory months at {date.date()}.")
        if int(source.n_predictions) != int(row.n_predictions) or source.status != row.status_y:
            raise AssertionError(f"Archived and original refit ledgers disagree on {date.date()}.")
        prediction_frame = forecasts.get_group(date) if date in forecasts.groups else pd.DataFrame(columns=["score"])
        prediction_count = int(np.isfinite(prediction_frame["score"]).sum())
        if prediction_count != int(source.n_predictions):
            raise AssertionError(f"Saved finite score count differs from the refit audit at {date.date()}.")
        if gate_exception and source.n_current_eligible and gate_exception != source.error:
            raise AssertionError(f"Saved and reconstructed gate exceptions disagree at {date.date()}.")
        mature_labels = int(2 * mandatory.n_per_extreme_class.sum())
        records.append({
            "formation_date": date, "formation_cutoff": cutoff,
            "candidate_training_months": _dates_json(available.formation_date),
            "mandatory_cohort_dates": _dates_json(mandatory.formation_date),
            "coverage_by_mandatory_cohort": json.dumps({
                row.formation_date.date().isoformat(): float(row.outcome_coverage)
                for row in mandatory.itertuples()
            }),
            "gate_passed": not gate_exception, "gate_exception": gate_exception,
            "failed_mandatory_cohorts": _dates_json(candidate_fails.formation_date),
            "cohort_is_mandatory": bool(mandatory.formation_date.eq(FOCUS).any()),
            "selected_training_months": _dates_json(selected),
            "number_of_valid_labels_in_mandatory_window": mature_labels,
            "valid_labels_in_selected_training_months": mature_labels if selected else 0,
            "refit_policy_invoked": bool(source.n_current_eligible), "model_training_attempted": (
                not gate_exception and bool(source.n_current_eligible) and source.status != "reused"
            ),
            "model_training_succeeded": source.status == "success",
            "previous_successful_formation": previous,
            "last_good_age_months": _period_distance(date, previous) if pd.notna(previous) else pd.NA,
            "last_good_cache_exists": _state_cache(inputs["alpha_source_cache"], previous),
            "previous_model_in_use_after_decision": source.status == "reused",
            "fresh_predictions": prediction_count,
            "new_model_predictions": prediction_count if source.status == "success" else 0,
            "execution_state": "normal RF orders" if row.success else "sells-only, new buys blocked",
        })
        if source.status == "success":
            previous = date
    timeline = archive.merge(pd.DataFrame(records), on="formation_date", validate="one_to_one")
    blocked = timeline.loc[~timeline.gate_passed & timeline.cohort_is_mandatory]
    expected = pd.period_range(EXPECTED_START, EXPECTED_END, freq="M")
    if (not pd.PeriodIndex(blocked.formation_date, freq="M").equals(expected)
            or blocked.formation_date.iloc[0] != EXPECTED_START or blocked.formation_date.iloc[-1] != EXPECTED_END
            or blocked.gate_exception.nunique() != 1 or not blocked.fresh_predictions.eq(0).all()
            or blocked.model_training_attempted.any() or blocked.success.any()):
        raise AssertionError("The frozen 12-month June-cohort failure sequence did not reproduce.")
    first, last = blocked.iloc[0], blocked.iloc[-1]
    next_row = timeline.loc[timeline.formation_date.gt(last.formation_date)].iloc[0]
    if next_row.formation_date != EXPECTED_RESUME or not next_row.model_training_succeeded or next_row.cohort_is_mandatory:
        raise AssertionError("The August 2016 return to normal refitting did not match the rolling-window exit.")
    summary = {
        "last_successful_formation": first.previous_successful_formation.date().isoformat(),
        "first_failure_formation": first.formation_date.date().isoformat(),
        "last_failure_formation": last.formation_date.date().isoformat(),
        "resumed_formation": next_row.formation_date.date().isoformat(),
        "first_failure_execution": first.execution_date.date().isoformat(),
        "resumed_execution": next_row.execution_date.date().isoformat(),
        "repeated_failures": len(blocked), "last_good_scoring_checkpoint_present": bool(first.last_good_cache_exists),
    }
    return timeline, summary


def _validate_gate(cohorts, settings):
    tests = []

    def check(name, condition):
        tests.append({"test": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(f"Refit gate validation failed: {name}")

    july_2015, aug_2015, aug_2016 = map(pd.Timestamp, ["2015-07-31", "2015-08-31", "2016-08-31"])
    size = settings["training_months"]
    check("July 2015 fit predates the June cohort exit",
          max(_training_months(cohorts, july_2015, size)) == pd.Timestamp("2015-05-29"))
    check("August 2016 starts after the June 2015 cohort",
          min(_training_months(cohorts, aug_2016, size)) == pd.Timestamp("2015-07-31"))

    def error_contains(frame, cutoff, message):
        try:
            _training_months(frame, cutoff, size)
        except ValueError as exc:
            return message in str(exc)
        return False

    check("One cohort at the saved 94.382% gate causes refit selection failure",
          error_contains(cohorts, aug_2015, "outcome_coverage_0.9438_below_0.9500"))
    check("Removing the failed month alone leaves a prohibited calendar gap",
          error_contains(cohorts.loc[~cohorts.formation_date.eq(FOCUS)], pd.Timestamp("2015-09-30"), "missing month"))
    modified = cohorts.copy()
    modified.loc[modified.formation_date.eq(FOCUS), "passed"] = True
    check("All otherwise valid cohorts permit selection", len(_training_months(modified, aug_2015, size)) == size)
    modified.loc[modified.formation_date.eq(FOCUS), "label_available_at"] = pd.Timestamp("2015-09-01")
    check("Deferred label release blocks training even after the scheduled exit",
          error_contains(modified, aug_2015, "not yet available"))
    return pd.DataFrame(tests)


def _threshold_sensitivity(audit, stats, settings):
    """Vary outcome admission and threshold in the focal cohort without scoring."""
    counts = {
        "exact_prices_only": stats["exact_outcomes"],
        "exact_plus_prior_close": stats["exact_outcomes"] + stats["prior_close_outcomes"],
        "exact_plus_terminal_zero": stats["exact_outcomes"] + stats["terminal_zero_outcomes"],
        "original_exit_and_terminal_rules": stats["resolved_outcomes"],
    }
    records = []
    if audit.loc[audit.eligible_for_label, ["entry_date", "exit_date"]].isna().any().any():
        raise AssertionError("Gate sensitivity requires the complete formation interval.")
    for scenario, resolved in counts.items():
        coverage = resolved / stats["eligible_rows"]
        potential_tail = math.floor(settings["label_tail_fraction"] * resolved)
        for minimum in THRESHOLDS:
            passes = coverage + 1e-12 >= minimum and potential_tail >= settings["minimum_extreme_class"]
            records.append({"formation_date": FOCUS, "admitted_outcomes": scenario, "threshold": minimum,
                            "eligible_rows": stats["eligible_rows"], "resolved_outcomes": resolved,
                            "outcome_coverage": coverage, "potential_labels_per_tail": potential_tail,
                            "exploratory_gate_passes": passes,
                            "requires_binary_label_reconstruction": passes and not stats["passed"]})
    return pd.DataFrame(records)


def _source_reports(inputs, cfg, count_stats, gate_dir, timeline_dir):
    source = Path(inputs["training_source"]).resolve()
    from portfolio_execution.equity_simulator.core import models

    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    live_hash = hashlib.sha256(Path(models.__file__).read_bytes()).hexdigest()
    manifest = json.loads((Path(inputs["alpha_source_run"]) / "source_hashes.json").read_text(encoding="utf-8"))
    original_hash = next(row["sha256"] for row in manifest if row["path"] == "models.py")
    if source_hash != original_hash or source_hash != live_hash:
        raise AssertionError("Preserved V1 and the V2-compatible RF model implementation differ.")
    v2 = Path(inputs.get("source_run", cfg.get("refit_diagnostic", {}).get("v2_run", "."))).resolve()
    base = v2 / "code_snapshot" / "rf_rf_v2"
    if not base.is_dir():
        base = v2 / "code_snapshot" / "equity_simulator"
    execution = base / "execution.py"
    reference = base / "reference.py"
    alpha = base / "alpha.py"

    def line(path, snippet):
        for num, content in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if snippet in content:
                return f"`{path}:{num}`"
        raise ValueError(f"Expected preserved source anchor {snippet!r} in {path}")

    paths = [
        f"V2 reuses archived predictions and refit audit via {line(alpha, 'def build_or_load_alpha(')}.",
        f"Original formation eligibility comes from {line(source.with_name('features.py'), 'def _apply_eligibility(')}.",
        f"`build_labels` at {line(source, 'def build_labels(')} keeps only eligible formation rows, requires an exact positive HFQ opening entry, "
        "tries the scheduled opening exit, and applies the configured prior-close/terminal rules for unresolved exits.",
        f"The coverage gate and class-label assignment start at {line(source, 'observed_n = int(resolved.sum())')}. "
        "Coverage uses observed forward returns. Binary training labels come from the two return tails only after the entire cohort passes.",
        f"`fit_predict_rolling` at {line(source, 'def fit_predict_rolling(')} runs the monthly scoring workflow and "
        f"selects mature, consecutive cohorts in `_training_months` at {line(source, 'def _training_months(')}. "
        f"The exact exception is raised at {line(source, 'One or more mandatory recent cohorts fail the label gate')}, before loading the training matrix.",
        f"Row-level label availability is checked again in {line(source, 'def _labeled_rows(')}.",
        f"The failed-refit handler at {line(source, 'An attempted but failed refit must not fall through')} clears the live scoring state, "
        f"records zero predictions and emits blank scores. Scoring checkpoints are written independently of the optional RF1/RF2 export at {line(source, 'Persist model state independently')}.",
        f"V2 target construction at {line(reference, 'def build_alpha_targets(')} marks the formation failed and emits no new targets.",
        f"The reference transition at {line(reference, 'def _open_reference(')} retains the prior target context. The funded engine at "
        f"{line(execution, 'failed_refit_new_buys_blocked_until_success')} cancels buys and applies sell-only reconciliation. "
        f"The buy gate also applies during subsequent retries at {line(execution, 'model_unavailable_buy_block')}.",
    ]
    (timeline_dir / "source_trace.md").write_text(
        "# Preserved RF refit and execution source\n\n"
        f"Original V1 and V2-compatible model code SHA-256 `{source_hash}`.\n\n"
        "`formation features → build_labels → _training_months → _labeled_rows → _fit_pair → score → "
        "V2 build_alpha_targets → build_reference_book → _simulate_one`\n\n"
        + "\n".join(f"{i}. {note}" for i, note in enumerate(paths, start=1)) + "\n", encoding="utf-8"
    )
    s = count_stats
    (gate_dir / "label_gate_reconstruction.md").write_text(
        "# June 2015 label gate\n\n"
        f"The frozen feature panel has {s['candidate_rows']:,} candidates. Formation eligibility excludes "
        f"{s['candidate_rows'] - s['eligible_rows']:,} before pricing, leaving {s['eligible_rows']:,}. "
        f"The scheduled entry is {s['entry_date']} and exit is {s['exit_date']}. "
        f"The numerator is {s['resolved_outcomes']:,} observed outcomes, giving {s['coverage']:.12%}. "
        f"The configured threshold is {s['threshold']:.2%}, requiring {s['required_resolved_outcomes']:,} "
        f"and leaving a shortfall of {s['additional_outcomes_needed']}.\n\n"
        f"{s['exact_outcomes']:,} outcomes use exact adjusted opening quotes, {s['prior_close_outcomes']:,} "
        f"use the allowed prior-close valuation, and {s['terminal_zero_outcomes']:,} use the terminal-zero assumption. "
        f"{s['missing_entry_open']:,} outcomes lack a positive observed entry open and {s['missing_exit_open']:,} "
        f"retain an unresolved exit. The exit-only proxy requires a positive carried mark, an eligible nonterminal "
        f"security, and a quote within {cfg['models']['exit_proxy_max_calendar_days']} calendar days of exit. "
        f"{s['missing_exit_stale_prior_close']:,} unresolved exits had a carried mark older than that limit. "
        "The stock-level audit includes the carried price age and proxy rejection, raw opens, and observed volume. "
        "No verified historical suspension or price-limit coverage has been established for this frozen evidence.\n\n"
        f"The resolved subset could supply {s['potential_labels_per_tail']:,} labels per tail under the configured rule "
        f"with a {s['minimum_labels_per_tail']}-per-tail minimum. The saved cohort assigns "
        f"{s['binary_training_labels']:,} binary labels because the whole-cohort gate failed. "
        "This distinction prevents the resolved-outcome numerator from being confused with binary extreme labels or rank-diagnostic coverage.\n\n"
        "The 95% exploratory cutoff is recorded in the original model defaults and the run configuration. "
        "The source trace and saved artifacts provide the setting and operating behavior. The evidence reviewed "
        "here does not document an empirical rationale for choosing 95%.\n", encoding="utf-8"
    )
    cache_state = ("A local July 2015 scoring checkpoint exists." if s["last_good_scoring_checkpoint_present"] else
                   "A qualified local July 2015 scoring checkpoint was not found.")
    (timeline_dir / "rf_refit_state_machine.md").write_text(
        "# Original RF refit and trading state\n\n"
        "At the formation close the engine selects the newest calendar-adjacent cohorts whose scheduled exit "
        "has occurred. It makes each selected cohort mandatory and checks the cohort gate before the training "
        "matrix or any RF estimator is fitted. A failed cohort therefore stays mandatory for its entire residence "
        "in the moving window. The readiness gate and the later row-level availability checks are separate.\n\n"
        f"The last successful formation before the outage was {s['last_successful_formation']}. "
        f"The problematic cohort first enters at {s['first_failure_formation']} and remains in the "
        f"window through {s['last_failure_formation']}. It is outside the mandatory set at {s['resumed_formation']}, "
        f"when the refit succeeds. Execution is sells-only from {s['first_failure_execution']} until the "
        f"{s['resumed_execution']} reopening of ordinary RF orders. See the exact months and cutoff dates in the timeline.\n\n"
        "A required refit releases the previous live fitted state before checking the gate. Failure keeps it "
        "cleared and writes zero predictions, so there is no last-score carry or current-feature scoring. "
        f"The original run disabled the optional fitted model export. {cache_state} The core cache can persist "
        "RF2, the all-feature RF2 control and their feature lists for successful fits. RF1 is a training-time "
        "selector and excluded from that resume artifact.\n\n"
        "V2 receives a failed target formation, retains prior target context, and blocks fresh buys throughout "
        "the unavailable state while reconciling permitted sells. The baseline and managed arms share the "
        "availability state. The drawdown diagnostic fixed-count arms preserve the same frozen formation/refit schedule.\n",
        encoding="utf-8",
    )
    return source_hash


def _plots(audit, industry, endpoints, timeline, paths):
    gate_dir, timeline_dir = paths
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), layout="constrained")
    cohort = audit.loc[audit.eligible_for_label].sort_values(["index_code", "stock_code"])
    matrix = np.vstack([~cohort.entry_open_available, ~cohort.exit_open_available, ~cohort.outcome_available])
    axes[0].imshow(matrix, aspect="auto", interpolation="nearest", cmap="Reds", vmin=0, vmax=1)
    axes[0].set_yticks(range(3), ["Entry open unavailable", "Exit open unavailable", "Outcome unresolved"])
    axes[0].set_xlabel("Eligible stocks ordered by industry and stock code")
    industry.missing_fraction.sort_values().plot.bar(ax=axes[1], color="#344d78", width=.75)
    axes[1].set_ylabel("Unresolved by industry")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", labelsize=7)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    for name, values in endpoints.groupby("endpoint"):
        axes[2].plot(values.endpoint_at, values.unresolved_fraction_of_eligible, "o-", label=name.title())
    axes[2].set_title("Unresolved outcomes by scheduled endpoint around June 2015")
    axes[2].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[2].legend()
    missing_figure = gate_dir / "cohort_missing_outcomes.png"
    fig.savefig(missing_figure, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 6), layout="constrained")
    dates = timeline.formation_date
    axes[0].bar(dates, timeline.fresh_predictions, width=14, color="#344d78", label="Finite saved RF scores")
    axes[0].set_ylabel("Predictions")
    axes[0].legend()
    for offset, (column, label) in enumerate([
        ("cohort_is_mandatory", "June cohort mandatory"), ("gate_passed", "Cohort gate passed"),
        ("model_training_succeeded", "New model fitted"),
    ]):
        yes = timeline.loc[timeline[column], "formation_date"]
        axes[1].scatter(yes, np.full(len(yes), offset), color="#4b687d", marker="s")
        no = timeline.loc[~timeline[column], "formation_date"]
        axes[1].scatter(no, np.full(len(no), offset), color="#ba574b", marker="x")
    axes[1].set_yticks(range(3), ["June cohort mandatory", "Cohort gate passed", "New model fitted"])
    axes[1].set_xlabel("Formation date (square = yes, cross = no)")
    fig.autofmt_xdate()
    timeline_figure = timeline_dir / "refit_failure_timeline.png"
    fig.savefig(timeline_figure, dpi=150)
    plt.close(fig)
    return {"cohort": missing_figure, "timeline": timeline_figure}


def run_cohort_diagnostic(inputs, cfg, run_dir):
    """Write the evidence-based original-gate diagnosis and month-by-month state."""
    gate_dir = Path(run_dir) / "01_gate_and_cohort"
    timeline_dir = Path(run_dir) / "02_refit_state_machine"
    for path in (gate_dir, timeline_dir):
        path.mkdir(parents=True, exist_ok=True)
    cohorts = inputs["cohorts"].copy()
    for col in ("formation_date", "target_entry_at", "target_exit_at", "label_available_at"):
        cohorts[col] = pd.to_datetime(cohorts[col])
    if cohorts.formation_date.duplicated().any():
        raise ValueError("The saved gate contains duplicate formation rows.")
    settings = _settings(cfg)
    frame, stats, reasons, industries, endpoints = _rebuild_june(inputs, cfg, cohorts)
    exact_coverage = cohorts.n_resolved.div(cohorts.n_original.where(cohorts.n_original.ne(0))).fillna(0)
    np.testing.assert_allclose(exact_coverage, cohorts.outcome_coverage, atol=1e-14, rtol=0)
    cohorts["outcome_coverage"] = exact_coverage
    timeline, state = _make_timeline(inputs, cohorts, settings)
    stats.update(state)
    stats["source_sha256"] = _source_reports(inputs, cfg, stats, gate_dir, timeline_dir)
    stats["source_hash_match"] = True
    validation = _validate_gate(cohorts, settings)
    sensitivity = _threshold_sensitivity(frame, stats, settings)
    focus = timeline.loc[timeline.formation_date.between(FOCUS_START, FOCUS_END)]
    frame.to_csv(gate_dir / "2015_06_cohort_coverage_audit.csv", index=False)
    reasons.to_csv(gate_dir / "missing_reason_summary.csv", index=False)
    (frame.groupby(["eligible_for_label", "eligibility_reason"], dropna=False).size().rename("stocks")
     .to_csv(gate_dir / "formation_eligibility_summary.csv"))
    (frame.loc[frame.eligible_for_label].groupby("price_source_or_proxy", dropna=False)
     .agg(stocks=("stock_code", "size"), median_formation_market_cap_cny=("market_cap_cny", "median"),
          median_formation_observed_sessions=("observed_price_sessions", "median"),
          median_prior_close_age_at_exit_days=("prior_close_age_at_exit_days", "median"))
     .to_csv(gate_dir / "missingness_profile.csv"))
    industries.to_csv(gate_dir / "industry_missingness.csv")
    endpoints.to_csv(gate_dir / "endpoint_missingness.csv", index=False)
    sensitivity.to_csv(gate_dir / "coverage_threshold_sensitivity.csv", index=False)
    validation.to_csv(gate_dir / "gate_validation.csv", index=False)
    timeline.to_csv(timeline_dir / "refit_failure_timeline.csv", index=False)
    focus.to_csv(timeline_dir / "refit_failure_timeline_2015_2016.csv", index=False)
    (gate_dir / "gate_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    figures = _plots(frame, industries, endpoints, focus, (gate_dir, timeline_dir))
    return {"cohort_audit": frame, "gate_summary": stats, "missing_reasons": reasons,
            "timeline": timeline, "focus_timeline": focus, "figures": figures, "validation": validation,
            "threshold_sensitivity": sensitivity}
