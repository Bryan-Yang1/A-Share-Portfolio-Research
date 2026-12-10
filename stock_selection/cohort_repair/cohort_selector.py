"""Point-in-time selection of original and repaired RF training cohorts."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.models import _training_months


A0 = "A0_original"
A2 = "A2_valid_only"
A3 = "A3_prior_valid_replacement"
POLICIES = (A0, A2, A3)
READY = "READY"
TRAINING_UNAVAILABLE = "TRAINING_UNAVAILABLE"
DATE_COLUMNS = ("formation_date", "target_entry_at", "target_exit_at", "label_available_at")


def _json(value):
    return json.dumps(value, sort_keys=True, default=str)


def _dates(values):
    return tuple(pd.Timestamp(value) for value in values)


@dataclass(frozen=True)
class CohortSelection:
    """An immutable training decision made at one scoring formation."""

    policy: str
    formation_date: pd.Timestamp
    causal_cutoff: pd.Timestamp
    status: str
    reason: str
    recoverable: bool
    mandatory_months: tuple
    rejected_months: tuple
    selected_months: tuple
    replacement_months: tuple
    label_available_max: pd.Timestamp
    cohort_coverages: tuple
    cohort_class_counts: tuple
    training_window_hash: str
    training_labeled_rows: int
    original_error: str

    @property
    def repaired(self):
        return self.status == READY and self.selected_months != self.mandatory_months

    def to_record(self):
        return {
            "formation_date": self.formation_date,
            "cohort_policy": self.policy,
            "causal_cutoff": self.causal_cutoff,
            "status": self.status,
            "reason": self.reason,
            "recoverable_coverage_failure": self.recoverable,
            "mandatory_months": _json(self.mandatory_months),
            "rejected_months": _json(self.rejected_months),
            "selected_months": _json(self.selected_months),
            "replacement_months": _json(self.replacement_months),
            "label_available_max": self.label_available_max,
            "cohort_coverages": _json({str(date.date()): fraction for date, fraction in self.cohort_coverages}),
            "cohort_class_counts": _json({str(date.date()): count for date, count in self.cohort_class_counts}),
            "training_window_hash": self.training_window_hash,
            "training_labeled_rows": self.training_labeled_rows,
            "training_span_calendar_months": (
                self.selected_months[-1].to_period("M").ordinal
                - self.selected_months[0].to_period("M").ordinal + 1 if self.selected_months else 0
            ),
            "original_gate_error": self.original_error,
        }


def prepare_cohort_table(cohort_table):
    """Validate required metadata while preserving archived label dates and flags."""
    required = {*DATE_COLUMNS, "n_per_extreme_class", "outcome_coverage", "passed", "gate_reason"}
    missing = required.difference(cohort_table.columns)
    if missing:
        raise ValueError(f"Missing cohort fields {sorted(missing)}")
    table = cohort_table.copy()
    for name in DATE_COLUMNS:
        table[name] = pd.to_datetime(table[name], format="mixed")
    table["formation_date"] = table["formation_date"].dt.normalize()
    if (table["formation_date"].isna().any()
            or table["formation_date"].dt.to_period("M").duplicated().any()):
        raise ValueError("Cohort formation months must be unique and dated")
    dated = table["target_entry_at"].notna() & table["target_exit_at"].notna()
    if (table.loc[dated, "target_entry_at"] > table.loc[dated, "target_exit_at"]).any():
        raise ValueError("Cohort target entry occurs after its exit")
    if (table["target_entry_at"] <= table["formation_date"] + pd.Timedelta(hours=16)).any():
        raise ValueError("A cohort target entry occurs before its formation cutoff")
    if (table["target_exit_at"].notna() & table["target_entry_at"].isna()).any():
        raise ValueError("A dated cohort exit has no target entry")
    if (table["label_available_at"].notna() & table["target_exit_at"].isna()).any():
        raise ValueError("Available cohort labels require a dated target exit")
    if (table["label_available_at"] < table["target_exit_at"]).any():
        raise ValueError("Cohort labels cannot be available before the target exit")
    if not pd.api.types.is_bool_dtype(table["passed"]):
        raise ValueError("Cohort gate pass flags must be boolean")
    fractions = pd.to_numeric(table["outcome_coverage"], errors="raise")
    if not fractions.dropna().between(0, 1).all():
        raise ValueError("Cohort coverage fractions must be bounded by zero and one")
    counts = pd.to_numeric(table["n_per_extreme_class"], errors="raise")
    if not counts.dropna().ge(0).all() or not counts.dropna().mod(1).eq(0).all():
        raise ValueError("Extreme class counts must be nonnegative integers")
    table["passed"] = table["passed"].fillna(False)
    table["outcome_coverage"], table["n_per_extreme_class"] = fractions, counts
    return table.sort_values("formation_date", kind="stable").reset_index(drop=True)


def _coverage_only(table, threshold):
    reason = table["gate_reason"].fillna("").astype(str)
    return (
        reason.str.fullmatch(r"outcome_coverage_\d+\.\d+_below_\d+\.\d+")
        & table["outcome_coverage"].add(1e-12).lt(threshold)
    )


def _available(table, cutoff):
    return table["label_available_at"].notna() & table["label_available_at"].le(cutoff)


def _tail_ok(table, minimum_class):
    return table["n_per_extreme_class"].ge(minimum_class)


def _select(table, formation_date, policy, config):
    if policy not in POLICIES:
        raise ValueError(f"Unknown cohort policy {policy!r}")
    date = pd.Timestamp(formation_date).normalize()
    if pd.isna(date):
        raise ValueError("Cohort selection requires a dated formation")
    cutoff = date + pd.Timedelta(hours=16)
    model, v4 = config["models"], config["v4"]
    count = int(model["training_months"])
    minimum_class = int(model["minimum_extreme_class"])
    threshold = float(model["exploratory_cohort_coverage"])
    if table.loc[table["passed"], "outcome_coverage"].add(1e-12).ge(threshold).eq(False).any():
        raise ValueError("An original passing cohort has invalid coverage evidence")
    mature = table.loc[table["target_exit_at"].le(cutoff) & table["formation_date"].lt(date)]
    mandatory = mature.tail(count)
    failed = mandatory.loc[~mandatory["passed"]]
    original_error = ""
    try:
        original = _dates(_training_months(table, date, count))
    except ValueError as error:
        original = ()
        original_error = f"ValueError: {error}"

    def result(selected, reason, *, recoverable=False, replacements=()):
        chosen = _dates(selected["formation_date"])
        max_label = selected["label_available_at"].max()
        windows = pd.concat([mandatory, selected]).drop_duplicates("formation_date").sort_values("formation_date")
        coverage = tuple(
            (row.formation_date, float(row.outcome_coverage) if pd.notna(row.outcome_coverage) else None)
            for row in windows.itertuples()
        )
        class_counts = tuple(
            (row.formation_date, int(row.n_per_extreme_class) if row.passed and pd.notna(row.n_per_extreme_class) else None)
            for row in windows.itertuples()
        )
        payload = selected.loc[:, [*DATE_COLUMNS, "n_per_extreme_class"]].to_dict("records")
        return CohortSelection(
            policy, date, cutoff, READY if chosen else TRAINING_UNAVAILABLE, reason, recoverable,
            _dates(mandatory["formation_date"]), _dates(failed["formation_date"]), chosen,
            _dates(replacements), max_label, coverage, class_counts,
            sha256(_json(payload).encode()).hexdigest() if chosen else "",
            2 * int(selected["n_per_extreme_class"].sum()), original_error,
        )

    empty = mandatory.iloc[0:0]
    if policy != A0 and not mandatory.empty:
        # With a formation at month-end and a next-open-to-next-open
        # one-month outcome, the latest scheduled mature cohort was formed
        # two calendar months earlier. Do not treat a missing trailing
        # cohort as permission to shift the entire repair window backward.
        newest_expected = date.to_period("M") - 2
        if mandatory["formation_date"].iloc[-1].to_period("M") != newest_expected:
            return result(empty, "missing_latest_mature_calendar_month")
    if original:
        if original != _dates(mandatory["formation_date"]):
            raise ValueError("Archived V2 window does not satisfy the V4 causal formation boundary")
        if not _tail_ok(mandatory, minimum_class).all():
            return result(empty, "mandatory_cohort_fails_class_minimum")
        return result(mandatory, "original_window")

    periods = pd.PeriodIndex(mandatory["formation_date"], freq="M").asi8
    if len(mandatory) != count or not np.all(np.diff(periods) == 1):
        return result(empty, "missing_mature_calendar_month")
    if failed.empty:
        return result(empty, "mandatory_label_unavailable_at_cutoff")
    if not _coverage_only(failed, threshold).all():
        return result(empty, "mandatory_noncoverage_failure")
    if not _available(mandatory, cutoff).all():
        return result(empty, "mandatory_label_unavailable_at_cutoff")
    valid = mandatory.loc[mandatory["passed"]]
    if not _tail_ok(valid, minimum_class).all():
        return result(empty, "mandatory_cohort_fails_class_minimum")
    if policy == A0:
        return result(empty, "mandatory_coverage_failure", recoverable=True)

    if policy == A2:
        if len(valid) < int(v4["minimum_valid_months"]):
            return result(empty, "too_few_valid_mandatory_months", recoverable=True)
        selected, replacements = valid, ()
        reason = "shortened_to_valid_mandatory_months"
    else:
        oldest = mandatory["formation_date"].iloc[0]
        first_period = oldest.to_period("M") - int(v4["earlier_extension_max_months"])
        older = mature.loc[
            mature["formation_date"].lt(oldest) & mature["formation_date"].dt.to_period("M").ge(first_period)
            & mature["passed"] & _available(mature, cutoff) & _tail_ok(mature, minimum_class)
        ].tail(len(failed))
        if len(older) != len(failed):
            return result(empty, "too_few_earlier_passing_months", recoverable=True)
        selected = pd.concat([older, valid]).sort_values("formation_date", kind="stable")
        replacements = older["formation_date"]
        reason = "replaced_with_nearest_earlier_passing_months"
    if 2 * selected["n_per_extreme_class"].sum() < int(v4["minimum_labeled_rows"]):
        return result(empty, "below_minimum_total_labeled_rows", recoverable=True)
    return result(selected, reason, recoverable=True, replacements=replacements)


def select_training_cohorts(cohort_table, formation_date, policy, config):
    """Select one approved window without rewriting any original cohort outcomes."""
    return _select(prepare_cohort_table(cohort_table), formation_date, policy, config)


def build_cohort_audit(inputs, cfg, run_dir):
    """Materialize all scheduled monthly decisions and check archived A0 parity."""
    table = prepare_cohort_table(inputs["cohorts"])
    archived = inputs["alpha"]["refit_audit"].copy()
    archived["formation_date"] = pd.to_datetime(archived["formation_date"])
    if archived["formation_date"].duplicated().any():
        raise ValueError("Archived RF refits contain duplicate formation dates")
    selections, records = {}, []
    for row in archived.sort_values("formation_date").itertuples(index=False):
        for policy in POLICIES:
            selection = _select(table, row.formation_date, policy, cfg)
            selections[(row.formation_date, policy)] = selection
            if policy == A0:
                if row.success:
                    archived_months = _dates(json.loads(row.train_months_json))
                    if selection.selected_months != archived_months:
                        raise AssertionError(f"Archived A0 training window mismatch on {row.formation_date.date()}")
                elif str(row.error).startswith("ValueError: One or more mandatory recent cohorts"):
                    if selection.status != TRAINING_UNAVAILABLE or selection.original_error != row.error:
                        raise AssertionError(f"Archived A0 gate rejection mismatch on {row.formation_date.date()}")
            records.append({
                **selection.to_record(), "archived_refit_success": bool(row.success),
                "archived_refit_status": row.status, "archived_refit_error": row.error,
                "archived_predictions": int(row.n_predictions),
            })
    folder = Path(run_dir) / "audits"
    folder.mkdir(parents=True, exist_ok=True)
    audit = pd.DataFrame(records)
    audit.to_csv(folder / "cohort_selection_audit.csv", index=False)
    return selections


def build_inner_folds(cohort_table, selection, settings):
    """Use actual approved dates and purge horizons that overlap validation."""
    if selection.status != READY:
        raise ValueError("Inner validation needs a ready outer training window")
    table = prepare_cohort_table(cohort_table).set_index("formation_date").loc[list(selection.selected_months)]
    count = int(settings["inner_train_months"])
    folds, audit = [], []
    for validation_date, validation in table.iterrows():
        cutoff = validation_date + pd.Timedelta(hours=16)
        earlier = table.loc[table.index < validation_date]
        qualified = earlier.loc[
            earlier["passed"] & earlier["target_exit_at"].le(cutoff)
            & earlier["target_exit_at"].le(validation["target_entry_at"]) & _available(earlier, cutoff)
        ].tail(count)
        dates = _dates(qualified.index)
        passed = len(dates) == count
        audit.append({
            "outer_formation_date": selection.formation_date,
            "cohort_policy": selection.policy,
            "validation_formation_date": validation_date,
            "validation_target_entry_at": validation["target_entry_at"],
            "validation_cutoff": cutoff,
            "training_months": _json(dates),
            "max_training_exit_at": qualified["target_exit_at"].max(),
            "max_training_label_available_at": qualified["label_available_at"].max(),
            "status": "selected" if passed else "skipped",
            "reason": "" if passed else "insufficient_approved_nonoverlapping_training_months",
        })
        if passed:
            folds.append((validation_date, dates))
    maximum = settings.get("inner_max_folds")
    if maximum is not None:
        folds = folds[-int(maximum):]
        retained = {validation_date for validation_date, _ in folds}
        for record in audit:
            if record["status"] == "selected" and record["validation_formation_date"] not in retained:
                record.update(status="skipped", reason="older_than_inner_max_fold_limit")
    return folds, audit
