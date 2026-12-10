"""Training information, archived scoring state and fail-closed fallback rules."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import uuid

import joblib
import pandas as pd

from portfolio_execution.equity_simulator.core.cache import file_digest


FRESH_FIT = "FRESH_FIT"
LAST_GOOD_CURRENT_FEATURES = "LAST_GOOD_CURRENT_FEATURES"
MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
SYSTEM_ERROR = "SYSTEM_ERROR"
SCORING_KEYS = ("rf2", "rf2_all_features", "admitted_factors", "selected_factors")


class ModelSystemError(RuntimeError):
    """Corrupt or incompatible artifacts cannot authorize RF orders."""


def identity_digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class TrainingIdentity:
    months: tuple[pd.Timestamp, ...]
    matrix_sha256: str
    fitting_sha256: str

    @property
    def sha256(self):
        return identity_digest({
            "months": self.months,
            "matrix_sha256": self.matrix_sha256,
            "fitting_sha256": self.fitting_sha256,
        })


@dataclass(frozen=True)
class ScoringCheckpoint:
    identity: TrainingIdentity
    fit_date: pd.Timestamp
    latest_label_at: pd.Timestamp
    effective_information_date: pd.Timestamp
    path: Path
    artifact_sha256: str | None
    admitted_factors: tuple[str, ...]
    selected_factors: tuple[str, ...]
    origin: str


def training_information(formation, latest_label_at, previous_date=None, unchanged_training=False):
    """Age is measured across calendar months from the newest released training label."""
    formation = pd.Timestamp(formation).normalize()
    available = pd.Timestamp(latest_label_at)
    if pd.isna(available) or available > formation + pd.Timedelta(hours=16):
        raise ModelSystemError("The training information is missing or newer than the scoring cutoff")
    information_date = available.normalize()
    if unchanged_training:
        previous = pd.Timestamp(previous_date)
        if pd.isna(previous) or previous.normalize() != information_date:
            raise ModelSystemError("An identical training state has inconsistent information dates")
        information_date = previous.normalize()
    age = formation.to_period("M").ordinal - information_date.to_period("M").ordinal
    return information_date, age


def fallback_reason(formation, checkpoint, max_age_months, *, recoverable):
    """Return a refusal reason, or None if the model is eligible to be verified and scored."""
    if not recoverable:
        return "failure_is_not_approved_for_fallback"
    if max_age_months is None:
        return "fallback_disabled"
    if checkpoint is None:
        return "no_qualified_prior_checkpoint"
    date = pd.Timestamp(formation).normalize()
    if checkpoint.fit_date >= date:
        raise ModelSystemError("Fallback requires a model fitted before the scoring formation")
    _, age = training_information(date, checkpoint.latest_label_at, checkpoint.effective_information_date, True)
    if age > max_age_months:
        return "effective_information_age_exceeded"
    return None


def resolve_fallback(formation, checkpoint, max_age_months, *, recoverable, load_forest):
    """Check eligibility before invoking the production checkpoint verifier."""
    refusal = fallback_reason(formation, checkpoint, max_age_months, recoverable=recoverable)
    if refusal is not None:
        return None, refusal
    if not checkpoint.path.is_file() and not checkpoint.artifact_sha256:
        return None, "no_qualified_prior_checkpoint"
    return load_forest(checkpoint), None


def write_forest(path, fitted):
    """Publish forest bytes atomically; the caller writes a separate completion marker."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.part-{uuid.uuid4().hex}")
    try:
        joblib.dump({key: fitted[key] for key in SCORING_KEYS}, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return file_digest(path)


def read_verified_forest(checkpoint, expected_checksum=None):
    """Validate bytes before deserializing a qualified local RF artifact."""
    expected = expected_checksum or checkpoint.artifact_sha256
    if not expected or not checkpoint.path.is_file():
        raise ModelSystemError(f"Missing checksum or scoring checkpoint: {checkpoint.path}")
    actual = file_digest(checkpoint.path)
    if actual != expected:
        raise ModelSystemError(f"Scoring checkpoint checksum mismatch: {checkpoint.path}")
    try:
        model = joblib.load(checkpoint.path)
        if set(model) != set(SCORING_KEYS):
            raise ValueError("unexpected scoring model fields")
        if (tuple(model["admitted_factors"]) != checkpoint.admitted_factors
                or tuple(model["selected_factors"]) != checkpoint.selected_factors):
            raise ValueError("ordered factor lists differ")
        for forest, names in ((model["rf2"], checkpoint.selected_factors),
                              (model["rf2_all_features"], checkpoint.admitted_factors)):
            if (not names or forest is None or forest.n_features_in_ != 2 * len(names)
                    or set(forest.classes_) != {0, 1}):
                raise ValueError("invalid RF scoring schema")
    except Exception as exc:
        raise ModelSystemError(f"Invalid scoring checkpoint {checkpoint.path}: {exc}") from exc
    return model
