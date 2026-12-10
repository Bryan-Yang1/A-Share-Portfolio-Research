"""Causal monthly labels and RF feature-selection / RF stock-ranking models.

Nothing in this module runs at import time.  The notebook deliberately leaves
fitting and performance evaluation to the user's manual run.  The exploratory
labels are adjusted-price outcome proxies, not verified executable returns.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .cache import get_cache_context
from .panels import MonthlyPanel, write_month_partition
from .storage import guard_working_memory, available_memory_bytes


FEATURES = [f"F{i:02d}" for i in range(1, 41)]
GROUPS = {"fundamental": FEATURES[:23], "size": FEATURES[23:25], "market": FEATURES[25:]}


def _months(panel):
    """Return identities only; a disk-backed panel is never expanded here."""
    if isinstance(panel, MonthlyPanel):
        return panel.months
    return pd.DatetimeIndex(pd.to_datetime(panel["formation_date"]).dt.normalize().unique()).sort_values()


def _read_months(panel, months, columns=None, eligible_only=False):
    """Materialize only an explicit, bounded set of formation months."""
    requested = pd.DatetimeIndex(pd.to_datetime(list(months))).normalize()
    if isinstance(panel, MonthlyPanel):
        return panel.read(requested, columns=columns, eligible_only=eligible_only)
    keep = pd.to_datetime(panel["formation_date"]).dt.normalize().isin(requested)
    if eligible_only:
        keep &= panel["eligible"].fillna(False).astype(bool)
    return panel.loc[keep, columns].copy() if columns is not None else panel.loc[keep].copy()


def _monthly_panel(paths, counts, attrs=None):
    result = MonthlyPanel(paths=paths, row_counts=counts, attrs=attrs or {})
    return result


def _settings(cfg):
    defaults = {
        "training_months": 12,
        "n_trees": 100,
        "n_trees_rf1": 100,
        "n_trees_rf2": 100,
        "min_samples_leaf": 20,
        "max_depth": None,
        "max_features": "sqrt",
        "feature_retention": 0.80,
        "minimum_training_factor_coverage": 0.70,
        "minimum_admitted_factors": 1,
        "importance_repeats": 5,
        "importance_max_rows_per_month": 250,
        "n_jobs": 1,
        "random_state": 42,
        "minimum_extreme_class": 30,
        "label_tail_fraction": 0.30,
        "exploratory_cohort_coverage": 0.95,
        "allow_exit_valuation_proxy": True,
        "exit_proxy_max_calendar_days": 20,
        "terminal_zero_assumption": False,
        "fit_all_features_control": True,
        "retrain_every_months": 1,
        "inner_diagnostics_every_refits": 12,
        "inner_max_folds": 3,
        "inner_train_months": 4,
        "tune_leaf_sizes": False,
        "leaf_grid": [10, 20, 50],
        "prediction_group_permutation": True,
        "save_models": False,
        "raise_if_no_predictions": True,
    }
    defaults.update(cfg.get("models", {}))
    defaults["progress_interval_seconds"] = cfg.get("runtime", {}).get("heartbeat_seconds", 30)
    defaults["enabled_feature_ids"] = cfg.get("features", {}).get("enabled_feature_ids")
    if not 0 < float(defaults["feature_retention"]) <= 1:
        raise ValueError("models.feature_retention must be in (0, 1].")
    if not 0 < float(defaults["label_tail_fraction"]) <= 0.5:
        raise ValueError("models.label_tail_fraction must be in (0, .5].")
    for key in ("training_months", "n_trees", "importance_repeats", "retrain_every_months"):
        if int(defaults[key]) < 1:
            raise ValueError(f"models.{key} must be at least one.")
    return defaults


def _strict(cfg):
    return str(cfg.get("run", {}).get("mode", cfg.get("models", {}).get("mode", "exploratory"))).lower().startswith("strict")


def _date(value):
    return pd.Timestamp(value).normalize()


def _json_write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _array(data, name, *aliases):
    for key in (name, *aliases):
        if key in data:
            return np.asarray(data[key])
        if key in data.get("market", {}):
            return np.asarray(data["market"][key])
    raise KeyError(f"Required market array missing: {name}; checked aliases {aliases}.")


def _opening_session(calendar, after_date):
    position = int(calendar.searchsorted(_date(after_date), side="right"))
    return position if position < len(calendar) else None


def _applicability(frame, factor):
    if f"{factor}__applicable" in frame:
        return frame[f"{factor}__applicable"].fillna(False).astype(bool).to_numpy()
    if f"structural_{factor}" in frame:
        return ~frame[f"structural_{factor}"].fillna(True).astype(bool).to_numpy()
    raise ValueError(f"Missing applicability flag for {factor}; structural missingness cannot be inferred.")


def build_labels(data, panel, cfg, run_dir):
    """Return row-level outcomes and one original-universe coverage gate per month.

    Entry must be an exact positive adjusted opening quote.  An explicitly
    enabled exit valuation proxy uses only the previous close, never the exit
    day's closing price.  Unknown endpoint outcomes retain their original rows.
    Delisting write-offs, when enabled, are assumptions and are never marked as
    verified terminal proceeds.  Cohort failure is retained for refit gating.
    """
    settings = _settings(cfg)
    calendar = pd.DatetimeIndex(data["calendar"]).normalize()
    codes = pd.Index(data["codes"].astype(str))
    exact_open = _array(data, "open_hfq")
    close_marks = _array(data, "mark_close_hfq", "close_hfq")
    quote_age = _array(data, "quote_age_days")
    if exact_open.shape != (len(calendar), len(codes)):
        raise ValueError("open_hfq does not align with calendar × codes.")
    column_lookup = pd.Series(np.arange(len(codes)), index=codes)
    delisting = pd.Series(data.get("delisting_dates", {}), dtype="object")
    delisting.index = delisting.index.astype(str)
    delisting = pd.to_datetime(delisting, errors="coerce")
    # Only one month's identities are read. Neither the historical feature
    # matrix nor a multi-year labels table is assembled in memory.
    fields = ["formation_date", "ts_code", "index_code", "eligible"]
    paths, row_counts, quality = {}, {}, []
    destination = Path(run_dir) / "models"
    destination.mkdir(parents=True, exist_ok=True)
    cache = get_cache_context(cfg, stage="models")
    strict = _strict(cfg)
    execution_lag = int(cfg.get("portfolio", {}).get("execution_lag_sessions", 1))
    if execution_lag < 1:
        raise ValueError("portfolio.execution_lag_sessions must be at least one.")
    evidence_verified = bool(cfg.get("evidence", {}).get("economic_outcomes_verified", False))
    formations = _months(panel)
    for month_number, formation in enumerate(formations, start=1):
        formation = _date(formation)
        key = f"labels/{formation:%Y%m%d}"
        cached_rows = cache.load_frame(key) if cache.enabled else None
        cached_quality = cache.load_json(f"{key}_quality") if cached_rows is not None else None
        if cached_rows is not None and cached_quality is not None:
            for name in ["formation_date", "target_entry_at", "target_exit_at", "label_available_at"]:
                cached_quality[name] = pd.to_datetime(cached_quality[name])
            paths[formation] = write_month_partition(destination / "labels", formation, cached_rows)
            row_counts[formation] = len(cached_rows)
            quality.append(cached_quality)
            print(f"Labels {month_number}/{len(formations)}: {formation.date()} restored ({len(cached_rows):,} rows)", flush=True)
            del cached_rows
            continue
        original = _read_months(panel, [formation], fields)
        original["formation_date"] = pd.to_datetime(original["formation_date"]).dt.normalize()
        if original.duplicated(["formation_date", "ts_code"]).any():
            raise ValueError(f"Feature panel has duplicate stock rows at {formation.date()}.")
        cohort = original.loc[original["eligible"].fillna(False)].copy()
        cohort = cohort.sort_values("ts_code", kind="stable")
        n = len(cohort)
        entry_i = _opening_session(calendar, formation)
        next_month_end = (pd.Timestamp(formation).to_period("M") + 1).end_time.normalize()
        exit_i = _opening_session(calendar, next_month_end)
        entry_i = None if entry_i is None or entry_i + execution_lag - 1 >= len(calendar) else entry_i + execution_lag - 1
        exit_i = None if exit_i is None or exit_i + execution_lag - 1 >= len(calendar) else exit_i + execution_lag - 1
        entry_at = pd.NaT if entry_i is None else calendar[entry_i] + pd.Timedelta(hours=9, minutes=30)
        exit_at = pd.NaT if exit_i is None else calendar[exit_i] + pd.Timedelta(hours=9, minutes=30)
        rows = cohort[["formation_date", "ts_code", "index_code"]].reset_index(drop=True)
        rows["target_entry_at"] = entry_at
        rows["target_exit_at"] = exit_at
        rows["label_available_at"] = pd.NaT
        rows["outcome_source_at"] = pd.NaT
        rows["entry_open_hfq"] = np.nan
        rows["exit_valuation_hfq"] = np.nan
        rows["forward_return"] = np.nan
        rows["return_status"] = "incomplete_calendar_interval"
        rows["is_outcome_assumption"] = False
        rows["label_population"] = "complete_original_cohort" if strict else "observed_outcome_subset"
        rows["label"] = pd.array([pd.NA] * n, dtype="Int8")
        rows["observed_subset_rank"] = np.nan
        if n and entry_i is not None and exit_i is not None:
            positions = rows["ts_code"].map(column_lookup)
            if positions.isna().any():
                missing = rows.loc[positions.isna(), "ts_code"].head(8).tolist()
                raise ValueError(f"Eligible stocks absent from market code axis: {missing}")
            positions = positions.to_numpy(dtype=int)
            entry = exact_open[entry_i, positions].astype(float)
            exit_value = exact_open[exit_i, positions].astype(float)
            good_entry = np.isfinite(entry) & (entry > 0)
            good_exit = np.isfinite(exit_value) & (exit_value > 0)
            rows["entry_open_hfq"] = entry
            rows["return_status"] = np.where(good_entry, "missing_exit_open", "missing_entry_open")
            exact = good_entry & good_exit
            rows.loc[exact, "return_status"] = "exact_adjusted_open_proxy"
            rows.loc[exact, "exit_valuation_hfq"] = exit_value[exact]
            rows.loc[exact, "outcome_source_at"] = exit_at
            delist_dates = rows["ts_code"].map(delisting)
            delisted = delist_dates.notna().to_numpy() & (delist_dates.to_numpy() <= calendar[exit_i].to_datetime64())
            unresolved = good_entry & ~good_exit
            if settings["allow_exit_valuation_proxy"] and not strict and exit_i > 0:
                previous = exit_i - 1
                candidate = close_marks[previous, positions].astype(float)
                age_at_exit = quote_age[previous, positions].astype(float) + (calendar[exit_i] - calendar[previous]).days
                use = unresolved & ~delisted & np.isfinite(candidate) & (candidate > 0)
                use &= np.isfinite(age_at_exit) & (age_at_exit <= settings["exit_proxy_max_calendar_days"])
                rows.loc[use, "exit_valuation_hfq"] = candidate[use]
                rows.loc[use, "return_status"] = "prior_close_exit_valuation_proxy"
                rows.loc[use, "is_outcome_assumption"] = True
                source_dates = calendar[previous] - pd.to_timedelta(quote_age[previous, positions[use]], unit="D")
                rows.loc[use, "outcome_source_at"] = source_dates + pd.Timedelta(hours=16)
            if settings["terminal_zero_assumption"] and not strict:
                terminal = unresolved & delisted
                rows.loc[terminal, "exit_valuation_hfq"] = 0.0
                rows.loc[terminal, "return_status"] = "assumed_zero_terminal_recovery"
                rows.loc[terminal, "is_outcome_assumption"] = True
                rows.loc[terminal, "outcome_source_at"] = delist_dates.loc[terminal].to_numpy()
            resolved = good_entry & np.isfinite(rows["exit_valuation_hfq"].to_numpy())
            rows.loc[resolved, "forward_return"] = rows.loc[resolved, "exit_valuation_hfq"] / entry[resolved] - 1
            rows.loc[resolved, "label_available_at"] = exit_at
        resolved = rows["forward_return"].notna()
        observed_n = int(resolved.sum())
        coverage = observed_n / n if n else 0.0
        tail_n = int(math.floor(settings["label_tail_fraction"] * observed_n))
        threshold = 1.0 if strict else float(settings["exploratory_cohort_coverage"])
        reasons = []
        if entry_i is None or exit_i is None:
            reasons.append("incomplete_calendar_interval")
        if n == 0:
            reasons.append("no_original_eligible_stocks")
        if coverage + 1e-12 < threshold:
            reasons.append(f"outcome_coverage_{coverage:.4f}_below_{threshold:.4f}")
        if tail_n < int(settings["minimum_extreme_class"]):
            reasons.append(f"tail_count_{tail_n}_below_{settings['minimum_extreme_class']}")
        if strict and not evidence_verified:
            reasons.append("strict_economic_outcome_provenance_unverified")
        if strict and rows["is_outcome_assumption"].any():
            reasons.append("strict_assumed_outcomes_forbidden")
        passed = not reasons
        if observed_n:
            ordered = rows.loc[resolved].sort_values(["forward_return", "ts_code"], kind="stable")
            rows.loc[ordered.index, "observed_subset_rank"] = np.arange(1, observed_n + 1)
            if passed:
                rows.loc[ordered.index[:tail_n], "label"] = 0
                rows.loc[ordered.index[-tail_n:], "label"] = 1
        rows["cohort_passed"] = passed
        rows["cohort_outcome_coverage"] = coverage
        quality.append({
            "formation_date": formation, "target_entry_at": entry_at, "target_exit_at": exit_at,
            "label_available_at": rows["label_available_at"].max(),
            "n_original": n, "n_resolved": observed_n, "outcome_coverage": coverage,
            "n_exact_adjusted_open": int((rows["return_status"] == "exact_adjusted_open_proxy").sum()),
            "n_prior_close_proxy": int((rows["return_status"] == "prior_close_exit_valuation_proxy").sum()),
            "n_terminal_zero_assumption": int((rows["return_status"] == "assumed_zero_terminal_recovery").sum()),
            "n_unresolved": n - observed_n, "n_per_extreme_class": tail_n if passed else 0,
            "passed": passed, "gate_reason": "; ".join(reasons),
            "rank_population": "complete_original_cohort" if strict else "observed_outcome_subset",
            "economic_outcomes_verified": evidence_verified,
        })
        paths[formation] = write_month_partition(destination / "labels", formation, rows)
        row_counts[formation] = len(rows)
        if cache.enabled:
            cache.save_frame(key, rows)
            cache.save_json(f"{key}_quality", quality[-1])
        print(f"Labels {month_number}/{len(formations)}: {formation.date()}, {len(rows):,} rows; "
              f"outcome coverage {coverage:.2%}, passed={passed}", flush=True)
        del rows, original, cohort
    labels = _monthly_panel(paths, row_counts)
    cohorts = pd.DataFrame(quality)
    _json_write(destination / "labels_and_outcomes_manifest.json", labels.manifest())
    cohorts.to_csv(destination / "label_cohort_quality.csv", index=False)
    return labels, cohorts


def _prepare_one_month(panel, cfg):
    """Apply the unchanged cross-sectional transforms to one monthly block."""
    keys = ["formation_date", "ts_code", "index_code", "eligible"]
    frame = panel[keys].reset_index(drop=True).copy()
    frame["formation_date"] = pd.to_datetime(frame["formation_date"]).dt.normalize()
    if frame.duplicated(["formation_date", "ts_code"]).any():
        raise ValueError("Duplicate keys in feature panel.")
    pre = cfg.get("preprocessing", {})
    mad_multiplier = float(pre.get("winsor_mad_multiplier", 5))
    min_peers = int(pre.get("minimum_finite_industry_peers", 5))
    if mad_multiplier <= 0 or min_peers < 2:
        raise ValueError("Winsor multiplier must be positive and minimum peers at least two.")
    stats = []
    eligible = frame["eligible"].fillna(False).astype(bool).to_numpy()
    group_indexes = [((formation, industry), np.asarray(indexes, dtype=int))
                     for (formation, industry), indexes in
                     frame.groupby(["formation_date", "index_code"], sort=False).groups.items()]
    blocks = [frame]
    for factor in FEATURES:
        if factor not in panel:
            raise ValueError(f"Fixed-library factor {factor} is missing from feature panel.")
        raw = pd.to_numeric(panel[factor], errors="coerce").to_numpy(dtype=float, copy=True)
        raw[~np.isfinite(raw)] = np.nan
        applicable = _applicability(panel, factor)
        missing = (~applicable | ~np.isfinite(raw)).astype(np.float32)
        values = np.zeros(len(frame), dtype=np.float32)
        for (formation, industry), indexes in group_indexes:
            peers = indexes[eligible[indexes] & applicable[indexes] & np.isfinite(raw[indexes])]
            current = indexes[eligible[indexes] & applicable[indexes]]
            usable = len(peers) >= min_peers
            median = float(np.median(raw[peers])) if len(peers) else np.nan
            mad = float(np.median(np.abs(raw[peers] - median))) if len(peers) else np.nan
            center, scale, lower, upper = np.nan, np.nan, np.nan, np.nan
            if usable:
                peer_values = raw[peers].copy()
                if mad > 0:
                    lower, upper = median - mad_multiplier * mad, median + mad_multiplier * mad
                    peer_values = np.clip(peer_values, lower, upper)
                impute = float(np.median(peer_values))
                current_values = raw[current].copy()
                if mad > 0:
                    current_values = np.clip(current_values, lower, upper)
                current_values[~np.isfinite(current_values)] = impute
                center = float(current_values.mean()) if len(current_values) else np.nan
                scale = float(current_values.std(ddof=0)) if len(current_values) else np.nan
                if np.isfinite(scale) and scale > 1e-12:
                    values[current] = ((current_values - center) / scale).astype(np.float32)
            else:
                # Neutral numeric encoding is accompanied by an explicit flag.
                missing[current] = 1.0
            stats.append({
                "formation_date": formation, "index_code": industry, "factor": factor,
                "n_finite_eligible_peers": len(peers), "n_applicable_eligible": len(current),
                "median_raw": median, "mad_raw": mad, "clip_lower": lower, "clip_upper": upper,
                "scale_center": center, "scale_std": scale, "sufficient_peers": usable,
            })
        # Construct complete blocks rather than repeatedly inserting columns.
        # Raw factors and full source lineage remain in features/panel; models
        # only retain the transformed inputs and admission evidence they use.
        blocks.append(pd.DataFrame({factor: values,
                                    f"{factor}__applicable": applicable,
                                    f"{factor}__observed": applicable & np.isfinite(raw),
                                    f"{factor}__missing": missing}, copy=False))
    frame = pd.concat(blocks, axis=1, copy=False)
    return frame, pd.DataFrame(stats)


def prepare_feature_panel(panel, cfg, run_dir=None):
    """Persist each independently transformed month before reading the next one.

    All 40 factors, their missingness flags and their original observed-coverage
    evidence are retained. The source financial-lineage columns remain in the
    raw feature partitions; they are never copied into RF inputs.
    """
    if run_dir is None:
        raise ValueError("A run directory is required for disk-backed monthly preprocessing.")
    destination = Path(run_dir) / "models"
    destination.mkdir(parents=True, exist_ok=True)
    cache = get_cache_context(cfg, stage="models")
    columns = ["formation_date", "ts_code", "index_code", "eligible", *FEATURES]
    available = set(panel.columns)
    for factor in FEATURES:
        flag = f"{factor}__applicable" if f"{factor}__applicable" in available else f"structural_{factor}"
        if factor not in available or flag not in available:
            raise ValueError(f"Fixed-library factor {factor} or its applicability flag is missing.")
        columns.append(flag)
    paths, counts, audit_paths, audit_counts = {}, {}, {}, {}
    formations = _months(panel)
    for number, formation in enumerate(formations, start=1):
        formation = _date(formation)
        started = time.perf_counter()
        key = f"prepared/{formation:%Y%m%d}"
        frame = cache.load_frame(key) if cache.enabled else None
        statistics = cache.load_frame(f"{key}_statistics") if frame is not None else None
        restored = frame is not None and statistics is not None
        if not restored:
            raw = _read_months(panel, [formation], columns)
            frame, statistics = _prepare_one_month(raw, cfg)
            del raw
            if cache.enabled:
                cache.save_frame(key, frame)
                cache.save_frame(f"{key}_statistics", statistics)
        paths[formation] = write_month_partition(destination / "prepared", formation, frame)
        counts[formation] = len(frame)
        audit_paths[formation] = write_month_partition(destination / "preprocessing_statistics", formation, statistics)
        audit_counts[formation] = len(statistics)
        print(f"Preprocessing {number}/{len(formations)}: {formation.date()}, {len(frame):,} rows, "
              f"all {len(FEATURES)} factors {'restored' if restored else 'prepared'} "
              f"({time.perf_counter() - started:.1f}s)", flush=True)
        del frame, statistics
    audit = _monthly_panel(audit_paths, audit_counts)
    prepared = _monthly_panel(paths, counts, attrs={"preprocessing_audit": audit})
    _json_write(destination / "preprocessing_statistics_manifest.json", audit.manifest())
    _json_write(destination / "prepared_panel_manifest.json", prepared.manifest())
    return prepared


def _columns(factors):
    return [column for factor in factors for column in (factor, f"{factor}__missing")]


def _class_month_weights(frame):
    counts = frame.groupby(["formation_date", "label"])["ts_code"].transform("size").to_numpy()
    weights = 1.0 / (2 * counts)
    return weights / weights.mean()


def _admit_features(all_training_rows, settings):
    records, admitted = [], []
    enabled = settings.get("enabled_feature_ids")
    enabled = set(FEATURES if enabled is None else enabled)
    unknown = enabled.difference(FEATURES)
    if unknown:
        raise ValueError(f"Unknown enabled factor IDs: {sorted(unknown)}")
    for factor in FEATURES:
        applicable = all_training_rows[f"{factor}__applicable"].to_numpy(dtype=bool)
        observed = all_training_rows[f"{factor}__observed"].to_numpy(dtype=bool)
        denominator = int(applicable.sum())
        coverage = float((observed & applicable).sum() / denominator) if denominator else np.nan
        ok = bool(factor in enabled and denominator and coverage >= settings["minimum_training_factor_coverage"])
        records.append({"factor": factor, "applicable_training_rows": denominator,
                        "observed_training_rows": int((observed & applicable).sum()),
                        "coverage": coverage, "enabled": factor in enabled, "admitted": ok})
        if ok:
            admitted.append(factor)
    if len(admitted) < settings["minimum_admitted_factors"]:
        raise ValueError(f"Only {len(admitted)} factors meet training coverage; inspect feature coverage and timing.")
    return admitted, pd.DataFrame(records)


def _forest(settings, seed, leaf, stage=1):
    trees = settings.get(f"n_trees_rf{stage}", settings["n_trees"])
    return RandomForestClassifier(
        n_estimators=int(trees), max_features=settings["max_features"],
        max_depth=settings["max_depth"], min_samples_leaf=int(leaf),
        bootstrap=True, class_weight=None, random_state=int(seed), n_jobs=int(settings["n_jobs"]),
    )


def _positive_probability(estimator, x):
    proba = estimator.predict_proba(x)
    classes = np.asarray(estimator.classes_)
    positive = np.flatnonzero(classes == 1)
    return proba[:, positive[0]] if len(positive) else np.zeros(len(x))


def _month_equal_auc(y, probability, months):
    scores = []
    for month in pd.unique(months):
        keep = (months == month) & np.isfinite(probability)
        if len(np.unique(y[keep])) != 2:
            raise ValueError(f"Undefined OOB/validation AUC for month {month}; inspect OOB evaluation coverage.")
        scores.append(roc_auc_score(y[keep], probability[keep]))
    if not scores:
        raise ValueError("No months with a defined two-class AUC.")
    return float(np.mean(scores))


def _oob_importance(forest, x, y, months, factors, settings, seed):
    """True tree-specific OOB joint permutations, conditional on feature month.

    The capped evaluation pool is deterministic and balanced within each month.
    Every prediction uses only trees which omitted its recipient observation.
    Permutation donors are from that tree's OOB evaluation rows in the same month.
    """
    try:
        samples = forest.estimators_samples_
    except AttributeError as exc:
        raise RuntimeError("True OOB importance requires scikit-learn >= 1.4 with estimators_samples_; no impurity fallback is allowed.") from exc
    rng = np.random.default_rng(seed)
    chosen = []
    cap = settings["importance_max_rows_per_month"]
    for month in pd.unique(months):
        indexes = np.flatnonzero(months == month)
        if cap is not None and len(indexes) > int(cap):
            half = int(cap) // 2
            if half < 2:
                raise ValueError("importance_max_rows_per_month must permit at least two rows per class.")
            indexes = np.concatenate([rng.choice(indexes[y[indexes] == cls],
                                                  size=min(half, int((y[indexes] == cls).sum())), replace=False)
                                      for cls in (0, 1)])
        chosen.extend(indexes.tolist())
    chosen = np.asarray(sorted(chosen), dtype=int)
    eval_x, eval_y, eval_months = x[chosen], y[chosen], months[chosen]
    count = np.zeros(len(chosen), dtype=np.int32)
    summed = np.zeros(len(chosen), dtype=float)
    trees = []
    packed_masks, tree_indexes = [], []
    for tree_number, (tree, drawn) in enumerate(zip(forest.estimators_, samples)):
        in_bag = np.zeros(len(x), dtype=bool)
        in_bag[np.asarray(drawn, dtype=int)] = True
        positions = np.flatnonzero(~in_bag[chosen])
        if not len(positions):
            continue
        block = eval_x[positions].copy()
        month_positions = [np.flatnonzero(eval_months[positions] == month) for month in pd.unique(eval_months[positions])]
        summed[positions] += _positive_probability(tree, block)
        count[positions] += 1
        trees.append((tree, positions, block, month_positions))
        packed_masks.append(np.packbits(~in_bag[chosen]))
        tree_indexes.append(tree_number)
    coverage = float((count > 0).mean())
    if coverage < 1.0:
        raise ValueError(f"OOB coverage {coverage:.4%} is incomplete; increase the tree count.")
    baseline = summed / count
    baseline_auc = _month_equal_auc(eval_y, baseline, eval_months)
    records = []
    for f_idx, factor in enumerate(factors):
        started = time.perf_counter()
        last_progress = started
        repeat_values = []
        for repeat in range(int(settings["importance_repeats"])):
            permutation_rng = np.random.default_rng(seed + 10007 * (f_idx + 1) + 101 * repeat)
            perturbed_sum = np.zeros(len(chosen), dtype=float)
            columns = [2 * f_idx, 2 * f_idx + 1]
            for tree, positions, block, month_positions in trees:
                perturbed = block.copy()
                for local in month_positions:
                    donors = permutation_rng.permutation(local)
                    perturbed[np.ix_(local, columns)] = block[np.ix_(donors, columns)]
                perturbed_sum[positions] += _positive_probability(tree, perturbed)
            score = _month_equal_auc(eval_y, perturbed_sum / count, eval_months)
            repeat_values.append(baseline_auc - score)
            now = time.perf_counter()
            if repeat + 1 == int(settings["importance_repeats"]) or now - last_progress >= settings["progress_interval_seconds"]:
                print(f"    RF1 OOB {factor} ({f_idx + 1}/{len(factors)}), repeat {repeat + 1}/{settings['importance_repeats']}; "
                      f"{now - started:.1f}s for factor", flush=True)
                last_progress = now
        record = {
            "factor": factor, "importance_mean": float(np.mean(repeat_values)),
            "importance_std": float(np.std(repeat_values, ddof=1)) if len(repeat_values) > 1 else 0.0,
            "oob_baseline_month_equal_auc": baseline_auc, "oob_row_coverage": coverage,
            "oob_evaluation_rows": len(chosen), "oob_min_trees_per_row": int(count.min()),
            "oob_mean_trees_per_row": float(count.mean()),
        }
        record.update({f"importance_repeat_{i + 1}": value for i, value in enumerate(repeat_values)})
        records.append(record)
    importance = pd.DataFrame(records)
    if not np.isfinite(importance["importance_mean"]).all():
        raise ValueError("Undefined genuine OOB permutation importance invalidates this refit.")
    importance = importance.sort_values(["importance_mean", "factor"], ascending=[False, True], kind="stable")
    retained_n = max(1, int(math.ceil(settings["feature_retention"] * len(factors))))
    importance["selection_rank"] = np.arange(1, len(importance) + 1)
    importance["selected"] = importance["selection_rank"] <= retained_n
    row_diagnostics = pd.DataFrame({"training_row_position": chosen,
                                    "oob_positive_probability": baseline,
                                    "oob_tree_count": count, "label": eval_y,
                                    "formation_date": eval_months})
    mask_audit = {"evaluation_training_row_positions": chosen,
                  "tree_indexes": np.asarray(tree_indexes, dtype=np.int32),
                  "packed_unsampled_recipient_masks": np.stack(packed_masks),
                  "unpacked_shape": np.asarray([len(trees), len(chosen)], dtype=np.int32)}
    return importance, importance.loc[importance["selected"], "factor"].tolist(), row_diagnostics, mask_audit


def _fit_pair(all_rows, labeled, settings, seed, leaf):
    factors, admission = _admit_features(all_rows, settings)
    x = labeled[_columns(factors)].to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Preprocessed training matrix contains nonfinite values.")
    y = labeled["label"].to_numpy(dtype=int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both extreme classes are required for RF fitting.")
    months = labeled["formation_date"].to_numpy()
    weights = _class_month_weights(labeled)
    rf1 = _forest(settings, seed, leaf, 1)
    started = time.perf_counter()
    print(f"  RF1 fitting: {len(x):,} rows, {len(factors)} factors, {rf1.n_estimators} trees, {rf1.n_jobs} worker(s)", flush=True)
    rf1.fit(x, y, sample_weight=weights)
    print(f"  RF1 fitted ({time.perf_counter() - started:.1f}s); genuine OOB permutations started", flush=True)
    importance, selected, oob_rows, oob_masks = _oob_importance(rf1, x, y, months, factors, settings, seed)
    oob_rows["ts_code"] = labeled.iloc[oob_rows["training_row_position"].to_numpy()]["ts_code"].to_numpy()
    selected_columns = _columns(selected)
    rf2 = _forest(settings, seed + 1, leaf, 2)
    started = time.perf_counter()
    print(f"  RF2 fitting: {len(selected)} selected factors, {rf2.n_estimators} trees", flush=True)
    rf2.fit(labeled[selected_columns].to_numpy(dtype=np.float32), y, sample_weight=weights)
    print(f"  RF2 fitted ({time.perf_counter() - started:.1f}s)", flush=True)
    all_feature_model = None
    if settings["fit_all_features_control"]:
        all_feature_model = _forest(settings, seed + 1, leaf, 2)
        started = time.perf_counter()
        print(f"  RF2 all-admitted-factor control fitting: {len(factors)} factors", flush=True)
        all_feature_model.fit(x, y, sample_weight=weights)
        print(f"  RF2 all-factor control fitted ({time.perf_counter() - started:.1f}s)", flush=True)
    digest = hashlib.sha256()
    for values in (x, y, weights):
        # Preserve the same C-order byte digest without another full bytes copy.
        digest.update(memoryview(np.ascontiguousarray(values)).cast("B"))
    return {
        "rf1": rf1, "rf2": rf2, "rf2_all_features": all_feature_model,
        "admitted_factors": factors, "selected_factors": selected,
        "importance": importance, "admission": admission,
        "oob_rows": oob_rows, "oob_masks": oob_masks,
        "training_matrix_sha256": digest.hexdigest(),
    }


def _training_months(cohorts, cutoff, count, allowed=None):
    cutoff = _date(cutoff) + pd.Timedelta(hours=16)
    available = cohorts.loc[pd.to_datetime(cohorts["target_exit_at"]).le(cutoff)].copy()
    if allowed is not None:
        available = available.loc[available["formation_date"].isin(allowed)]
    available = available.sort_values("formation_date").tail(int(count))
    if len(available) != int(count):
        raise ValueError(f"Need {count} calendar-mature feature months; only {len(available)} are available at {cutoff.date()}.")
    periods = pd.PeriodIndex(available["formation_date"], freq="M").asi8
    if len(periods) > 1 and not np.all(np.diff(periods) == 1):
        raise ValueError("The most recent calendar-mature history has a missing month; it cannot be replaced opportunistically.")
    failed = available.loc[~available["passed"].fillna(False)]
    if len(failed):
        details = failed[["formation_date", "outcome_coverage", "gate_reason"]].to_dict("records")
        raise ValueError(f"One or more mandatory recent cohorts fail the label gate: {details}")
    if pd.to_datetime(available["label_available_at"]).isna().any() or pd.to_datetime(available["label_available_at"]).gt(cutoff).any():
        raise ValueError("An outcome in the required training history is not yet available at the formation cutoff.")
    return available["formation_date"].tolist()


def _labeled_rows(prepared, labels, months, cutoff):
    all_rows = _read_months(prepared, months, eligible_only=True)
    fields = ["formation_date", "ts_code", "label", "label_available_at", "target_entry_at", "target_exit_at", "forward_return"]
    outcomes = _read_months(labels, months, fields)
    labeled = all_rows.merge(outcomes, on=["formation_date", "ts_code"], how="left", validate="one_to_one")
    del outcomes
    labeled = labeled.loc[labeled["label"].notna()].copy()
    cutoff_at = _date(cutoff) + pd.Timedelta(hours=16)
    if pd.to_datetime(labeled["label_available_at"]).isna().any() or pd.to_datetime(labeled["label_available_at"]).gt(cutoff_at).any():
        raise ValueError("Future or missing training-label availability detected.")
    return all_rows, labeled


def _rf_memory_preflight(prepared, cohorts, months, settings, cfg, leaf, path, validation_month=None):
    """Estimate bounded RF-window peaks from cohort sizes before loading rows.

    Estimates use the prepared schema's actual column names and its documented
    float32/bool encodings. Object identifier columns include Python-string
    overhead. The maximum of loading, OOB and forest-fit phases is checked;
    buffers from different phases are not all added as concurrent allocations.
    """
    history = cohorts.set_index("formation_date").loc[months]
    n_all = int(history["n_original"].sum())
    n_labeled = int(2 * history["n_per_extreme_class"].sum())
    widths = {}
    for column in prepared.columns:
        if column in {"ts_code", "index_code"}:
            widths[column] = 96
        elif column == "eligible" or column.endswith(("__applicable", "__observed")):
            widths[column] = 1
        elif column in FEATURES or column.endswith("__missing"):
            widths[column] = 4
        else:
            widths[column] = 8
    row_bytes = sum(widths.values())
    physical_rows = (max(prepared.row_counts[_date(month)] for month in months)
                     if isinstance(prepared, MonthlyPanel) else n_all)
    validation_rows = 0
    if validation_month is not None:
        validation_rows = (prepared.row_counts[_date(validation_month)] if isinstance(prepared, MonthlyPanel)
                           else int(pd.to_datetime(prepared.formation_date).eq(validation_month).sum()))
    inputs = 2 * len(FEATURES)  # full fixed library plus its missing flags
    cap = settings["importance_max_rows_per_month"]
    recipients = n_labeled if cap is None else min(n_labeled, len(months) * int(cap))
    trees1, trees2 = int(settings["n_trees_rf1"]), int(settings["n_trees_rf2"])
    nodes = max(1, 2 * (n_labeled // max(1, int(leaf))) - 1)
    depth = settings["max_depth"]
    if depth is not None and int(depth) + 1 < nodes.bit_length():
        nodes = min(nodes, 2 ** (int(depth) + 1) - 1)
    # Two class values, node metadata and alignment: conservative 96 bytes/node.
    rf1_nodes = trees1 * nodes * 96
    all_nodes = (trees1 + trees2 * (1 + int(bool(settings["fit_all_features_control"])))) * nodes * 96
    retained_frames = (n_all + n_labeled) * row_bytes + n_all * 48 + n_labeled * 64
    validation_frames = validation_rows * (row_bytes + 128) * 3
    workers = max(1, int(settings["n_jobs"]))
    tree_workspace = workers * (n_labeled * 32 + nodes * 192)
    reader = int(float(cfg.get("runtime", {}).get("source_reader_workspace_mb", 64)) * 1024**2)
    phases = {
        "training_window_loading": {
            "prepared_read_concat_merge": (3 * n_all + physical_rows) * row_bytes,
            "label_read_and_join_evidence": 2 * n_all * 160,
            "validation_frames": validation_frames, "parquet_reader_workspace": reader},
        "genuine_oob_importance": {
            "retained_training_frames": retained_frames, "validation_frames": validation_frames,
            "matrix_workspaces": 3 * n_labeled * inputs * 4,
            "rf1_tree_nodes": rf1_nodes,
            "retained_tree_recipient_blocks": trees1 * recipients * inputs * 4,
            "bootstrap_draw_indices": trees1 * n_labeled * 4,
            "recipient_and_month_positions": trees1 * recipients * 16,
            "evaluation_and_perturbed_matrices": 2 * recipients * inputs * 4},
        "scoring_forest_fits": {
            "retained_training_frames": retained_frames, "validation_frames": validation_frames,
            "matrix_workspaces": 4 * n_labeled * inputs * 4,
            "all_retained_forest_nodes": all_nodes, "parallel_tree_fit_workspace": tree_workspace},
    }
    totals = {phase: int(sum(buffers.values())) for phase, buffers in phases.items()}
    peak_phase = max(totals, key=totals.get)
    record = {"status": "checking", "training_months": list(months),
              "training_eligible_rows": n_all, "training_labeled_rows": n_labeled,
              "validation_rows": validation_rows, "prepared_column_width_estimates": widths,
              "prepared_estimated_bytes_per_row": row_bytes, "oob_max_recipients": recipients,
              "maximum_nodes_per_tree_estimate": nodes, "phase_components_bytes": phases,
              "phase_totals_bytes": totals, "estimated_peak_phase": peak_phase,
              "estimate_is_conservative_not_guaranteed": True}
    _json_write(path, record)
    try:
        telemetry = guard_working_memory(cfg, totals[peak_phase],
            f"RF {Path(path).parent.name} {Path(path).stem}", components=phases[peak_phase])
    except MemoryError as exc:
        record.update(status="rejected", error=str(exc), available_memory_bytes=available_memory_bytes())
        _json_write(path, record)
        raise
    record.update(status="passed", telemetry=telemetry)
    _json_write(path, record)


def _inner_validation(prepared, labels, cohorts, outer_months, settings, cutoff, seed, cfg, month_path):
    records = []
    fold_dates = []
    for validation_date in outer_months:
        try:
            train_months = _training_months(cohorts, validation_date, settings["inner_train_months"], allowed=outer_months)
            if train_months[-1] >= validation_date:
                continue
            fold_dates.append((validation_date, train_months))
        except ValueError:
            continue
    max_folds = settings.get("inner_max_folds")
    if max_folds is not None:
        fold_dates = fold_dates[-int(max_folds):]
    leaves = settings["leaf_grid"] if settings["tune_leaf_sizes"] else [settings["min_samples_leaf"]]
    for leaf in leaves:
        for fold_number, (validation_date, months) in enumerate(fold_dates):
            print(f"  Inner chronological fold {fold_number + 1}/{len(fold_dates)}: "
                  f"{pd.Timestamp(validation_date).date()}, min_samples_leaf={leaf}", flush=True)
            record = {"outer_formation_date": cutoff, "validation_formation_date": validation_date,
                      "min_samples_leaf": int(leaf), "training_months": json.dumps([str(pd.Timestamp(v).date()) for v in months])}
            all_rows = training = validation = fitted = None
            try:
                _rf_memory_preflight(prepared, cohorts, months, settings, cfg, leaf,
                    month_path / f"memory_preflight_RF_inner_{pd.Timestamp(validation_date):%Y%m%d}_leaf{int(leaf)}.json",
                    validation_month=validation_date)
                all_rows, training = _labeled_rows(prepared, labels, months, validation_date)
                validation = _read_months(prepared, [validation_date], eligible_only=True).merge(
                    _read_months(labels, [validation_date], ["formation_date", "ts_code", "label", "target_entry_at"]),
                    on=["formation_date", "ts_code"], how="left", validate="one_to_one")
                validation = validation.loc[validation["label"].notna()].copy()
                if not len(validation) or validation["label"].nunique() != 2:
                    raise ValueError("Validation cohort lacks both resolved extreme classes.")
                if training["target_exit_at"].max() > validation["target_entry_at"].min():
                    raise ValueError("Training target overlaps the validation target interval.")
                # Both stages, admission and factor selection are refitted inside this fold.
                fitted = _fit_pair(all_rows, training, settings, seed + fold_number * 1009, leaf)
                score = _positive_probability(fitted["rf2"], validation[_columns(fitted["selected_factors"])].to_numpy(dtype=np.float32))
                record.update(status="success", auc=float(roc_auc_score(validation["label"].astype(int), score)),
                              balanced_accuracy=float(balanced_accuracy_score(validation["label"].astype(int), score >= 0.5)),
                              n_training=len(training), n_validation=len(validation),
                              max_training_label_available_at=training["label_available_at"].max(),
                              selected_factors=json.dumps(fitted["selected_factors"]))
            except MemoryError as exc:
                record.update(status="resource_failure", error=f"{type(exc).__name__}: {exc}", auc=np.nan)
                pd.DataFrame([*records, record]).to_csv(month_path / "inner_chronological_validation.csv", index=False)
                raise
            except Exception as exc:
                record.update(status="failed", error=f"{type(exc).__name__}: {exc}", auc=np.nan)
            finally:
                # A completed fold must not coexist with the next fold's RF
                # forests and training arrays on a memory-constrained kernel.
                del all_rows, training, validation, fitted
                gc.collect()
            records.append(record)
    diagnostics = pd.DataFrame(records)
    chosen = int(settings["min_samples_leaf"])
    if settings["tune_leaf_sizes"]:
        if diagnostics.empty:
            raise ValueError("Leaf tuning is enabled but no causal inner folds are available.")
        complete = diagnostics.groupby("min_samples_leaf").agg(mean_auc=("auc", "mean"), successful=("status", lambda s: (s == "success").sum()))
        complete = complete.loc[complete["successful"].eq(len(fold_dates)) & complete["mean_auc"].notna()]
        if complete.empty:
            raise ValueError("No leaf candidate completed every required causal inner fold.")
        # Larger leaf is the deterministic simpler-model tie break.
        chosen = int(complete.reset_index().sort_values(["mean_auc", "min_samples_leaf"], ascending=[False, False]).iloc[0]["min_samples_leaf"])
    return diagnostics, chosen


def _group_permuted_scores(model, current, selected, seed):
    columns = _columns(selected)
    x = current[columns].to_numpy(dtype=np.float32)
    results = {}
    industries = current["index_code"].to_numpy()
    for number, (name, factors) in enumerate(GROUPS.items()):
        selected_columns = [i for i, column in enumerate(columns) if column.split("__")[0] in factors]
        changed = x.copy()
        rng = np.random.default_rng(seed + 7919 * (number + 1))
        if selected_columns:
            for industry in pd.unique(industries):
                positions = np.flatnonzero(industries == industry)
                donors = rng.permutation(positions)
                changed[np.ix_(positions, selected_columns)] = x[np.ix_(donors, selected_columns)]
        results[f"score_permuted_{name}"] = _positive_probability(model, changed)
    return results


def fit_predict_rolling(data, prepared, labels, cohorts, cfg, run_dir):
    """Fit causal monthly RF–RF predictions and return complete diagnostic tables.

    A failed mandatory month produces explicit failed forecast rows and a refit
    audit entry.  It is never replaced with an older successful month.  When all
    attempts fail, diagnostics are written and an actionable error is raised.
    """
    settings = _settings(cfg)
    destination = Path(run_dir) / "models"
    destination.mkdir(parents=True, exist_ok=True)
    cache = get_cache_context(cfg, stage="models")
    cache_models = bool(cfg.get("runtime", {}).get("cache_rf_models", True))
    monthly_cache = cache.enabled and cache_models
    # Prepared factors and labels are disk-backed. Only current forecasts and
    # explicitly selected mature training months are read inside the loop.
    cohorts = cohorts.copy()
    cohorts["formation_date"] = pd.to_datetime(cohorts["formation_date"]).dt.normalize()
    production_start = _date(cfg.get("run", {}).get("start_date", "2012-01-01"))
    end_value = cfg.get("run", {}).get("end_date")
    production_end = _date(end_value) if end_value is not None else pd.Timestamp.max.normalize()
    # Run dates govern execution, so December's closing signal can fund the first
    # January opening portfolio.  A formation-date filter would lose that month.
    entry_times = pd.to_datetime(cohorts["target_entry_at"])
    production_months = cohorts.loc[entry_times.ge(production_start) &
                                    entry_times.le(production_end + pd.Timedelta(hours=16)), "formation_date"]
    formations = _months(prepared).intersection(pd.DatetimeIndex(production_months)).sort_values()
    predictions, audit, importance_frames, admission_frames, inner_frames = [], [], [], [], []
    fitted = None
    last_fit_formation = None
    refit_attempts = 0
    frozen_hash = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()
    for attempt, date_value in enumerate(formations):
        formation = pd.Timestamp(date_value)
        current = _read_months(prepared, [formation], eligible_only=True).sort_values("ts_code", kind="stable")
        forecast = current[["formation_date", "ts_code", "index_code"]].copy()
        for column in ["score", "score_all_features", *[f"score_permuted_{name}" for name in GROUPS]]:
            forecast[column] = np.nan
        record = {"formation_date": formation, "status": "failed", "success": False,
                  "n_current_eligible": len(current), "configuration_sha256": frozen_hash,
                  "mode": "strict" if _strict(cfg) else "exploratory"}
        month_path = destination / "refits" / formation.strftime("%Y%m%d")
        month_path.mkdir(parents=True, exist_ok=True)
        month_key = f"refits/{formation:%Y%m%d}"
        if monthly_cache and cache.completed(month_key):
            cached = cache.load_json(f"{month_key}/state")
            if cached is None:
                raise RuntimeError(f"Incomplete completed RF checkpoint {month_key}; set runtime.force_rebuild=True.")
            model_state_key = cached["model_state_key"]
            state_path = cache.path(model_state_key, suffix=".joblib")
            if state_path.is_file():
                import joblib
                fitted = None
                gc.collect()
                fitted = joblib.load(state_path)
                record = cached["record"]
                record["formation_date"] = formation
                for key in ["model_fit_formation", "max_training_label_available_at"]:
                    if key in record and record[key] is not None:
                        record[key] = pd.Timestamp(record[key])
                last_fit_formation = pd.Timestamp(record["model_fit_formation"])
                refit_attempts = int(cached["refit_attempts_after"])
                forecast = cache.load_frame(f"{month_key}/forecasts")
                source_artifacts = cache.path(f"{month_key}/artifacts")
                if forecast is None or not source_artifacts.is_dir():
                    raise RuntimeError(f"Missing completed RF forecast/audit checkpoint {month_key}; set runtime.force_rebuild=True.")
                shutil.copytree(source_artifacts, month_path, dirs_exist_ok=True)
                for filename, sink in [("genuine_oob_factor_importance.csv", importance_frames),
                                       ("training_factor_admission.csv", admission_frames),
                                       ("inner_chronological_validation.csv", inner_frames)]:
                    path = month_path / filename
                    if path.is_file():
                        frame = pd.read_csv(path)
                        for column in ["formation_date", "outer_formation_date", "validation_formation_date"]:
                            if column in frame:
                                frame[column] = pd.to_datetime(frame[column])
                        sink.append(frame)
                predictions.append(forecast)
                audit.append(record)
                forecast.to_parquet(month_path / "forecasts.parquet", index=False)
                _json_write(month_path / "refit_status.json", record)
                pd.DataFrame(audit).to_csv(destination / "refit_audit.csv", index=False)
                print(f"RF {formation.date()}: restored completed forecast and model checkpoint", flush=True)
                del current
                continue
        print(f"RF month {attempt + 1}/{len(formations)}: {formation.date()} started", flush=True)
        all_rows = labeled = row_audit = None
        try:
            if not len(current):
                record["status"] = "skipped_no_eligible"
                raise ValueError("No currently eligible stocks at this formation date.")
            should_refit = fitted is None or attempt % int(settings["retrain_every_months"]) == 0
            if should_refit:
                # A required refit cannot reuse this scoring forest after a
                # failure, so release it before any inner-fold forests exist.
                fitted = None
                gc.collect()
                refit_attempts += 1
                months = _training_months(cohorts, formation, settings["training_months"])
                leaf = settings["min_samples_leaf"]
                diagnostic_every = int(settings["inner_diagnostics_every_refits"])
                diagnostic_due = settings["tune_leaf_sizes"] or (diagnostic_every > 0 and (refit_attempts - 1) % diagnostic_every == 0)
                if diagnostic_due:
                    diagnostic, leaf = _inner_validation(prepared, labels, cohorts, months, settings,
                        formation, settings["random_state"], cfg, month_path)
                    if len(diagnostic):
                        inner_frames.append(diagnostic)
                        diagnostic.to_csv(month_path / "inner_chronological_validation.csv", index=False)
                # Inner folds run before allocating the outer 12-month frames.
                _rf_memory_preflight(prepared, cohorts, months, settings, cfg, leaf,
                                     month_path / "memory_preflight_RF_outer.json")
                all_rows, labeled = _labeled_rows(prepared, labels, months, formation)
                class_counts = labeled.groupby(["formation_date", "label"]).size()
                if len(class_counts) != 2 * len(months) or class_counts.min() < settings["minimum_extreme_class"]:
                    raise ValueError("A required training month lacks its minimum extreme-class size.")
                fitted = _fit_pair(all_rows, labeled, settings, settings["random_state"], leaf)
                last_fit_formation = formation
                imp = fitted["importance"].assign(formation_date=formation)
                adm = fitted["admission"].assign(formation_date=formation)
                importance_frames.append(imp)
                admission_frames.append(adm)
                imp.to_csv(month_path / "genuine_oob_factor_importance.csv", index=False)
                adm.to_csv(month_path / "training_factor_admission.csv", index=False)
                fitted["oob_rows"].to_parquet(month_path / "oob_evaluation_rows.parquet", index=False)
                np.savez_compressed(month_path / "oob_unsampled_recipient_masks.npz", **fitted["oob_masks"])
                row_audit = labeled[["formation_date", "ts_code", "label", "label_available_at", "target_entry_at", "target_exit_at"]].copy()
                row_audit["sample_weight"] = _class_month_weights(labeled)
                row_audit.to_parquet(month_path / "training_rows_and_sample_weights.parquet", index=False)
                model_metadata = {
                    "formation_date": formation, "configuration_sha256": frozen_hash,
                    "training_months": [str(pd.Timestamp(v).date()) for v in months],
                    "training_labeled_rows": len(labeled), "training_eligible_rows": len(all_rows),
                    "class_counts": class_counts.to_string(),
                    "min_samples_leaf": int(leaf), "admitted_factors": fitted["admitted_factors"],
                    "selected_factors": fitted["selected_factors"],
                    "max_training_label_available_at": labeled["label_available_at"].max(),
                    "training_matrix_sha256": fitted["training_matrix_sha256"],
                    "sample_weight_rule": "each month has equal total; each extreme class has half its month",
                    "oob_importance_rule": "tree-specific unsampled recipients; within-month joint numeric/flag permutation",
                }
                _json_write(month_path / "fitted_model_metadata.json", model_metadata)
                if settings["save_models"]:
                    import joblib
                    joblib.dump({key: fitted[key] for key in ("rf1", "rf2", "rf2_all_features", "admitted_factors", "selected_factors")}, month_path / "models.joblib")
                record.update(status="success", train_months_json=json.dumps(model_metadata["training_months"]),
                              training_labeled_rows=len(labeled), training_eligible_rows=len(all_rows),
                              max_training_label_available_at=labeled["label_available_at"].max(),
                              n_admitted_factors=len(fitted["admitted_factors"]),
                              n_selected_factors=len(fitted["selected_factors"]), min_samples_leaf=int(leaf),
                              training_matrix_sha256=fitted["training_matrix_sha256"])
                # OOB evidence and optional RF1 exports have already been
                # persisted. Cadence resumption needs only the scoring forests.
                fitted = {key: fitted[key] for key in ("rf2", "rf2_all_features", "admitted_factors", "selected_factors")}
                del all_rows, labeled, row_audit
                all_rows = labeled = row_audit = None
                gc.collect()
            else:
                record["status"] = "reused"
            forecast["score"] = _positive_probability(fitted["rf2"], current[_columns(fitted["selected_factors"])].to_numpy(dtype=np.float32))
            if fitted["rf2_all_features"] is not None:
                forecast["score_all_features"] = _positive_probability(fitted["rf2_all_features"], current[_columns(fitted["admitted_factors"])].to_numpy(dtype=np.float32))
            if settings["prediction_group_permutation"]:
                seed = int(settings["random_state"]) + int(formation.strftime("%Y%m"))
                for column, values in _group_permuted_scores(fitted["rf2"], current, fitted["selected_factors"], seed).items():
                    forecast[column] = values
            record.update(success=True, model_fit_formation=last_fit_formation, n_predictions=len(forecast))
        except Exception as exc:
            record.update(success=False, error=f"{type(exc).__name__}: {exc}", n_predictions=0)
            # An attempted but failed refit must not fall through to an old model.
            if record["status"] != "skipped_no_eligible":
                record["status"] = "failed"
            forecast.loc[:, [c for c in forecast if c.startswith("score")]] = np.nan
            fitted = None
            _json_write(month_path / "failure.json", {**record, "traceback": traceback.format_exc()})
            print(f"RF {formation.date()}: FAILED — {record['error']}", flush=True)
            if isinstance(exc, MemoryError):
                # Resource exhaustion is a stage failure, never a scientific
                # failed-refit signal that silently skips every later month.
                record["status"] = "resource_failure"
                forecast["model_success"] = False
                forecast["model_fit_formation"] = pd.NaT
                forecast.to_parquet(month_path / "forecasts.parquet", index=False)
                _json_write(month_path / "refit_status.json", record)
                _json_write(month_path / "failure.json", {**record, "traceback": traceback.format_exc()})
                pd.DataFrame([*audit, record]).to_csv(destination / "refit_audit.csv", index=False)
                raise
        else:
            print(f"RF {formation.date()}: {record['status']}; {len(current):,} forecasts; model from {last_fit_formation.date()}", flush=True)
        finally:
            del all_rows, labeled, row_audit
        forecast["model_success"] = bool(record["success"])
        forecast["model_fit_formation"] = last_fit_formation if record["success"] else pd.NaT
        predictions.append(forecast)
        audit.append(record)
        forecast.to_parquet(month_path / "forecasts.parquet", index=False)
        _json_write(month_path / "refit_status.json", record)
        pd.DataFrame(audit).to_csv(destination / "refit_audit.csv", index=False)
        if monthly_cache and record["success"]:
            # Persist model state independently of the optional user-facing
            # model export. This also makes non-monthly retraining resumable
            # without substituting a stale forest after a failed refit.
            import joblib
            model_state_key = f"refits/{last_fit_formation:%Y%m%d}/model_state"
            state_path = cache.path(model_state_key, suffix=".joblib")
            if record["status"] == "success" or not state_path.is_file():
                state_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = state_path.with_suffix(".joblib.tmp")
                # Prediction/cadence resumption needs the two scoring forests
                # and their factor lists. RF1's OOB evidence is already saved
                # separately, so its forest need not multiply checkpoint I/O.
                joblib.dump({key: fitted[key] for key in ("rf2", "rf2_all_features", "admitted_factors", "selected_factors")}, temporary)
                temporary.replace(state_path)
            artifacts = cache.path(f"{month_key}/artifacts")
            shutil.copytree(month_path, artifacts, dirs_exist_ok=True)
            cache.save_frame(f"{month_key}/forecasts", forecast)
            cache.save_json(f"{month_key}/state", {"record": record,
                             "model_state_key": model_state_key, "refit_attempts_after": refit_attempts})
            cache.mark_complete(month_key, {"formation_date": formation, "model_fit_formation": last_fit_formation})
        del current
        gc.collect()
    result = {
        "predictions": pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(),
        "refit_audit": pd.DataFrame(audit),
        "feature_importance": pd.concat(importance_frames, ignore_index=True) if importance_frames else pd.DataFrame(),
        "feature_admission": pd.concat(admission_frames, ignore_index=True) if admission_frames else pd.DataFrame(),
        "inner_validation": pd.concat(inner_frames, ignore_index=True) if inner_frames else pd.DataFrame(),
        "preprocessing_audit": getattr(prepared, "attrs", {}).get("preprocessing_audit", _monthly_panel({}, {})),
    }
    for name, frame in result.items():
        if isinstance(frame, MonthlyPanel):
            _json_write(destination / f"{name}_manifest.json", frame.manifest())
        else:
            frame.to_parquet(destination / f"{name}.parquet", index=False)
    valid_predictions = len(result["predictions"]) and result["predictions"]["score"].notna().any()
    if not valid_predictions and cfg.get("run", {}).get("fail_if_no_successful_refits", settings["raise_if_no_predictions"]):
        raise RuntimeError(f"No RF prediction month passed the causal data/model gates. Inspect {destination / 'refit_audit.csv'} and label_cohort_quality.csv. No meaningful integrated performance can be reported.")
    return result
