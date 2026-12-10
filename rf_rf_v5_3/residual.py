"""Ex-post stock-selection gaps for the saved V5 monthly rankings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


SAMPLES = ("all_resolved", "exact_open_only")
OUTCOME_COLUMNS = [
    "formation_date", "ts_code", "index_code", "target_entry_at", "target_exit_at",
    "forward_return", "return_status", "is_outcome_assumption",
]


def _panel_paths(folder: Path) -> dict[pd.Timestamp, Path]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    paths = {}
    for partition in manifest["partitions"]:
        date = pd.Timestamp(partition["formation_date"])
        stored = Path(partition["path"])
        local = folder / f"month={date:%Y-%m}" / "part.parquet"
        path = local if local.is_file() else stored
        if not path.is_file():
            raise FileNotFoundError(f"Missing {folder.name} partition for {date.date()}.")
        paths[date] = path
    return paths


def _rank_ic(score, outcome):
    if len(score) < 3 or score.nunique() < 2 or outcome.nunique() < 2:
        return np.nan
    return score.rank().corr(outcome.rank())


def _ordered(frame, column):
    return frame.sort_values([column, "ts_code"], ascending=[False, True], kind="stable")


def _oracle_selection(frame, count, industry_count_cap):
    selected = []
    industry_counts = {}
    for row in _ordered(frame, "forward_return").itertuples():
        if industry_counts.get(row.index_code, 0) >= industry_count_cap:
            continue
        selected.append(row.ts_code)
        industry_counts[row.index_code] = industry_counts.get(row.index_code, 0) + 1
        if len(selected) == count:
            break
    return set(selected)


def evaluate_cohort(
    scores: pd.DataFrame,
    outcomes: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    sample: str,
    requested_stocks: int = 120,
    industry_count_cap: int = 18,
    top_fraction: float = 0.30,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Compare one model cohort with its realized top-tail and constrained oracle."""
    if sample not in SAMPLES:
        raise ValueError(f"Unknown residual sample: {sample}.")
    if requested_stocks < 1 or industry_count_cap < 1 or not 0 < top_fraction < 1:
        raise ValueError("Residual cohort settings must be positive and top_fraction below one.")
    if not set(OUTCOME_COLUMNS).issubset(outcomes.columns):
        raise ValueError("The outcome panel is missing required stock-return fields.")
    if not {"ts_code", "index_code", "score"}.issubset(scores.columns):
        raise ValueError("The prediction panel requires stock, industry and score columns.")
    if not {"ts_code", "index_code", "target_weight"}.issubset(targets.columns) or targets.empty:
        raise ValueError("An active residual cohort requires nonempty model target weights.")
    if scores["ts_code"].duplicated().any() or outcomes["ts_code"].duplicated().any():
        raise ValueError("Stock identities must be unique within a formation.")
    if targets["ts_code"].duplicated().any():
        raise ValueError("Model target stock identities must be unique within a formation.")

    joined = outcomes.loc[:, OUTCOME_COLUMNS].merge(
        scores.loc[:, ["ts_code", "index_code", "score"]],
        on="ts_code", suffixes=("_outcome", "_score"), validate="one_to_one",
    )
    if not joined["index_code_outcome"].eq(joined["index_code_score"]).all():
        raise ValueError("Prediction and outcome industries disagree within a formation.")
    joined["index_code"] = joined["index_code_outcome"]
    joined["score"] = pd.to_numeric(joined["score"], errors="raise")
    joined["forward_return"] = pd.to_numeric(joined["forward_return"], errors="raise")
    finite_score = np.isfinite(joined["score"])
    resolved = np.isfinite(joined["forward_return"])
    if sample == "exact_open_only":
        resolved &= joined["return_status"].eq("exact_adjusted_open_proxy")
        resolved &= ~joined["is_outcome_assumption"].fillna(False).astype(bool)
    frame = joined.loc[finite_score & resolved].copy()
    if frame.empty:
        raise ValueError("The residual cohort has no scored, resolved stock observations.")
    if not targets["ts_code"].isin(joined["ts_code"]).all():
        raise ValueError("A model target is absent from the original prediction/outcome cohort.")

    model_weights = targets.set_index("ts_code")["target_weight"].astype(float)
    frame["model_target_weight"] = frame["ts_code"].map(model_weights).fillna(0.0)
    frame["in_model"] = frame["model_target_weight"].gt(0)
    model = frame.loc[frame["in_model"]]
    if model.empty:
        raise ValueError("None of the model targets has a resolved outcome in this sample.")
    expected_weight = 1 / len(targets)
    if not np.allclose(targets["target_weight"].astype(float), expected_weight, rtol=0, atol=1e-12):
        raise ValueError("The residual comparison currently requires equal-weight model targets.")

    oracle = _oracle_selection(frame, requested_stocks, industry_count_cap)
    if len(oracle) != min(requested_stocks, len(frame)):
        raise RuntimeError("The constrained oracle did not fill the available stock count.")
    frame["in_oracle"] = frame["ts_code"].isin(oracle)
    frame["oracle_target_weight"] = np.where(frame["in_oracle"], 1 / len(oracle), 0.0)

    top_count = int(np.floor(top_fraction * len(frame)))
    if top_count < 1:
        raise ValueError("The residual cohort is too small for a realized top-tail comparison.")
    actual_top = set(_ordered(frame, "forward_return").head(top_count)["ts_code"])
    predicted_top = set(_ordered(frame, "score").head(top_count)["ts_code"])
    frame["in_actual_top30"] = frame["ts_code"].isin(actual_top)
    frame["in_predicted_top30"] = frame["ts_code"].isin(predicted_top)
    frame["actual_return_rank"] = frame["forward_return"].rank(ascending=False, method="min")
    frame["predicted_score_rank"] = frame["score"].rank(ascending=False, method="min")

    model_return = float(np.average(model["forward_return"], weights=model["model_target_weight"]))
    oracle_return = float(frame.loc[frame["in_oracle"], "forward_return"].mean())
    universe_return = float(frame["forward_return"].mean())
    model_count = int(len(model))
    model_oracle_overlap = int((frame["in_model"] & frame["in_oracle"]).sum())
    selected_actual_top = int(model["ts_code"].isin(actual_top).sum())
    formation = pd.Timestamp(outcomes["formation_date"].iloc[0])
    entry = pd.Timestamp(outcomes["target_entry_at"].drop_duplicates().iloc[0])
    exit_at = pd.Timestamp(outcomes["target_exit_at"].drop_duplicates().iloc[0])
    execution = pd.Timestamp(targets["execution_date"].iloc[0]) if "execution_date" in targets else entry
    metrics = {
        "sample": sample,
        "formation_date": formation,
        "execution_date": execution,
        "target_entry_at": entry,
        "target_exit_at": exit_at,
        "eligible_observed_stocks": len(frame),
        "model_target_stocks": len(targets),
        "model_observed_stocks": model_count,
        "model_observation_coverage": model_count / len(targets),
        "model_monthly_return": model_return,
        "oracle_monthly_return": oracle_return,
        "universe_monthly_return": universe_return,
        "selection_regret": oracle_return - model_return,
        "model_minus_universe": model_return - universe_return,
        "oracle_minus_universe": oracle_return - universe_return,
        "oracle_overlap": model_oracle_overlap / model_count,
        "selected_top30_precision": selected_actual_top / model_count,
        "top30_prediction_overlap": len(actual_top & predicted_top) / top_count,
        "rank_ic": _rank_ic(frame["score"], frame["forward_return"]),
        "exact_open_share": frame["return_status"].eq("exact_adjusted_open_proxy").mean(),
        "assumed_outcome_share": frame["is_outcome_assumption"].fillna(False).astype(bool).mean(),
    }

    compared = frame.loc[frame["in_model"] | frame["in_oracle"]].copy()
    compared["selection_status"] = np.select(
        [compared["in_model"] & compared["in_oracle"], compared["in_oracle"]],
        ["both_model_and_oracle", "missed_oracle_stock"],
        default="model_only",
    )
    comparison_columns = [
        "formation_date", "target_entry_at", "target_exit_at", "ts_code", "index_code",
        "score", "forward_return", "return_status", "is_outcome_assumption",
        "actual_return_rank", "predicted_score_rank", "in_model", "in_oracle",
        "in_actual_top30", "in_predicted_top30", "model_target_weight", "oracle_target_weight",
        "selection_status",
    ]
    compared = compared.loc[:, comparison_columns]
    compared.insert(0, "sample", sample)

    ordered = frame.sort_values(["score", "ts_code"], kind="stable")
    ordered["score_decile"] = np.minimum(10, np.floor(np.arange(len(ordered)) * 10 / len(ordered)) + 1)
    deciles = ordered.groupby("score_decile").agg(
        stocks=("ts_code", "size"),
        mean_score=("score", "mean"),
        mean_forward_return=("forward_return", "mean"),
        actual_top30_share=("in_actual_top30", "mean"),
        model_selected_stocks=("in_model", "sum"),
        oracle_selected_stocks=("in_oracle", "sum"),
    ).reset_index()
    deciles.insert(0, "sample", sample)
    deciles.insert(1, "formation_date", formation)
    return metrics, compared, deciles


def _summary(monthly: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample, group in monthly.groupby("sample", sort=False):
        rows.append({
            "sample": sample,
            "formations": len(group),
            "first_formation": group["formation_date"].min(),
            "last_formation": group["formation_date"].max(),
            "mean_model_monthly_return": group["model_monthly_return"].mean(),
            "mean_oracle_monthly_return": group["oracle_monthly_return"].mean(),
            "mean_universe_monthly_return": group["universe_monthly_return"].mean(),
            "mean_selection_regret": group["selection_regret"].mean(),
            "median_selection_regret": group["selection_regret"].median(),
            "positive_regret_share": group["selection_regret"].gt(1e-12).mean(),
            "mean_oracle_overlap": group["oracle_overlap"].mean(),
            "mean_selected_top30_precision": group["selected_top30_precision"].mean(),
            "mean_top30_prediction_overlap": group["top30_prediction_overlap"].mean(),
            "mean_rank_ic": group["rank_ic"].mean(),
            "mean_model_observation_coverage": group["model_observation_coverage"].mean(),
        })
    return pd.DataFrame(rows)


def _yearly(monthly: pd.DataFrame) -> pd.DataFrame:
    rows = monthly.copy()
    rows["year"] = rows["formation_date"].dt.year
    return rows.groupby(["sample", "year"], sort=False).agg(
        formations=("formation_date", "size"),
        mean_model_monthly_return=("model_monthly_return", "mean"),
        mean_oracle_monthly_return=("oracle_monthly_return", "mean"),
        mean_selection_regret=("selection_regret", "mean"),
        mean_oracle_overlap=("oracle_overlap", "mean"),
        mean_selected_top30_precision=("selected_top30_precision", "mean"),
        mean_rank_ic=("rank_ic", "mean"),
        mean_model_observation_coverage=("model_observation_coverage", "mean"),
    ).reset_index()


def _decile_summary(deciles: pd.DataFrame) -> pd.DataFrame:
    return deciles.groupby(["sample", "score_decile"], sort=False).agg(
        formations=("formation_date", "nunique"),
        mean_stocks=("stocks", "mean"),
        mean_score=("mean_score", "mean"),
        mean_monthly_forward_return=("mean_forward_return", "mean"),
        mean_actual_top30_share=("actual_top30_share", "mean"),
        total_model_selected=("model_selected_stocks", "sum"),
        total_oracle_selected=("oracle_selected_stocks", "sum"),
    ).reset_index()


def run_residual_analysis(v5_run: Path, arm: str = "EXPANDED_RF_RF") -> dict[str, pd.DataFrame]:
    """Load archived V5 panels and calculate selection-only residual tables."""
    v5_run = Path(v5_run)
    outcome_paths = _panel_paths(v5_run / "market_relative_outcomes")
    score_paths = _panel_paths(v5_run / "models" / "predictions" / arm)
    target_paths = _panel_paths(v5_run / "targets" / arm)
    schedule = pd.read_csv(
        v5_run / "targets" / arm / "formation_schedule.csv",
        parse_dates=["formation_date", "execution_date"],
    ).set_index("formation_date", verify_integrity=True)

    monthly_rows, comparisons, decile_frames, excluded_rows = [], [], [], []
    for formation, target_path in target_paths.items():
        targets = pd.read_parquet(target_path)
        book = schedule.loc[formation]
        if targets.empty or not bool(book["success"]):
            excluded_rows.append({
                "formation_date": formation,
                "execution_date": book["execution_date"],
                "reason": book["reason"] or "no_model_targets",
                "target_stocks": len(targets),
            })
            continue
        if formation not in outcome_paths or formation not in score_paths:
            raise ValueError(f"Missing residual input panels for {formation.date()}.")
        outcomes = pd.read_parquet(outcome_paths[formation])
        scores = pd.read_parquet(score_paths[formation])
        horizons = outcomes[["target_entry_at", "target_exit_at"]].drop_duplicates()
        if len(horizons) != 1:
            raise ValueError(f"Residual outcomes do not share one horizon on {formation.date()}.")
        entry = pd.Timestamp(horizons["target_entry_at"].iloc[0])
        if entry.normalize() != pd.Timestamp(targets["execution_date"].iloc[0]).normalize():
            raise ValueError(f"Outcome entry and target execution disagree on {formation.date()}.")
        for sample in SAMPLES:
            try:
                metrics, compared, deciles = evaluate_cohort(
                    scores, outcomes, targets, sample=sample,
                    requested_stocks=int(book["requested_stocks"]),
                    industry_count_cap=int(book["max_names_per_industry"]),
                )
            except ValueError as exc:
                if "no scored, resolved" in str(exc) or "None of the model targets" in str(exc):
                    excluded_rows.append({
                        "formation_date": formation,
                        "execution_date": book["execution_date"],
                        "reason": f"{sample}: {exc}",
                        "target_stocks": len(targets),
                    })
                    continue
                raise
            monthly_rows.append(metrics)
            comparisons.append(compared)
            decile_frames.append(deciles)

    if not monthly_rows:
        raise ValueError("No active V5 formation has a resolved residual comparison.")
    monthly = pd.DataFrame(monthly_rows).sort_values(["sample", "formation_date"]).reset_index(drop=True)
    comparison = pd.concat(comparisons, ignore_index=True)
    deciles = pd.concat(decile_frames, ignore_index=True)
    excluded = pd.DataFrame(excluded_rows, columns=["formation_date", "execution_date", "reason", "target_stocks"])
    return {
        "summary": _summary(monthly),
        "monthly_gap": monthly,
        "yearly_gap": _yearly(monthly),
        "score_decile_summary": _decile_summary(deciles),
        "score_decile_monthly": deciles,
        "stock_selection_comparison": comparison,
        "excluded_formations": excluded,
    }
