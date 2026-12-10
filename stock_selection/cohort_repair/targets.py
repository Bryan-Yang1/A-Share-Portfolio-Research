"""V2 stock selection with a separate, dated V4 authorization decision."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.cache import atomic_json
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel, read_months, write_month_partition
from portfolio_execution.equity_simulator.reference import TARGET_COLUMNS, _target_frame, build_alpha_targets


CALENDAR_COLUMNS = ["formation_date", "execution_date"]
RF_STATUSES = {"FRESH_FIT", "LAST_GOOD_CURRENT_FEATURES"}
CONTINGENCY_SOURCES = {"prior_target_contingency", "eligible_universe_contingency"}
NAME_COLUMNS = ["formation_date", "ts_code", "index_code", "eligible"]
SCORE_COLUMNS = ["formation_date", "ts_code", "score", "score_all_features"]
TOLERANCE = 1e-12


def _fill_stock_budget(frame, name_cap):
    """Redistribute unused equity budget in proportion to positive RF weights."""
    weights = frame["target_weight"].to_numpy(dtype=float)
    if (not 0 < name_cap <= 1 or len(weights) * name_cap < 1 - TOLERANCE
            or not np.isfinite(weights).all() or (weights <= 0).any()):
        raise ValueError("An eligible positive target set cannot absorb the budget under the name cap")
    active = np.ones(len(weights), dtype=bool)
    adjusted = np.zeros(len(weights))
    while active.any():
        proposed = weights[active] * (max(0.0, 1.0 - adjusted.sum()) / weights[active].sum())
        hits_cap = proposed > name_cap
        if not hits_cap.any():
            adjusted[active] = proposed
            break
        capped_positions = np.flatnonzero(active)[hits_cap]
        adjusted[capped_positions] = name_cap
        active[capped_positions] = False
    if not np.isclose(adjusted.sum(), 1.0, rtol=0, atol=TOLERANCE):
        raise AssertionError("The capped stock target weights do not sum to one")
    return frame.assign(target_weight=adjusted)


def authorize_target(rf_targets, prior_rf_targets, eligible, *, model_status, rf_orders_authorized,
                     target_budget, unavailable_target_policy, name_cap, formation_date, execution_date):
    """Create one target decision using formation-time eligibility without stale scores."""
    if model_status == "SYSTEM_ERROR":
        raise RuntimeError("A system error blocks target generation and contingency orders")
    if model_status not in {*RF_STATUSES, "MODEL_UNAVAILABLE"}:
        raise ValueError(f"Unknown model state {model_status}")
    if pd.isna(rf_orders_authorized) or bool(rf_orders_authorized) != (model_status in RF_STATUSES):
        raise ValueError("RF order authorization disagrees with the model state")
    if eligible.index.has_duplicates or eligible.index.hasnans or eligible["index_code"].isna().any():
        raise ValueError("Current stock eligibility has invalid or duplicate identities")
    if not 0 < name_cap <= 1 or not formation_date < execution_date:
        raise ValueError("Target decisions require a valid name cap and execution after formation")
    if not rf_orders_authorized and not rf_targets.empty:
        raise ValueError("An unavailable model cannot supply current RF targets")
    if target_budget not in {"v2_original", "stock_only_full_target"}:
        raise ValueError(f"Unknown target budget {target_budget}")
    if unavailable_target_policy not in {"sell_only", "eligible_prior_targets",
                                          "predeclared_eligible_stock_contingency"}:
        raise ValueError(f"Unknown unavailable-target policy {unavailable_target_policy}")

    selected = _target_frame()
    source = "none"
    source_formation = pd.NaT
    reason = "sell_only" if not rf_orders_authorized else "empty_rf_selection"
    if rf_orders_authorized and not rf_targets.empty:
        selected = rf_targets.copy()
        source = "fallback_rf" if model_status == "LAST_GOOD_CURRENT_FEATURES" else "fresh_rf"
        source_formation = formation_date
    elif not rf_orders_authorized and unavailable_target_policy != "sell_only":
        if not prior_rf_targets.empty:
            previous = prior_rf_targets["formation_date"]
            if (previous.nunique() != 1 or not previous.lt(formation_date).all()
                    or prior_rf_targets["ts_code"].duplicated().any()):
                raise ValueError("Prior RF targets must have unique stocks and one earlier formation date")
            source_formation = previous.iloc[0]
        selected = prior_rf_targets.loc[prior_rf_targets["ts_code"].isin(eligible.index)].copy()
        selected["index_code"] = selected["ts_code"].map(eligible["index_code"])
        selected["formation_date"] = formation_date
        selected["execution_date"] = execution_date
        selected["score"] = np.nan
        selected["score_source"] = "prior_target_contingency"
        source = "prior_target_contingency"
        if (len(selected) * name_cap < 1 - TOLERANCE
                and unavailable_target_policy == "predeclared_eligible_stock_contingency"):
            source = "eligible_universe_contingency"
            source_formation = formation_date
            selected = _target_frame({
                "portfolio": "RF_BASE", "formation_date": formation_date, "execution_date": execution_date,
                "ts_code": code, "index_code": industry, "target_weight": 1.0 / len(eligible),
                "score": np.nan, "score_source": source,
            } for code, industry in eligible["index_code"].sort_index().items())
        reason = "too_few_contingency_stocks_for_cap"

    candidate_count = len(selected)
    feasible = bool(candidate_count)
    if target_budget == "stock_only_full_target" or source in CONTINGENCY_SOURCES:
        feasible = feasible and candidate_count * name_cap >= 1 - TOLERANCE
        if feasible:
            selected = _fill_stock_budget(selected, name_cap)
        elif source in {"fresh_rf", "fallback_rf"}:
            reason = "too_few_rf_stocks_for_cap"

    if not feasible:
        selected = _target_frame()
    weights = selected["target_weight"]
    if (not selected["ts_code"].isin(eligible.index).all() or selected["ts_code"].duplicated().any()
            or not selected["formation_date"].eq(formation_date).all()
            or not selected["execution_date"].eq(execution_date).all()
            or not selected["index_code"].astype(str).eq(
                selected["ts_code"].map(eligible["index_code"]).astype(str)).all()):
        raise ValueError(f"Target membership or timing disagrees with the eligible universe at {formation_date.date()}")
    if not np.isfinite(weights).all() or (weights <= 0).any() or (weights > name_cap + TOLERANCE).any() or weights.sum() > 1 + TOLERANCE:
        raise AssertionError("An authorized target violates the long-only stock budget")

    authorized = bool(len(selected))
    return selected, {
        "model_status": model_status, "model_authorizes_rf_orders": bool(rf_orders_authorized),
        "target_source": source if authorized else "none", "attempted_target_source": source,
        "target_source_formation_date": source_formation if authorized else pd.NaT,
        "stock_orders_authorized": authorized,
        "order_authorization": ("qualified_rf" if source in {"fresh_rf", "fallback_rf"} else "stock_contingency")
        if authorized else "sell_only",
        "budget_feasible": feasible, "budget_attempted": source != "none" or bool(rf_orders_authorized),
        "target_refusal_reason": "" if authorized else reason,
        "candidate_stock_count": candidate_count, "target_stock_count": len(selected),
        "target_equity_weight": float(weights.sum()) if authorized else np.nan,
        "target_max_stock_weight": float(weights.max()) if authorized else np.nan,
        "target_budget": target_budget, "unavailable_target_policy": unavailable_target_policy,
    }


def _scores_at(scores, dates):
    result = scores.loc[scores["formation_date"].isin(dates), SCORE_COLUMNS]
    return result.sort_values(SCORE_COLUMNS[:2]).reset_index(drop=True)


def _rebuild_rf_targets(arm, signal, inputs, cfg, original, rebuilt_a0, folder):
    """Preserve original successful target months and rebuild genuinely new signals."""
    schedule = original["schedule"]
    historical = schedule.loc[schedule["success"], "formation_date"]
    if signal["predictions"] is not inputs["alpha"]["predictions"]:
        pd.testing.assert_frame_equal(_scores_at(signal["predictions"], historical),
                                      _scores_at(inputs["alpha"]["predictions"], historical),
                                      check_dtype=False, check_exact=True)
    if arm == "V2_A0":
        fit_audit = signal["refit_audit"]
    else:
        fit_audit = signal["refit_audit"].loc[signal["refit_audit"]["success"]
                    & signal["refit_audit"]["formation_date"].isin(schedule.loc[~schedule["success"], "formation_date"])]
        if fit_audit.empty:
            return rebuilt_a0
    dates = fit_audit["formation_date"]
    arm_cfg = deepcopy(cfg)
    arm_cfg.pop("_cache", None)
    arm_cfg["v4_original_selector_arm"] = arm
    generated = build_alpha_targets(inputs["data"], {
        **signal, "refit_audit": fit_audit, "predictions": signal["predictions"].loc[
            signal["predictions"]["formation_date"].isin(dates)],
    }, arm_cfg, folder)
    if arm == "V2_A0":
        return generated
    archived = rebuilt_a0["targets"]
    updated = generated["targets"]
    combined_schedule = rebuilt_a0["schedule"].set_index("formation_date")
    substituted = generated["schedule"].set_index("formation_date")
    combined_schedule.loc[substituted.index, substituted.columns] = substituted
    return {
        "targets": MonthlyPanel({**archived.paths, **updated.paths},
                                {**archived.row_counts, **updated.row_counts}, columns=TARGET_COLUMNS),
        "schedule": combined_schedule.reset_index()[schedule.columns],
    }


def _verify_a0(original, rebuilt, audit_baseline):
    """Recompute V2 scores/target associations and check every archived partition."""
    columns = ["success", "status", "reason", "common_scoreable_stocks", "target_stocks",
               "target_weight_sum", "target_cash_weight", "cash_industry_slots"]
    left, right = (b["schedule"][CALENDAR_COLUMNS + columns].fillna({"reason": ""}).reset_index(drop=True)
                   for b in (original, rebuilt))
    pd.testing.assert_frame_equal(left, right, check_dtype=False, rtol=0, atol=TOLERANCE)
    early_date = left.loc[~left["success"], "formation_date"].min()
    if set(original["targets"].months) != set(rebuilt["targets"].months):
        raise AssertionError("The rebuilt V2 target partitions differ from the frozen formation dates")
    for formation in original["targets"].months:
        archived, proposed = (b["targets"].read(formation) for b in (original, rebuilt))
        pd.testing.assert_frame_equal(
            archived.sort_values("ts_code").reset_index(drop=True),
            proposed.sort_values("ts_code").reset_index(drop=True), check_dtype=False, check_exact=True,
        )
    for column in ["formation_date", "success"]:
        if column not in audit_baseline:
            raise ValueError(f"Original refit audit lacks {column}")
    comparison = left.merge(audit_baseline[["formation_date", "success"]], on="formation_date",
                            suffixes=("", "_refit"), validate="one_to_one")
    if len(comparison) != len(left) or not comparison["success"].eq(comparison["success_refit"]).all():
        raise AssertionError("Original refit outcomes and frozen V2 stock target schedule disagree")
    return pd.DataFrame([{"check": "original_v2_selection", "passed": True,
                          "formations": len(left), "first_frozen_failed_formation": early_date}])


def run_targets(inputs, cfg, run_dir, training):
    """Write approved targets and a separate authorization ledger for every arm."""
    folder = Path(run_dir) / "targets"
    folder.mkdir(parents=True, exist_ok=True)
    original = inputs["baseline"]
    arms = cfg["v4"]["arms"]
    states = training["state_audit"]
    signals = training["signals"]
    if set(arms) != set(signals):
        raise ValueError("Scored portfolios differ from the locked experiment matrix")
    if states.duplicated(["arm", "formation_date"]).any():
        raise ValueError("Model-state audit must contain one row per arm and formation")
    name_cap = float(cfg["portfolio"]["max_stock_target_weight"])
    rebuilt_a0 = _rebuild_rf_targets("V2_A0", signals["V2_A0"], inputs, cfg, original, None, folder / "V2_A0")
    parity = _verify_a0(original, rebuilt_a0, inputs["alpha"]["refit_audit"])
    a0_comparable_columns = CALENDAR_COLUMNS + ["success", "target_stocks", "target_weight_sum", "target_cash_weight"]
    # Eligibility is shared across all arms. Keep only identity and industry in memory.
    eligibility = {}
    for date in original["targets"].months:
        eligible = read_months(inputs["alpha"]["panel"], date, columns=NAME_COLUMNS, eligible_only=True)
        eligible["ts_code"] = eligible["ts_code"].astype(str)
        eligibility[date] = eligible.set_index("ts_code")[["index_code"]]

    books, detail = {}, []
    for arm, policy in arms.items():
        location = folder / arm
        location.mkdir(exist_ok=True)
        source = rebuilt_a0 if arm == "V2_A0" else _rebuild_rf_targets(
            arm, signals[arm], inputs, cfg, original, rebuilt_a0, location
        )
        schedule = source["schedule"].sort_values("formation_date").reset_index(drop=True).copy()
        pd.testing.assert_frame_equal(schedule[CALENDAR_COLUMNS],
                                      original["schedule"].sort_values("formation_date").reset_index(drop=True)[CALENDAR_COLUMNS],
                                      check_dtype=False, check_exact=True)
        state = states.loc[states["arm"].eq(arm)].set_index("formation_date")
        schedule_state = state.reindex(pd.DatetimeIndex(schedule["formation_date"]))
        if schedule_state[["model_status", "model_authorizes_rf_orders"]].isna().any().any():
            raise ValueError(f"{arm} is missing model-state decisions on the funded calendar")
        paths, counts, authorization = {}, {}, []
        prior = _target_frame()
        for index, row in enumerate(schedule.itertuples(index=False)):
            date, session = row.formation_date, row.execution_date
            current_rf = source["targets"].read(date)
            decision = state.loc[date]
            current_model = decision["model_status"]
            model_auth = bool(decision["model_authorizes_rf_orders"])
            if (not current_rf.empty and not model_auth) or (bool(row.success) and not model_auth):
                raise AssertionError(f"{arm} has RF selections without a qualified model on {date.date()}")
            selected, auth = authorize_target(
                current_rf, prior, eligibility[date], model_status=current_model, rf_orders_authorized=model_auth,
                target_budget=policy["target_budget"], unavailable_target_policy=policy["unavailable_target_policy"],
                name_cap=name_cap, formation_date=date, execution_date=session,
            )
            if auth["order_authorization"] == "qualified_rf":
                prior = selected
            if arm == "V2_A0":
                if bool(row.success) != auth["stock_orders_authorized"]:
                    raise AssertionError("V2 baseline authorization changed")
                paths[date] = source["targets"].paths[date]
            else:
                if auth["stock_orders_authorized"]:
                    schedule.loc[index, ["success", "status", "reason"]] = [True, "ready", ""]
                    schedule.loc[index, "target_cash_weight"] = max(0.0, 1.0 - auth["target_equity_weight"])
                    schedule.loc[index, "target_weight_sum"] = auth["target_equity_weight"]
                    schedule.loc[index, "target_stocks"] = len(selected)
                    if policy["target_budget"] == "stock_only_full_target" or auth["target_source"] in CONTINGENCY_SOURCES:
                        schedule.loc[index, "cash_industry_slots"] = 0
                else:
                    schedule.loc[index, ["success", "status", "reason"]] = [False, "skipped", auth["target_refusal_reason"]]
                    schedule.loc[index, ["target_weight_sum", "target_cash_weight", "target_stocks"]] = [np.nan, np.nan, 0]
                paths[date] = write_month_partition(location / "funded_targets", date, selected)
            counts[date] = len(selected)
            authorization.append({"arm": arm, "formation_date": date, "execution_date": session, **auth,
                                  "rf_fallback_reason": decision.get("fallback_reason", ""),
                                  "rf_selected_stock_count": len(current_rf), "v2_industry_cash_slots": row.cash_industry_slots})
        panel = MonthlyPanel(paths, counts, columns=TARGET_COLUMNS)
        auth_frame = pd.DataFrame(authorization)
        if arm == "V2_A0":
            pd.testing.assert_frame_equal(schedule[a0_comparable_columns],
                                          original["schedule"][a0_comparable_columns],
                                          check_dtype=False, atol=TOLERANCE, rtol=0)
        if not schedule["success"].eq(auth_frame["stock_orders_authorized"]).all():
            raise AssertionError(f"{arm} engine handoff disagrees with target authorization")
        atomic_json(location / "funded_targets_manifest.json", panel.manifest())
        schedule.to_csv(location / "funded_schedule.csv", index=False)
        auth_frame.to_csv(location / "authorization.csv", index=False)
        books[arm] = {"targets": panel, "schedule": schedule, "authorization": auth_frame}
        detail.append(auth_frame)
    audit = pd.concat(detail, ignore_index=True)
    audits = Path(run_dir) / "audits"
    audits.mkdir(exist_ok=True)
    audit.to_csv(audits / "target_budget_audit.csv", index=False)
    parity.to_csv(audits / "target_parity.csv", index=False)
    return {"books": books, "audit": audit, "parity": parity}
