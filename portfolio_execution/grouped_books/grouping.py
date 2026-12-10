"""Conditional selection using frozen V2 scores and formation-time characteristics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.panels import read_months
from portfolio_execution.equity_simulator.reference import TARGET_COLUMNS, _target_frame


VARIANTS = ("RF_BASE", "RF_SIZE", "RF_SIZE_VALUE")
KEYS = ["formation_date", "ts_code"]
IDENTITY_COLUMNS = [*KEYS, "index_code", "eligible"]
CHARACTERISTICS = ["market_cap_cny", "F02"]
SIZE_GROUPS = ("small", "large")
VALUE_GROUPS = ("low", "high")
AUDIT_COLUMNS = [
    "formation_date", "index_code", "variant", "size_group", "value_group",
    "eligible_count", "target_count", "status", "fallback_reason",
    "market_cap_median", "book_to_market_median",
]


def load_scoreable_pool(formation, panel, predictions, raw_panel, *, require_all_scores=True):
    """Load one formation, applying V2's eligibility and finite-score conditions."""
    date = pd.Timestamp(formation).normalize()
    identities = read_months(panel, date, columns=IDENTITY_COLUMNS)
    score_columns = ["score", "score_all_features"] if require_all_scores else ["score"]
    dates = pd.to_datetime(predictions["formation_date"], errors="raise").dt.normalize()
    scores = predictions.loc[dates.eq(date), [*KEYS, *score_columns]].copy()
    raw_columns = [*CHARACTERISTICS]
    if "adv_cny" in raw_panel:
        raw_columns.append("adv_cny")
    raw = read_months(raw_panel, date, columns=[*KEYS, *raw_columns])
    for frame in (identities, scores, raw):
        frame["formation_date"] = pd.to_datetime(frame["formation_date"], errors="raise").dt.normalize()
        frame["ts_code"] = frame["ts_code"].astype(str)

    pool = identities.merge(scores, on=KEYS, how="left", validate="one_to_one")
    scoreable = pool["eligible"].fillna(False).astype(bool)
    for column in score_columns:
        pool[column] = pd.to_numeric(pool[column], errors="coerce")
        scoreable &= np.isfinite(pool[column])
    return pool.loc[scoreable].merge(raw, on=KEYS, how="left", validate="one_to_one")


def _proportional_slots(counts, slots):
    """Assign integer slots by largest remainder with ties in group order."""
    total = sum(counts)
    quotients, remainders = zip(*(divmod(slots * count, total) for count in counts))
    result = list(quotients)
    order = sorted(range(len(counts)), key=lambda index: (-remainders[index], index))
    for index in order[: slots - sum(result)]:
        result[index] += 1
    return result


def _split(candidates, column, groups, slots, minimum, characteristic):
    children = [candidates.loc[candidates[column].eq(group)] for group in groups]
    if candidates[column].eq("unavailable").any():
        return [("all", candidates, slots)], f"missing_{characteristic}"
    counts = [len(child) for child in children]
    if min(counts) < minimum:
        return [("all", candidates, slots)], f"thin_{characteristic}_child"
    return list(zip(groups, children, _proportional_slots(counts, slots))), ""


def select_grouped_targets(pool, baseline_targets, *, min_group_size=10):
    """Return target frames, branch decisions and stock group labels for one formation.

    Market-wide cutoffs use the full V2 scoreable pool. Size is split at the
    median positive market cap. Observed book-to-market is split at its own
    median within each market-wide size branch. Values equal to a cutoff
    belong to the lower group. Industry slots are assigned proportionally
    to the eligible counts by largest remainder, breaking ties small first
    or low book-to-market first. The second split preserves the size slots.

    A missing market cap in an industry or a size child below the minimum
    restores that industry's original V2 ranking. A missing book-to-market
    value or a thin value child restores ranking within its industry-size
    parent. No candidate is removed for missing attributes. Empty baseline
    target partitions remain empty for every variant. Target frames keep
    the V2 schema and RF_BASE identifier for the shared execution engine.
    """
    if not isinstance(min_group_size, (int, np.integer)) or isinstance(min_group_size, bool) or min_group_size < 1:
        raise ValueError("min_group_size must be a positive integer")
    candidates = pool.copy()
    candidates["index_code"] = candidates["index_code"].astype(str)
    candidates["ts_code"] = candidates["ts_code"].astype(str)
    if candidates["ts_code"].duplicated().any():
        raise ValueError("The scoreable pool must contain one row per stock for a single formation")
    formation_dates = pd.concat([candidates["formation_date"], baseline_targets["formation_date"]])
    if len(formation_dates) and (formation_dates.isna().any() or formation_dates.nunique() != 1):
        raise ValueError("Candidates and baseline targets must have the same formation date")
    for column in CHARACTERISTICS:
        numeric = pd.to_numeric(candidates[column], errors="coerce").astype(float)
        candidates[column] = numeric.where(np.isfinite(numeric))

    cap = candidates["market_cap_cny"].where(candidates["market_cap_cny"].gt(0))
    candidates["market_cap_cny"] = cap
    cap_cutoff = cap.median() if cap.notna().any() else np.nan
    candidates["size_group"] = np.where(cap.isna(), "unavailable", np.where(cap.le(cap_cutoff), "small", "large"))
    candidates["value_group"] = "unavailable"
    value_cutoffs = {}
    for size in SIZE_GROUPS:
        observed = candidates["size_group"].eq(size) & candidates["F02"].notna()
        if observed.any():
            value = candidates.loc[observed, "F02"]
            value_cutoffs[size] = value.median()
            candidates.loc[observed, "value_group"] = np.where(value.le(value_cutoffs[size]), "low", "high")

    candidates = candidates.sort_values(["score", "ts_code"], ascending=[False, True], kind="stable")
    industries = {name: group for name, group in candidates.groupby("index_code", sort=False)}
    original = baseline_targets.loc[:, list(TARGET_COLUMNS)].copy()
    if original["ts_code"].duplicated().any():
        raise ValueError("Baseline target partition contains duplicate stocks")
    result_records = {variant: [] for variant in VARIANTS[1:]}
    audit = []

    for industry, baseline in original.groupby("index_code", sort=True):
        group = industries.get(str(industry))
        count = len(baseline)
        if group is None or set(group.head(count)["ts_code"]) != set(baseline["ts_code"]):
            raise ValueError(f"Scoreable pool does not reproduce baseline V2 selection for {industry}")
        template = baseline.iloc[0].to_dict()
        if not baseline["target_weight"].eq(template["target_weight"]).all():
            raise ValueError(f"Baseline V2 weights must be equal within {industry}")
        if not baseline["execution_date"].eq(template["execution_date"]).all():
            raise ValueError(f"Baseline V2 targets must share an execution date within {industry}")
        selected_scores = group.set_index("ts_code").loc[baseline["ts_code"], "score"].to_numpy()
        if not np.array_equal(selected_scores, baseline["score"].to_numpy()):
            raise ValueError(f"Saved V2 scores disagree with the candidate pool for {industry}")

        def emit(variant, size, value, names, slots, reason=""):
            audit.append({
                "formation_date": template["formation_date"], "index_code": industry,
                "variant": variant, "size_group": size, "value_group": value,
                "eligible_count": len(names), "target_count": slots,
                "status": "fallback" if reason else "selected", "fallback_reason": reason,
                "market_cap_median": cap_cutoff, "book_to_market_median": value_cutoffs.get(size, np.nan),
            })
            if variant != "RF_BASE":
                result_records[variant].extend(
                    {**template, "ts_code": stock.ts_code, "score": stock.score}
                    for stock in names.head(slots).itertuples(index=False)
                )

        emit("RF_BASE", "all", "all", group, count)
        size_branches, size_fallback = _split(group, "size_group", SIZE_GROUPS, count, min_group_size, "size")
        for size, parent, size_slots in size_branches:
            emit("RF_SIZE", size, "all", parent, size_slots, size_fallback)
            if size_fallback:
                emit("RF_SIZE_VALUE", size, "all", parent, size_slots, size_fallback)
                continue
            value_branches, value_fallback = _split(parent, "value_group", VALUE_GROUPS, size_slots, min_group_size, "book_to_market")
            for value, names, slots in value_branches:
                emit("RF_SIZE_VALUE", size, value, names, slots, value_fallback)

    targets = {"RF_BASE": original, **{variant: _target_frame(rows) for variant, rows in result_records.items()}}
    expected = original.groupby(original["index_code"].astype(str))["target_weight"].agg(["size", "sum"])
    for variant, frame in targets.items():
        actual = frame.groupby(frame["index_code"].astype(str))["target_weight"].agg(["size", "sum"])
        if (
            not actual.index.equals(expected.index)
            or not np.array_equal(actual["size"], expected["size"])
            or not np.array_equal(actual["sum"], expected["sum"])
            or frame["ts_code"].duplicated().any()
        ):
            raise AssertionError(f"{variant} changed V2's industry counts or target budgets")
        candidates[f"selected_{variant}"] = candidates["ts_code"].isin(frame["ts_code"])
    return targets, pd.DataFrame.from_records(audit, columns=AUDIT_COLUMNS), candidates.reset_index(drop=True)
