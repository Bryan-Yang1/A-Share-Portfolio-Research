"""Matched funded results and descriptive analysis of the changed selections."""

from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.core.diagnostics import performance_stats
from portfolio_execution.equity_simulator.core.panels import iter_months

_COMPARISONS = (
    ("RF_SIZE", "RF_BASE"),
    ("RF_SIZE_VALUE", "RF_BASE"),
    ("RF_SIZE_VALUE", "RF_SIZE"),
)
_TARGET_FIELDS = ["formation_date", "execution_date", "ts_code", "index_code", "target_weight"]
_KEYS = ["formation_date", "ts_code"]


def _matched_daily(daily_by_arm):
    parts = {}
    required = [
        "trade_date", "nav", "net_return", "costs_cash", "cost_return",
        "turnover_one_way", "achieved_equity_weight_at_close", "stock_count",
        "unfilled_buy_notional_cny", "unfilled_sell_notional_cny",
    ]
    baseline_dates = None
    for arm, daily in daily_by_arm.items():
        frame = daily[required].copy()
        frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="raise").dt.normalize()
        frame = frame.sort_values("trade_date").set_index("trade_date")
        if frame.empty or frame.index.hasnans or frame.index.has_duplicates:
            raise ValueError(f"{arm} must have one funded result per trading date.")
        if not np.isfinite(frame.to_numpy(dtype=float)).all() or frame.nav.le(0).any():
            raise ValueError(f"{arm} has invalid funded daily values.")
        if baseline_dates is None:
            baseline_dates = frame.index
        if not baseline_dates.equals(frame.index):
            raise ValueError(f"{arm} has a different funded trading calendar.")
        frame["portfolio"] = arm
        frame["rebased_nav"] = (1 + frame.net_return).cumprod()
        frame["drawdown"] = frame.rebased_nav / frame.rebased_nav.cummax().clip(lower=1) - 1
        parts[arm] = frame.reset_index()
    return pd.concat(parts.values(), ignore_index=True), baseline_dates


def _performance(daily, windows, annualization):
    records = []
    for period, mask in windows.items():
        for arm, frame in daily.loc[mask].groupby("portfolio", sort=False):
            stats = performance_stats(frame.net_return, annualization)
            records.append({
                "period": period,
                "portfolio": arm,
                "first_date": frame.trade_date.min(),
                "last_date": frame.trade_date.max(),
                **stats,
                "annual_one_way_turnover": frame.turnover_one_way.mean() * annualization,
                "annual_cost_over_nav": frame.cost_return.mean() * annualization,
                "total_cost_cny": frame.costs_cash.sum(),
                "mean_equity_weight": frame.achieved_equity_weight_at_close.mean(),
                "mean_holdings": frame.stock_count.mean(),
                "logged_unfilled_buy_notional_cny": frame.unfilled_buy_notional_cny.sum(),
                "logged_unfilled_sell_notional_cny": frame.unfilled_sell_notional_cny.sum(),
            })
    return pd.DataFrame(records)


def _paired_months(daily, funded_dates, trading_calendar, split_date):
    months = funded_dates.to_period("M")
    if trading_calendar is None:
        # The daily ledger alone cannot establish whether endpoint months were complete.
        complete_months = months.unique()[1:-1]
    else:
        calendar = pd.DatetimeIndex(trading_calendar).normalize().unique().sort_values()
        complete_months = [
            month for month in months.unique()
            if calendar[-1] >= month.end_time.normalize()
            and funded_dates[months == month].equals(calendar[calendar.to_period("M") == month])
        ]
    monthly = daily.assign(month=daily.trade_date.dt.to_period("M"))
    returns = monthly.groupby(["month", "portfolio"]).net_return.agg(
        lambda values: (1 + values).prod() - 1
    ).unstack("portfolio")
    comparisons, summaries = [], []
    for arm, comparator in _COMPARISONS:
        pair = pd.DataFrame({
            "month": returns.index,
            "portfolio": arm,
            "comparator": comparator,
            "net_return": returns[arm].to_numpy(),
            "comparator_net_return": returns[comparator].to_numpy(),
        })
        pair["net_difference"] = pair.net_return - pair.comparator_net_return
        pair["complete_month"] = pair.month.isin(complete_months)
        comparisons.append(pair)
        prior = pair.month.dt.end_time.lt(split_date)
        later = pair.month.dt.start_time.ge(split_date)
        for period, select in (("full", pair.complete_month), ("before_split", prior), ("from_split", later)):
            delta = pair.loc[select & pair.complete_month, "net_difference"]
            summaries.append({
                "period": period, "portfolio": arm, "comparator": comparator,
                "complete_months": len(delta), "mean_monthly_net_difference": delta.mean(),
                "median_monthly_net_difference": delta.median(),
                "fraction_positive": delta.gt(0).mean(),
            })
    return pd.concat(comparisons, ignore_index=True), pd.DataFrame(summaries)


def _target_frames(targets_by_arm, membership, funded_dates):
    context = membership[_KEYS + ["size_group", "value_group", "market_cap_cny", "F02", "adv_cny"]].copy()
    context["formation_date"] = pd.to_datetime(context.formation_date, errors="raise").dt.normalize()
    context["ts_code"] = context.ts_code.astype(str)
    targets = {}
    for arm, panel in targets_by_arm.items():
        parts = [frame for _, frame in iter_months(panel, _TARGET_FIELDS)]
        frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=_TARGET_FIELDS)
        for name in ("formation_date", "execution_date"):
            frame[name] = pd.to_datetime(frame[name], errors="raise").dt.normalize()
        frame["ts_code"] = frame.ts_code.astype(str)
        frame = frame.loc[frame.execution_date.isin(funded_dates)]
        frame = frame.merge(context, on=_KEYS, how="left", validate="one_to_one", indicator=True)
        if frame["_merge"].ne("both").any():
            raise ValueError(f"{arm} contains targets outside the recorded grouping universe.")
        targets[arm] = frame.drop(columns="_merge").sort_values(_KEYS, ignore_index=True)
    return targets


def _target_exposure(targets, split_date):
    # These are intended NAV weights at formation. Daily funded equity is
    # measured independently in performance_summary.
    parts, liquidity_parts = [], []
    for arm, frame in targets.items():
        dates = frame[["formation_date", "execution_date"]].drop_duplicates().set_index("formation_date")
        grouped = frame.assign(size_value_group=frame.size_group.str.cat(frame.value_group, sep=" / "))
        categories = {
            "size_group": ("small", "large", "unavailable"),
            "value_group": ("low", "high", "unavailable"),
            "size_value_group": tuple(
                f"{size} / {value}" for size in ("small", "large", "unavailable")
                for value in ("low", "high", "unavailable")
            ),
        }
        for dimension, groups in categories.items():
            weights = grouped.groupby(["formation_date", dimension], observed=True).target_weight.sum().unstack(
                fill_value=0
            )
            weights = weights.reindex(index=dates.index, columns=groups, fill_value=0)
            weights = weights.rename_axis(columns="group")
            part = weights.stack().rename("target_nav_weight").reset_index().join(dates, on="formation_date")
            part["portfolio"] = arm
            part["dimension"] = dimension
            parts.append(part)
        valid_adv = frame.adv_cny.where(np.isfinite(frame.adv_cny) & frame.adv_cny.gt(0))
        with_adv = frame.assign(adv_cny=valid_adv, weight_with_adv=frame.target_weight.where(valid_adv.notna(), 0))
        by_date = with_adv.groupby("formation_date")
        liquidity = by_date.agg(
            median_target_adv_cny=("adv_cny", "median"),
            target_equity_weight=("target_weight", "sum"),
            target_nav_weight_with_adv=("weight_with_adv", "sum"),
        ).join(dates).reset_index()
        liquidity["portfolio"] = arm
        liquidity_parts.append(liquidity)
    detail = pd.concat(parts, ignore_index=True)
    liquidity = pd.concat(liquidity_parts, ignore_index=True)
    summary_parts, liquidity_summary = [], []
    for period in ("full", "before_split", "from_split"):
        window = _in_period(detail.execution_date, period, split_date)
        summary = detail.loc[window].groupby(["portfolio", "dimension", "group"]).target_nav_weight.agg(
            mean_target_nav_weight="mean", formations="size"
        ).reset_index()
        summary.insert(0, "period", period)
        summary_parts.append(summary)
        window = _in_period(liquidity.execution_date, period, split_date)
        adv_summary = liquidity.loc[window].groupby("portfolio").agg(
            median_of_monthly_target_adv_cny=("median_target_adv_cny", "median"),
            mean_target_equity_weight=("target_equity_weight", "mean"),
            mean_target_nav_weight_with_adv=("target_nav_weight_with_adv", "mean"),
            formations=("formation_date", "size"),
        ).reset_index()
        adv_summary.insert(0, "period", period)
        liquidity_summary.append(adv_summary)
    return detail, pd.concat(summary_parts, ignore_index=True), pd.concat(liquidity_summary, ignore_index=True)


def _in_period(dates, period, split_date):
    if period == "before_split":
        return dates.lt(split_date)
    if period == "from_split":
        return dates.ge(split_date)
    return dates.notna()


def _matched_swaps(targets, alpha_source_run, funded_dates):
    label_columns = _KEYS + [
        "target_entry_at", "target_exit_at", "label_available_at", "forward_return",
        "return_status", "cohort_passed",
    ]
    last_date = funded_dates[-1] + pd.Timedelta(days=1)
    labels = {}
    for formation in targets["RF_BASE"].formation_date.unique():
        path = Path(alpha_source_run) / "models" / "labels" / f"month={formation:%Y-%m}" / "part.parquet"
        frame = pd.read_parquet(path, columns=label_columns)
        frame["formation_date"] = pd.to_datetime(frame.formation_date, errors="raise").dt.normalize()
        frame["ts_code"] = frame.ts_code.astype(str)
        frame["target_entry_at"] = pd.to_datetime(frame.target_entry_at)
        frame["target_exit_at"] = pd.to_datetime(frame.target_exit_at)
        frame["label_available_at"] = pd.to_datetime(frame.label_available_at)
        frame = frame.loc[
            frame.cohort_passed.fillna(False)
            & frame.target_entry_at.dt.normalize().isin(funded_dates)
            & frame.target_exit_at.dt.normalize().isin(funded_dates)
        ].copy()
        observed = np.isfinite(frame.forward_return) & frame.label_available_at.lt(last_date)
        frame["forward_return"] = frame.forward_return.where(observed)
        labels[pd.Timestamp(formation)] = frame

    details, months = [], []
    for arm, comparator in _COMPARISONS:
        new = targets[arm].set_index(_KEYS).sort_index()
        old = targets[comparator].set_index(_KEYS).sort_index()
        for formation, outcome in labels.items():
            if outcome.empty:
                continue
            date_selector = slice(formation, formation)
            new_month = new.loc[date_selector, :].reset_index()
            old_month = old.loc[date_selector, :].reset_index()
            added = new_month.loc[~new_month.ts_code.isin(old_month.ts_code)].copy()
            removed = old_month.loc[~old_month.ts_code.isin(new_month.ts_code)].copy()
            entrants = added.assign(side="entrant")
            exits = removed.assign(side="exit")
            changed = pd.concat([entrants, exits], ignore_index=True)
            changed = changed.merge(
                outcome[_KEYS + ["forward_return", "return_status"]],
                on=_KEYS, how="left", validate="one_to_one",
            )
            changed["portfolio"] = arm
            changed["comparator"] = comparator
            details.append(changed)
            data = {}
            for side, block in changed.groupby("side"):
                observed = block.loc[block.forward_return.notna()]
                observed_weight = observed.target_weight.sum()
                contribution = (observed.target_weight * observed.forward_return).sum()
                data[side] = {
                    "names": len(block), "target_weight": block.target_weight.sum(),
                    "observed_weight": observed_weight, "observed_names": len(observed),
                    "observed_contribution": contribution,
                    "observed_weighted_return": contribution / observed_weight if observed_weight else np.nan,
                }
            empty = dict.fromkeys(("names", "target_weight", "observed_weight",
                                   "observed_names", "observed_contribution"), 0)
            empty["observed_weighted_return"] = np.nan
            entrant = data.get("entrant", empty)
            exit_ = data.get("exit", empty)
            complete = entrant["names"] == entrant["observed_names"] and exit_["names"] == exit_["observed_names"]
            months.append({
                "portfolio": arm, "comparator": comparator, "formation_date": formation,
                "execution_date": outcome.target_entry_at.min().normalize(),
                "all_changed_outcomes_observed": complete,
                "gross_swap_contribution": (
                    entrant["observed_contribution"] - exit_["observed_contribution"] if complete else np.nan
                ),
                "entrant_minus_exit_return_observed": entrant["observed_weighted_return"] - exit_["observed_weighted_return"],
                **{f"entrant_{key}": value for key, value in entrant.items()},
                **{f"exit_{key}": value for key, value in exit_.items()},
            })
    detail_columns = _TARGET_FIELDS + ["size_group", "value_group", "market_cap_cny", "F02", "adv_cny",
                                       "side", "forward_return", "return_status", "portfolio", "comparator"]
    month_columns = ["portfolio", "comparator", "formation_date", "execution_date",
                     "all_changed_outcomes_observed", "gross_swap_contribution",
                     "entrant_minus_exit_return_observed"] + [
        f"{side}_{key}" for side in ("entrant", "exit") for key in (
            "names", "target_weight", "observed_weight", "observed_names",
            "observed_contribution", "observed_weighted_return",
        )
    ]
    return pd.DataFrame(months, columns=month_columns), (
        pd.concat(details, ignore_index=True) if details else pd.DataFrame(columns=detail_columns)
    )


def _swap_summary(swap_monthly):
    records = []
    for (arm, comparator), frame in swap_monthly.groupby(["portfolio", "comparator"], sort=False):
        changed = frame.loc[frame.entrant_names.gt(0) | frame.exit_names.gt(0)]
        total_weight = changed.entrant_target_weight.sum() + changed.exit_target_weight.sum()
        observed_weight = changed.entrant_observed_weight.sum() + changed.exit_observed_weight.sum()
        contribution = changed.gross_swap_contribution.dropna()
        records.append({
            "portfolio": arm, "comparator": comparator,
            "mature_formations": len(frame), "formations_with_swaps": len(changed),
            "mean_entrant_names_per_formation": frame.entrant_names.mean(),
            "mean_exit_names_per_formation": frame.exit_names.mean(),
            "observed_share_of_changed_target_weight": observed_weight / total_weight if total_weight else np.nan,
            "complete_changed_formations": len(contribution),
            "mean_gross_swap_contribution_complete_changed": contribution.mean(),
            "mean_entrant_minus_exit_return_observed": changed.entrant_minus_exit_return_observed.mean(),
        })
    return pd.DataFrame(records, columns=[
        "portfolio", "comparator", "mature_formations", "formations_with_swaps",
        "mean_entrant_names_per_formation", "mean_exit_names_per_formation",
        "observed_share_of_changed_target_weight", "complete_changed_formations",
        "mean_gross_swap_contribution_complete_changed", "mean_entrant_minus_exit_return_observed",
    ])


def _fallbacks(grouping_audit):
    frame = grouping_audit.copy()
    frame["fallback_reason"] = frame.fallback_reason.fillna("").replace("", "none")
    branches = frame.groupby(["variant", "fallback_reason"]).size().rename("audit_rows").reset_index()
    industry_months = frame.drop_duplicates(["variant", "fallback_reason", "formation_date", "index_code"])
    affected = industry_months.groupby(["variant", "fallback_reason"]).size().rename("industry_months").reset_index()
    return branches.merge(affected, on=["variant", "fallback_reason"], validate="one_to_one")


def analyze_results(
    daily_by_arm, targets_by_arm, grouping_audit, group_membership, alpha_source_run,
    output_dir, *, split_date="2019-01-01", trading_calendar=None, annualization=252,
):
    """Write matched results and return report tables. The period split is descriptive."""
    expected = {"RF_BASE", "RF_SIZE", "RF_SIZE_VALUE"}
    if set(daily_by_arm) != expected or set(targets_by_arm) != expected:
        raise ValueError("Provide daily results and targets for RF_BASE, RF_SIZE and RF_SIZE_VALUE.")
    daily, dates = _matched_daily(daily_by_arm)
    split = pd.Timestamp(split_date).normalize()
    windows = {
        "full": daily.trade_date.notna(),
        "before_split": daily.trade_date.lt(split),
        "from_split": daily.trade_date.ge(split),
    }
    targets = _target_frames(targets_by_arm, group_membership, dates)
    paired_monthly, paired_summary = _paired_months(daily, dates, trading_calendar, split)
    exposure_monthly, exposure, liquidity = _target_exposure(targets, split)
    swap_monthly, swap_detail = _matched_swaps(targets, alpha_source_run, dates)
    results = {
        "performance_summary": _performance(daily, windows, annualization),
        "paired_monthly": paired_monthly,
        "paired_summary": paired_summary,
        "group_exposure": exposure,
        "group_exposure_monthly": exposure_monthly,
        "liquidity_summary": liquidity,
        "fallback_summary": _fallbacks(grouping_audit),
        "swap_summary": _swap_summary(swap_monthly),
        "swap_monthly": swap_monthly,
        "swap_detail": swap_detail,
        "daily_comparison": daily,
    }
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(folder / f"{name}.csv", index=False)
    return results


def plot_results(results):
    """Plot funded NAV, drawdowns and target small-stock weight."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")
    exposure = results["group_exposure_monthly"]
    exposure = exposure.loc[exposure.dimension.eq("size_group") & exposure.group.eq("small")]
    for arm, frame in results["daily_comparison"].groupby("portfolio", sort=False):
        (nav_line,) = axes[0].plot(frame.trade_date, frame.rebased_nav, label=arm)
        axes[1].plot(frame.trade_date, frame.drawdown, color=nav_line.get_color())
        group = exposure.loc[exposure.portfolio.eq(arm)].sort_values("execution_date")
        axes[2].plot(group.execution_date, group.target_nav_weight, color=nav_line.get_color())
    axes[0].set(ylabel="Net NAV / initial NAV")
    axes[1].set(ylabel="Drawdown")
    axes[2].set(ylabel="Target small-stock weight", xlabel="Trading date")
    axes[0].legend()
    for axis in axes[1:]:
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    for axis in axes:
        axis.grid(alpha=0.2)
    return fig
