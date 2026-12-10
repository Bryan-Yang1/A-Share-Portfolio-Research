"""Historical robustness of a fixed 20% global allocation around the V5 sleeve."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from release_workspace import read_archived_json
from evaluation.portfolio_metrics import DEFAULT_STRESS_WINDOWS
from data_preparation.mark_alignment import load_inputs
from data_preparation.global_inputs import ASSETS
from portfolio_execution.allocation_ledger import run_allocation_backtest

from .allocation import ALLOCATION_RUN, _match_rows, _read_targets


FUND_CASH = "CNY_CASH"
BASKET = "FIXED_BASKET"
DEFENSIVE = "BIL_IEF_GLD"
PRIMARY_ARMS = ("V5", FUND_CASH, BASKET)
FOREIGN_ARMS = (BASKET, DEFENSIVE, *(f"ONLY_{asset}" for asset in ASSETS))
PERIODS = {
    "Full sample": (None, None),
    "2013–2017": (None, "2017-12-31"),
    "2018–2021": ("2017-12-31", "2021-12-31"),
    "2022–Sep 2026": ("2021-12-31", None),
}
OBSERVED_FX = "observed_spot_fx"
CONSTANT_FX = "constant_fx_counterfactual"
BLOCK_MONTHS = 6
BOOTSTRAP_DRAWS = 10_000


def _fund_wealth(path, dates):
    fund = pd.read_csv(path, parse_dates=["date"]).set_index("date", verify_integrity=True).sort_index()
    wealth = fund["wealth_per_100_cny"]
    if not np.isfinite(wealth).all() or not wealth.gt(0).all() or wealth.index.max() < dates[-1]:
        raise ValueError("The published cash fund wealth must be positive and cover the replay.")
    latest = pd.Series(wealth.index, index=wealth.index).reindex(dates, method="ffill")
    age = (latest.index.to_series() - latest).dt.days
    if age.isna().any() or age.max() > 7:
        raise ValueError("Cash fund valuation marks are missing or older than seven calendar days.")
    aligned = wealth.reindex(dates, method="ffill")
    audit = pd.DataFrame({"marks": [len(dates)], "forward_filled_marks": [age.gt(0).sum()],
                          "max_mark_age_days": [age.max()], "cash_fund_cagr": [(aligned.iloc[-1] / aligned.iloc[0])
                          ** (252 / (len(aligned) - 1)) - 1]})
    return aligned / aligned.iloc[0], audit


def _control_targets(archive):
    original = _match_rows(_read_targets(archive, "targets"), PRIMARY_ARMS)
    fixed = _match_rows(original, (BASKET,))
    budget = fixed[list(ASSETS)].sum(axis=1)
    if not np.allclose(budget, 0.20) or not np.allclose(fixed["V5"], 0.80):
        raise ValueError("The source fixed basket must hold a 20% foreign budget and 80% V5 at each reset.")
    templates = [(DEFENSIVE, ("BIL", "IEF", "GLD")), *((f"ONLY_{asset}", (asset,)) for asset in ASSETS)]
    alternatives = []
    for name, assets in templates:
        targets = fixed.assign(arm=name)
        for asset in ASSETS:
            targets[asset] = budget / len(assets) if asset in assets else 0.0
        alternatives.append(targets)
    return pd.concat([original, *alternatives], ignore_index=True)


def _bounds(dates, start, end):
    left = dates[0] if start is None else dates[dates.searchsorted(pd.Timestamp(start), side="right") - 1]
    right = dates[-1] if end is None else dates[dates.searchsorted(pd.Timestamp(end), side="right") - 1]
    if left >= right or (start is not None and pd.Timestamp(start) < dates[0]):
        raise ValueError(f"Invalid evaluation window {start} to {end} for {dates[0]} to {dates[-1]}.")
    return left, right


def _rebase(nav, start, end):
    path = nav.loc[start:end]
    initial = start == nav.index[0]
    opening = 1.0 if initial else path.iloc[0]
    normalized = path.div(opening)
    if initial:
        high = normalized.cummax().clip(lower=1)
    else:
        high = normalized.cummax()
    return normalized, normalized.div(high).sub(1)


def _monthly_returns(nav):
    monthly = nav.groupby(nav.index.to_period("M")).last().pct_change(fill_method=None)
    # The first month begins at the funding mark and the archive ends mid-month.
    return monthly.iloc[1:-1]


def _bootstrap_mean(monthly, rng):
    n = len(monthly)
    block_count = (n + BLOCK_MONTHS - 1) // BLOCK_MONTHS
    starts = rng.integers(n, size=(BOOTSTRAP_DRAWS, block_count, 1))
    indices = ((starts + np.arange(BLOCK_MONTHS)) % n).reshape(BOOTSTRAP_DRAWS, -1)[:, :n]
    bootstrap = monthly.to_numpy()[indices].mean(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return low, high


def _period_statistics(nav, fx_mode):
    monthly = _monthly_returns(nav)
    period_rows, intervals, downside = [], [], []
    rng = np.random.default_rng(10503)
    for label, dates in PERIODS.items():
        start, end = _bounds(nav.index, *dates)
        paths, drawdowns = _rebase(nav, start, end)
        daily_returns = paths.pct_change(fill_method=None).iloc[1:]
        cagr = paths.iloc[-1] ** (252 / len(daily_returns)) - 1
        period_rows.extend({"period": label, "fx_mode": fx_mode, "arm": arm, "start_mark": start,
                            "end_mark": end, "sessions": len(daily_returns), "cagr": cagr[arm],
                            "cagr_gap_vs_fund_cash": cagr[arm] - cagr[FUND_CASH],
                            "volatility": daily_returns[arm].std() * np.sqrt(252),
                            "max_drawdown": drawdowns[arm].min(),
                            "max_drawdown_gap_vs_fund_cash": drawdowns[arm].min() - drawdowns[FUND_CASH].min()}
                           for arm in nav.columns)
        sampled = monthly.loc[(monthly.index > start.to_period("M")) & (monthly.index <= end.to_period("M"))]
        if len(sampled) < 2 * BLOCK_MONTHS:
            continue
        strategies = sampled.loc[:, list(FOREIGN_ARMS)]
        gaps = strategies.subtract(sampled[FUND_CASH], axis=0)
        for arm in gaps:
            low, high = _bootstrap_mean(gaps[arm], rng)
            intervals.append({"period": label, "fx_mode": fx_mode, "arm": arm, "months": len(gaps),
                              "mean_monthly_gap": gaps[arm].mean(), "interval_low": low, "interval_high": high,
                              "positive_gap_fraction": gaps[arm].gt(0).mean(), "block_months": BLOCK_MONTHS,
                              "bootstrap_draws": BOOTSTRAP_DRAWS})
        monthly_core = sampled["V5"]
        tail = monthly_core.nsmallest(int(np.ceil(len(sampled) / 10))).index
        states = {"All complete months": sampled.index, "Core negative months": monthly_core[monthly_core.lt(0)].index,
                  "Worst 10% of core months": tail}
        for state, selected in states.items():
            subset = sampled.loc[selected]
            for arm in subset:
                downside.append({"period": label, "fx_mode": fx_mode, "state": state, "months": len(subset),
                                 "arm": arm, "mean_monthly_return": subset[arm].mean(),
                                 "mean_gap_vs_fund_cash": (subset[arm] - subset[FUND_CASH]).mean(),
                                 "outperformance_fraction": subset[arm].gt(subset[FUND_CASH]).mean()})
    monthly = monthly.rename_axis("month").stack().rename("monthly_return").reset_index()
    monthly["month"] = monthly["month"].astype(str)
    return pd.DataFrame(period_rows), pd.DataFrame(intervals), pd.DataFrame(downside), monthly.assign(fx_mode=fx_mode)


def _stress_statistics(nav, fx_mode):
    rows = []
    for label, dates in DEFAULT_STRESS_WINDOWS.items():
        start, end = _bounds(nav.index, *dates)
        paths, drawdown = _rebase(nav, start, end)
        returns = paths.iloc[-1] - 1
        rows.extend({"window": label, "fx_mode": fx_mode, "arm": arm, "start_mark": start, "end_mark": end,
                     "window_return": returns[arm], "gap_vs_fund_cash": returns[arm] - returns[FUND_CASH],
                     "window_max_drawdown": drawdown[arm].min()} for arm in nav.columns)
    return pd.DataFrame(rows)


def _pnl_components(daily, levels, usd_marks, fx_marks):
    local_returns = usd_marks.pct_change(fill_method=None).fillna(0)
    spot_returns = fx_marks.pct_change(fill_method=None).fillna(0)
    valuation_returns = levels.pct_change(fill_method=None).fillna(0)
    components = {}
    for arm in (BASKET, FUND_CASH):
        rows = daily.loc[daily["arm"].eq(arm)].set_index("date").sort_index()
        nav = rows["nav"]
        prior = nav.shift(fill_value=1)
        weights = rows[[f"weight_{asset}" for asset in levels]].rename(columns=lambda col: col[7:])
        holdings = weights.shift(fill_value=0).mul(prior, axis=0)
        local = holdings[list(ASSETS)] * local_returns
        parts = local.rename(columns=lambda asset: f"{asset} local return")
        parts["Spot FX"] = holdings[list(ASSETS)].sum(axis=1) * spot_returns
        parts["Local return × spot FX"] = local.sum(axis=1) * spot_returns
        parts["V5 sleeve"] = holdings["V5"] * valuation_returns["V5"]
        parts["ChinaAMC cash fund"] = holdings[FUND_CASH] * valuation_returns[FUND_CASH]
        parts["Allocation fees"] = -rows["allocation_cost"]
        np.testing.assert_allclose(parts.sum(axis=1), nav - prior, atol=1e-10)
        components[arm] = parts, nav

    def cumulative_parts(arm, start, end):
        parts, nav = components[arm]
        is_initial = start == nav.index[0]
        opening = 1 if is_initial else nav.loc[start]
        window = parts.loc[start:end] if is_initial else parts.loc[start:end].iloc[1:]
        return window.sum() / opening, nav.loc[end] / opening - 1

    records = []
    groups = [("period", PERIODS), ("stress", DEFAULT_STRESS_WINDOWS)]
    for scope, windows in groups:
        for label, dates in windows.items():
            start, end = _bounds(levels.index, *dates)
            basket_parts, basket_return = cumulative_parts(BASKET, start, end)
            control_parts, control_return = cumulative_parts(FUND_CASH, start, end)
            differential = basket_parts - control_parts
            np.testing.assert_allclose(differential.sum(), basket_return - control_return, atol=1e-10)
            records.extend({"scope": scope, "window": label, "start_mark": start, "end_mark": end,
                            "component": component, "basket_pnl": basket_parts[component],
                            "fund_cash_control_pnl": control_parts[component], "active_pnl": value}
                           for component, value in differential.items())
    return pd.DataFrame(records)


def _friction_results(levels_by_fx, targets, nav_by_fx, fee):
    saved = _match_rows(targets, (BASKET,))
    surface = []
    roots = []
    for mode, levels in levels_by_fx.items():
        elapsed = (levels.index - levels.index[0]).days.to_numpy()
        control = nav_by_fx[mode][FUND_CASH]

        @lru_cache(maxsize=None)
        def gap_in_nav(extra_fee, annual_drag):
            adjusted = levels.copy()
            adjusted[list(ASSETS)] = levels[list(ASSETS)].mul((1 - annual_drag) ** (elapsed / 365), axis=0)
            daily, _ = run_allocation_backtest(adjusted, saved, overlay_cost_bps=fee + extra_fee)
            return daily["nav"].iloc[-1] - control.iloc[-1]

        n = len(levels) - 1
        for drag in (0.0, 0.005, 0.01, 0.02):
            for extra_fee in (0.0, 25.0, 50.0):
                delta = gap_in_nav(extra_fee, drag)
                gap_cagr = (control.iloc[-1] + delta) ** (252 / n) - control.iloc[-1] ** (252 / n)
                surface.append({"fx_mode": mode, "annual_foreign_holding_drag": drag,
                                "additional_fee_bps_per_foreign_trade": extra_fee, "net_cagr_gap_vs_fund_cash": gap_cagr})
        for friction, bound, compare in (
            ("annual_foreign_holding_drag", 0.20, lambda x: gap_in_nav(0.0, x)),
            ("additional_fee_bps_per_foreign_trade", 5000.0, lambda x: gap_in_nav(x, 0.0)),
        ):
            lower, upper = compare(0), compare(bound)
            root = brentq(compare, 0, bound) if lower * upper <= 0 else np.nan
            roots.append({"fx_mode": mode, "friction": friction, "break_even": root, "search_upper": bound,
                          "no_friction_gap_terminal_nav": lower, "upper_bound_gap_terminal_nav": upper})
    return pd.DataFrame(roots), pd.DataFrame(surface)


def run_foreign_robustness(root, *, allocation_run=ALLOCATION_RUN, fund_file=None):
    """Replay the fixed basket, alternative sleeves and observed-fund cash control.

    Reported money-market fund wealth is a marked return proxy. Constant FX keeps
    USD asset returns and omits forward carry and hedge execution. Extra fees
    apply to every foreign sleeve trade, not inferred net currency conversions.
    """
    root = Path(root).resolve()
    archive = root / "outputs" / "v5_3" / allocation_run
    prior = root / "outputs" / "v5_further_evaluation" / "allocation"
    if fund_file is None:
        fund_file = prior / "chinaamc_003003_cash_wealth.csv"
    manifest = read_archived_json(root, archive / "run_manifest.json")
    market = root / "outputs" / "v5_global_assets" / manifest["market_data_run"]
    fee = manifest["transaction_cost_bps"]
    targets = _control_targets(archive)
    base = load_inputs(market, manifest["v5_arm"], ASSETS)
    levels = base.levels.loc[targets["date"].min():].copy()
    fund, fund_audit = _fund_wealth(fund_file, levels.index)
    levels[FUND_CASH] = fund
    marks = base.observations.pivot(index="date", columns="asset", values="level").loc[levels.index]
    usd_marks, fx_marks = marks[list(ASSETS)], marks["USD_CNY"]
    no_fx = levels.copy()
    no_fx[list(ASSETS)] = usd_marks * fx_marks.iloc[0]
    levels_by_fx = {OBSERVED_FX: levels, CONSTANT_FX: no_fx}

    nav_by_fx = {}
    output = {key: [] for key in ("period_summary", "paired_monthly_intervals", "downside_months",
                                  "monthly_returns", "stress_comparison", "daily_nav")}
    for mode, valuations in levels_by_fx.items():
        daily, _ = run_allocation_backtest(valuations, targets, overlay_cost_bps=fee)
        nav = daily.pivot(index="date", columns="arm", values="nav")
        nav_by_fx[mode] = nav
        tables = _period_statistics(nav, mode)
        for key, table in zip(tuple(output)[:4], tables, strict=True):
            output[key].append(table)
        output["stress_comparison"].append(_stress_statistics(nav, mode))
        output["daily_nav"].append(daily[["date", "arm", "nav", "drawdown"]].assign(fx_mode=mode))
        if mode == OBSERVED_FX:
            attribution = _pnl_components(daily, levels, usd_marks, fx_marks)

    tables = {key: pd.concat(values, ignore_index=True) for key, values in output.items()}
    reference = pd.read_csv(prior / "fund_cash_comparison.csv") if Path(fund_file).resolve() == (
        prior / "chinaamc_003003_cash_wealth.csv").resolve() else None
    differences = []
    if reference is not None:
        labels = {OBSERVED_FX: "Observed USD/CNY", CONSTANT_FX: "Constant USD/CNY"}
        full = tables["period_summary"].loc[lambda data: data["period"].eq("Full sample")]
        for mode, label in labels.items():
            for arm in (BASKET, FUND_CASH):
                now = full.loc[full["fx_mode"].eq(mode) & full["arm"].eq(arm)].iloc[0]
                before = reference.loc[reference["fx_mode"].eq(label) & reference["arm"].eq(arm)].iloc[0]
                errors = (now[["cagr", "max_drawdown"]].astype(float) - before[["cagr", "max_drawdown"]].astype(float)).abs()
                np.testing.assert_allclose(errors, 0, atol=1e-11)
                differences.append({"fx_mode": mode, "arm": arm, "absolute_cagr_error": errors["cagr"],
                                    "absolute_max_drawdown_error": errors["max_drawdown"]})
    roots, surface = _friction_results(levels_by_fx, targets, nav_by_fx, fee)
    return {**tables, "period_attribution": attribution, "friction_break_even": roots,
            "friction_sensitivity": surface, "replay_parity": pd.DataFrame(differences),
            "fund_mark_audit": fund_audit}
