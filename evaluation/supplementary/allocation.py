"""Matched equity-exposure and foreign-allocation investigations for V5.3."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from release_workspace import read_archived_json
from data_preparation.mark_alignment import load_inputs
from asset_allocation.workflow import _run_targets
from data_preparation.global_inputs import ASSETS, prepare_inputs
from portfolio_execution.allocation_ledger import run_allocation_backtest
from risk_control.volatility import (
    build_risk_forecasts,
    scale_risky_target,
    schedule_for_executions,
)
from asset_allocation.satellite_signals import build_m2_targets
from risk_control.equity_timing import build_m3_targets


ALLOCATION_RUN = "run_20261122T164447298521Z"
TIMED = "M3_TREND_INV_VOL"
TIMED_CAPPED = "M4_TREND_INV_VOL_VOL18"
FIXED = "FIXED_MATCHED"
FIXED_CAPPED = "FIXED_MATCHED_VOL18"
BASE_CONTROLS = ("V5", "CNY_CASH")
CURRENCY_ARMS = (*BASE_CONTROLS, "FIXED_BASKET", "TREND_INV_VOL", "NORMALIZED_CASH_MATCHED",
                 "M3_CASH_ONLY", TIMED, "M3_NORMALIZED_CASH_MATCHED", TIMED_CAPPED)
CAP = 0.18
METRICS = (
    "cagr", "annualized_volatility", "max_drawdown", "mean_return_in_worst_v5_months",
    "annualized_one_way_turnover", "mean_v5_target_weight", "mean_satellite_target_weight",
    "mean_lookthrough_equity_weight",
)


def _read_targets(archive, name):
    return pd.read_csv(archive / f"{name}.csv", parse_dates=["date"])


def _match_rows(targets, arms):
    return targets.loc[targets["arm"].isin(arms)].copy()


def _add_lookthrough(report, internal_cash):
    daily = report["portfolio_daily"]
    cash = daily["date"].map(internal_cash)
    if cash.isna().any() or not cash.between(-1e-10, 1 + 1e-10).all():
        raise ValueError("Archived V5 cash weights must cover every allocation mark.")
    daily["lookthrough_equity_weight"] = daily["weight_V5"] * (1 - cash.clip(0, 1))
    summary = report["summary"]
    summary["mean_lookthrough_equity_weight"] = summary["arm"].map(
        daily.groupby("arm")["lookthrough_equity_weight"].mean()
    )
    return report


def _compare(summary, pairs):
    by_arm = summary.set_index("arm")
    return pd.DataFrame([
        {"comparison": label, "arm": arm, "control": control,
         **{f"delta_{metric}": by_arm.at[arm, metric] - by_arm.at[control, metric]
            for metric in METRICS}}
        for label, arm, control in pairs
    ])


def _cap_targets(source, forecasts, arm):
    rows, audit = zip(*(
        scale_risky_target(row, forecasts[row["date"]], CAP, arm)
        for _, row in source.iterrows()
    ), strict=True)
    return pd.DataFrame(rows), pd.DataFrame(audit)


def _run_timing(inputs, archived, forecasts, internal_cash, fee, split_date):
    timed = _match_rows(archived, (TIMED,)).sort_values("date")
    controls = _match_rows(archived, BASE_CONTROLS)
    timed_cap, timed_risk = _cap_targets(timed, forecasts, TIMED_CAPPED)
    split = pd.Timestamp(split_date)
    past = timed["date"].lt(split)
    if not past.any() or past.all():
        raise ValueError("The timing split must leave both calibration and evaluation resets.")

    reports = {}
    risk_tables = []
    comparisons = (
        ("Timing, no cap", TIMED, FIXED),
        ("Timing, same cap", TIMED_CAPPED, FIXED_CAPPED),
        ("Cap, timed equity", TIMED_CAPPED, TIMED),
        ("Cap, fixed equity", FIXED_CAPPED, FIXED),
    )
    specifications = (
        ("full_history_exposure_matched", timed["V5"].mean(), timed["date"].min(), timed["date"].max()),
        ("pre_2018_calibrated_later_replay" if split == pd.Timestamp("2018-01-01") else "prior_calibrated_later_replay",
         timed.loc[past, "V5"].mean(), timed.loc[~past, "date"].min(), timed.loc[past, "date"].max()),
    )
    for sample, weight, start, last_calibration in specifications:
        fixed = timed.assign(arm=FIXED, V5=weight)
        fixed["CNY_CASH"] = 1 - fixed["V5"] - fixed[list(ASSETS)].sum(axis=1)
        fixed_cap, fixed_risk = _cap_targets(fixed, forecasts, FIXED_CAPPED)
        targets = pd.concat([controls, timed, fixed, timed_cap, fixed_cap], ignore_index=True)
        targets = targets.loc[targets["date"].ge(start)]
        report = _add_lookthrough(_run_targets(inputs, targets, fee, ()), internal_cash)
        contrasts = _compare(report["summary"], comparisons)
        interaction = contrasts.iloc[2][[f"delta_{metric}" for metric in METRICS]] - contrasts.iloc[3][
            [f"delta_{metric}" for metric in METRICS]
        ]
        contrasts.loc[len(contrasts)] = {"comparison": "Timing × cap interaction", **interaction.to_dict()}
        reports[sample] = {
            "summary": report["summary"].assign(fixed_uncapped_weight=weight, last_calibration_reset=last_calibration),
            "contrasts": contrasts,
            "daily": report["portfolio_daily"],
            "stress": report["stress_windows"],
            "targets": targets,
        }
        audit = pd.concat([timed_risk, fixed_risk], ignore_index=True)
        risk_tables.append(audit.loc[audit["execution_date"].ge(start)].assign(sample=sample))

    tables = {
        f"timing_{name}": pd.concat([report[name].assign(sample=sample) for sample, report in reports.items()],
                                    ignore_index=True)
        for name in ("summary", "contrasts", "daily", "stress", "targets")
    }
    tables["timing_cap_audit"] = pd.concat(risk_tables, ignore_index=True)
    return tables


def _with_cash_yield(inputs, annual_yield):
    dates = inputs.valuation_levels.index
    days = (dates - dates[0]).days.to_numpy()
    cash = (1 + annual_yield) ** (days / 365)
    return replace(inputs, valuation_levels=inputs.valuation_levels.assign(CNY_CASH=cash),
                   decision_cny=inputs.decision_cny.assign(CNY_CASH=cash))


def _currency_targets(inputs, forecasts, base_targets=None, signal_currency="CNY", manifest=None):
    if base_targets is None:
        base_targets, _ = build_m2_targets(
            inputs.decision_usd, inputs.decision_cny, inputs.schedule,
            signal_currency=signal_currency, equity_weight=manifest["equity_target_weight"],
            max_satellite_asset_fraction=manifest["per_asset_cap_as_satellite_fraction"],
            lookback_months=manifest["momentum_months"],
            vol_com=manifest["volatility_center_of_mass_sessions"],
        )
    timed, _ = build_m3_targets(
        inputs.valuation_levels, inputs.schedule, base_targets,
        short_lookback_months=manifest["m3"]["v5_short_lookback_months"],
        long_lookback_months=manifest["m3"]["v5_long_lookback_months"],
    )
    cap, _ = _cap_targets(_match_rows(timed, (TIMED,)), forecasts, TIMED_CAPPED)
    return _match_rows(pd.concat([base_targets, timed, cap], ignore_index=True), CURRENCY_ARMS)


def _asset_attribution(daily, levels, usd_levels, fx_levels):
    valuation_returns = levels.pct_change(fill_method=None).fillna(0)
    usd_returns = usd_levels.pct_change(fill_method=None).fillna(0)
    fx_returns = fx_levels.pct_change(fill_method=None).fillna(0)
    np.testing.assert_allclose(
        (1 + usd_returns).mul(1 + fx_returns, axis=0) - 1,
        valuation_returns[list(ASSETS)], atol=1e-12,
    )
    parts = []
    checks = []
    for arm, group in daily.groupby("arm", sort=False):
        group = group.set_index("date").sort_index()
        nav = group["nav"]
        prior_nav = nav.shift(fill_value=1.0)
        holdings = group[[f"weight_{asset}" for asset in levels]].rename(columns=lambda name: name[7:])
        holdings = holdings.shift(fill_value=0).mul(prior_nav, axis=0)
        usd_pnl = holdings[list(ASSETS)] * usd_returns.reindex(nav.index)
        fx_pnl = holdings[list(ASSETS)].mul(fx_returns.reindex(nav.index), axis=0)
        interaction = usd_pnl.mul(fx_returns.reindex(nav.index), axis=0)
        equity_cash = holdings[["V5", "CNY_CASH"]] * valuation_returns.loc[nav.index, ["V5", "CNY_CASH"]]
        recon = (usd_pnl + fx_pnl + interaction).sum(axis=1) + equity_cash.sum(axis=1) - group["allocation_cost"]
        residual = nav - prior_nav - recon
        np.testing.assert_allclose(residual, 0, atol=1e-10)
        checks.append({"arm": arm, "max_daily_attribution_error": residual.abs().max(),
                       "ending_nav": nav.iloc[-1], "sum_daily_pnl": recon.sum()})
        foreign = pd.DataFrame({"asset": ASSETS, "local_asset_pnl": usd_pnl.sum().to_numpy(),
                                "fx_pnl": fx_pnl.sum().to_numpy(), "interaction_pnl": interaction.sum().to_numpy()})
        other = pd.DataFrame({"asset": ["V5", "CNY_CASH", "Allocation fees"],
                              "local_asset_pnl": [*equity_cash.sum().to_numpy(), -group["allocation_cost"].sum()],
                              "fx_pnl": 0.0, "interaction_pnl": 0.0})
        result = pd.concat([foreign, other], ignore_index=True).assign(arm=arm)
        result["total_pnl"] = result[["local_asset_pnl", "fx_pnl", "interaction_pnl"]].sum(axis=1)
        parts.append(result)
    return pd.concat(parts, ignore_index=True), pd.DataFrame(checks)


def _currency_study(inputs, marks_usd, fx_levels, targets_by_signal, cash, fee):
    no_fx = inputs.valuation_levels.copy()
    no_fx[list(ASSETS)] = marks_usd.mul(fx_levels.iloc[0])
    pairs = (
        ("Fixed basket vs cash", "FIXED_BASKET", "CNY_CASH"),
        ("Foreign timing at fixed equity", "TREND_INV_VOL", "NORMALIZED_CASH_MATCHED"),
        ("Foreign timing at timed equity", TIMED, "M3_NORMALIZED_CASH_MATCHED"),
        ("Timed foreign budget vs cash", "M3_NORMALIZED_CASH_MATCHED", "M3_CASH_ONLY"),
        ("Timed trend vs timed cash", TIMED, "M3_CASH_ONLY"),
    )
    summaries = []
    contrasts = []
    base_daily = None
    for label, targets in targets_by_signal.items():
        for fx_mode, levels in (("observed_spot_fx", inputs.valuation_levels), ("constant_fx_counterfactual", no_fx)):
            report = _add_lookthrough(_run_targets(replace(inputs, valuation_levels=levels), targets, fee, ()), cash)
            summary = report["summary"]
            summaries.append(summary.assign(signal_currency=label, fx_mode=fx_mode))
            contrasts.append(_compare(summary, pairs).assign(signal_currency=label, fx_mode=fx_mode))
            if label == "CNY" and fx_mode == "observed_spot_fx":
                base_daily = report["portfolio_daily"]
    attribution, checks = _asset_attribution(base_daily, inputs.valuation_levels, marks_usd, fx_levels)
    return {"currency_summary": pd.concat(summaries, ignore_index=True),
            "currency_contrasts": pd.concat(contrasts, ignore_index=True),
            "asset_attribution": attribution, "attribution_checks": checks}, base_daily


def _cash_study(inputs, targets, forecasts, cash, fee, manifest, cash_yields):
    pairs = (
        ("Fixed basket vs cash", "FIXED_BASKET", "CNY_CASH"),
        ("Timed trend vs timed cash", TIMED, "M3_CASH_ONLY"),
        ("Timed trend vs matched foreign mix", TIMED, "M3_NORMALIZED_CASH_MATCHED"),
        ("18% cap vs timed trend", TIMED_CAPPED, TIMED),
    )
    summaries = []
    contrasts = []
    for annual_yield in cash_yields:
        if annual_yield <= -1 or not np.isfinite(annual_yield):
            raise ValueError("A hypothetical annual cash yield must be finite and greater than -100%.")
        scenario = _with_cash_yield(inputs, annual_yield)
        variants = [("carry_only_targets_frozen", targets)]
        if annual_yield != 0:
            variants.append(("carry_and_signal_hurdles", _currency_targets(scenario, forecasts, manifest=manifest)))
        for mode, weights in variants:
            report = _add_lookthrough(_run_targets(scenario, weights, fee, ()), cash)
            summaries.append(report["summary"].assign(cash_yield=annual_yield, cash_mode=mode))
            contrasts.append(_compare(report["summary"], pairs).assign(cash_yield=annual_yield, cash_mode=mode))

    fixed = _match_rows(targets, ("FIXED_BASKET", "CNY_CASH"))
    start = fixed["date"].min()

    def terminal_gap(annual_yield):
        levels = _with_cash_yield(inputs, annual_yield).valuation_levels.loc[start:]
        daily, _ = run_allocation_backtest(levels, fixed, overlay_cost_bps=fee)
        final = daily.groupby("arm")["nav"].last()
        return final["FIXED_BASKET"] - final["CNY_CASH"]

    low, high = 0.0, 0.20
    lower_gap, upper_gap = terminal_gap(low), terminal_gap(high)
    if lower_gap * upper_gap <= 0:
        root = brentq(terminal_gap, low, high, xtol=1e-8)
        status = "root_bracketed"
    else:
        root = np.nan
        status = "no_sign_change_on_0_to_20pct"
    break_even = pd.DataFrame([{"comparison": "Fixed basket vs 80% V5 + CNY cash",
                               "hypothetical_break_even_cash_yield": root, "status": status,
                               "lower_annual_yield": low, "upper_annual_yield": high,
                               "lower_ending_nav_gap": lower_gap, "upper_ending_nav_gap": upper_gap}])
    return {"cash_sensitivity": pd.concat(summaries, ignore_index=True), "cash_contrasts": pd.concat(contrasts, ignore_index=True),
            "cash_break_even": break_even}


def _omit_assets(inputs, targets, cash, fee):
    candidates = _match_rows(targets, (*BASE_CONTROLS, "FIXED_BASKET", TIMED))
    alternatives = [candidates]
    comparisons = []
    metadata = []
    for source in ("FIXED_BASKET", TIMED):
        base = _match_rows(candidates, (source,))
        modes = ("to_cash", "same_foreign_budget") if source == "FIXED_BASKET" else ("to_cash",)
        for mode in modes:
            for asset in ASSETS:
                arm = f"{source}_WITHOUT_{asset}_{mode.upper()}"
                variant = base.assign(arm=arm)
                if mode == "to_cash":
                    variant["CNY_CASH"] += base[asset]
                else:
                    remaining = [name for name in ASSETS if name != asset]
                    variant[remaining] = variant[remaining].add(base[asset] / len(remaining), axis=0)
                variant[asset] = 0.0
                alternatives.append(variant)
                comparisons.append((f"{source}: remove {asset} ({mode})", arm, source))
                metadata.append({"arm": arm, "omitted_asset": asset, "replacement": mode})
    replay = _add_lookthrough(_run_targets(inputs, pd.concat(alternatives, ignore_index=True), fee, ()), cash)
    return _compare(replay["summary"], comparisons).merge(pd.DataFrame(metadata), on="arm", validate="1:1")


def _parity(archive, replays):
    rows = []
    for archive_name, arms, daily in replays:
        reference = pd.read_csv(archive / f"{archive_name}.csv", parse_dates=["date"])
        archived = _match_rows(reference, arms).set_index(["date", "arm"]).sort_index()
        computed = _match_rows(daily, arms).set_index(["date", "arm"]).sort_index()
        pd.testing.assert_index_equal(computed.index, archived.index)
        np.testing.assert_allclose(computed["nav"], archived["nav"], rtol=1e-11, atol=1e-12)
        error = (computed["nav"] - archived["nav"]).abs()
        rows.extend({"source": archive_name, "arm": arm, "observations": len(values), "max_abs_nav_error": values.max()}
                    for arm, values in error.groupby(level="arm"))
    return pd.DataFrame(rows)


def run_allocation_investigations(
    root, *, allocation_run=ALLOCATION_RUN, split_date="2018-01-01", cash_yields=(0.0, 0.02, 0.04, 0.06),
):
    """Return allocation study tables computed from the original V5.3 local archives.

    The matched full-history weight is descriptive. The later sample calibrates
    before its first reset but uses already inspected history. Constant FX
    isolates spot translation, without modeling hedge carry or forward trading.
    Cash yields are hypothetical and do not alter internal V5 cash valuations.
    """
    root = Path(root).resolve()
    archive = root / "outputs" / "v5_3" / allocation_run
    manifest = read_archived_json(root, archive / "run_manifest.json")
    market = root / "outputs" / "v5_global_assets" / manifest["market_data_run"]
    fee = manifest["transaction_cost_bps"]
    parity = pd.read_csv(archive / "decision_fx.csv", usecols=["fx_date", "cny_per_usd", "available_at_utc", "source"])
    parity = parity.drop_duplicates().rename(columns={"fx_date": "date"})
    inputs = prepare_inputs(market, manifest["v5_arm"], parity)
    raw_marks = load_inputs(market, manifest["v5_arm"], ASSETS)
    marks = raw_marks.observations.pivot(index="date", columns="asset", values="level")
    marks_usd = marks.loc[:, list(ASSETS)]
    fx_levels = marks["USD_CNY"]
    v5_daily = pd.read_csv(market / "v5_cny_daily.csv", parse_dates=["trade_date"])
    internal_cash = v5_daily.loc[v5_daily["arm"].eq(manifest["v5_arm"])].set_index("trade_date")["cash_weight"]

    archived_m3 = _read_targets(archive, "m3_targets")
    reset_dates = _match_rows(archived_m3, (TIMED,))["date"].sort_values()
    risk_schedule = schedule_for_executions(inputs.schedule, reset_dates)
    forecasts = build_risk_forecasts(inputs.valuation_levels, inputs.decision_cny, risk_schedule,
                                     assets=ASSETS, vol_com=manifest["volatility_center_of_mass_sessions"])
    timing = _run_timing(inputs, archived_m3, forecasts, internal_cash, fee, split_date)
    targets_by_signal = {
        label: _currency_targets(inputs, forecasts, _read_targets(archive, target_name), label, manifest)
        for label, target_name in (("CNY", "targets"), ("USD", "usd_signal_targets"))
    }
    currency, base_daily = _currency_study(inputs, marks_usd, fx_levels, targets_by_signal, internal_cash, fee)
    cny_targets = targets_by_signal["CNY"]
    cash = _cash_study(inputs, cny_targets, forecasts, internal_cash, fee, manifest, cash_yields)
    leave_one_out = _omit_assets(inputs, cny_targets, internal_cash, fee)
    full_timing = timing["timing_daily"].loc[timing["timing_daily"]["sample"].eq("full_history_exposure_matched")]
    replay_parity = _parity(archive, (
        ("m4_portfolio_daily", (TIMED, TIMED_CAPPED), full_timing),
        ("m4_portfolio_daily", (TIMED, TIMED_CAPPED), base_daily),
        ("portfolio_daily", ("V5", "CNY_CASH", "FIXED_BASKET", "TREND_INV_VOL", "NORMALIZED_CASH_MATCHED"), base_daily),
    ))
    return {**timing, **currency, **cash, "leave_one_out": leave_one_out, "replay_parity": replay_parity}


def run_cash_fund_comparison(root, observed_fund, *, allocation_run=ALLOCATION_RUN):
    """Replay fixed targets with a published CNY money-market fund wealth series."""
    root = Path(root).resolve()
    archive = root / "outputs" / "v5_3" / allocation_run
    manifest = read_archived_json(root, archive / "run_manifest.json")
    market = root / "outputs" / "v5_global_assets" / manifest["market_data_run"]
    frozen = _match_rows(_read_targets(archive, "targets"), ("CNY_CASH", "FIXED_BASKET"))
    start = frozen["date"].min()
    raw = load_inputs(market, manifest["v5_arm"], ASSETS)
    levels = raw.levels.loc[start:].copy()
    fund = pd.read_csv(observed_fund, parse_dates=["date"]).set_index("date", verify_integrity=True).sort_index()
    if not fund["wealth_per_100_cny"].gt(0).all() or fund.index.max() < levels.index.max():
        raise ValueError("Cash fund series must be positive and cover the end of the replay")
    latest = pd.Series(fund.index, index=fund.index).reindex(levels.index, method="ffill")
    age = pd.Series(levels.index, index=levels.index).sub(latest).dt.days
    if age.isna().any() or age.max() > 7:
        raise ValueError("Cash fund valuations have missing marks longer than seven days")
    cash = fund["wealth_per_100_cny"].reindex(levels.index, method="ffill")
    normalized = cash / cash.iloc[0]
    marks = raw.observations.pivot(index="date", columns="asset", values="level").loc[levels.index]
    flat_fx = levels.copy()
    flat_fx[list(ASSETS)] = marks[list(ASSETS)].mul(marks["USD_CNY"].iloc[0])
    comparisons = []
    for fx_mode, marks in (("Observed USD/CNY", levels), ("Constant USD/CNY", flat_fx)):
        daily, _ = run_allocation_backtest(marks.assign(CNY_CASH=normalized), frozen,
                                           overlay_cost_bps=manifest["transaction_cost_bps"])
        for arm, book in daily.groupby("arm"):
            nav = book["nav"]
            n = len(book) - 1
            comparisons.append({"fx_mode": fx_mode, "arm": arm, "funding_mark": levels.index[0].date(),
                                "last_mark": levels.index[-1].date(), "sessions": n,
                                "cagr": nav.iloc[-1] ** (252 / n) - 1,
                                "max_drawdown": book["drawdown"].min(),
                                "cash_fund_cagr": normalized.iloc[-1] ** (252 / n) - 1,
                                "forward_filled_marks": int(age.gt(0).sum()), "max_mark_age_days": int(age.max())})
    result = pd.DataFrame(comparisons)
    controls = result.loc[result.arm.eq("CNY_CASH")].set_index("fx_mode")["cagr"]
    result["cagr_gap_vs_fund_cash"] = result["cagr"] - result["fx_mode"].map(controls)
    return result
