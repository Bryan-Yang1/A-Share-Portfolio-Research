"""Sections 6 and 7: Benchmarks, overall performance, OOS tests, attribution, and statistical significance."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from data_preparation.global_inputs import ASSETS
from portfolio_execution.allocation_ledger import run_allocation_backtest
from asset_allocation.optimization import (
    _cap_allocation,
    hierarchical_risk_parity_weights,
    minimum_variance_weights,
)
from risk_control.volatility import build_risk_forecasts, scale_risky_target, schedule_for_executions
from asset_allocation.satellite_signals import _capped_inverse_vol

from .common import (
    ANNUAL_SESSIONS,
    AllocationContext,
    HRP_ARM,
    INV_VOL_CAP_ARM,
    PALETTE,
    PRIMARY_ARM,
    SAT_MIN_VAR_ARM,
    STRATEGY_LABELS,
    UNCAPPED_TIMED_ARM,
    benjamini_hochberg_qvalues,
    circular_block_bootstrap_mean,
    compute_portfolio_metrics,
    holm_bonferroni_pvalues,
    load_allocation_context,
    monthly_returns_from_daily_nav,
    newey_west_tstat,
    save_figure,
    save_table_and_latex,
    set_publication_style,
    summarize_arms,
)


EULER_GAMMA = 0.5772156649015329
_RISK_CACHE: dict[tuple, tuple[pd.DataFrame, dict]] = {}


def _cached_vols_and_forecasts(
    val_levels: pd.DataFrame,
    dec_cny: pd.DataFrame,
    schedule: pd.DataFrame,
    exec_subset: pd.DatetimeIndex,
    vol_com: float,
    cache_tag: str | None,
) -> tuple[pd.DataFrame, dict]:
    key = (cache_tag, float(vol_com), len(exec_subset), str(exec_subset[0]), str(exec_subset[-1]))
    if cache_tag is not None and key in _RISK_CACHE:
        return _RISK_CACHE[key]
    cny_ret = dec_cny.loc[:, list(ASSETS)].pct_change(fill_method=None)
    asset_vols = np.sqrt(
        ANNUAL_SESSIONS * cny_ret.shift(1).ewm(com=vol_com, min_periods=60).var(bias=True)
    )
    req_sched = schedule_for_executions(schedule, exec_subset)
    forecasts = build_risk_forecasts(
        val_levels, dec_cny, req_sched, assets=ASSETS, vol_com=vol_com, vol_min_observations=60
    )
    if cache_tag is not None:
        _RISK_CACHE[key] = (asset_vols, forecasts)
    return asset_vols, forecasts


def build_custom_v53_targets(
    ctx: AllocationContext,
    *,
    arm_name: str = "CUSTOM_V53",
    v5_levels_override: pd.Series | None = None,
    base_equity_weight: float = 0.80,
    active_assets: tuple[str, ...] = ASSETS,
    sat_lookback_months: int = 12,
    signal_currency: str = "CNY",
    use_trend_filter: bool = True,
    v5_timing: bool = True,
    v5_short_lookback: int = 3,
    v5_long_lookback: int = 12,
    v5_state_weights: tuple[float, float, float] = (0.20, 0.50, 0.80),
    fixed_equity_weight_override: float | None = None,
    optimizer: str = "CORE_MIN_VAR",
    cap_fraction: float = 0.50,
    vol_com: float = 60.0,
    target_vol: float | None = 0.18,
    rebalance_every_n_months: int = 1,
    use_mmf_cash_hurdle: bool = False,
    first_position_index: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct monthly target weights for any parameterized configuration of the V5.3 pipeline.

    With canonical settings (base_equity_weight=0.80, sat_lookback_months=12, signal_currency='CNY',
    use_trend_filter=True, v5_timing=True, v5_short_lookback=3, v5_long_lookback=12,
    v5_state_weights=(0.20, 0.50, 0.80), optimizer='CORE_MIN_VAR', cap_fraction=0.50,
    vol_com=60, target_vol=0.18), reproduces archived M5_CORE_MIN_VAR_VOL18 identically.
    """
    valid_optimizers = {"CORE_MIN_VAR", "MIN_VAR", "HRP", "INV_VOL", "EQUAL", "SLOTS", "FIXED", "NONE"}
    if optimizer not in valid_optimizers:
        raise ValueError(f"Unknown optimizer {optimizer!r}; choose from {sorted(valid_optimizers)}.")

    inputs = ctx.inputs
    val_levels = inputs.valuation_levels.copy()
    dec_cny = inputs.decision_cny.copy()
    dec_usd = inputs.decision_usd.copy()

    if v5_levels_override is not None:
        aligned_v5 = v5_levels_override.reindex(val_levels.index)
        if aligned_v5.isna().any() or (aligned_v5 <= 0).any():
            raise ValueError("v5_levels_override must be positive and cover all valuation dates.")
        val_levels["V5"] = aligned_v5

    if use_mmf_cash_hurdle:
        mmf_full = ctx.mmf_wealth.reindex(val_levels.index).bfill().ffill()
        mmf_full = mmf_full / float(mmf_full.iloc[0])
        val_levels["CNY_CASH"] = mmf_full
        dec_cny["CNY_CASH"] = mmf_full

    schedule = inputs.schedule.copy().reset_index(drop=True)
    signal_dates = pd.DatetimeIndex(schedule["signal_date"])
    execution_dates = pd.DatetimeIndex(schedule["execution_date"])

    active_assets = tuple(active_assets)
    sat_budget_max = 1.0 - base_equity_weight
    per_asset_cap = sat_budget_max * cap_fraction if len(active_assets) else 0.0
    slot_weight = sat_budget_max / len(active_assets) if len(active_assets) else 0.0

    # Individual CNY EWMA volatilities and point-in-time covariance forecasts (cached for default levels)
    exec_subset = execution_dates[first_position_index:]
    cache_tag = (
        f"base_mmf_{int(use_mmf_cash_hurdle)}"
        if v5_levels_override is None
        else None
    )
    asset_vols, forecasts = _cached_vols_and_forecasts(
        val_levels, dec_cny, schedule, exec_subset, float(vol_com), cache_tag
    )

    monthly_usd = dec_usd.loc[signal_dates]
    monthly_cny = dec_cny.loc[signal_dates]
    monthly_v5_cash = val_levels.loc[signal_dates, ["V5", "CNY_CASH"]]

    target_rows = []
    audit_rows = []

    for step_idx, pos in enumerate(range(first_position_index, len(schedule))):
        if rebalance_every_n_months > 1 and (step_idx % rebalance_every_n_months != 0):
            continue
        sig_dt = signal_dates[pos]
        exe_dt = execution_dates[pos]

        # 1. V5 Equity target weight (fixed or dual-horizon timed)
        if fixed_equity_weight_override is not None:
            v5_w = float(fixed_equity_weight_override)
            timing_state = "fixed_override"
        elif not v5_timing:
            v5_w = float(base_equity_weight)
            timing_state = "static_base"
        else:
            s_lag = min(v5_short_lookback, pos)
            l_lag = min(v5_long_lookback, pos)
            g_short = monthly_v5_cash.iloc[pos] / monthly_v5_cash.iloc[pos - s_lag]
            g_long = monthly_v5_cash.iloc[pos] / monthly_v5_cash.iloc[pos - l_lag]
            s_pos = bool((g_short["V5"] - g_short["CNY_CASH"]) > 0)
            l_pos = bool((g_long["V5"] - g_long["CNY_CASH"]) > 0)
            w0, w1, w2 = v5_state_weights
            if s_pos and l_pos:
                v5_w, timing_state = float(w2), "both_positive"
            elif s_pos or l_pos:
                v5_w, timing_state = float(w1), "one_positive"
            else:
                v5_w, timing_state = float(w0), "neither_positive"

        # 2. Foreign satellite eligibility & pre-scale weights
        sat_weights = pd.Series(0.0, index=ASSETS)
        eligible_names: list[str] = []
        sat_budget = 0.0

        if optimizer != "NONE" and len(active_assets) > 0 and sat_budget_max > 0:
            m_lag = min(sat_lookback_months, pos)
            if not use_trend_filter or optimizer == "FIXED":
                eligible_names = list(active_assets)
            else:
                if signal_currency == "CNY":
                    g_sat = monthly_cny.iloc[pos] / monthly_cny.iloc[pos - m_lag]
                    scores = g_sat[list(active_assets)] - float(g_sat["CNY_CASH"])
                else:
                    g_sat = monthly_usd.iloc[pos] / monthly_usd.iloc[pos - m_lag]
                    scores = g_sat[list(active_assets)] - 1.0
                eligible_names = [a for a in active_assets if float(scores[a]) > 0]

            n_elig = len(eligible_names)
            if optimizer == "FIXED":
                sat_budget = sat_budget_max
                for a in active_assets:
                    sat_weights[a] = sat_budget_max / len(active_assets)
            elif optimizer == "SLOTS":
                sat_budget = slot_weight * n_elig
                for a in eligible_names:
                    sat_weights[a] = slot_weight
            elif n_elig > 0:
                eff_cap = max(per_asset_cap, sat_budget_max / len(active_assets))
                sat_budget = min(sat_budget_max, eff_cap * n_elig)
                forecast = forecasts[exe_dt]
                if optimizer == "EQUAL":
                    raw_eq = np.ones(n_elig, dtype=float)
                    w_elig = _cap_allocation(raw_eq, sat_budget, eff_cap)
                    sat_weights.loc[eligible_names] = w_elig
                elif optimizer == "INV_VOL":
                    vols_all = asset_vols.loc[sig_dt, list(active_assets)].to_numpy(dtype=float)
                    elig_mask = np.array([a in eligible_names for a in active_assets], dtype=bool)
                    w_act = _capped_inverse_vol(vols_all, elig_mask, sat_budget, eff_cap)
                    sat_weights.loc[list(active_assets)] = w_act
                elif optimizer == "HRP":
                    cov_sub = forecast.covariance.loc[eligible_names, eligible_names]
                    w_hrp = _cap_allocation(hierarchical_risk_parity_weights(cov_sub), sat_budget, eff_cap)
                    sat_weights.loc[eligible_names] = w_hrp
                elif optimizer == "MIN_VAR":
                    cov_sub = forecast.covariance.loc[eligible_names, eligible_names]
                    w_mv, _ = minimum_variance_weights(cov_sub, budget=sat_budget, cap=eff_cap)
                    sat_weights.loc[eligible_names] = w_mv
                elif optimizer == "CORE_MIN_VAR":
                    cov_sub = forecast.covariance.loc[eligible_names, eligible_names]
                    core_cov = forecast.covariance.loc[eligible_names, "V5"] * v5_w
                    w_cmv, _ = minimum_variance_weights(
                        cov_sub, budget=sat_budget, cap=eff_cap, weighted_core_covariance=core_cov
                    )
                    sat_weights.loc[eligible_names] = w_cmv

        # Ensure pre-scale weights never exceed 1.0 if base_equity_weight / overrides were altered
        total_risky_pre = v5_w + float(sat_weights.sum())
        if total_risky_pre > 1.0 + 1e-12:
            shrink = 1.0 / total_risky_pre
            v5_w *= shrink
            sat_weights *= shrink
        cash_pre = max(0.0, 1.0 - v5_w - float(sat_weights.sum()))

        pre_series = pd.Series(
            {"V5": v5_w, "CNY_CASH": cash_pre, **sat_weights.to_dict()}
        )

        # 3. Dynamic portfolio volatility targeting (no leverage)
        forecast = forecasts[exe_dt]
        if target_vol is not None and np.isfinite(target_vol) and target_vol > 0:
            row, r_audit = scale_risky_target(pre_series, forecast, float(target_vol), arm_name, assets=ASSETS)
        else:
            risky_vec = np.array([v5_w, *[float(sat_weights[a]) for a in ASSETS]], dtype=float)
            cov_mat = forecast.covariance.loc[["V5", *ASSETS], ["V5", *ASSETS]].to_numpy(dtype=float)
            pred_vol = float(np.sqrt(max(0.0, float(risky_vec @ cov_mat @ risky_vec))))
            row = {
                "date": exe_dt,
                "arm": arm_name,
                "V5": v5_w,
                "CNY_CASH": cash_pre,
                **sat_weights.to_dict(),
            }
            r_audit = {
                "signal_date": sig_dt,
                "execution_date": exe_dt,
                "arm": arm_name,
                "pre_scale_annualized_volatility": pred_vol,
                "volatility_scale": 1.0,
                "post_scale_annualized_volatility": pred_vol,
                "pre_scale_v5_weight": v5_w,
                "pre_scale_satellite_weight": float(sat_weights.sum()),
                "final_risky_weight": float(risky_vec.sum()),
                "final_cny_cash_weight": cash_pre,
            }
        r_audit["v5_timing_state"] = timing_state
        r_audit["eligible_count"] = len(eligible_names)
        r_audit["eligible_assets"] = ",".join(eligible_names)
        target_rows.append(row)
        audit_rows.append(r_audit)

    return pd.DataFrame(target_rows), pd.DataFrame(audit_rows)


def run_custom_v53_backtest(
    ctx: AllocationContext,
    *,
    arm_name: str = "CUSTOM_V53",
    overlay_cost_bps: float = 10.0,
    v5_resize_cost_bps: float = 0.0,
    use_mmf_cash_valuation: bool = False,
    v5_levels_override: pd.Series | None = None,
    **target_kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build targets and execute self-financing daily marked ledger. Returns (daily, trades, audit)."""
    targets, audit = build_custom_v53_targets(
        ctx,
        arm_name=arm_name,
        v5_levels_override=v5_levels_override,
        use_mmf_cash_hurdle=use_mmf_cash_valuation and target_kwargs.get("use_mmf_cash_hurdle", False),
        **target_kwargs,
    )
    levels = ctx.inputs.valuation_levels.loc[targets["date"].min():].copy()
    if v5_levels_override is not None:
        levels["V5"] = v5_levels_override.reindex(levels.index)
    if use_mmf_cash_valuation:
        mmf = ctx.mmf_wealth.reindex(levels.index).bfill().ffill()
        levels["CNY_CASH"] = mmf / float(mmf.iloc[0])
    daily, trades = run_allocation_backtest(
        levels,
        targets,
        overlay_cost_bps=overlay_cost_bps,
        v5_resize_cost_bps=v5_resize_cost_bps,
    )
    return daily, trades, audit


def build_section6_7_benchmarks_and_primary(
    ctx: AllocationContext,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build daily NAV ledger across Primary Proposed Strategy, V5.3 reference arms, and external benchmarks.

    Checks the core minimum-variance and HRP NAVs against the archived V5.3 ledgers.
    """
    archived_m5 = pd.read_csv(
        ctx.allocation_run_dir / "m5_portfolio_daily.csv", parse_dates=["date"], float_precision="round_trip"
    )
    archived_m2 = pd.read_csv(ctx.allocation_run_dir / "portfolio_daily.csv", parse_dates=["date"])

    # Check the custom engine against both archived optimizer ledgers.
    chk_core, _, core_audit = run_custom_v53_backtest(
        ctx, arm_name=PRIMARY_ARM, optimizer="CORE_MIN_VAR", target_vol=0.18
    )
    ref_core = archived_m5.loc[archived_m5["arm"].eq(PRIMARY_ARM)].reset_index(drop=True)
    np.testing.assert_allclose(chk_core["nav"], ref_core["nav"], rtol=1e-11, atol=1e-12)

    chk_hrp, _, _ = run_custom_v53_backtest(
        ctx, arm_name=HRP_ARM, optimizer="HRP", target_vol=0.18
    )
    ref_hrp = archived_m5.loc[archived_m5["arm"].eq(HRP_ARM)].reset_index(drop=True)
    np.testing.assert_allclose(chk_hrp["nav"], ref_hrp["nav"], rtol=1e-11, atol=1e-12)

    dates = pd.DatetimeIndex(ref_core["date"])
    reset_dates = pd.DatetimeIndex(
        pd.read_csv(ctx.allocation_run_dir / "m5_targets.csv", parse_dates=["date"])
        .loc[lambda d: d["arm"].eq(PRIMARY_ARM), "date"]
    )

    frames = [
        archived_m5.loc[archived_m5["arm"].isin([
            PRIMARY_ARM, HRP_ARM, SAT_MIN_VAR_ARM, INV_VOL_CAP_ARM, UNCAPPED_TIMED_ARM, "V5", "CNY_CASH"
        ])].copy(),
        archived_m2.loc[archived_m2["arm"].eq("FIXED_BASKET")].copy(),
    ]

    # External Benchmark 1 & 2: CSI All Share (000985.CSI) & CSI 300 (000300.SH) buy-and-hold index wealth
    for b_col in ("CSI_ALL_SHARE", "CSI_300"):
        if b_col in ctx.benchmarks_daily.columns:
            r = ctx.benchmarks_daily[b_col].reindex(dates).fillna(0.0).copy()
            r.iloc[0] = 0.0
            nav = (1.0 + r).cumprod()
            dd = nav / nav.cummax() - 1.0
            frames.append(pd.DataFrame({
                "date": dates,
                "arm": b_col,
                "nav": nav.to_numpy(),
                "daily_return": r.to_numpy(),
                "drawdown": dd.to_numpy(),
                "equity_weight": 1.0,
                "cash_weight": 0.0,
                "overlay_weight": 0.0,
                "is_initial": [True] + [False] * (len(dates) - 1),
                "rebalanced": False,
                "overlay_cost": 0.0,
                "v5_resize_cost": 0.0,
                "allocation_cost": 0.0,
                "one_way_turnover": [1.0] + [0.0] * (len(dates) - 1),
                "overlay_trade_fraction": 0.0,
                "weight_V5": 1.0,
                "weight_CNY_CASH": 0.0,
                **{f"weight_{a}": 0.0 for a in ASSETS},
            }))

    # External Benchmark 3: ChinaAMC 003003 Money-Market Fund
    mmf_nav = (ctx.mmf_wealth.reindex(dates) / float(ctx.mmf_wealth.reindex(dates).iloc[0])).to_numpy()
    mmf_ret = np.r_[0.0, mmf_nav[1:] / mmf_nav[:-1] - 1.0]
    frames.append(pd.DataFrame({
        "date": dates,
        "arm": "CNY_MMF_003003",
        "nav": mmf_nav,
        "daily_return": mmf_ret,
        "drawdown": mmf_nav / np.maximum.accumulate(mmf_nav) - 1.0,
        "equity_weight": 0.0,
        "cash_weight": 1.0,
        "overlay_weight": 0.0,
        "is_initial": [True] + [False] * (len(dates) - 1),
        "rebalanced": False,
        "overlay_cost": 0.0,
        "v5_resize_cost": 0.0,
        "allocation_cost": 0.0,
        "one_way_turnover": 0.0,
        "overlay_trade_fraction": 0.0,
        "weight_V5": 0.0,
        "weight_CNY_CASH": 1.0,
        **{f"weight_{a}": 0.0 for a in ASSETS},
    }))

    # External Benchmark 4: Domestic 60/40 (60% CSI 300 + 40% CNY Money-Market Fund, monthly rebalanced)
    if "CSI_300" in ctx.benchmarks_daily.columns:
        csi300_lvl = (1.0 + ctx.benchmarks_daily["CSI_300"].reindex(dates).fillna(0.0)).cumprod()
        csi300_lvl.iloc[0] = 1.0
        lvls_60_40 = ctx.inputs.valuation_levels.loc[dates].copy()
        lvls_60_40["V5"] = csi300_lvl
        lvls_60_40["CNY_CASH"] = mmf_nav
        t_60_40 = pd.DataFrame({
            "date": reset_dates,
            "arm": "DOMESTIC_60_40",
            "V5": 0.60,
            "CNY_CASH": 0.40,
            **{a: 0.0 for a in ASSETS},
        })
        d_60_40, _ = run_allocation_backtest(lvls_60_40, t_60_40, overlay_cost_bps=0.0, v5_resize_cost_bps=5.0)
        frames.append(d_60_40)

    # External Benchmark 5: Passive Global 80/20 (80% CSI All Share + 20% Fixed 5-Asset Global Basket, 10bp foreign fee)
    csi_all_lvl = (1.0 + ctx.benchmarks_daily["CSI_ALL_SHARE"].reindex(dates).fillna(0.0)).cumprod()
    csi_all_lvl.iloc[0] = 1.0
    lvls_idx_global = ctx.inputs.valuation_levels.loc[dates].copy()
    lvls_idx_global["V5"] = csi_all_lvl
    t_80_20_idx = pd.DataFrame({
        "date": reset_dates,
        "arm": "GLOBAL_80_20_INDEX",
        "V5": 0.80,
        "CNY_CASH": 0.0,
        **{a: 0.04 for a in ASSETS},
    })
    d_80_20_idx, _ = run_allocation_backtest(lvls_idx_global, t_80_20_idx, overlay_cost_bps=10.0)
    frames.append(d_80_20_idx)

    # External Benchmark 6: Global Equal-Weight 6-Asset (1/6 CSI All Share + 1/6 each of 5 Global Satellites, 10bp fee)
    w6 = 1.0 / 6.0
    t_eq6 = pd.DataFrame({
        "date": reset_dates,
        "arm": "GLOBAL_EQUAL_6",
        "V5": 1.0 - 5.0 * w6,
        "CNY_CASH": 0.0,
        **{a: w6 for a in ASSETS},
    })
    d_eq6, _ = run_allocation_backtest(lvls_idx_global, t_eq6, overlay_cost_bps=10.0)
    frames.append(d_eq6)

    all_daily = pd.concat(frames, ignore_index=True)
    return all_daily, core_audit


def build_annual_performance_table(
    all_daily: pd.DataFrame,
    arms: tuple[str, ...] = (
        PRIMARY_ARM, HRP_ARM, INV_VOL_CAP_ARM, "V5", "FIXED_BASKET",
        "GLOBAL_80_20_INDEX", "DOMESTIC_60_40", "CSI_ALL_SHARE", "CSI_300",
    ),
) -> pd.DataFrame:
    """Section 7.1: Year-by-year calendar returns, volatility, Sharpe, and max drawdown."""
    sub = all_daily.loc[all_daily["arm"].isin(arms)].copy()
    sub["date"] = pd.to_datetime(sub["date"]).dt.normalize()
    sub["year"] = sub["date"].dt.year
    rows = []
    for (arm, yr), grp in sub.groupby(["arm", "year"], sort=True):
        grp = grp.sort_values("date")
        is_init = bool(grp["is_initial"].iloc[0])
        r = grp["daily_return"].iloc[1:] if is_init else grp["daily_return"]
        if is_init and len(r):
            r = r.copy()
            r.iloc[0] = (1.0 + float(grp["daily_return"].iloc[0])) * (1.0 + float(r.iloc[0])) - 1.0
        if len(r) < 5:
            continue
        wealth = (1.0 + r).cumprod()
        ret_yr = float(wealth.iloc[-1] - 1.0)
        vol_yr = float(r.std(ddof=1) * np.sqrt(ANNUAL_SESSIONS))
        sr_yr = float(r.mean() * ANNUAL_SESSIONS / vol_yr) if vol_yr > 0 else np.nan
        peaks = np.maximum(1.0, wealth.cummax())
        mdd_yr = float((wealth / peaks - 1.0).min())
        rows.append({
            "year": int(yr),
            "arm": arm,
            "label": STRATEGY_LABELS.get(arm, arm),
            "sessions": len(r),
            "annual_return": ret_yr,
            "annualized_vol": vol_yr,
            "sharpe": sr_yr,
            "max_drawdown": mdd_yr,
        })
    return pd.DataFrame(rows)


def run_section7_2_out_of_sample_framework(
    ctx: AllocationContext,
    all_daily: pd.DataFrame,
    *,
    oos_split_date: str = "2020-01-01",
    walkforward_first_oos_year: int = 2017,
) -> dict[str, pd.DataFrame]:
    """Section 7.2: Comprehensive Out-of-Sample Evaluation Framework.

    Implements both protocols requested for the paper:
    1. Fixed Split Protocol:
       - Development / In-Sample: 2013-03-01 through 2019-12-31.
       - Grid search over overlay hyperparameters strictly within Development.
       - Freeze top Development configuration at 2019-12-31; evaluate untouched on
         Holdout / Out-of-Sample: 2020-01-01 through 2026-09-17 (alongside canonical
         M5_CORE_MIN_VAR_VOL18 and all benchmarks).
    2. Anchored Expanding Walk-Forward Re-Selection Protocol (2017-2026):
       - At the end of each year Y (starting Dec 2016 after ~4 years burn-in),
         select the highest-Sharpe configuration using ONLY [2013-03-01, Dec 31 Y],
         freeze its parameters for all resets in year Y+1, and stitch the strictly
         causal out-of-sample daily return path from Jan 2017 through Sep 2026.
    3. Stock-Sleeve Causal Walk-Forward IS vs OOS Split (2012-2019 vs 2020-2026).
    """
    split_ts = pd.Timestamp(oos_split_date).normalize()

    # Candidate hyperparameter grid (all lookbacks <= 12 so every config shares exact 2013-03-01 start)
    sat_lookbacks = (6, 12)
    v5_timing_pairs = ((3, 12), (6, 12))
    vol_coms = (30, 60, 120)
    optimizers = ("INV_VOL", "HRP", "MIN_VAR", "CORE_MIN_VAR")
    target_vols = (0.16, 0.18, 0.20, None)

    grid_configs = []
    grid_daily_map: dict[str, pd.DataFrame] = {}

    for idx, (sat_lb, (v5_s, v5_l), com, opt, tvol) in enumerate(
        product(sat_lookbacks, v5_timing_pairs, vol_coms, optimizers, target_vols)
    ):
        cid = f"CFG_{idx:03d}"
        tvol_str = f"{int(round(tvol * 100))}%" if tvol is not None else "Uncapped"
        daily_c, _, _ = run_custom_v53_backtest(
            ctx,
            arm_name=cid,
            sat_lookback_months=sat_lb,
            v5_short_lookback=v5_s,
            v5_long_lookback=v5_l,
            vol_com=float(com),
            optimizer=opt,
            target_vol=tvol,
        )
        grid_daily_map[cid] = daily_c

        is_stats = compute_portfolio_metrics(daily_c, arm_name=cid, end_date=split_ts - pd.Timedelta(days=1))
        oos_stats = compute_portfolio_metrics(daily_c, arm_name=cid, start_date=split_ts)
        full_stats = compute_portfolio_metrics(daily_c, arm_name=cid)

        is_canonical = (
            sat_lb == 12 and (v5_s, v5_l) == (3, 12) and com == 60
            and opt == "CORE_MIN_VAR" and tvol == 0.18
        )
        grid_configs.append({
            "config_id": cid,
            "is_canonical_v5_3": is_canonical,
            "sat_lookback_m": sat_lb,
            "v5_timing_lookbacks": f"{v5_s}M/{v5_l}M",
            "v5_short_m": v5_s,
            "v5_long_m": v5_l,
            "ewma_com_sessions": com,
            "optimizer": opt,
            "target_vol": tvol if tvol is not None else np.nan,
            "target_vol_label": tvol_str,
            "is_cagr": is_stats["cagr"],
            "is_vol": is_stats["annualized_volatility"],
            "is_sharpe": is_stats["sharpe"],
            "is_calmar": is_stats["calmar"],
            "is_max_dd": is_stats["max_drawdown"],
            "oos_cagr": oos_stats["cagr"],
            "oos_vol": oos_stats["annualized_volatility"],
            "oos_sharpe": oos_stats["sharpe"],
            "oos_calmar": oos_stats["calmar"],
            "oos_max_dd": oos_stats["max_drawdown"],
            "full_cagr": full_stats["cagr"],
            "full_sharpe": full_stats["sharpe"],
            "full_max_dd": full_stats["max_drawdown"],
            "sharpe_retention_ratio": oos_stats["sharpe"] / is_stats["sharpe"] if is_stats["sharpe"] > 0 else np.nan,
        })

    grid_df = pd.DataFrame(grid_configs).sort_values("is_sharpe", ascending=False).reset_index(drop=True)
    best_is_row = grid_df.iloc[0]
    best_is_cid = str(best_is_row["config_id"])
    best_is_daily = grid_daily_map[best_is_cid].assign(arm="DEV_TUNED_FROZEN_OOS")

    # Combine DEV_TUNED_FROZEN_OOS with canonical & benchmarks for clean IS vs OOS vs Full comparison
    compare_arms = [
        PRIMARY_ARM,
        "DEV_TUNED_FROZEN_OOS",
        HRP_ARM,
        INV_VOL_CAP_ARM,
        UNCAPPED_TIMED_ARM,
        "V5",
        "FIXED_BASKET",
        "CNY_CASH",
        "GLOBAL_80_20_INDEX",
        "DOMESTIC_60_40",
        "CSI_ALL_SHARE",
        "CSI_300",
    ]
    combined_daily = pd.concat([all_daily, best_is_daily], ignore_index=True)
    STRATEGY_LABELS["DEV_TUNED_FROZEN_OOS"] = (
        f"IS-Selected Frozen Config ({best_is_row['optimizer']}, "
        f"Vol={best_is_row['target_vol_label']}, COM={int(best_is_row['ewma_com_sessions'])})"
    )

    period_tables = []
    for p_label, s_dt, e_dt in (
        ("In-Sample / Development (2013-03 to 2019-12)", None, split_ts - pd.Timedelta(days=1)),
        ("Out-of-Sample / Holdout (2020-01 to 2026-09)", split_ts, None),
        ("Full Sample (2013-03 to 2026-09)", None, None),
    ):
        tbl = summarize_arms(
            combined_daily,
            arms=compare_arms,
            benchmark_returns=ctx.benchmarks_daily["CSI_ALL_SHARE"],
            mmf_returns=ctx.mmf_daily_return,
            start_date=s_dt,
            end_date=e_dt,
            rebase_subperiod=True,
        )
        tbl.insert(0, "period", p_label)
        period_tables.append(tbl)
    fixed_split_summary = pd.concat(period_tables, ignore_index=True)

    # Grid IS-to-OOS generalization & overfitting diagnostics
    rank_corr_sharpe = float(stats.spearmanr(grid_df["is_sharpe"], grid_df["oos_sharpe"]).statistic)
    rank_corr_calmar = float(stats.spearmanr(grid_df["is_calmar"], grid_df["oos_calmar"]).statistic)
    top_quartile_is = grid_df.head(max(1, len(grid_df) // 4))
    pbo_proxy = float((top_quartile_is["oos_sharpe"] < grid_df["oos_sharpe"].median()).mean())
    oos_diagnostics = pd.DataFrame([{
        "total_grid_configurations": len(grid_df),
        "best_is_config_id": best_is_cid,
        "best_is_spec": (
            f"opt={best_is_row['optimizer']}, vol={best_is_row['target_vol_label']}, "
            f"sat_lb={int(best_is_row['sat_lookback_m'])}M, v5={best_is_row['v5_timing_lookbacks']}, "
            f"com={int(best_is_row['ewma_com_sessions'])}"
        ),
        "best_is_dev_sharpe": float(best_is_row["is_sharpe"]),
        "best_is_holdout_sharpe": float(best_is_row["oos_sharpe"]),
        "canonical_dev_sharpe": float(grid_df.loc[grid_df["is_canonical_v5_3"], "is_sharpe"].iloc[0]),
        "canonical_holdout_sharpe": float(grid_df.loc[grid_df["is_canonical_v5_3"], "oos_sharpe"].iloc[0]),
        "canonical_is_rank": int(grid_df.index[grid_df["is_canonical_v5_3"]][0] + 1),
        "canonical_oos_percentile": float(
            (grid_df["oos_sharpe"] <= grid_df.loc[grid_df["is_canonical_v5_3"], "oos_sharpe"].iloc[0]).mean()
        ),
        "grid_is_oos_sharpe_spearman": rank_corr_sharpe,
        "grid_is_oos_calmar_spearman": rank_corr_calmar,
        "top_quartile_below_median_oos_share_pbo": pbo_proxy,
        "median_grid_oos_sharpe": float(grid_df["oos_sharpe"].median()),
    }])

    # Protocol 2: Anchored Expanding Walk-Forward Annual Re-Selection (2017-2026)
    base_dates = pd.DatetimeIndex(grid_daily_map["CFG_000"]["date"])
    years = sorted(base_dates[base_dates.year >= walkforward_first_oos_year].year.unique())

    # Pre-extract daily returns matrix (T x N_cfg) for fast exact anchored selection
    cfg_ids = grid_df["config_id"].tolist()
    ret_matrix = np.column_stack([grid_daily_map[cid]["daily_return"].to_numpy(dtype=float) for cid in cfg_ids])
    cfg_meta = grid_df.set_index("config_id")

    wf_selections = []
    wf_daily_slices = []

    for yr in years:
        train_mask = np.asarray(base_dates < pd.Timestamp(f"{yr}-01-01"), dtype=bool).copy()
        train_mask[0] = False  # exclude initial funding zero-elapsed row
        r_train = ret_matrix[train_mask]
        means = r_train.mean(axis=0) * ANNUAL_SESSIONS
        vols = r_train.std(axis=0, ddof=1) * np.sqrt(ANNUAL_SESSIONS)
        sharpes = np.divide(means, vols, out=np.full(len(cfg_ids), -np.inf), where=vols > 0)
        best_idx = int(np.argmax(sharpes))
        chosen_cid = cfg_ids[best_idx]
        meta = cfg_meta.loc[chosen_cid]

        yr_slice = grid_daily_map[chosen_cid].loc[base_dates.year == yr].copy()
        r_yr = yr_slice["daily_return"]
        vol_yr = float(r_yr.std(ddof=1) * np.sqrt(ANNUAL_SESSIONS)) if len(r_yr) > 2 else np.nan
        ret_yr = float((1.0 + r_yr).prod() - 1.0)
        sr_yr = float(r_yr.mean() * ANNUAL_SESSIONS / vol_yr) if vol_yr and vol_yr > 0 else np.nan

        wf_selections.append({
            "oos_year": int(yr),
            "training_window": f"2013-03 to {yr - 1}-12",
            "selected_config_id": chosen_cid,
            "selected_optimizer": meta["optimizer"],
            "selected_target_vol": meta["target_vol_label"],
            "selected_sat_lookback_m": int(meta["sat_lookback_m"]),
            "selected_v5_lookbacks": meta["v5_timing_lookbacks"],
            "selected_ewma_com": int(meta["ewma_com_sessions"]),
            "expanding_train_sharpe": float(sharpes[best_idx]),
            "realized_oos_year_return": ret_yr,
            "realized_oos_year_vol": vol_yr,
            "realized_oos_year_sharpe": sr_yr,
        })
        wf_daily_slices.append(yr_slice)

    wf_concat = pd.concat(wf_daily_slices, ignore_index=True).sort_values("date").reset_index(drop=True)
    # Seed an initial mark at the last session prior to walkforward_first_oos_year so rebasing is exact
    anchor_dt = base_dates[base_dates < pd.Timestamp(f"{walkforward_first_oos_year}-01-01")][-1]
    seed_row = wf_concat.iloc[[0]].copy()
    seed_row["date"] = anchor_dt
    seed_row["nav"] = 1.0
    seed_row["daily_return"] = 0.0
    seed_row["drawdown"] = 0.0
    seed_row["is_initial"] = True
    seed_row["one_way_turnover"] = 0.0
    seed_row["allocation_cost"] = 0.0

    wf_returns = wf_concat["daily_return"].to_numpy(dtype=float)
    wf_nav = np.cumprod(1.0 + wf_returns)
    wf_dd = wf_nav / np.maximum.accumulate(np.maximum(1.0, wf_nav)) - 1.0
    wf_concat["nav"] = wf_nav
    wf_concat["drawdown"] = wf_dd
    wf_concat["is_initial"] = False
    wf_daily = pd.concat([seed_row, wf_concat], ignore_index=True)
    wf_daily["arm"] = "WALK_FORWARD_ANCHORED_OOS"
    STRATEGY_LABELS["WALK_FORWARD_ANCHORED_OOS"] = f"Anchored Expanding Walk-Forward OOS ({walkforward_first_oos_year}–2026)"

    wf_comp_daily = pd.concat(
        [
            wf_daily,
            combined_daily.loc[
                combined_daily["arm"].isin([
                    PRIMARY_ARM, "DEV_TUNED_FROZEN_OOS", HRP_ARM, "V5",
                    "GLOBAL_80_20_INDEX", "DOMESTIC_60_40", "CSI_ALL_SHARE", "CSI_300"
                ])
                & combined_daily["date"].ge(anchor_dt)
            ],
        ],
        ignore_index=True,
    )
    walkforward_summary = summarize_arms(
        wf_comp_daily,
        arms=[
            "WALK_FORWARD_ANCHORED_OOS", PRIMARY_ARM, HRP_ARM,
            "V5", "GLOBAL_80_20_INDEX", "DOMESTIC_60_40", "CSI_ALL_SHARE", "CSI_300",
        ],
        benchmark_returns=ctx.benchmarks_daily["CSI_ALL_SHARE"],
        mmf_returns=ctx.mmf_daily_return,
        start_date=anchor_dt,
        rebase_subperiod=True,
    )

    # Stock-Sleeve Causal Walk-Forward Forecast & Funded IS vs OOS Split (2012-2019 vs 2020-2026)
    pred_fm = pd.read_csv(
        ctx.stock_run_dir / "evaluation" / "predictive_by_formation.csv",
        parse_dates=["formation_date"],
    )
    stock_is_oos_rows = []
    for p_lbl, f_mask, d_start, d_end in (
        ("In-Sample (2012-03 to 2019-12)", pred_fm["formation_date"] < split_ts, "2012-03-01", "2019-12-31"),
        ("Out-of-Sample (2020-01 to 2026-09)", pred_fm["formation_date"] >= split_ts, "2020-01-01", "2026-09-17"),
        ("Full Stock Sample (2012-03 to 2026-09)", pred_fm["formation_date"].notna(), "2012-03-01", "2026-09-17"),
    ):
        for arm in ("ORIGINAL_RF2", "ORIGINAL_RF_RF", "EXPANDED_RF2", "EXPANDED_RF_RF"):
            pf = pred_fm.loc[f_mask & pred_fm["arm"].eq(arm) & pred_fm["rank_ic"].notna()]
            ic_m, _, ic_t, _ = newey_west_tstat(pf["rank_ic"], lags=3)
            fd = ctx.v5_funded_daily.loc[
                ctx.v5_funded_daily["arm"].eq(arm)
                & ctx.v5_funded_daily["trade_date"].between(d_start, d_end)
            ].sort_values("trade_date")
            r_fd = fd["net_return"]
            w_fd = (1.0 + r_fd).cumprod()
            cagr_fd = float(w_fd.iloc[-1] ** (ANNUAL_SESSIONS / len(r_fd)) - 1.0)
            vol_fd = float(r_fd.std(ddof=1) * np.sqrt(ANNUAL_SESSIONS))
            sr_fd = float(r_fd.mean() * ANNUAL_SESSIONS / vol_fd) if vol_fd > 0 else np.nan
            mdd_fd = float((w_fd / np.maximum(1.0, w_fd.cummax()) - 1.0).min())
            stock_is_oos_rows.append({
                "period": p_lbl,
                "stock_arm": arm,
                "scored_formations": len(pf),
                "mean_rank_ic": ic_m,
                "nw_tstat_ic": ic_t,
                "mean_tail_auc": float(pf["extreme_label_auc"].mean()),
                "funded_sessions": len(r_fd),
                "funded_net_cagr": cagr_fd,
                "funded_net_vol": vol_fd,
                "funded_net_sharpe": sr_fd,
                "funded_net_max_dd": mdd_fd,
            })

    return {
        "oos_grid_results": grid_df,
        "oos_fixed_split_summary": fixed_split_summary,
        "oos_generalization_diagnostics": oos_diagnostics,
        "walkforward_annual_selections": pd.DataFrame(wf_selections),
        "walkforward_oos_summary": walkforward_summary,
        "walkforward_daily": wf_daily,
        "dev_tuned_daily": best_is_daily,
        "stock_sleeve_is_oos_summary": pd.DataFrame(stock_is_oos_rows),
    }


def run_section7_3_attribution(
    ctx: AllocationContext,
    all_daily: pd.DataFrame,
    *,
    oos_split_date: str = "2020-01-01",
) -> dict[str, pd.DataFrame]:
    """Section 7.3: Multi-Level Return, FX, Tactical, Stock-Sleeve, Euler Risk, and Regression Attribution."""
    levels = ctx.inputs.valuation_levels
    usd_levels = ctx.marks_usd
    fx_levels = ctx.fx_levels

    val_ret = levels.pct_change(fill_method=None).fillna(0.0)
    usd_ret = usd_levels.pct_change(fill_method=None).fillna(0.0)
    fx_ret = fx_levels.pct_change(fill_method=None).fillna(0.0)

    # 1. Exact Multi-Asset Sleeve & Local-USD / Spot-FX / Interaction Return Attribution
    attr_arms = (PRIMARY_ARM, HRP_ARM, INV_VOL_CAP_ARM, UNCAPPED_TIMED_ARM, "FIXED_BASKET")
    sleeve_rows = []
    split_ts = pd.Timestamp(oos_split_date).normalize()

    for arm in attr_arms:
        grp_full = all_daily.loc[all_daily["arm"].eq(arm)].sort_values("date").set_index("date")
        if grp_full.empty:
            continue
        nav = grp_full["nav"]
        prior_nav = nav.shift(fill_value=1.0)
        w_cols = [f"weight_{s}" for s in ["V5", "CNY_CASH", *ASSETS]]
        beg_holdings = grp_full[w_cols].rename(columns=lambda c: c[7:]).shift(fill_value=0.0).mul(prior_nav, axis=0)

        usd_pnl = beg_holdings[list(ASSETS)] * usd_ret.reindex(nav.index)
        fx_pnl = beg_holdings[list(ASSETS)].mul(fx_ret.reindex(nav.index), axis=0)
        inter_pnl = usd_pnl.mul(fx_ret.reindex(nav.index), axis=0)
        v5_cash_pnl = beg_holdings[["V5", "CNY_CASH"]] * val_ret.loc[nav.index, ["V5", "CNY_CASH"]]
        fee_pnl = -grp_full["allocation_cost"]

        recon = (usd_pnl + fx_pnl + inter_pnl).sum(axis=1) + v5_cash_pnl.sum(axis=1) + fee_pnl
        residual = (nav - prior_nav) - recon
        if float(residual.abs().max()) > 1e-9:
            raise AssertionError(f"Daily multi-asset P&L attribution failed for {arm}: {residual.abs().max()}")

        # Compute both wealth-unit P&L and arithmetic annual return contribution (sum(daily_contrib_r) * 252 / N)
        # where daily_contrib_r = component_pnl / prior_nav
        for period_lbl, mask in (
            ("Full Sample (2013-2026)", pd.Series(True, index=nav.index)),
            ("In-Sample (2013-2019)", nav.index < split_ts),
            ("Out-of-Sample (2020-2026)", nav.index >= split_ts),
        ):
            idx_sub = nav.index[mask]
            # Exclude day-0 funding mark for return-rate annualization
            ret_idx = idx_sub[idx_sub > grp_full.index[0]]
            n_sess = len(ret_idx)
            if n_sess < 5:
                continue
            start_wealth = float(prior_nav.loc[idx_sub[0]])
            p_nav_sub = prior_nav.loc[ret_idx]
            mean_w = grp_full.loc[ret_idx, w_cols].rename(columns=lambda c: c[7:]).mean()

            for asset in ASSETS:
                loc_r = float((usd_pnl.loc[ret_idx, asset] / p_nav_sub).mean() * ANNUAL_SESSIONS)
                fx_r = float((fx_pnl.loc[ret_idx, asset] / p_nav_sub).mean() * ANNUAL_SESSIONS)
                int_r = float((inter_pnl.loc[ret_idx, asset] / p_nav_sub).mean() * ANNUAL_SESSIONS)
                tot_pnl = float(
                    (usd_pnl.loc[idx_sub, asset] + fx_pnl.loc[idx_sub, asset] + inter_pnl.loc[idx_sub, asset]).sum()
                    / start_wealth
                )
                sleeve_rows.append({
                    "period": period_lbl,
                    "arm": arm,
                    "component": asset,
                    "mean_weight": float(mean_w[asset]),
                    "local_return_contrib_ann": loc_r,
                    "fx_return_contrib_ann": fx_r,
                    "interaction_contrib_ann": int_r,
                    "total_return_contrib_ann": loc_r + fx_r + int_r,
                    "cumulative_wealth_pnl_fraction": tot_pnl,
                })
            for dom in ("V5", "CNY_CASH"):
                dom_r = float((v5_cash_pnl.loc[ret_idx, dom] / p_nav_sub).mean() * ANNUAL_SESSIONS)
                dom_pnl = float(v5_cash_pnl.loc[idx_sub, dom].sum() / start_wealth)
                sleeve_rows.append({
                    "period": period_lbl,
                    "arm": arm,
                    "component": dom,
                    "mean_weight": float(mean_w[dom]),
                    "local_return_contrib_ann": dom_r,
                    "fx_return_contrib_ann": 0.0,
                    "interaction_contrib_ann": 0.0,
                    "total_return_contrib_ann": dom_r,
                    "cumulative_wealth_pnl_fraction": dom_pnl,
                })
            fee_r = float((fee_pnl.loc[idx_sub] / prior_nav.loc[idx_sub]).sum() * ANNUAL_SESSIONS / n_sess)
            sleeve_rows.append({
                "period": period_lbl,
                "arm": arm,
                "component": "Allocation_Fees",
                "mean_weight": 0.0,
                "local_return_contrib_ann": fee_r,
                "fx_return_contrib_ann": 0.0,
                "interaction_contrib_ann": 0.0,
                "total_return_contrib_ann": fee_r,
                "cumulative_wealth_pnl_fraction": float(fee_pnl.loc[idx_sub].sum() / start_wealth),
            })

    sleeve_attribution = pd.DataFrame(sleeve_rows)
    # Add percentage share of total arithmetic return per (period, arm)
    totals = sleeve_attribution.groupby(["period", "arm"])["total_return_contrib_ann"].transform("sum")
    sleeve_attribution["share_of_total_return"] = np.where(
        totals.abs() > 1e-9, sleeve_attribution["total_return_contrib_ann"] / totals, np.nan
    )

    # 2. Ex-Ante & Ex-Post Euler Variance / Volatility Risk Attribution across Sleeves
    risk_assets = ["V5", *ASSETS]
    primary_daily = all_daily.loc[all_daily["arm"].eq(PRIMARY_ARM)].sort_values("date").set_index("date").iloc[1:]
    r_assets = val_ret.loc[primary_daily.index, risk_assets]
    w_daily = primary_daily[[f"weight_{a}" for a in risk_assets]].rename(columns=lambda c: c[7:])

    # Ex-post realized contribution: Cov(w_{i,t-1} r_{i,t}, r_{p,t}) / Var(r_{p,t})
    lag_w = primary_daily[[f"weight_{a}" for a in risk_assets]].rename(columns=lambda c: c[7:]).shift(1).iloc[1:]
    comp_daily_ret = lag_w * r_assets.iloc[1:]
    port_gross_ret = comp_daily_ret.sum(axis=1)
    port_var = float(port_gross_ret.var(ddof=1))
    port_vol_ann = float(np.sqrt(port_var * ANNUAL_SESSIONS))

    # Also compare ex-post risk contribution of Static 80/20 Fixed Basket and Uncapped M3
    euler_rows = []
    for arm in (PRIMARY_ARM, HRP_ARM, UNCAPPED_TIMED_ARM, "FIXED_BASKET", "V5"):
        g_a = all_daily.loc[all_daily["arm"].eq(arm)].sort_values("date").set_index("date")
        lw = g_a[[f"weight_{a}" for a in risk_assets]].rename(columns=lambda c: c[7:]).shift(1).iloc[1:]
        cr = lw * val_ret.loc[lw.index, risk_assets]
        pr = cr.sum(axis=1)
        pvar = float(pr.var(ddof=1))
        pvol = float(np.sqrt(pvar * ANNUAL_SESSIONS))
        for a in risk_assets:
            cov_a_p = float(cr[a].cov(pr))
            pcr = cov_a_p / pvar if pvar > 0 else np.nan
            ccr_vol = pcr * pvol
            asset_vol = float(val_ret.loc[lw.index, a].std(ddof=1) * np.sqrt(ANNUAL_SESSIONS))
            euler_rows.append({
                "arm": arm,
                "label": STRATEGY_LABELS.get(arm, arm),
                "asset": a,
                "mean_weight": float(lw[a].mean()),
                "standalone_asset_vol_ann": asset_vol,
                "component_vol_contrib_ann": ccr_vol,
                "pct_risk_contribution": pcr,
                "portfolio_vol_ann": pvol,
            })
        euler_rows.append({
            "arm": arm,
            "label": STRATEGY_LABELS.get(arm, arm),
            "asset": "CNY_CASH",
            "mean_weight": float(g_a["weight_CNY_CASH"].shift(1).iloc[1:].mean()),
            "standalone_asset_vol_ann": 0.0,
            "component_vol_contrib_ann": 0.0,
            "pct_risk_contribution": 0.0,
            "portfolio_vol_ann": pvol,
        })
    euler_risk_attribution = pd.DataFrame(euler_rows)

    # 3. Stock-Sleeve Return Attribution Bridge (A-share market vs CITIC industry vs stock selection vs cash vs costs)
    stock_attr_summary = _build_stock_sleeve_attribution_summary(ctx)

    # 4. Multi-Factor & Henriksson-Merton Downside-Convexity Time-Series Regressions (Monthly, HAC Newey-West SE)
    reg_rows = _run_factor_and_convexity_regressions(ctx, all_daily)

    return {
        "sleeve_and_fx_attribution": sleeve_attribution,
        "euler_risk_attribution": euler_risk_attribution,
        "stock_sleeve_attribution": stock_attr_summary,
        "factor_regression_attribution": reg_rows,
    }


def _build_stock_sleeve_attribution_summary(ctx: AllocationContext) -> pd.DataFrame:
    """Reproduce the funded sleeve's market, combined active, cash and cost decomposition."""
    stock_daily_path = ctx.root / "outputs" / "v5_further_evaluation" / "refit" / "stock_daily.csv"
    if stock_daily_path.is_file():
        sd = pd.read_csv(stock_daily_path, parse_dates=["trade_date"])
        sd = sd.loc[sd["policy"].eq("archived")].sort_values("trade_date").reset_index(drop=True)
    else:
        sd = ctx.v5_funded_daily.loc[ctx.v5_funded_daily["arm"].eq("EXPANDED_RF_RF")].sort_values("trade_date").copy()

    # Exact decomposition available directly from daily funded ledger + CSI All Share benchmark
    csi = ctx.benchmarks_daily["CSI_ALL_SHARE"]
    sd_alloc = sd.loc[sd["trade_date"].isin(csi.index)].copy().set_index("trade_date")
    mkt_r = csi.reindex(sd_alloc.index).iloc[1:]
    net_r = sd_alloc["net_return"].iloc[1:]
    gross_r = sd_alloc["gross_addback_return"].iloc[1:]
    cost_r = net_r - gross_r
    eq_w = (1.0 - sd_alloc["cash_weight"]).shift(1).fillna(1.0).iloc[1:]
    cash_w = (1.0 - eq_w)

    mkt_exposure_r = eq_w * mkt_r
    cash_timing_r = -cash_w * mkt_r  # difference vs 100% invested CSI All Share
    security_alpha_gross_r = gross_r - mkt_exposure_r

    # The archived exhibit reports active stock and industry effects together.
    # Keep the two finer attribution rows as missing to preserve its table schema.
    rows = [
        {
            "component": "CSI All Share Market Return (100% Invested Reference)",
            "annualized_arithmetic_contrib": float(mkt_r.mean() * ANNUAL_SESSIONS),
        },
        {
            "component": "Internal Cash Drag / Market Timing Effect",
            "annualized_arithmetic_contrib": float(cash_timing_r.mean() * ANNUAL_SESSIONS),
        },
        {
            "component": "Gross Active Equity Selection + Industry Alpha",
            "annualized_arithmetic_contrib": float(security_alpha_gross_r.mean() * ANNUAL_SESSIONS),
        },
        {
            "component": "  of which: CITIC L1 Industry Allocation (Brinson)",
            "annualized_arithmetic_contrib": np.nan,
        },
        {
            "component": "  of which: Within-Industry Stock Selection (Brinson)",
            "annualized_arithmetic_contrib": np.nan,
        },
        {
            "component": "Modeled A-Share Trading Costs (Commission + Slippage)",
            "annualized_arithmetic_contrib": float(cost_r.mean() * ANNUAL_SESSIONS),
        },
        {
            "component": "Total Net V5 A-Share Sleeve Arithmetic Return",
            "annualized_arithmetic_contrib": float(net_r.mean() * ANNUAL_SESSIONS),
        },
    ]
    return pd.DataFrame(rows)


def _run_factor_and_convexity_regressions(
    ctx: AllocationContext,
    all_daily: pd.DataFrame,
) -> pd.DataFrame:
    """Run HAC time-series regressions: CAPM, Multi-Asset 5-Factor, and Henriksson-Merton Timing Convexity."""
    # Monthly complete returns across sample
    p_daily = all_daily.loc[all_daily["arm"].eq(PRIMARY_ARM)]
    hrp_daily = all_daily.loc[all_daily["arm"].eq(HRP_ARM)]
    v5_daily = all_daily.loc[all_daily["arm"].eq("V5")]
    csi_daily = all_daily.loc[all_daily["arm"].eq("CSI_ALL_SHARE")]
    mmf_daily = all_daily.loc[all_daily["arm"].eq("CNY_MMF_003003")]

    rp = monthly_returns_from_daily_nav(p_daily).iloc[1:-1]
    r_hrp = monthly_returns_from_daily_nav(hrp_daily).iloc[1:-1]
    rv5 = monthly_returns_from_daily_nav(v5_daily).iloc[1:-1]
    rm = monthly_returns_from_daily_nav(csi_daily).iloc[1:-1]
    rf = monthly_returns_from_daily_nav(mmf_daily, include_initial_fee_in_first_month=False).iloc[1:-1]

    # Foreign monthly factor returns in CNY
    lvls = ctx.inputs.valuation_levels.loc[p_daily["date"].min():]
    sat_m = lvls[list(ASSETS)].resample("ME").last().pct_change().dropna()
    sat_m.index = sat_m.index.to_period("M").astype(str)
    fx_m = ctx.fx_levels.reindex(lvls.index).resample("ME").last().pct_change().dropna()
    fx_m.index = fx_m.index.to_period("M").astype(str)

    common = rp.index.intersection(rm.index).intersection(sat_m.index).intersection(rf.index)
    y_prim = (rp.loc[common] - rf.loc[common]).to_numpy(dtype=float)
    y_hrp = (r_hrp.loc[common] - rf.loc[common]).to_numpy(dtype=float)
    y_v5 = (rv5.loc[common] - rf.loc[common]).to_numpy(dtype=float)
    xm = (rm.loc[common] - rf.loc[common]).to_numpy(dtype=float)
    x_ivv = (sat_m.loc[common, "IVV"] - rf.loc[common]).to_numpy(dtype=float)
    x_ief = (sat_m.loc[common, "IEF"] - rf.loc[common]).to_numpy(dtype=float)
    x_gld = (sat_m.loc[common, "GLD"] - rf.loc[common]).to_numpy(dtype=float)
    x_aqm = (sat_m.loc[common, "AQMIX"] - rf.loc[common]).to_numpy(dtype=float)
    x_put = np.maximum(0.0, -xm)  # Henriksson-Merton protective put payoff max(0, -R_m)

    specs = [
        ("Proposed Strategy · Domestic CAPM", y_prim, {"Market_CSI": xm}),
        (
            "Proposed Strategy · Multi-Asset 5-Factor",
            y_prim,
            {"Market_CSI": xm, "US_Eq_IVV": x_ivv, "US_Bond_IEF": x_ief, "Gold_GLD": x_gld, "MgdFut_AQMIX": x_aqm},
        ),
        (
            "Proposed Strategy · Henriksson-Merton Convexity",
            y_prim,
            {"Market_CSI": xm, "Downside_Put_max(0,-Rm)": x_put},
        ),
        (
            "HRP Alternative · Multi-Asset 5-Factor",
            y_hrp,
            {"Market_CSI": xm, "US_Eq_IVV": x_ivv, "US_Bond_IEF": x_ief, "Gold_GLD": x_gld, "MgdFut_AQMIX": x_aqm},
        ),
        ("100% V5 Sleeve · Domestic CAPM", y_v5, {"Market_CSI": xm}),
    ]

    records = []
    for model_name, y_vec, x_dict in specs:
        X = sm.add_constant(pd.DataFrame(x_dict))
        fit = sm.OLS(y_vec, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        row = {
            "model": model_name,
            "months": len(y_vec),
            "alpha_monthly": float(fit.params["const"]),
            "alpha_annualized": float(fit.params["const"] * 12.0),
            "alpha_hac_tstat": float(fit.tvalues["const"]),
            "alpha_hac_pval": float(fit.pvalues["const"]),
            "adj_r2": float(fit.rsquared_adj),
        }
        for col in x_dict:
            row[f"beta_{col}"] = float(fit.params[col])
            row[f"tstat_{col}"] = float(fit.tvalues[col])
        records.append(row)
    return pd.DataFrame(records)


def ledoit_wolf_sharpe_test(
    r1: pd.Series | np.ndarray,
    r2: pd.Series | np.ndarray,
    *,
    annualization: int = ANNUAL_SESSIONS,
    block_size: int = 21,
    n_boot: int = 5_000,
    seed: int = 42,
) -> dict:
    """Ledoit & Wolf (2008) HAC Delta-Method & Circular Block-Bootstrap Sharpe Ratio Difference Test."""
    df = pd.DataFrame({"r1": r1, "r2": r2}).replace([np.inf, -np.inf], np.nan).dropna()
    x1 = df["r1"].to_numpy(dtype=float)
    x2 = df["r2"].to_numpy(dtype=float)
    n = len(df)
    if n < 30:
        return {"observations": n, "sr1": np.nan, "sr2": np.nan, "delta_sr": np.nan, "hac_pval": np.nan}

    m1, m2 = float(x1.mean()), float(x2.mean())
    g1, g2 = float(np.mean(x1 ** 2)), float(np.mean(x2 ** 2))
    v1, v2 = max(g1 - m1 ** 2, 1e-18), max(g2 - m2 ** 2, 1e-18)
    s1_raw, s2_raw = m1 / np.sqrt(v1), m2 / np.sqrt(v2)
    scale = np.sqrt(annualization)
    sr1, sr2 = float(s1_raw * scale), float(s2_raw * scale)
    delta_sr = sr1 - sr2

    # Gradient of f(m1, m2, g1, g2) = m1 / (g1 - m1^2)^{1/2} - m2 / (g2 - m2^2)^{1/2}
    grad = np.array([
        g1 / (v1 ** 1.5),
        -g2 / (v2 ** 1.5),
        -0.5 * m1 / (v1 ** 1.5),
        0.5 * m2 / (v2 ** 1.5),
    ])

    U = np.column_stack([x1 - m1, x2 - m2, x1 ** 2 - g1, x2 ** 2 - g2])
    bw = max(1, int(np.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))))
    psi = (U.T @ U) / n
    for lag in range(1, min(bw, n - 1) + 1):
        w = 1.0 - lag / (bw + 1.0)
        cov_l = (U[lag:].T @ U[:-lag]) / n
        psi += w * (cov_l + cov_l.T)

    var_raw = float(max(grad @ psi @ grad, 1e-18) / n)
    hac_se = float(np.sqrt(var_raw) * scale)
    z_hac = delta_sr / hac_se if hac_se > 0 else np.nan
    p_hac = float(2.0 * stats.norm.sf(abs(z_hac))) if np.isfinite(z_hac) else np.nan

    # Circular moving-block bootstrap CI and centered p-value on daily blocks
    b = min(max(1, block_size), n)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / b))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(b)) % n
    flat_idx = idx.reshape(n_boot, -1)[:, :n]

    b1 = x1[flat_idx]
    b2 = x2[flat_idx]
    bs1 = b1.mean(axis=1) / np.maximum(b1.std(axis=1, ddof=1), 1e-12) * scale
    bs2 = b2.mean(axis=1) / np.maximum(b2.std(axis=1, ddof=1), 1e-12) * scale
    b_diff = bs1 - bs2
    ci_low, ci_high = np.quantile(b_diff, [0.025, 0.975])
    centered = b_diff - delta_sr
    boot_pval = float(max((np.abs(centered) >= abs(delta_sr)).mean(), 1.0 / n_boot))

    return {
        "observations": n,
        "sr_strategy": sr1,
        "sr_benchmark": sr2,
        "delta_sharpe": delta_sr,
        "hac_se": hac_se,
        "hac_zstat": z_hac,
        "hac_pval": p_hac,
        "boot_ci95_low": float(ci_low),
        "boot_ci95_high": float(ci_high),
        "boot_pval": boot_pval,
    }


def probabilistic_and_deflated_sharpe(
    returns: pd.Series | np.ndarray,
    *,
    benchmark_annual_sr: float = 0.0,
    n_trials: int = 1,
    trials_annual_sr_std: float = 0.0,
    annualization: int = ANNUAL_SESSIONS,
) -> dict:
    """Bailey & López de Prado (2014) Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio (DSR)."""
    r = pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 20:
        return {"observations": n, "psr_vs_benchmark": np.nan, "dsr": np.nan}

    sr_0 = float(r.mean() / r.std(ddof=1))  # per-observation non-annualized SR
    sr_ann = float(sr_0 * np.sqrt(annualization))
    skew = float(stats.skew(r, bias=False))
    kurt_pearson = float(stats.kurtosis(r, fisher=False, bias=False))

    radicand = max(1e-12, (1.0 - skew * sr_0 + 0.25 * (kurt_pearson - 1.0) * (sr_0 ** 2)) / (n - 1.0))
    se_sr0 = float(np.sqrt(radicand))

    sr_bench_0 = benchmark_annual_sr / np.sqrt(annualization)
    z_psr = (sr_0 - sr_bench_0) / se_sr0
    psr = float(stats.norm.cdf(z_psr))

    # Expected maximum non-annualized SR across n_trials independent/effective configurations
    if n_trials > 1 and trials_annual_sr_std > 0:
        std_0 = trials_annual_sr_std / np.sqrt(annualization)
        q1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
        q2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        sr_max_0 = float(std_0 * ((1.0 - EULER_GAMMA) * q1 + EULER_GAMMA * q2))
    else:
        sr_max_0 = sr_bench_0
    z_dsr = (sr_0 - sr_max_0) / se_sr0
    dsr = float(stats.norm.cdf(z_dsr))

    return {
        "observations": n,
        "annualized_sharpe": sr_ann,
        "skewness": skew,
        "pearson_kurtosis": kurt_pearson,
        "non_normal_sr_se_ann": float(se_sr0 * np.sqrt(annualization)),
        "benchmark_annual_sr": benchmark_annual_sr,
        "psr_vs_benchmark": psr,
        "n_trials_assumed": int(n_trials),
        "expected_max_null_sr_ann": float(sr_max_0 * np.sqrt(annualization)),
        "deflated_sharpe_ratio_dsr": dsr,
    }


def white_reality_check_and_spa(
    candidate_daily_returns: pd.DataFrame,
    benchmark_daily_returns: pd.Series,
    *,
    block_size: int = 21,
    n_boot: int = 5_000,
    seed: int = 42,
) -> dict:
    """White (2000) Reality Check and Hansen (2005) SPA joint multiple-testing bootstrap p-values."""
    aligned = candidate_daily_returns.copy()
    b = benchmark_daily_returns.reindex(aligned.index)
    valid = aligned.notna().all(axis=1) & b.notna()
    D = aligned.loc[valid].sub(b.loc[valid], axis=0).to_numpy(dtype=float)  # T x M
    n, m = D.shape
    d_bar = D.mean(axis=0)  # (M,)

    # HAC standard error per candidate column for Hansen SPA studentization
    bw = max(1, int(np.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))))
    U = D - d_bar[None, :]
    omega = np.sum(U ** 2, axis=0) / n
    for lag in range(1, min(bw, n - 1) + 1):
        w = 1.0 - lag / (bw + 1.0)
        omega += 2.0 * w * np.sum(U[lag:] * U[:-lag], axis=0) / n
    omega = np.maximum(omega, 1e-18)
    se_vec = np.sqrt(omega / n)

    t_rc = float(np.max(np.sqrt(n) * d_bar))
    t_spa = float(np.max(np.maximum(0.0, d_bar / se_vec)))

    # Hansen (2005) consistent centering threshold
    thresh = -np.sqrt((omega / n) * 2.0 * np.log(max(np.log(n), 1.0001)))
    mu_c = np.where(d_bar >= thresh, d_bar, 0.0)

    blk = min(max(1, block_size), n)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / blk))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(blk)) % n
    flat_idx = idx.reshape(n_boot, -1)[:, :n]

    # Compute bootstrap means in chunks to keep peak memory tiny
    rc_boot = np.empty(n_boot, dtype=float)
    spa_boot = np.empty(n_boot, dtype=float)
    chunk = 500
    for c0 in range(0, n_boot, chunk):
        c1 = min(n_boot, c0 + chunk)
        b_means = D[flat_idx[c0:c1]].mean(axis=1)  # (chunk, M)
        rc_centered = np.sqrt(n) * (b_means - d_bar[None, :])
        rc_boot[c0:c1] = np.max(rc_centered, axis=1)
        spa_centered = (b_means - mu_c[None, :]) / se_vec[None, :]
        spa_boot[c0:c1] = np.max(np.maximum(0.0, spa_centered), axis=1)

    p_rc = float(max((rc_boot >= t_rc).mean(), 1.0 / n_boot))
    p_spa = float(max((spa_boot >= t_spa).mean(), 1.0 / n_boot))
    best_col = candidate_daily_returns.columns[int(np.argmax(d_bar))]
    return {
        "candidates_tested": m,
        "observations": n,
        "best_candidate": str(best_col),
        "best_annualized_excess_return": float(np.max(d_bar) * ANNUAL_SESSIONS),
        "white_rc_stat": t_rc,
        "white_reality_check_pval": p_rc,
        "hansen_spa_stat": t_spa,
        "hansen_spa_consistent_pval": p_spa,
    }


def run_section7_4_statistical_significance(
    ctx: AllocationContext,
    all_daily: pd.DataFrame,
    oos_results: dict[str, pd.DataFrame],
    *,
    oos_split_date: str = "2020-01-01",
) -> dict[str, pd.DataFrame]:
    """Section 7.4: Comprehensive Hypothesis Testing & Multiple-Testing Adjustments."""
    split_ts = pd.Timestamp(oos_split_date).normalize()
    benchmarks = [
        "CSI_ALL_SHARE",
        "CSI_300",
        "DOMESTIC_60_40",
        "GLOBAL_80_20_INDEX",
        "GLOBAL_EQUAL_6",
        "V5",
        "CNY_CASH",
        "FIXED_BASKET",
        HRP_ARM,
    ]

    p_full = all_daily.loc[all_daily["arm"].eq(PRIMARY_ARM)].sort_values("date").set_index("date")
    sharpe_rows = []
    monthly_rows = []

    for period_lbl, s_dt, e_dt in (
        ("Full Sample (2013-03 to 2026-09)", p_full.index[1], p_full.index[-1]),
        ("Out-of-Sample (2020-01 to 2026-09)", split_ts, p_full.index[-1]),
    ):
        rp_d = p_full.loc[s_dt:e_dt, "daily_return"]
        p_sub = all_daily.loc[
            all_daily["arm"].eq(PRIMARY_ARM) & all_daily["date"].between(s_dt, e_dt)
        ]
        mp = monthly_returns_from_daily_nav(p_sub, include_initial_fee_in_first_month=False)
        if len(mp) > 2:
            mp = mp.iloc[:-1]  # complete months

        p_rows_sr = []
        p_rows_m = []
        for comp in benchmarks:
            c_df = all_daily.loc[all_daily["arm"].eq(comp)].sort_values("date").set_index("date")
            if c_df.empty:
                continue
            rc_d = c_df.loc[s_dt:e_dt, "daily_return"]
            lw = ledoit_wolf_sharpe_test(rp_d, rc_d, annualization=ANNUAL_SESSIONS, n_boot=5_000)
            p_rows_sr.append({
                "period": period_lbl,
                "strategy": PRIMARY_ARM,
                "comparator": comp,
                "comparator_label": STRATEGY_LABELS.get(comp, comp),
                **lw,
            })

            c_sub = all_daily.loc[
                all_daily["arm"].eq(comp) & all_daily["date"].between(s_dt, e_dt)
            ]
            mc = monthly_returns_from_daily_nav(c_sub, include_initial_fee_in_first_month=False)
            common_m = mp.index.intersection(mc.index)
            diff_m = mp.loc[common_m] - mc.loc[common_m]
            m_mean, m_se, m_t, m_p = newey_west_tstat(diff_m, lags=3)
            m_boot = circular_block_bootstrap_mean(diff_m, block_size=6, n_boot=10_000, seed=42)
            p_rows_m.append({
                "period": period_lbl,
                "strategy": PRIMARY_ARM,
                "comparator": comp,
                "comparator_label": STRATEGY_LABELS.get(comp, comp),
                "paired_months": len(diff_m),
                "mean_monthly_excess": m_mean,
                "annualized_excess_approx": m_mean * 12.0,
                "nw_se": m_se,
                "nw_tstat": m_t,
                "nw_pval": m_p,
                "boot_ci95_low": m_boot["ci95_low"],
                "boot_ci95_high": m_boot["ci95_high"],
                "boot_pval": m_boot["boot_pval"],
                "monthly_win_rate": m_boot["positive_share"],
            })

        df_sr = pd.DataFrame(p_rows_sr)
        df_sr["holm_hac_pval"] = holm_bonferroni_pvalues(df_sr["hac_pval"])
        df_sr["bh_fdr_qval"] = benjamini_hochberg_qvalues(df_sr["hac_pval"])
        sharpe_rows.append(df_sr)

        df_m = pd.DataFrame(p_rows_m)
        df_m["holm_nw_pval"] = holm_bonferroni_pvalues(df_m["nw_pval"])
        df_m["bh_fdr_qval"] = benjamini_hochberg_qvalues(df_m["nw_pval"])
        monthly_rows.append(df_m)

    # PSR & Deflated Sharpe Ratio accounting for the full 192-config hyperparameter grid!
    grid_df = oos_results["oos_grid_results"]
    n_grid = len(grid_df)
    std_full_sr = float(grid_df["full_sharpe"].std(ddof=1))
    std_oos_sr = float(grid_df["oos_sharpe"].std(ddof=1))

    csi_sr_full = float(
        summarize_arms(all_daily, arms=["CSI_ALL_SHARE"]).loc[0, "sharpe"]
    )
    csi_sr_oos = float(
        summarize_arms(all_daily, arms=["CSI_ALL_SHARE"], start_date=split_ts).loc[0, "sharpe"]
    )

    psr_dsr_rows = [
        {
            "sample": "Full Sample · vs Zero Threshold (N=1)",
            **probabilistic_and_deflated_sharpe(p_full["daily_return"].iloc[1:], benchmark_annual_sr=0.0, n_trials=1),
        },
        {
            "sample": "Full Sample · vs CSI All Share SR & Deflated over All Grid Trials",
            **probabilistic_and_deflated_sharpe(
                p_full["daily_return"].iloc[1:],
                benchmark_annual_sr=csi_sr_full,
                n_trials=n_grid,
                trials_annual_sr_std=std_full_sr,
            ),
        },
        {
            "sample": "Out-of-Sample (2020-2026) · vs CSI All Share SR & Deflated over Effective Trials",
            **probabilistic_and_deflated_sharpe(
                p_full.loc[split_ts:, "daily_return"],
                benchmark_annual_sr=csi_sr_oos,
                n_trials=20,  # effective independent architectural degrees of freedom
                trials_annual_sr_std=std_oos_sr,
            ),
        },
    ]

    # White Reality Check & Hansen SPA across all V5.3 strategy arms vs CSI All Share & Passive Global 80/20
    v53_arms = [PRIMARY_ARM, HRP_ARM, SAT_MIN_VAR_ARM, INV_VOL_CAP_ARM, UNCAPPED_TIMED_ARM, "FIXED_BASKET"]
    cand_piv = (
        all_daily.loc[all_daily["arm"].isin(v53_arms)]
        .pivot(index="date", columns="arm", values="daily_return")
        .iloc[1:]
    )
    rc_spa_rows = []
    for b_arm in ("CSI_ALL_SHARE", "GLOBAL_80_20_INDEX"):
        b_ret = (
            all_daily.loc[all_daily["arm"].eq(b_arm)]
            .set_index("date")["daily_return"]
            .reindex(cand_piv.index)
        )
        rc_full = white_reality_check_and_spa(cand_piv, b_ret, n_boot=5_000, seed=42)
        rc_oos = white_reality_check_and_spa(cand_piv.loc[split_ts:], b_ret.loc[split_ts:], n_boot=5_000, seed=42)
        rc_spa_rows.append({"period": "Full Sample (2013-2026)", "benchmark": b_arm, **rc_full})
        rc_spa_rows.append({"period": "Out-of-Sample (2020-2026)", "benchmark": b_arm, **rc_oos})

    return {
        "sharpe_difference_tests": pd.concat(sharpe_rows, ignore_index=True),
        "paired_monthly_return_tests": pd.concat(monthly_rows, ignore_index=True),
        "psr_and_deflated_sharpe": pd.DataFrame(psr_dsr_rows),
        "reality_check_and_spa": pd.DataFrame(rc_spa_rows),
    }


def plot_section7_figures(
    all_daily: pd.DataFrame,
    core_audit: pd.DataFrame,
    oos_results: dict[str, pd.DataFrame],
    attr_results: dict[str, pd.DataFrame],
    out_dir: Path,
) -> dict[str, Path]:
    """Generate publication-quality figures for Sections 7.1, 7.2, and 7.3."""
    set_publication_style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    # Figure 7.1: Cumulative Wealth (log scale), Drawdowns, and Dynamic Asset Allocation Weights
    fig, (ax_nav, ax_dd, ax_w) = plt.subplots(
        3, 1, figsize=(13.2, 9.5), sharex=True, layout="constrained", gridspec_kw={"height_ratios": [1.5, 1.0, 1.0]}
    )
    plot_arms = [
        (PRIMARY_ARM, "Proposed Strategy (Core-QP + 18% Vol)", PALETTE["primary"], "-", 2.1),
        (HRP_ARM, "HRP Satellites + 18% Vol (Sec. 5.2)", PALETTE["hrp"], "--", 1.4),
        ("V5", "100% V5 A-Share Sleeve (Uncapped)", PALETTE["v5"], "-.", 1.4),
        ("GLOBAL_80_20_INDEX", "Passive 80/20 Global Benchmark", PALETTE["bench_80_20"], "-", 1.35),
        ("DOMESTIC_60_40", "Domestic 60/40 (CSI 300 / MMF)", PALETTE["bench_60_40"], "--", 1.3),
        ("CSI_ALL_SHARE", "CSI All Share Index", PALETTE["csi_all"], ":", 1.3),
    ]
    for arm, lbl, col, ls, lw in plot_arms:
        sub = all_daily.loc[all_daily["arm"].eq(arm)].sort_values("date")
        if len(sub):
            ax_nav.plot(sub["date"], sub["nav"], label=lbl, color=col, ls=ls, lw=lw)
            ax_dd.plot(sub["date"], sub["drawdown"], label=lbl, color=col, ls=ls, lw=lw)

    ax_nav.set_yscale("log")
    ax_nav.axvline(pd.Timestamp("2020-01-01"), color="#C04A3A", ls=":", lw=1.2)
    ax_dd.axvline(pd.Timestamp("2020-01-01"), color="#C04A3A", ls=":", lw=1.2)
    ax_nav.set_ylabel("Cumulative CNY Wealth (Log Scale)")
    ax_nav.set_title("Section 7.1 · Cumulative Performance, Underwater Drawdowns, and Dynamic Sleeve Allocation")
    ax_nav.legend(loc="upper left", ncol=2, frameon=True)
    ax_dd.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_dd.set_ylabel("Drawdown")

    prim = all_daily.loc[all_daily["arm"].eq(PRIMARY_ARM)].sort_values("date")
    stack_cols = ["weight_V5", "weight_IVV", "weight_GLD", "weight_AQMIX", "weight_IEF", "weight_BIL", "weight_CNY_CASH"]
    stack_labels = ["V5 A-Shares", "IVV (US Eq)", "GLD (Gold)", "AQMIX (Mgd Fut)", "IEF (US 7-10Y)", "BIL (US T-Bill)", "CNY Cash"]
    stack_colors = ["#1B5E5A", "#25638A", "#D9822B", "#71558B", "#4F86C6", "#8FA8BF", "#E2E8F0"]
    ax_w.stackplot(
        prim["date"],
        [prim[c].to_numpy() for c in stack_cols],
        labels=stack_labels,
        colors=stack_colors,
        alpha=0.90,
    )
    ax_w.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_w.set_ylim(0, 1.0)
    ax_w.set_ylabel("Realized Weight")
    ax_w.set_xlabel("Shanghai Valuation Date")
    ax_w.legend(loc="upper right", ncol=4, frameon=True, fontsize=8)
    saved["fig_7_1_overall_performance"] = save_figure(fig, out_dir / "fig_7_1_overall_performance.png")
    plt.close(fig)

    # Figure 7.2: Out-of-Sample Holdout (2020-2026) Rebased Wealth + IS-vs-OOS Grid Scatter + Anchored Walk-Forward
    fig, (ax_oos, ax_wf, ax_grid) = plt.subplots(1, 3, figsize=(15.5, 4.9), layout="constrained")
    split_ts = pd.Timestamp("2020-01-01")
    oos_plot_source = pd.concat([all_daily, oos_results["dev_tuned_daily"]], ignore_index=True)
    for arm, lbl, col, ls in [
        (PRIMARY_ARM, "Canonical Core-QP Vol18", PALETTE["primary"], "-"),
        ("DEV_TUNED_FROZEN_OOS", "IS-Tuned Frozen Config", "#25638A", "--"),
        ("V5", "100% V5 Sleeve", PALETTE["v5"], "-."),
        ("GLOBAL_80_20_INDEX", "Passive 80/20 Global", PALETTE["bench_80_20"], "-"),
        ("CSI_ALL_SHARE", "CSI All Share", PALETTE["csi_all"], ":"),
    ]:
        sub = oos_plot_source.loc[oos_plot_source["arm"].eq(arm) & oos_plot_source["date"].ge(split_ts)].sort_values("date")
        if len(sub):
            ax_oos.plot(sub["date"], sub["nav"] / float(sub["nav"].iloc[0]), label=lbl, color=col, ls=ls, lw=1.75)
    ax_oos.set_title("A · Fixed-Split OOS Holdout (2020–2026)")
    ax_oos.set_ylabel("Rebased CNY Wealth (Jan 2020 = 1.0)")
    ax_oos.legend(loc="upper left", fontsize=8)

    wf_d = oos_results["walkforward_daily"].sort_values("date")
    wf_start = wf_d["date"].iloc[0]
    ax_wf.plot(wf_d["date"], wf_d["nav"], label="Anchored Walk-Forward OOS", color="#C04A3A", lw=1.9)
    for arm, lbl, col, ls in [
        (PRIMARY_ARM, "Canonical Core-QP Vol18", PALETTE["primary"], "--"),
        ("GLOBAL_80_20_INDEX", "Passive 80/20 Global", PALETTE["bench_80_20"], "-"),
        ("CSI_ALL_SHARE", "CSI All Share", PALETTE["csi_all"], ":"),
    ]:
        sub = all_daily.loc[all_daily["arm"].eq(arm) & all_daily["date"].ge(wf_start)].sort_values("date")
        if len(sub):
            ax_wf.plot(sub["date"], sub["nav"] / float(sub["nav"].iloc[0]), label=lbl, color=col, ls=ls, lw=1.55)
    ax_wf.set_title("B · Anchored Walk-Forward OOS (2017–2026)")
    ax_wf.set_ylabel("Rebased CNY Wealth (Dec 2016 = 1.0)")
    ax_wf.legend(loc="upper left", fontsize=8)

    grid = oos_results["oos_grid_results"]
    capped_g = grid.loc[grid["target_vol"].notna()]
    uncapped_g = grid.loc[grid["target_vol"].isna()]
    ax_grid.scatter(uncapped_g["is_sharpe"], uncapped_g["oos_sharpe"], color="#B1802B", alpha=0.55, s=26, label="Uncapped Grid Arms")
    ax_grid.scatter(capped_g["is_sharpe"], capped_g["oos_sharpe"], color="#25638A", alpha=0.55, s=26, label="Vol-Targeted Grid Arms")
    can = grid.loc[grid["is_canonical_v5_3"]].iloc[0]
    best_is = grid.iloc[0]
    ax_grid.scatter([can["is_sharpe"]], [can["oos_sharpe"]], color="#1B5E5A", marker="*", s=170, zorder=5, label="Canonical Core-QP Vol18")
    ax_grid.scatter([best_is["is_sharpe"]], [best_is["oos_sharpe"]], color="#C04A3A", marker="D", s=70, zorder=5, label="Top IS Config")
    ax_grid.set_xlabel("In-Sample Sharpe (2013–2019)")
    ax_grid.set_ylabel("Out-of-Sample Sharpe (2020–2026)")
    rho = oos_results["oos_generalization_diagnostics"]["grid_is_oos_sharpe_spearman"].iloc[0]
    ax_grid.set_title(f"C · Grid IS vs. OOS Sharpe (Spearman ρ = {rho:.2f})")
    ax_grid.legend(loc="lower right", fontsize=8)
    saved["fig_7_2_out_of_sample"] = save_figure(fig, out_dir / "fig_7_2_out_of_sample.png")
    plt.close(fig)

    # Figure 7.3: Return Attribution (Local USD vs Spot FX) & Euler Risk Contribution Comparison
    slv = attr_results["sleeve_and_fx_attribution"].query(
        f"arm == '{PRIMARY_ARM}' and period == 'Full Sample (2013-2026)'"
    ).copy()
    eul = attr_results["euler_risk_attribution"].loc[
        attr_results["euler_risk_attribution"]["arm"].isin([PRIMARY_ARM, "FIXED_BASKET"])
    ]

    fig, (ax_ret, ax_risk) = plt.subplots(1, 2, figsize=(13.4, 5.1), layout="constrained")
    x_pos = np.arange(len(slv))
    ax_ret.bar(x_pos, slv["local_return_contrib_ann"], label="Local Asset Return", color="#1B5E5A", width=0.62)
    ax_ret.bar(
        x_pos,
        slv["fx_return_contrib_ann"] + slv["interaction_contrib_ann"],
        bottom=slv["local_return_contrib_ann"],
        label="USD/CNY Spot FX + Interaction",
        color="#D9822B",
        width=0.62,
    )
    ax_ret.axhline(0.0, color="#334155", lw=0.8)
    ax_ret.set_xticks(x_pos, labels=slv["component"], rotation=30, ha="right")
    ax_ret.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax_ret.set_ylabel("Annualized Arithmetic Return Contribution")
    ax_ret.set_title("Section 7.3 · Return Attribution by Sleeve & Currency")
    ax_ret.legend(loc="upper right")

    e_prim = eul.loc[eul["arm"].eq(PRIMARY_ARM)].set_index("asset")
    e_fix = eul.loc[eul["arm"].eq("FIXED_BASKET")].set_index("asset").reindex(e_prim.index)
    xp = np.arange(len(e_prim))
    w_bar = 0.36
    ax_risk.bar(xp - w_bar / 2, e_fix["component_vol_contrib_ann"], width=w_bar, color="#647483", label="Static 80/20 Global Basket")
    ax_risk.bar(xp + w_bar / 2, e_prim["component_vol_contrib_ann"], width=w_bar, color="#1B5E5A", label="Proposed Core-QP + 18% Vol")
    ax_risk.set_xticks(xp, labels=e_prim.index, rotation=30, ha="right")
    ax_risk.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax_risk.set_ylabel("Euler Component Volatility Contribution (Ann.)")
    ax_risk.set_title("Section 7.3 · Euler Volatility Risk Attribution")
    ax_risk.legend(loc="upper right")
    saved["fig_7_3_risk_return_attribution"] = save_figure(fig, out_dir / "fig_7_3_risk_return_attribution.png")
    plt.close(fig)

    return saved


def save_section7_outputs(
    overall_summary: pd.DataFrame,
    annual_table: pd.DataFrame,
    oos_results: dict[str, pd.DataFrame],
    attr_results: dict[str, pd.DataFrame],
    sig_results: dict[str, pd.DataFrame],
    out_dir: Path,
) -> None:
    """Save all Section 6 & Section 7 CSVs and booktabs LaTeX tables."""
    out_dir = Path(out_dir)
    tex_dir = out_dir / "latex_tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    overall_summary.to_csv(out_dir / "section_7_1_overall_performance.csv", index=False)
    annual_table.to_csv(out_dir / "section_7_1_annual_performance.csv", index=False)

    for k, v in oos_results.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(out_dir / f"section_7_2_{k}.csv", index=False)
    for k, v in attr_results.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(out_dir / f"section_7_3_{k}.csv", index=False)
    for k, v in sig_results.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(out_dir / f"section_7_4_{k}.csv", index=False)

    cols_71 = [
        "label", "cagr", "annualized_volatility", "sharpe", "sharpe_excess_mmf",
        "sortino", "calmar", "max_drawdown", "daily_cvar_95", "annualized_one_way_turnover",
    ]
    save_table_and_latex(
        overall_summary[cols_71],
        out_dir / "paper_table_7_1_overall.csv",
        latex_path=tex_dir / "table_7_1_overall.tex",
        caption="Overall Strategy and Benchmark Performance (2013-03-01 to 2026-09-17)",
        label="tab:overall_performance",
    )

    cols_72 = ["period", "label", "cagr", "annualized_volatility", "sharpe", "calmar", "max_drawdown"]
    save_table_and_latex(
        oos_results["oos_fixed_split_summary"][cols_72],
        out_dir / "paper_table_7_2_oos_split.csv",
        latex_path=tex_dir / "table_7_2_oos_split.tex",
        caption="In-Sample Development (2013-2019) versus Out-of-Sample Holdout (2020-2026) Performance",
        label="tab:oos_performance",
    )

    cols_74 = [
        "period", "comparator_label", "sr_strategy", "sr_benchmark",
        "delta_sharpe", "hac_zstat", "hac_pval", "holm_hac_pval", "boot_ci95_low", "boot_ci95_high",
    ]
    save_table_and_latex(
        sig_results["sharpe_difference_tests"][cols_74],
        out_dir / "paper_table_7_4_sharpe_significance.csv",
        latex_path=tex_dir / "table_7_4_sharpe_significance.tex",
        caption="Ledoit-Wolf HAC and Block-Bootstrap Sharpe Ratio Significance Tests",
        label="tab:sharpe_significance",
    )
