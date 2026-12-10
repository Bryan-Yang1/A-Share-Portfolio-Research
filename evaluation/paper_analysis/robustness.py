"""Section 8: Robustness Analysis (8.1 Ablation, 8.2 Sensitivity, 8.3 Costs, 8.4 Stress, 8.5 Regimes)."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from data_preparation.global_inputs import ASSETS
from portfolio_execution.allocation_ledger import run_allocation_backtest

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
    compute_portfolio_metrics,
    newey_west_tstat,
    save_figure,
    save_table_and_latex,
    set_publication_style,
    summarize_arms,
)
from .empirical_results import build_custom_v53_targets, run_custom_v53_backtest


CRISIS_WINDOWS: dict[str, tuple[str, str]] = {
    "2013 SHIBOR Liquidity Squeeze": ("2013-05-29", "2013-06-25"),
    "2015 China A-Share Crash": ("2015-06-12", "2015-09-15"),
    "2016 Circuit-Breaker & RMB Shock": ("2015-12-22", "2016-01-28"),
    "2018 US-China Trade War Bear": ("2018-01-24", "2018-12-28"),
    "2020 COVID-19 Global Shock": ("2020-02-19", "2020-03-23"),
    "2022 Global Tightening & Lockdowns": ("2021-12-31", "2022-10-31"),
    "Early 2024 Quant Liquidity Quake": ("2024-01-02", "2024-02-07"),
    "Late 2024-2025 Tariff & Macro Pullback": ("2024-10-08", "2025-04-08"),
}


def _v5_levels_from_daily_returns(
    ctx: AllocationContext,
    trade_dates: pd.Series | pd.DatetimeIndex,
    net_returns: pd.Series | np.ndarray,
) -> pd.Series:
    """Convert a daily funded stock-sleeve net_return series (2012-03-01+) into valuation_levels['V5']."""
    cal_idx = ctx.inputs.valuation_levels.index
    idx = pd.DatetimeIndex(pd.to_datetime(trade_dates)).normalize()
    ret_s = pd.Series(np.asarray(net_returns, dtype=float), index=idx).sort_index()
    nav = (1.0 + ret_s).cumprod()
    origin_dt = cal_idx[0]
    full = pd.concat([pd.Series([1.0], index=[origin_dt]), nav])
    full = full[~full.index.duplicated(keep="last")].reindex(cal_idx)
    if full.isna().any():
        raise ValueError("Constructed V5 sleeve levels do not cover all Shanghai valuation dates.")
    return full.rename("V5")


def _standalone_sleeve_daily_frame(ctx: AllocationContext, arm_name: str, v5_levels: pd.Series) -> pd.DataFrame:
    """Wrap a standalone V5 equity-sleeve level series as a standard allocation daily DataFrame."""
    funded_start = pd.Timestamp(ctx.manifest["funded_mark"])
    lvls = v5_levels.loc[funded_start:]
    nav = lvls / float(lvls.iloc[0])
    r = nav.pct_change().fillna(0.0)
    dd = nav / nav.cummax() - 1.0
    return pd.DataFrame({
        "date": nav.index,
        "arm": arm_name,
        "nav": nav.to_numpy(),
        "daily_return": r.to_numpy(),
        "drawdown": dd.to_numpy(),
        "equity_weight": 1.0,
        "cash_weight": 0.0,
        "overlay_weight": 0.0,
        "is_initial": [True] + [False] * (len(nav) - 1),
        "rebalanced": False,
        "overlay_cost": 0.0,
        "v5_resize_cost": 0.0,
        "allocation_cost": 0.0,
        "one_way_turnover": 0.0,
        "overlay_trade_fraction": 0.0,
        "weight_V5": 1.0,
        "weight_CNY_CASH": 0.0,
        **{f"weight_{a}": 0.0 for a in ASSETS},
    })


def run_section8_1_ablation_study(
    ctx: AllocationContext,
    all_daily: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Section 8.1: Progressive Build-Up Ladder, Leave-One-Component-Out (LOCO), and Leave-One-Asset-Out."""
    archived_m2 = pd.read_csv(ctx.allocation_run_dir / "portfolio_daily.csv", parse_dates=["date"])
    archived_m3_targets = pd.read_csv(ctx.allocation_run_dir / "m3_targets.csv", parse_dates=["date"])
    mean_timed_v5_w = float(
        archived_m3_targets.loc[archived_m3_targets["arm"].eq(UNCAPPED_TIMED_ARM), "V5"].mean()
    )

    # Stock-model ablations (ORIGINAL_RF2, ORIGINAL_RF_RF, EXPANDED_RF2) both standalone and inside Core-QP Vol18
    stock_lvl_map: dict[str, pd.Series] = {}
    for s_arm in ("ORIGINAL_RF2", "ORIGINAL_RF_RF", "EXPANDED_RF2", "EXPANDED_RF_RF"):
        sub = ctx.v5_funded_daily.loc[ctx.v5_funded_daily["arm"].eq(s_arm)].sort_values("trade_date")
        stock_lvl_map[s_arm] = _v5_levels_from_daily_returns(ctx, sub["trade_date"], sub["net_return"])

    # 1. Progressive Build-Up Ladder (12 stages)
    ladder_specs = [
        ("CSI_ALL_SHARE", "Stage 0: Passive Market Benchmark (CSI All Share)", all_daily.loc[all_daily["arm"].eq("CSI_ALL_SHARE")]),
        ("STAGE1_ORIG_RF2", "Stage 1: Baseline 40-Factor Single RF (100% Equity)", _standalone_sleeve_daily_frame(ctx, "STAGE1_ORIG_RF2", stock_lvl_map["ORIGINAL_RF2"])),
        ("STAGE2_EXP_RF2", "Stage 2: +13 Expanded Accounting Factors (Single RF)", _standalone_sleeve_daily_frame(ctx, "STAGE2_EXP_RF2", stock_lvl_map["EXPANDED_RF2"])),
        ("V5", "Stage 3: +RF1 OOB Feature Screening (100% V5 Sleeve)", all_daily.loc[all_daily["arm"].eq("V5")]),
        ("CNY_CASH", "Stage 4: +20% Static CNY Cash Buffer (80/20 Domestic)", all_daily.loc[all_daily["arm"].eq("CNY_CASH")]),
        ("FIXED_BASKET", "Stage 5: +20% Static 5-Asset Global Diversification", all_daily.loc[all_daily["arm"].eq("FIXED_BASKET")]),
        ("TREND_INV_VOL", "Stage 6: +12M Foreign Trend Filter & Inv-Vol Sizing (M2)", archived_m2.loc[archived_m2["arm"].eq("TREND_INV_VOL")]),
        (UNCAPPED_TIMED_ARM, "Stage 7: +Dual-Horizon (3M/12M) V5 Equity Timing (M3)", all_daily.loc[all_daily["arm"].eq(UNCAPPED_TIMED_ARM)]),
        (INV_VOL_CAP_ARM, "Stage 8: +18% Dynamic Portfolio Volatility Target (M4)", all_daily.loc[all_daily["arm"].eq(INV_VOL_CAP_ARM)]),
        (HRP_ARM, "Stage 9a: +HRP Satellite Risk Allocation (Sec. 5.2)", all_daily.loc[all_daily["arm"].eq(HRP_ARM)]),
        (SAT_MIN_VAR_ARM, "Stage 9b: +Satellite-Only QP Min-Variance", all_daily.loc[all_daily["arm"].eq(SAT_MIN_VAR_ARM)]),
        (PRIMARY_ARM, "Stage 9c: +Whole-Portfolio Core-Satellite QP (Proposed, Sec. 5.3)", all_daily.loc[all_daily["arm"].eq(PRIMARY_ARM)]),
    ]
    ladder_daily = pd.concat([d.assign(arm=code) for code, _, d in ladder_specs], ignore_index=True)
    ladder_summary = summarize_arms(
        ladder_daily,
        arms=[c for c, _, _ in ladder_specs],
        v5_arm_for_worst_months="V5",
        benchmark_returns=ctx.benchmarks_daily["CSI_ALL_SHARE"],
        mmf_returns=ctx.mmf_daily_return,
    )
    label_lookup = {c: lbl for c, lbl, _ in ladder_specs}
    ladder_summary["stage_description"] = ladder_summary["arm"].map(label_lookup)
    for col in ("cagr", "annualized_volatility", "sharpe", "max_drawdown", "calmar"):
        ladder_summary[f"step_delta_{col}"] = ladder_summary[col].diff()

    # 2. Leave-One-Component-Out (LOCO) Ablations from Proposed M5_CORE_MIN_VAR_VOL18
    loco_custom_runs = {
        "LOCO_EQUAL_SATELLITES": (
            "Remove Risk-Based Satellite Sizing (Equal-Weight Trend + Vol18)",
            dict(optimizer="EQUAL", target_vol=0.18),
        ),
        "LOCO_NO_TREND_FILTER": (
            "Remove 12M Foreign Trend Filter (Always-Invested Core-QP + Vol18)",
            dict(use_trend_filter=False, optimizer="CORE_MIN_VAR", target_vol=0.18),
        ),
        "LOCO_NO_GLOBAL_SATELLITES": (
            "Remove Foreign Satellites Entirely (Timed V5 + CNY Cash + Vol18)",
            dict(optimizer="NONE", target_vol=0.18),
        ),
        "LOCO_NO_V5_TIMING_80": (
            "Remove V5 Equity Timing (Static 80% Pre-Cap V5 + Core-QP + Vol18)",
            dict(v5_timing=False, base_equity_weight=0.80, optimizer="CORE_MIN_VAR", target_vol=0.18),
        ),
        "LOCO_NO_V5_TIMING_MATCHED": (
            f"Remove V5 Equity Timing (Exposure-Matched {mean_timed_v5_w:.2%} V5 + Core-QP + Vol18)",
            dict(fixed_equity_weight_override=mean_timed_v5_w, optimizer="CORE_MIN_VAR", target_vol=0.18),
        ),
        "LOCO_NO_VOL_TARGET": (
            "Remove 18% Dynamic Volatility Target (Uncapped Timed V5 + Core-QP)",
            dict(optimizer="CORE_MIN_VAR", target_vol=None),
        ),
        "LOCO_NO_RF1_SCREENING": (
            "Remove RF1 Feature Screening (Expanded Single-RF2 Sleeve + Core-QP + Vol18)",
            dict(v5_levels_override=stock_lvl_map["EXPANDED_RF2"], optimizer="CORE_MIN_VAR", target_vol=0.18),
        ),
        "LOCO_NO_EXPANDED_FACTORS": (
            "Remove 13 Expanded Accounting Factors (Baseline 40 Screened RF + Core-QP + Vol18)",
            dict(v5_levels_override=stock_lvl_map["ORIGINAL_RF_RF"], optimizer="CORE_MIN_VAR", target_vol=0.18),
        ),
    }

    loco_frames = [
        all_daily.loc[all_daily["arm"].isin([PRIMARY_ARM, SAT_MIN_VAR_ARM, HRP_ARM, INV_VOL_CAP_ARM, "V5"])].copy()
    ]
    loco_labels = {
        PRIMARY_ARM: "Full Proposed Strategy (RF1->RF2 + Timing + Trend + Core-QP + Vol18)",
        SAT_MIN_VAR_ARM: "Remove Core-Satellite Cross-Covariance (Satellite-Only QP + Vol18)",
        HRP_ARM: "Replace QP with Hierarchical Risk Parity (HRP + Vol18)",
        INV_VOL_CAP_ARM: "Replace QP with Inverse-Volatility Sizing (M4 + Vol18)",
    }
    for arm_code, (desc, kwargs) in loco_custom_runs.items():
        d_c, _, _ = run_custom_v53_backtest(ctx, arm_name=arm_code, **kwargs)
        loco_frames.append(d_c)
        loco_labels[arm_code] = desc

    loco_order = [
        PRIMARY_ARM,
        SAT_MIN_VAR_ARM,
        HRP_ARM,
        INV_VOL_CAP_ARM,
        *loco_custom_runs.keys(),
    ]
    loco_daily = pd.concat(loco_frames, ignore_index=True)
    loco_summary = summarize_arms(
        loco_daily,
        arms=loco_order,
        v5_arm_for_worst_months="V5",
        benchmark_returns=ctx.benchmarks_daily["CSI_ALL_SHARE"],
        mmf_returns=ctx.mmf_daily_return,
    )
    loco_summary["ablation_description"] = loco_summary["arm"].map(loco_labels)
    base_row = loco_summary.loc[loco_summary["arm"].eq(PRIMARY_ARM)].iloc[0]
    for col in ("cagr", "annualized_volatility", "sharpe", "max_drawdown", "calmar"):
        loco_summary[f"delta_{col}_vs_full"] = loco_summary[col] - float(base_row[col])

    # 3. Leave-One-Foreign-Asset-Out on Full Proposed Architecture
    loa_frames = [all_daily.loc[all_daily["arm"].isin([PRIMARY_ARM, "V5"])].copy()]
    loa_meta = {PRIMARY_ARM: ("None (All 5 Foreign Assets)", "Full 5-Asset Global Universe")}
    for omit in ASSETS:
        kept = tuple(a for a in ASSETS if a != omit)
        code = f"OMIT_{omit}"
        d_o, _, _ = run_custom_v53_backtest(
            ctx, arm_name=code, active_assets=kept, optimizer="CORE_MIN_VAR", target_vol=0.18
        )
        loa_frames.append(d_o)
        loa_meta[code] = (omit, f"Omit {omit} (Retain {', '.join(kept)})")

    loa_order = [PRIMARY_ARM, *[f"OMIT_{a}" for a in ASSETS]]
    loa_summary = summarize_arms(
        pd.concat(loa_frames, ignore_index=True),
        arms=loa_order,
        v5_arm_for_worst_months="V5",
        benchmark_returns=ctx.benchmarks_daily["CSI_ALL_SHARE"],
    )
    loa_summary["omitted_asset"] = [loa_meta[a][0] for a in loa_summary["arm"]]
    loa_summary["description"] = [loa_meta[a][1] for a in loa_summary["arm"]]
    base_loa = loa_summary.iloc[0]
    for col in ("cagr", "sharpe", "max_drawdown"):
        loa_summary[f"delta_{col}_vs_full"] = loa_summary[col] - float(base_loa[col])

    return {
        "progressive_ablation_ladder": ladder_summary,
        "leave_one_component_out": loco_summary,
        "leave_one_asset_out": loa_summary,
        "loco_daily": loco_daily,
    }


def run_section8_2_overlay_parameter_sensitivity(
    ctx: AllocationContext,
) -> dict[str, pd.DataFrame]:
    """Section 8.2 Part A: 1D Multi-Parameter Sweeps and 2D Surface Grids for the Allocation & Risk Engine."""
    sweep_rows = []

    def _record(family: str, param_label: str, is_baseline: bool, **kwargs) -> None:
        code = f"{family}__{param_label}"
        d, _, _ = run_custom_v53_backtest(ctx, arm_name=code, **kwargs)
        m = compute_portfolio_metrics(
            d,
            arm_name=code,
            benchmark_returns=ctx.benchmarks_daily["CSI_ALL_SHARE"],
            mmf_returns=ctx.mmf_daily_return,
        )
        sweep_rows.append({
            "parameter_family": family,
            "parameter_value": param_label,
            "is_baseline": is_baseline,
            "cagr": m["cagr"],
            "annualized_volatility": m["annualized_volatility"],
            "sharpe": m["sharpe"],
            "sortino": m["sortino"],
            "calmar": m["calmar"],
            "max_drawdown": m["max_drawdown"],
            "daily_cvar_95": m["daily_cvar_95"],
            "annualized_one_way_turnover": m["annualized_one_way_turnover"],
            "mean_v5_weight": m["mean_v5_weight"],
            "mean_satellite_weight": m["mean_satellite_weight"],
            "mean_cash_weight": m["mean_cash_weight"],
        })

    # 1. Volatility Target Sweep
    for tv in (0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.25, None):
        lbl = f"{int(round(tv * 100))}%" if tv is not None else "Uncapped"
        _record("1_Target_Volatility", lbl, tv == 0.18, target_vol=tv)

    # 2. Covariance EWMA Center-of-Mass (sessions)
    for com in (20, 40, 60, 90, 120, 180):
        _record("2_EWMA_COM_Sessions", f"{com}d", com == 60, vol_com=float(com))

    # 3. Foreign Satellite Momentum Lookback (months)
    for lb in (3, 6, 9, 12, 15, 18):
        _record("3_Satellite_Trend_Lookback", f"{lb}M", lb == 12, sat_lookback_months=lb)

    # 4. V5 Equity Timing Lookbacks (short, long)
    for s_lb, l_lb in ((1, 6), (2, 9), (3, 9), (3, 12), (4, 12), (6, 12), (6, 18)):
        _record(
            "4_V5_Timing_Lookbacks",
            f"{s_lb}M/{l_lb}M",
            (s_lb, l_lb) == (3, 12),
            v5_short_lookback=s_lb,
            v5_long_lookback=l_lb,
        )

    # 5. V5 Equity Timing State Allocation Schedule
    for w_tuple in ((0.00, 0.50, 0.80), (0.20, 0.50, 0.80), (0.30, 0.55, 0.80), (0.40, 0.60, 0.80)):
        lbl = f"{int(w_tuple[0]*100)}/{int(w_tuple[1]*100)}/{int(w_tuple[2]*100)}%"
        _record("5_V5_Timing_Weights", lbl, w_tuple == (0.20, 0.50, 0.80), v5_state_weights=w_tuple)

    # 6. Base Core/Satellite Budget Split
    for eq_w in (0.70, 0.75, 0.80, 0.85, 0.90):
        sat_w = 1.0 - eq_w
        # Scale top V5 timing weight to eq_w while keeping lower states proportional
        state_w = (0.20, 0.50, eq_w)
        lbl = f"{int(round(eq_w*100))}/{int(round(sat_w*100))}%"
        _record(
            "6_Core_Satellite_Split",
            lbl,
            abs(eq_w - 0.80) < 1e-9,
            base_equity_weight=eq_w,
            v5_state_weights=state_w,
        )

    # 7. Per-Asset Satellite Cap Fraction
    for cap_f in (0.25, 0.35, 0.50, 0.75, 1.00):
        lbl = f"{int(round(cap_f * 20))}% NAV ({int(round(cap_f * 100))}% Sat)"
        _record("7_Per_Asset_Cap", lbl, abs(cap_f - 0.50) < 1e-9, cap_fraction=cap_f)

    # 8. Rebalancing Cadence
    for freq, lbl in ((1, "Monthly (1M)"), (2, "Bi-Monthly (2M)"), (3, "Quarterly (3M)")):
        _record("8_Rebalance_Frequency", lbl, freq == 1, rebalance_every_n_months=freq)

    # 9. Structural Implementation Variations (USD Signal, MMF Cash Yield, Repaired 2015 Refit Policy)
    _record("9_Implementation_Assumptions", "CNY Signal + 0% Cash (Baseline)", True)
    _record("9_Implementation_Assumptions", "USD Momentum Signal", False, signal_currency="USD")
    _record("9_Implementation_Assumptions", "ChinaAMC 003003 MMF Cash Yield", False, use_mmf_cash_valuation=True)

    refit_csv = ctx.root / "outputs" / "v5_further_evaluation" / "refit" / "stock_daily.csv"
    if refit_csv.is_file():
        r_df = pd.read_csv(refit_csv, parse_dates=["trade_date"])
        rep_sub = r_df.loc[r_df["policy"].eq("replacement")].sort_values("trade_date")
        if len(rep_sub):
            rep_v5 = _v5_levels_from_daily_returns(ctx, rep_sub["trade_date"], rep_sub["net_return"])
            _record(
                "9_Implementation_Assumptions",
                "Prior-Valid Cohort Replacement Refit Policy",
                False,
                v5_levels_override=rep_v5,
            )

    # 2D Surface 1: Volatility Target x EWMA COM
    surf1_rows = []
    for tv in (0.14, 0.16, 0.18, 0.20, 0.22, None):
        tv_lbl = f"{int(round(tv * 100))}%" if tv is not None else "Uncapped"
        for com in (20, 40, 60, 90, 120):
            d, _, _ = run_custom_v53_backtest(ctx, arm_name="SURF1", target_vol=tv, vol_com=float(com))
            m = compute_portfolio_metrics(d, arm_name="SURF1")
            surf1_rows.append({
                "target_vol_label": tv_lbl,
                "ewma_com_sessions": com,
                "cagr": m["cagr"],
                "annualized_volatility": m["annualized_volatility"],
                "sharpe": m["sharpe"],
                "calmar": m["calmar"],
                "max_drawdown": m["max_drawdown"],
            })

    # 2D Surface 2: Satellite Momentum Lookback x Per-Asset Cap Fraction
    surf2_rows = []
    for lb in (3, 6, 9, 12, 18):
        for cap_f in (0.25, 0.35, 0.50, 0.75, 1.00):
            d, _, _ = run_custom_v53_backtest(
                ctx, arm_name="SURF2", sat_lookback_months=lb, cap_fraction=cap_f
            )
            m = compute_portfolio_metrics(d, arm_name="SURF2")
            surf2_rows.append({
                "sat_lookback_months": lb,
                "per_asset_cap_pct_nav": round(cap_f * 20.0, 1),
                "cagr": m["cagr"],
                "annualized_volatility": m["annualized_volatility"],
                "sharpe": m["sharpe"],
                "calmar": m["calmar"],
                "max_drawdown": m["max_drawdown"],
            })

    return {
        "overlay_1d_parameter_sweeps": pd.DataFrame(sweep_rows),
        "surface_vol_target_x_ewma_com": pd.DataFrame(surf1_rows),
        "surface_lookback_x_asset_cap": pd.DataFrame(surf2_rows),
    }


def _run_or_load_cached_v5_stock_replay(
    ctx: AllocationContext,
    variant_id: str,
    cache_root: Path,
    *,
    target_holdings: int = 120,
    industry_weight_cap: float = 0.15,
    commission_bps: float = 3.0,
    slippage_bps: float = 10.0,
    sell_tax_bps: float = 0.0,
    shared_state: dict | None = None,
    force_recompute: bool = False,
) -> pd.DataFrame:
    """Run (or load from disk checkpoint) the exact V5 funded stock execution engine for one variant."""
    variant_dir = Path(cache_root) / variant_id
    cached_csv = variant_dir / "funded_daily_compact.csv"
    if cached_csv.is_file() and not force_recompute:
        return pd.read_csv(cached_csv, parse_dates=["trade_date"])

    # Baseline (120, 0.15, 3.0, 10.0, 0.0) is already archived in outputs/v5/STOCK_RUN!
    is_exact_archived = (
        target_holdings == 120
        and abs(industry_weight_cap - 0.15) < 1e-12
        and abs(commission_bps - 3.0) < 1e-12
        and abs(slippage_bps - 10.0) < 1e-12
        and abs(sell_tax_bps - 0.0) < 1e-12
    )
    if is_exact_archived:
        ref_csv = ctx.root / "outputs" / "v5_further_evaluation" / "refit" / "stock_daily.csv"
        if ref_csv.is_file():
            df = pd.read_csv(ref_csv, parse_dates=["trade_date"])
            df = df.loc[df["policy"].eq("archived"), [
                "trade_date", "nav", "net_return", "gross_addback_return",
                "costs_cash", "cash_weight", "turnover_one_way",
            ]].sort_values("trade_date").reset_index(drop=True)
            variant_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(cached_csv, index=False)
            return df

    # Otherwise invoke the exact rf_rf_v5.portfolio engine (requires pyarrow/polars in kernel)
    from portfolio_execution.equity_simulator.core.panels import MonthlyPanel
    from data_preparation.stock_inputs import load_inputs as load_v5_market_inputs
    from portfolio_execution.stock_book import build_targets, run_portfolios
    from release_workspace import read_archived_json, stock_configuration

    if shared_state is None:
        shared_state = {}
    if "market" not in shared_state:
        base_cfg, market_cfg = stock_configuration(ctx.root, ctx.stock_run_dir)
        shared_dir = Path(cache_root) / "_shared_market"
        shared_dir.mkdir(parents=True, exist_ok=True)
        market, _ = load_v5_market_inputs(base_cfg, market_cfg, shared_dir)
        pred_manifest = read_archived_json(
            ctx.root, ctx.stock_run_dir / "models" / "predictions" / "EXPANDED_RF_RF" / "manifest.json"
        )
        shared_state["base_cfg"] = base_cfg
        shared_state["market"] = market
        shared_state["scores"] = {"EXPANDED_RF_RF": MonthlyPanel.from_manifest(pred_manifest)}

    cfg = deepcopy(shared_state["base_cfg"])
    cfg["paths"]["cache"] = str(variant_dir / "execution_cache")
    cfg["v5"]["target_holdings"] = int(target_holdings)
    cfg["v5"]["industry_weight_cap"] = float(industry_weight_cap)
    cfg["costs"]["commission_bps_per_side_assumption"] = float(commission_bps)
    cfg["costs"]["slippage_bps_per_side_assumption"] = float(slippage_bps)
    cfg["costs"]["sell_tax_bps_assumption"] = float(sell_tax_bps)

    variant_dir.mkdir(parents=True, exist_ok=True)
    books = build_targets(shared_state["scores"], shared_state["market"], cfg, variant_dir)
    funded = run_portfolios(books, shared_state["market"], cfg, variant_dir)
    daily = funded["EXPANDED_RF_RF"]["daily"]
    compact = daily[[
        "trade_date", "nav", "net_return", "gross_addback_return",
        "costs_cash", "cash_weight", "turnover_one_way",
    ]].sort_values("trade_date").reset_index(drop=True)
    compact.to_csv(cached_csv, index=False)
    return compact


def run_exact_stock_parameter_sweeps(
    ctx: AllocationContext,
    cache_root: Path,
    *,
    execute_unarchived_replays: bool = True,
    force_recompute: bool = False,
) -> pd.DataFrame:
    """Section 8.2 Part B: Exact V5 Funded Stock-Ledger Sensitivity (Top-N, Industry Cap, Liquidity Screen)
    propagated through both the standalone stock sleeve and the Proposed M5_CORE_MIN_VAR_VOL18 architecture.
    """
    cache_root = Path(cache_root)
    shared_state: dict = {}
    rows = []

    specs = [
        # Top-N Holdings Sweep (15% Industry Cap)
        ("Stock_Count_Top_N", "N = 60 Stocks", "top_n_060", False, 60, 0.15),
        ("Stock_Count_Top_N", "N = 90 Stocks", "top_n_090", False, 90, 0.15),
        ("Stock_Count_Top_N", "N = 120 Stocks (Baseline)", "top_n_120_base", True, 120, 0.15),
        ("Stock_Count_Top_N", "N = 150 Stocks", "top_n_150", False, 150, 0.15),
        ("Stock_Count_Top_N", "N = 200 Stocks", "top_n_200", False, 200, 0.15),
        # Industry Weight Cap Sweep (N = 120 Stocks)
        ("Industry_Weight_Cap", "10% Cap (Max 12/Ind)", "ind_cap_10", False, 120, 0.10),
        ("Industry_Weight_Cap", "15% Cap (Max 18/Ind, Baseline)", "top_n_120_base", True, 120, 0.15),
        ("Industry_Weight_Cap", "20% Cap (Max 24/Ind)", "ind_cap_20", False, 120, 0.20),
        ("Industry_Weight_Cap", "25% Cap (Max 30/Ind)", "ind_cap_25", False, 120, 0.25),
        ("Industry_Weight_Cap", "100% Uncapped Industry", "ind_cap_100", False, 120, 1.00),
    ]

    for family, label, vid, is_base, n_hold, ind_cap in specs:
        cached_csv = cache_root / vid / "funded_daily_compact.csv"
        if not execute_unarchived_replays and not is_base and not cached_csv.is_file():
            continue
        sd = _run_or_load_cached_v5_stock_replay(
            ctx,
            vid,
            cache_root,
            target_holdings=n_hold,
            industry_weight_cap=ind_cap,
            shared_state=shared_state,
            force_recompute=force_recompute,
        )
        r_s = sd["net_return"]
        w_s = (1.0 + r_s).cumprod()
        s_cagr = float(w_s.iloc[-1] ** (ANNUAL_SESSIONS / len(r_s)) - 1.0)
        s_vol = float(r_s.std(ddof=1) * np.sqrt(ANNUAL_SESSIONS))
        s_sr = float(r_s.mean() * ANNUAL_SESSIONS / s_vol) if s_vol > 0 else np.nan
        s_mdd = float((w_s / np.maximum(1.0, w_s.cummax()) - 1.0).min())
        s_turn = float(sd["turnover_one_way"].mean() * ANNUAL_SESSIONS)

        v5_lvl = _v5_levels_from_daily_returns(ctx, sd["trade_date"], sd["net_return"])
        tot_d, _, _ = run_custom_v53_backtest(
            ctx, arm_name=vid, v5_levels_override=v5_lvl, optimizer="CORE_MIN_VAR", target_vol=0.18
        )
        tot_m = compute_portfolio_metrics(tot_d, arm_name=vid)

        rows.append({
            "parameter_family": family,
            "parameter_value": label,
            "is_baseline": is_base,
            "target_holdings": n_hold,
            "industry_cap": ind_cap,
            "stock_sleeve_cagr": s_cagr,
            "stock_sleeve_vol": s_vol,
            "stock_sleeve_sharpe": s_sr,
            "stock_sleeve_max_dd": s_mdd,
            "stock_sleeve_turnover": s_turn,
            "total_portfolio_cagr": tot_m["cagr"],
            "total_portfolio_vol": tot_m["annualized_volatility"],
            "total_portfolio_sharpe": tot_m["sharpe"],
            "total_portfolio_calmar": tot_m["calmar"],
            "total_portfolio_max_dd": tot_m["max_drawdown"],
        })

    # Also append archived Liquid-50% Universe sensitivity if daily parquet is available
    liq_parq = (
        ctx.root
        / "outputs"
        / "v5_further_evaluation"
        / "liquid_selection"
        / "replays"
        / "LIQUID_EXPANDED_RF_RF"
        / "portfolios"
        / "LIQUID_EXPANDED_RF_RF"
        / "daily.parquet"
    )
    if liq_parq.is_file():
        try:
            ld = pd.read_parquet(liq_parq).sort_values("trade_date")
            r_l = ld["net_return"]
            w_l = (1.0 + r_l).cumprod()
            l_lvl = _v5_levels_from_daily_returns(ctx, ld["trade_date"], ld["net_return"])
            tot_l, _, _ = run_custom_v53_backtest(
                ctx, arm_name="LIQUID_HALF", v5_levels_override=l_lvl, optimizer="CORE_MIN_VAR", target_vol=0.18
            )
            m_l = compute_portfolio_metrics(tot_l, arm_name="LIQUID_HALF")
            rows.append({
                "parameter_family": "Universe_Liquidity_Floor",
                "parameter_value": "Top-50% Liquid A-Share Half",
                "is_baseline": False,
                "target_holdings": 120,
                "industry_cap": 0.15,
                "stock_sleeve_cagr": float(w_l.iloc[-1] ** (ANNUAL_SESSIONS / len(r_l)) - 1.0),
                "stock_sleeve_vol": float(r_l.std(ddof=1) * np.sqrt(ANNUAL_SESSIONS)),
                "stock_sleeve_sharpe": float(r_l.mean() * ANNUAL_SESSIONS / (r_l.std(ddof=1) * np.sqrt(ANNUAL_SESSIONS))),
                "stock_sleeve_max_dd": float((w_l / np.maximum(1.0, w_l.cummax()) - 1.0).min()),
                "stock_sleeve_turnover": float(ld["turnover_one_way"].mean() * ANNUAL_SESSIONS),
                "total_portfolio_cagr": m_l["cagr"],
                "total_portfolio_vol": m_l["annualized_volatility"],
                "total_portfolio_sharpe": m_l["sharpe"],
                "total_portfolio_calmar": m_l["calmar"],
                "total_portfolio_max_dd": m_l["max_drawdown"],
            })
        except Exception:
            pass

    return pd.DataFrame(rows)


def run_section8_3_transaction_cost_sensitivity(
    ctx: AllocationContext,
    all_daily: pd.DataFrame,
    cache_root: Path,
    *,
    execute_exact_stock_cost_replays: bool = True,
    force_recompute: bool = False,
) -> dict[str, pd.DataFrame]:
    """Section 8.3: Overlay Fee Grid, Exact Break-Even Solvers, and A-Share Execution Cost Multipliers."""
    # 1. Pre-build canonical targets once; replay across 2D fee grid (Foreign Overlay Fee x V5 Resize Fee)
    targets_core, _ = build_custom_v53_targets(
        ctx, arm_name=PRIMARY_ARM, optimizer="CORE_MIN_VAR", target_vol=0.18
    )
    levels = ctx.inputs.valuation_levels.loc[targets_core["date"].min():].copy()

    overlay_grid = []
    for ov_bps in (0.0, 5.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0):
        for rs_bps in (0.0, 5.0, 10.0, 20.0, 30.0, 50.0):
            d, _ = run_allocation_backtest(
                levels, targets_core, overlay_cost_bps=ov_bps, v5_resize_cost_bps=rs_bps
            )
            m = compute_portfolio_metrics(d, arm_name=PRIMARY_ARM)
            overlay_grid.append({
                "foreign_overlay_cost_bps": ov_bps,
                "v5_resize_cost_bps": rs_bps,
                "is_baseline": (ov_bps == 10.0 and rs_bps == 0.0),
                "cagr": m["cagr"],
                "annualized_volatility": m["annualized_volatility"],
                "sharpe": m["sharpe"],
                "calmar": m["calmar"],
                "max_drawdown": m["max_drawdown"],
                "total_fee_in_initial_nav_units": m["allocation_cost_nav_units"],
            })
    overlay_cost_grid_df = pd.DataFrame(overlay_grid)

    # 2. Exact Break-Even Allocation Cost Solvers (brentq)
    bench_metrics = summarize_arms(
        all_daily, arms=["CSI_ALL_SHARE", "GLOBAL_80_20_INDEX", "DOMESTIC_60_40", "CNY_CASH"]
    ).set_index("arm")
    no_sat_d, _, _ = run_custom_v53_backtest(ctx, arm_name="NO_SAT_VOL18", optimizer="NONE", target_vol=0.18)
    no_sat_cagr = compute_portfolio_metrics(no_sat_d)["cagr"]

    def _cagr_at_fees(ov_fee: float, rs_fee: float) -> float:
        d, _ = run_allocation_backtest(levels, targets_core, overlay_cost_bps=ov_fee, v5_resize_cost_bps=rs_fee)
        return compute_portfolio_metrics(d)["cagr"]

    def _sharpe_at_uniform_fee(fee: float) -> float:
        d, _ = run_allocation_backtest(levels, targets_core, overlay_cost_bps=fee, v5_resize_cost_bps=fee)
        return compute_portfolio_metrics(d)["sharpe"]

    breakeven_rows = []
    for desc, fn, target_val, upper in [
        (
            "Foreign Overlay Fee (bps) where Satellites Break Even vs Timed Cash-Only Vol18 (CAGR)",
            lambda f: _cagr_at_fees(f, 0.0) - no_sat_cagr,
            no_sat_cagr,
            2500.0,
        ),
        (
            "Uniform Overlay + V5 Resize Fee (bps) to Match Passive 80/20 Global Benchmark CAGR",
            lambda f: _cagr_at_fees(f, f) - float(bench_metrics.loc["GLOBAL_80_20_INDEX", "cagr"]),
            float(bench_metrics.loc["GLOBAL_80_20_INDEX", "cagr"]),
            4500.0,
        ),
        (
            "Uniform Overlay + V5 Resize Fee (bps) to Match Passive 80/20 Global Benchmark Sharpe",
            lambda f: _sharpe_at_uniform_fee(f) - float(bench_metrics.loc["GLOBAL_80_20_INDEX", "sharpe"]),
            float(bench_metrics.loc["GLOBAL_80_20_INDEX", "sharpe"]),
            4500.0,
        ),
        (
            "Uniform Overlay + V5 Resize Fee (bps) to Match CSI All Share Index CAGR",
            lambda f: _cagr_at_fees(f, f) - float(bench_metrics.loc["CSI_ALL_SHARE", "cagr"]),
            float(bench_metrics.loc["CSI_ALL_SHARE", "cagr"]),
            4500.0,
        ),
    ]:
        f_low, f_high = fn(0.0), fn(upper)
        be_bps = float(brentq(fn, 0.0, upper, xtol=1e-4)) if f_low * f_high <= 0 else np.nan
        breakeven_rows.append({
            "break_even_test": desc,
            "benchmark_hurdle_value": target_val,
            "break_even_fee_bps_per_side": be_bps,
            "multiple_of_baseline_10bp": be_bps / 10.0 if np.isfinite(be_bps) else np.nan,
        })

    # 3. A-Share Stock Execution Cost Multipliers: Instantaneous Analytical Scaling + Exact Funded Engine Replay
    v5_base = ctx.v5_funded_daily.loc[ctx.v5_funded_daily["arm"].eq("EXPANDED_RF_RF")].sort_values("trade_date")
    daily_cost_drag = (v5_base["gross_addback_return"] - v5_base["net_return"]).to_numpy(dtype=float)
    gross_ret = v5_base["gross_addback_return"].to_numpy(dtype=float)

    cost_mult_specs = [
        ("0.0x (Zero A-Share Friction, 0 bp)", "cost_00x", 0.0, 0.0, 0.0, 0.0),
        ("0.5x (Low Institutional Cost, 6.5 bp/side)", "cost_05x", 0.5, 1.5, 5.0, 0.0),
        ("1.0x (Baseline: 3 bp Comm + 10 bp Slip = 13 bp/side)", "top_n_120_base", 1.0, 3.0, 10.0, 0.0),
        ("1.0x + 5 bp Sell Stamp Duty (15.5 bp avg/side)", "cost_10x_tax5", 15.5 / 13.0, 3.0, 10.0, 5.0),
        ("1.5x (19.5 bp/side)", "cost_15x", 1.5, 4.5, 15.0, 0.0),
        ("2.0x (26.0 bp/side)", "cost_20x", 2.0, 6.0, 20.0, 0.0),
        ("3.0x (39.0 bp/side)", "cost_30x", 3.0, 9.0, 30.0, 0.0),
        ("4.0x (High Impact Stress, 52.0 bp/side)", "cost_40x", 4.0, 12.0, 40.0, 0.0),
    ]

    shared_state: dict = {}
    stock_cost_rows = []
    for label, vid, mult_approx, comm_bp, slip_bp, tax_bp in cost_mult_specs:
        # Fast analytical counterfactual on same executed holdings (always computed)
        r_ana = np.maximum(-0.99, gross_ret - mult_approx * daily_cost_drag)
        v5_ana = _v5_levels_from_daily_returns(ctx, v5_base["trade_date"], r_ana)
        d_ana, _, _ = run_custom_v53_backtest(
            ctx, arm_name=f"ANA_{vid}", v5_levels_override=v5_ana, optimizer="CORE_MIN_VAR", target_vol=0.18
        )
        m_ana = compute_portfolio_metrics(d_ana)
        w_s_ana = np.cumprod(1.0 + r_ana)
        s_cagr_ana = float(w_s_ana[-1] ** (ANNUAL_SESSIONS / len(r_ana)) - 1.0)

        # Exact funded stock-engine replay if requested or cached
        cached_csv = Path(cache_root) / vid / "funded_daily_compact.csv"
        is_base = (vid == "top_n_120_base")
        s_cagr_exact = tot_cagr_exact = tot_sr_exact = tot_mdd_exact = np.nan
        if is_base or cached_csv.is_file() or execute_exact_stock_cost_replays:
            sd_ex = _run_or_load_cached_v5_stock_replay(
                ctx,
                vid,
                cache_root,
                commission_bps=comm_bp,
                slippage_bps=slip_bp,
                sell_tax_bps=tax_bp,
                shared_state=shared_state,
                force_recompute=force_recompute,
            )
            r_ex = sd_ex["net_return"]
            w_ex = (1.0 + r_ex).cumprod()
            s_cagr_exact = float(w_ex.iloc[-1] ** (ANNUAL_SESSIONS / len(r_ex)) - 1.0)
            v5_ex = _v5_levels_from_daily_returns(ctx, sd_ex["trade_date"], r_ex)
            d_ex, _, _ = run_custom_v53_backtest(
                ctx, arm_name=f"EX_{vid}", v5_levels_override=v5_ex, optimizer="CORE_MIN_VAR", target_vol=0.18
            )
            m_ex = compute_portfolio_metrics(d_ex)
            tot_cagr_exact = m_ex["cagr"]
            tot_sr_exact = m_ex["sharpe"]
            tot_mdd_exact = m_ex["max_drawdown"]

        stock_cost_rows.append({
            "scenario": label,
            "commission_bps": comm_bp,
            "slippage_bps": slip_bp,
            "sell_stamp_tax_bps": tax_bp,
            "effective_one_way_bps": comm_bp + slip_bp + 0.5 * tax_bp,
            "analytical_stock_cagr": s_cagr_ana,
            "analytical_total_cagr": m_ana["cagr"],
            "analytical_total_sharpe": m_ana["sharpe"],
            "analytical_total_max_dd": m_ana["max_drawdown"],
            "exact_ledger_stock_cagr": s_cagr_exact,
            "exact_ledger_total_cagr": tot_cagr_exact,
            "exact_ledger_total_sharpe": tot_sr_exact,
            "exact_ledger_total_max_dd": tot_mdd_exact,
        })

    # Analytical break-even A-share one-way cost multiplier where Total Portfolio CAGR = CSI All Share CAGR
    csi_cagr = float(bench_metrics.loc["CSI_ALL_SHARE", "cagr"])

    def _stock_mult_gap(mult: float) -> float:
        ra = np.maximum(-0.99, gross_ret - mult * daily_cost_drag)
        va = _v5_levels_from_daily_returns(ctx, v5_base["trade_date"], ra)
        da, _, _ = run_custom_v53_backtest(
            ctx, arm_name="BE_STK", v5_levels_override=va, optimizer="CORE_MIN_VAR", target_vol=0.18
        )
        return compute_portfolio_metrics(da)["cagr"] - csi_cagr

    if _stock_mult_gap(0.0) * _stock_mult_gap(15.0) <= 0:
        be_mult = float(brentq(_stock_mult_gap, 0.0, 15.0, xtol=1e-3))
        breakeven_rows.append({
            "break_even_test": "A-Share Stock Per-Side Cost (bps) where Proposed Total Portfolio CAGR = CSI All Share",
            "benchmark_hurdle_value": csi_cagr,
            "break_even_fee_bps_per_side": be_mult * 13.0,
            "multiple_of_baseline_10bp": be_mult,  # multiple of 13bp stock baseline
        })

    return {
        "overlay_cost_2d_grid": overlay_cost_grid_df,
        "break_even_cost_thresholds": pd.DataFrame(breakeven_rows),
        "stock_execution_cost_sweep": pd.DataFrame(stock_cost_rows),
    }


def run_section8_4_stress_testing(
    ctx: AllocationContext,
    all_daily: pd.DataFrame,
    core_audit: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Section 8.4: Historical Crisis Performance, Recovery Analysis, Sleeve Crisis Attribution, and Top Drawdowns."""
    stress_arms = [
        PRIMARY_ARM,
        HRP_ARM,
        INV_VOL_CAP_ARM,
        UNCAPPED_TIMED_ARM,
        "V5",
        "FIXED_BASKET",
        "GLOBAL_80_20_INDEX",
        "DOMESTIC_60_40",
        "CSI_ALL_SHARE",
        "CSI_300",
    ]
    by_arm = {
        arm: all_daily.loc[all_daily["arm"].eq(arm)].sort_values("date").set_index("date")
        for arm in stress_arms
        if arm in set(all_daily["arm"])
    }
    dates = by_arm[PRIMARY_ARM].index

    val_ret = ctx.inputs.valuation_levels.pct_change(fill_method=None).fillna(0.0)
    usd_ret = ctx.marks_usd.pct_change(fill_method=None).fillna(0.0)
    fx_ret = ctx.fx_levels.pct_change(fill_method=None).fillna(0.0)

    crisis_rows = []
    crisis_attr_rows = []

    for window_name, (req_s, req_e) in CRISIS_WINDOWS.items():
        s_ts, e_ts = pd.Timestamp(req_s).normalize(), pd.Timestamp(req_e).normalize()
        left, right = dates.searchsorted([s_ts, e_ts], side="right") - 1
        if left < 0 or right <= left:
            continue
        start_mark, end_mark = dates[left], dates[right]

        # Reference benchmark return for active comparison
        csi_nav = by_arm["CSI_ALL_SHARE"]["nav"].iloc[left:right + 1]
        csi_ret = float(csi_nav.iloc[-1] / csi_nav.iloc[0] - 1.0)
        v5_nav = by_arm["V5"]["nav"].iloc[left:right + 1]
        v5_ret = float(v5_nav.iloc[-1] / v5_nav.iloc[0] - 1.0)

        for arm, grp in by_arm.items():
            nav_w = grp["nav"].iloc[left:right + 1]
            ret_w = float(nav_w.iloc[-1] / nav_w.iloc[0] - 1.0)
            mdd_w = float((nav_w / nav_w.cummax() - 1.0).min())
            r_w = grp["daily_return"].iloc[left + 1:right + 1]
            vol_w = float(r_w.std(ddof=1) * np.sqrt(ANNUAL_SESSIONS)) if len(r_w) > 2 else np.nan

            # Recovery sessions after window trough to reclaim pre-window start_mark NAV
            trough_pos = left + int(np.argmin(nav_w.to_numpy()))
            pre_level = float(nav_w.iloc[0])
            post_trough = grp["nav"].iloc[trough_pos:]
            rec_hits = np.flatnonzero(post_trough.to_numpy() >= pre_level - 1e-12)
            rec_sessions = int(rec_hits[0]) if len(rec_hits) else -1  # -1 indicates unrecovered by sample end

            crisis_rows.append({
                "crisis_episode": window_name,
                "start_mark": str(start_mark.date()),
                "end_mark": str(end_mark.date()),
                "sessions": int(right - left),
                "arm": arm,
                "label": STRATEGY_LABELS.get(arm, arm),
                "cumulative_return": ret_w,
                "window_max_drawdown": mdd_w,
                "annualized_volatility": vol_w,
                "trough_to_precrisis_recovery_sessions": rec_sessions,
                "excess_vs_csi_all_share": ret_w - csi_ret,
                "excess_vs_v5_sleeve": ret_w - v5_ret,
            })

        # Sleeve & defense mechanism attribution for Proposed Strategy during this crisis
        p_grp = by_arm[PRIMARY_ARM]
        p_slice = p_grp.iloc[left:right + 1]
        ret_dates = p_slice.index[1:]
        start_nav = float(p_slice["nav"].iloc[0])
        prior_nav = p_grp["nav"].shift(1).loc[ret_dates]
        w_cols = [f"weight_{s}" for s in ["V5", "CNY_CASH", *ASSETS]]
        beg_h = p_grp[w_cols].rename(columns=lambda c: c[7:]).shift(1).loc[ret_dates].mul(prior_nav, axis=0)

        v5_contrib = float((beg_h["V5"] * val_ret.loc[ret_dates, "V5"]).sum() / start_nav)
        sat_local = {a: float((beg_h[a] * usd_ret.loc[ret_dates, a]).sum() / start_nav) for a in ASSETS}
        fx_total = float(
            sum(
                (beg_h[a] * fx_ret.loc[ret_dates] + beg_h[a] * usd_ret.loc[ret_dates, a] * fx_ret.loc[ret_dates]).sum()
                for a in ASSETS
            ) / start_nav
        )
        fee_c = float(-p_grp.loc[ret_dates, "allocation_cost"].sum() / start_nav)

        aud_sub = core_audit.loc[
            pd.to_datetime(core_audit["execution_date"]).between(
                start_mark - pd.Timedelta(days=35), end_mark
            )
        ]
        mean_vol_scale = float(aud_sub["volatility_scale"].mean()) if len(aud_sub) else 1.0

        crisis_attr_rows.append({
            "crisis_episode": window_name,
            "start_mark": str(start_mark.date()),
            "end_mark": str(end_mark.date()),
            "proposed_return": float(p_slice["nav"].iloc[-1] / start_nav - 1.0),
            "csi_all_share_return": csi_ret,
            "mean_v5_weight": float(p_grp.loc[ret_dates, "weight_V5"].mean()),
            "mean_satellite_weight": float(p_grp.loc[ret_dates, "overlay_weight"].mean()),
            "mean_cny_cash_weight": float(p_grp.loc[ret_dates, "weight_CNY_CASH"].mean()),
            "mean_vol_target_scale": mean_vol_scale,
            "v5_pnl_contrib": v5_contrib,
            "ivv_local_contrib": sat_local["IVV"],
            "ief_bil_local_contrib": sat_local["IEF"] + sat_local["BIL"],
            "gld_local_contrib": sat_local["GLD"],
            "aqmix_local_contrib": sat_local["AQMIX"],
            "usd_cny_fx_contrib": fx_total,
            "fee_contrib": fee_c,
        })

    # Top-5 Deepest Strategy Drawdown Episodes for Proposed Strategy
    p_nav = by_arm[PRIMARY_ARM]["nav"]
    episodes = _extract_top_drawdown_episodes(p_nav, top_k=5)

    return {
        "historical_crisis_performance": pd.DataFrame(crisis_rows),
        "crisis_defense_attribution": pd.DataFrame(crisis_attr_rows),
        "proposed_top5_drawdown_episodes": episodes,
    }


def _extract_top_drawdown_episodes(nav: pd.Series, top_k: int = 5) -> pd.DataFrame:
    peak_val = max(1.0, float(nav.iloc[0]))
    peak_dt = nav.index[0]
    peak_idx = 0
    cur = None
    eps = []
    for i, (dt, val) in enumerate(nav.items()):
        v = float(val)
        if v >= peak_val - 1e-12:
            if cur is not None:
                cur["recovery_date"] = str(dt.date())
                cur["trough_to_recovery_sessions"] = i - cur["trough_idx"]
                cur["total_underwater_sessions"] = i - cur["peak_idx"]
                cur["recovered"] = True
                eps.append(cur)
                cur = None
            peak_val = v
            peak_dt = dt
            peak_idx = i
        else:
            dd = v / peak_val - 1.0
            if cur is None:
                cur = {
                    "peak_date": str(peak_dt.date()),
                    "peak_idx": peak_idx,
                    "trough_date": str(dt.date()),
                    "trough_idx": i,
                    "max_drawdown": dd,
                    "peak_to_trough_sessions": i - peak_idx,
                    "recovery_date": "Unrecovered",
                    "trough_to_recovery_sessions": np.nan,
                    "total_underwater_sessions": len(nav) - 1 - peak_idx,
                    "recovered": False,
                }
            elif dd < cur["max_drawdown"]:
                cur["max_drawdown"] = dd
                cur["trough_date"] = str(dt.date())
                cur["trough_idx"] = i
                cur["peak_to_trough_sessions"] = i - cur["peak_idx"]
    if cur is not None:
        eps.append(cur)
    if not eps:
        return pd.DataFrame()
    out = pd.DataFrame(eps).sort_values("max_drawdown").head(top_k).drop(columns=["peak_idx", "trough_idx"])
    return out.reset_index(drop=True)


def run_section8_5_market_regimes(
    ctx: AllocationContext,
    all_daily: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Section 8.5: Performance Across 5 Economically Grounded Market Regimes (Ex-Ante & Contemporaneous)."""
    regime_arms = [
        PRIMARY_ARM,
        HRP_ARM,
        "V5",
        "GLOBAL_80_20_INDEX",
        "DOMESTIC_60_40",
        "CSI_ALL_SHARE",
        "CSI_300",
    ]
    piv_ret = (
        all_daily.loc[all_daily["arm"].isin(regime_arms)]
        .pivot(index="date", columns="arm", values="daily_return")
        .sort_index()
        .iloc[1:]
    )
    dates = piv_ret.index

    # Build full-history indicator inputs from 2012-03+ so all trailing rolling windows are warm on 2013-03-04!
    full_dates = ctx.inputs.valuation_levels.index
    from .common import load_benchmarks_daily
    full_bench = load_benchmarks_daily(ctx.root, full_dates)
    csi_r_full = full_bench["CSI_ALL_SHARE"]
    csi_lvl_full = (1.0 + csi_r_full).cumprod()
    csi300_r_full = full_bench["CSI_300"] if "CSI_300" in full_bench else csi_r_full

    # 1. A-Share Market Trend Regime (Ex-Ante Lagged 126-session return & 200-session MA; plus Contemporaneous Quarterly)
    trail_6m = (csi_lvl_full / csi_lvl_full.shift(126) - 1.0).shift(1).reindex(dates)
    ma_200 = csi_lvl_full.rolling(200, min_periods=120).mean().shift(1).reindex(dates)
    lvl_lag = csi_lvl_full.shift(1).reindex(dates)
    trend_ex_ante = pd.Series(
        np.select(
            [(trail_6m > 0.08) & (lvl_lag >= ma_200), (trail_6m < -0.08) & (lvl_lag < ma_200)],
            ["1_Bull_Trend", "3_Bear_Trend"],
            default="2_Sideways_Transition",
        ),
        index=dates,
    )

    # Contemporaneous realized calendar-quarter market environment (Bull > +5%, Bear < -5%, Sideways)
    q_ret = (1.0 + csi_r_full.reindex(dates)).groupby(dates.to_period("Q")).transform("prod") - 1.0
    trend_contemp = pd.Series(
        np.select(
            [q_ret > 0.05, q_ret < -0.05],
            ["1_Bull_Quarter (>+5%)", "3_Bear_Quarter (<-5%)"],
            default="2_Range_Bound_Quarter (-5% to +5%)",
        ),
        index=dates,
    )

    # 2. Equity Volatility Regime (Lagged 60-session realized annualized CSI All Share volatility terciles)
    vol_60 = (csi_r_full.rolling(60, min_periods=40).std(ddof=1) * np.sqrt(ANNUAL_SESSIONS)).shift(1).reindex(dates)
    q33, q67 = np.nanquantile(vol_60, [1.0 / 3.0, 2.0 / 3.0])
    vol_regime = pd.Series(
        np.select(
            [vol_60 <= q33, vol_60 >= q67],
            [f"1_Low_Vol (<={q33:.1%})", f"3_High_Vol (>={q67:.1%})"],
            default=f"2_Medium_Vol ({q33:.1%}–{q67:.1%})",
        ),
        index=dates,
    )

    # 3. Global US Interest-Rate / Monetary Regime (from BIL USD 63-day annualized T-bill yield)
    bil_usd = ctx.marks_usd["BIL"].reindex(full_dates)
    bil_yield_63 = ((bil_usd / bil_usd.shift(63)) ** (252.0 / 63.0) - 1.0).shift(1).reindex(dates)
    rate_regime = pd.Series(
        np.select(
            [bil_yield_63 < 0.005, bil_yield_63 >= 0.025],
            ["1_Zero_Low_US_Rates (<0.5%)", "3_High_Restrictive_US_Rates (>=2.5%)"],
            default="2_Moderate_Normalizing_US_Rates (0.5%–2.5%)",
        ),
        index=dates,
    )

    # 4. Currency (USD/CNY) Regime (Trailing 126-session USD/CNY spot movement)
    fx_full = ctx.fx_levels.reindex(full_dates)
    fx_6m = (fx_full / fx_full.shift(126) - 1.0).shift(1).reindex(dates)
    fx_regime = pd.Series(
        np.select(
            [fx_6m < -0.015, fx_6m > 0.015],
            ["1_RMB_Appreciation (USD/CNY <-1.5%)", "3_RMB_Depreciation (USD/CNY >+1.5%)"],
            default="2_Stable_USD_CNY (-1.5% to +1.5%)",
        ),
        index=dates,
    )

    # 5. A-Share Size / Breadth Leadership Regime (CSI All Share minus CSI 300 63-session trailing spread)
    size_spread = (
        (1.0 + csi_r_full).rolling(63).apply(np.prod, raw=True)
        - (1.0 + csi300_r_full).rolling(63).apply(np.prod, raw=True)
    ).shift(1).reindex(dates)
    style_regime = pd.Series(
        np.where(
            size_spread >= 0,
            "1_Broad_SmallMid_Leadership",
            "2_LargeCap_BlueChip_Leadership",
        ),
        index=dates,
    )

    taxonomies = {
        "A_ExAnte_Market_Trend": trend_ex_ante,
        "B_Realized_Quarterly_Market_State": trend_contemp,
        "C_Market_Volatility_Tercile": vol_regime,
        "D_Global_US_Rate_Cycle": rate_regime,
        "E_USD_CNY_Currency_Regime": fx_regime,
        "F_AShare_Size_Breadth_Regime": style_regime,
    }

    rows = []
    csi_d = piv_ret["CSI_ALL_SHARE"]
    for tax_name, reg_series in taxonomies.items():
        for state in sorted(reg_series.dropna().unique()):
            mask = reg_series.eq(state)
            n_sess = int(mask.sum())
            if n_sess < 20:
                continue
            rb_sub = csi_d.loc[mask]
            for arm in [a for a in regime_arms if a in piv_ret.columns]:
                r_sub = piv_ret.loc[mask, arm]
                ann_arith = float(r_sub.mean() * ANNUAL_SESSIONS)
                # Geometric annualized return across conditional sessions
                wealth = float((1.0 + r_sub).prod())
                ann_geom = wealth ** (ANNUAL_SESSIONS / n_sess) - 1.0 if wealth > 0 else -1.0
                vol = float(r_sub.std(ddof=1) * np.sqrt(ANNUAL_SESSIONS))
                sr = ann_arith / vol if vol > 0 else np.nan
                active = r_sub - rb_sub
                act_ann = float(active.mean() * ANNUAL_SESSIONS)
                _, _, act_t, act_p = newey_west_tstat(active, lags=5)
                rows.append({
                    "regime_dimension": tax_name,
                    "regime_state": state,
                    "sessions": n_sess,
                    "session_share": n_sess / len(dates),
                    "arm": arm,
                    "label": STRATEGY_LABELS.get(arm, arm),
                    "geometric_ann_return": ann_geom,
                    "arithmetic_ann_return": ann_arith,
                    "annualized_volatility": vol,
                    "sharpe": sr,
                    "worst_daily_return": float(r_sub.min()),
                    "daily_win_rate_vs_csi": float((active > 0).mean()) if arm != "CSI_ALL_SHARE" else np.nan,
                    "active_ann_return_vs_csi": act_ann if arm != "CSI_ALL_SHARE" else 0.0,
                    "active_nw_tstat": act_t if arm != "CSI_ALL_SHARE" else np.nan,
                    "active_nw_pval": act_p if arm != "CSI_ALL_SHARE" else np.nan,
                })

    regime_table = pd.DataFrame(rows)
    regime_series_df = pd.DataFrame({"date": dates, **{k: v.to_numpy() for k, v in taxonomies.items()}})
    return {
        "regime_performance_summary": regime_table,
        "daily_regime_classifications": regime_series_df,
    }


def plot_section8_figures(
    ablation_results: dict[str, pd.DataFrame],
    overlay_sens: dict[str, pd.DataFrame],
    cost_results: dict[str, pd.DataFrame],
    stress_results: dict[str, pd.DataFrame],
    regime_results: dict[str, pd.DataFrame],
    out_dir: Path,
) -> dict[str, Path]:
    """Generate publication figures for Sections 8.1, 8.2, 8.3, 8.4, and 8.5."""
    set_publication_style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    # Figure 8.1: Progressive Ablation Risk-Return Trajectory & LOCO Sharpe/Drawdown Impact
    lad = ablation_results["progressive_ablation_ladder"]
    loco = ablation_results["leave_one_component_out"].iloc[1:].copy()  # exclude full baseline row

    fig, (ax_lad, ax_loco) = plt.subplots(1, 2, figsize=(14.2, 5.6), layout="constrained")
    ax_lad.plot(
        lad["annualized_volatility"], lad["cagr"], color="#94A3B8", lw=1.3, ls="--", zorder=1
    )
    sc = ax_lad.scatter(
        lad["annualized_volatility"],
        lad["cagr"],
        c=lad["sharpe"],
        cmap="viridis",
        s=75,
        zorder=3,
        edgecolor="#1E293B",
        linewidth=0.7,
    )
    short_tags = [
        "0:CSI", "1:OrigRF2", "2:ExpRF2", "3:V5(RF-RF)", "4:80/20Cash",
        "5:80/20Glob", "6:M2Trend", "7:M3Timing", "8:M4Vol18", "9a:HRP", "9b:SatQP", "9c:CoreQP*",
    ]
    for tag, (_, row) in zip(short_tags, lad.iterrows()):
        ax_lad.annotate(
            tag,
            (row["annualized_volatility"], row["cagr"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.8,
        )
    ax_lad.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_lad.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_lad.set_xlabel("Annualized Volatility")
    ax_lad.set_ylabel("Compound Annual Growth Rate (CAGR)")
    ax_lad.set_title("A · Progressive Architecture Build-Up Trajectory")
    fig.colorbar(sc, ax=ax_lad, fraction=0.045, pad=0.03, label="Sharpe Ratio")

    y_pos = np.arange(len(loco))
    c_bars = ["#C04A3A" if v < 0 else "#25638A" for v in loco["delta_sharpe_vs_full"]]
    ax_loco.barh(y_pos, loco["delta_sharpe_vs_full"], color=c_bars, height=0.66, alpha=0.88)
    ax_loco.axvline(0.0, color="#334155", lw=0.9)
    short_loco = [s.split("(")[0].strip() for s in loco["ablation_description"]]
    ax_loco.set_yticks(y_pos, labels=short_loco, fontsize=8.3)
    ax_loco.invert_yaxis()
    ax_loco.set_xlabel("Change in Sharpe Ratio When Component Removed / Replaced (ΔSharpe)")
    ax_loco.set_title("B · Leave-One-Component-Out Sharpe Impact vs. Full Proposed")
    saved["fig_8_1_ablation_study"] = save_figure(fig, out_dir / "fig_8_1_ablation_study.png")
    plt.close(fig)

    # Figure 8.2: 2D Parameter Sensitivity Heatmaps (Sharpe Surface)
    s1 = overlay_sens["surface_vol_target_x_ewma_com"].pivot(
        index="target_vol_label", columns="ewma_com_sessions", values="sharpe"
    )
    order_tv = [k for k in ["14%", "16%", "18%", "20%", "22%", "Uncapped"] if k in s1.index]
    s1 = s1.loc[order_tv]
    s2 = overlay_sens["surface_lookback_x_asset_cap"].pivot(
        index="sat_lookback_months", columns="per_asset_cap_pct_nav", values="sharpe"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), layout="constrained")
    im1 = ax1.imshow(s1.to_numpy(), cmap="YlGnBu", aspect="auto", vmin=0.85, vmax=1.12)
    ax1.set_xticks(range(len(s1.columns)), labels=[f"{c}d" for c in s1.columns])
    ax1.set_yticks(range(len(s1.index)), labels=s1.index)
    for i in range(s1.shape[0]):
        for j in range(s1.shape[1]):
            ax1.text(j, i, f"{s1.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color="#0F172A")
    ax1.set_xlabel("Covariance EWMA Center-of-Mass (Sessions)")
    ax1.set_ylabel("Portfolio Volatility Target")
    ax1.set_title("A · Sharpe Surface: Volatility Target × EWMA COM")
    fig.colorbar(im1, ax=ax1, fraction=0.045, pad=0.03)

    im2 = ax2.imshow(s2.to_numpy(), cmap="YlGnBu", aspect="auto", vmin=0.95, vmax=1.12)
    ax2.set_xticks(range(len(s2.columns)), labels=[f"{c:g}%" for c in s2.columns])
    ax2.set_yticks(range(len(s2.index)), labels=[f"{r}M" for r in s2.index])
    for i in range(s2.shape[0]):
        for j in range(s2.shape[1]):
            ax2.text(j, i, f"{s2.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color="#0F172A")
    ax2.set_xlabel("Per-Asset Satellite Cap (% of Total NAV)")
    ax2.set_ylabel("Foreign Momentum Lookback")
    ax2.set_title("B · Sharpe Surface: Satellite Lookback × Per-Asset Cap")
    fig.colorbar(im2, ax=ax2, fraction=0.045, pad=0.03)
    saved["fig_8_2_parameter_sensitivity"] = save_figure(fig, out_dir / "fig_8_2_parameter_sensitivity.png")
    plt.close(fig)

    # Figure 8.3: Transaction Cost Sensitivity (Overlay Fee Curves & A-Share Execution Cost Multiplier)
    ov_g = cost_results["overlay_cost_2d_grid"]
    stk_c = cost_results["stock_execution_cost_sweep"]
    fig, (ax_ov, ax_stk) = plt.subplots(1, 2, figsize=(13.2, 4.8), layout="constrained")
    for rs_bp, col, ls in [(0.0, "#1B5E5A", "-"), (10.0, "#25638A", "--"), (30.0, "#C04A3A", "-.")]:
        sub = ov_g.loc[ov_g["v5_resize_cost_bps"].eq(rs_bp)].sort_values("foreign_overlay_cost_bps")
        ax_ov.plot(
            sub["foreign_overlay_cost_bps"],
            sub["cagr"],
            marker="o",
            ms=4,
            lw=1.8,
            color=col,
            ls=ls,
            label=f"V5 Resize Fee = {rs_bp:g} bp",
        )
    ax_ov.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax_ov.set_xlabel("Foreign Satellite Trading Cost (bps per side)")
    ax_ov.set_ylabel("Net Strategy CAGR")
    ax_ov.set_title("A · Net CAGR vs. Overlay & Sleeve-Resize Fees")
    ax_ov.legend(loc="upper right")

    stk_ord = stk_c.sort_values("effective_one_way_bps")
    ax_stk.plot(
        stk_ord["effective_one_way_bps"],
        stk_ord["analytical_total_cagr"],
        marker="o",
        color="#1B5E5A",
        lw=1.9,
        label="Proposed Total Portfolio (Analytical)",
    )
    if stk_ord["exact_ledger_total_cagr"].notna().sum() >= 2:
        ex_sub = stk_ord.dropna(subset=["exact_ledger_total_cagr"])
        ax_stk.scatter(
            ex_sub["effective_one_way_bps"],
            ex_sub["exact_ledger_total_cagr"],
            color="#D9822B",
            marker="D",
            s=48,
            zorder=4,
            label="Exact V5 Funded Stock-Ledger Replay",
        )
    ax_stk.axvline(13.0, color="#647483", ls=":", lw=1.2, label="Baseline A-Share Cost (13 bp/side)")
    ax_stk.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax_stk.set_xlabel("A-Share Stock Per-Side Trading Cost (bps)")
    ax_stk.set_ylabel("Net Total Portfolio CAGR")
    ax_stk.set_title("B · Total Portfolio CAGR vs. A-Share Stock Execution Cost")
    ax_stk.legend(loc="upper right", fontsize=8.3)
    saved["fig_8_3_transaction_costs"] = save_figure(fig, out_dir / "fig_8_3_transaction_costs.png")
    plt.close(fig)

    # Figure 8.4 & 8.5: Historical Stress Episodes + Market Regimes Grouped Bar Charts
    crisis = stress_results["historical_crisis_performance"]
    reg = regime_results["regime_performance_summary"]

    fig, (ax_cr, ax_rg) = plt.subplots(2, 1, figsize=(13.6, 8.8), layout="constrained")
    cr_piv = crisis.pivot(index="crisis_episode", columns="arm", values="cumulative_return").reindex(
        list(CRISIS_WINDOWS.keys())
    ).dropna(how="all")
    x_c = np.arange(len(cr_piv))
    w_c = 0.20
    for offset, (arm, lbl, col) in zip(
        [-1.5 * w_c, -0.5 * w_c, 0.5 * w_c, 1.5 * w_c],
        [
            (PRIMARY_ARM, "Proposed Core-QP + Vol18", PALETTE["primary"]),
            (HRP_ARM, "HRP + Vol18", PALETTE["hrp"]),
            ("V5", "100% V5 Sleeve", PALETTE["v5"]),
            ("CSI_ALL_SHARE", "CSI All Share", PALETTE["csi_all"]),
        ],
    ):
        if arm in cr_piv.columns:
            ax_cr.bar(x_c + offset, cr_piv[arm], width=w_c, color=col, label=lbl)
    ax_cr.axhline(0.0, color="#334155", lw=0.8)
    ax_cr.set_xticks(x_c, labels=cr_piv.index, rotation=20, ha="right", fontsize=8.5)
    ax_cr.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_cr.set_ylabel("Cumulative Crisis Episode Return")
    ax_cr.set_title("Section 8.4 · Strategy Resilience Across 8 Historical Crisis Episodes")
    ax_cr.legend(loc="lower left", ncol=4, frameon=True)

    # Regimes subplot: Ex-Ante Market Trend + Market Volatility Terciles + US Rate Cycle
    reg_focus = reg.loc[
        reg["regime_dimension"].isin(["A_ExAnte_Market_Trend", "C_Market_Volatility_Tercile", "D_Global_US_Rate_Cycle"])
        & reg["arm"].isin([PRIMARY_ARM, "V5", "GLOBAL_80_20_INDEX", "CSI_ALL_SHARE"])
    ].copy()
    reg_focus["key"] = reg_focus["regime_state"]
    rg_piv = reg_focus.pivot(index="key", columns="arm", values="sharpe")
    x_r = np.arange(len(rg_piv))
    for offset, (arm, lbl, col) in zip(
        [-1.5 * w_c, -0.5 * w_c, 0.5 * w_c, 1.5 * w_c],
        [
            (PRIMARY_ARM, "Proposed Core-QP + Vol18", PALETTE["primary"]),
            ("V5", "100% V5 Sleeve", PALETTE["v5"]),
            ("GLOBAL_80_20_INDEX", "Passive 80/20 Global", PALETTE["bench_80_20"]),
            ("CSI_ALL_SHARE", "CSI All Share", PALETTE["csi_all"]),
        ],
    ):
        if arm in rg_piv.columns:
            ax_rg.bar(x_r + offset, rg_piv[arm], width=w_c, color=col, label=lbl)
    ax_rg.axhline(0.0, color="#334155", lw=0.8)
    ax_rg.set_xticks(x_r, labels=rg_piv.index, rotation=22, ha="right", fontsize=8.2)
    ax_rg.set_ylabel("Conditional Regime Sharpe Ratio")
    ax_rg.set_title("Section 8.5 · Conditional Sharpe Ratio Across Trend, Volatility, and Global Rate Regimes")
    ax_rg.legend(loc="upper right", ncol=4, frameon=True)
    saved["fig_8_4_5_stress_and_regimes"] = save_figure(fig, out_dir / "fig_8_4_5_stress_and_regimes.png")
    plt.close(fig)

    return saved


def save_section8_outputs(
    ablation_results: dict[str, pd.DataFrame],
    overlay_sens: dict[str, pd.DataFrame],
    stock_sens: pd.DataFrame,
    cost_results: dict[str, pd.DataFrame],
    stress_results: dict[str, pd.DataFrame],
    regime_results: dict[str, pd.DataFrame],
    out_dir: Path,
) -> None:
    """Persist all Section 8 CSV tables and LaTeX tables."""
    out_dir = Path(out_dir)
    tex_dir = out_dir / "latex_tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    for k, v in ablation_results.items():
        if k != "loco_daily":
            v.to_csv(out_dir / f"section_8_1_{k}.csv", index=False)
    for k, v in overlay_sens.items():
        v.to_csv(out_dir / f"section_8_2_{k}.csv", index=False)
    if len(stock_sens):
        stock_sens.to_csv(out_dir / "section_8_2_stock_ledger_parameter_sweeps.csv", index=False)
    for k, v in cost_results.items():
        v.to_csv(out_dir / f"section_8_3_{k}.csv", index=False)
    for k, v in stress_results.items():
        v.to_csv(out_dir / f"section_8_4_{k}.csv", index=False)
    for k, v in regime_results.items():
        if k != "daily_regime_classifications":
            v.to_csv(out_dir / f"section_8_5_{k}.csv", index=False)

    save_table_and_latex(
        ablation_results["leave_one_component_out"][[
            "ablation_description", "cagr", "annualized_volatility", "sharpe",
            "max_drawdown", "delta_cagr_vs_full", "delta_sharpe_vs_full", "delta_max_drawdown_vs_full",
        ]],
        out_dir / "paper_table_8_1_loco_ablation.csv",
        latex_path=tex_dir / "table_8_1_loco_ablation.tex",
        caption="Component-Wise Leave-One-Out Ablation Study Relative to Full Proposed Architecture",
        label="tab:ablation_loco",
    )

    save_table_and_latex(
        stress_results["crisis_defense_attribution"],
        out_dir / "paper_table_8_4_crisis_attribution.csv",
        latex_path=tex_dir / "table_8_4_crisis_attribution.tex",
        caption="Historical Stress Episodes and Active Risk-Control / Sleeve P&L Attribution",
        label="tab:stress_attribution",
    )
