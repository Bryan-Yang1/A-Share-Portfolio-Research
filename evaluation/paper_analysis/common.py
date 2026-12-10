"""Shared loaders, parity checks, evaluation metrics, and publication formatting."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data_preparation.mark_alignment import load_inputs as load_v51_inputs
from data_preparation.currency import load_cny_parity
from data_preparation.global_inputs import ASSETS, DecisionInputs, prepare_inputs


STOCK_RUN = "run_20261115T185230Z_ef1b97"
MARKET_RUN = "run_20261122T092556734727Z"
ALLOCATION_RUN = "run_20261122T164447298521Z"
RESIDUAL_RUN = "run_20261123T062047230213Z"
FEATURE_RUN = "run_20261115T155655Z_f1da5d"

PRIMARY_ARM = "M5_CORE_MIN_VAR_VOL18"
HRP_ARM = "M5_HRP_VOL18"
SAT_MIN_VAR_ARM = "M5_MIN_VAR_VOL18"
INV_VOL_CAP_ARM = "M4_TREND_INV_VOL_VOL18"
UNCAPPED_TIMED_ARM = "M3_TREND_INV_VOL"

ANNUAL_SESSIONS = 252

STRATEGY_LABELS = {
    "M5_CORE_MIN_VAR_VOL18": "Proposed Strategy (RF + Timing + Core-QP + 18% Vol)",
    "M5_HRP_VOL18": "HRP Satellite Sizing + 18% Vol (Sec. 5.2)",
    "M5_MIN_VAR_VOL18": "Satellite-Only QP Min-Var + 18% Vol",
    "M4_TREND_INV_VOL_VOL18": "Inverse-Vol Satellites + 18% Vol (M4)",
    "M3_TREND_INV_VOL": "Timed V5 + Trend Satellites (Uncapped M3)",
    "M3_CASH_ONLY": "Timed V5 + CNY Cash Only",
    "TREND_INV_VOL": "Static 80% V5 + Trend Inv-Vol Satellites (M2)",
    "TREND_EQUAL": "Static 80% V5 + Trend Equal Satellites",
    "FIXED_BASKET": "Static 80% V5 + 20% Fixed Global Basket",
    "CNY_CASH": "Static 80% V5 + 20% CNY Cash",
    "V5": "100% V5 A-Share Sleeve (Expanded Screened RF)",
    "CSI_ALL_SHARE": "CSI All Share Index (000985.CSI)",
    "CSI_300": "CSI 300 Index (000300.SH)",
    "STYLE_MATCHED": "Industry & Style-Matched A-Share Control",
    "EXPANDED_RIDGE": "Walk-Forward Penalized Linear (Expanded Ridge)",
    "DOMESTIC_60_40": "Domestic 60/40 (CSI 300 / CNY MMF)",
    "GLOBAL_80_20_INDEX": "Passive 80/20 (CSI All Share / Global 5-Asset)",
    "GLOBAL_EQUAL_6": "Equal-Weight 6-Asset Global Benchmark (1/N)",
    "CNY_MMF_003003": "ChinaAMC Cash Income Money-Market Fund",
}

PALETTE = {
    "primary": "#1B5E5A",
    "hrp": "#71558B",
    "inv_vol": "#25638A",
    "uncapped": "#B1802B",
    "v5": "#192D38",
    "fixed_basket": "#347C64",
    "cash_80_20": "#647483",
    "csi_all": "#C04A3A",
    "csi_300": "#D9822B",
    "bench_60_40": "#8C6D62",
    "bench_80_20": "#4F86C6",
}


@dataclass(frozen=True)
class AllocationContext:
    root: Path
    stock_run_dir: Path
    market_run_dir: Path
    allocation_run_dir: Path
    manifest: dict
    inputs: DecisionInputs
    marks_usd: pd.DataFrame
    fx_levels: pd.Series
    v5_funded_daily: pd.DataFrame
    internal_cash_weight: pd.Series
    benchmarks_daily: pd.DataFrame
    mmf_wealth: pd.Series
    mmf_daily_return: pd.Series


def find_workspace_root(start: Path | None = None) -> Path:
    anchor = (start or Path.cwd()).resolve()
    for candidate in (anchor, *anchor.parents):
        if (candidate / "release_workspace.py").is_file() and (candidate / "outputs").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate the staged repository. Run the input-staging notebook first."
    )


def set_publication_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.65,
        "grid.alpha": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def load_benchmarks_daily(root: Path, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Load CSI All Share (000985.CSI) and CSI 300 (000300.SH) daily returns aligned to dates."""
    root = Path(root)
    stock_dir = root / "outputs" / "v5" / STOCK_RUN
    funded_csv = stock_dir / "evaluation" / "funded_daily.csv"
    funded = pd.read_csv(funded_csv, parse_dates=["trade_date"])
    csi_all_from_funded = (
        funded.loc[funded["arm"].eq("EXPANDED_RF_RF"), ["trade_date", "market_return"]]
        .set_index("trade_date")["market_return"]
    )

    parquet_path = stock_dir / "benchmark.parquet"
    bench_df = None
    if parquet_path.is_file():
        try:
            raw = pd.read_parquet(parquet_path)
            raw["trade_date"] = pd.to_datetime(raw["trade_date"]).dt.normalize()
            raw = raw.set_index("trade_date").sort_index()
            bench_df = pd.DataFrame({
                "CSI_ALL_SHARE": raw["market_return"],
                "CSI_300": raw["sensitivity_market_return"],
            })
        except Exception:
            bench_df = None

    if bench_df is None:
        fallback_csvs = sorted(
            (root / "RF-RF_v2_drawdown_output").glob("run_*/attribution/benchmark_daily.csv")
        )
        if fallback_csvs:
            raw = pd.read_csv(fallback_csvs[-1], parse_dates=["trade_date"]).set_index("trade_date").sort_index()
            # In V2 drawdown, primary market_return is 000300.SH and sensitivity is 000985.CSI.
            common_idx = csi_all_from_funded.index.intersection(raw.index)
            if np.allclose(
                raw.loc[common_idx, "sensitivity_market_return"],
                csi_all_from_funded.loc[common_idx],
                atol=1e-10,
            ):
                bench_df = pd.DataFrame({
                    "CSI_ALL_SHARE": raw["sensitivity_market_return"],
                    "CSI_300": raw["market_return"],
                })
            elif np.allclose(
                raw.loc[common_idx, "market_return"],
                csi_all_from_funded.loc[common_idx],
                atol=1e-10,
            ):
                bench_df = pd.DataFrame({
                    "CSI_ALL_SHARE": raw["market_return"],
                    "CSI_300": raw["sensitivity_market_return"],
                })

    if bench_df is None:
        bench_df = pd.DataFrame({"CSI_ALL_SHARE": csi_all_from_funded})

    aligned = bench_df.reindex(dates)
    if aligned["CSI_ALL_SHARE"].iloc[1:].isna().any():
        raise ValueError("CSI All Share benchmark has missing returns on the allocation calendar.")
    aligned.iloc[0] = 0.0
    return aligned


def load_cash_fund_series(root: Path, dates: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """Load ChinaAMC Cash Income Fund A/E (003003) normalized wealth and daily return on dates."""
    cash_path = (
        Path(root)
        / "outputs"
        / "v5_further_evaluation"
        / "allocation"
        / "chinaamc_003003_cash_wealth.csv"
    )
    if not cash_path.is_file():
        wealth = pd.Series(1.0, index=dates, name="CNY_MMF_003003")
        returns = pd.Series(0.0, index=dates, name="CNY_MMF_003003")
        return wealth, returns

    fund = pd.read_csv(cash_path, parse_dates=["date"]).set_index("date").sort_index()
    reindexed = fund["wealth_per_100_cny"].reindex(dates, method="ffill")
    if reindexed.isna().any():
        reindexed = reindexed.bfill()
    wealth = (reindexed / reindexed.iloc[0]).rename("CNY_MMF_003003")
    returns = wealth.pct_change().fillna(0.0).rename("CNY_MMF_003003")
    return wealth, returns


def load_allocation_context(
    root: Path | None = None,
    *,
    allocation_run: str = ALLOCATION_RUN,
    market_run: str = MARKET_RUN,
    stock_run: str = STOCK_RUN,
) -> AllocationContext:
    """Load deterministic V5.3 inputs, FX, USD marks, stock sleeves, benchmarks, and MMF series."""
    root = find_workspace_root(root)
    stock_dir = root / "outputs" / "v5" / stock_run
    market_dir = root / "outputs" / "v5_global_assets" / market_run
    alloc_dir = root / "outputs" / "v5_3" / allocation_run

    manifest = json.loads((alloc_dir / "run_manifest.json").read_text(encoding="utf-8"))
    decision_fx_path = alloc_dir / "decision_fx.csv"
    if decision_fx_path.is_file():
        # Preserve the original float values used by the allocation optimizer.
        parity = (
            pd.read_csv(
                decision_fx_path,
                usecols=["fx_date", "cny_per_usd", "available_at_utc", "source"],
                float_precision="round_trip",
            )
            .drop_duplicates("fx_date")
            .rename(columns={"fx_date": "date"})
        )
    else:
        upstream = json.loads((market_dir / "run_manifest.json").read_text(encoding="utf-8"))
        fx_cache = root / "outputs" / "v5_3" / "fx_source"
        parity = load_cny_parity(upstream["fetch_start"], upstream["fetch_end"], fx_cache)

    v5_arm = manifest["v5_arm"]
    inputs = prepare_inputs(market_dir, v5_arm, parity)
    raw_marks = load_v51_inputs(market_dir, v5_arm, ASSETS)
    obs_pivot = raw_marks.observations.pivot(index="date", columns="asset", values="level")
    marks_usd = obs_pivot.loc[:, list(ASSETS)].copy()
    fx_levels = obs_pivot["USD_CNY"].copy()

    v5_funded_daily = pd.read_csv(
        stock_dir / "evaluation" / "funded_daily.csv",
        parse_dates=["trade_date"],
    )
    v5_cny = pd.read_csv(market_dir / "v5_cny_daily.csv", parse_dates=["trade_date"])
    internal_cash = (
        v5_cny.loc[v5_cny["arm"].eq(v5_arm)]
        .set_index("trade_date")["cash_weight"]
        .reindex(inputs.valuation_levels.index)
        .fillna(0.0)
    )

    alloc_dates = inputs.valuation_levels.loc[pd.Timestamp(manifest["funded_mark"]):].index
    benchmarks = load_benchmarks_daily(root, alloc_dates)
    mmf_wealth, mmf_ret = load_cash_fund_series(root, alloc_dates)

    return AllocationContext(
        root=root,
        stock_run_dir=stock_dir,
        market_run_dir=market_dir,
        allocation_run_dir=alloc_dir,
        manifest=manifest,
        inputs=inputs,
        marks_usd=marks_usd,
        fx_levels=fx_levels,
        v5_funded_daily=v5_funded_daily,
        internal_cash_weight=internal_cash,
        benchmarks_daily=benchmarks,
        mmf_wealth=mmf_wealth,
        mmf_daily_return=mmf_ret,
    )


def monthly_returns_from_daily_nav(
    daily_group: pd.DataFrame,
    *,
    include_initial_fee_in_first_month: bool = True,
) -> pd.Series:
    """Compute calendar-month returns matching rf_rf_v5_1.evaluation._period_returns."""
    g = daily_group.sort_values("date").set_index("date")
    if len(g) < 2:
        return pd.Series(dtype=float)
    returns = g["daily_return"].iloc[1:].copy()
    if include_initial_fee_in_first_month and "is_initial" in g.columns and bool(g["is_initial"].iloc[0]):
        returns.iloc[0] = (1.0 + float(g["daily_return"].iloc[0])) * (1.0 + float(returns.iloc[0])) - 1.0
    periods = returns.index.to_period("M")
    monthly = (1.0 + returns).groupby(periods).prod() - 1.0
    monthly.index = monthly.index.astype(str)
    return monthly


def _underwater_durations(nav: pd.Series, pre_fee_origin: bool = True) -> tuple[int, int]:
    """Return (longest_underwater_sessions, longest_underwater_calendar_days)."""
    values = nav.to_numpy(dtype=float)
    dates = pd.DatetimeIndex(nav.index)
    high = 1.0 if pre_fee_origin else values[0]
    peak_idx = 0
    in_dd = False
    max_sess = 0
    max_days = 0
    cur_sess = 0
    for i, val in enumerate(values):
        if val >= high - 1e-12:
            if in_dd:
                max_sess = max(max_sess, cur_sess)
                max_days = max(max_days, int((dates[i] - dates[peak_idx]).days))
                in_dd = False
                cur_sess = 0
            high = max(high, val)
            peak_idx = i
        else:
            if not in_dd:
                in_dd = True
                cur_sess = 1 if i > 0 or not pre_fee_origin else 0
            else:
                cur_sess += 1
            max_sess = max(max_sess, cur_sess)
            max_days = max(max_days, int((dates[i] - dates[peak_idx]).days))
    return max_sess, max_days


def compute_portfolio_metrics(
    daily_arm: pd.DataFrame,
    *,
    arm_name: str | None = None,
    v5_monthly_reference: pd.Series | None = None,
    benchmark_returns: pd.Series | None = None,
    mmf_returns: pd.Series | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    rebase_subperiod: bool = True,
) -> dict:
    """Compute comprehensive return, risk, tail, efficiency, and trading metrics for one arm.

    When evaluated on the full sample starting at the initial funding mark, reproduces
    rf_rf_v5_1 / rf_rf_v5_3 CAGR, annualized volatility, Sharpe, and max drawdown exactly.
    When sliced to [start_date, end_date], rebases NAV at the first mark in the slice so the
    first observation serves as the subperiod funding mark and subsequent sessions earn returns.
    """
    g = daily_arm.copy()
    g["date"] = pd.to_datetime(g["date"]).dt.normalize()
    g = g.sort_values("date").reset_index(drop=True)
    if start_date is not None:
        g = g.loc[g["date"].ge(pd.Timestamp(start_date).normalize())].reset_index(drop=True)
    if end_date is not None:
        g = g.loc[g["date"].le(pd.Timestamp(end_date).normalize())].reset_index(drop=True)
    if len(g) < 3:
        raise ValueError(f"Insufficient daily observations ({len(g)}) for metric calculation.")

    arm = arm_name or str(g["arm"].iloc[0])
    is_full_origin = bool(g.get("is_initial", pd.Series([False])).iloc[0])

    if is_full_origin or not rebase_subperiod:
        nav = g.set_index("date")["nav"].astype(float)
        r = g.set_index("date")["daily_return"].iloc[1:].astype(float)
        wealth_ratio = float(nav.iloc[-1])  # relative to pre-fee 1.0
        running_peak = nav.cummax().clip(lower=1.0)
        dd_series = nav / running_peak - 1.0
        pre_fee_origin = True
    else:
        raw_nav = g.set_index("date")["nav"].astype(float)
        nav = raw_nav / float(raw_nav.iloc[0])
        r = nav.pct_change().iloc[1:].astype(float)
        wealth_ratio = float(nav.iloc[-1])
        running_peak = nav.cummax()
        dd_series = nav / running_peak - 1.0
        pre_fee_origin = False

    n_obs = len(r)
    total_return = wealth_ratio - 1.0
    cagr = wealth_ratio ** (ANNUAL_SESSIONS / n_obs) - 1.0 if wealth_ratio > 0 else -1.0
    arith_annual = float(r.mean() * ANNUAL_SESSIONS)
    vol = float(r.std(ddof=1) * np.sqrt(ANNUAL_SESSIONS)) if n_obs > 1 else np.nan
    sharpe = arith_annual / vol if vol and vol > 0 else np.nan

    downside_diff = np.minimum(r.to_numpy(), 0.0)
    downside_vol = float(np.sqrt(np.mean(downside_diff ** 2) * ANNUAL_SESSIONS))
    sortino = arith_annual / downside_vol if downside_vol > 0 else np.nan

    max_dd = float(dd_series.min())
    avg_dd = float(dd_series[dd_series < 0].mean()) if (dd_series < 0).any() else 0.0
    ulcer_index = float(np.sqrt(np.mean((dd_series.to_numpy() * 100.0) ** 2)))
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.nan

    gains = r[r > 0].sum()
    losses = abs(r[r < 0].sum())
    omega = float(gains / losses) if losses > 0 else np.nan

    var_95 = float(np.quantile(r, 0.05))
    cvar_95 = float(r[r <= var_95].mean()) if (r <= var_95).any() else var_95
    var_99 = float(np.quantile(r, 0.01))
    cvar_99 = float(r[r <= var_99].mean()) if (r <= var_99).any() else var_99

    skew = float(stats.skew(r, bias=False)) if n_obs > 3 else np.nan
    kurt = float(stats.kurtosis(r, fisher=True, bias=False)) if n_obs > 4 else np.nan

    sub_frame = pd.DataFrame({
        "date": nav.index,
        "nav": nav.to_numpy(),
        "daily_return": np.r_[float(nav.iloc[0] - 1.0), r.to_numpy()],
        "is_initial": [is_full_origin] + [False] * n_obs,
    })
    monthly = monthly_returns_from_daily_nav(
        sub_frame, include_initial_fee_in_first_month=is_full_origin
    )
    # Complete interior months when sample starts/ends mid-month
    first_dt, last_dt = r.index[0], r.index[-1]
    complete_months = monthly.copy()
    if first_dt.day > 5 and len(complete_months) > 2:
        complete_months = complete_months.iloc[1:]
    if last_dt.day < 25 and len(complete_months) > 2:
        complete_months = complete_months.iloc[:-1]
    eval_months = complete_months if len(complete_months) >= 6 else monthly

    worst_month = float(monthly.min()) if len(monthly) else np.nan
    best_month = float(monthly.max()) if len(monthly) else np.nan
    pos_months = float((eval_months > 0).mean()) if len(eval_months) else np.nan
    m_var_95 = float(np.quantile(eval_months, 0.05)) if len(eval_months) >= 10 else np.nan
    m_cvar_95 = (
        float(eval_months[eval_months <= m_var_95].mean())
        if len(eval_months) >= 10 and (eval_months <= m_var_95).any()
        else m_var_95
    )

    worst_v5_mean = np.nan
    if v5_monthly_reference is not None and len(eval_months):
        common_m = eval_months.index.intersection(v5_monthly_reference.index)
        if len(common_m) >= 10:
            v5_sub = v5_monthly_reference.loc[common_m]
            k_worst = max(1, int(np.ceil(len(v5_sub) / 10)))
            worst_idx = v5_sub.nsmallest(k_worst).index
            worst_v5_mean = float(eval_months.loc[worst_idx].mean())

    sharpe_mmf = np.nan
    if mmf_returns is not None:
        rf_aligned = mmf_returns.reindex(r.index).fillna(0.0)
        excess = r - rf_aligned
        ex_vol = float(excess.std(ddof=1) * np.sqrt(ANNUAL_SESSIONS))
        sharpe_mmf = float(excess.mean() * ANNUAL_SESSIONS / ex_vol) if ex_vol > 0 else np.nan

    beta = alpha_ann = te = ir = up_cap = down_cap = np.nan
    if benchmark_returns is not None:
        b = benchmark_returns.reindex(r.index).dropna()
        common_d = r.index.intersection(b.index)
        if len(common_d) > 20:
            rp, rb = r.loc[common_d], b.loc[common_d]
            b_var = float(rb.var(ddof=1))
            if b_var > 0:
                beta = float(rp.cov(rb) / b_var)
                alpha_ann = float((rp.mean() - beta * rb.mean()) * ANNUAL_SESSIONS)
            active = rp - rb
            te = float(active.std(ddof=1) * np.sqrt(ANNUAL_SESSIONS))
            ir = float(active.mean() * ANNUAL_SESSIONS / te) if te > 0 else np.nan
            up_days = rb > 0
            down_days = rb < 0
            if up_days.sum() > 5 and rb[up_days].mean() != 0:
                up_cap = float(rp[up_days].mean() / rb[up_days].mean())
            if down_days.sum() > 5 and rb[down_days].mean() != 0:
                down_cap = float(rp[down_days].mean() / rb[down_days].mean())

    uw_sessions, uw_days = _underwater_durations(nav, pre_fee_origin=pre_fee_origin)
    turnover = (
        float(g["one_way_turnover"].iloc[1:].mean() * ANNUAL_SESSIONS)
        if "one_way_turnover" in g.columns
        else np.nan
    )
    alloc_cost = (
        float(g["allocation_cost"].sum() if is_full_origin else g["allocation_cost"].iloc[1:].sum())
        if "allocation_cost" in g.columns
        else np.nan
    )
    mean_v5_w = float(g["weight_V5"].mean()) if "weight_V5" in g.columns else (
        float(g["equity_weight"].mean()) if "equity_weight" in g.columns else np.nan
    )
    mean_sat_w = float(g["overlay_weight"].mean()) if "overlay_weight" in g.columns else np.nan
    mean_cash_w = float(g["cash_weight"].mean()) if "cash_weight" in g.columns else np.nan

    return {
        "arm": arm,
        "label": STRATEGY_LABELS.get(arm, arm),
        "start_date": str(nav.index[0].date()),
        "end_date": str(nav.index[-1].date()),
        "observations": n_obs,
        "ending_nav": wealth_ratio,
        "total_return": total_return,
        "cagr": cagr,
        "arithmetic_annual_return": arith_annual,
        "annualized_volatility": vol,
        "downside_volatility": downside_vol,
        "sharpe": sharpe,
        "sharpe_excess_mmf": sharpe_mmf,
        "sortino": sortino,
        "calmar": calmar,
        "omega_ratio": omega,
        "max_drawdown": max_dd,
        "avg_drawdown": avg_dd,
        "ulcer_index": ulcer_index,
        "longest_underwater_sessions": uw_sessions,
        "longest_underwater_days": uw_days,
        "daily_var_95": var_95,
        "daily_cvar_95": cvar_95,
        "daily_var_99": var_99,
        "daily_cvar_99": cvar_99,
        "monthly_var_95": m_var_95,
        "monthly_cvar_95": m_cvar_95,
        "worst_month": worst_month,
        "best_month": best_month,
        "positive_month_share": pos_months,
        "mean_return_in_worst_v5_months": worst_v5_mean,
        "skewness": skew,
        "excess_kurtosis": kurt,
        "beta_vs_csi_all": beta,
        "alpha_annual_vs_csi_all": alpha_ann,
        "tracking_error": te,
        "information_ratio": ir,
        "up_capture": up_cap,
        "down_capture": down_cap,
        "annualized_one_way_turnover": turnover,
        "allocation_cost_nav_units": alloc_cost,
        "mean_v5_weight": mean_v5_w,
        "mean_satellite_weight": mean_sat_w,
        "mean_cash_weight": mean_cash_w,
    }


def summarize_arms(
    portfolio_daily: pd.DataFrame,
    arms: Iterable[str] | None = None,
    *,
    v5_arm_for_worst_months: str = "V5",
    benchmark_returns: pd.Series | None = None,
    mmf_returns: pd.Series | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    rebase_subperiod: bool = True,
) -> pd.DataFrame:
    """Summarize multiple arms in portfolio_daily over an identical date window."""
    available = portfolio_daily["arm"].unique().tolist()
    ordered = [a for a in (arms or available) if a in available]

    v5_monthly = None
    if v5_arm_for_worst_months in available:
        v5_slice = portfolio_daily.loc[portfolio_daily["arm"].eq(v5_arm_for_worst_months)].copy()
        v5_slice["date"] = pd.to_datetime(v5_slice["date"]).dt.normalize()
        if start_date is not None:
            v5_slice = v5_slice.loc[v5_slice["date"].ge(pd.Timestamp(start_date).normalize())]
        if end_date is not None:
            v5_slice = v5_slice.loc[v5_slice["date"].le(pd.Timestamp(end_date).normalize())]
        if len(v5_slice) >= 3:
            is_orig = bool(v5_slice.get("is_initial", pd.Series([False])).iloc[0])
            if not is_orig and rebase_subperiod:
                v5_slice = v5_slice.sort_values("date").copy()
                v5_slice["nav"] = v5_slice["nav"] / float(v5_slice["nav"].iloc[0])
                v5_slice["daily_return"] = v5_slice["nav"].pct_change().fillna(0.0)
            m_all = monthly_returns_from_daily_nav(v5_slice, include_initial_fee_in_first_month=is_orig)
            if len(m_all) > 2 and pd.Timestamp(v5_slice["date"].iloc[1]).day > 5:
                m_all = m_all.iloc[1:]
            if len(m_all) > 2 and pd.Timestamp(v5_slice["date"].iloc[-1]).day < 25:
                m_all = m_all.iloc[:-1]
            v5_monthly = m_all

    rows = [
        compute_portfolio_metrics(
            portfolio_daily.loc[portfolio_daily["arm"].eq(arm)],
            arm_name=arm,
            v5_monthly_reference=v5_monthly,
            benchmark_returns=benchmark_returns,
            mmf_returns=mmf_returns,
            start_date=start_date,
            end_date=end_date,
            rebase_subperiod=rebase_subperiod,
        )
        for arm in ordered
    ]
    return pd.DataFrame(rows)


def newey_west_tstat(series: pd.Series | np.ndarray, lags: int = 3) -> tuple[float, float, float, float]:
    """Return (mean, hac_se, t_stat, two_sided_p_value) for a 1D return/IC series."""
    x = pd.Series(series).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 4:
        return (float(np.mean(x)) if n else np.nan, np.nan, np.nan, np.nan)
    mean = float(np.mean(x))
    u = x - mean
    gamma0 = float(np.dot(u, u) / n)
    max_lag = min(lags, n - 1)
    hac_cov = gamma0
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma_l = float(np.dot(u[lag:], u[:-lag]) / n)
        hac_cov += 2.0 * weight * gamma_l
    # Small-sample degrees-of-freedom adjustment n / (n - 1)
    hac_cov = max(hac_cov * (n / (n - 1.0)), 1e-30)
    se = float(np.sqrt(hac_cov / n))
    t_val = mean / se if se > 0 else np.nan
    p_val = float(2.0 * stats.t.sf(abs(t_val), df=n - 1)) if np.isfinite(t_val) else np.nan
    return mean, se, t_val, p_val


def circular_block_bootstrap_mean(
    series: pd.Series | np.ndarray,
    *,
    block_size: int = 6,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict:
    """Circular moving-block bootstrap confidence interval and two-sided bootstrap p-value."""
    x = pd.Series(series).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 4:
        return {"n": n, "mean": np.nan, "ci95_low": np.nan, "ci95_high": np.nan, "boot_pval": np.nan}
    b = min(max(1, block_size), n)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / b))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(b)) % n
    draws = x[idx.reshape(n_boot, -1)[:, :n]]
    boot_means = draws.mean(axis=1)
    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
    # Centered null distribution for two-sided p-value on H0: E[x] = 0
    obs_mean = float(x.mean())
    centered_means = boot_means - obs_mean
    boot_pval = float((np.abs(centered_means) >= abs(obs_mean)).mean())
    return {
        "n": n,
        "mean": obs_mean,
        "boot_se": float(boot_means.std(ddof=1)),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "boot_pval": max(boot_pval, 1.0 / n_boot),
        "positive_share": float((x > 0).mean()),
    }


def benjamini_hochberg_qvalues(pvalues: Iterable[float]) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving NaNs."""
    p = np.asarray(list(pvalues), dtype=float)
    q = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return q
    pv = p[valid]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    raw_q = ranked * m / np.arange(1, m + 1)
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)
    out = np.empty_like(pv)
    out[order] = monotone_q
    q[valid] = out
    return q


def holm_bonferroni_pvalues(pvalues: Iterable[float]) -> np.ndarray:
    """Compute Holm-Bonferroni step-down familywise error adjusted p-values."""
    p = np.asarray(list(pvalues), dtype=float)
    adj = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return adj
    pv = p[valid]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    scaled = ranked * (m - np.arange(m))
    monotone = np.maximum.accumulate(scaled)
    monotone = np.clip(monotone, 0.0, 1.0)
    out = np.empty_like(pv)
    out[order] = monotone
    adj[valid] = out
    return adj


def _escape_latex(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in str(text))


def save_table_and_latex(
    df: pd.DataFrame,
    csv_path: Path,
    *,
    latex_path: Path | None = None,
    caption: str | None = None,
    label: str | None = None,
    float_format: str = "{:.4f}",
) -> None:
    """Write CSV and pure-Python booktabs LaTeX table (zero jinja2 dependency)."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    if latex_path is not None:
        latex_path = Path(latex_path)
        latex_path.parent.mkdir(parents=True, exist_ok=True)
        aligns = "".join(
            "r" if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]) else "l"
            for col in df.columns
        )
        lines = [r"\begin{table}[!htbp]", r"\centering\small"]
        if caption:
            lines.append(rf"\caption{{{_escape_latex(caption)}}}")
        if label:
            lines.append(rf"\label{{{label}}}")
        lines.append(rf"\begin{{tabular}}{{{aligns}}}")
        lines.append(r"\toprule")
        lines.append(" & ".join(_escape_latex(c) for c in df.columns) + r" \\")
        lines.append(r"\midrule")
        for _, row in df.iterrows():
            cells = []
            for col in df.columns:
                val = row[col]
                if isinstance(val, (bool, np.bool_)):
                    cells.append("Yes" if bool(val) else "No")
                elif isinstance(val, (int, np.integer)):
                    cells.append(f"{int(val):,}")
                elif isinstance(val, (float, np.floating)):
                    cells.append(float_format.format(float(val)) if np.isfinite(val) else "--")
                elif pd.isna(val):
                    cells.append("--")
                else:
                    cells.append(_escape_latex(str(val)))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}" + "\n")
        latex_path.write_text("\n".join(lines), encoding="utf-8")


def save_figure(fig: plt.Figure, png_path: Path, *, save_pdf: bool = True) -> Path:
    """Save figure as high-resolution PNG and vector PDF."""
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=300, facecolor="white")
    if save_pdf:
        fig.savefig(png_path.with_suffix(".pdf"), facecolor="white")
    return png_path
