"""Section 3, Section 4 (4.1-4.4), and Section 5.1 factor & alpha-signal analytics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from release_workspace import read_archived_json

from .common import (
    ALLOCATION_RUN,
    FEATURE_RUN,
    MARKET_RUN,
    RESIDUAL_RUN,
    STOCK_RUN,
    benjamini_hochberg_qvalues,
    circular_block_bootstrap_mean,
    find_workspace_root,
    holm_bonferroni_pvalues,
    newey_west_tstat,
    save_figure,
    save_table_and_latex,
    set_publication_style,
)


ORIGINAL_FACTORS = tuple(f"F{i:02d}" for i in range(1, 41))
ADDITION_FACTORS = tuple(f"F{i:02d}" for i in range(42, 55))
ACTIVE_FACTORS = (*ORIGINAL_FACTORS, *ADDITION_FACTORS)

GROUP_DISPLAY = {
    "valuation": "Valuation",
    "quality": "Quality & Profitability",
    "financial_structure": "Financial Structure",
    "liquidity": "Balance-Sheet Liquidity",
    "growth": "Fundamental Growth",
    "efficiency": "Operating & Investment Efficiency",
    "size": "Firm Size",
    "momentum": "Price Momentum / Reversal",
    "volatility": "Idiosyncratic / Total Volatility",
    "turnover": "Share Turnover",
    "trading_liquidity": "Trading Activity",
    "technical": "Technical & Price Trend",
}

SIGNAL_LABELS = {
    "UNSIGNED_EW_53": "Unsigned Equal-Weight Rank (53)",
    "SIGNED_EW_40": "Causal Signed Equal-Weight (40)",
    "SIGNED_EW_53": "Causal Signed Equal-Weight (53)",
    "ICIR_WEIGHTED_53": "Causal 24M ICIR-Weighted (53)",
    "EXPANDED_RIDGE": "Walk-Forward Penalized Linear (Ridge 53)",
    "ORIGINAL_RF2": "Baseline Single-Stage RF (40)",
    "ORIGINAL_RF_RF": "Baseline Screened RF1->RF2 (40)",
    "EXPANDED_RF2": "Expanded Single-Stage RF (53)",
    "EXPANDED_RF_RF": "Proposed Expanded Screened RF1->RF2 (53)",
}


def _resolve_manifest_paths(root: Path, manifest_path: Path) -> dict[pd.Timestamp, Path]:
    manifest = read_archived_json(root, manifest_path)
    out = {}
    for item in manifest["partitions"]:
        dt = pd.Timestamp(item["formation_date"]).normalize()
        path = Path(item["path"])
        if not path.is_file():
            raise FileNotFoundError(f"{manifest_path.name} partition missing for {dt.date()}: {path}")
        out[dt] = path
    return out


def _select_industry_capped_top_k(
    df: pd.DataFrame,
    score_col: str,
    k: int = 120,
    industry_cap: int = 18,
) -> pd.Index:
    ordered = df.sort_values([score_col, "ts_code"], ascending=[False, True], kind="mergesort")
    chosen = []
    counts: dict[str, int] = {}
    for idx, ind in zip(ordered.index, ordered["index_code"]):
        c = counts.get(ind, 0)
        if c >= industry_cap:
            continue
        chosen.append(idx)
        counts[ind] = c + 1
        if len(chosen) == k:
            break
    return pd.Index(chosen)


def _fast_rank_corr_matrix_vs_vector(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Compute Spearman correlation of each column of mat (N x K) with vec (N,)."""
    n = len(vec)
    if n < 5:
        return np.full(mat.shape[1], np.nan)
    rx = pd.DataFrame(mat).rank(method="average").to_numpy(dtype=float)
    ry = pd.Series(vec).rank(method="average").to_numpy(dtype=float)
    rx -= rx.mean(axis=0, keepdims=True)
    ry -= ry.mean()
    denom_x = np.sqrt(np.sum(rx ** 2, axis=0))
    denom_y = float(np.sqrt(np.sum(ry ** 2)))
    if denom_y <= 0:
        return np.full(mat.shape[1], np.nan)
    out = np.full(mat.shape[1], np.nan)
    valid = denom_x > 0
    out[valid] = (rx[:, valid].T @ ry) / (denom_x[valid] * denom_y)
    return out


def _decile_means_1d(x: np.ndarray, y: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Sort y by x ascending into n_bins equal-count buckets and return bucket means."""
    n = len(x)
    if n < n_bins * 2:
        return np.full(n_bins, np.nan)
    order = np.argsort(x, kind="mergesort")
    y_sorted = y[order]
    bins = np.minimum(n_bins - 1, (np.arange(n) * n_bins) // n)
    sums = np.bincount(bins, weights=y_sorted, minlength=n_bins)
    counts = np.bincount(bins, minlength=n_bins)
    return np.divide(sums, counts, out=np.full(n_bins, np.nan), where=counts > 0)


def build_section3_data_summaries(root: Path | None = None) -> dict[str, pd.DataFrame]:
    """Build Section 3 tables: A-share universe evolution, CITIC L1 distribution, and global satellite summary."""
    root = find_workspace_root(root)
    stock_dir = root / "outputs" / "v5" / STOCK_RUN
    market_dir = root / "outputs" / "v5_global_assets" / MARKET_RUN
    alloc_dir = root / "outputs" / "v5_3" / ALLOCATION_RUN

    univ = pd.read_csv(stock_dir / "signal_universe_audit.csv", parse_dates=["formation_date"])
    univ["year"] = univ["formation_date"].dt.year
    excl_cols = [c for c in univ.columns if c.startswith("exclude_")]
    univ_by_year = (
        univ.loc[univ["formation_date"].ge("2012-01-01")]
        .groupby("year", as_index=False)
        .agg(
            formations=("formation_date", "size"),
            mean_candidates=("candidates", "mean"),
            mean_eligible=("eligible", "mean"),
            min_eligible=("eligible", "min"),
            max_eligible=("eligible", "max"),
            **{f"mean_{c}": (c, "mean") for c in excl_cols},
        )
    )
    univ_by_year["eligible_share"] = univ_by_year["mean_eligible"] / univ_by_year["mean_candidates"]

    by_ind = pd.read_csv(stock_dir / "signal_universe_by_industry.csv", parse_dates=["formation_date"])
    ind_summary = (
        by_ind.loc[by_ind["formation_date"].ge("2012-01-01")]
        .groupby("index_code", as_index=False)
        .agg(
            formations=("formation_date", "size"),
            mean_candidates=("candidates", "mean"),
            mean_eligible=("eligible", "mean"),
            min_eligible=("eligible", "min"),
            max_eligible=("eligible", "max"),
        )
        .sort_values("mean_eligible", ascending=False)
        .reset_index(drop=True)
    )
    ind_summary["share_of_universe"] = ind_summary["mean_eligible"] / ind_summary["mean_eligible"].sum()

    # Global asset & currency descriptive summary on the V5.3 Shanghai calendar (2013-03-01 to 2026-09-17)
    from .common import load_allocation_context

    ctx = load_allocation_context(root)
    catalog = pd.read_csv(market_dir / "asset_catalog.csv")
    sample_levels = ctx.inputs.valuation_levels.loc[pd.Timestamp(ctx.manifest["funded_mark"]):].copy()

    asset_rows = []
    series_map = {col: sample_levels[col] for col in ("V5", "IVV", "BIL", "IEF", "GLD", "AQMIX") if col in sample_levels}
    series_map["USD_CNY"] = ctx.fx_levels.reindex(sample_levels.index)
    series_map["CNY_MMF_003003"] = ctx.mmf_wealth.reindex(sample_levels.index)

    for asset_id, lvl in series_map.items():
        r = lvl.pct_change().iloc[1:].dropna()
        wealth = float(lvl.iloc[-1] / lvl.iloc[0])
        cagr = wealth ** (252.0 / len(r)) - 1.0
        vol = float(r.std(ddof=1) * np.sqrt(252.0))
        sharpe = float(r.mean() * 252.0 / vol) if vol > 0 else np.nan
        mdd = float((lvl / lvl.cummax() - 1.0).min())
        cat_match = catalog.loc[catalog["asset_id"].eq(asset_id)] if "asset_id" in catalog.columns else pd.DataFrame()
        desc = str(cat_match["description"].iloc[0]) if len(cat_match) and "description" in cat_match else asset_id
        asset_rows.append({
            "asset_id": asset_id,
            "description": desc,
            "currency_basis": "CNY (spot-translated)" if asset_id != "V5" else "CNY (after-cost funded A-share sleeve)",
            "sessions": len(r),
            "cagr_cny": cagr,
            "annualized_vol_cny": vol,
            "sharpe_zero_rate": sharpe,
            "max_drawdown_cny": mdd,
            "skewness": float(r.skew()),
            "excess_kurtosis": float(r.kurt()),
        })
    global_assets_summary = pd.DataFrame(asset_rows)

    return {
        "universe_by_year": univ_by_year,
        "industry_distribution": ind_summary,
        "global_assets_summary": global_assets_summary,
    }


def build_factor_catalog(root: Path | None = None) -> pd.DataFrame:
    """Section 4.1: Complete factor dictionary merged with preprocessing coverage and RF admission frequency."""
    root = find_workspace_root(root)
    feat_dir = root / "feature_construction_output" / FEATURE_RUN
    stock_dir = root / "outputs" / "v5" / STOCK_RUN

    fdict = pd.read_csv(feat_dir / "feature_dictionary_v5_54.csv")
    prep = pd.read_csv(stock_dir / "models" / "preprocessing_audit.csv", parse_dates=["formation_date"])
    prep_eval = prep.loc[prep["formation_date"].between("2012-02-01", "2026-08-31")]
    cov = (
        prep_eval.groupby("factor", as_index=False)
        .agg(
            eval_formations=("formation_date", "size"),
            mean_eligible=("n_eligible", "mean"),
            mean_applicable=("n_applicable", "mean"),
            mean_observed=("n_observed", "mean"),
            mean_industry_imputed=("n_industry_median", "mean"),
            mean_structural_placeholder=("n_structural_placeholder", "mean"),
        )
        .rename(columns={"factor": "feature_id"})
    )
    cov["applicable_share"] = cov["mean_applicable"] / cov["mean_eligible"]
    cov["observed_among_applicable"] = np.where(
        cov["mean_applicable"] > 0, cov["mean_observed"] / cov["mean_applicable"], np.nan
    )

    sel_freq = pd.read_csv(stock_dir / "evaluation" / "feature_selection_frequency.csv")
    sel_rf = sel_freq.loc[sel_freq["arm"].eq("EXPANDED_RF_RF"), [
        "feature_id", "successful_fits", "admitted_fits", "selected_fits", "selection_frequency_when_admitted"
    ]].copy()

    catalog = (
        fdict[["feature_id", "name", "group", "formula", "applicability", "status"]]
        .merge(cov, on="feature_id", how="left")
        .merge(sel_rf, on="feature_id", how="left")
    )
    catalog["pool"] = np.where(
        catalog["feature_id"].isin(ORIGINAL_FACTORS),
        "Baseline 40 (F01-F40)",
        np.where(catalog["feature_id"].eq("F41"), "Excluded (F41)", "Expanded Accounting (+13, F42-F54)"),
    )
    catalog["group_label"] = catalog["group"].map(GROUP_DISPLAY).fillna(catalog["group"])
    return catalog


def run_section4_factor_study(
    root: Path | None = None,
    *,
    oos_split_date: str = "2020-01-01",
) -> dict[str, pd.DataFrame]:
    """Run Sections 4.2, 4.3, 4.4, and 5.1 across the archived V5 prepared/label/prediction panels.

    Requires a Parquet engine such as PyArrow in the active Python environment.
    """
    root = find_workspace_root(root)
    stock_dir = root / "outputs" / "v5" / STOCK_RUN
    models_dir = stock_dir / "models"

    catalog = build_factor_catalog(root)
    f_meta = catalog.set_index("feature_id")[["name", "group", "group_label", "pool"]]

    prepared_paths = _resolve_manifest_paths(root, models_dir / "prepared_panel_manifest.json")
    label_paths = _resolve_manifest_paths(root, models_dir / "labels_and_outcomes_manifest.json")
    rf_arms = ("ORIGINAL_RF2", "ORIGINAL_RF_RF", "EXPANDED_RF2", "EXPANDED_RF_RF")
    pred_paths = {
        arm: _resolve_manifest_paths(root, models_dir / "predictions" / arm / "manifest.json")
        for arm in rf_arms
    }

    ridge_manifest = root / "outputs" / "v5_further_evaluation" / "accounting" / "expanded_ridge_manifest.json"
    ridge_paths = _resolve_manifest_paths(root, ridge_manifest)

    pred_eval = pd.read_csv(stock_dir / "evaluation" / "predictive_by_formation.csv", parse_dates=["formation_date"])
    comparable_dates = sorted(
        pred_eval.loc[
            pred_eval["arm"].eq("EXPANDED_RF_RF") & pred_eval["rank_ic"].notna(),
            "formation_date",
        ].dt.normalize().unique()
    )
    comparable_set = set(comparable_dates)

    cohorts = pd.read_csv(models_dir / "label_cohort_quality.csv", parse_dates=["formation_date"])
    refits = (
        pd.read_csv(models_dir / "refit_audit.csv", parse_dates=["formation_date"])
        .query("arm == 'EXPANDED_RF_RF'")
        .set_index("formation_date")
    )

    all_dates = sorted(set(prepared_paths).intersection(label_paths))
    k_factors = len(ACTIVE_FACTORS)
    obs_cols = [f"{f}__observed" for f in ACTIVE_FACTORS]
    app_cols = [f"{f}__applicable" for f in ACTIVE_FACTORS]

    # Rolling per-month histories for causal composite construction & factor analytics
    monthly_obs_ic: dict[pd.Timestamp, np.ndarray] = {}
    monthly_obs_cnt: dict[pd.Timestamp, np.ndarray] = {}
    monthly_app_cnt: dict[pd.Timestamp, np.ndarray] = {}
    prev_ranks_df: pd.DataFrame | None = None

    factor_ic_rows = []
    factor_decile_rows = []
    factor_ar1_rows = []
    corr_sum = np.zeros((k_factors, k_factors), dtype=float)
    corr_months = 0

    signal_monthly_rows = []
    signal_decile_rows = []

    for dt in all_dates:
        prep = pd.read_parquet(
            prepared_paths[dt],
            columns=["formation_date", "ts_code", "index_code", *ACTIVE_FACTORS, *obs_cols, *app_cols],
        ).sort_values("ts_code").reset_index(drop=True)
        lbl = pd.read_parquet(
            label_paths[dt],
            columns=[
                "formation_date", "ts_code", "index_code",
                "forward_return", "label", "return_status", "is_outcome_assumption",
            ],
        ).sort_values("ts_code").reset_index(drop=True)

        if not prep["ts_code"].astype(str).equals(lbl["ts_code"].astype(str)):
            raise ValueError(f"Stock key mismatch between prepared features and labels at {dt.date()}.")

        x_mat = prep.loc[:, list(ACTIVE_FACTORS)].to_numpy(dtype=float)
        obs_mat = prep.loc[:, obs_cols].to_numpy(dtype=bool)
        app_mat = prep.loc[:, app_cols].to_numpy(dtype=bool)
        y_all = pd.to_numeric(lbl["forward_return"], errors="coerce").to_numpy(dtype=float)
        resolved = np.isfinite(y_all)

        monthly_obs_cnt[dt] = obs_mat.sum(axis=0)
        monthly_app_cnt[dt] = app_mat.sum(axis=0)

        # Cross-sectional percentile ranks on prepared features (used by linear/heuristic composites & corr)
        pct_ranks = pd.DataFrame(x_mat, columns=ACTIVE_FACTORS).rank(pct=True).to_numpy(dtype=float)

        # Observed-only univariate IC per factor for every month (needed for causal 24M training IC weights)
        obs_ics = np.full(k_factors, np.nan)
        if resolved.sum() >= 30:
            for j in range(k_factors):
                m_j = resolved & obs_mat[:, j]
                if m_j.sum() >= 30:
                    xj = x_mat[m_j, j]
                    yj = y_all[m_j]
                    if np.nanstd(xj) > 0 and np.nanstd(yj) > 0:
                        obs_ics[j] = spearmanr(xj, yj).statistic
        monthly_obs_ic[dt] = obs_ics

        # Factor rank autocorrelation AR(1) across consecutive months
        cur_ranks_df = pd.DataFrame(pct_ranks, index=prep["ts_code"], columns=ACTIVE_FACTORS)
        if prev_ranks_df is not None and dt in comparable_set:
            common_codes = cur_ranks_df.index.intersection(prev_ranks_df.index)
            if len(common_codes) >= 100:
                c_mat = cur_ranks_df.loc[common_codes].to_numpy()
                p_mat = prev_ranks_df.loc[common_codes].to_numpy()
                c_dm = c_mat - c_mat.mean(axis=0, keepdims=True)
                p_dm = p_mat - p_mat.mean(axis=0, keepdims=True)
                num = np.sum(c_dm * p_dm, axis=0)
                den = np.sqrt(np.sum(c_dm ** 2, axis=0) * np.sum(p_dm ** 2, axis=0))
                ar1 = np.divide(num, den, out=np.full(k_factors, np.nan), where=den > 0)
                for j, fid in enumerate(ACTIVE_FACTORS):
                    factor_ar1_rows.append({"formation_date": dt, "feature_id": fid, "rank_ar1": ar1[j]})
        prev_ranks_df = cur_ranks_df

        if dt not in comparable_set:
            continue

        # --- Evaluation formation (150 common formations) ---
        y_res = y_all[resolved]
        x_res = x_mat[resolved]
        obs_res = obs_mat[resolved]
        ind_res = prep.loc[resolved, "index_code"].to_numpy()
        exact_mask = resolved & lbl["return_status"].eq("exact_adjusted_open_proxy").to_numpy() & (
            ~lbl["is_outcome_assumption"].fillna(False).astype(bool).to_numpy()
        )

        # 1. Prepared global Rank IC & Within-Industry Rank IC across all 53 factors
        prep_ic_vec = _fast_rank_corr_matrix_vs_vector(x_res, y_res)
        df_ind = pd.DataFrame(x_res, columns=ACTIVE_FACTORS)
        df_ind["__y"] = y_res
        df_ind["__ind"] = ind_res
        ranked_within = df_ind.groupby("__ind")[list(ACTIVE_FACTORS) + ["__y"]].rank(method="average")
        demeaned_within = ranked_within - ranked_within.groupby(df_ind["__ind"]).transform("mean")
        wx = demeaned_within[list(ACTIVE_FACTORS)].to_numpy(dtype=float)
        wy = demeaned_within["__y"].to_numpy(dtype=float)
        w_den = np.sqrt(np.sum(wx ** 2, axis=0)) * float(np.sqrt(np.sum(wy ** 2)))
        within_ic_vec = np.divide(wx.T @ wy, w_den, out=np.full(k_factors, np.nan), where=w_den > 0)

        # 2. Per-factor observed univariate IC, deciles, and Top-30% minus Bottom-30% spread
        for j, fid in enumerate(ACTIVE_FACTORS):
            mj = obs_res[:, j]
            n_obs_j = int(mj.sum())
            d_means = np.full(10, np.nan)
            top30_spread = np.nan
            d10_d1 = np.nan
            mono = np.nan
            if n_obs_j >= 50:
                xj = x_res[mj, j]
                yj = y_res[mj]
                if np.unique(xj).size >= 5:
                    d_means = _decile_means_1d(xj, yj, n_bins=10)
                    d10_d1 = float(d_means[-1] - d_means[0])
                    mono = float(spearmanr(np.arange(1, 11), d_means).statistic)
                    ord_j = np.argsort(xj, kind="mergesort")
                    k30 = max(1, int(np.floor(0.30 * n_obs_j)))
                    top30_spread = float(yj[ord_j[-k30:]].mean() - yj[ord_j[:k30]].mean())
            factor_ic_rows.append({
                "formation_date": dt,
                "feature_id": fid,
                "n_resolved": int(resolved.sum()),
                "n_observed_resolved": n_obs_j,
                "observed_rank_ic": float(obs_ics[j]) if np.isfinite(obs_ics[j]) else np.nan,
                "prepared_rank_ic": float(prep_ic_vec[j]),
                "within_industry_rank_ic": float(within_ic_vec[j]),
                "d10_minus_d1_return": d10_d1,
                "top30_minus_bot30_return": top30_spread,
                "decile_monotonicity": mono,
            })
            for d_idx in range(10):
                factor_decile_rows.append({
                    "formation_date": dt,
                    "feature_id": fid,
                    "decile": d_idx + 1,
                    "mean_return": float(d_means[d_idx]),
                })

        # 3. 53x53 cross-sectional Spearman correlation matrix accumulation
        r_mat = np.corrcoef(pct_ranks[resolved].T)
        if np.isfinite(r_mat).all():
            corr_sum += r_mat
            corr_months += 1

        # 4. Multifactor Signal Integration & 5.1 Long-Short Asset Selection Diagnostics
        train_months = [pd.Timestamp(m).normalize() for m in json.loads(refits.loc[dt, "train_months_json"])]
        obs_tot = np.sum([monthly_obs_cnt[m] for m in train_months], axis=0)
        app_tot = np.sum([monthly_app_cnt[m] for m in train_months], axis=0)
        cov_vec = np.divide(obs_tot, app_tot, out=np.zeros(k_factors), where=app_tot > 0)
        admitted_53 = cov_vec >= 0.70
        admitted_40 = admitted_53 & np.isin(ACTIVE_FACTORS, ORIGINAL_FACTORS)

        train_ic_mat = np.vstack([monthly_obs_ic[m] for m in train_months])  # 24 x 53
        mean_train_ic = np.nanmean(train_ic_mat, axis=0)
        std_train_ic = np.nanstd(train_ic_mat, axis=0, ddof=1)
        signs = np.where(np.isfinite(mean_train_ic) & (mean_train_ic < 0), -1.0, 1.0)
        icir_w = np.divide(
            mean_train_ic,
            np.maximum(std_train_ic, 1e-4),
            out=np.zeros(k_factors),
            where=np.isfinite(mean_train_ic),
        )

        centered_ranks = pct_ranks - 0.5
        composite_scores: dict[str, np.ndarray] = {
            "UNSIGNED_EW_53": centered_ranks[:, admitted_53].mean(axis=1),
            "SIGNED_EW_40": (centered_ranks[:, admitted_40] * signs[admitted_40]).mean(axis=1),
            "SIGNED_EW_53": (centered_ranks[:, admitted_53] * signs[admitted_53]).mean(axis=1),
            "ICIR_WEIGHTED_53": centered_ranks[:, admitted_53] @ icir_w[admitted_53],
        }

        if dt in ridge_paths:
            r_df = pd.read_parquet(ridge_paths[dt], columns=["ts_code", "score"]).sort_values("ts_code")
            composite_scores["EXPANDED_RIDGE"] = r_df["score"].to_numpy(dtype=float)

        for arm in rf_arms:
            if dt in pred_paths[arm]:
                p_df = pd.read_parquet(pred_paths[arm][dt], columns=["ts_code", "score"]).sort_values("ts_code")
                composite_scores[arm] = p_df["score"].to_numpy(dtype=float)

        lbl_vec = lbl["label"].to_numpy()
        tail_mask = resolved & pd.notna(lbl_vec)
        y_tail = lbl_vec[tail_mask].astype(int) if tail_mask.sum() > 0 else np.empty(0, dtype=int)
        univ_mean = float(y_res.mean())

        for sig_name, s_vec in composite_scores.items():
            s_res = s_vec[resolved]
            g_ic = float(spearmanr(s_res, y_res).statistic)
            e_ic = (
                float(spearmanr(s_vec[exact_mask], y_all[exact_mask]).statistic)
                if exact_mask.sum() >= 30
                else np.nan
            )
            # Within-industry IC
            tmp_w = pd.DataFrame({"s": s_res, "y": y_res, "ind": ind_res})
            rw = tmp_w.groupby("ind")[["s", "y"]].rank(method="average")
            dw = rw - rw.groupby(tmp_w["ind"]).transform("mean")
            den_w = float(np.sqrt(np.sum(dw["s"] ** 2) * np.sum(dw["y"] ** 2)))
            w_ic = float((dw["s"] @ dw["y"]) / den_w) if den_w > 0 else np.nan

            t_auc = (
                float(roc_auc_score(y_tail, s_vec[tail_mask]))
                if len(y_tail) >= 20 and np.unique(y_tail).size == 2
                else np.nan
            )

            d_means = _decile_means_1d(s_res, y_res, n_bins=10)
            ord_s = np.argsort(s_res, kind="mergesort")
            k30 = max(1, int(np.floor(0.30 * len(s_res))))
            top30_ret = float(y_res[ord_s[-k30:]].mean())
            bot30_ret = float(y_res[ord_s[:k30]].mean())
            rest70_ret = float(y_res[ord_s[:-k30]].mean())

            # Top-120 with 18-per-industry cap (selected on full eligible universe, evaluated on resolved)
            sel_frame = pd.DataFrame({
                "ts_code": prep["ts_code"],
                "index_code": prep["index_code"],
                "score": s_vec,
                "y": y_all,
                "res": resolved,
            })
            chosen_idx = _select_industry_capped_top_k(sel_frame, "score", k=120, industry_cap=18)
            chosen_res = sel_frame.loc[chosen_idx]
            chosen_obs = chosen_res.loc[chosen_res["res"], "y"]
            top120_ret = float(chosen_obs.mean()) if len(chosen_obs) else np.nan

            signal_monthly_rows.append({
                "formation_date": dt,
                "signal": sig_name,
                "resolved_stocks": int(resolved.sum()),
                "rank_ic": g_ic,
                "within_industry_rank_ic": w_ic,
                "exact_open_rank_ic": e_ic,
                "tail_roc_auc": t_auc,
                "d1_return": float(d_means[0]),
                "d10_return": float(d_means[-1]),
                "d10_minus_d1": float(d_means[-1] - d_means[0]),
                "decile_monotonicity": float(spearmanr(np.arange(1, 11), d_means).statistic),
                "top30_minus_bot30": top30_ret - bot30_ret,
                "top30_minus_rest70": top30_ret - rest70_ret,
                "top120_capped_gross_return": top120_ret,
                "universe_gross_return": univ_mean,
                "top120_minus_universe": top120_ret - univ_mean,
            })
            for d_idx in range(10):
                signal_decile_rows.append({
                    "formation_date": dt,
                    "signal": sig_name,
                    "decile": d_idx + 1,
                    "mean_return": float(d_means[d_idx]),
                })

    factor_ic_monthly = pd.DataFrame(factor_ic_rows)
    factor_deciles_monthly = pd.DataFrame(factor_decile_rows)
    factor_ar1_df = pd.DataFrame(factor_ar1_rows)
    ar1_mean = factor_ar1_df.groupby("feature_id")["rank_ar1"].mean() if len(factor_ar1_df) else pd.Series(dtype=float)

    # Summarize 4.2 Individual Factor Performance (Full, IS, OOS)
    split_ts = pd.Timestamp(oos_split_date)
    factor_summaries = []
    for period_name, mask in (
        ("Full Sample (2012-2026)", pd.Series(True, index=factor_ic_monthly.index)),
        ("In-Sample (2012-2019)", factor_ic_monthly["formation_date"] < split_ts),
        ("Out-of-Sample (2020-2026)", factor_ic_monthly["formation_date"] >= split_ts),
    ):
        sub = factor_ic_monthly.loc[mask]
        rows_p = []
        for fid, grp in sub.groupby("feature_id", sort=True):
            ic_s = grp["observed_rank_ic"].dropna()
            mean_ic, se_ic, t_ic, p_ic = newey_west_tstat(ic_s, lags=3)
            ic_std = float(ic_s.std(ddof=1)) if len(ic_s) > 1 else np.nan
            icir_ann = float(mean_ic / ic_std * np.sqrt(12.0)) if ic_std and ic_std > 0 else np.nan
            ls_mean, _, ls_t, ls_p = newey_west_tstat(grp["d10_minus_d1_return"].dropna(), lags=3)
            t30_mean, _, t30_t, _ = newey_west_tstat(grp["top30_minus_bot30_return"].dropna(), lags=3)
            meta = f_meta.loc[fid]
            rows_p.append({
                "period": period_name,
                "feature_id": fid,
                "name": meta["name"],
                "group": meta["group_label"],
                "pool": meta["pool"],
                "formations": int(len(ic_s)),
                "mean_rank_ic": mean_ic,
                "ic_std": ic_std,
                "annualized_icir": icir_ann,
                "nw_tstat_ic": t_ic,
                "nw_pval_ic": p_ic,
                "ic_positive_share": float((ic_s > 0).mean()) if len(ic_s) else np.nan,
                "mean_prepared_ic": float(grp["prepared_rank_ic"].mean()),
                "mean_within_industry_ic": float(grp["within_industry_rank_ic"].mean()),
                "mean_d10_minus_d1": ls_mean,
                "nw_tstat_d10_d1": ls_t,
                "nw_pval_d10_d1": ls_p,
                "mean_top30_minus_bot30": t30_mean,
                "nw_tstat_top30_bot30": t30_t,
                "mean_decile_monotonicity": float(grp["decile_monotonicity"].mean()),
                "rank_autocorrelation_ar1": float(ar1_mean.get(fid, np.nan)),
            })
        df_p = pd.DataFrame(rows_p)
        df_p["bh_fdr_qval_ic"] = benjamini_hochberg_qvalues(df_p["nw_pval_ic"])
        df_p["significant_fdr_5pct"] = df_p["bh_fdr_qval_ic"] < 0.05
        factor_summaries.append(df_p)
    factor_performance_summary = pd.concat(factor_summaries, ignore_index=True)

    # 4.3 Correlation Matrix, VIF, PCA Effective Dimensionality, Redundant Pairs, RF1 Importance
    avg_corr = corr_sum / max(corr_months, 1)
    avg_corr = 0.5 * (avg_corr + avg_corr.T)
    np.fill_diagonal(avg_corr, 1.0)
    corr_df = pd.DataFrame(avg_corr, index=ACTIVE_FACTORS, columns=ACTIVE_FACTORS)

    reg_corr = avg_corr + np.eye(k_factors) * 1e-8
    vifs = np.diag(np.linalg.inv(reg_corr))
    eigvals = np.sort(np.linalg.eigvalsh(avg_corr))[::-1]
    eigvals = np.maximum(eigvals, 0.0)
    eig_shares = eigvals / eigvals.sum()
    cum_shares = np.cumsum(eig_shares)
    eff_rank_pr = float((eigvals.sum() ** 2) / np.sum(eigvals ** 2))
    pos_sh = eig_shares[eig_shares > 0]
    eff_rank_entropy = float(np.exp(-np.sum(pos_sh * np.log(pos_sh))))

    pca_spectrum = pd.DataFrame({
        "component": np.arange(1, k_factors + 1),
        "eigenvalue": eigvals,
        "variance_explained_share": eig_shares,
        "cumulative_variance_share": cum_shares,
        "kaiser_gt_1": eigvals > 1.0,
        "participation_ratio_effective_factors": eff_rank_pr,
        "entropy_effective_rank": eff_rank_entropy,
    })

    vif_table = pd.DataFrame({
        "feature_id": ACTIVE_FACTORS,
        "name": [f_meta.loc[f, "name"] for f in ACTIVE_FACTORS],
        "group": [f_meta.loc[f, "group_label"] for f in ACTIVE_FACTORS],
        "vif": vifs,
        "max_abs_pairwise_corr": [
            float(np.max(np.abs(np.delete(avg_corr[i], i)))) for i in range(k_factors)
        ],
    }).sort_values("vif", ascending=False).reset_index(drop=True)

    redundant_pairs = []
    for i in range(k_factors):
        for j in range(i + 1, k_factors):
            rho = float(avg_corr[i, j])
            if abs(rho) >= 0.65:
                fi, fj = ACTIVE_FACTORS[i], ACTIVE_FACTORS[j]
                redundant_pairs.append({
                    "factor_1": fi,
                    "name_1": f_meta.loc[fi, "name"],
                    "group_1": f_meta.loc[fi, "group_label"],
                    "factor_2": fj,
                    "name_2": f_meta.loc[fj, "name"],
                    "group_2": f_meta.loc[fj, "group_label"],
                    "mean_spearman_corr": rho,
                    "abs_corr": abs(rho),
                })
    redundant_pairs_df = (
        pd.DataFrame(redundant_pairs).sort_values("abs_corr", ascending=False).reset_index(drop=True)
        if redundant_pairs
        else pd.DataFrame(columns=["factor_1", "name_1", "factor_2", "name_2", "mean_spearman_corr", "abs_corr"])
    )

    # RF1 OOB Permutation Importance summary
    imp_path = models_dir / "feature_importance.parquet"
    rf1_importance_summary = pd.DataFrame()
    if imp_path.is_file():
        imp = pd.read_parquet(imp_path)
        imp_exp = imp.loc[imp["arm"].eq("EXPANDED_RF_RF")].copy()
        rf1_importance_summary = (
            imp_exp.groupby("factor", as_index=False)
            .agg(
                admitted_refits=("formation_date", "size"),
                selected_refits=("selected", "sum"),
                selection_rate=("selected", "mean"),
                mean_oob_auc_drop=("importance_mean", "mean"),
                median_selection_rank=("selection_rank", "median"),
            )
            .rename(columns={"factor": "feature_id"})
        )
        rf1_importance_summary["name"] = rf1_importance_summary["feature_id"].map(f_meta["name"])
        rf1_importance_summary["group"] = rf1_importance_summary["feature_id"].map(f_meta["group_label"])
        rf1_importance_summary = rf1_importance_summary.sort_values(
            "mean_oob_auc_drop", ascending=False
        ).reset_index(drop=True)

    # 4.4 & 5.1 Multifactor Signal Integration Summaries & Paired Tests
    signal_monthly = pd.DataFrame(signal_monthly_rows)
    signal_deciles = pd.DataFrame(signal_decile_rows)

    sig_summaries = []
    for period_name, mask in (
        ("Full Sample (2012-2026)", pd.Series(True, index=signal_monthly.index)),
        ("In-Sample (2012-2019)", signal_monthly["formation_date"] < split_ts),
        ("Out-of-Sample (2020-2026)", signal_monthly["formation_date"] >= split_ts),
    ):
        sub = signal_monthly.loc[mask]
        for sig, grp in sub.groupby("signal", sort=False):
            ic_m, _, ic_t, ic_p = newey_west_tstat(grp["rank_ic"], lags=3)
            ic_sd = float(grp["rank_ic"].std(ddof=1))
            d10_m, _, d10_t, d10_p = newey_west_tstat(grp["d10_minus_d1"], lags=3)
            d10_sd = float(grp["d10_minus_d1"].std(ddof=1))
            t30_m, _, t30_t, _ = newey_west_tstat(grp["top30_minus_bot30"], lags=3)
            b120_m, _, b120_t, b120_p = newey_west_tstat(grp["top120_minus_universe"], lags=3)
            sig_summaries.append({
                "period": period_name,
                "signal": sig,
                "label": SIGNAL_LABELS.get(sig, sig),
                "formations": len(grp),
                "mean_rank_ic": ic_m,
                "ic_std": ic_sd,
                "annualized_icir": float(ic_m / ic_sd * np.sqrt(12.0)) if ic_sd > 0 else np.nan,
                "nw_tstat_ic": ic_t,
                "nw_pval_ic": ic_p,
                "ic_positive_share": float((grp["rank_ic"] > 0).mean()),
                "mean_within_industry_ic": float(grp["within_industry_rank_ic"].mean()),
                "mean_exact_open_ic": float(grp["exact_open_rank_ic"].mean()),
                "mean_tail_roc_auc": float(grp["tail_roc_auc"].mean()),
                "mean_d10_minus_d1": d10_m,
                "annualized_d10_d1_sharpe": float(d10_m / d10_sd * np.sqrt(12.0)) if d10_sd > 0 else np.nan,
                "nw_tstat_d10_d1": d10_t,
                "nw_pval_d10_d1": d10_p,
                "mean_top30_minus_bot30": t30_m,
                "nw_tstat_top30_bot30": t30_t,
                "mean_decile_monotonicity": float(grp["decile_monotonicity"].mean()),
                "mean_top120_gross_return": float(grp["top120_capped_gross_return"].mean()),
                "mean_top120_minus_universe": b120_m,
                "nw_tstat_top120_excess": b120_t,
                "nw_pval_top120_excess": b120_p,
            })
    signal_integration_summary = pd.DataFrame(sig_summaries)

    # Decile profile summary for 4.4 / 5.1 plot
    signal_decile_summary = (
        signal_deciles.groupby(["signal", "decile"], as_index=False)
        .agg(formations=("formation_date", "size"), mean_monthly_return=("mean_return", "mean"))
    )

    # Paired tests of Proposed EXPANDED_RF_RF against every alternative integration signal
    contrast_rows = []
    for metric in ("rank_ic", "d10_minus_d1", "top120_minus_universe"):
        piv = signal_monthly.pivot(index="formation_date", columns="signal", values=metric).sort_index()
        if "EXPANDED_RF_RF" not in piv.columns:
            continue
        for comp in [c for c in piv.columns if c != "EXPANDED_RF_RF"]:
            diff = (piv["EXPANDED_RF_RF"] - piv[comp]).dropna()
            mean_d, se_d, t_d, p_d = newey_west_tstat(diff, lags=3)
            boot = circular_block_bootstrap_mean(diff, block_size=6, n_boot=10_000, seed=42)
            contrast_rows.append({
                "metric": metric,
                "strategy": "EXPANDED_RF_RF",
                "comparator": comp,
                "comparator_label": SIGNAL_LABELS.get(comp, comp),
                "paired_formations": len(diff),
                "mean_diff": mean_d,
                "nw_se": se_d,
                "nw_tstat": t_d,
                "nw_pval": p_d,
                "boot_ci95_low": boot["ci95_low"],
                "boot_ci95_high": boot["ci95_high"],
                "boot_pval": boot["boot_pval"],
                "win_rate": boot["positive_share"],
            })
    signal_paired_contrasts = pd.DataFrame(contrast_rows)
    if len(signal_paired_contrasts):
        for metric, idx in signal_paired_contrasts.groupby("metric").groups.items():
            signal_paired_contrasts.loc[idx, "holm_pval"] = holm_bonferroni_pvalues(
                signal_paired_contrasts.loc[idx, "nw_pval"]
            )

    return {
        "factor_catalog": catalog,
        "factor_ic_monthly": factor_ic_monthly,
        "factor_deciles_monthly": factor_deciles_monthly,
        "factor_performance_summary": factor_performance_summary,
        "factor_correlation_matrix": corr_df,
        "factor_vif": vif_table,
        "factor_pca_spectrum": pca_spectrum,
        "factor_redundant_pairs": redundant_pairs_df,
        "rf1_importance_summary": rf1_importance_summary,
        "signal_monthly": signal_monthly,
        "signal_integration_summary": signal_integration_summary,
        "signal_decile_summary": signal_decile_summary,
        "signal_paired_contrasts": signal_paired_contrasts,
    }


def plot_section4_figures(results: dict[str, pd.DataFrame], out_dir: Path) -> dict[str, Path]:
    """Generate publication figures for Sections 4.2, 4.3, 4.4, and 5.1."""
    set_publication_style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    # Figure 4.1: Top & Bottom Individual Factors by Rank IC & Newey-West t-statistic (Full vs OOS)
    full_f = (
        results["factor_performance_summary"]
        .query("period == 'Full Sample (2012-2026)'")
        .sort_values("mean_rank_ic", ascending=True)
    )
    oos_f = (
        results["factor_performance_summary"]
        .query("period == 'Out-of-Sample (2020-2026)'")
        .set_index("feature_id")["mean_rank_ic"]
    )
    extremes = pd.concat([full_f.head(10), full_f.tail(12)], ignore_index=True).drop_duplicates("feature_id")
    fig, ax = plt.subplots(figsize=(11.5, 6.8), layout="constrained")
    y_pos = np.arange(len(extremes))
    colors = ["#C04A3A" if v < 0 else "#1B5E5A" for v in extremes["mean_rank_ic"]]
    ax.barh(y_pos, extremes["mean_rank_ic"], color=colors, alpha=0.85, height=0.68, label="Full Sample (2012–2026)")
    ax.scatter(
        extremes["feature_id"].map(oos_f),
        y_pos,
        color="#D9822B",
        zorder=4,
        s=36,
        label="Out-of-Sample (2020–2026)",
    )
    ax.axvline(0.0, color="#334155", lw=0.9)
    labels = [f"{r.feature_id} · {r['name']} ({r['group']})" for _, r in extremes.iterrows()]
    ax.set_yticks(y_pos, labels=labels, fontsize=8.5)
    ax.set_xlabel("Mean Monthly Cross-Sectional Spearman Rank IC")
    ax.set_title("Section 4.2 · Strongest Positive and Negative Individual Alpha Factors (Full Sample vs. OOS)")
    ax.legend(loc="lower right", frameon=True)
    saved["fig_4_2_individual_factor_ic"] = save_figure(fig, out_dir / "fig_4_2_individual_factor_ic.png")
    plt.close(fig)

    # Figure 4.2: Clustered 53x53 Factor Correlation Heatmap + PCA Effective Rank Scree
    corr_df = results["factor_correlation_matrix"]
    pca = results["factor_pca_spectrum"]
    dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - np.clip(corr_df.to_numpy(), -1.0, 1.0))))
    np.fill_diagonal(dist, 0.0)
    order = leaves_list(linkage(squareform(dist, checks=False), method="average", optimal_ordering=True))
    ordered_corr = corr_df.iloc[order, order]

    fig, (ax_corr, ax_pca) = plt.subplots(
        1, 2, figsize=(13.5, 5.8), layout="constrained", gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    im = ax_corr.imshow(ordered_corr.to_numpy(), cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto")
    ticks = np.arange(0, len(ordered_corr), 3)
    ax_corr.set_xticks(ticks, labels=ordered_corr.columns[ticks], rotation=90, fontsize=7.5)
    ax_corr.set_yticks(ticks, labels=ordered_corr.index[ticks], fontsize=7.5)
    ax_corr.set_title("Clustered Cross-Sectional Spearman Correlation (53 Factors)")
    fig.colorbar(im, ax=ax_corr, fraction=0.045, pad=0.03, label="Mean Spearman ρ")

    ax_pca.bar(pca["component"].head(25), pca["variance_explained_share"].head(25), color="#25638A", alpha=0.82, label="Individual PC Share")
    ax2 = ax_pca.twinx()
    ax2.plot(pca["component"].head(25), pca["cumulative_variance_share"].head(25), color="#C04A3A", marker="o", ms=3.5, lw=1.8, label="Cumulative Share")
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2.spines["top"].set_visible(False)
    ax2.set_ylabel("Cumulative Variance Explained", color="#C04A3A")
    ax_pca.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax_pca.set_xlabel("Principal Component")
    ax_pca.set_ylabel("Eigenvalue Variance Share")
    eff_pr = pca["participation_ratio_effective_factors"].iloc[0]
    n_90 = int((pca["cumulative_variance_share"] < 0.90).sum() + 1)
    ax_pca.set_title(f"Eigenvalue Spectrum (Participation Effective Factors = {eff_pr:.1f}; 90% Var = {n_90} PCs)")
    saved["fig_4_3_correlation_and_pca"] = save_figure(fig, out_dir / "fig_4_3_correlation_and_pca.png")
    plt.close(fig)

    # Figure 4.3: Multifactor Signal Integration & 5.1 Long-Short Decile Spread Curves
    dec = results["signal_decile_summary"]
    sig_monthly = results["signal_monthly"]
    shown_signals = [
        ("SIGNED_EW_53", "Signed Equal-Weight (53)", "#647483", "--"),
        ("ICIR_WEIGHTED_53", "24M ICIR-Weighted (53)", "#B1802B", "-."),
        ("EXPANDED_RIDGE", "Walk-Forward Ridge (53)", "#25638A", "-"),
        ("ORIGINAL_RF_RF", "Baseline Screened RF (40)", "#71558B", "--"),
        ("EXPANDED_RF_RF", "Proposed Screened RF (53)", "#1B5E5A", "-"),
    ]
    fig, (ax_dec, ax_cum) = plt.subplots(1, 2, figsize=(13.2, 5.2), layout="constrained")
    for code, lbl, col, ls in shown_signals:
        sub_d = dec.loc[dec["signal"].eq(code)].sort_values("decile")
        if len(sub_d):
            ax_dec.plot(sub_d["decile"], sub_d["mean_monthly_return"], label=lbl, color=col, ls=ls, lw=1.9, marker="o", ms=4)
        sub_m = sig_monthly.loc[sig_monthly["signal"].eq(code)].sort_values("formation_date")
        if len(sub_m):
            cum_ic = sub_m["rank_ic"].cumsum()
            ax_cum.plot(sub_m["formation_date"], cum_ic, label=lbl, color=col, ls=ls, lw=1.8)

    ax_dec.set_xticks(range(1, 11), labels=[f"D{i}" for i in range(1, 11)])
    ax_dec.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax_dec.set_xlabel("Cross-Sectional Signal Decile (D1 = Short Tail, D10 = Long Tail)")
    ax_dec.set_ylabel("Mean Gross Monthly Forward Return")
    ax_dec.set_title("Section 4.4 & 5.1 · Monotonic Decile Return Profile")
    ax_dec.legend(loc="upper left", frameon=True)

    ax_cum.axvline(pd.Timestamp("2020-01-01"), color="#C04A3A", ls=":", lw=1.2, label="OOS Split (Jan 2020)")
    ax_cum.set_xlabel("Formation Date")
    ax_cum.set_ylabel("Cumulative Monthly Spearman Rank IC")
    ax_cum.set_title("Section 4.4 · Cumulative Rank IC Across Multifactor Integration Models")
    ax_cum.legend(loc="upper left", frameon=True)
    saved["fig_4_4_multifactor_integration"] = save_figure(fig, out_dir / "fig_4_4_multifactor_integration.png")
    plt.close(fig)

    return saved


def save_section4_outputs(
    section3_tables: dict[str, pd.DataFrame],
    section4_tables: dict[str, pd.DataFrame],
    out_dir: Path,
) -> None:
    """Persist all Section 3 & Section 4 CSVs and key LaTeX paper tables."""
    out_dir = Path(out_dir)
    tex_dir = out_dir / "latex_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in {**section3_tables, **section4_tables}.items():
        if name == "factor_correlation_matrix":
            frame.to_csv(out_dir / f"{name}.csv", index=True)
        else:
            frame.to_csv(out_dir / f"{name}.csv", index=False)

    # LaTeX ready compact tables for the paper
    top_factors = (
        section4_tables["factor_performance_summary"]
        .query("period == 'Full Sample (2012-2026)'")
        .sort_values("nw_tstat_ic", key=lambda s: s.abs(), ascending=False)
        .head(20)[[
            "feature_id", "name", "group", "mean_rank_ic", "annualized_icir",
            "nw_tstat_ic", "bh_fdr_qval_ic", "mean_d10_minus_d1",
        ]]
    )
    save_table_and_latex(
        top_factors,
        out_dir / "paper_table_4_2_top20_factors.csv",
        latex_path=tex_dir / "table_4_2_top20_factors.tex",
        caption="Individual Factor Predictability: Top 20 Factors by Absolute Newey-West IC t-Statistic",
        label="tab:individual_factors",
    )

    sig_full = (
        section4_tables["signal_integration_summary"]
        .query("period == 'Full Sample (2012-2026)'")[[
            "label", "mean_rank_ic", "annualized_icir", "nw_tstat_ic",
            "mean_tail_roc_auc", "mean_d10_minus_d1", "mean_top120_minus_universe",
        ]]
    )
    save_table_and_latex(
        sig_full,
        out_dir / "paper_table_4_4_signal_integration.csv",
        latex_path=tex_dir / "table_4_4_signal_integration.tex",
        caption="Multifactor Signal Integration and Long-Short Diagnostic Performance (150 Formations)",
        label="tab:signal_integration",
    )
