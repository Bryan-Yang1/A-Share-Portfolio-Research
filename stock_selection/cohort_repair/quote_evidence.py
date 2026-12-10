"""Trace the June 2015 label gaps to the frozen daily quote export."""
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from portfolio_execution.equity_simulator.core.cache import atomic_json
from evaluation.refit_diagnostics.cohort import _rebuild_june


_VENDOR_DOCUMENTATION = {
    "unadjusted_daily": "https://tushare.pro/document/1?doc_id=27",
    "suspensions": "https://tushare.pro/document/2?doc_id=214",
    "price_limits": "https://tushare.pro/document/2?doc_id=183",
    "exchange_calendar": "https://tushare.pro/document/1?doc_id=26",
}
DISCLOSURES = Path("research/v4_june_2015_disclosures.csv")


def _trace_endpoints(observations, source_files):
    evidence = observations.loc[observations.eligible_for_label].copy()
    dates = {side: evidence[f"{side}_date"].iloc[0].strftime("%Y%m%d") for side in ("entry", "exit")}
    raw = (pl.scan_parquet([str(path) for path in source_files], hive_partitioning=False)
           .filter(pl.col("trade_date").is_in(list(dates.values())))
           .select("ts_code", "trade_date", "open", "open_hfq", "vol")
           .collect().to_pandas())
    if raw.duplicated(["ts_code", "trade_date"]).any():
        raise ValueError("The June quote export has ambiguous stock and date identities")
    for side, date in dates.items():
        fields = {"open": f"{side}_source_open", "open_hfq": f"{side}_source_open_hfq",
                  "vol": f"{side}_source_volume"}
        source = raw.loc[raw.trade_date.eq(date), ["ts_code", *fields]].rename(columns=fields)
        source[f"{side}_source_row_present"] = True
        evidence = evidence.merge(source, how="left", left_on="stock_code", right_on="ts_code",
                                  validate="one_to_one").drop(columns="ts_code")
        evidence[f"{side}_source_row_present"] = evidence[f"{side}_source_row_present"].eq(True)
        for frozen, original in (("raw_open", "open"), ("open_hfq", "open_hfq"), ("volume", "volume")):
            frozen_values = evidence[f"{side}_{frozen}"].to_numpy(float)
            raw_values = evidence[f"{side}_source_{original}"].to_numpy(float)
            np.testing.assert_allclose(frozen_values, raw_values, atol=1e-8, rtol=1e-7, equal_nan=True)
    return evidence


def _formation_characteristics(evidence, data):
    calendar = pd.DatetimeIndex(data["calendar"])
    stock_axis = pd.Index(data["codes"].astype(str))
    positions = stock_axis.get_indexer(evidence["stock_code"])
    if (positions < 0).any():
        raise AssertionError("Missing stock in the frozen market axis")
    formation = calendar.get_loc(pd.Timestamp("2015-06-30"))
    prior_peak = calendar.get_loc(pd.Timestamp("2015-06-12"))
    market = data["market"]
    evidence["formation_adv_cny"] = market["adv_cny"][formation, positions]
    close_from, close_to = market["close_hfq_exact"][[prior_peak, formation]][:, positions]
    exact = (close_from > 0) & (close_to > 0) & np.isfinite(close_from) & np.isfinite(close_to)
    evidence["june_12_to_30_exact_close_return"] = np.divide(
        close_to, close_from, out=np.full(len(evidence), np.nan), where=exact,
    ) - 1
    rows = []
    for field in ("market_cap_cny", "formation_adv_cny", "june_12_to_30_exact_close_return"):
        values = evidence[field].where(np.isfinite(evidence[field]))
        bands = pd.qcut(values, 5, duplicates="drop").astype("string").fillna("missing_characteristic")
        for band, group in evidence.groupby(bands, sort=False):
            rows.append({"characteristic": field, "band": band, "eligible_stocks": len(group),
                         "median": values.loc[group.index].median(),
                         "unresolved_outcomes": int((~group.outcome_available).sum()),
                         "unresolved_fraction": float((~group.outcome_available).mean())})
    return pd.DataFrame(rows)


def write_june_evidence(inputs, cfg, folder):
    observations, summary, reasons, industries, endpoints = _rebuild_june(inputs, cfg, inputs["cohorts"])
    root = Path(cfg["paths"]["workspace"])
    files = sorted((root / cfg["paths"]["stock_prices"] / "year=2015").glob("*.parquet"))
    if not files:
        raise FileNotFoundError("Missing frozen 2015 stock quote partition")
    evidence = _trace_endpoints(observations, files)
    characteristics = _formation_characteristics(evidence, inputs["data"])
    unresolved = evidence.loc[~evidence.outcome_available].copy()
    unresolved["gap_side"] = np.where(unresolved.entry_open_available, "exit", "entry")
    unresolved["endpoint_date"] = unresolved.entry_date.where(unresolved.gap_side.eq("entry"),
                                                              unresolved.exit_date).dt.normalize()
    unresolved["gap_source_row_present"] = np.where(
        unresolved.entry_open_available, unresolved.exit_source_row_present, unresolved.entry_source_row_present,
    )
    disclosures = pd.read_csv(root / DISCLOSURES, parse_dates=["endpoint_date", "published_date"])
    keys = ["stock_code", "gap_side", "endpoint_date"]
    unresolved = unresolved.merge(disclosures, on=keys, how="left", validate="one_to_one")
    if unresolved.source_url.notna().sum() != len(disclosures):
        raise AssertionError("A historical disclosure does not match an unresolved quote endpoint")
    evidence.to_csv(folder / "2015_06_cohort_quote_evidence.csv", index=False)
    unresolved.to_csv(folder / "2015_06_unresolved_quote_endpoints.csv", index=False)
    characteristics.to_csv(folder / "2015_06_characteristic_missingness.csv", index=False)
    reasons.to_csv(folder / "2015_06_missing_outcome_reasons.csv", index=False)
    industries.to_csv(folder / "2015_06_industry_missingness.csv")
    endpoints.to_csv(folder / "2015_06_endpoint_missingness.csv", index=False)
    atomic_json(folder / "2015_06_evidence_summary.json", {
        **summary,
        "quote_export_paths": [str(path) for path in files],
        "market_map_to_quote_export_verified": True,
        "unresolved_endpoints_absent_from_quote_export": int((~unresolved.gap_source_row_present).sum()),
        "suspension_disclosures_matching_unresolved_endpoints": int(unresolved.source_url.notna().sum()),
        "external_quote_verification": "pending_dated_suspension_limit_terminal_and_vendor_records",
        "vendor_documentation": _VENDOR_DOCUMENTATION,
    })
