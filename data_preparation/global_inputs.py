"""Separate decision data from historical CNY valuation marks."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from data_preparation.mark_alignment import _calendar, _read_observations, load_inputs


ASSETS = ("IVV", "BIL", "IEF", "GLD", "AQMIX")


@dataclass(frozen=True)
class DecisionInputs:
    valuation_levels: pd.DataFrame
    decision_usd: pd.DataFrame
    decision_cny: pd.DataFrame
    schedule: pd.DataFrame
    observation_audit: pd.DataFrame
    fx_audit: pd.DataFrame
    source_files: tuple[Path, ...]


def _decision_schedule(base, shanghai_close, nyse_close):
    signal_dates = base.rebalance_dates.insert(0, base.levels.index[0])
    rows = []
    for date in signal_dates:
        signal_cutoff = shanghai_close.loc[date]
        next_us = nyse_close.searchsorted(signal_cutoff, side="right")
        if next_us == len(nyse_close):
            break
        implementation_us_close = nyse_close.iloc[next_us]
        next_sh = shanghai_close.searchsorted(implementation_us_close, side="right")
        if next_sh == len(shanghai_close):
            break
        rows.append({
            "signal_date": date,
            "signal_cutoff_utc": signal_cutoff,
            "next_nyse_close_utc": implementation_us_close,
            "execution_date": shanghai_close.index[next_sh],
            "execution_mark_utc": shanghai_close.iloc[next_sh],
        })
    if not rows:
        raise ValueError("The sample has no eligible paired monthly decision and implementation marks.")
    schedule = pd.DataFrame.from_records(rows)
    if schedule["execution_date"].duplicated().any():
        raise ValueError("Two monthly signals map to the same implementation mark.")
    return schedule


def _decision_usd(base, market_run, marks, nyse_close):
    observations = base.observations.loc[base.observations["asset"].isin(ASSETS)].copy()
    observations["assumed_available_at_utc"] = observations["observation_time_utc"]
    observations["valuation_time_utc"] = observations["valuation_time_utc"].astype("datetime64[ns, UTC]")

    # Allow one additional U.S. session for AQMIX NAV publication.
    nav_history = _read_observations(market_run / "series" / "AQMIX.csv", "AQMIX", "USD")
    next_session = nyse_close.searchsorted(nav_history["observation_time_utc"], side="right")
    available = next_session < len(nyse_close)
    nav_history = nav_history.loc[available].rename(columns={"date": "source_date"}).copy()
    nav_history["assumed_available_at_utc"] = nyse_close.iloc[next_session[available]].array
    nav_marks = pd.merge_asof(
        marks,
        nav_history,
        left_on="valuation_time_utc",
        right_on="assumed_available_at_utc",
        direction="backward",
        tolerance=pd.Timedelta(days=7),
    )
    if nav_marks["level"].isna().any():
        raise ValueError("AQMIX has an unavailable or stale publication-adjusted decision mark.")
    nav_marks["asset"] = "AQMIX"
    nav_marks["age_days"] = (
        (nav_marks["valuation_time_utc"] - nav_marks["observation_time_utc"]) / pd.Timedelta(days=1)
    )
    observations = pd.concat(
        [observations.loc[observations["asset"].ne("AQMIX")], nav_marks],
        ignore_index=True,
    ).sort_values(["date", "asset"], ignore_index=True)
    if (
        observations["assumed_available_at_utc"].isna().any()
        or observations["assumed_available_at_utc"].gt(observations["valuation_time_utc"]).any()
    ):
        raise ValueError("A USD decision input was unavailable at its decision mark.")
    levels = observations.pivot(index="date", columns="asset", values="level").reindex(columns=ASSETS)
    return levels, observations


def _align_decision_fx(parity, marks):
    fields = ["date", "cny_per_usd", "available_at_utc", "source"]
    fx = parity[fields].copy().rename(columns={"date": "fx_date"})
    fx["fx_date"] = pd.to_datetime(fx["fx_date"], errors="raise").astype("datetime64[ns]")
    fx["available_at_utc"] = pd.to_datetime(fx["available_at_utc"], utc=True, errors="raise").astype(
        "datetime64[ns, UTC]"
    )
    fx["cny_per_usd"] = pd.to_numeric(fx["cny_per_usd"], errors="raise")
    if (
        fx.isna().any().any()
        or fx["fx_date"].duplicated().any()
        or fx["available_at_utc"].duplicated().any()
        or not fx["cny_per_usd"].between(3, 12).all()
    ):
        raise ValueError("Decision FX must contain unique, positive CNY-per-USD rates with publication times.")
    aligned = pd.merge_asof(
        marks, fx.sort_values("available_at_utc"),
        left_on="valuation_time_utc", right_on="available_at_utc", direction="backward",
        tolerance=pd.Timedelta(days=7),
    )
    missing = aligned.loc[aligned["cny_per_usd"].isna(), "date"]
    if len(missing):
        examples = ", ".join(missing.dt.strftime("%Y-%m-%d").head())
        raise ValueError(f"Decision FX has no fresh published rate on {len(missing)} dates, including {examples}.")
    aligned["same_day_rate"] = aligned["date"].eq(aligned["fx_date"])
    aligned["age_days"] = (
        (aligned["valuation_time_utc"] - aligned["available_at_utc"]) / pd.Timedelta(days=1)
    )
    return aligned


def prepare_inputs(market_run: Path, v5_arm: str, parity: pd.DataFrame) -> DecisionInputs:
    """Prepare point-in-time USD/CNY decisions and a common historical valuation calendar."""
    market_run = Path(market_run)
    base = load_inputs(market_run, v5_arm, ASSETS)
    shanghai_path = market_run / "calendar_XSHG.csv"
    nyse_path = market_run / "calendar_XNYS.csv"
    shanghai_close = _calendar(shanghai_path).reindex(base.levels.index).astype("datetime64[ns, UTC]")
    nyse_close = _calendar(nyse_path).astype("datetime64[ns, UTC]")
    marks = shanghai_close.rename("valuation_time_utc").rename_axis("date").reset_index()
    decision_usd, observation_audit = _decision_usd(base, market_run, marks, nyse_close)
    fx_audit = _align_decision_fx(parity, marks)
    decision_cny = decision_usd.mul(fx_audit.set_index("date")["cny_per_usd"], axis=0)
    decision_cny["CNY_CASH"] = 1.0
    schedule = _decision_schedule(base, shanghai_close, nyse_close)
    if (
        decision_cny.isna().any().any()
        or not decision_usd.index.equals(base.levels.index)
        or not decision_cny.index.equals(base.levels.index)
    ):
        raise ValueError("Decision price history does not cover every Shanghai valuation.")
    return DecisionInputs(
        valuation_levels=base.levels,
        decision_usd=decision_usd,
        decision_cny=decision_cny,
        schedule=schedule,
        observation_audit=observation_audit,
        fx_audit=fx_audit,
        source_files=(*base.source_files, nyse_path),
    )
