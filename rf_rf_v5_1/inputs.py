"""Load saved V5 returns and align foreign closing observations in CNY."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


CORE_ASSETS = ("IVV", "BIL", "IEF", "GLD")
SUPPLEMENTAL_ASSETS = ("URTH", "AQMIX")
ASSET_LABELS = {
    "V5": "V5 alone",
    "CNY_CASH": "CNY cash",
    "IVV": "S&P 500 (IVV)",
    "BIL": "U.S. T-bills (BIL)",
    "IEF": "U.S. 7–10Y Treasuries (IEF)",
    "GLD": "Gold (GLD)",
    "URTH": "Developed equities (URTH)",
    "AQMIX": "Managed futures (AQMIX)",
}


@dataclass(frozen=True)
class AllocationInputs:
    levels: pd.DataFrame
    observations: pd.DataFrame
    rebalance_dates: pd.DatetimeIndex
    source_files: tuple[Path, ...]


def _calendar(path):
    frame = pd.read_csv(path, usecols=["date", "close_time_utc"])
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["close_time_utc"] = pd.to_datetime(frame["close_time_utc"], utc=True, errors="raise")
    if frame.isna().any().any() or not frame["date"].is_monotonic_increasing:
        raise ValueError(f"Calendar dates and close timestamps must be valid and ordered: {path}")
    return frame.set_index("date", verify_integrity=True)["close_time_utc"]


def _v5_levels(path, calendar, v5_arm):
    frame = pd.read_csv(path, usecols=["trade_date", "arm", "net_return", "net_nav_index"])
    frame = frame.loc[frame["arm"].eq(v5_arm)].copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="raise")
    frame = frame.set_index("trade_date", verify_integrity=True).sort_index()
    if frame.empty or frame.index.hasnans:
        raise ValueError(f"No valid archived returns for V5 arm {v5_arm}")
    values = frame[["net_return", "net_nav_index"]].apply(pd.to_numeric, errors="raise")
    returns = values["net_return"]
    nav = values["net_nav_index"]
    if not np.isfinite(values.to_numpy()).all() or (returns <= -1.0).any():
        raise ValueError(f"Invalid archived NAV or returns for V5 arm {v5_arm}")
    if not np.allclose((1.0 + returns).cumprod(), nav, rtol=1e-10, atol=1e-10):
        raise ValueError("The saved V5 NAV does not reconcile to its saved daily returns")

    start, end = frame.index[0], frame.index[-1]
    if not frame.index.equals(calendar.loc[start:end].index):
        raise ValueError("V5 return dates must match the corresponding Shanghai exchange sessions")
    preceding_sessions = calendar.index[calendar.index < start]
    if preceding_sessions.empty:
        raise ValueError("The Shanghai calendar must include the session before V5's first return")
    origin = pd.Series([1.0], index=preceding_sessions[-1:])
    return pd.concat([origin, nav]).rename("V5").rename_axis("date")


def _read_observations(path, asset, currency):
    frame = pd.read_csv(
        path, usecols=["asset_id", "date", "level", "currency", "observation_time_utc"],
    )
    if frame.empty or not frame["asset_id"].eq(asset).all() or not frame["currency"].eq(currency).all():
        raise ValueError(f"Unexpected asset or currency in {path}")
    frame = frame.loc[frame["level"].notna()].copy()
    frame["level"] = pd.to_numeric(frame["level"], errors="raise")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["observation_time_utc"] = pd.to_datetime(
        frame["observation_time_utc"], errors="raise", utc=True,
    ).astype("datetime64[ns, UTC]")
    if (
        frame.empty
        or frame.isna().any().any()
        or frame["date"].duplicated().any()
        or frame["observation_time_utc"].duplicated().any()
        or not np.isfinite(frame["level"]).all()
        or (frame["level"] <= 0.0).any()
    ):
        raise ValueError(f"Expected unique, timed and positive observations for {asset}")
    if asset == "USD_CNY" and not frame["level"].between(3.0, 12.0).all():
        raise ValueError("USD_CNY must be quoted in CNY per USD")
    return frame[["date", "level", "observation_time_utc"]].sort_values("observation_time_utc")


def _align(marks, observations, asset, max_age_days):
    aligned = pd.merge_asof(
        marks,
        observations.rename(columns={"date": "source_date"}),
        left_on="valuation_time_utc",
        right_on="observation_time_utc",
        direction="backward",
        tolerance=pd.Timedelta(days=max_age_days),
    )
    missing = aligned.loc[aligned["level"].isna(), "date"]
    if not missing.empty:
        examples = ", ".join(missing.dt.strftime("%Y-%m-%d").head(5))
        raise ValueError(f"{asset} has {len(missing)} missing or stale marks, including {examples}")
    aligned.insert(0, "asset", asset)
    aligned["age_days"] = (
        (aligned["valuation_time_utc"] - aligned["observation_time_utc"]) / pd.Timedelta(days=1)
    )
    return aligned


def load_inputs(
    market_run: Path,
    v5_arm: str,
    assets: tuple[str, ...],
    *,
    mark_clock: str = "shanghai_close",
    max_age_days: int = 7,
) -> AllocationInputs:
    """Build each Shanghai session's marked sleeve levels, with no backward fill.

    The main clock uses the most recent price and FX fixing observed at Shanghai
    close. The UTC day-end clock is a valuation sensitivity applied after the
    same-date U.S. session has closed.
    """
    if mark_clock not in {"shanghai_close", "utc_day_end"}:
        raise ValueError(f"Unknown valuation clock {mark_clock}")
    if not assets or len(set(assets)) != len(assets) or {"V5", "CNY_CASH", "USD_CNY"} & set(assets):
        raise ValueError("Assets must be unique USD overlay identifiers")

    market_run = Path(market_run)
    calendar_path = market_run / "calendar_XSHG.csv"
    v5_path = market_run / "v5_cny_daily.csv"
    series_dir = market_run / "series"
    fx_path = series_dir / "USD_CNY.csv"
    calendar = _calendar(calendar_path)
    v5 = _v5_levels(v5_path, calendar, v5_arm)
    dates = v5.index
    if mark_clock == "shanghai_close":
        valuation_times = calendar.reindex(dates).astype("datetime64[ns, UTC]")
    else:
        valuation_times = dates.tz_localize("UTC") + pd.Timedelta(hours=23, minutes=59)
    marks = pd.DataFrame({"date": dates, "valuation_time_utc": np.asarray(valuation_times)})
    marks["valuation_time_utc"] = pd.to_datetime(marks["valuation_time_utc"], utc=True).astype(
        "datetime64[ns, UTC]"
    )

    fx = _align(marks, _read_observations(fx_path, "USD_CNY", "CNY/USD"), "USD_CNY", max_age_days)
    fx_levels = fx.set_index("date")["level"]
    levels = v5.to_frame().assign(CNY_CASH=1.0)
    all_observations = [fx]
    source_files = [calendar_path, v5_path, fx_path]
    for asset in assets:
        path = series_dir / f"{asset}.csv"
        observation = _align(marks, _read_observations(path, asset, "USD"), asset, max_age_days)
        levels[asset] = observation.set_index("date")["level"] * fx_levels
        all_observations.append(observation)
        source_files.append(path)

    # Rebalance on the last Shanghai session of each observed month with a
    # subsequent session in the sample. Exclude the initial funding and final marks.
    month_ends = calendar.index.to_series().groupby(calendar.index.to_period("M")).max()
    rebalance_dates = pd.DatetimeIndex(month_ends.to_numpy()).intersection(dates[1:-1])

    return AllocationInputs(
        levels=levels,
        observations=pd.concat(all_observations, ignore_index=True),
        rebalance_dates=rebalance_dates,
        source_files=tuple(source_files),
    )
