"""Official SAFE/CFETS USD/CNY central parity for decision-time signals."""

from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


SAFE_ARCHIVE_PAGE = "https://www.safe.gov.cn/safe/2020/1218/17833.html"
SAFE_ARCHIVE_URL = (
    "https://www.safe.gov.cn/safe/file/file/20260106/0f147e5357eb4c12a6406fc575cc21e8.xlsx"
)
SAFE_QUERY_URL = "https://www.safe.gov.cn/AppStructured/hlw/RMBQuery.do"
CFETS_PUBLICATION_PAGE = "https://www.chinamoney.com.cn/english/bmkcpr/"
HISTORICAL_PUBLICATION_PAGE = "https://www.safe.gov.cn/safe/2012/0105/5709.html"
SAFE_ARCHIVE_FILENAME = "sw_v52_safe_parity_1994_2025.xlsx"
ARCHIVE_END = pd.Timestamp("2025-12-31")
FIRST_DOCUMENTED_FIXING = pd.Timestamp("2006-01-04")


def _download(request: Request) -> bytes:
    with urlopen(request, timeout=30) as response:
        return response.read()


def _write_snapshot(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(payload)
        temporary_path = Path(temporary.name)
    temporary_path.replace(path)


def _normalize_quote_table(table: pd.DataFrame, source: str) -> pd.DataFrame:
    table = table.loc[:, ["日期", "美元"]].copy()
    date = pd.to_datetime(table["日期"], format="%Y-%m-%d", errors="raise")
    cny_per_usd = pd.to_numeric(table["美元"], errors="raise") / 100
    if date.empty or date.isna().any() or date.duplicated().any():
        raise ValueError(f"Missing or duplicate USD/CNY parity dates from {source}.")
    if not cny_per_usd.between(4, 10).all():
        raise ValueError(f"Invalid USD/CNY parity rates or quotation units from {source}.")
    return pd.DataFrame({"date": date, "cny_per_usd": cny_per_usd, "source": source})


def _archive_quotes(cache_dir: Path) -> pd.DataFrame:
    path = cache_dir / SAFE_ARCHIVE_FILENAME
    cached = path.is_file()
    payload = path.read_bytes() if cached else _download(Request(SAFE_ARCHIVE_URL))
    table = pd.read_excel(BytesIO(payload), usecols=["日期", "美元"], engine="openpyxl")
    quotes = _normalize_quote_table(table, SAFE_ARCHIVE_URL)
    if quotes["date"].max() != ARCHIVE_END:
        raise ValueError("SAFE historical workbook does not end on December 31, 2025.")
    if not cached:
        _write_snapshot(path, payload)
    return quotes


def _query_quotes(cache_dir: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    start_text, end_text = str(start.date()), str(end.date())
    path = cache_dir / f"sw_v52_safe_parity_{start_text}_{end_text}.html"
    cached = path.is_file()
    request = Request(
        SAFE_QUERY_URL,
        data=urlencode({"startDate": start_text, "endDate": end_text, "queryYN": "true"}).encode(),
        headers={"Referer": SAFE_QUERY_URL},
    )
    payload = path.read_bytes() if cached else _download(request)
    tables = pd.read_html(BytesIO(payload), attrs={"id": "InfoTable"}, encoding="utf-8")
    if len(tables) != 1:
        raise ValueError(f"Expected one SAFE parity table for {start_text} through {end_text}.")
    quotes = _normalize_quote_table(tables[0], SAFE_QUERY_URL)
    dates = quotes["date"]
    if not dates.between(start, end).all():
        raise ValueError(f"SAFE returned dates outside its requested range {start_text} through {end_text}.")
    if not cached:
        _write_snapshot(path, payload)
    return quotes


def load_cny_parity(start, end, cache_dir) -> pd.DataFrame:
    """Load daily official parity and its scheduled 09:15 Shanghai timestamp.

    SAFE expresses the USD column as CNY per 100 USD. This function converts
    to CNY per USD and leaves unmatched dates absent for backward as-of joins.
    The 09:15 publication convention is documented by PBOC and CFETS. The
    parity is a time-appropriate benchmark for signals, not a tradable FX quote.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if pd.isna(start) or pd.isna(end) or start.tz is not None or end.tz is not None:
        raise ValueError("Parity date range must be increasing, valid, and timezone-naive.")
    start, end = start.normalize(), end.normalize()
    if start > end:
        raise ValueError("Parity date range must be increasing, valid, and timezone-naive.")
    if start < FIRST_DOCUMENTED_FIXING:
        raise ValueError("The documented daily CFETS publication convention begins January 4, 2006.")

    cache_dir = Path(cache_dir)
    frames = [_archive_quotes(cache_dir)] if start <= ARCHIVE_END else []
    current_start = max(start, ARCHIVE_END + pd.Timedelta(days=1))
    for year in range(current_start.year, end.year + 1):
        query_start = max(current_start, pd.Timestamp(year=year, month=1, day=1))
        query_end = min(end, pd.Timestamp(year=year, month=12, day=31))
        frames.append(_query_quotes(cache_dir, query_start, query_end))

    quotes = pd.concat(frames, ignore_index=True)
    quotes = quotes.loc[quotes["date"].between(start, end)].sort_values("date").reset_index(drop=True)
    dates = quotes["date"]
    if dates.empty or dates.duplicated().any():
        raise ValueError("The requested USD/CNY parity sample has missing or duplicate coverage.")
    if dates.min() - start > pd.Timedelta(days=10) or end - dates.max() > pd.Timedelta(days=10):
        raise ValueError("The USD/CNY parity sample is stale or truncated at a requested boundary.")
    quotes["available_at_utc"] = (
        (dates + pd.Timedelta(hours=9, minutes=15)).dt.tz_localize("Asia/Shanghai").dt.tz_convert("UTC")
    )
    return quotes.loc[:, ["date", "cny_per_usd", "available_at_utc", "source"]]
