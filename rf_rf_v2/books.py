"""Small, explicit reads of a disk-partitioned daily reference portfolio.

The book contains intended adjusted-return-unit portfolio weights. It is not an
execution ledger. A single monthly partition is cached, never the full history.
"""
from __future__ import annotations

from pathlib import Path
import os
import uuid

import pandas as pd
import polars as pl


BOOK_COLUMNS = ('signal_date', 'ts_code', 'index_code', 'reference_weight')
BOOK_SCHEMA = {
    'signal_date': 'datetime64[ns]', 'ts_code': 'string',
    'index_code': 'string', 'reference_weight': 'float64',
}


def book_frame(records=()):
    """Apply the same Parquet schema to populated and all-cash months."""
    frame = pd.DataFrame.from_records(records, columns=BOOK_COLUMNS)
    for column, dtype in BOOK_SCHEMA.items():
        frame[column] = frame[column].astype(dtype)
    return frame


def write_book_month(directory, period, frame):
    """Atomically write one calendar month without Hive schema collisions."""
    period = pd.Period(period, freq='M')
    folder = Path(directory) / f'year={period.year:04d}' / f'month={period.month:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / 'part.parquet'
    temporary = folder / ('part.parquet.tmp-' + uuid.uuid4().hex)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


class DailyBook:
    """Metadata-only book with explicit date reads and a one-month cache.

    ``signal_dates`` also records all-cash dates, which have no security rows.
    A request outside that calendar raises instead of silently returning cash.
    """

    def __init__(self, paths, row_counts, columns=None, signal_dates=None, attrs=None):
        self.paths = {
            pd.Period(month, freq='M'): str(Path(path).resolve())
            for month, path in paths.items()
        }
        self.row_counts = {
            pd.Period(month, freq='M'): int(count) for month, count in row_counts.items()
        }
        if set(self.paths) != set(self.row_counts):
            raise ValueError('DailyBook paths and row counts must describe identical months')
        if any(count < 0 for count in self.row_counts.values()):
            raise ValueError('DailyBook row counts cannot be negative')
        self.columns = pd.Index(BOOK_COLUMNS if columns is None else columns)
        if not set(BOOK_COLUMNS).issubset(self.columns):
            raise ValueError(f'DailyBook requires columns {BOOK_COLUMNS}')
        self.signal_dates = (
            None if signal_dates is None
            else pd.DatetimeIndex(pd.to_datetime(list(signal_dates))).normalize().sort_values()
        )
        if self.signal_dates is not None:
            if self.signal_dates.hasnans or self.signal_dates.has_duplicates:
                raise ValueError('DailyBook signal dates must be nonnull and unique')
            if not set(self.signal_dates.to_period('M')).issubset(self.paths):
                raise ValueError('Every signal date requires a monthly book partition')
        self.attrs = {} if attrs is None else dict(attrs)
        self._cached_month = None
        self._cached_frame = None

    @property
    def months(self):
        return pd.PeriodIndex(sorted(self.paths), freq='M', name='month')

    @property
    def empty(self):
        return len(self) == 0

    def __len__(self):
        return sum(self.row_counts.values())

    def _load_month(self, month):
        period = pd.Period(month, freq='M')
        if period not in self.paths:
            raise KeyError(f'No reference book partition for {period}')
        if period != self._cached_month:
            frame = pd.read_parquet(self.paths[period])
            if len(frame) != self.row_counts[period]:
                raise RuntimeError(f'Reference book row count changed: {self.paths[period]}')
            missing = set(self.columns).difference(frame.columns)
            if missing:
                raise ValueError(f'Reference book partition lacks {sorted(missing)}')
            frame['signal_date'] = pd.to_datetime(frame['signal_date']).dt.normalize()
            if (frame['signal_date'].dt.to_period('M') != period).any():
                raise ValueError(f'Reference book rows belong to another month: {period}')
            if frame.duplicated(['signal_date', 'ts_code']).any():
                raise ValueError(f'Duplicate reference holdings in {period}')
            self._cached_month = period
            self._cached_frame = frame
        return self._cached_frame

    def read(self, signal_date, columns=None):
        """Read one signal close; an all-cash date returns a typed empty frame."""
        if signal_date is None:
            raise ValueError('Choose one explicit reference signal date')
        date = pd.Timestamp(signal_date).normalize()
        if self.signal_dates is not None and date not in self.signal_dates:
            raise KeyError(f'No reference signal close on {date:%Y-%m-%d}')
        selected = list(self.columns if columns is None else columns)
        missing = set(selected).difference(self.columns)
        if missing:
            raise KeyError(f'DailyBook has no columns {sorted(missing)}')
        frame = self._load_month(date.to_period('M'))
        return frame.loc[frame['signal_date'].eq(date), selected].copy()

    def iter_months(self, columns=None):
        """Yield one bounded partition at a time, including empty months."""
        selected = list(self.columns if columns is None else columns)
        missing = set(selected).difference(self.columns)
        if missing:
            raise KeyError(f'DailyBook has no columns {sorted(missing)}')
        for month in self.months:
            yield month, self._load_month(month).loc[:, selected].copy()

    def clear_cache(self):
        self._cached_month = None
        self._cached_frame = None

    def scan(self, columns=None):
        """Lazy inspection; callers should aggregate before collecting."""
        if self.paths:
            out = pl.scan_parquet(list(self.paths.values()), hive_partitioning=False)
        else:
            out = pl.DataFrame(schema={
                'signal_date': pl.Datetime('ns'), 'ts_code': pl.String,
                'index_code': pl.String, 'reference_weight': pl.Float64,
            }).lazy()
        return out if columns is None else out.select(columns)

    def manifest(self):
        return {
            'storage': 'daily_book', 'columns': list(self.columns), 'rows': len(self),
            'partitions': [
                {'month': str(month), 'path': self.paths[month], 'rows': self.row_counts[month]}
                for month in self.months
            ],
            'signal_dates': None if self.signal_dates is None else [str(date.date()) for date in self.signal_dates],
            'attrs': self.attrs,
        }

    @classmethod
    def from_manifest(cls, manifest):
        if manifest.get('storage') != 'daily_book':
            raise ValueError('Expected a daily_book manifest')
        partitions = manifest['partitions']
        return cls(
            {row['month']: row['path'] for row in partitions},
            {row['month']: row['rows'] for row in partitions},
            columns=manifest['columns'], signal_dates=manifest.get('signal_dates'),
            attrs=manifest.get('attrs', {}),
        )
