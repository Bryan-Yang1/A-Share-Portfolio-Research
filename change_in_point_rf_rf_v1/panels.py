"""Explicit month-partitioned tables: never load a full feature history implicitly."""
from __future__ import annotations

from pathlib import Path
import os
import uuid

import pandas as pd
import polars as pl


class MonthlyPanel:
    """Metadata-only reference to one Parquet partition per formation month.

    ``read`` requires an explicit month or list of months. RF callers load only
    the current forecast month or the configured mature training window.
    """
    def __init__(self, paths, row_counts, columns=None, attrs=None):
        self.paths = {pd.Timestamp(date).normalize(): str(Path(path).resolve()) for date, path in paths.items()}
        self.row_counts = {pd.Timestamp(date).normalize(): int(count) for date, count in row_counts.items()}
        if set(self.paths) != set(self.row_counts):
            raise ValueError('Monthly panel paths and row counts must have the same dates')
        periods = [date.to_period('M') for date in self.paths]
        if len(periods) != len(set(periods)):
            raise ValueError('A monthly panel must contain at most one formation date per month')
        if columns is None:
            columns = pl.scan_parquet(next(iter(self.paths.values())), hive_partitioning=False).collect_schema().names() if self.paths else []
        self.columns = pd.Index(columns)
        self.attrs = {} if attrs is None else dict(attrs)

    @property
    def months(self):
        return pd.DatetimeIndex(sorted(self.paths), name='formation_date')

    @property
    def empty(self):
        return len(self) == 0

    def __len__(self):
        return sum(self.row_counts.values())

    def __contains__(self, name):
        return name in self.columns

    def _date(self, value):
        if isinstance(value, pd.Period) or (isinstance(value, str) and len(value) == 7):
            period = pd.Period(value, freq='M')
            matches = [date for date in self.paths if date.to_period('M') == period]
            if len(matches) != 1:
                raise KeyError(f'No unique monthly partition for {value}')
            return matches[0]
        date = pd.Timestamp(value).normalize()
        if date not in self.paths:
            raise KeyError(f'Missing formation partition: {date:%Y-%m-%d}')
        return date

    def read(self, months, columns=None, eligible_only=False):
        if months is None:
            raise ValueError('Choose explicit formation months; implicit full-history feature reads are disabled')
        if isinstance(months, (str, pd.Timestamp, pd.Period)) or not hasattr(months, '__iter__'):
            months = [months]
        dates = sorted(set(self._date(date) for date in months))
        selected = list(self.columns if columns is None else columns)
        missing = set(selected) - set(self.columns)
        if missing:
            raise KeyError(f'Monthly panel has no columns {sorted(missing)}')
        if eligible_only and 'eligible' not in self.columns:
            raise KeyError('This monthly panel has no eligibility column')
        projected = list(dict.fromkeys(selected + (['eligible'] if eligible_only else [])))
        frames = []
        for date in dates:
            # Files are our own bounded monthly outputs. Reading them through
            # pandas preserves nullable-label and timestamp metadata.
            frame = pd.read_parquet(self.paths[date], columns=projected)
            if len(frame) != self.row_counts[date]:
                raise RuntimeError(f'Monthly partition row count changed: {self.paths[date]}')
            if eligible_only:
                frame = frame.loc[frame.eligible.fillna(False)]
            frames.append(frame.loc[:, selected])
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=selected)

    def iter_months(self, columns=None, eligible_only=False):
        for date in self.months:
            yield date, self.read(date, columns=columns, eligible_only=eligible_only)

    def scan(self, columns=None, months=None):
        """Lazy projection/aggregation is safe; collect only bounded results."""
        if months is not None and (isinstance(months, (str, pd.Timestamp, pd.Period)) or not hasattr(months, '__iter__')):
            months = [months]
        dates = list(self.months) if months is None else [self._date(date) for date in months]
        scan = (pl.scan_parquet([self.paths[date] for date in dates], hive_partitioning=False)
                if dates else pl.DataFrame(schema={name: pl.Null for name in self.columns}).lazy())
        return scan if columns is None else scan.select(columns)

    def manifest(self):
        def encode(value):
            if isinstance(value, MonthlyPanel):
                return value.manifest()
            if isinstance(value, dict):
                return {key: encode(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [encode(item) for item in value]
            return str(value) if isinstance(value, Path) else value
        return {'storage': 'monthly_panel', 'columns': list(self.columns),
                'partitions': [{'formation_date': str(date.date()), 'path': self.paths[date], 'rows': self.row_counts[date]}
                               for date in self.months], 'rows': len(self), 'attrs': encode(self.attrs)}

    @classmethod
    def from_manifest(cls, manifest):
        def decode(value):
            if isinstance(value, dict):
                if value.get('storage') == 'monthly_panel':
                    return cls.from_manifest(value)
                return {key: decode(item) for key, item in value.items()}
            return [decode(item) for item in value] if isinstance(value, list) else value
        rows = manifest['partitions']
        return cls({row['formation_date']: row['path'] for row in rows},
                   {row['formation_date']: row['rows'] for row in rows},
                   columns=manifest['columns'], attrs=decode(manifest.get('attrs', {})))


def write_month_partition(directory, date, frame):
    folder = Path(directory) / f'month={pd.Timestamp(date):%Y-%m}'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'part.parquet'
    temporary = folder / ('part.parquet.tmp-' + uuid.uuid4().hex)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def read_months(panel, months, columns=None, eligible_only=False):
    if isinstance(panel, MonthlyPanel):
        return panel.read(months, columns=columns, eligible_only=eligible_only)
    if isinstance(months, (str, pd.Timestamp, pd.Period)) or not hasattr(months, '__iter__'):
        months = [months]
    dates = pd.DatetimeIndex(pd.to_datetime(list(months))).normalize()
    selected = list(panel.columns if columns is None else columns)
    mask = pd.to_datetime(panel.formation_date).dt.normalize().isin(dates)
    if eligible_only:
        mask &= panel.eligible.fillna(False)
    return panel.loc[mask, selected].copy()


def iter_months(panel, columns=None, eligible_only=False):
    if isinstance(panel, MonthlyPanel):
        yield from panel.iter_months(columns=columns, eligible_only=eligible_only)
    else:
        for date in sorted(pd.to_datetime(panel.formation_date).unique()):
            yield pd.Timestamp(date), read_months(panel, [date], columns, eligible_only)
