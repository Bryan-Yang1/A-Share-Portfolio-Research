"""Explicit disk-backed research ledgers; no data are loaded at import time."""
from dataclasses import dataclass
import polars as pl


@dataclass(frozen=True)
class ParquetLedger:
    """A detailed ledger kept on disk; scans project/aggregate before loading.

    ``to_pandas`` is deliberately explicit: callers should avoid loading a full
    multi-year holdings or stock-PnL ledger on a small-memory computer.
    """
    paths: tuple[str, ...]
    row_count: int

    def __len__(self):
        return self.row_count

    @property
    def empty(self):
        return self.row_count == 0

    @property
    def columns(self):
        return self.scan().collect_schema().names() if self.paths else []

    def __contains__(self, name):
        return name in self.columns

    def scan(self):
        if not self.paths:
            return pl.DataFrame().lazy()
        return pl.scan_parquet(list(self.paths), hive_partitioning=False)

    def to_pandas(self, columns=None):
        scan = self.scan()
        if columns is not None:
            scan = scan.select(columns)
        return scan.collect(engine="streaming").to_pandas()

    def manifest(self):
        return {"storage": "parquet_ledger", "rows": self.row_count, "paths": list(self.paths)}

