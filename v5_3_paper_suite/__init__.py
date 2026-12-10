"""Paper experiment suite for the V5 / V5.3 multifactor & dynamic risk-allocation study.

Modules
-------
- common: Archive loaders, parity verification, comprehensive performance metrics, and plotting/export helpers.
- alpha_signals: Section 3 data/universe summaries, Section 4 (4.1-4.4) factor analytics, and Section 5.1 long-short signal diagnostics.
- empirical_results: Section 6 benchmark suite and Section 7 (7.1-7.4) empirical performance, out-of-sample (fixed-split & walk-forward), multi-level attribution, and statistical significance.
- robustness: Section 8 (8.1-8.5) component-wise ablations, overlay & exact stock-ledger parameter sensitivity, transaction cost sensitivity, historical stress testing, and market regime analysis.
"""

from .common import (
    ALLOCATION_RUN,
    MARKET_RUN,
    PRIMARY_ARM,
    STOCK_RUN,
    compute_portfolio_metrics,
    find_workspace_root,
    load_allocation_context,
    save_table_and_latex,
    set_publication_style,
)

__all__ = [
    "ALLOCATION_RUN",
    "MARKET_RUN",
    "PRIMARY_ARM",
    "STOCK_RUN",
    "compute_portfolio_metrics",
    "find_workspace_root",
    "load_allocation_context",
    "save_table_and_latex",
    "set_publication_style",
]
