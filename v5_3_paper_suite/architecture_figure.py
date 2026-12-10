"""Render the paper's volatility-scaling figure from the V5.3 allocation audit."""

import matplotlib as mpl
from matplotlib import dates as mdates, pyplot as plt, ticker
import pandas as pd


def save_volatility_scaling(allocation_dir, output):
    arm = "M4_TREND_INV_VOL_VOL18"
    audit = pd.read_csv(allocation_dir / "m4_risk_audit.csv", parse_dates=["execution_date"])
    audit = audit.loc[audit["arm"].eq(arm)].set_index("execution_date", verify_integrity=True)
    targets = pd.read_csv(allocation_dir / "m4_targets.csv", parse_dates=["date"])
    targets = targets.loc[targets["arm"].eq(arm)].set_index("date", verify_integrity=True)
    dates = audit.index
    final = targets["V5"].reindex(dates)
    if final.isna().any():
        raise ValueError("Volatility scale dates must match funded targets.")
    pre_scale = audit["pre_scale_v5_weight"]
    scales = audit["volatility_scale"]
    ink, green = "#24292e", "#007e67"

    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "text.color": ink,
                         "axes.labelcolor": ink, "axes.edgecolor": "#abb4bc", "xtick.color": ink,
                         "ytick.color": ink, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42}):
        fig, (exposure, scale) = plt.subplots(2, 1, figsize=(7.05, 3.95), sharex=True)
        fig.subplots_adjust(left=0.121, right=0.981, top=0.855, bottom=0.085, hspace=0.23)
        exposure.step(dates, pre_scale, where="post", color=ink, ls="--", lw=1.0, label="Equity timing")
        exposure.step(dates, final, where="post", color=green, lw=1.2, label="Equity timing with 18% cap")
        exposure.fill_between(dates, pre_scale, final, step="post", color=green, alpha=0.13)
        exposure.set(ylabel="A-share target weight", yticks=(0.2, 0.5, 0.8), ylim=(0, 0.9))
        scale.step(dates, scales, where="post", color=green, lw=1.2)
        scale.fill_between(dates, scales, 1, step="post", color=green, alpha=0.13)
        scale.set(ylabel="Risk multiplier", yticks=(0.4, 0.6, 0.8, 1), ylim=(0.33, 1.06),
                  xlim=(dates.min(), dates.max()))
        scale.xaxis.set_major_locator(mdates.YearLocator(2))
        scale.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        for axis in (exposure, scale):
            axis.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1, decimals=0))
            axis.grid(axis="y", color="#dce1e5", linewidth=0.55)
            axis.tick_params(axis="both", length=3, width=0.7, direction="out")
        handles, labels = exposure.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.11, 1.007), ncol=2,
                   columnspacing=2.2, handlelength=2.2)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output)
        plt.close(fig)
