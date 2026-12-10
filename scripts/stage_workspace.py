"""Link private inputs into an otherwise clean release checkout."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from release_workspace import FEATURE_RUN, MARKER, MARKET_RUN, STOCK_RUN, V1_MARKET_CACHE, V1_RUN, V4_RUN


RAW_INPUTS = (
    "CITIC_L1_Price", "stk_factor_pro", "industry_constituent_weights", "20100101constituents.xlsx",
    "stock_st", "income", "balancesheet", "cashflow", "index_daily", "上市股票<=20260913.xlsx",
    "退市股票>=20100101.xlsx",
)
SUPPLEMENT = Path("outputs/v5_further_evaluation")
MARKET = Path("outputs/v5_global_assets") / MARKET_RUN
SWEEPS = Path("outputs/v5_3_paper_experiments/03_robustness/stock_ledger_cache")
EXACT_VARIANTS = (
    "top_n_060", "top_n_090", "top_n_120_base", "top_n_150", "top_n_200",
    "ind_cap_10", "ind_cap_20", "ind_cap_25", "ind_cap_100", "cost_00x", "cost_05x",
    "cost_10x_tax5", "cost_15x", "cost_20x", "cost_30x", "cost_40x",
)


def required_inputs(mode):
    paths = [
        MARKET,
        Path("outputs/v5_3/fx_source/sw_v52_safe_parity_1994_2025.xlsx"),
        Path("outputs/v5_3/fx_source/sw_v52_safe_parity_2026-01-01_2026-09-17.html"),
        SUPPLEMENT / "allocation/chinaamc_003003_cash_wealth.csv",
    ]
    if mode != "features":
        paths.append(Path("feature_construction_output") / FEATURE_RUN)
    if mode == "replay":
        paths += [Path("outputs/v5") / STOCK_RUN]
        paths += [SUPPLEMENT / name for name in (
            "accounting", "accounting_timing", "stock_selection", "refit", "liquid_selection",
            "original_release_audit",
        )]
        paths += [SWEEPS / name / "funded_daily_compact.csv" for name in EXACT_VARIANTS]
    else:
        paths += [
            *map(Path, RAW_INPUTS),
            Path("outputs/runs") / V4_RUN,
            Path("change-in-point_RF-RF_v1_output") / V1_RUN,
            Path("change-in-point_RF-RF_v1_cache") / V1_MARKET_CACHE,
            Path("v5_further_evaluation/original_release_values.csv"),
        ]
    return paths


def stage(source, mode):
    source = Path(source).expanduser().resolve()
    if source == ROOT or source.is_relative_to(ROOT):
        raise ValueError("Use a separate private data workspace as the source.")
    marker = ROOT / MARKER
    settings = {"source": str(source), "mode": mode}
    if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) != settings:
        raise ValueError("Use a fresh checkout to change the source workspace or reproduction mode.")

    paths = required_inputs(mode)
    missing = [path for path in paths if not (source / path).exists()]
    if missing:
        raise FileNotFoundError("Private inputs missing under the source workspace:\n" + "\n".join(map(str, missing)))
    links = {}
    for path in paths:
        target = source / path
        if path == MARKET and mode != "replay":
            # Keep the frozen foreign/FX observations and regenerate the stock-sleeve handoff.
            links.update({ROOT / path / item.name: item for item in sorted(target.iterdir())
                          if item.name not in {"v5_cny_daily.csv", ".DS_Store"}})
        elif path == Path("v5_further_evaluation/original_release_values.csv"):
            links[ROOT / "inputs/filer_audit/original_release_values.csv"] = target
        else:
            links[ROOT / path] = target

    for dest, target in links.items():
        if dest.is_symlink() and dest.resolve() == target.resolve():
            continue
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"A different input or output already exists at {dest.relative_to(ROOT)}.")

    for dest, target in links.items():
        if not dest.is_symlink():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(target, target_is_directory=target.is_dir())

    marker.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Staged {len(paths)} private input locations for {mode}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", help="Private workspace or archive in the layout documented in DATA.md")
    parser.add_argument("--mode", choices=("replay", "train", "features"), default="replay")
    args = parser.parse_args()
    try:
        stage(args.workspace, args.mode)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
