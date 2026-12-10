"""Compare generated result tables and inventory figure exports."""

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_FOLDERS = {
    "reference/stock_selection": "v5/run_20261115T185230Z_ef1b97",
    "reference/global_market_inputs": "v5_global_assets/run_20261122T092556734727Z",
    "reference/asset_allocation": "v5_3/run_20261122T164447298521Z",
    "reference/stock_selection_residuals": "v5_3_residual/run_20261123T062047230213Z",
    "reference/supplementary": "v5_further_evaluation",
    "reference/paper_analysis/alpha_signals": "v5_3_paper_experiments/01_alpha_signals",
    "reference/paper_analysis/empirical_results": "v5_3_paper_experiments/02_empirical_results",
    "reference/paper_analysis/robustness": "v5_3_paper_experiments/03_robustness",
    "publication_figures": "paper_figures",
}


def output_path(reference_path):
    """Resolve a published result to its original notebook output path."""
    for reference_folder, output_folder in OUTPUT_FOLDERS.items():
        if reference_path.is_relative_to(reference_folder):
            return Path(output_folder) / reference_path.relative_to(reference_folder)
    raise ValueError(f"No notebook output mapping for {reference_path}.")


def verify(root, *, prefix=""):
    archive = root / "results"
    outputs = root / "outputs"
    checked = 0
    figures = 0
    failures = []
    for reference in sorted(archive.rglob("*")):
        if not reference.is_file() or reference.suffix not in {".csv", ".pdf", ".png"}:
            continue
        rel = reference.relative_to(archive)
        output_rel = output_path(rel)
        public_rel = rel.as_posix().removeprefix("reference/")
        if prefix and not (public_rel.startswith(prefix) or output_rel.as_posix().startswith(prefix)):
            continue
        generated = outputs / output_rel
        if reference.suffix == ".csv":
            try:
                expected = pd.read_csv(reference, float_precision="round_trip")
                actual = pd.read_csv(generated, float_precision="round_trip")
                pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-8, atol=1e-10)
                checked += 1
            except (OSError, AssertionError, ValueError) as error:
                detail = next((line for line in str(error).splitlines() if line.strip()), type(error).__name__)
                failures.append(f"{rel} — {detail}")
        else:
            if generated.is_file() and generated.stat().st_size:
                figures += 1
            else:
                failures.append(f"{rel} — figure missing")
    if not checked and not figures and not failures:
        failures.append(f"No reference files matched {prefix!r}.")
    print(f"Matched {checked} CSVs and found {figures} figure exports.")
    if failures:
        print(f"{len(failures)} checks failed:")
        for failure in failures:
            print(f"- {failure}")
    return not failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="", help="Check only paths starting with this reference or output prefix")
    args = parser.parse_args()
    raise SystemExit(0 if verify(ROOT, prefix=args.prefix) else 1)
