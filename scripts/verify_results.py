"""Compare generated result tables and inventory figure exports."""

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def verify(root, *, prefix=""):
    archive = root / "results/reference"
    outputs = root / "outputs"
    checked = 0
    figures = 0
    failures = []
    for reference in sorted(archive.rglob("*")):
        if not reference.is_file():
            continue
        rel = reference.relative_to(archive)
        if prefix and not str(rel).startswith(prefix):
            continue
        generated = outputs / rel
        if reference.suffix == ".csv":
            try:
                expected = pd.read_csv(reference, float_precision="round_trip")
                actual = pd.read_csv(generated, float_precision="round_trip")
                pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-8, atol=1e-10)
                checked += 1
            except (OSError, AssertionError, ValueError) as error:
                detail = next((line for line in str(error).splitlines() if line.strip()), type(error).__name__)
                failures.append(f"{rel} — {detail}")
        elif reference.suffix in {".pdf", ".png"}:
            if generated.is_file() and generated.stat().st_size:
                figures += 1
            else:
                failures.append(f"{rel} — figure missing")
    if not prefix:
        fig = outputs / "paper_figures/fig_5_4_volatility_scaling.pdf"
        if fig.is_file() and fig.stat().st_size:
            figures += 1
        else:
            failures.append("paper_figures/fig_5_4_volatility_scaling.pdf — figure missing")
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
    parser.add_argument("--prefix", default="", help="Check only paths starting with this output-relative prefix")
    args = parser.parse_args()
    raise SystemExit(0 if verify(ROOT, prefix=args.prefix) else 1)
