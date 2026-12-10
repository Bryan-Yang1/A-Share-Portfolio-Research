# RF–RF V5.3 · A-Share Selection and Global Allocation

This research project tests whether a two-stage random forest improves monthly mainland China A-share selection, then studies how to combine the funded stock sleeve with global assets and cash. The pipeline compares a 40-factor library with an expanded 53-factor library in both single-stage and screened random forests. The V5.3 overlay evaluates equity exposure timing, cross-asset position sizing, and an 18% or 20% portfolio volatility target.

The stock study covers **March 2012 to September 2026**. The common allocation study runs from the **March 2013** funding mark to **September 17, 2026**. Read the [results summary](results/README.md), [complete results index](results/INDEX.md), and [data and checkpoint inventory](DATA.md).

## Results

| Research question | Archived finding |
| --- | --- |
| How well did the model rank future returns? | The expanded screened RF reached a mean monthly rank IC of **0.1130** across 150 matched formations and **0.1058** across 79 formations in the 2020–2026 holdout. |
| How did liquidity affect the funded stock book? | Net CAGR was **21.25%** for the broad sleeve and **10.44%** within the top half by liquidity. |
| What did the allocation overlay change? | Core minimum variance with the 18% volatility target earned **15.57% CAGR**, **1.07 Sharpe**, and **−27.04% max drawdown**. The 100% stock sleeve earned **21.22% CAGR**, **0.89 Sharpe**, and **−48.36% max drawdown** over the same dates. |
| How did it fare in the holdout? | The core minimum-variance strategy earned **8.98% CAGR** and **0.66 Sharpe** in 2020–2026. |

The results include factor tests, selection and attribution diagnostics, alternative benchmarks, holdout and expanding-window comparisons, paired significance tests, component ablations, cost and parameter sweeps, crisis and regime results, refit continuity, accounting timing, and the hindsight selection gap. [Browse the tables and figures](results/INDEX.md).

## Run the notebooks

Use Python **3.13.5** with the package versions below. Run these commands from the repository root. The frozen research run used macOS on Apple Silicon.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name rfrf-v53 --display-name 'Python (RF–RF V5.3)'
python -m jupyter lab
```

Select **Python (RF–RF V5.3)** as the notebook kernel. [Notebook 00](notebooks/00_view_published_results.ipynb) opens the archived public tables and figures with no private inputs.

To reproduce the analysis, stage a private copy of the original input workspace. Use the same snapshots and preserve the archived directory layout and timestamps. The command links source artifacts locally and writes generated outputs under the checkout. Use a separate checkout for each mode. [Exact data and paths](DATA.md).

```bash
python scripts/stage_workspace.py /path/to/private/research-workspace --mode replay
```

| Mode | What runs |
| --- | --- |
| `replay` | Verify the frozen feature and stock runs. Rebuild the allocation, residual study, allocation supplements, and paper analyses using the archived stock comparison and funded sensitivity checkpoints. |
| `train` | Use the frozen feature panel, refit the four stock models, and rebuild downstream funded books, comparators, and evaluation. The original forest-fitting step alone took about 10 hours. |
| `features` | Reconstruct F42–F54 from the archived raw inputs, retain the checksum-verified F01–F40 baseline, and run the training and evaluation workflow. |

Run the notebooks in order with the staged mode. Start Jupyter from the repository root. Cells within each notebook run top to bottom.

| Order | Notebook | Main output |
| --- | --- | --- |
| 01 | [Prepare the workspace](notebooks/01_prepare_workspace.ipynb) | Private input links and environment versions |
| 02 | [Build the feature panel](notebooks/02_feature_construction.ipynb) | Monthly factor and applicability panels |
| 03 | [Fit the stock model](notebooks/03_stock_model.ipynb) | Walk-forward scores, funded stock books, and stock comparison metrics |
| 04 | [Align global market inputs](notebooks/04_market_inputs.ipynb) | Verified global snapshots and handoff of the funded A-share sleeve |
| 05 | [Allocate across assets](notebooks/05_global_allocation.ipynb) | Funded allocation ledgers, volatility targets, optimizer comparisons, and sensitivities |
| 06 | [Measure the stock-selection gap](notebooks/06_stock_selection_residuals.ipynb) | Model, universe, and hindsight-oracle returns with score-decile diagnostics |
| 07 | [Run supplementary evaluations](notebooks/07_supplementary_evaluation.ipynb) | Timing, cash and FX, matched stock controls, refit, accounting, and foreign-basket studies |
| 08 | [Evaluate alpha signals](notebooks/08_alpha_signals.ipynb) | Factor coverage, rank IC, redundancy, and multifactor signal comparisons |
| 09 | [Evaluate portfolio performance](notebooks/09_empirical_results.ipynb) | Benchmarks, annual and holdout results, attribution, and significance |
| 10 | [Test robustness](notebooks/10_robustness.ipynb) | Component, parameter, fee, crisis, and market-regime evidence |
| 11 | [Verify the outputs](notebooks/11_verify_results.ipynb) | Aggregate CSV parity and figure inventory |

The last notebook compares `outputs/` to the published CSVs with documented floating-point tolerances. It also checks that the figure files were generated. For the same check from a terminal, run `python scripts/verify_results.py`.

The release was checked in a clean staged workspace on Python 3.13.5. All 12 notebooks completed in replay mode. The check matched 210 CSVs and found all 27 figure exports. A separate feature rebuild matched all 400 archived monthly Parquet files byte-for-byte, and a fresh fit matched the archived scores for all four model arms in the first eligible formation.

## Implementation

`rf_rf_v5/` implements training, signal construction, funded execution, and stock evaluation. `rf_rf_v5_3/` handles market alignment, time-varying exposure, volatility scaling, and optimization. `v5_further_evaluation/` contains the supplementary studies. `v5_3_paper_suite/` builds the final analyses and figures. Earlier RF packages in this repository are dependencies of the frozen feature, market, and execution workflow.

The modeled stock execution uses adjusted-price proxies and archived trading assumptions. Financial values use dated vendor statements whose original-release vintages are unverified. The archived data and methods are specified in [DATA.md](DATA.md).
