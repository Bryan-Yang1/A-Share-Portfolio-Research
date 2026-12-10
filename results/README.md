# Results

The V5.3 study combines a two-stage random forest for Mainland China A-share selection with a CNY allocation overlay that sizes five global satellites and targets 18% annualized volatility. This folder contains the archived backtest results. Open the [complete file index](INDEX.md) for the 210 aggregate CSVs and the figures.

## Stock selection

The two-stage expanded random forest uses 53 available predictors from the 54-candidate library. Across 150 matched monthly formations, it achieved a **0.1130 mean Rank IC**, a **2.61 annualized ICIR**, and a **2.71% monthly gross top-minus-bottom decile spread**. Mean Rank IC was **0.1058** over the 79 holdout formations beginning in 2020. The funded 120-stock sleeve earned **21.25% net CAGR** with a **0.90 Sharpe** from March 2012 to September 2026. [Model comparisons](reference/v5_3_paper_experiments/01_alpha_signals/signal_integration_summary.csv) · [Funded holdout breakdown](reference/v5_3_paper_experiments/02_empirical_results/section_7_2_stock_sleeve_is_oos_summary.csv)

The top-half-liquidity screen reduced annualized returns across all four tested arms. The two-stage RF earned **10.44%** net CAGR under the screen, followed by single-stage RF (**8.70%**), ridge (**6.46%**) and the industry- and style-matched control (**4.52%**). [Full and liquidity-screened portfolios](reference/v5_further_evaluation/liquid_selection/funded_summary.csv)

## Multi-asset portfolio

The table compares selected CNY strategies over **1 March 2013 to 17 September 2026**. Volatility and zero-rate Sharpe are annualized. The stock-only row uses the same dates as the multi-asset overlay, which starts one year after the full stock-sleeve study. [Full performance table](reference/v5_3_paper_experiments/02_empirical_results/section_7_1_overall_performance.csv) · [Calendar-year returns](reference/v5_3_paper_experiments/02_empirical_results/section_7_1_annual_performance.csv)

| Strategy | CAGR | Volatility | Sharpe | Max drawdown |
| --- | ---: | ---: | ---: | ---: |
| **Core minimum variance + 18% volatility target** | **15.57%** | **14.54%** | **1.07** | **−27.04%** |
| Hierarchical risk parity + 18% volatility target | 15.26% | 14.55% | 1.05 | −27.07% |
| 100% V5 A-share stock sleeve | 21.22% | 25.25% | 0.89 | −48.36% |
| Equal-weight six-asset benchmark | 7.28% | 6.46% | 1.12 | −8.94% |
| Passive 80/20 global benchmark | 6.10% | 18.08% | 0.42 | −47.18% |
| CSI All Share | 5.20% | 22.49% | 0.34 | −57.85% |

![Full-period comparison of portfolio growth and drawdowns](reference/v5_3_paper_experiments/02_empirical_results/fig_7_1_overall_performance.png)

## Holdout and statistical tests

- In the **2020–2026 holdout**, the core minimum-variance strategy earned **8.98% CAGR** and a **0.66 Sharpe**. The highest-Sharpe strategy from the 192-configuration development grid earned **8.01% CAGR** and a **0.61 Sharpe** after its settings were frozen. Annual expanding-window re-selection achieved **6.24% CAGR**, a **0.54 Sharpe**, and a **−23.65% maximum drawdown** across the 2017–2026 walk-forward evaluation. [Fixed split](reference/v5_3_paper_experiments/02_empirical_results/section_7_2_oos_fixed_split_summary.csv) · [Walk-forward evaluation](reference/v5_3_paper_experiments/02_empirical_results/section_7_2_walkforward_oos_summary.csv) · [Grid diagnostics](reference/v5_3_paper_experiments/02_empirical_results/section_7_2_oos_generalization_diagnostics.csv)
- The full-sample Sharpe difference versus CSI All Share was **+0.73**, with a **95% block-bootstrap interval of +0.28 to +1.16** and a **Holm-adjusted p-value of 0.0044**. The difference versus the 100% stock sleeve was **+0.18** with an unadjusted p-value of **0.145**. [Paired Sharpe tests](reference/v5_3_paper_experiments/02_empirical_results/section_7_4_sharpe_difference_tests.csv) · [Deflated Sharpe](reference/v5_3_paper_experiments/02_empirical_results/section_7_4_psr_and_deflated_sharpe.csv) · [Reality Check and SPA](reference/v5_3_paper_experiments/02_empirical_results/section_7_4_reality_check_and_spa.csv)

## Robustness and diagnostic results

- **Ablation and sensitivity.** The suite measures each strategy component and satellite, sweeps portfolio and stock-selection parameters, and reports execution-cost, crisis, and market-regime results. The modeled foreign-sleeve fee at which satellites break even with the timed cash-only comparator was **165.5 basis points per side** under the study assumptions. [Component ablation](reference/v5_3_paper_experiments/03_robustness/section_8_1_leave_one_component_out.csv) · [Stock parameter replays](reference/v5_3_paper_experiments/03_robustness/section_8_2_stock_ledger_parameter_sweeps.csv) · [Fee thresholds](reference/v5_3_paper_experiments/03_robustness/section_8_3_break_even_cost_thresholds.csv) · [Crisis performance](reference/v5_3_paper_experiments/03_robustness/section_8_4_historical_crisis_performance.csv) · [Regime performance](reference/v5_3_paper_experiments/03_robustness/section_8_5_regime_performance_summary.csv)
- **Accounting availability.** Expanded ridge mean Rank IC was **0.1045** with archived filing availability, **0.1010** with a one-formation delay, **0.0996** with a three-formation delay, and **0.0988** for the 40-factor baseline. The filing audit summarizes the timing of original and corrected disclosures for sampled cases. [Timing comparison](reference/v5_further_evaluation/accounting_timing/timing_summary.csv) · [Filing audit](reference/v5_further_evaluation/original_release_audit/summary.csv)
- **Missing refits.** The archived sleeve carries inherited holdings through the affected formations. A replacement training-cohort policy produced **25.40%** funded CAGR over the full stock period, compared with **21.25%** for the archived policy. [Stock-sleeve sensitivity](reference/v5_further_evaluation/refit/stock_summary.csv) · [Overlay sensitivity](reference/v5_further_evaluation/refit/allocation_summary.csv)
- **Hindsight diagnostic.** Across 151 fresh formations with resolved outcomes, the model basket averaged **2.12%** gross monthly return and the eligible universe averaged **1.16%**. A constrained oracle using realized outcomes averaged **37.77%** and serves as an ex post upper-bound diagnostic. [Hindsight summary](reference/v5_3_residual/run_20261123T062047230213Z/summary.csv)

The reported returns come from historical simulations. They depend on the input snapshot, cohort availability, price and FX timing, liquidity screen, order-fill assumptions and modeled costs. The results archive contains research aggregates, with source feeds, security-level outputs, and execution caches kept with the local inputs. The [project README](../README.md) describes how to regenerate the outputs and compare them with these references.
