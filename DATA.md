# Data and reproduction inputs

The study uses a security-level mainland China A-share archive and a daily cross-asset archive. Keep authorized copies of the input data and private checkpoints outside the Git repository. The published results describe the frozen research snapshot through **2026-09-17**. Fresh downloads can differ because vendors revise prices, adjustments, financial statements, and fund distributions.

## Sources and use

| Input | Source and fields | Role in the study |
| --- | --- | --- |
| Mainland equities | Tushare Pro `stk_factor_pro` market panel, including stock identifiers, daily opens and closes, adjustment factors, traded value, turnover, shares and capitalization. Archived `stock_st` status snapshots and local listing/delisting workbooks supplement the panel. | Eligibility, historical BE/ME and technical inputs, forward labels, liquidity, and funded stock execution. [Tushare stock factor documentation](https://tushare.pro/document/2?doc_id=328) |
| CITIC Level-1 industries | Local CITIC price workbooks under `CITIC_L1_Price/`, historical membership workbook `20100101constituents.xlsx`, and the derived `industry_constituent_weights/` snapshots for the 28 industries in scope. The membership workbook uses Wind-style labels. | Dated industry membership, constituent weights, industry features, and target concentration limits. |
| Company statements | Tushare Pro `income/`, `balancesheet/`, and `cashflow/` Parquet exports. The archived sources include statement period, company type, and `ann_date` / `f_ann_date`. | Expanded accounting features `F42`–`F54`, including profitability, investment, leverage, accruals, and growth. [Income](https://tushare.pro/document/2?doc_id=33), [balance sheet](https://tushare.pro/document/2?doc_id=36), [cash flow](https://tushare.pro/document/2?doc_id=44) |
| Domestic equity benchmarks | Local `index_daily/` archive for CSI All Share `000985.CSI` and CSI 300 `000300.SH`. | Primary broad-market comparison, secondary large-cap comparison, and passive portfolio controls. |
| USD satellites | Yahoo Finance adjusted close via `yfinance` for `IVV` (US equity), `BIL` (US Treasury bills), `IEF` (US Treasury bonds), `GLD` (gold), and `AQMIX` (managed futures). The archived XSHG and XNYS calendars preserve the source and alignment dates. | USD total-return proxies. The decision clock uses known US closes and an extra US-session lag for `AQMIX` NAV. [Yahoo Finance](https://finance.yahoo.com/) |
| USD/CNY FX | Federal Reserve H.10 noon spot series `DEXCHUS` via FRED for valuation. SAFE/CFETS published USD/CNY central parity, converted to CNY per USD, for the decision clock. | Mark USD assets in CNY and build decision-time CNY signals. [FRED DEXCHUS](https://fred.stlouisfed.org/series/DEXCHUS), [SAFE historical archive](https://www.safe.gov.cn/safe/2020/1218/17833.html), [SAFE daily parity](https://www.safe.gov.cn/safe/rmbhlzjj/) |
| CNY money-market benchmark | ChinaAMC Cash Income Fund A/E `003003`, historical cumulative wealth per CNY 100. The archive records retrieval on 2026-12-06. | Cash-yield sensitivity and domestic 60/40 comparison. The canonical allocation starts with zero-yield CNY cash. [ChinaAMC fund history](https://www.hxam.com/fund/003003/) |

The source archive was assembled with pre-sample history for warm-up. The frozen stock configuration requests warm-up from **2007-01-01** and monthly feature formations from **2010-01-01**. The V5 funded stock series runs from **2012-03-01 through 2026-09-17** (3,537 mainland sessions). The global data request spans **2012-01-16 through 2026-09-17**. The V5.3 allocation starts at the **2013-03-01** funding mark and ends on **2026-09-17**. The canonical allocation ledger has 3,295 rows, including the initial funding and fee row, followed by 3,294 daily returns from **2013-03-04**.

## Stage the frozen inputs

Run from the project root, pointing to the local research workspace that contains the directory layout below. Staging uses local links so the original archive can stay outside the project. The mode controls which upstream checkpoints the workflow takes as inputs. Use a separate checkout to run a different mode against the same private archive.

```bash
python scripts/stage_workspace.py /path/to/research-workspace --mode replay
```

### `replay` runs the paper evaluation from the frozen checkpoints

| Checkpoint | Path within the input workspace | Required contents |
| --- | --- | --- |
| V5 funded stock sleeve | `outputs/v5/run_20261115T185230Z_ef1b97/` | Configuration, benchmark Parquet, universe summaries, `evaluation/`, `models/` with the prepared and label panels and all four RF prediction arms, `market_relative_outcomes/`, and `targets/`. |
| Global data | `outputs/v5_global_assets/run_20261122T092556734727Z/` | Run manifest, asset catalog, `v5_cny_daily.csv`, `calendar_XSHG.csv`, `calendar_XNYS.csv`, and `series/` snapshots for `IVV`, `BIL`, `IEF`, `GLD`, `AQMIX` and `USD_CNY`. |
| Decision FX source snapshots | `outputs/v5_3/fx_source/` | `sw_v52_safe_parity_1994_2025.xlsx` and `sw_v52_safe_parity_2026-01-01_2026-09-17.html` for allocation. The allocation run produces `decision_fx.csv`, which supplies the fixing and availability data to the paper loader. |
| Feature checkpoint | `feature_construction_output/run_20261115T155655Z_f1da5d/` | Both feature panels, validation and specification files, and `feature_dictionary_v5_54.csv`. The replay audits the panels and uses the dictionary for the signal study. |
| Auxiliary comparisons | `outputs/v5_further_evaluation/` | `accounting/` with the expanded ridge predictions, `accounting_timing/`, `stock_selection/`, `allocation/chinaamc_003003_cash_wealth.csv`, `refit/stock_daily.csv`, `original_release_audit/`, and `liquid_selection/` with the funded liquid-universe sleeve. |
| Exact stock-ledger sensitivity | `outputs/v5_3_paper_experiments/03_robustness/stock_ledger_cache/` | `*/funded_daily_compact.csv` checkpoints for the published holding-count, industry-cap, and cost variants. The training workflow regenerates these ledgers from the stock scores and source market inputs. |

The allocator regenerates the main outputs from the staged market and stock checkpoints. The original allocation and residual references are `outputs/v5_3/run_20261122T164447298521Z/` and `outputs/v5_3_residual/run_20261123T062047230213Z/` in the private archive. The stock contribution exhibit reports active stock and industry effects as a combined figure, with the two Brinson rows empty as in the archived table.

### `train` refits the stock models with the canonical feature archive

```bash
python scripts/stage_workspace.py /path/to/research-workspace --mode train
```

Preserve both `feature_panel_raw/` and `feature_panel_model/` inside `feature_construction_output/run_20261115T155655Z_f1da5d/`, including each `manifest.json` and `month=YYYY-MM/part.parquet`. Keep `run_status.json`, `feature_specification.json`, `feature_validation_matrix.csv`, `feature_dictionary_v5_54.csv`, `baseline_40_manifest.json`, and the snapshot checksum manifest when present. The feature checkpoint contains **200 monthly formations and 692,124 rows** across its common panel keys.

The training path also uses the frozen V4 configuration, source manifest and parity audits in `outputs/runs/run_20261115T064539Z_17d9b3/`, the original V1 scores and C11 holdings in `change-in-point_RF-RF_v1_output/run_20261025T115155Z_f59b07/`, and frozen V1 market maps from `change-in-point_RF-RF_v1_cache/305c67bcc0ca89ce841040980d3d9b89fda771b9e118723d919d0678cfcd9f52/`. It also stages the raw inputs listed below and the domestic benchmark archive. Preserve the archived directory layout, file sizes and nanosecond modification times for frozen source verification. Vendor credentials and browser cookies are unnecessary when using these local snapshots.

The first-release audit uses the original transcribed filing values at `v5_further_evaluation/original_release_values.csv` in the private source workspace. Staging exposes that small input file locally under `inputs/filer_audit/`.

The archived V5 configuration uses **24 consecutive monthly training cohorts**, 30% label tails, **100 stage-one and 500 stage-two trees**, an 80% feature-retention target in the screened arms, and `random_state=42`. It screens by three calendar months of listing age, 63 observed price sessions, same-day trading activity, dated ST eligibility, and a CNY **8.33 million** formation ADV floor measured over 20 sessions. The baseline funded strategy targets **120 stocks** with a **15% industry cap**, starts orders at the next session open, and uses the archived adjusted-unit ledger.

### `features` reconstructs the 54-column feature library

```bash
python scripts/stage_workspace.py /path/to/research-workspace --mode features
```

Supply `income/`, `balancesheet/`, `cashflow/`, and `stk_factor_pro/` using the original `year=YYYY/` Parquet layout. This workflow starts from the checksum-verified frozen V4/V1 reference for `F01`–`F40`, reuses its formation keys and dated market universe, and rebuilds the additional factors. It does not regenerate the original V1 archive from vendor downloads. Keep `stock_st/`, `CITIC_L1_Price/`, `industry_constituent_weights/`, `20100101constituents.xlsx`, `上市股票<=20260913.xlsx`, `退市股票>=20100101.xlsx`, and `index_daily/` with their archived layout when rebuilding the private market inputs. The baseline manifest checks source file identities and, where recorded, SHA-256 hashes or file metadata. The `stk_factor_pro/` directory alone occupies about **38 GB** in the original workspace.

## Reproduction limits

- Formal financial release dates are mapped to the first mainland session after the later available `ann_date` / `f_ann_date`. The archived statement values are latest vendor downloads with unverified original-release vintages. The dividend feature `F41` stays unavailable because the original dividend event feed was unqualified. The expanded model evaluates 53 active factors.
- The frozen backtest uses an observed-quote calendar and adjusted-unit execution proxies. Authoritative suspensions, price-limit states, historical costs, corporate actions, membership knowledge dates, and terminal proceeds were incompletely qualified in the archive. These are historical research estimates.
- The original stock fit took about **10 hours** for the RF-fitting stage alone and used Python **3.13.5**, scikit-learn **1.6.1**, and PyArrow **19.0.0**. The canonical allocation environment records pandas **2.2.3** and SciPy **1.15.3**. Use the project environment and the frozen snapshots for comparisons. CPU, BLAS, and library changes can affect small floating-point details.
- The original fitted-run checkpoint preserves scores and ledgers. The GitHub project contains the implementation and settings to refit models with authorized inputs. Keep raw series, security-level features, predictions, holdings, and staged cache links under the provider terms that apply to your copy.
