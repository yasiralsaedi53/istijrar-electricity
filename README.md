# Bounded-Average Istijrar Contracts for Electricity — replication code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24876623.svg)](https://doi.org/10.5281/zenodo.24876623)

This code reproduces every table, figure and number reported in the paper
*Bounded-Average Istijrar Contracts for Electricity: Valuation under Price Spike Risk and Balanced
Bounds: Evidence from the Australian National Electricity Market* (submitted to *Mathematics*, MDPI).

## 1. Requirements

Python 3.10 or later with

```
pip install numpy scipy pandas matplotlib pillow
```

## 2. Data

All price data come from the Australian Energy Market Operator (AEMO, https://www.aemo.com.au) and are
publicly available. They are not redistributed here; download them and place them as follows.

* **New South Wales prices, January 2018 – June 2023.** Monthly *Aggregated price and demand* files
  for the NSW1 region (`PRICE_AND_DEMAND_YYYYMM_NSW1.csv`), placed in `data/` as CSV files or as one
  zip archive. Only `REGION`, `SETTLEMENTDATE` and `RRP` are used.
* **Extension to December 2025.** AEMO prices for the same region averaged to hourly values, in
  `data/hourly/NEM_MASTER_HOURLY_2022_2025.csv` (columns `Timestamp, Region, ..., Price`; each
  timestamp marks the beginning of the hour). Used only for Section 4.7 (Table 7, Figure 7).

Both series are averaged to daily prices; the first is used through 27 June 2023 and the extension
thereafter.

## 3. Run

```
python run_all.py                       # Tables 1-4, Table 6 Panel A, Figures 1-6, Corollary 2 check (~5 min)
python run_robustness.py quick          # mixture test (Section 4.1); Table 5 Panels A-C
python run_robustness.py tail           # generalized Pareto and empirical jump sizes (Section 4.5)
python run_robustness.py rolling        # Table 6 Panel B: quarterly recalibration (~5 min)
python run_robustness.py bootstrap 200  # Table 5 Panel D: parametric bootstrap (~1 hour, 2 processes)
python run_update2025.py check          # Section 3.1 overlap check; 2023-2025 descriptive statistics
python run_update2025.py windows        # Table 7 Panel A (filtered and neutral states)
python run_update2025.py eval           # Table 7 Panel B (~15 min)
python run_update2025.py fig            # Figure 7
python run_curve.py                     # Section 5.2: cap that balances a given floor
```

All random seeds are fixed in `istijrar/config.py`, so repeated runs give identical numbers.

**Out-of-sample comparisons.** Contract values $V_t$ (equation 9) are discounted to the start date,
whereas realized settlements are paid at $T$. Model forecasts are therefore taken at the payment
date, $e^{r_d(T-t)}V_t$, before they are compared with realized settlements (function
`backtest.undiscounted`).

## 4. Where each result comes from

| Paper | Output file | Code |
|---|---|---|
| Table 1 — descriptive statistics | `results/table1_descriptive.csv` | `data.describe` |
| Table 2 — parameters; eq. (20)–(21) | `results/table2_parameters.csv`, `summary.json` | `calibration.calibrate` |
| Mixture test (Section 4.1) | `results/mixture_test.json` | `robustness.mixture_tests` |
| Figure 2 — model fit | `results/fit_statistics.csv` | `analysis.goodness_of_fit`, `figures.fig2_fit` |
| Formulas vs Monte Carlo (Section 4.2) | `results/verification.csv` | `analysis.verification_and_risk` |
| Table 3 — valuation, decomposition, $S_l^*$ | `results/table3_valuation.csv` | `analysis.valuation` |
| GBM matched to level and dispersion (Section 4.2) | `results/gbm_matched.csv` | `extensions.matched_gbm` |
| Table 4 — risk under conventional and balanced bounds | `results/table4_risk.csv` | `extensions.risk_profiles` |
| Figure 5 — sensitivity | `results/sensitivity.csv` | `analysis.sensitivity` |
| Table 5 — robustness (Panels A–D) | `results/table5_*.csv`, `table5_single_factor.json` | `robustness.py` |
| Corollary 2 — slope 1.073 | `results/summary.json` (`corollary2`) | `extensions.premium_slope` |
| Alternative jump sizes (Section 4.5) | `results/tail_alternatives.csv` | `extensions.SamplerModel` |
| Table 6 — first out-of-sample evaluation (Section 4.6) | `results/table6_*.csv`, `table6_rolling_*` | `backtest.py`, `robustness.rolling_backtest` |
| Diebold–Mariano, block bootstrap | `results/summary.json` (`oos1`), `table6_block_bootstrap.csv` | `extensions.diebold_mariano`, `block_bootstrap_ci` |
| Table 7 — extension to December 2025 (Section 4.7) | `results/table7_*.csv`, `overlap_check.json` | `update2025.py` |
| Section 5.2 — curve of balanced bounds | `results/balanced_curve.json` | `run_curve.py` |
| Figures 1–7 | `figures/fig*.png`, `.tiff`, `.eps` | `figures.py` |

## 5. Map from the paper to the code

| Paper | Code |
|---|---|
| Daily aggregation (3.1) | `data.load_daily_prices`, `update2025.load_extended_daily` |
| Seasonal function, eq. (2) | `calibration.season_design`, `calibration.seasonal` |
| Price model, eq. (1)–(5) | `model.Params`, `model.Model.simulate` |
| Decomposition, eq. (11) | `model.Model.value` |
| Lemma 1, eq. (13)–(14) | `model.Model.mean`, `model.Model.cf` |
| Proposition 2, eq. (15) | `model.Model.call` (case `lam == 0`) |
| Proposition 3, eq. (17) | `model.Model.call` (Fourier integral) |
| Proposition 4 | `model.Model.balanced_lower_bound` |
| Corollary 2, eq. (19) | `extensions.premium_slope` |
| Calibration steps 1–3 (3.6) | `calibration.identify_jumps`, `estimate_diffusion`, `estimate_spikes` |
| Out-of-sample filter (3.7) | `backtest.filter_states` |

## 6. Structure

```
run_all.py               main results and Figures 1-6
run_robustness.py        robustness analyses (Table 5, Table 6 Panel B, jump-size alternatives)
run_update2025.py        extension to December 2025 (Table 7, Figure 7)
run_curve.py             curve of balanced bounds (Section 5.2)
istijrar/config.py       dates, contract terms, simulation sizes, seeds
istijrar/data.py         AEMO files -> daily series; Table 1
istijrar/calibration.py  seasonality, jump identification, Kalman MLE, spike component
istijrar/model.py        price model, valuation formulas, balanced bound, simulation, GBM
istijrar/analysis.py     fit check, valuation, verification, sensitivity
istijrar/backtest.py     out-of-sample evaluation
istijrar/robustness.py   thresholds, risk premium, single factor, recalibration, bootstrap
istijrar/extensions.py   risk under balanced bounds, Corollary 2, inference, matched GBM, jump sizes
istijrar/update2025.py   extension to December 2025
istijrar/figures.py      Figures 1-7
```

## 7. Licence and citation

The code is released under the MIT licence (see `LICENSE`). If you use it, please cite the paper above.
The archived version of this repository is available on Zenodo: https://doi.org/10.5281/zenodo.24876623 (version v1.0; all versions: https://doi.org/10.5281/zenodo.24876622).
