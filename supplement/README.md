# Online Supplement: LLM Agents as Portfolio Risk Managers

This anonymized supplement accompanies the manuscript *"LLM Agents as Portfolio Risk Managers: Leakage-Controlled Evaluation of Weekly Model Selection and Weighting for Value-at-Risk and Expected Shortfall"*.

## Contents
- `appendix_anonymous.pdf`: Full anonymized online appendix (Study Design T1, Pinned Models, Architecture F1, Additional Accuracy & 3-LLM Descriptive Ensemble, Per-Portfolio Table A1, Baselines T2, Leakage T5 & F3, Calibration/Weights T6 & F4, Rationale Grounding Audit T6b, Stability/Stress T7 & F5, Economic Overlays T8 & F6, Relabeled Robustness T9, Exploratory FOMC, and Temperature-0 Noise Floor).
- `tables/`: Scoring CSV tables (`T1`--`T9`, `F3`, `noise_floor_temp0_reorder.csv`) plus `A1_per_portfolio_derived.csv`, and two corrected copies:
  - `T3_main_accuracy_corrected.csv`: the pooled M1/M2 rows (`Pooled_M1_mean_of_individual_losses`, `Pooled_M2_mean_of_individual_losses`) report the mean of the three individual LLMs' losses (9.6598 and 9.6468 bp for 1d QL95), as in main-paper Table 1. The averaged-forecast pooled values from the scoring file (9.6363 and 9.6397 bp) are kept as separate rows labeled `..._averaged_forecast_ensemble_descriptive`. In the unmodified `T3_main_accuracy.csv`, the pooled rows mix the mean of individual normalized losses with averaged-forecast raw losses.
  - `T9_robustness_corrected.csv`: adds `verdict_relabeled`, which names each row's actual comparator and marks the verdict as uncorrected, matching the appendix robustness table. The original `verdict_uncorrected` column labels alternative-comparator rows relative to B6.
- `figures/`: Vector PDF figures (`F1`--`F6`), presentation copies with the in-image figure numbers removed and the forest-plot placebo labels written as single draws.
- `scripts/build_a1_per_portfolio.py`: Derives `A1_per_portfolio_derived.csv` from saved daily forecasts without rescoring.
- `scripts/build_supplement_corrected.py`: Produces the two corrected CSV copies from the scoring tables.
- `references_verified.csv` and `references.bib`: Verified bibliography metadata and generated BibTeX database.
