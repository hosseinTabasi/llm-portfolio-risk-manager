# Decision Log (scientific decisions)

Design choices, deviations from the study specification, and analysis conventions for
"LLM Agents as Portfolio Risk Managers". Identifiers (D-012 ... D-051) match the original log.
Entries that only concerned project administration, venue policy, or literature searching are omitted.

### D-012 / D-014 / D-022: Compute budget and model choice
- Zero-cost compute only: free Google Colab T4 for development pilots, Kaggle T4 x2 for all test calls.
- Engine: vLLM 0.36.0 with pre-quantized 4-bit (AWQ) checkpoints at pinned revisions.
- Main models: Qwen3-8B, Granite 3.3 8B instruct, and Phi-4-mini-instruct (third main model, D-022). Qwen3-4B is the smaller-size model used in E6.

### D-017: Three strictly disjoint windows
- Development: 2020-01-02 to 2022-05-31. Pre-cutoff (E2 only): 2022-07-01 to 2023-06-30. Post-cutoff: 2025-05-07 to 2026-12-14.
- The pre-cutoff window lies before each model's training cutoff.

### D-018: Primary metric
- Primary accuracy metric: 1-day 95% VaR pinball (quantile) loss, scale-normalized by each portfolio's development-window mean B6 loss.

### D-023 / D-024 / D-025: Primary tests
- RQ1 compares the pooled LLM systems with B6 (equal-weight combination of the nine candidates), not with the best development baseline.
- Pre-registered TOST equivalence margin of +/-5% of the development B6 mean loss; observed standard errors are reported.

### D-028: Normalization and seeds
- Seeds are derived deterministically (SHA-256) from master seed 20261230 (configs/seeds.csv).

### D-033: Weekly LLM risk-manager design
- An LLM acts as a weekly risk manager that weights nine standard VaR/ES models, which then produce daily forecasts over 8 portfolios (P1-P8).
- Systems: M1 (single LLM) and M2 (LLM proposal followed by a critic-reviewer step).
- Data carried over: incomplete 2026-12-30 session dropped (prices 2017-11-10 to 2026-12-29, 2,294 NYSE days, 404 post-cutoff dates); ALFRED vintages (CPIAUCSL, UNRATE, PAYEMS) and daily FRED macro; point-in-time document corpus of 70 FOMC statements and 550 SEC EDGAR filing records.

### D-034: Uniform origin-date convention
- `forecast_date` is the origin date t (forecast issued at the close of t).
- At the close of weekly decision date t_w, only prices/macro <= t_w and completed 1-day losses for origin dates s <= t_w - 1 are observable.
- Weights decided at the close of t_w apply to origin dates t_w through t_{w+1} - 1.
- First partial post-cutoff week: decision at the close of 2025-05-07, then 84 ISO-week-end closes 2025-05-09 to 2026-12-11: exactly 85 post-cutoff decision dates covering 404 origin dates.

### D-035 / D-039: B7_QR calibration
- `min_train_rows = 300` (specification: 380) so that exact 60-day features are available from 2019-06-03.
- LightGBM targets are scaled by strictly point-in-time trailing 20-day volatility, with 1-day and 10-day target purges.

### D-036: BTC/ETH cross-check
- Coinbase UTC closes aligned to the NYSE calendar before computing returns: daily correlation 0.9952 (BTC-USD) and 0.9960 (ETH-USD) on the development window.

### D-039: B9 parameters and equivalence wording
- B9 Hedge parameters frozen at the development optimum (eta = 5.0, gamma = 0.0); B9 behaves as a near-winner-take-all online selector. B9_smooth (eta = 1.0, gamma = 0.02) is a robustness row in E6.
- Model descriptions follow the code: daily-refit GARCH(1,1)-t (B4a), GJR-GARCH(1,1)-t (B4b), levels HAR on squared returns with Gaussian tails (B_HAR).
- If neither Holm superiority nor TOST equivalence holds, the result is reported as inconclusive, with the 90% CI against +/-5%.

### D-040: Development pilot run 1 (development data only)
- Truncation at max_tokens = 256 led to raising the limit; the JSON field order was changed to regime, rationale, weights with an explicit sum-to-1 instruction after all-zero or off-sum weights.

### D-041 / D-042: Normalization and pre-freeze completion
- Every schema-valid non-negative weight vector with raw sum in [0.25, 4.0] is normalized; status `valid` (|raw_sum - 1| <= 0.02) or `valid_normalized`; otherwise one repair attempt, then B6 imputation.
- M2 receives the normalized M1 weights; if M1 was imputed, the M2 prompt says so and `m1_imputed = true`.
- max_tokens = 512; the <= 2% failure limit applies to final post-repair failures.
- The padded candidate table is used for both the validated pilot rerun and all test briefings.
- Pre-registered sensitivity check: replace cells with raw sum outside [0.8, 1.2] by B6.
- Protocol frozen at tag protocol-v2-frozen (commit 49647a5 of the development repository).

### D-043: Scoring completion (before any test scoring)
- F1 rejects H0 only if Holm p <= 0.05 and the 95% moving-block bootstrap CI excludes 0.
- Sensitivity "verified" rule: the < 1.0 pp check is applied to pooled M1 and pooled M2 vs B6 separately. An F1 conclusion is verified for a system iff its own F1 verdict is unchanged and its own shift is < 1.0 pp. F2 is verified iff the F2 rejection decision is unchanged and both the M1 and M2 shifts are < 1.0 pp.
- Placebo seeds: `placebo_shuf|model|sys|pid|rep` and `placebo_dir|pid|week|rep`, 500 draws each.
- Blinded audit: 60 items, 10 per (model x system) stratum.
- Analysis lock: test-window scoring requires `--unlock-test-scoring` and the environment variable `SCORING_UNLOCK_TEST=protocol-v2-frozen-analysis-unlocked`.

### D-044: Kaggle development check and temperature-0 noise floor
- 77/77 Kaggle development-check calls usable; 24/24 M1 prompt hashes match Colab; 9/24 M2 prompt hashes differ only because the M2 prompt embeds the preceding M1 output. Overall 66.7% of calls with weight L1 <= 0.10; mean L1 0.206 on the 39 calls with identical prompts. The cause of cross-platform differences is unconfirmed and is not attributed to batch size. Batch size 16 and fixed call order kept.
- Noise-floor diagnostic: 36 E4 cells rerun at temperature 0 with identical E1 prompts and seeds (216 calls) in a different call order; reported as the noise floor for PT1-PT4.

### D-045: L1 convention and scoring audit resolutions
- Plain sum_k |dw_k| is the primary L1 metric for E4 repeat stability, PT3, and the noise floor; the halved version is co-reported. E3 weekly turnover uses 0.5 * sum_k |dw_k|.
- Two-sided percentile moving-block bootstrap p-values computed from uncentered bootstrap draws.
- Valid-only series omit imputed weeks from their exact holding intervals; differentials are matched at the cell level.
- B9 and B9_smooth warm up continuously from 2019-06-03.
- E2 anonymization reports both named and correct ticker guesses.
- T8 reports cumulative M1 + M2 GPU-seconds for M2.
- P5 Coinbase-aligned crypto check implemented in `src/scoring/crypto_p5_v2.py`.

### D-046: Exploratory FOMC variant
- 192 calls: 3 models x P2, P6 x 16 dates x M1/M2. The most recent FOMC statement released strictly before the decision date is appended (decision sentence first, then body up to 100 words, with release date and age).
- Scored as exploratory rows in T9: paired percentage loss difference and L1 against the same E1 cells, interpreted against the noise floor; no p-values or confidence intervals.

### D-047: Input validation and sensitivity details
- Real scoring requires exactly the expected cells: E1 4,080; E2 including probes 2,106; E4 1,296; E6 624; noise floor 216; FOMC 192.
- Each model uses one recorded platform across experiments.
- Sensitivity valid-only series drops out-of-band and missing-raw-sum cells.
- Memorization probe counts self-reported recall (known = true with a non-empty event).
- The E2 difference-in-differences bootstrap p-value was slightly liberal in simulation (about 6.4-8.5% at nominal 5%); it is secondary.

### D-048: Rationale-grounding audit round 2
- Round 1 is a pilot: contexts did not show weights, and the raters handled weight-dependent claims differently (A: 22/31/7, B: 3/29/28; agreement 29/60).
- Round 2 shows final normalized weights and Effective_N, plus proposal weights for critic items. Round 2 is primary.

### D-049: Official audit results
- Labels coded fully_grounded 0, partially_grounded 1, unsupported 2; quadratic weights; unweighted Cohen's kappa; bootstrap seed 20261231, 5,000 replicates, paired resampling by item.
- 9 round-2 disagreements remain unresolved; no adjudicating labels.
- The audit is AI-rated and non-independent.

### D-050: Final test scoring
- Final scoring ran once with --n-perm 500 --n-boot 5000 (results/scoring/run_metadata.json).
- Presentation: p-values recorded as zero are printed as <0.001; pooled normalized losses average individual losses, while other pooled metrics use averaged forecasts.

### D-051: Figure title correction
- Presentation copies of the figures remove figure numbers printed inside the images and label single-draw placebos "P_SHUF (single draw)" and "P_DIR (single draw)". Plotted data are unchanged. See `paper/relabel_figures.py`.
