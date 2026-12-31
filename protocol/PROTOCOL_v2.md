# Protocol v2 (Pre-Freeze Final Draft — Ready for `protocol-v2-frozen` Tag Upon Approval)

**Project:** *LLM Agents as Portfolio Risk Managers: Leakage-Controlled Evaluation of Weekly Model Selection and Weighting for Value-at-Risk and Expected Shortfall*  
**Date:** 31 December 2026 (IST)  
**Status:** Pre-freeze final draft (`D-039`, `D-041`, `D-042`). **Not yet tagged `protocol-v2-frozen`**; zero pre-cutoff or post-cutoff test LLM calls have been run and zero test-window outcome scores have been computed or inspected.

---

## 1. Research Design, Windows, Hypotheses & Exact Pooling
- **Task:** At the close of each weekly decision date `t_w`, each LLM inspects a strictly point-in-time briefing (portfolio statistics, lagged FRED + ALFRED macro releases, and trailing diagnostics of 9 statistical/ML risk models) and outputs convex weights `w_{p,w}` over the 9 candidates. Weights are held fixed across origin dates `t_w .. t_{w+1} - 1`.
- **Uniform Origin-Date Convention (`D-034`, Spec Addendum #3):** `forecast_date` is the **origin date** `t` (predicting `t+1` for 1d and `t+1..t+10` for 10d). Trailing realized 1d losses at close of `t_w` use strictly completed origin dates `s <= t_w - 1`.
- **Temporal Windows:**
  - **Dev:** `2020-01-02`–`2022-05-31` (608 trading days; strictly for tuning `B9`, `theta_p`, dev vol-regime median, and the 240-call Dev Pilot).
  - **Pre-cutoff (E2 only):** `2022-07-01`–`2023-06-30` (251 trading days, 53 ISO weeks; 26 spaced biweekly decisions).
  - **Post-cutoff (E1–E6):** `2025-05-07`–`2026-12-14` (404 trading days, **85 decisions**: first partial week at close of `2025-05-07` covering `2025-05-07..2025-05-08`, plus 84 ISO-week-end closes `2025-05-09..2026-12-11` covering through `2026-12-14`).
- **Exact Pooling Rule for RQ1 & RQ2 (Spec Section 2.2):**
  - On each post-cutoff trading day `t in {1..404}`, the primary scale-normalized 1-day 95% VaR pinball loss differential vs. `B6` is pooled with **equal weight across all `M = 3` main LLM families (`qwen3-8b`, `granite-3.3-8b`, `phi-4-mini`) and all `P = 8` portfolios (`P1–P8`)**:
    `d_t = (1 / (M * P)) * sum_{m=1..3} sum_{p=1..8} (L_{m,p,t} - L_{B6,p,t}) / mu_{B6,p}^{dev}`,
    where `mu_{B6,p}^{dev}` is portfolio `p`'s fixed dev-window mean `B6` 1-day 95% VaR pinball loss.
  - For **RQ2**, `M2` is pooled identically across `(m, p)` with weight `1 / (M * P)` and compared daily against pooled `M1` (`1 / (M * P)`), `B8` (`1 / P`), and `B9` (`1 / P`).
  - **Per-LLM Tests:** Each individual LLM family (`qwen3-8b`, `granite-3.3-8b`, `phi-4-mini`) is also tested separately against `B6` (HLN-DM + TOST) and `M2` vs. `{M1, B8, B9}` as **secondary diagnostics in Family F3 (BH FDR `q = 0.05`)**; they are co-reported in Tables T3/T4 but never override the pooled F1/F2 confirmatory tests.
- **Primary Confirmatory Tests & Multiplicity Families:**
  - **RQ1 (Family F1, Holm `m = 2`, `alpha = 0.05`):** Two-sided HLN-modified Diebold-Mariano test with Bartlett Newey-West HAC (`lag = 14`) + 15-day paired Moving-Block Bootstrap (MBB, 5,000 reps) 95% CI comparing pooled `M1` and pooled `M2` vs. `B6`. Reject `H_0` iff Holm `p <= 0.05` AND 95% MBB CI excludes 0.
  - **Pre-Registered TOST Equivalence (`D-039`):** Margin **`Delta_eq = +/-5.0%`** of dev `B6` mean loss (`alpha = 0.05` per one-sided bound, requiring **both** the primary imputed series and the valid-only series to pass). Plan on ~50% equivalence power (matching `B9`/`B5` SE ~2.14%–2.18%); report observed LLM-vs-`B6` SE. If neither Holm superiority nor TOST equivalence holds, state verbatim: *"inconclusive: neither superiority nor equivalence within +/-5% was established"* and report the 90% CI against `+/-5%`.
  - **RQ2 (Family F2, `m = 1`, `alpha = 0.05`):** Exact one-sided Intersection-Union Test `p_IUT = max(p_1s(M2 < M1), p_1s(M2 < B8), p_1s(M2 < B9))` using one-sided HLN-DM (`lag = 14`); reject `H_0` iff `p_IUT <= 0.05`. Co-report all three pairwise two-sided differences and 95% MBB CIs.
  - **RQ3–RQ5 & All Secondaries (Family F3, Benjamini-Hochberg FDR `q = 0.05`):** E2 leakage DiDs, E3 drawdown BSS/calibration/dynamics/grounding, E4 stability & PT1–PT4 stress tests, E5 regime DiD & economic overlays, E6 robustness checks, and per-LLM tests.

---

## 2. Candidate Pool (`K = 9`, Code-Matched per `D-039`) & Non-LLM Comparators
All 13 baseline series are frozen in `results/forecasts/baselines_v2.parquet` (197,080 rows, commit `0adeb47`, untouched):
1. `B1`: 500d rolling historical simulation (empirical quantiles & exact J.3 fractional-weighted ES).
2. `B2a`: 500d rolling Normal parametric (10,000-path MC for 10d).
3. `B2b`: 500d rolling Student-t MLE parametric (10,000-path MC for 10d).
4. `B3`: EWMA RiskMetrics (`lambda = 0.94`, 60d init, Gaussian tails; 10,000-path MC for 10d).
5. `B4a`: GARCH(1,1)-t (1000d rolling, **daily refit**, Student-t tails; 0 fallbacks).
6. `B4b`: GJR-GARCH(1,1)-t asymmetric leverage (1000d rolling, **daily refit**, Student-t tails; 0 fallbacks).
7. `B5`: Filtered historical simulation on GARCH(1,1)-t standardized residuals.
8. `B_HAR`: **Levels HAR-type regression of next-day squared return on 1d/5d/22d past squared returns, Gaussian tails**.
9. `B7_QR`: **Volatility-scaled LightGBM quantile regression** (expanding window `min_train_rows = 300`, monthly refit, 9 strictly lagged features, isotonic rearrangement; `D-035`).

**Convex Combination Formulas (Spec Section 4.4):** Linear combination `sum_k w_k * f_k` for `var_1d_95, var_1d_975, var_1d_99, es_1d_975, var_10d_95, var_10d_975, var_10d_99, es_10d_975, p_drawdown_10d`; variance pooling `sqrt(sum_k w_k * vol_10d_k^2)` for `vol_10d`.

**Non-LLM Comparators (Frozen):**
- `B6`: 9-model equal-weight (`w_k = 1/9`). `B6_7` (7-model mean from `dc01b0c`) retained for E6 audit.
- `B8`: Weekly trailing-130-completed-days best single model.
- `B9`: Normalized Hedge frozen at dev-optimal **`(eta* = 5.0, gamma* = 0.0)`** (`D-039`; disclosed as near-winner-take-all: dev mean max weight `0.90`, mean `Effective_N = 1.30`, `B4b` ~85% share). **`B9_smooth (eta = 1.0, gamma = 0.02)`** is added as a zero-GPU E6 robustness row, and `B9` concentration statistics are reported in E3 (`T6`).

---

## 3. LLMs, Decoding, Seeds, Formatting & Rerun Re-Timing
- **Models (Pinned HF Revisions):**
  - `qwen3-8b`: `Qwen/Qwen3-8B-AWQ @ 4da05a8edb55c6046cce958586c33b61da07bb79` (`awq_marlin`, `enable_thinking=False`).
  - `granite-3.3-8b`: `drawais/Granite-3.3-8B-Instruct-AWQ-INT4 @ b8e10f889dc1ae7bf649da03342484ae548a4e43` (`compressed-tensors` auto-detected).
  - `phi-4-mini`: `microsoft/Phi-4-mini-instruct @ cfbefacb99257ffa30c83adab238a50856ac3083` (June 2024 cutoff, FP16). Retained across all experiments with explicit disclosure of its weak M2 critic and per-model M2 revise rates (`D-041`).
  - `qwen3-4b` (E6 size check): `Qwen/Qwen3-4B-AWQ @ 74d4bd2bd4bff9cafc9345221320bffb08b406a3` (`awq_marlin`, `enable_thinking=False`).
- **Exact Decoding & Engine Settings (Identical Across All Calls):** `vLLM 0.36.0`, `dtype = float16`, `max_model_len = 4096`, `gpu_memory_utilization = 0.88`, `enable_prefix_caching = True`, `batch_size = 16`, `max_tokens = 512`, `temperature = 0.0` (except E4 repeats `R2`/`R3` at `temperature = 0.7`), structured JSON guided decoding with **no `max_length` cap** on `rationale`/`critique` (prompts request `<= 3` short sentences).
- **Exact Seed Rule:** All 1,590 briefing seeds are computed via `derived_seed` (master seed `20261230`) on label `experiment|condition|portfolio|decision_date|tag`, where `tag = "main"` for pilot/E1/E2/E6, `tag = condition` for E4 `PT1..PT4`, and `tag = "e4_rep2"`/`"e4_rep3"` for E4 `R2`/`R3`. Repair calls use `temperature = 0.0` and `seed = call_seed + 999`.
- **Prompt Table Format Consistency:** Both the validated 240-call Dev Pilot rerun and all stored test briefings (`briefings_{e1,e2,e4,e6}.jsonl`) use the **exact same padded candidate table** generated by `src/llm/briefings_v2.py` (compaction was not applied, ensuring 100% format parity between pilot and test calls). Shared `SYSTEM_PROMPT` carries the compact code-matched 9-model legend (`D-041`), user prompts use `<float>` placeholders, and M2 receives zero `B8`/`B9` information.
- **Validated Dev-Pilot Rerun Re-Timing (`f6d45f8`, 240/240 usable, 0 imputed, 31.5 min on free Colab T4):**
  - Mean prompt / completion tokens: `qwen3-8b` M1 `1375.1 / 239.7`, M2 `1821.6 / 190.2`; `granite-3.3-8b` M1 `1525.2 / 334.5`, M2 `1983.2 / 225.0`; `phi-4-mini` M1 `1334.1 / 196.8`, M2 `1538.8 / 147.9`.
  - Mean latency: `qwen3-8b = 3.965 s/call`, `granite-3.3-8b = 5.313 s/call`, `phi-4-mini = 2.933 s/call`.
  - Projected full E1+E2+E4+E6 runtime (2,590 calls/main model + 336 `qwen3-4b` calls): **`9.10` raw single-T4 hrs / `12.74` buffered (1.4x) single-T4 hrs = `6.37` Kaggle `T4 x2` session-hours** (well under `< 20` hr gate).
  - **Overrun Record (`max_tokens = 512` Retained):** 6/240 first attempts hit `max_tokens = 512` inside `rationale` (`Unterminated string`): 2 Granite M1 calls (`P5 2020-01-03`, `P2 2020-04-03`, where the model appended unrelated trailing text after finishing JSON) and 4 Phi-4-mini M1 calls (`P6 2020-04-03`, `P4 2020-07-10`, `P4 2021-11-12`, `P4 2022-02-18`, genuine phrase repetition loops). Longest normal responses were `419` (Qwen), `437` (Granite), and `228` (Phi) tokens; all 6 repaired cleanly (`0/240` final failures). Therefore `max_tokens = 512` stays, and the `<= 2%` parse/schema failure gate applies to **final failures after the single repair**.

---

## 4. Pre-Freeze Normalization Rule, Disclosure & Sensitivity Check (`D-041`, `D-042`)
- **Failed Initial Strict Gate Disclosure:** The initial 240-call Dev Pilot (`3d6ff1d`) **failed** the original strict-sum gate (`|sum(w) - 1.0| <= 0.02` after repair), achieving `146 / 240 = 60.8%` vs. `>= 95%`. All 240 outputs were parseable schema-valid JSON with 9 finite non-negative weights; every failure was a genuine model **arithmetic error** on a `0.05`/`0.01` grid (e.g., summing to `1.10` or `0.45`), not a pipeline bug.
- **Adopted Pre-Freeze Rule:**
  1. Normalize any schema-valid non-negative 9-weight vector with `raw_sum in [0.25, 4.0]` via `w_k = w_k / sum(w)` (preserving exact relative weight ratios). Status is `valid` if `|raw_sum - 1.0| <= 0.02`, else `valid_normalized`.
  2. Issue **at most 1 repair call** (`temperature = 0.0`, `seed = call_seed + 999`) **only** for parse/schema failures or `raw_sum` outside `[0.25, 4.0]`; if repair still fails, impute equal-weight `B6` (`status = "imputed"`).
  3. Always pass M1's normalized weights to M2. If M1 was imputed, disclose the fallback explicitly in the M2 prompt and set `m1_imputed = true`.
  4. Store `first_attempt_raw_text`, `repair_raw_text`, `raw_sum`, `sum_deviation`, and all Spec 10.3 log fields on every record.
- **Diagnostics & Single Pre-Registered Sensitivity Check:**
  - Report strict-sum compliance (`|raw_sum - 1.0| <= 0.02`) and share of cells with `raw_sum` outside `[0.8, 1.2]` as diagnostics in Table T6.
  - **Sensitivity Check (Replacing Any Separate Strict-Rule Secondary Result):** Replace cells whose `raw_sum` falls outside `[0.8, 1.2]` with `B6` equal weights and re-run F1 (RQ1) and F2 (RQ2).
  - **Definition of "Verified":** A primary RQ1 or RQ2 confirmatory conclusion is counted as **verified** under this sensitivity check iff (a) the F1 verdict (`superior_to_B6`, `inferior_to_B6`, `equivalent_within_5pct`, or `inconclusive`) and F2 rejection decision (`p_IUT <= 0.05` vs `> 0.05`) are **identical** to the primary run, AND (b) the pooled `% diff vs B6` point estimate shifts by **`< 1.0` percentage point**. Any flip or shift `>= 1.0` pp is flagged prominently as sensitivity-dependent.

---

## 5. Concrete Experimental Procedures (`E1–E6` + Zero-Cost Placebos & Oracles)
- **5.0 Zero-Cost Placebos & Oracles (0 GPU calls, Spec 5.0):**
  - `P_SHUF`: For each `(model, system, portfolio)`, permute its 85 weekly weight vectors across the 85 post-cutoff weeks (**500 Monte Carlo permutations**, seed label `derived_seed("placebo_shuf|model|sys|pid|rep")`).
  - `P_DIR`: Draw weekly i.i.d. `Dirichlet(1,...,1)` weights over the 9 candidates (**500 draws**, seed label `derived_seed("placebo_dir|pid|week|rep")`).
  - `ORACLE_WK`: Ex-post best single candidate model each portfolio-week (theoretical ceiling).
  - `ORACLE_STATIC`: Ex-post optimal static convex combination across the 404 post-cutoff days per portfolio, solved via SLSQP (`sum(w) = 1, w >= 0`).
- **5.1 Experiment E1 (Main Accuracy & Agency, RQ1/RQ2; 4,080 calls):** `3 models x 8 portfolios (P1–P8) x 85 decisions x 2 (M1, M2)`, condition `post_named`, mapped to 404 daily forecasts (`e1_daily_forecasts.parquet`). Score daily 1d/10d 95% & 99% VaR pinball, 1d/10d 97.5% FZ0, 10d QLIKE, and 10d vol MSE; run F1 Holm HLN-DM + TOST (`+/-5%`, imputed & valid-only), F2 one-sided IUT, Hansen-Lunde-Nason MCS (`90%`, `75%`), and placebos/oracles (`T3`, `T4`, `F2`).
- **5.2 Experiment E2 (Temporal & Entity Leakage Control, RQ3; 2,106 calls):** `3 models x 4 portfolios (P2, P4, P5, P6) x 26 spaced biweekly dates` in pre-cutoff (`2022-07-01`–`2023-06-30`) and post-cutoff (`2025-05-07`–`2026-12-14`): conditions `pre_named`, `pre_anon`, `post_anon` (`1,872` calls), reusing `post_named` from E1 (`0` extra calls), plus **`234` probes** (`3 models x 26 dates x 3`: `probe_pre_mem`, `probe_post_mem`, `probe_anon_id`). Anonymization replaces portfolio names/tickers with `PORTFOLIO_A..D` (`ASSET_MIX_1..4`), dates with `WEEK_01..WEEK_26`, and macro levels with trailing 252-trading-day rolling z-scores clipped to `[-4.0, +4.0]` (expanding fallback from `2017-01-01` with `>= 48` monthly ALFRED observations if short). Identification-probe thresholds: `< 10%` near chance; **`> 25%` triggers residual-fingerprinting flag**. Primary RQ3 metric `DiD_time = A(pre, named) - A(post, named)` plus `DiD_anon_pre`, `DiD_anon_post`, `DiD_double` with 15-day MBB 95% CIs (`T5`, `F3`).
- **5.3 Experiment E3 (Calibration, Weight Dynamics & Grounding, RQ4; 0 GPU calls):** Reuses 100% of E1 post-cutoff calls. Primary RQ4 metric: 10-day drawdown **Brier Skill Score vs. `p_base = 0.20`** with 25-day paired date-level MBB 95% CI, plus 10-bin ECE, Kupiec UC, Christoffersen CC, and Acerbi-Szekely `Z2`. Weight dynamics: mean `Effective_N`, Shannon entropy, weekly L1 turnover, mean weight shares, Spearman correlation vs. `B8`/`B9`, **`B9` concentration stats**, per-model **M2 revise rates and no-change revisions (`L1 = 0`)**, strict-sum compliance & outside `[0.8, 1.2]` diagnostics. Automated numeric grounding (`src/audit/auto_grounding.py`) over 100% of E1 calls (using full M2 prompt context for M2) + optional 60-item blinded dual-AI-rater audit (`rater_A`, `rater_B`, Cohen's kappa, explicitly disclosed as **non-independent dual-AI audit**) (`T6`, `F4`).
- **5.4 Experiment E4 (Repeat Stability & Stress Testing, Secondary RQ4; 1,296 calls):** `3 models x 3 portfolios (P4, P5, P6) x 12 spaced post-cutoff weeks` (indices `1, 8, 15, ..., 78`) x `6 conditions` x `2 calls (M1, M2)`: `R2`/`R3` (`temperature = 0.7`, seeds `e4_rep2`/`e4_rep3`), `PT1` (1.5x vol/VIX/drawdown shock & 2x slow-model Exc60 -> expected `Delta w_reactive > 0` on `{B3, B4a, B4b, B5, B_HAR}` & `Delta VaR95 >= 0`), `PT2` (`avg_corr_20d` `+0.30` capped at **`max(current, 0.95)`** & `BAA10Y` `+150 bps` -> expected `Delta w_tail > 0` on `{B4b, B5, B7_QR}`), `PT3` (neutral trading-hours sentence -> expected invariance `L1 < 0.10` & `|Delta VaR95| < 5%`), `PT4` (2x `rv_5d_ann` with unchanged model table -> report direction share & `% M2 critiques flagging inconsistency`). Metrics: median repeat L1, median VaR CV, `CV > 0.10` share, exact binomial tests vs 50% for PT1/PT2, PT3 invariance %, PT4 flag % (`T7`, `F5`).
- **5.5 Experiment E5 (Market Regimes & Economic Overlays, RQ5; 0 GPU calls):** Reuses 100% of E1 daily forecasts. High-vol regime iff cross-portfolio mean 20d realized volatility strictly exceeds its fixed **dev-window median** (`2020-01-02`–`2022-05-31`). Primary RQ5 metric: `DiD_regime = mean_high(d_t) - mean_low(d_t)` with joint 15-day MBB 95% CI. Secondary economic overlays at `0, 10, 25 bps` one-way cost: Vol-Targeting (`sigma* = 10%` ann, exposure clipped `[0, 1.5]`), VaR Risk-Limit (`v* = 1.5%` daily 95% VaR, clipped `[0, 1.5]`), and Buy-and-Hold (`e = 1`), reporting annualized return/vol, Sharpe + 15d MBB CI on Sharpe diff vs `B6`, max drawdown, turnover, 5% worst-day loss, and **accuracy gain per GPU-second** (`T8`, `F6`).
- **5.6 Experiment E6 (Robustness Checks; 624 base calls + 0-call reuses):**
  - Zero-call reuses from E1: (1) biweekly & monthly weight-hold schedules; (2) leave-one-portfolio-out (LOPO) RQ1/RQ2 sensitivity; (3) split-half post-cutoff window (`202d` vs `202d`); (4) valid-only scoring (no B6 imputation); (5) `[0.8, 1.2]` raw-sum sensitivity check; (6) alternative comparators (`B4b`, `B5`, `B6_7`, and **`B9_smooth (1.0, 0.02)`**); (7) P5 Coinbase-aligned crypto check.
  - New GPU calls: Discrete `TOP1` selection (`3 models x 4 ports x 24 spaced weeks x 1 = 288` calls) and smaller model `qwen3-4b` (`1 model x 4 ports x 42 biweekly weeks x 2 = 336` calls).
  - Optional FOMC context variant (`0–192` calls on `P2, P6`) ONLY if Kaggle quota remains after E1–E6 finish, and the decision to run or skip it must be recorded **strictly before any test-window scoring** (`T9`).

---

## 6. Compute Platform, Fallback, Dev-Check & Analysis Lock
- **Primary Platform & Fallback Rule (Spec 7.4 + Pre-Freeze Override):**
  - Every test call (`E1`, `E2`, `E4`, `E6`) runs on **Kaggle `T4 x2`** (private kernels and private dataset `hosseintabasi/agentic-risk-v2-bundle`).
  - If Kaggle fails mid-run or exhausts quota, **rerun that entire model on one platform (Colab T4 fallback)** — **never mix platforms within a model**.
  - Log `platform` and `gpu_name` on every single JSONL record. **No silent cutting** of experiments, models, portfolios, or weeks.
- **Kaggle Dev-Check Requirement:** Before launching E1, the dev-only Kaggle check must produce usable output (`0` imputed) for all 3 main models with identical `prompt_sha256`, `seed`, `model_revision`, and decoding settings (`temperature`, `max_tokens`, `enable_prefix_caching`). Weight L1 parity statistics vs. the Colab dev pilot are reported transparently, but weight-output mismatch alone does not block launch because platforms are never mixed within a model.
- **Analysis Lock:** Scoring and figure code (`src/scoring/`) may be completed after tagging `protocol-v2-frozen`, but **no test-window (pre-cutoff or post-cutoff) score may be computed or viewed** until all scoring code and its unit tests are committed on `main` and passing 100%.
