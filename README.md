# LLM Agents as Portfolio Risk Managers

Reproducibility code and data for **"LLM Agents as Portfolio Risk Managers: Leakage-Controlled Evaluation of Weekly Model Selection and Weighting for Value-at-Risk and Expected Shortfall"** by Hossein Tabasi.

## Overview

Each week, an open-weight large language model acts as a portfolio risk manager. It reads a strictly point-in-time briefing and assigns convex weights to nine standard Value-at-Risk (VaR) and Expected Shortfall (ES) models. Those models then produce the daily forecasts. Two systems are compared: **M1**, a single model call, and **M2**, a proposal followed by a critic-reviewer step. The models are Qwen3-8B, Granite 3.3 8B and Phi-4-mini, evaluated on eight portfolios (P1-P8).

The evaluation uses 85 weekly decision dates and 404 post-cutoff trading days (2025-05-07 to 2026-12-14). It covers:

- **E1**: main post-cutoff evaluation (4,080 calls).
- **E2**: pre-cutoff leakage probes and anonymization contrasts.
- **E4**: repeated calls and stress perturbations.
- **E6**: robustness checks, including TOP1 selection and the smaller Qwen3-4B model.
- A temperature-0 reordered noise-floor diagnostic (216 calls).
- An exploratory variant that adds FOMC statements (192 calls).
- A blinded rationale-grounding audit.

The non-LLM comparators are B6 (equal weights over the nine candidates), B8 (trailing best model) and B9 (normalized Hedge).

## Repository structure

```text
src/data/          Data download and preprocessing, point-in-time access, price cross-checks
src/models/        Nine candidate VaR/ES models and the B6, B8 and B9 comparators
src/llm/           Briefing builder, prompts, checkpointed LLM runner, output validator
src/scoring/       Combination of weighted forecasts, scoring, statistical tests, figures
src/audit/         Blinded rationale-grounding audit analysis
src/agents/, src/stats/   Earlier harness, power and compute-projection utilities used by tests
prompts/           Copy of the prompt templates (src/llm/prompts_v2.py)
runners/kaggle/    Kaggle T4 x2 controller, worker and bundler
runners/colab/     Colab T4 launcher (development pilots and fallback platform)
colab/             Colab throughput-trial notebook
configs/           Seeds, thresholds, output schema
data/raw/          FRED, ALFRED, FOMC statements, SEC EDGAR metadata (Yahoo prices not included)
data/processed/    Processed returns, targets, macro data, documents and briefings
results/forecasts/ Frozen candidate and comparator forecasts
results/llm_outputs/kaggle_v2/  Raw LLM outputs of the four Kaggle stages (gzip JSONL) with checksums
results/pilot/     Development pilot outputs
results/scoring/   Locked scoring tables, figures, summary and generated LaTeX
results/tables/    Rationale audit results (T6b)
audit/             Audit rubric, rater instructions, audit sheets and ratings, diagnostic inputs
protocol/          Frozen protocol (PROTOCOL_v2.md), scientific decision log, frozen bundle hashes
paper/             Manuscript sources and build scripts (ACM format)
supplement/        Online appendix, supplement tables and figures, table scripts
tests/             Test suite
scripts/           scripts/prepare_prices.py restores the Yahoo Finance price files
```

## Setup

Python 3.13 was used. From the repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` pins every package version. Building the manuscript also needs a TeX installation with `pdflatex`, `bibtex` and the ACM `acmart` class.

### Price data

Yahoo Finance prices are not redistributed (see [DATA_LICENSE.md](DATA_LICENSE.md)). Restore them before running the tests or rebuilding data:

```bash
.venv/bin/python scripts/prepare_prices.py
sha256sum -c data/PRICE_CHECKSUMS.sha256
```

The script downloads the prices with `yfinance`, rebuilds `data/processed/prices_full.parquet` and writes the development-window price slices. It then compares SHA-256 checksums with the files used in the study. Yahoo may revise adjusted prices, so a fresh download can differ from the study files.

## Reproducing the study

Run all commands from the repository root with `PYTHONPATH=.`.

### 1. Data

```bash
PYTHONPATH=. .venv/bin/python scripts/prepare_prices.py          # Yahoo prices, processed prices, portfolios, targets
PYTHONPATH=. .venv/bin/python -m src.data.fetch_pit_corpus       # FOMC statements, EDGAR metadata, ALFRED vintages
PYTHONPATH=. .venv/bin/python -m src.data.fetch_macro_v2         # point-in-time FRED/ALFRED macro panel
PYTHONPATH=. .venv/bin/python -m src.data.crosscheck_prices      # second-source price checks (Coinbase, FRED)
PYTHONPATH=. .venv/bin/python -m src.data.check_crypto_alignment # BTC/ETH NYSE alignment check
```

The raw FRED, ALFRED, FOMC and EDGAR files used in the study are included, so these steps reuse them unless a refresh is forced.

### 2. Candidate models and comparators

```bash
PYTHONPATH=. .venv/bin/python -m src.models.standard_baselines   # B1, B2a, B2b, B3, B4a, B4b, B5, B_HAR (and B6)
PYTHONPATH=. .venv/bin/python -m src.models.run_baselines_full
PYTHONPATH=. .venv/bin/python -m src.models.b7_quantile_ml       # B7_QR
PYTHONPATH=. .venv/bin/python -m src.models.combiners_b8_b9      # B8, B9 and results/forecasts/baselines_v2.parquet
```

### 3. Briefings and prompts

```bash
PYTHONPATH=. .venv/bin/python -m src.llm.briefings_v2
```

This writes `data/processed/briefings_{pilot,e1,e2,e4,e6}.jsonl`. The prompt templates are in `src/llm/prompts_v2.py`.

### 4. LLM runs

Kaggle (T4 x2), with the Kaggle CLI authenticated for your own account:

```bash
python runners/kaggle/package.py                      # builds runners/kaggle/bundle
python runners/kaggle/controller.py --run-id e1-frozen-1 --experiments e1 --execute --approved-test-launch
python runners/kaggle/controller.py --run-id e2-e4-e6-frozen-1 --experiments e2,e4,e6 --execute --approved-test-launch
python runners/kaggle/run_frozen.py                   # runs the frozen stages in order and verifies the bundle
```

`run_frozen.py` checks the bundle against `protocol/frozen_bundle_sha256.json`. Four `src/llm` files differ from the frozen bytes only in docstring or comment wording, and their frozen hashes are listed in that file.

Colab (single T4), used for the development pilots and as the fallback platform:

```bash
python runners/colab/run_v2_colab.py --experiment pilot --local-mock   # local mock run
python runners/colab/run_v2_colab.py --experiment pilot               # runs on Colab through the Colab CLI
```

Defaults: batch size 16, `max_tokens` 512, raw-sum range 0.25-4.0, prefix caching enabled, temperature 0.

The shipped raw outputs make it unnecessary to rerun the models to reproduce the scores.

### 5. Validation

Output validation, normalization, repair and B6 imputation are in `src/llm/validator.py`. Input validation for scoring is in `src/scoring/validate_inputs_v2.py`.

### 6. Scoring

Unpack the archived outputs, then score into a directory outside the repository:

```bash
mkdir -p /tmp/llm_outputs
for f in results/llm_outputs/kaggle_v2/*/results/*.jsonl.gz; do
  d=/tmp/llm_outputs/$(basename $(dirname $(dirname $f))); mkdir -p $d; gzip -dc $f > $d/$(basename $f .gz)
done
K=/tmp/llm_outputs
SCORING_UNLOCK_TEST=protocol-v2-frozen-analysis-unlocked PYTHONPATH=. .venv/bin/python -m src.scoring.run_analysis_v2 \
  --e1 "$K/e1-frozen-1/e1_*.jsonl" \
  --e2 "$K/e2-e4-e6-frozen-1/e2_*.jsonl" \
  --e4 "$K/e2-e4-e6-frozen-1/e4_*.jsonl" \
  --e6 "$K/e2-e4-e6-frozen-1/e6_*.jsonl" \
  --noise-floor "$K/e4-noise-1/e1_*.jsonl" \
  --fomc "$K/e6-fomc-1/e6_*.jsonl" \
  --fomc-decision run \
  --out-dir /tmp/scoring_outputs_v2 \
  --unlock-test-scoring --n-perm 500 --n-boot 5000
```

The P5 Coinbase check downloads Coinbase candles unless `--skip-coinbase-fetch` is given or the cache is supplied with `--coinbase-p5-cache results/scoring/coinbase_p5_targets.parquet`.

Rationale audit:

```bash
PYTHONPATH=. .venv/bin/python -m src.audit.rationale_audit_v2   # writes results/tables/T6b_rationale_audit.{csv,json}
```

### 7. Tables, figures and paper

| Output | Source | Command |
|---|---|---|
| T1-T9, F3, noise floor | scoring | produced by `run_analysis_v2` in `<out-dir>/tables/` |
| F1-F6 | scoring | produced by `run_analysis_v2` in `<out-dir>/figures/` |
| Presentation figures | `paper/relabel_figures.py` | `PYTHONPATH=. .venv/bin/python paper/relabel_figures.py` |
| A1 per-portfolio table | saved E1 daily forecasts | `PYTHONPATH=. .venv/bin/python supplement/scripts/build_a1_per_portfolio.py` |
| Corrected supplement T3 and T9 | scoring tables | `PYTHONPATH=. .venv/bin/python supplement/scripts/build_supplement_corrected.py` |
| T6b rationale audit | audit ratings | `PYTHONPATH=. .venv/bin/python -m src.audit.rationale_audit_v2` |
| Manuscript tables and result macros | scoring tables | `PYTHONPATH=. .venv/bin/python paper/generate_results.py --source results/scoring --out paper/generated` |
| Manuscript PDFs | LaTeX sources | `PYTHONPATH=. .venv/bin/python paper/build.py --generated paper/generated --final --identified` |
| Bibliography check | `paper/references_verified.csv` | `.venv/bin/python paper/build_references.py --check` and `.venv/bin/python paper/check_citations.py` |

The locked scoring outputs are in `results/scoring/`. Check them with `cd results/scoring && sha256sum -c SHA256SUMS`, and check the raw outputs with `cd results/llm_outputs/kaggle_v2 && sha256sum -c SHA256SUMS`.

### Tests

```bash
.venv/bin/python scripts/prepare_prices.py   # price files are needed by some tests
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv/bin/python -m pytest -q
```

## Compute

- Test calls ran on Kaggle notebooks with 2 x NVIDIA Tesla T4 GPUs. Development pilots ran on a free Google Colab T4.
- Inference engine: vLLM 0.36.0, 4-bit AWQ checkpoints.

| Model key | Hugging Face repository | Revision |
|---|---|---|
| qwen3-8b | Qwen/Qwen3-8B-AWQ | 4da05a8edb55c6046cce958586c33b61da07bb79 |
| granite-3.3-8b | drawais/Granite-3.3-8B-Instruct-AWQ-INT4 | b8e10f889dc1ae7bf649da03342484ae548a4e43 |
| phi-4-mini | microsoft/Phi-4-mini-instruct | cfbefacb99257ffa30c83adab238a50856ac3083 |
| qwen3-4b | Qwen/Qwen3-4B-AWQ | 74d4bd2bd4bff9cafc9345221320bffb08b406a3 |

## Protocol

`protocol/PROTOCOL_v2.md` is the frozen protocol. `protocol/DECISIONS.md` records the scientific decisions.

## License

Code: MIT, copyright Hossein Tabasi (see [LICENSE](LICENSE)). Data: see [DATA_LICENSE.md](DATA_LICENSE.md).

## Citation

See [CITATION.cff](CITATION.cff).

```bibtex
@software{tabasi_llm_portfolio_risk_manager,
  author  = {Tabasi, Hossein},
  title   = {LLM Agents as Portfolio Risk Managers: Leakage-Controlled Evaluation of Weekly Model Selection and Weighting for Value-at-Risk and Expected Shortfall},
  year    = {2026},
  url     = {https://github.com/hosseinTabasi/llm-portfolio-risk-manager}
}
```
