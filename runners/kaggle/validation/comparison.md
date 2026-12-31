# Kaggle development check compared with Colab

- Blocking criteria: **FAIL**.
- Numerical parity (non-blocking): **FAIL**.
- Identity mismatches: 9.
- Same call IDs and identical prompt hashes. Differences are Kaggle minus Colab.

| Model | Matched | L1 <= 0.10 | Mean L1 | Effective N difference | Repair difference (pp) | Kaggle s/call | Colab s/call |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen3-8b | 13 | 8/13 (61.5%) | 0.2170 | -0.4500 | 7.69 | 4.456 | 3.824 |
| granite-3.3-8b | 11 | 4/11 (36.4%) | 0.3843 | -0.0261 | 9.09 | 5.436 | 4.989 |
| phi-4-mini | 15 | 14/15 (93.3%) | 0.0667 | -0.1191 | 0.00 | 2.743 | 2.646 |
| Overall | 39 | 26/39 (66.7%) | 0.2063 | -0.2032 | 5.13 | 4.074 | 3.700 |

Seconds per call are amortized generation times, excluding installation and model loading.

## Interpretation

The strict blocking result is FAIL because 9 of 48 same-cell comparisons have different prompt hashes.
All 24 M1 prompt hashes are identical. The 9 differences are all M2 prompts, which include the preceding M1 output.
Among the 39 calls with identical prompt hashes, seeds, model revisions, and decoding settings also match.
All 48 main-model calls are usable on both platforms, with zero imputed outputs.
All 77 Kaggle calls, including 29 auxiliary calls, are usable.

The recorded decision also affects the launch plan: if parity fails, keep each model on a single platform.
This development check and the frozen protocol both use the same padded table format.

## Sensitivity check: all 48 same cells, including changed M2 prompts

| Model | Matched | L1 <= 0.10 | Mean L1 | Effective N difference | Repair difference (pp) |
|---|---:|---:|---:|---:|---:|
| qwen3-8b | 16 | 8/16 (50.0%) | 0.2925 | -0.4568 | 6.25 |
| granite-3.3-8b | 16 | 4/16 (25.0%) | 0.4480 | -0.0677 | 6.25 |
| phi-4-mini | 16 | 14/16 (87.5%) | 0.1112 | -0.1431 | 0.00 |
| Overall | 48 | 26/48 (54.2%) | 0.2839 | -0.2226 | 4.17 |
