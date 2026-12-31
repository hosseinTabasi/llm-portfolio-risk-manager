**Compute status: ASSUMED (Conservative_T4_assumed).** Headline estimates credit no prefix-caching saving.

| Model | Source | Batched prefill tok/s | Batched decode tok/s | Load seconds |
|---|---|---:|---:|---:|
| qwen3-8b | ASSUMED | 1,200.0 | 90.0 | 180.0 |
| granite-3.3-8b | ASSUMED | 1,200.0 | 90.0 | 180.0 |
| phi-4-mini | ASSUMED | 1,200.0 | 90.0 | 180.0 |
| qwen3-4b | ASSUMED | 1,200.0 | 90.0 | 180.0 |
| large_fourth_model | ASSUMED equal to the average of the three main models (fourth Large-tier model not specified) | 1,200.0 | 90.0 | 180.0 |

| Experiment | (a) Draft expected calls | (a) Draft worst-case calls | (b) Spec Large expected calls | (b) Spec Large worst-case calls |
|---|---:|---:|---:|---:|
| Prompt_dev | 200 | 200 | 200 | 200 |
| Pilot | 1,615 | 2,268 | 1,435 | 2,016 |
| E1_Main | 143,520 | 201,600 | 34,445 | 48,384 |
| E2_Leakage | 65,664 | 91,800 | 26,266 | 36,720 |
| E3_Ablations_6 | 13,910 | 20,160 | 13,910 | 20,160 |
| E4_Stability | 7,452 | 11,664 | 4,416 | 6,912 |
| E8_Stress | 12,917 | 18,144 | 2,944 | 4,608 |
| E12_Robustness | 12,213 | 17,532 | 7,618 | 11,232 |
| E6_Grounding_judge | 80 | 80 | 120 | 120 |
| **Total** | **257,571** | **363,448** | **91,354** | **130,352** |

Calendar time assumes one free Colab account with **2, 3, or 4 GPU hours per day** (an assumption, unless overridden on the command line). GPU hours include one model load per session, 15% interruption overhead, and the expected repair allowance of 15%. Spec Large follows C.7, including its **four** main models.

| Design | Case | Calls | Batched GPU hours (2 / 3 / 4 h/day) | Calendar days at assumed 2 / 3 / 4 GPU h/day |
|---|---|---:|---:|---:|
| (a) Current draft | Expected | 257,571 | 588.1 / 583.4 / 581.0 | 295 / 195 / 146 |
| (a) Current draft | Worst case | 363,448 | 821.5 / 814.7 / 811.4 | 411 / 272 / 203 |
| (b) Spec Large | Expected | 91,354 | 207.2 / 205.6 / 204.7 | 104 / 69 / 52 |
| (b) Spec Large | Worst case | 130,352 | 292.9 / 290.4 / 289.3 | 147 / 97 / 73 |

**Separate sensitivity only — not included in the headline:** hypothetical prefix-caching reductions of 40% and 60% in **prefill** time.

| Design | Prefill saving assumed | Expected GPU hours | Worst-case GPU hours |
|---|---:|---:|---:|
| (a) Current draft | 40% | 498.9 | 696.3 |
| (a) Current draft | 60% | 456.7 | 637.1 |
| (b) Spec Large | 40% | 175.6 | 248.1 |
| (b) Spec Large | 60% | 160.7 | 226.9 |

Sensitivity GPU hours use one session per day at an assumed 3 GPU hours/day.

**Compute status: ASSUMED (Mid_T4_assumed).** Headline estimates credit no prefix-caching saving.

| Model | Source | Batched prefill tok/s | Batched decode tok/s | Load seconds |
|---|---|---:|---:|---:|
| qwen3-8b | ASSUMED | 2,400.0 | 180.0 | 120.0 |
| granite-3.3-8b | ASSUMED | 2,400.0 | 180.0 | 120.0 |
| phi-4-mini | ASSUMED | 2,400.0 | 180.0 | 120.0 |
| qwen3-4b | ASSUMED | 2,400.0 | 180.0 | 120.0 |
| large_fourth_model | ASSUMED equal to the average of the three main models (fourth Large-tier model not specified) | 2,400.0 | 180.0 | 120.0 |

| Experiment | (a) Draft expected calls | (a) Draft worst-case calls | (b) Spec Large expected calls | (b) Spec Large worst-case calls |
|---|---:|---:|---:|---:|
| Prompt_dev | 200 | 200 | 200 | 200 |
| Pilot | 1,615 | 2,268 | 1,435 | 2,016 |
| E1_Main | 143,520 | 201,600 | 34,445 | 48,384 |
| E2_Leakage | 65,664 | 91,800 | 26,266 | 36,720 |
| E3_Ablations_6 | 13,910 | 20,160 | 13,910 | 20,160 |
| E4_Stability | 7,452 | 11,664 | 4,416 | 6,912 |
| E8_Stress | 12,917 | 18,144 | 2,944 | 4,608 |
| E12_Robustness | 12,213 | 17,532 | 7,618 | 11,232 |
| E6_Grounding_judge | 80 | 80 | 120 | 120 |
| **Total** | **257,571** | **363,448** | **91,354** | **130,352** |

Calendar time assumes one free Colab account with **2, 3, or 4 GPU hours per day** (an assumption, unless overridden on the command line). GPU hours include one model load per session, 15% interruption overhead, and the expected repair allowance of 15%. Spec Large follows C.7, including its **four** main models.

| Design | Case | Calls | Batched GPU hours (2 / 3 / 4 h/day) | Calendar days at assumed 2 / 3 / 4 GPU h/day |
|---|---|---:|---:|---:|
| (a) Current draft | Expected | 257,571 | 291.7 / 290.1 / 289.3 | 146 / 97 / 73 |
| (a) Current draft | Worst case | 363,448 | 407.4 / 405.1 / 404.0 | 204 / 136 / 102 |
| (b) Spec Large | Expected | 91,354 | 102.8 / 102.3 / 102.0 | 52 / 35 / 26 |
| (b) Spec Large | Worst case | 130,352 | 145.3 / 144.4 / 144.0 | 73 / 49 / 37 |

**Separate sensitivity only — not included in the headline:** hypothetical prefix-caching reductions of 40% and 60% in **prefill** time.

| Design | Prefill saving assumed | Expected GPU hours | Worst-case GPU hours |
|---|---:|---:|---:|
| (a) Current draft | 40% | 248.1 | 346.3 |
| (a) Current draft | 60% | 227.1 | 316.8 |
| (b) Spec Large | 40% | 87.3 | 123.4 |
| (b) Spec Large | 60% | 80.0 | 112.8 |

Sensitivity GPU hours use one session per day at an assumed 3 GPU hours/day.

**Compute status: ASSUMED (Optimistic_T4_assumed).** Headline estimates credit no prefix-caching saving.

| Model | Source | Batched prefill tok/s | Batched decode tok/s | Load seconds |
|---|---|---:|---:|---:|
| qwen3-8b | ASSUMED | 4,000.0 | 300.0 | 90.0 |
| granite-3.3-8b | ASSUMED | 4,000.0 | 300.0 | 90.0 |
| phi-4-mini | ASSUMED | 4,000.0 | 300.0 | 90.0 |
| qwen3-4b | ASSUMED | 4,000.0 | 300.0 | 90.0 |
| large_fourth_model | ASSUMED equal to the average of the three main models (fourth Large-tier model not specified) | 4,000.0 | 300.0 | 90.0 |

| Experiment | (a) Draft expected calls | (a) Draft worst-case calls | (b) Spec Large expected calls | (b) Spec Large worst-case calls |
|---|---:|---:|---:|---:|
| Prompt_dev | 200 | 200 | 200 | 200 |
| Pilot | 1,615 | 2,268 | 1,435 | 2,016 |
| E1_Main | 143,520 | 201,600 | 34,445 | 48,384 |
| E2_Leakage | 65,664 | 91,800 | 26,266 | 36,720 |
| E3_Ablations_6 | 13,910 | 20,160 | 13,910 | 20,160 |
| E4_Stability | 7,452 | 11,664 | 4,416 | 6,912 |
| E8_Stress | 12,917 | 18,144 | 2,944 | 4,608 |
| E12_Robustness | 12,213 | 17,532 | 7,618 | 11,232 |
| E6_Grounding_judge | 80 | 80 | 120 | 120 |
| **Total** | **257,571** | **363,448** | **91,354** | **130,352** |

Calendar time assumes one free Colab account with **2, 3, or 4 GPU hours per day** (an assumption, unless overridden on the command line). GPU hours include one model load per session, 15% interruption overhead, and the expected repair allowance of 15%. Spec Large follows C.7, including its **four** main models.

| Design | Case | Calls | Batched GPU hours (2 / 3 / 4 h/day) | Calendar days at assumed 2 / 3 / 4 GPU h/day |
|---|---|---:|---:|---:|
| (a) Current draft | Expected | 257,571 | 174.3 / 173.6 / 173.3 | 88 / 58 / 44 |
| (a) Current draft | Worst case | 363,448 | 243.5 / 242.5 / 241.9 | 122 / 81 / 61 |
| (b) Spec Large | Expected | 91,354 | 61.5 / 61.1 / 61.0 | 31 / 21 / 16 |
| (b) Spec Large | Worst case | 130,352 | 86.8 / 86.4 / 86.3 | 44 / 29 / 22 |

**Separate sensitivity only — not included in the headline:** hypothetical prefix-caching reductions of 40% and 60% in **prefill** time.

| Design | Prefill saving assumed | Expected GPU hours | Worst-case GPU hours |
|---|---:|---:|---:|
| (a) Current draft | 40% | 148.5 | 207.2 |
| (a) Current draft | 60% | 135.9 | 189.6 |
| (b) Spec Large | 40% | 52.3 | 73.8 |
| (b) Spec Large | 60% | 47.8 | 67.6 |

Sensitivity GPU hours use one session per day at an assumed 3 GPU hours/day.
