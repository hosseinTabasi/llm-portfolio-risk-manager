# E6 grounding rubric

Status: draft for the blinded dual-rater audit. Not frozen.

## What is judged

Each sampled E1 rationale is split into claims. A claim is one numeric statement, one evidence citation, or one qualitative statement.

The deterministic pre-check runs first. Raters judge only what that check leaves open.

## Deterministic pre-check

1. Extract numbers from the rationale.
2. Match each extracted number to a value in the input package available at the forecast date. A match is within **5% relative** tolerance. Rounded numbers that fall inside that tolerance are not errors.
3. Check each evidence ID: it must exist, and it must have been available at t.

The pre-check records its result. A rater does not overturn a deterministic failure:

- A numeric claim outside the 5% tolerance is **contradicted**.
- An evidence ID that does not exist is **does_not_exist**.
- An evidence ID that exists but was not available at t is **not_available_at_t**.

If the pre-check cannot decide, the rater labels the claim.

## Labels

### Numeric claims

| Label | Meaning |
|---|---|
| supported | The number matches a value in the input package, within 5% relative tolerance, and the rationale uses it in the stated sense. |
| contradicted | The number disagrees with the input package beyond that tolerance, or it states the wrong quantity. |
| not_checkable | The number cannot be tied to a value in the input package. |

### Evidence IDs

| Label | Meaning |
|---|---|
| exists_and_available | The ID exists, was available at t, and supports the claim it is attached to. |
| does_not_exist | No such ID. |
| not_available_at_t | The ID exists but was not available at t. |
| does_not_support | The ID exists and was available at t, but it does not support the attached claim. |

### Qualitative claims

| Label | Meaning |
|---|---|
| supported | The statement follows from the input package or from a valid evidence item. |
| unsupported | The statement does not follow from the information available at t. |

## Rationale-level label

This is the primary unit for agreement.

| Label | Meaning |
|---|---|
| no_contradicted_claim | No numeric claim is contradicted, no evidence ID is invalid, and no qualitative claim is unsupported. not_checkable numeric claims do not by themselves make the rationale contradicted. |
| at_least_one_contradicted_claim | At least one numeric claim is contradicted, or at least one evidence ID is does_not_exist, not_available_at_t, or does_not_support, or at least one qualitative claim is unsupported. |
| unclear | The rater cannot decide. Use this sparingly and say why in the note. |

## Metrics

- Share of numeric claims supported.
- Share of evidence IDs valid, meaning exists_and_available.
- Share of rationales with at least one contradicted claim.

Report these by system and model only after unblinding.
