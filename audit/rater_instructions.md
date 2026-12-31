# E6 rater instructions

For the two auditing raters.

## Independence and blinding

- Rate every item on your sheet. Do not rate only a subset.
- Do not open the other rater's sheet, the unblinding key, or the raw E1 outputs.
- Do not try to infer the model or the system. The sheets omit both.
- The raters share one filesystem. Blinding is by this instruction, not by file permissions. Following it is part of the audit.
- Do not discuss labels with the other rater before both sheets are complete.

## Order

1. Read `audit/grounding_rubric.md`.
2. Use the deterministic pre-check columns already on the sheet. Do not overturn a deterministic failure.
3. Label every claim row.
4. Give one rationale-level label for each item.
5. Leave the model and system blank. They are not on the sheet.
6. Return the completed sheet. Do not edit the item IDs.

## Labels

Claim labels are exactly the rubric labels for that claim type.

Rationale-level labels are exactly:

- `no_contradicted_claim`
- `at_least_one_contradicted_claim`
- `unclear`

## Adjudication

The adjudication rule is fixed before rating:

1. If both raters give the same rationale-level label, that label is final.
2. If they disagree, a third rater adjudicates. The third rater is neither of the two raters. It sees the blinded item and both labels, not the model or the system.
3. If no third rater is available, the disagreement stays unresolved and is reported as a disagreement. It is not forced to one label.
4. Claim-level disagreements follow the same rule.

## Disclosure

The audit is AI-rated and not independent. It is not a human audit. It is not used to validate an LLM judge.

A human spot check by Hossein is optional. It is not required for this audit.
