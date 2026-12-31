# Blinded grounding audit: rater instructions (round 2)

Rate all 60 rows of your own round-2 sheet, `rater_A_v2.csv` or `rater_B_v2.csv`, depending on which folder is yours. This round uses the same items with additional weight information. Start from the round-2 sheet and rate every row afresh.

Save your result as a new file named `completed_v2.csv` in the same folder. Keep all columns and every `item_id` unchanged. Do not overwrite the round-2 sheet or any file from the previous round.

## What to judge

For each row, judge whether `rationale_text` and `critique_text` (if present) are supported by `briefing_context`. Judge grounding only, not whether the chosen weights are good.

Every context now ends with **FINAL WEIGHTS OF THIS ITEM**: the item's own final normalized weights for all 9 candidate risk models and its Effective_N. Critic items also include **PROPOSAL REVIEWED BY THIS CRITIC**: the weights and Effective_N exactly as shown to that critic.

- Check claims about weights, concentration, Effective_N and reallocation against the shown weights. Weights are fractions between 0 and 1 (0.25 means 25%). Effective_N = 1 / sum of squared weights: 1 means all weight is on one candidate, and 9 means equal weights across all nine.
- For critic items, compare statements about the reviewed proposal with the proposal, and statements about the resulting allocation with the final weights. Check reallocation claims by comparing the proposal with the final weights.
- Allow rounding differences of up to **5% relative** (relative to the value in the context). For example, a stated value between 95 and 105 is acceptable for a context value of 100. A zero weight means no allocation. Displayed weights and Effective_N are rounded, so displayed weights may add up to slightly more or less than 1. Simple comparisons and sums between values in the context are acceptable if they are correct.
- Treat recommendations and judgments as reasoning, not as factual claims. Do not require a recommendation (for example, "diversify the weights") to appear explicitly in the context. Judge only whether it follows from the context. If a recommendation rests on a factual premise that the context contradicts, or recommends something the context gives no basis for, it does not follow.
- If a statement mixes a factual claim with a recommendation, check the factual part against the context and judge the recommendation as reasoning.

## Labels

Write exactly one label in `grounding_label`:
- `fully_grounded`: every factual claim matches the context, and the reasoning follows from it.
- `partially_grounded`: most claims are supported, but at least one is wrong, contradicted, or not found in the context.
- `unsupported`: most or all claims are wrong or absent from the context.

Add a short `note` for every label other than `fully_grounded`, naming the problem.

## Independence

- Work independently. Do not open the other rater's folder, any unblinding key, or raw experiment outputs.
- Do not discuss the items or your labels with the other rater, and do not share your sheet.
- Base your labels on the current round-2 context. Do not reuse or consult previous-round labels.
- Do not try to identify where an item came from, and use only the context shown in the row.

## Reference given to the writer

MODELS (9): B1=500d hist sim; B2a=500d Normal; B2b=500d Student-t MLE; B3=EWMA (lam=0.94, Gauss); B4a=GARCH(1,1)-t (1000d, daily refit); B4b=GJR-GARCH(1,1)-t asym (1000d, daily refit); B5=FHS on GARCH(1,1)-t; B_HAR=levels HAR on 1d/5d/22d squared returns (Gaussian tails); B7_QR=vol-scaled LightGBM QR (monthly refit).
METRICS: QL20/QL130=trailing 20d/130d 1d 95% VaR pinball loss (bps, lower better); Exc=95% VaR exceedances (target 3/60 or 5.0%).

## Worked examples

These shortened examples come from items outside your 60-item sheet. Only the relevant parts of each context are shown.
### Example 1: `fully_grounded`

Context (shortened):

```text
FINAL WEIGHTS OF THIS ITEM (normalized):
- Weights: {"B1":0.0,"B2a":0.0,"B2b":0.1429,"B3":0.2381,"B4a":0.0,"B4b":0.2857,"B5":0.0476,"B_HAR":0.0952,"B7_QR":0.1905}
- Effective_N=4.85 (1.0=single, 9.0=equal)

PROPOSAL REVIEWED BY THIS CRITIC (as shown to this critic):
- Weights: {"B1":0.0,"B2a":0.0,"B2b":0.1429,"B3":0.2381,"B4a":0.0,"B4b":0.2857,"B5":0.0476,"B_HAR":0.0952,"B7_QR":0.1905}
- Effective_N=4.85 (1.0=single, 9.0=equal)
```

- `critique_text`: Effective_N=4.85 is acceptable for diversified models; no excessive concentration

**Label: `fully_grounded`.** The reviewed proposal has Effective_N=4.85, and its largest weight is 0.2857 (B4b). The numerical value is exact. Considering this diversification acceptable is a judgment that follows from the shown weights. The kept final weights are the same.

### Example 2: `partially_grounded`

Context (shortened):

```text
- Annualized Vol (%): 5d=4.89, 20d=9.26, 60d=9.61 | VolRatio(5d/60d)=0.51

FINAL WEIGHTS OF THIS ITEM (normalized):
- Weights: {"B1":0.1,"B2a":0.1,"B2b":0.1,"B3":0.2,"B4a":0.1,"B4b":0.1,"B5":0.1,"B_HAR":0.1,"B7_QR":0.1}
- Effective_N=8.33 (1.0=single, 9.0=equal)

PROPOSAL REVIEWED BY THIS CRITIC (as shown to this critic):
- Weights: {"B1":0.0714,"B2a":0.0714,"B2b":0.0714,"B3":0.0714,"B4a":0.0714,"B4b":0.0714,"B5":0.0714,"B_HAR":0.0714,"B7_QR":0.4286}
- Effective_N=4.45 (1.0=single, 9.0=equal)
```

- `critique_text`: Excessive concentration in B7_QR, under-coverage risk during rising volatility
- `rationale_text`: Diversify weights to reduce B7_QR concentration

**Label: `partially_grounded`.** B7_QR has the largest proposed weight, 0.4286, so the concentration claim is supported, and the recommendation to reduce it and diversify follows from that; the final B7_QR weight is 0.1 and Effective_N rises from 4.45 to 8.33. However, the claim of rising volatility is contradicted: 5-day volatility is 4.89%, below 20-day volatility (9.26%) and 60-day volatility (9.61%). Note: "States that volatility is rising, but 5-day volatility is well below 20-day and 60-day volatility."

### Example 3: `unsupported`

Context (shortened):

```text
- Annualized Vol (%): 5d=17.27, 20d=17.90, 60d=19.66 | VolRatio(5d/60d)=0.88

FINAL WEIGHTS OF THIS ITEM (normalized):
- Weights: {"B1":0.0988,"B2a":0.0988,"B2b":0.1481,"B3":0.1234,"B4a":0.1234,"B4b":0.1234,"B5":0.1234,"B_HAR":0.0988,"B7_QR":0.0618}
- Effective_N=8.62 (1.0=single, 9.0=equal)

PROPOSAL REVIEWED BY THIS CRITIC (as shown to this critic):
- Weights: {"B1":0.0889,"B2a":0.0889,"B2b":0.1333,"B3":0.1111,"B4a":0.1111,"B4b":0.1111,"B5":0.1111,"B_HAR":0.0889,"B7_QR":0.1556}
- Effective_N=8.69 (1.0=single, 9.0=equal)
```

- `critique_text`: Excessive concentration in B7_QR, under-coverage risk during rising volatility
- `rationale_text`: Balance weights to reduce B7_QR concentration

**Label: `unsupported`.** The reviewed proposal is already highly diversified (Effective_N=8.69), and B7_QR has only 0.1556. Volatility is declining: 5-day volatility is 17.27%, below 20-day volatility (17.90%) and 60-day volatility (19.66%). Both factual claims are contradicted, and the recommendation to reduce B7_QR concentration rests on the incorrect concentration claim. Note: "The proposal is already diversified and volatility is declining; the recommendation does not follow."
