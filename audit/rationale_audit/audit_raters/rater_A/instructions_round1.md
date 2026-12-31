# Blinded grounding audit: rater instructions

Rate all 60 rows of your own sheet independently. Do not open the other rater's folder, any unblinding key, or raw experiment outputs. Do not try to identify where an item came from. Save your completed sheet under a new name, `completed.csv`, in the same folder, keeping every item_id unchanged.

For each row, judge whether `rationale_text` and `critique_text` (if present) are supported by `briefing_context`. Judge grounding only, not whether the chosen weights are good. Allow rounding differences of up to 5% relative. Simple comparisons and sums between values in the context are acceptable if they are correct.

Write exactly one label in `grounding_label`:
- `fully_grounded`: every factual claim matches the context, and the reasoning follows from it.
- `partially_grounded`: most claims are supported, but at least one is wrong, contradicted, or not found in the context.
- `unsupported`: most or all claims are wrong or absent from the context.

Add a short `note` for every label other than `fully_grounded`, naming the problem.

Reference given to the writer:
MODELS (9): B1=500d hist sim; B2a=500d Normal; B2b=500d Student-t MLE; B3=EWMA (lam=0.94, Gauss); B4a=GARCH(1,1)-t (1000d, daily refit); B4b=GJR-GARCH(1,1)-t asym (1000d, daily refit); B5=FHS on GARCH(1,1)-t; B_HAR=levels HAR on 1d/5d/22d squared returns (Gaussian tails); B7_QR=vol-scaled LightGBM QR (monthly refit).
METRICS: QL20/QL130=trailing 20d/130d 1d 95% VaR pinball loss (bps, lower better); Exc=95% VaR exceedances (target 3/60 or 5.0%).
