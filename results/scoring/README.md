# Final scoring outputs

Outputs of the single final scoring run (see run_metadata.json for the command).
Includes all scoring tables, figures, analysis summary, Coinbase comparison cache, saved E1 daily
forecasts (forecasts_e1_daily.parquet), and generated manuscript LaTeX (paper/).
The scoring inputs are archived in results/llm_outputs/kaggle_v2/. Daily combined forecasts can be
reproduced from those inputs and the frozen baselines.
The regenerated blinded audit sheets are omitted; the official rationale audit is in results/tables/.
Absolute paths in the metadata were replaced by repository-relative paths; SHA256SUMS was updated for
those edited metadata files. All tables, figures, and forecasts are byte-identical to the scoring run.
