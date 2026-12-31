# Prompts

`prompts_v2.py` is a copy of `src/llm/prompts_v2.py`, which builds the system prompt and the M1 and M2
user prompts. The weekly briefings (data blocks) are built by `src/llm/briefings_v2.py` and stored in
`data/processed/briefings_{pilot,e1,e2,e4,e6}.jsonl`. The exploratory FOMC briefings are in
`audit/fomc_v2/briefings_e6.jsonl`, and the noise-floor briefings are in `audit/noise_floor_v2/briefings_e1.jsonl`.
The code imports `src/llm/prompts_v2.py`; edit that file, not this copy.
