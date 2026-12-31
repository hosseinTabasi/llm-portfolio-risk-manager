# Colab throughput trial

Notebook: `colab/trial_throughput.ipynb`

Trial version: `2026-12-30.3`

Hossein runs this himself on his own free Google Colab account. It uses no paid API, no API key, and no Hugging Face token. All checkpoints are ungated.

## Steps

1. Open `colab/trial_throughput.ipynb` in Google Colab (File > Upload notebook).
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Choose **Runtime > Run all**.
4. When asked, allow Google Drive access. Results go to `MyDrive/agentic_risk_trial/`.
5. If Colab disconnects, open the notebook again and choose **Run all**. Finished batches are skipped.
6. Copy back `trial_summary.json`, `trial_raw.jsonl`, `trial_state.json`, the `errors/` folder, and the `worker_*.log` files from that Drive folder.
7. In the output, note the engine and the vLLM version that ran. If a model times out, the timeout is recorded; send the logs back with the results.

## Runtime

This has not been timed on a T4. The limits below bound the worst case.

- Download and model loading have their own limit of 20 minutes per model (25 minutes on the Transformers fallback). This limit is separate from generation.
- Generation has a limit of 12 minutes per model (15 minutes on the fallback).
- The loop does not start another model after 60 minutes.
- Worst case for one session: 60 minutes plus one model's full load limit and full generation limit, about 92 minutes, plus installation of vLLM. If every model hits both limits, the total across reruns is 4 x (20 + 12) = 128 minutes plus installation. A normal run should be much shorter, because downloads of 2.7 to 6.1 GB and generation of these prompts should finish well inside those limits.

A timeout is recorded and the next model still runs. Finished batches are kept, so a rerun continues.

## Models

OLMo 2 7B Instruct was removed. Its `config.json` sets `max_position_embeddings` to 4096, so `max_model_len=6144` would fail, and 4096 is too short for the study prompts (maximum input 16,000 tokens).

Replacement used in this trial: Mistral-7B-Instruct-v0.3, ungated, Apache-2.0, Hugging Face creation date 2024-05-22, context 32,768. The Stage 2 review asks for this choice to be reconsidered in Stage 3.

Olmo 3 7B Instruct (`allenai/Olmo-3-7B-Instruct`, revision `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc`) was checked and not added to this trial. It is ungated, Apache-2.0, context 65,536, and its model card states a date cutoff of December 2024. It was left for Stage 3 because there is no official 4-bit checkpoint, the community 4-bit file is a third-party conversion, and adding a fifth model would lengthen the trial. Its chat template does not insert a date.

| Key | Checkpoint used on the T4 | Revision | Context | Download | Format |
|---|---|---|---|---|---|
| qwen3-8b | Qwen/Qwen3-8B-AWQ | 4da05a8edb55c6046cce958586c33b61da07bb79 | 40960 | 6.10 GB | AWQ 4-bit |
| granite-3.3-8b | drawais/Granite-3.3-8B-Instruct-AWQ-INT4 | b8e10f889dc1ae7bf649da03342484ae548a4e43 | 131072 | 4.51 GB | compressed-tensors INT4, despite the AWQ name |
| mistral-7b-v0.3 | solidrust/Mistral-7B-Instruct-v0.3-AWQ | 95b1295ddd1a8673117cdc7bd2a4da2a457bb3f7 | 32768 | 4.16 GB | AWQ 4-bit |
| qwen3-4b | Qwen/Qwen3-4B-AWQ | 74d4bd2bd4bff9cafc9345221320bffb08b406a3 | 40960 | 2.67 GB | AWQ 4-bit |

`max_model_len` is 8192 for every model, which is below each model's context length and leaves room for the longest trial prompt plus 1,500 output tokens. The study allows up to 16,000 input tokens, so full runs will need a larger `max_model_len` if memory allows, or capped prompts. The fallback loads the original unquantized repositories with bitsandbytes NF4.

The Granite and Mistral 4-bit files are community conversions. That is acceptable for this throughput trial. For the study runs, prefer official checkpoints where they exist, and record which files were used.

Chat templates were rendered locally from the pinned tokenizers:

- Qwen3 with `enable_thinking=False` ends with an empty think block. Without that argument the empty block is absent, so the notebook always passes it.
- Granite inserts "Today's Date" only when the conversation has no system message. The notebook always sends a system message, and the worker fails the model if the date appears.
- The official Mistral template writes one BOS. Tokenizing that rendered text with the default special-token setting adds a second BOS. The worker tokenizes with `add_special_tokens=False` and checks that Mistral starts with exactly one BOS.
- The solidrust Mistral AWQ tokenizer ships a different template that rejects a system role. The worker overrides it with the official template from mistralai/Mistral-7B-Instruct-v0.3 revision `c170c708c41dac9275d15a8fff4eca08d52bab71`. A template error fails that model. It does not fall back to another rendering.

## Engine

Primary: vLLM 0.36.0, `dtype="float16"`, loading the pre-quantized checkpoints above. Quantization is read from each checkpoint, so the notebook does not pass `quantization` or `load_format`. The bitsandbytes plugin is not used.

If `nvidia-smi` reports a driver CUDA version below 13, the notebook installs vLLM 0.19.0 instead. That wheel links `libcudart.so.12` and requires `torch==2.10.0`. In the 0.19.0 source, AWQ and compressed-tensors WNA16 both have minimum capability 75, and the same arguments used here exist: `dtype`, `revision`, `max_model_len`, `download_dir`, `enable_prefix_caching`, `max_num_seqs`, `StructuredOutputsParams`, and `{"prompt_token_ids": ...}`. If the chosen vLLM fails to install or import, the notebook tries the other vLLM version before the Transformers fallback.

Each model runs in a separate subprocess. GPU memory is released when that process exits. A failed load, crash, or timeout is logged and the next model still runs. The download directory for that model is deleted afterwards.

If one checkpoint fails to load under vLLM, or its load times out, that model only is retried with the Transformers fallback. The other models still use vLLM.

The Transformers fallback uses the installed Transformers with bitsandbytes NF4, in a separate virtual environment with system site packages. The notebook does not downgrade Transformers. The fallback uses at most 6 standard prompts, 2 long prompts and 2 single-prompt timings, batch size 2, and has no constrained JSON decoding. If vLLM was partly installed first, package versions in that environment could clash. That risk is low.

## What it measures

- a warmup call, not timed
- prefill tokens per second from a `max_tokens=1` pass, for the 24 standard prompts and for the 4 longer prompts
- decode tokens per second from full-generation wall time minus that prefill pass
- aggregate batch throughput: output tokens per second over the standard-prompt batch of 24
- single-prompt timing: 3 standard prompts run one at a time
- peak GPU memory
- invalid-output rate, without and with constrained JSON decoding, excluding truncated outputs
- truncation rate, counted separately when `finish_reason` is `length`
- whether 5 identical calls return identical text

`max_new_tokens` is 1,500, matching the spec maximum for forecasts.

The notebook does not use vLLM request metrics. In vLLM 0.36 those fields are `queued_ts`, `scheduled_ts`, `first_token_ts` and `last_token_ts`.

The summary does not report a pinball score on realized outcomes. Those outcomes are stored only so later checks can see them; they are not used to choose prompts, models or decoding settings.

Prompts are built from real adjusted closes of SPY, IEF, TLT, GLD, BTC-USD and ETH-USD, 2024-01-02 through 2025-01-31, embedded in the notebook. Forecast dates are in November and December 2024. January 2025 prices are used only for realized 10-day outcomes. P5 is 40% BTC-USD, 20% ETH-USD, 25% SPY and 15% IEF. Crypto closes are aligned to US trading dates.

There are 24 standard prompts, about 2,200 to 3,400 tokens, and 4 longer prompts, about 3,300 to 4,500 tokens, which include 180 days of portfolio returns.

The summary projects small-tier GPU hours as a range, weighted by each model's share of calls. The low end uses batched seconds per call, scaled to the spec token assumptions (S1 6,000/800, S2-S4 steps 4,000/600, probes 1,500/300). The high end uses single-prompt seconds per call, scaled the same way. Both include model loads and 15% overhead. Full runs will batch agent steps across cells, so realized hours should fall inside this range. Qwen3-4B is assigned the E12 extra-model-size calls, 360 expected and 648 maximum. The remaining calls are split equally across the three main models. If a model has no timing, its share uses the mean of the models that finished, and the summary names it.

## Local checks

The box used to prepare this notebook has no GPU. The notebook was executed end to end with a mock engine, including a simulated interruption and resume, a model that fails to load, and a constrained-decoding failure. The real Transformers generation path was smoke-tested on CPU with SmolLM2-135M-Instruct. vLLM itself was not run.
