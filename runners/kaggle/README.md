# Kaggle runs for v2

All datasets and kernels are private and use the free Kaggle account `hosseintabasi`.
The scripts only read `../project/`.

## Rebuild the package

After the project code settles, rebuild everything with one command:

```bash
cd runners/kaggle
python3 package.py
```

This writes `bundle/`, containing `src/llm/`, its local Python dependencies, all
`data/processed/briefings_*.jsonl`, and SHA-256 checksums.
Use `--include configs/example.json` to add another project file if future code needs it.

`python3 package.py --upload` also creates or updates the private dataset
`hosseintabasi/agentic-risk-v2-bundle`. The controller uploads or reuses this dataset automatically.

## Dry run and local mock test

```bash
python3 controller.py --run-id pilot-1 --experiments pilot
python3 controller.py --run-id mock-1 --experiments pilot --backend mock
../project/.venv/bin/python test_mock.py
```

The controller is a dry run unless `--execute` is supplied. The mock backend always runs locally.

## Launch and resume

Run these to execute the pilot or resume a partial run:

```bash
python3 controller.py --run-id pilot-1 --experiments pilot --execute
# Reattach to an active session or continue a partial run:
python3 controller.py --run-id pilot-1 --execute

python3 controller.py --run-id e1-1 --experiments e1 --execute --approved-test-launch
python3 controller.py --run-id all-1 --experiments all --execute --approved-test-launch
```

Each run freezes its own copy of the bundle and worker. If the project changes,
use a new `--run-id`; existing results will not be mixed with changed code.

Options include `--models`, `--shards`, `--select-shards`, `--conditions`,
`--max-hours`, `--max-sessions`, and `--poll-interval`.
The defaults match Colab: batch size 16, 512 max tokens, raw-sum range 0.25–4.0,
prefix caching enabled, and vLLM 0.36.0. Platform is recorded as `kaggle_t4x2`.

`--experiments all` includes the pilot, E1, E2, E4, and E6.
E3 and E5 reuse existing outputs. Default models are Qwen3-8B, Granite 3.3 8B,
and Phi-4-mini; E6 also runs Qwen3-4B. E6 conditions are filtered separately for each model.

## Execution and checkpoints

- Each GPU runs an independent process with its own model. The worker prefers different models
  on the two GPUs and can split the final model's shards across both GPUs.
- Shards are deterministic and keep each M1 call and its dependent M2 call together.
  With two shards by default, models are loaded once per model group where possible.
- The worker stops at a batch boundary after 7.5 hours and saves a checkpoint.
  Kaggle's timeout provides an additional margin.
- When several experiments are selected, each process reuses the loaded model across those experiments.
- Model weights and caches are stored under `/tmp`. Real runs record cache sizes, disk space,
  and GPU usage in the downloaded `agentic_risk_output/storage.jsonl`.
- The controller downloads and checks every session. To resume, it uploads the verified
  local checkpoint to a separate private dataset for that run and starts a new private kernel.
- A failed session or a session with no progress stops the controller after saving recoverable output.
  Inspect the logs, then rerun the same command to resume.
- `--max-sessions` limits new sessions in one controller invocation.

## Outputs

```text
runs/<run-id>/state.json
runs/<run-id>/sessions/<number>/verification.json
runs/<run-id>/sessions/<number>/...         downloaded kernel output and logs
runs/<run-id>/results/<experiment>_<model>.jsonl
runs/<run-id>/verification.json
```

```bash
python3 controller.py --run-id pilot-1 --status
python3 controller.py --run-id pilot-1 --verify-only
```

Verification checks checksums, JSON syntax, duplicate and unexpected calls, model revisions,
run settings, M1/M2 dependencies, prompt hashes, and preservation of earlier results.
Invalid or imputed model responses are retained as completed records and counted in the report.

## Smoke tests

- `gpu_check/`: private GPU and internet check.
- `vllm_check/`: private vLLM installation and import check.
- Corresponding `*_output/` and `*_remote/` directories contain outputs and remote metadata.

The dual-GPU launcher completed a private development-only run on Kaggle:
`runs/dev-check-1/` contains 77 verified calls across all four models.
The comparison with Colab is in `validation/comparison.md`, and
`python3 validation/acceptance.py` regenerates it.
Cross-session resume has been tested locally with mock inference and simulated transport.
