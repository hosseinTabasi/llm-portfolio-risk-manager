"""Resumable, idempotent, sharded experiment runner (config-driven).

Features:
- Parameterized design config (models, systems, portfolios, dates/schedule,
  experiments) so either the full or a reduced design drops in unchanged.
- Nested-subset date ordering: weekly dates first -> twice-weekly -> remaining
  daily dates, so a partial run still yields a clean, evenly spaced subset.
- Sharding across GPUs (--shard-index / --num-shards).
- Enforces ONE MODEL PER GPU TYPE / ATTENTION BACKEND by checking any existing
  records in the output JSONL for the same model_key.
- Idempotent resume via cell_key deduplication; writes checkpoints every batch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import yaml

from src.agents.backends import LLMBackend, MockBackend
from src.agents.harness import CellSpec, run_batch_cells
from src.agents.prompts import EncodingMode
from src.agents.schema import ForecastWriter
from src.agents.tools import ToolCache
from src.data.pit_access import PITDataset


def order_dates_nested(dates: list[str]) -> list[str]:
    """Order dates into nested waves:
    Wave 1: weekly (last trading day of each ISO week)
    Wave 2: mid-week day (completes twice-weekly)
    Wave 3: remaining daily dates
    Within each wave, dates are sorted chronologically.
    """
    if not dates:
        return []
    ts = pd.to_datetime(dates)
    df = pd.DataFrame({"date": dates, "ts": ts})
    iso = ts.isocalendar()
    df["wk"] = iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)

    wave1_idx = set()
    wave2_idx = set()
    for _, grp in df.groupby("wk", sort=False):
        idxs = list(grp.index)
        wave1_idx.add(idxs[-1])
        if len(idxs) >= 3:
            wave2_idx.add(idxs[len(idxs) // 2])
        elif len(idxs) == 2:
            wave2_idx.add(idxs[0])

    w1 = [dates[i] for i in range(len(dates)) if i in wave1_idx]
    w2 = [dates[i] for i in range(len(dates)) if i in wave2_idx and i not in wave1_idx]
    w3 = [dates[i] for i in range(len(dates)) if i not in wave1_idx and i not in wave2_idx]
    return w1 + w2 + w3


def select_dates(all_dates: list[str], n_dates: int | None) -> list[str]:
    if n_dates is None or n_dates >= len(all_dates):
        return list(all_dates)
    idx = np.linspace(0, len(all_dates) - 1, n_dates, dtype=int)
    return [all_dates[i] for i in idx]


def enforce_single_gpu_per_model(writer: ForecastWriter, backend: LLMBackend, allow_mixed: bool = False) -> None:
    if allow_mixed:
        return
    existing = writer.read_all()
    for row in existing:
        if row.get("model_key") == backend.info.model_key:
            prev_gpu = row.get("gpu_type")
            prev_attn = row.get("attention_backend")
            if prev_gpu and prev_gpu != backend.info.gpu_type:
                raise RuntimeError(
                    f"Mixed GPU type for model {backend.info.model_key}: existing={prev_gpu}, current={backend.info.gpu_type}"
                )
            if prev_attn and prev_attn != backend.info.attention_backend:
                raise RuntimeError(
                    f"Mixed attention backend for model {backend.info.model_key}: existing={prev_attn}, current={backend.info.attention_backend}"
                )


def run_experiment(
    config: dict[str, Any],
    dataset: PITDataset,
    backend: LLMBackend,
    output_path: Path,
    *,
    shard_index: int = 0,
    num_shards: int = 1,
    batch_size: int = 16,
    allow_mixed_gpu: bool = False,
    anchors_b6: dict[tuple[str, str], dict[str, float]] | None = None,
) -> dict[str, Any]:
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"Invalid shard {shard_index}/{num_shards}")

    writer = ForecastWriter(output_path)
    enforce_single_gpu_per_model(writer, backend, allow_mixed=allow_mixed_gpu)
    completed = writer.load_completed_keys()

    run_id = str(config.get("run_id", "run-001"))
    experiment = str(config.get("experiment", "E1"))
    window = str(config.get("window", "dev"))
    methods = list(config.get("methods", ["S1", "S2", "S3", "S4"]))
    portfolios = list(config.get("portfolios", ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]))
    conditions = list(config.get("conditions", ["named"]))
    repeats = int(config.get("repeats", 1))
    encoding: EncodingMode = config.get("encoding", "bps")
    concise = bool(config.get("concise_rationale", True))

    # Date range from config, ordered into nested waves so partial runs are usable
    start_d, end_d = config["date_range"]
    raw_dates = [
        d.strftime("%Y-%m-%d")
        for d in dataset.portfolio_returns.index
        if start_d <= d.strftime("%Y-%m-%d") <= end_d
    ]
    chosen = select_dates(raw_dates, config.get("n_dates"))
    ordered_dates = order_dates_nested(chosen)

    # Shard by date index so all portfolios on a given date stay together (maximizes prefix cache hits!)
    sharded_dates = [d for i, d in enumerate(ordered_dates) if i % num_shards == shard_index]

    pending: list[CellSpec] = []
    for dt in sharded_dates:
        for cond in conditions:
            for m in methods:
                for pid in portfolios:
                    for rep in range(1, repeats + 1):
                        spec = CellSpec(
                            run_id=run_id, experiment=experiment, method=m,
                            portfolio=pid, forecast_date=dt, window=window,
                            condition=cond, repeat=rep,
                        )
                        key = "|".join([experiment, m, backend.info.model_key, pid, dt, cond, str(rep)])
                        if key not in completed:
                            pending.append(spec)

    cache = ToolCache()
    written = 0
    for i in range(0, len(pending), batch_size):
        chunk = pending[i : i + batch_size]
        recs = run_batch_cells(
            chunk, dataset, backend,
            anchors_b6=anchors_b6,
            tool_cache=cache,
            encoding=encoding,
            concise_rationale=concise,
        )
        writer.write_many(recs)
        written += len(recs)

    return {
        "run_id": run_id,
        "model_key": backend.info.model_key,
        "shard": f"{shard_index}/{num_shards}",
        "total_sharded_dates": len(sharded_dates),
        "skipped_existing": len(sharded_dates) * len(conditions) * len(methods) * len(portfolios) * repeats - len(pending),
        "written": written,
        "tool_cache_hits": cache.hits,
        "tool_cache_misses": cache.misses,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable sharded experiment runner")
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model-key", default="qwen3-8b")
    ap.add_argument("--backend", choices=["mock"], default="mock")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    ds = PITDataset()
    backend = MockBackend(model_key=args.model_key)
    summary = run_experiment(
        cfg, ds, backend, Path(args.output),
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
