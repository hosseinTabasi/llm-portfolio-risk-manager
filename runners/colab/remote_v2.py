#!/usr/bin/env python3
"""Remote/local worker for Spec v2 batched LLM runs (Colab T4 or local mock).

Runs each model in a fresh subprocess so GPU VRAM is 100% freed between models,
and publishes atomic snapshot.zip checkpoints periodically + after each model.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_snapshot(work_dir: Path, out_dir: Path, state: dict) -> None:
    files: dict[str, bytes] = {}
    state_bytes = (json.dumps(state, indent=2) + "\n").encode()
    files["state.json"] = state_bytes
    if out_dir.exists():
        for p in sorted(out_dir.glob("*.jsonl")):
            try:
                files[p.name] = p.read_bytes()
            except FileNotFoundError:
                pass
    log_p = work_dir / "worker.log"
    if log_p.exists():
        files["worker.log"] = log_p.read_bytes()[-300000:]
    manifest = {
        "run_id": state["run_id"],
        "status": state["status"],
        "updated_at": time.time(),
        "files": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
        for k, v in files.items():
            z.writestr("files/" + k, v)
    atomic_write(work_dir / "snapshot.zip", buf.getvalue())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    work_dir = Path(cfg["work_dir"])
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    state = {
        "run_id": cfg["run_id"],
        "experiment": cfg["experiment"],
        "backend": cfg["backend"],
        "status": "starting",
        "models_done": [],
        "current_model": None,
        "model_timings": {},
        "error": None,
    }
    stop_evt = threading.Event()

    def snap_loop() -> None:
        while not stop_evt.wait(20.0):
            try:
                write_snapshot(work_dir, out_dir, state)
            except Exception:
                pass

    t = threading.Thread(target=snap_loop, daemon=True)
    t.start()

    try:
        write_snapshot(work_dir, out_dir, state)
        if cfg["backend"] == "vllm":
            state["status"] = "installing_vllm"
            write_snapshot(work_dir, out_dir, state)
            t_inst = time.time()
            chk = subprocess.run([sys.executable, "-c", "import vllm; print(vllm.__version__)"], capture_output=True, text=True)
            if chk.returncode != 0 or "0.36.0" not in chk.stdout:
                p = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm==0.36.0"], capture_output=True, text=True)
                print(f"pip install vllm==0.36.0 rc={p.returncode} in {time.time()-t_inst:.1f}s", flush=True)
                if p.returncode != 0:
                    raise RuntimeError(f"vllm install failed: {p.stderr[-1500:]}")
            else:
                print(f"vllm already installed: {chk.stdout.strip()}", flush=True)

        env = dict(os.environ)
        env["PYTHONPATH"] = str(work_dir / "code")
        env["TOKENIZERS_PARALLELISM"] = "false"

        state["status"] = "running"
        for mkey in cfg["models"]:
            state["current_model"] = mkey
            write_snapshot(work_dir, out_dir, state)
            out_jsonl = out_dir / f"{cfg['experiment']}_{mkey}.jsonl"
            t0 = time.time()
            print(f"\n=== Running model={mkey} backend={cfg['backend']} out={out_jsonl} ===", flush=True)
            cmd = [
                sys.executable, "-u", "-m", "src.llm.runner_v2",
                "--briefings", str(work_dir / cfg["briefings_file"]),
                "--out", str(out_jsonl),
                "--model", mkey,
                "--backend", cfg["backend"],
                "--batch-size", str(cfg.get("batch_size", 16)),
                "--max-tokens", str(cfg.get("max_tokens", 512)),
                "--min-raw-sum", str(cfg.get("min_raw_sum", 0.25)),
                "--max-raw-sum", str(cfg.get("max_raw_sum", 4.0)),
                "--run-id", str(cfg["run_id"]),
                "--platform", str(cfg.get("platform", "colab_t4" if cfg["backend"] == "vllm" else "local_mock")),
            ]
            if cfg.get("conditions"):
                cmd.extend(["--conditions", str(cfg["conditions"])])
            if cfg.get("disable_prefix_caching"):
                cmd.append("--disable-prefix-caching")
            p = subprocess.run(cmd, env=env, cwd=str(work_dir / "code"))
            elapsed = round(time.time() - t0, 2)
            print(f"=== Finished model={mkey} rc={p.returncode} elapsed={elapsed}s ===", flush=True)
            if p.returncode != 0:
                raise RuntimeError(f"Model {mkey} failed with exit code {p.returncode}")
            state["models_done"].append(mkey)
            state["model_timings"][mkey] = elapsed
            write_snapshot(work_dir, out_dir, state)

        state["current_model"] = None
        state["status"] = "completed"
        write_snapshot(work_dir, out_dir, state)
        return 0
    except Exception as exc:
        state["status"] = "failed"
        state["error"] = str(exc)
        write_snapshot(work_dir, out_dir, state)
        print(f"WORKER ERROR: {exc}", flush=True)
        return 1
    finally:
        stop_evt.set()
        t.join(timeout=2.0)


if __name__ == "__main__":
    sys.exit(main())
