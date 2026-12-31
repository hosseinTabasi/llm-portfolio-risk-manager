#!/usr/bin/env python3
"""Sequential controller for the frozen Kaggle experiments."""
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from worker import write_json, verify_bundle

BUNDLE = BASE / "bundle"
EXPECTED = "b5ed0b578fb230ad9d500e557d4691716df91a19c5d3b5bf126e6e841e0661c6"
PYTHON = str(BASE.parents[1] / ".venv/bin/python")
STATUS = BASE / "frozen_status.json"
BACKOFF = [60, 180, 600]


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


started = now()
status = {
    "stage": "preflight", "state": "starting", "pid": os.getpid(),
    "started_at": started, "stage_started_at": started, "updated_at": started,
    "finished_at": None, "attempt": 0, "error": None, "completed_stages": {},
}


def update(**kw):
    status.update(kw)
    status["updated_at"] = now()
    write_json(STATUS, status)


def terminate(signum, frame):
    raise RuntimeError(f"Controller received signal {signum}")


def check_bundle():
    m = verify_bundle(BUNDLE, EXPECTED)
    for rel, digest in m["files"].items():
        frozen = json.loads((BASE.parents[1] / "protocol/frozen_bundle_sha256.json").read_text())["files"]
        if rel not in frozen:
            raise RuntimeError(f"File absent from frozen protocol: {rel}")
        if frozen[rel] != digest:
            raise RuntimeError(f"Bundle differs from frozen protocol: {rel}")
    log(f"Bundle matches protocol-v2-frozen: {EXPECTED}")


def health(run):
    d = BASE / "runs" / run
    state = json.loads((d / "state.json").read_text())
    cfg = state["config"]
    if cfg["bundle_id"] != EXPECTED or cfg["settings"]["batch_size"] != 16:
        raise RuntimeError("Run used an unexpected bundle or batch size")
    v = json.loads((d / "verification.json").read_text())
    if not v["complete"] or v["remaining"] or state.get("active"):
        raise RuntimeError("Run is not complete")
    groups = {}
    total = Counter()
    for p in sorted((d / "results").glob("*.jsonl")):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = f"{r['experiment']}/{r['model_key']}/{r['system']}"
            for c in (groups.setdefault(key, Counter()), total):
                c["calls"] += 1
                c["status:" + str(r["status"])] += 1
                c["repairs"] += int(bool(r["repair_used"]))
                c["imputed"] += int(r["status"] == "imputed")
    if total["calls"] != v["expected"]:
        raise RuntimeError("Health summary count differs from verified count")

    def summary(c):
        n = c["calls"]
        counts = {k[7:]: val for k, val in sorted(c.items()) if k.startswith("status:")}
        return {
            "calls": n,
            "status_counts": counts,
            "status_rates": {k: val / n for k, val in counts.items()},
            "repairs": c["repairs"],
            "repair_rate": c["repairs"] / n if n else None,
            "imputed": c["imputed"],
            "imputation_rate": c["imputed"] / n if n else None,
        }

    dest = BASE / f"frozen_health_{run}.json"
    write_json(dest, {
        "run_id": run,
        "verified_at": now(),
        "completeness": {
            "expected": v["expected"], "completed": v["completed"],
            "remaining": v["remaining"], "complete": v["complete"],
            "by_experiment_model": v["groups"],
        },
        "overall": summary(total),
        "by_experiment_model_system": {k: summary(c) for k, c in sorted(groups.items())},
    })
    log(f"Health summary written: {dest}")


def call(cmd):
    log("Command: " + " ".join(cmd))
    return subprocess.run(cmd, cwd=BASE, check=False).returncode


def main():
    failed = False
    with open(BASE / "frozen_run.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("Another frozen-run controller is already active.")
            return 1
        signal.signal(signal.SIGTERM, terminate)
        signal.signal(signal.SIGINT, terminate)
        signal.signal(signal.SIGHUP, terminate)
        try:
            if STATUS.exists():
                status["completed_stages"] = json.loads(STATUS.read_text()).get("completed_stages", {})
            update()
            log(f"Controller started, pid {os.getpid()}")
            stages = [
                ("e1-frozen-1", ["--experiments", "e1", "--models", "qwen3-8b,granite-3.3-8b,phi-4-mini"]),
                ("e2-e4-e6-frozen-1", ["--experiments", "e2,e4,e6"]),
            ]
            for run, opts in stages:
                update(stage=run, state="preflight", stage_started_at=now(), attempt=0, error=None)
                check_bundle()
                basecmd = [PYTHON, "-u", str(BASE / "controller.py"), "--run-id", run]
                cmd = basecmd + opts + [
                    "--batch-size", "16", "--bundle", str(BUNDLE), "--runs-dir", str(BASE / "runs"),
                    "--execute", "--approved-test-launch",
                ]
                error = None
                for attempt in range(1, len(BACKOFF) + 2):
                    update(state="running", attempt=attempt, error=error)
                    error = None
                    log(f"Starting {run}, attempt {attempt}/{len(BACKOFF)+1}")
                    rc = call(cmd)
                    if rc == 0:
                        update(state="verifying")
                        rc = call(basecmd + ["--runs-dir", str(BASE / "runs"), "--verify-only"])
                        if rc == 0:
                            try:
                                health(run)
                            except Exception as exc:
                                rc = 1
                                error = f"Health summary failed: {exc}"
                    if rc == 0:
                        status["completed_stages"][run] = now()
                        update(state="verified", error=None)
                        log(f"Verified {run}")
                        break
                    error = error or f"{run} exited with code {rc}"
                    if attempt <= len(BACKOFF):
                        delay = BACKOFF[attempt - 1]
                        update(state="retrying", error=error)
                        log(f"{error}; retrying in {delay}s")
                        time.sleep(delay)
                    else:
                        raise RuntimeError(f"{run} failed after {attempt} attempts: {error}")
            update(stage="finished", state="completed", finished_at=now(), error=None)
            log("All frozen experiments completed and verified.")
        except BaseException as exc:
            failed = True
            update(state="failed", finished_at=now(), error=f"{type(exc).__name__}: {exc}")
            log(f"FAILED during {status['stage']}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
