#!/usr/bin/env python3
"""Colab single-T4 launcher for Spec v2 with persisted controller logs, auto-resume across sessions,
clean quota-exhaustion handling, keepalive ping, log-growth stall watchdog, and guaranteed release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

ACCOUNT = os.environ.get("COLAB_ACCOUNT", "")  # optional: expected Colab account email
SESSION = "risk-v2-t4"
V2_DIR = Path(__file__).resolve().parent
LOGS_DIR = V2_DIR / "logs"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REMOTE_SCRIPT = V2_DIR / "remote_v2.py"
QUOTA_EXIT_CODE = 42

ENV = dict(os.environ)
ENV.update(DBUS_SESSION_BUS_ADDRESS="unix:path=/tmp/xdg-runtime-box/bus", NO_COLOR="1", TERM="dumb", PYTHONUNBUFFERED="1")
ENV["PATH"] = str(Path.home() / ".local/bin") + ":" + ENV.get("PATH", "")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
QUOTA_PATTERNS = [
    r"usage limit",
    r"quota",
    r"cannot connect to gpu",
    r"no gpu available",
    r"gpu.*limit",
    r"rate limit",
    r"compute units",
    r"exhausted",
    r"too many sessions",
    r"assignment.*denied",
    r"unavailable.*t4",
]
QUOTA_RE = re.compile("|".join(QUOTA_PATTERNS), re.I)


def is_quota_exhausted(msg: str) -> bool:
    return bool(QUOTA_RE.search(msg or ""))


class ControllerLogger:
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")


def cli(*args, check: bool = True, timeout: int = 180) -> tuple[int, str]:
    p = subprocess.run(
        ["colab", "--auth=oauth2", *map(str, args)],
        env=ENV,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = ANSI.sub("", (p.stdout or "") + "\n" + (p.stderr or ""))
    if check and p.returncode != 0:
        raise RuntimeError(f"colab {args[0]} failed ({p.returncode}): {out[-1500:]}")
    return p.returncode, out


def verify_account() -> None:
    _, out = cli("whoami")
    m = re.search(r"^\s*Email:\s*(\S+)\s*$", out, re.M)
    if not ACCOUNT:
        return
    if not m or m.group(1).lower() != ACCOUNT.lower():
        raise RuntimeError(f"Colab account mismatch (expected {ACCOUNT}): {out}")


def list_sessions() -> list[dict]:
    _, out = cli("sessions")
    res = []
    for line in out.splitlines():
        m = re.match(r"\s*\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:\s*(.*?)\s+\|(.*)", line)
        if m:
            res.append({"name": m[1], "endpoint": m[2], "hardware": m[3], "line": line.strip()})
    return res


def remote_exec(code: str, timeout: int = 180) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        tmp = f.name
    try:
        _, out = cli("exec", "-s", SESSION, "-f", tmp, "--timeout", str(timeout), timeout=timeout + 30)
        return out
    finally:
        Path(tmp).unlink(missing_ok=True)


def expected_calls_per_model(briefings_path: Path, models: list[str], conditions: set[str] | None = None) -> dict[str, int]:
    recs = [json.loads(l) for l in briefings_path.read_text().splitlines() if l.strip()]
    all_conds = {r.get("condition") for r in recs}
    out = {}
    for m in models:
        sub = recs
        if conditions is not None:
            sub = [r for r in sub if r.get("condition") in conditions]
        elif all_conds == {"top1", "qwen3_4b"}:
            target = "qwen3_4b" if m == "qwen3-4b" else "top1"
            sub = [r for r in sub if r.get("condition") == target]
        out[m] = sum(len(r.get("systems", [])) for r in sub)
    return out


def count_done_per_model(out_dir: Path, experiment: str, models: list[str]) -> dict[str, int]:
    counts = {}
    for m in models:
        p = out_dir / f"{experiment}_{m}.jsonl"
        if not p.exists():
            counts[m] = 0
            continue
        ids = set()
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                cid = obj.get("call_id") or f"{obj.get('experiment')}|{obj.get('model_key')}|{obj.get('system')}|{obj.get('condition')}|{obj.get('portfolio')}|{obj.get('decision_date')}"
                ids.add(cid)
            except json.JSONDecodeError:
                continue
        counts[m] = len(ids)
    return counts


def build_code_bundle(bundle_path: Path, briefings_path: Path, existing_raw_dir: Path, experiment: str, models: list[str]) -> None:
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in [
            "src/__init__.py",
            "src/llm/__init__.py",
            "src/llm/schemas.py",
            "src/llm/prompts_v2.py",
            "src/llm/validator.py",
            "src/llm/runner_v2.py",
            "src/audit/__init__.py",
            "src/audit/auto_grounding.py",
        ]:
            p = PROJECT_ROOT / rel
            if p.exists():
                z.write(p, arcname="code/" + rel)
            elif rel.endswith("__init__.py"):
                z.writestr("code/" + rel, "")
        z.write(briefings_path, arcname=briefings_path.name)
        for mkey in models:
            ex = existing_raw_dir / f"{experiment}_{mkey}.jsonl"
            if ex.exists():
                z.write(ex, arcname=f"out/{ex.name}")


def unpack_snapshot(snap_zip: Path, dest_raw: Path, log_dest: Path) -> dict:
    with zipfile.ZipFile(snap_zip) as z:
        manifest = json.loads(z.read("manifest.json"))
        state = json.loads(z.read("files/state.json"))
        dest_raw.mkdir(parents=True, exist_ok=True)
        for name, digest in manifest["files"].items():
            data = z.read("files/" + name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError(f"Checksum mismatch for {name}")
            if name.endswith(".jsonl"):
                tmp = dest_raw / (name + ".tmp")
                tmp.write_bytes(data)
                os.replace(tmp, dest_raw / name)
            elif name == "worker.log":
                log_dest.parent.mkdir(parents=True, exist_ok=True)
                log_dest.write_bytes(data)
    return state


def save_controller_state(run_id: str, payload: dict) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    p = LOGS_DIR / f"{run_id}_state.json"
    p.write_text(json.dumps(payload, indent=2) + "\n")
    return p


def run_local_mock(args) -> int:
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    with tempfile.TemporaryDirectory(prefix="v2_mock_") as td:
        work = Path(td)
        out_dir = work / "out"
        bundle = work / "bundle.zip"
        build_code_bundle(bundle, args.briefings, out_dir, args.experiment, models)
        with zipfile.ZipFile(bundle) as z:
            z.extractall(work)
        cfg = {
            "run_id": args.run_id or ("mock-" + uuid.uuid4().hex[:8]),
            "experiment": args.experiment,
            "backend": "mock",
            "platform": "local_mock",
            "models": models,
            "briefings_file": args.briefings.name,
            "work_dir": str(work),
            "out_dir": str(out_dir),
            "batch_size": args.batch_size,
            "max_tokens": args.max_tokens,
            "min_raw_sum": args.min_raw_sum,
            "max_raw_sum": args.max_raw_sum,
            "conditions": args.conditions,
            "disable_prefix_caching": args.disable_prefix_caching,
        }
        cfg_p = work / "config.json"
        cfg_p.write_text(json.dumps(cfg, indent=2))
        p = subprocess.run([sys.executable, str(REMOTE_SCRIPT), "--config", str(cfg_p)], capture_output=True, text=True)
        print(p.stdout)
        if p.returncode != 0:
            print(p.stderr)
            return p.returncode
        st = unpack_snapshot(work / "snapshot.zip", work / "synced_raw", work / "synced_worker.log")
        counts = {m: len((work / "synced_raw" / f"{args.experiment}_{m}.jsonl").read_text().splitlines()) for m in models}
        print(f"LOCAL MOCK OK: status={st['status']}, synced_counts={counts}")
        return 0


def _run_one_session(args, run_id: str, session_idx: int, remaining_models: list[str], out_raw: Path, logger: ControllerLogger) -> tuple[str, str]:
    """Run one Colab T4 session for remaining_models. Returns (outcome, detail)."""
    rr = f"/content/v2_run_{run_id}_s{session_idx}"
    local_worker_log = LOGS_DIR / f"{run_id}_s{session_idx}_worker.log"
    snap_local = LOGS_DIR / f"{run_id}_s{session_idx}_snapshot.zip"
    started_session = False

    try:
        active = list_sessions()
        if any(s["name"] == SESSION for s in active):
            cli("stop", "-s", SESSION, check=False)
            time.sleep(3)

        logger.log(f"Session {session_idx}: Starting Colab T4 '{SESSION}' for models={remaining_models}...")
        rc_new, out_new = cli("new", "-s", SESSION, "--gpu", "T4", check=False, timeout=600)
        if rc_new != 0:
            if is_quota_exhausted(out_new):
                return "quota_exhausted", out_new[-800:]
            return "session_error", f"colab new failed ({rc_new}): {out_new[-800:]}"
        started_session = True

        gpu_out = remote_exec(
            "import subprocess; p = subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'], capture_output=True, text=True); print('GPU:', p.stdout.strip())"
        )
        logger.log(f"Session {session_idx}: {gpu_out.strip()}")

        with tempfile.TemporaryDirectory(prefix="v2_stage_") as td:
            stage = Path(td)
            bundle = stage / "bundle.zip"
            build_code_bundle(bundle, args.briefings, out_raw, args.experiment, remaining_models)
            cfg = {
                "run_id": run_id,
                "experiment": args.experiment,
                "backend": "vllm",
                "platform": "colab_t4",
                "models": remaining_models,
                "briefings_file": args.briefings.name,
                "work_dir": rr,
                "out_dir": rr + "/out",
                "batch_size": args.batch_size,
                "max_tokens": args.max_tokens,
                "min_raw_sum": args.min_raw_sum,
                "max_raw_sum": args.max_raw_sum,
                "conditions": args.conditions,
                "disable_prefix_caching": args.disable_prefix_caching,
            }
            cfg_p = stage / "config.json"
            cfg_p.write_text(json.dumps(cfg, indent=2))

            remote_exec(f"import os; os.makedirs({rr!r}, exist_ok=True)")
            cli("upload", "-s", SESSION, bundle, rr + "/bundle.zip")
            cli("upload", "-s", SESSION, REMOTE_SCRIPT, rr + "/remote_v2.py")
            cli("upload", "-s", SESSION, cfg_p, rr + "/config.json")

        remote_exec(
            f"import zipfile, subprocess, sys\n"
            f"with zipfile.ZipFile({(rr + '/bundle.zip')!r}) as z: z.extractall({rr!r})\n"
            f"with open({(rr + '/worker.log')!r}, 'ab') as f:\n"
            f"    p = subprocess.Popen([sys.executable, '-u', {(rr + '/remote_v2.py')!r}, '--config', {(rr + '/config.json')!r}], "
            f"stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, cwd={rr!r})\n"
            f"print('REMOTE_PID', p.pid)\n"
        )
        logger.log(f"Session {session_idx}: Remote worker launched; polling every {args.interval}s (stall_timeout={args.stall_timeout}s)...")

        last_progress = time.time()
        last_ping = time.time()
        last_key = None
        consecutive_dl_fail = 0

        while True:
            time.sleep(args.interval)
            if time.time() - last_ping >= 120:
                try:
                    remote_exec("print('keepalive')", timeout=60)
                    last_ping = time.time()
                except Exception as exc:
                    if is_quota_exhausted(str(exc)):
                        return "quota_exhausted", str(exc)
            rc, dl_out = cli("download", "-s", SESSION, rr + "/snapshot.zip", snap_local, check=False, timeout=120)
            if rc == 0 and snap_local.exists():
                consecutive_dl_fail = 0
                try:
                    st = unpack_snapshot(snap_local, out_raw, local_worker_log)
                    counts = count_done_per_model(out_raw, args.experiment, remaining_models)
                    log_sz = local_worker_log.stat().st_size if local_worker_log.exists() else 0
                    cur_key = (st["status"], st.get("current_model"), tuple(sorted(counts.items())), log_sz)
                    if cur_key != last_key:
                        last_progress = time.time()
                        last_key = cur_key
                    logger.log(
                        f"s{session_idx} status={st['status']} current={st.get('current_model')} done={st.get('models_done')} counts={counts} log_bytes={log_sz}"
                    )
                    if st["status"] == "completed":
                        return "completed", "all remaining models finished"
                    if st["status"] == "failed":
                        err = str(st.get("error") or "worker failed")
                        if is_quota_exhausted(err):
                            return "quota_exhausted", err
                        return "worker_failed", err
                except Exception as exc:
                    logger.log(f"s{session_idx} snapshot unpack warning: {exc}")
            else:
                consecutive_dl_fail += 1
                if is_quota_exhausted(dl_out):
                    return "quota_exhausted", dl_out[-600:]
                if consecutive_dl_fail >= 3:
                    active_now = [s["name"] for s in list_sessions()]
                    if SESSION not in active_now:
                        return "reclaimed", "Colab session disappeared / reclaimed by server"
                logger.log(f"s{session_idx} snapshot download failed ({consecutive_dl_fail}x)")

            if time.time() - last_progress > args.stall_timeout:
                return "stalled", f"No progress for {args.stall_timeout}s"
    except Exception as exc:
        msg = str(exc)
        if is_quota_exhausted(msg):
            return "quota_exhausted", msg
        return "session_error", msg
    finally:
        if started_session and not args.keep:
            logger.log(f"Session {session_idx}: Releasing Colab session '{SESSION}'...")
            cli("stop", "-s", SESSION, check=False)
            snap_local.unlink(missing_ok=True)


def run_colab(args) -> int:
    verify_account()
    if args.check_auth:
        print(f"Colab OAuth2 verified for {ACCOUNT}. Active sessions: {len(list_sessions())}")
        return 0

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    conds = {c.strip() for c in args.conditions.split(",") if c.strip()} or None
    out_raw = Path(args.out_dir)
    out_raw.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or f"v2_{args.experiment}_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}"
    logger = ControllerLogger(LOGS_DIR / f"{run_id}_controller.log")

    expected = expected_calls_per_model(args.briefings, models, conds)
    logger.log(f"Controller start run_id={run_id} experiment={args.experiment} expected={expected} max_sessions={args.max_sessions}")

    session_history = []
    for s_idx in range(1, args.max_sessions + 1):
        done = count_done_per_model(out_raw, args.experiment, models)
        remaining = [m for m in models if done.get(m, 0) < expected.get(m, 0)]
        if not remaining:
            logger.log(f"ALL MODELS COMPLETE: {done}")
            save_controller_state(run_id, {"run_id": run_id, "status": "completed", "expected": expected, "done": done, "sessions": session_history})
            return 0

        outcome, detail = _run_one_session(args, run_id, s_idx, remaining, out_raw, logger)
        done_after = count_done_per_model(out_raw, args.experiment, models)
        session_history.append({"session": s_idx, "outcome": outcome, "detail": detail[:500], "done_after": done_after})
        save_controller_state(run_id, {"run_id": run_id, "status": outcome, "expected": expected, "done": done_after, "sessions": session_history})
        logger.log(f"Session {s_idx} ended: outcome={outcome} done={done_after} detail={detail[:200]}")

        if outcome == "completed":
            if all(done_after.get(m, 0) >= expected.get(m, 0) for m in models):
                logger.log(f"ALL MODELS COMPLETE: {done_after}")
                return 0
        if outcome == "quota_exhausted":
            logger.log("QUOTA EXHAUSTED — stopping cleanly with checkpoints saved (exit 42).")
            return QUOTA_EXIT_CODE
        if outcome == "worker_failed":
            logger.log(f"Worker failed inside session {s_idx}: {detail}")
            return 1
        if s_idx < args.max_sessions:
            logger.log(f"Auto-resuming in {args.session_backoff_s}s (next session {s_idx + 1}/{args.max_sessions})...")
            time.sleep(args.session_backoff_s)

    logger.log("Reached --max-sessions without completing all calls; checkpoints saved.")
    return 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", type=str, default="pilot")
    ap.add_argument("--briefings", type=Path, default=PROJECT_ROOT / "data/processed/briefings_pilot.jsonl")
    ap.add_argument("--models", type=str, default="qwen3-8b,granite-3.3-8b,phi-4-mini")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results/raw")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--min-raw-sum", type=float, default=0.25)
    ap.add_argument("--max-raw-sum", type=float, default=4.0)
    ap.add_argument("--conditions", type=str, default="")
    ap.add_argument("--disable-prefix-caching", action="store_true")
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--interval", type=int, default=30)
    ap.add_argument("--stall-timeout", type=int, default=900)
    ap.add_argument("--max-sessions", type=int, default=6)
    ap.add_argument("--session-backoff-s", type=int, default=30)
    ap.add_argument("--local-mock", action="store_true")
    ap.add_argument("--check-auth", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    if args.local_mock:
        return run_local_mock(args)
    return run_colab(args)


if __name__ == "__main__":
    sys.exit(main())
