#!/usr/bin/env python3
"""Kaggle dual-T4 worker for the v2 runner. Also provides shared validation helpers."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import signal
import subprocess
import threading
import sys
import tempfile
import time
import traceback
from pathlib import Path

EMBEDDED_CONFIG = None  # CONTROLLER_CONFIG

MAIN_MODELS = ["qwen3-8b", "granite-3.3-8b", "phi-4-mini"]
DEFAULT_SETTINGS = {
    "batch_size": 16,
    "max_tokens": 512,
    "min_raw_sum": 0.25,
    "max_raw_sum": 4.0,
    "conditions": "",
    "disable_prefix_caching": False,
}
STOP_CODE = 75


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    atomic(path, (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode())


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def safe_path(root: Path, rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe relative path: {rel}")
    result = root / p
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe path: {rel}")
    return result


def json_lines(data: bytes, path="data", repair_tail=False):
    """Return (objects, clean bytes, recovered tail). Only an unterminated final line may be repaired."""
    objs = []
    clean = bytearray()
    lines = data.splitlines(keepends=True)
    recovered = False
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            obj = json.loads(line.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("not a JSON object")
        except (UnicodeDecodeError, ValueError) as exc:
            if repair_tail and i == len(lines) - 1 and not line.endswith(b"\n"):
                recovered = True
                break
            raise ValueError(f"Corrupt JSON in {path}, line {i + 1}: {exc}") from exc
        objs.append(obj)
        clean.extend(line if line.endswith(b"\n") else line + b"\n")
    return objs, bytes(clean), recovered


def call_id(rec, model, system):
    return f"{rec['experiment']}|{model}|{system}|{rec['condition']}|{rec['portfolio']}|{rec['decision_date']}"


def load_models(bundle: Path):
    tree = ast.parse((bundle / "src/llm/runner_v2.py").read_text())
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        if any(isinstance(t, ast.Name) and t.id == "MODEL_REGISTRY" for t in targets):
            return ast.literal_eval(node.value)
    raise ValueError("MODEL_REGISTRY not found in runner_v2.py")


def verify_bundle(bundle: Path, expected_id=None):
    m = read_json(bundle / "bundle_manifest.json")
    if m.get("kind") != "agentic-risk-bundle":
        raise ValueError(f"Not an agentic-risk bundle: {bundle}")
    body = {k: v for k, v in m.items() if k != "bundle_id"}
    if sha(canon(body)) != m["bundle_id"]:
        raise ValueError("Bundle manifest checksum mismatch")
    if expected_id and m["bundle_id"] != expected_id:
        raise ValueError(f"Bundle mismatch: found {m['bundle_id']}, expected {expected_id}")
    for rel, digest in m["files"].items():
        p = safe_path(bundle, rel)
        if not p.is_file() or sha(p.read_bytes()) != digest:
            raise ValueError(f"Bundle file checksum mismatch: {rel}")
    return m


def shard_name(exp, model, shard):
    return f"shards/{exp}__{model}__{int(shard):03d}.jsonl"


def build_plan(bundle: Path, cfg: dict):
    """Deterministic shards. A briefing and all its dependent systems stay in one shard."""
    m = read_json(bundle / "bundle_manifest.json")
    models = load_models(bundle)
    n = int(cfg["shards"])
    if n < 1:
        raise ValueError("shards must be >= 1")
    selected = set(range(n)) if cfg.get("select_shards") is None else set(cfg["select_shards"])
    if not selected or any(s < 0 or s >= n for s in selected):
        raise ValueError("Invalid selected shards")
    conds = {c.strip() for c in cfg["settings"].get("conditions", "").split(",") if c.strip()} or None
    units = {}
    for exp in cfg["experiments"]:
        if exp not in m["briefings"]:
            raise ValueError(f"Experiment {exp!r} is not in the bundle")
        rows, _, _ = json_lines((bundle / m["briefings"][exp]).read_bytes(), exp)
        chosen = cfg["models"] if cfg.get("models") else (
            MAIN_MODELS + (["qwen3-4b"] if exp == "e6" else [])
        )
        all_conds = {r.get("condition") for r in rows}
        for model in chosen:
            if model not in models:
                raise ValueError(f"Unknown model: {model}")
            effective = conds
            if effective is None and all_conds == {"top1", "qwen3_4b"}:
                effective = {"qwen3_4b" if model == "qwen3-4b" else "top1"}
            filtered = [r for r in rows if effective is None or r.get("condition") in effective]
            seen = set()
            for r in filtered:
                if "M2" in r["systems"] and "M1" not in r["systems"]:
                    raise ValueError(f"M2 without M1 in {exp}")
                for system in r["systems"]:
                    cid = call_id(r, model, system)
                    if cid in seen:
                        raise ValueError(f"Duplicate expected call: {cid}")
                    seen.add(cid)
            for s in sorted(selected):
                subset = filtered[s::n]
                if not subset:
                    continue
                expected = {}
                for r in subset:
                    for system in r["systems"]:
                        expected[call_id(r, model, system)] = (r, system)
                units[shard_name(exp, model, s)] = {
                    "experiment": exp,
                    "model": model,
                    "shard": s,
                    "rows": subset,
                    "expected": expected,
                    "conditions": ",".join(sorted(effective)) if effective is not None else "",
                }
    if not units:
        raise ValueError("The selected run contains no calls")
    return units


def read_results(root: Path, units: dict, cfg: dict, models: dict, repair_tail=False):
    """Validate all shard outputs. Returns parsed records and normalized bytes."""
    data = {}
    records = {}
    repaired = []
    shard_dir = root / "shards"
    if shard_dir.exists():
        unexpected = {str(p.relative_to(root)) for p in shard_dir.glob("*") if p.is_file()} - set(units)
        unexpected = {p for p in unexpected if not p.endswith(".tmp")}
        if unexpected:
            raise ValueError(f"Unexpected shard files: {sorted(unexpected)}")
    platform = cfg["platform"]
    for rel, unit in units.items():
        p = root / rel
        if not p.exists():
            continue
        rows, clean, recovered = json_lines(p.read_bytes(), rel, repair_tail=repair_tail)
        if recovered:
            repaired.append(rel)
        model = models[unit["model"]]
        ids = set()
        for obj in rows:
            cid = obj.get("call_id")
            if cid not in unit["expected"]:
                raise ValueError(f"Unexpected call in {rel}: {cid}")
            if cid in ids:
                raise ValueError(f"Duplicate call in {rel}: {cid}")
            ids.add(cid)
            rec, system = unit["expected"][cid]
            expected_fields = {
                "run_id": cfg["run_id"],
                "experiment": rec["experiment"],
                "model_key": unit["model"],
                "model_repo": model["repo"],
                "model_revision": model["rev"],
                "platform": platform,
                "system": system,
                "condition": rec["condition"],
                "portfolio": rec["portfolio"],
                "decision_date": rec["decision_date"],
                "seed": int(rec["seed"]),
                "temperature": float(rec["temperature"]),
            }
            for k, v in expected_fields.items():
                if obj.get(k) != v:
                    raise ValueError(f"{rel}: {cid}: field {k} is {obj.get(k)!r}, expected {v!r}")
            if obj.get("status") not in {"valid", "valid_normalized", "invalid", "imputed"}:
                raise ValueError(f"{rel}: {cid}: invalid status {obj.get('status')!r}")
            for k in ("prompt_sha256", "raw_text", "repair_used", "input_tokens", "output_tokens"):
                if k not in obj:
                    raise ValueError(f"{rel}: {cid}: missing {k}")
            if cfg["backend"] == "vllm" and obj.get("gpu_name") in (None, "", "mock_cpu"):
                raise ValueError(f"{rel}: {cid}: missing GPU provenance")
            records[cid] = obj
        data[rel] = clean
    for unit in units.values():
        for cid, (rec, system) in unit["expected"].items():
            if system == "M2" and cid in records and call_id(rec, unit["model"], "M1") not in records:
                raise ValueError(f"M2 result without its M1 result: {cid}")
    return records, data, repaired


def summarize(units, records):
    groups = {}
    statuses = {}
    for obj in records.values():
        statuses[obj["status"]] = statuses.get(obj["status"], 0) + 1
    for unit in units.values():
        key = f"{unit['experiment']}/{unit['model']}"
        g = groups.setdefault(key, {"expected": 0, "completed": 0})
        g["expected"] += len(unit["expected"])
        g["completed"] += sum(cid in records for cid in unit["expected"])
    for g in groups.values():
        g["remaining"] = g["expected"] - g["completed"]
    total = sum(g["expected"] for g in groups.values())
    return {
        "expected": total,
        "completed": len(records),
        "remaining": total - len(records),
        "complete": len(records) == total,
        "groups": groups,
        "statuses": statuses,
    }


def require_preserved(previous: dict, current: dict):
    for cid, old in previous.items():
        if cid not in current:
            raise ValueError(f"Previously completed call is missing: {cid}")
        if current[cid] != old:
            raise ValueError(f"Previously completed call changed: {cid}")


def find_input(input_root: Path, filename: str, predicate):
    matches = []
    if input_root.exists():
        for p in input_root.rglob(filename):
            try:
                obj = read_json(p)
            except (OSError, ValueError):
                continue
            if isinstance(obj, dict) and predicate(obj):
                matches.append(p.parent)
    if len(matches) != 1:
        raise ValueError(f"Expected one {filename} under {input_root}, found {len(matches)}")
    return matches[0]


def kill_group(proc, grace=5):
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    # vLLM may leave engine subprocesses even if the parent exited.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


class Splitter:
    """Copy newly appended runner records into persistent per-shard files."""
    def __init__(self, combined: Path, root: Path, mapping: dict, offset: int):
        self.combined = combined
        self.root = root
        self.mapping = mapping
        self.offset = offset

    def sync(self, final=False):
        if not self.combined.exists():
            return
        with open(self.combined, "rb") as f:
            f.seek(self.offset)
            data = f.read()
        if not final:
            end = data.rfind(b"\n") + 1
            data = data[:end]
        if not data:
            return
        rows, _, _ = json_lines(data, str(self.combined), repair_tail=final)
        grouped = {}
        for obj in rows:
            rel = self.mapping[obj["call_id"]]
            grouped.setdefault(rel, []).append(obj)
        for rel, objs in grouped.items():
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "ab") as f:
                for obj in objs:
                    f.write((json.dumps(obj) + "\n").encode())
                f.flush()
                os.fsync(f.fileno())
        self.offset += len(data)
        write_json(self.combined.with_suffix(".offset.json"), {"offset": self.offset})


def child_main(job_path: Path):
    """Execute runner_v2.main() with the Colab CLI arguments and add a batch-boundary checkpoint."""
    job = read_json(job_path)
    code = Path(job["code"])
    sys.path.insert(0, str(code))
    from src.llm import runner_v2

    mapping = read_json(Path(job["mapping"]))
    splitter = Splitter(Path(job["combined"]), Path(job["root"]), mapping, int(job["offset"]))

    class StopRun(BaseException):
        pass

    original = runner_v2.run_briefings
    batches = 0
    last = time.time()
    durations = []

    def callback(system, count):
        nonlocal batches, last
        splitter.sync()
        batches += 1
        now = time.time()
        durations.append(now - last)
        last = now
        print(json.dumps({"checkpoint": system, "completed_in_job": count, "time": now}), flush=True)
        mock_limit = job.get("mock_stop_after_batches")
        if job["backend"] == "mock" and mock_limit and batches >= mock_limit:
            raise StopRun()
        if now >= job["soft_deadline"] or Path(job["stop_file"]).exists():
            raise StopRun()
        if now + max(durations[-3:]) >= job["hard_deadline"] - 30:
            raise StopRun()

    def wrapped(*args, **kwargs):
        kwargs["on_batch_done"] = callback
        return original(*args, **kwargs)

    runner_v2.run_briefings = wrapped
    original_cli = job["args"]
    sys.argv = ["src.llm.runner_v2"] + original_cli
    rc = 0
    try:
        runner_v2.main()
    except StopRun:
        rc = STOP_CODE
    finally:
        splitter.sync(final=True)
    return rc


def runner_args(cfg, unit, briefings, out):
    s = cfg["settings"]
    args = [
        "--briefings", str(briefings),
        "--out", str(out),
        "--model", unit["model"],
        "--backend", cfg["backend"],
        "--batch-size", str(s.get("batch_size", 16)),
        "--max-tokens", str(s.get("max_tokens", 512)),
        "--min-raw-sum", str(s.get("min_raw_sum", 0.25)),
        "--max-raw-sum", str(s.get("max_raw_sum", 4.0)),
        "--run-id", str(cfg["run_id"]),
        "--platform", str(cfg["platform"]),
    ]
    # Passing the effective E6 filter preserves filtering after sharding.
    if s.get("conditions"):
        args.extend(["--conditions", str(s["conditions"])])
    elif unit.get("conditions"):
        args.extend(["--conditions", str(unit["conditions"])])
    if s.get("disable_prefix_caching"):
        args.append("--disable-prefix-caching")
    return args


def storage_snapshot(tmp: Path, output_root: Path, label: str, gpu=False):
    def disk(path):
        u = shutil.disk_usage(path)
        return {"path": str(path), "total_bytes": u.total, "used_bytes": u.used, "free_bytes": u.free}

    def size(path):
        total = 0
        files = 0
        if path.exists():
            for base, _, names in os.walk(path):
                for name in names:
                    p = Path(base) / name
                    try:
                        if not p.is_symlink():
                            total += p.stat().st_size
                            files += 1
                    except FileNotFoundError:
                        pass
        return {"bytes": total, "files": files}

    result = {
        "time": time.time(),
        "label": label,
        "hf_home": str(tmp / "hf"),
        "tmp": disk(tmp),
        "working": disk(output_root),
        "weights": {},
        "working_content": size(output_root),
    }
    hub = tmp / "hf" / "hub"
    if hub.exists():
        for p in sorted(hub.iterdir()):
            if p.is_dir():
                result["weights"][p.name] = size(p)
    if gpu:
        try:
            p = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            )
            result["gpu"] = [line.strip() for line in p.stdout.splitlines() if line.strip()]
        except (OSError, subprocess.TimeoutExpired):
            pass
    return result


def detect_gpus():
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    gpus = []
    for line in p.stdout.splitlines():
        if line.strip():
            idx, name, mem = [x.strip() for x in line.split(",")]
            gpus.append({"index": idx, "name": name, "memory_mib": mem})
    if not gpus:
        raise RuntimeError("No GPU is available")
    if len(gpus) > 2:
        gpus = gpus[:2]
    if any("T4" not in g["name"] for g in gpus):
        raise RuntimeError(f"Expected Tesla T4 GPUs, found {gpus}")
    return gpus


def run_install(cmd, timeout, log):
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        rc = p.wait(timeout=max(1, timeout))
    except subprocess.TimeoutExpired:
        kill_group(p)
        raise RuntimeError("Timed out installing or checking vLLM")
    return rc


def write_checkpoint(root: Path, cfg: dict, status: str, tasks: list, error=None, gpus=None):
    files = {}
    for p in sorted((root / "shards").glob("*.jsonl")):
        data = p.read_bytes()
        files[str(p.relative_to(root))] = {"sha256": sha(data), "bytes": len(data)}
    manifest = {
        "kind": "agentic-risk-checkpoint",
        "run_id": cfg["run_id"],
        "fingerprint": cfg["fingerprint"],
        "bundle_id": cfg["bundle_id"],
        "session": cfg["session"],
        "status": status,
        "error": error,
        "updated_at": time.time(),
        "gpus": gpus or [],
        "tasks": tasks,
        "files": files,
    }
    write_json(root / "checkpoint_manifest.json", manifest)
    return manifest


def worker_main(cfg, input_root: Path, output_root: Path):
    started = time.time()
    root = output_root / "agentic_risk_output"
    if root.exists() and any(root.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    (root / "shards").mkdir(exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="agentic-risk-", dir="/tmp"))
    soft_deadline = started + float(cfg["max_hours"]) * 3600
    hard_deadline = soft_deadline + float(cfg.get("grace_seconds", 900))
    active = {}
    tasks = []
    jobs = []
    gpus = []
    error = None
    status = "running"
    stop_file = tmp / "stop"
    received_signal = []
    monitor_state = []
    monitor_threads = []

    def on_signal(signum, frame):
        received_signal.append(signum)
        stop_file.touch()

    old_handlers = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        old_handlers[sig] = signal.signal(sig, on_signal)

    def recover_job(job):
        """Recover records if a child was killed between runner flush and shard copy."""
        combined = Path(job["combined"])
        if not combined.exists():
            return
        offset_file = combined.with_suffix(".offset.json")
        offset = read_json(offset_file)["offset"] if offset_file.exists() else job["offset"]
        mapping = read_json(Path(job["mapping"]))
        rows, _, _ = json_lines(combined.read_bytes()[offset:], str(combined), repair_tail=True)
        existing = {}
        grouped = {}
        for obj in rows:
            rel = mapping[obj["call_id"]]
            if rel not in existing:
                p = root / rel
                old, clean, _ = json_lines(p.read_bytes() if p.exists() else b"", str(p), repair_tail=True)
                if p.exists() and clean != p.read_bytes():
                    atomic(p, clean)
                existing[rel] = {o["call_id"] for o in old}
            if obj["call_id"] not in existing[rel]:
                grouped.setdefault(rel, []).append(obj)
                existing[rel].add(obj["call_id"])
        for rel, objs in grouped.items():
            with open(root / rel, "ab") as f:
                for obj in objs:
                    f.write((json.dumps(obj) + "\n").encode())
                f.flush()
                os.fsync(f.fileno())

    try:
        bundle = find_input(input_root, "bundle_manifest.json",
                            lambda o: o.get("kind") == "agentic-risk-bundle" and o.get("bundle_id") == cfg["bundle_id"])
        manifest = verify_bundle(bundle, cfg["bundle_id"])
        code = tmp / "code"
        code.mkdir()
        for rel in manifest["files"]:
            dest = safe_path(code, rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bundle / rel, dest)
        shutil.copyfile(bundle / 'bundle_manifest.json', code / 'bundle_manifest.json')
        units = build_plan(code, cfg)
        models = load_models(code)

        expected_previous = int(cfg.get("previous_session") or 0)
        if expected_previous:
            prev = find_input(input_root, "checkpoint_manifest.json",
                              lambda o: o.get("kind") == "agentic-risk-checkpoint"
                              and o.get("run_id") == cfg["run_id"]
                              and o.get("fingerprint") == cfg["fingerprint"]
                              and o.get("session") == expected_previous)
            pm = read_json(prev / "checkpoint_manifest.json")
            for rel, info in pm["files"].items():
                if rel not in units:
                    raise ValueError(f"Unexpected checkpoint file: {rel}")
                data = safe_path(prev, rel).read_bytes()
                if sha(data) != info["sha256"]:
                    raise ValueError(f"Checkpoint checksum mismatch: {rel}")
                atomic(root / rel, data)
        records, _, _ = read_results(root, units, cfg, models)
        write_checkpoint(root, cfg, "running", tasks)

        pending = {rel for rel, u in units.items() if any(c not in records for c in u["expected"])}
        if pending:
            if cfg["backend"] == "vllm":
                gpus = detect_gpus()
                with open(root / "logs/install.log", "ab") as log:
                    chk = subprocess.run(
                        [sys.executable, "-c", "import vllm; print(vllm.__version__)"],
                        capture_output=True, text=True, timeout=180,
                    )
                    if chk.returncode != 0 or "0.36.0" not in chk.stdout:
                        rc = run_install(
                            [sys.executable, "-m", "pip", "install", "-q", "vllm==0.36.0"],
                            hard_deadline - time.time(), log,
                        )
                        if rc != 0:
                            raise RuntimeError("vllm==0.36.0 installation failed; see logs/install.log")
                        chk = subprocess.run(
                            [sys.executable, "-c", "import vllm; print(vllm.__version__)"],
                            capture_output=True, text=True, timeout=180,
                        )
                        if chk.returncode != 0 or "0.36.0" not in chk.stdout:
                            raise RuntimeError("vllm==0.36.0 could not be imported after installation")
            elif cfg["backend"] == "mock":
                gpus = [{"index": str(i), "name": "mock_cpu"} for i in range(2)]
            else:
                raise ValueError(f"Unknown backend {cfg['backend']}")

        groups = {}
        multi_experiment = len(cfg["experiments"]) > 1
        # Keep the model order stable and reuse one loaded model across experiments.
        ordered = list(units)
        if multi_experiment:
            model_order = list(dict.fromkeys(
                [m for m in MAIN_MODELS] + [u["model"] for u in units.values()]
            ))
            ordered.sort(key=lambda rel: model_order.index(units[rel]["model"]))
        for rel in ordered:
            if rel in pending:
                u = units[rel]
                key = ("multiple", u["model"]) if multi_experiment else (u["experiment"], u["model"])
                groups.setdefault(key, []).append(rel)
        queue = [{"experiment": e, "model": m, "units": rels} for (e, m), rels in groups.items()]

        if cfg["backend"] == "vllm":
            monitor_stop = threading.Event()
            monitor_state.append(monitor_stop)

            def monitor():
                path = root / "storage.jsonl"
                last_full = 0.0
                while True:
                    try:
                        now = time.time()
                        # Directory walks are less frequent than GPU samples.
                        if now - last_full >= 15:
                            snap = storage_snapshot(tmp, output_root, "running", gpu=True)
                            last_full = now
                        else:
                            snap = {"time": now, "label": "gpu"}
                            p = subprocess.run(
                                ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=10,
                            )
                            snap["gpu"] = [line.strip() for line in p.stdout.splitlines() if line.strip()]
                        with open(path, "ab") as f:
                            f.write((json.dumps(snap) + "\n").encode())
                    except Exception as exc:
                        print(f"Storage monitor warning: {exc}", flush=True)
                    if monitor_stop.wait(5):
                        break

            th = threading.Thread(target=monitor, daemon=True)
            monitor_threads.append(th)
            th.start()

        def launch(gpu, group):
            idx = len(jobs)
            jdir = tmp / f"job-{idx:03d}"
            jdir.mkdir()
            rels = group["units"]
            first = units[rels[0]]
            briefings = jdir / "briefings.jsonl"
            combined = jdir / "combined.jsonl"
            rows = []
            mapping = {}
            previous = bytearray()
            for rel in rels:
                u = units[rel]
                rows.extend(u["rows"])
                mapping.update({cid: rel for cid in u["expected"]})
                p = root / rel
                if p.exists():
                    previous.extend(p.read_bytes())
            atomic(briefings, b"".join((json.dumps(r) + "\n").encode() for r in rows))
            atomic(combined, bytes(previous))
            mapping_path = jdir / "mapping.json"
            write_json(mapping_path, mapping)
            launch_unit = dict(first)
            condition_sets = {units[r]["conditions"] for r in rels}
            if len(condition_sets) > 1:
                # Inputs are already filtered per model; an omitted filter is safe
                # unless a combined set is exactly the two special E6 conditions.
                combined_conditions = {r["condition"] for r in rows}
                if combined_conditions == {"top1", "qwen3_4b"}:
                    raise RuntimeError("Unexpected mixed E6 conditions")
                launch_unit["conditions"] = ""
            job = {
                "code": str(code),
                "root": str(root),
                "combined": str(combined),
                "mapping": str(mapping_path),
                "offset": len(previous),
                "args": runner_args(cfg, launch_unit, briefings, combined),
                "backend": cfg["backend"],
                "soft_deadline": soft_deadline,
                "hard_deadline": hard_deadline,
                "stop_file": str(stop_file),
                "mock_stop_after_batches": cfg.get("mock_stop_after_batches"),
            }
            jp = jdir / "job.json"
            write_json(jp, job)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(code)
            env["TOKENIZERS_PARALLELISM"] = "false"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["CUDA_VISIBLE_DEVICES"] = gpu["index"] if cfg["backend"] == "vllm" else ""
            env["HF_HOME"] = str(tmp / "hf")
            env["HF_HUB_CACHE"] = str(tmp / "hf" / "hub")
            env["HUGGINGFACE_HUB_CACHE"] = str(tmp / "hf" / "hub")
            env["HF_XET_CACHE"] = str(tmp / "hf" / "xet")
            env["XDG_CACHE_HOME"] = str(tmp / "cache")
            env["VLLM_CACHE_ROOT"] = str(tmp / "cache" / "vllm")
            env["TMPDIR"] = str(tmp)
            log_path = root / "logs" / f"job-{idx:03d}_{first['experiment']}_{first['model']}_gpu{gpu['index']}.log"
            log = open(log_path, "ab")
            proc = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), "--child", str(jp)],
                env=env, cwd=str(code), stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            task = {
                "experiment": first["experiment"], "model": first["model"],
                "experiments": list(dict.fromkeys(units[r]["experiment"] for r in rels)),
                "shards": [units[r]["shard"] for r in rels], "gpu": gpu["index"],
                "started_at": time.time(), "returncode": None, "log": str(log_path.relative_to(root)),
            }
            tasks.append(task)
            jobs.append(job)
            active[gpu["index"]] = {"proc": proc, "job": job, "task": task, "log": log}
            print(f"Started {task}", flush=True)

        failures = []
        stopping = False
        signal_time = None
        while queue or active:
            now = time.time()
            if received_signal and signal_time is None:
                signal_time = now
            if now >= soft_deadline or stop_file.exists():
                stopping = True
                stop_file.touch()

            for gpu_id, a in list(active.items()):
                proc = a["proc"]
                force = now >= hard_deadline or (signal_time is not None and now - signal_time > 20)
                forced = False
                if proc.poll() is None and force:
                    kill_group(proc)
                    forced = True
                    stopping = True
                rc = proc.poll()
                if rc is not None:
                    # Clean up any remaining vLLM engine children.
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    a["log"].close()
                    recover_job(a["job"])
                    a["task"].update(returncode=rc, finished_at=time.time(), forced=forced)
                    del active[gpu_id]
                    if rc == STOP_CODE or forced:
                        stopping = True
                    elif rc != 0:
                        msg = f"{a['task']['experiment']}/{a['task']['model']} exited with {rc}; see {a['task']['log']}"
                        failures.append(msg)
                    print(f"Finished {a['task']}", flush=True)

            if stopping:
                stop_file.touch()
            else:
                for gpu in gpus:
                    if gpu["index"] in active or not queue:
                        continue
                    # Prefer a different model from those already running.
                    busy = {a["task"]["model"] for a in active.values()}
                    choice = next((i for i, g in enumerate(queue) if g["model"] not in busy), 0)
                    group = queue[choice]
                    # Split the final group so both GPUs can work on the tail.
                    if len(queue) == 1 and len(gpus) > 1 and len(group["units"]) > 1:
                        # Divide the tail between the two GPUs without loading a model
                        # separately for every experiment or shard.
                        by_shard = {}
                        for rel in group["units"]:
                            by_shard.setdefault(units[rel]["shard"], []).append(rel)
                        halves = [[], []]
                        for i, shard_id in enumerate(sorted(by_shard)):
                            halves[i % 2].extend(by_shard[shard_id])
                        if not halves[1]:
                            items = group["units"]
                            halves = [items[::2], items[1::2]]
                        queue = [
                            {"experiment": group["experiment"], "model": group["model"], "units": half}
                            for half in halves if half
                        ]
                        choice = 0
                    elif len(queue) == 1 and len(gpus) > 1:
                        pass
                    # If multiple groups would each contain one shard, leave them as queued.
                    launch(gpu, queue.pop(choice))
            if active:
                time.sleep(0.2 if cfg["backend"] == "mock" else 1.0)
            elif stopping:
                break
            elif queue and not gpus:
                raise RuntimeError("No execution devices")

        records, data, _ = read_results(root, units, cfg, models, repair_tail=True)
        for rel, clean in data.items():
            if (root / rel).read_bytes() != clean:
                atomic(root / rel, clean)
        summary = summarize(units, records)
        write_json(root / "summary.json", summary)
        if failures:
            status = "failed"
            error = "; ".join(failures)
        elif summary["complete"]:
            status = "completed"
        else:
            status = "partial"
    except BaseException as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        for ev in monitor_state:
            ev.set()
        for th in monitor_threads:
            th.join(timeout=15)
        if cfg.get("backend") == "vllm":
            try:
                with open(root / "storage.jsonl", "ab") as f:
                    f.write((json.dumps(storage_snapshot(tmp, output_root, "before_cleanup", gpu=True)) + "\n").encode())
            except Exception as exc:
                print(f"Storage monitor warning: {exc}", flush=True)
        for a in active.values():
            kill_group(a["proc"])
            a["log"].close()
            try:
                recover_job(a["job"])
            except Exception as exc:
                status = "failed"
                error = f"{error or ''}; recovery failed: {exc}"
        write_checkpoint(root, cfg, status, tasks, error, gpus)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({"status": status, "error": error}), flush=True)
    # Partial runs exit successfully so Kaggle retains the checkpoint.
    return 1 if status == "failed" else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", type=Path)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--output-root", type=Path, default=Path("/kaggle/working"))
    args = ap.parse_args()
    if args.child:
        return child_main(args.child)
    cfg = read_json(args.config) if args.config else EMBEDDED_CONFIG
    if cfg is None:
        ap.error("No run configuration; launch this worker through controller.py")
    if cfg.get("local_mock_only") and cfg.get("backend") != "mock":
        raise ValueError("Local mock configuration requires mock backend")
    return worker_main(cfg, args.input_root, args.output_root)


if __name__ == "__main__":
    sys.exit(main())
