#!/usr/bin/env python3
"""Prepare, launch, monitor, download, verify, and resume private Kaggle v2 runs."""
from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from worker import (atomic, build_plan, canon, load_models, read_json, read_results,
                    require_preserved, safe_path, sha, summarize, verify_bundle, write_json,
                    DEFAULT_SETTINGS)
from package import (OWNER, DEFAULT_DATASET, KaggleAPI, dataset_metadata,
                     redact, upload_private_dataset)

TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED", "CANCELED", "CANCELLED"}
FINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELED", "CANCELLED"}


def short_name(prefix, run_id, suffix=""):
    digest = sha(run_id.encode())[:8]
    room = 50 - len(prefix) - len(suffix) - len(digest) - 2
    label = run_id[:max(1, room)].strip("-")
    return f"{prefix}-{label}-{digest}{suffix}".strip("-")


def parse_csv(out):
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("ref,"):
            return list(csv.DictReader(io.StringIO("\n".join(lines[i:]))))
    return []


def quota_remaining(text):
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0].upper() == "GPU":
            if len(parts) < 3:
                break
            m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)h?", parts[2])
            if m:
                return float(m.group(1))
    raise RuntimeError(f"Could not read GPU quota: {text}")


def kernel_metadata(ref, datasets):
    return {
        "id": ref,
        "title": ref.split("/")[1],
        "code_file": "worker.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": datasets,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def render_worker(source: str, cfg: dict, folder: Path, datasets):
    folder.mkdir(parents=True, exist_ok=True)
    marker = "EMBEDDED_CONFIG = None  # CONTROLLER_CONFIG"
    if source.count(marker) != 1:
        raise RuntimeError("Worker configuration marker not found")
    text = source.replace(marker, "EMBEDDED_CONFIG = " + repr(cfg))
    atomic(folder / "worker.py", text.encode())
    meta = kernel_metadata(cfg["kernel"], datasets)
    write_json(folder / "kernel-metadata.json", meta)
    return meta


PROMPT_CHECK = r"""
import json, sys
from pathlib import Path
code, root, cfg_path, launcher = sys.argv[1:]
sys.path.insert(0, code)
from src.llm import runner_v2 as r
# Import launcher helpers under a distinct module name.
import importlib.util
spec = importlib.util.spec_from_file_location("agentic_kaggle_worker", launcher)
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
cfg = json.loads(Path(cfg_path).read_text())
units = w.build_plan(Path(code), cfg)
records, _, _ = w.read_results(Path(root), units, cfg, w.load_models(Path(code)))
for unit in units.values():
    for cid, (rec, system) in unit["expected"].items():
        if cid not in records:
            continue
        obj = records[cid]
        if system == "M1":
            prompt = r.format_m1_user_prompt(rec["data_block"])
        elif system == "M2":
            m1 = records[w.call_id(rec, unit["model"], "M1")]
            imputed = m1.get("status") == "imputed"
            weights = m1.get("weights") or dict(r.EQUAL_WEIGHTS)
            regime = m1.get("regime") or (m1.get("parsed_json") or {}).get("regime") or "normal"
            rationale = m1.get("rationale") or (m1.get("parsed_json") or {}).get("rationale") or "M1 imputed to equal-weight B6."
            eff, v95, exc = r.compute_m1_diagnostics(rec, weights)
            prompt = r.format_m2_user_prompt(rec["data_block"], weights, regime, rationale, eff, v95,
                                             float(rec["b6_var95_bps"]), exc, m1_imputed=imputed)
        elif system == "TOP1":
            prompt = r.format_top1_user_prompt(rec["data_block"])
        elif system == "MEM_PROBE":
            prompt = r.format_mem_probe_prompt(rec["portfolio"], rec.get("p_desc", ""), rec["decision_date"])
        elif system == "ID_PROBE":
            prompt = r.format_id_probe_prompt(rec["data_block"],) if False else r.format_id_probe_prompt(rec["data_block"])
        else:
            raise ValueError(f"Unknown system: {system}")
        if obj["prompt_sha256"] != r.prompt_sha256(r.SYSTEM_PROMPT, prompt):
            raise ValueError(f"Prompt checksum mismatch: {cid}")
print(json.dumps({"verified_prompts": len(records)}))
"""


class Controller:
    def __init__(self, run_dir: Path, args, api=None):
        self.dir = run_dir
        self.args = args
        self.api = api or KaggleAPI()
        self.state = read_json(run_dir / "state.json") if (run_dir / "state.json").exists() else None

    def save(self):
        write_json(self.dir / "state.json", self.state)

    @property
    def cfg(self):
        return self.state["config"]

    def initialize(self, cfg, bundle):
        dest = self.dir / "bundle"
        if dest.exists():
            # Left over only if initialization was interrupted before state was saved.
            shutil.rmtree(dest)
        shutil.copytree(bundle, dest)
        verify_bundle(dest, cfg["bundle_id"])
        shutil.copyfile(HERE / "worker.py", self.dir / "worker_source.py")
        (self.dir / "empty").mkdir(exist_ok=True)
        self.state = {
            "config": cfg,
            "active": None,
            "sessions": [],
            "checkpoint": "empty",
            "checkpoint_session": 0,
            "datasets": {},
            "status": "initialized",
        }
        self.save()

    def context(self):
        bundle = self.dir / "bundle"
        verify_bundle(bundle, self.cfg["bundle_id"])
        return build_plan(bundle, self.cfg), load_models(bundle)

    def current(self):
        units, models = self.context()
        root = self.dir / self.state["checkpoint"]
        records, data, _ = read_results(root, units, self.cfg, models)
        return units, models, records, data

    def session_config(self):
        n = len(self.state["sessions"]) + 1
        cfg = dict(self.cfg)
        cfg.update(
            session=n,
            previous_session=self.state["checkpoint_session"],
            kernel=f"{OWNER}/" + short_name("ar-v2", self.cfg["run_id"], f"-s{n}"),
        )
        return cfg

    def dataset_refs(self):
        main = f"{OWNER}/{self.cfg['dataset']}"
        refs = [main]
        if self.state["checkpoint_session"]:
            refs.append(f"{OWNER}/" + short_name("ar-v2-ckpt", self.cfg["run_id"]))
        return refs

    def preview(self):
        cfg = self.session_config()
        units, _, records, _ = self.current()
        folder = self.dir / "preview"
        meta = render_worker((self.dir / "worker_source.py").read_text(), cfg, folder, self.dataset_refs())
        result = {
            "mode": "dry-run; nothing uploaded or launched",
            "run_dir": str(self.dir),
            "kernel_metadata": meta,
            "settings": cfg["settings"],
            "summary": summarize(units, records),
        }
        print(json.dumps(result, indent=2))
        return result

    def ensure_dataset(self, folder, manifest_name):
        result = upload_private_dataset(
            self.api, folder, manifest_name=manifest_name,
            wait_seconds=self.args.dataset_wait,
            poll_seconds=min(10, self.args.poll_interval),
        )
        self.state["datasets"][result["ref"]] = result["version"]
        self.save()
        return result

    def list_my_kernels(self, ref):
        rc, out = self.api.call("kernels", "list", "--mine", "--csv", "-s", ref.split("/")[1],
                                "--page-size", "100", check=False)
        if rc != 0:
            if "not found" in out.lower():
                return []
            raise RuntimeError(f"Could not list Kaggle kernels: {out}")
        rows = parse_csv(out)
        if rows or out.lstrip().startswith("ref,") or not out.strip() or "not found" in out.lower() or "no kernels" in out.lower():
            return [r.get("ref") for r in rows]
        raise RuntimeError(f"Could not interpret Kaggle kernel listing: {out}")

    def check_kernel_private(self, ref, session_dir):
        dest = session_dir / "remote_metadata"
        dest.mkdir(parents=True, exist_ok=True)
        self.api.call("kernels", "pull", ref, "-p", dest, "-m")
        meta = read_json(dest / "kernel-metadata.json")
        if meta.get("is_private") not in (True, "true"):
            raise RuntimeError(f"Kernel {ref} is not confirmed private")
        if meta.get("id") != ref:
            raise RuntimeError(f"Unexpected kernel metadata identity: {meta.get('id')}")
        return meta

    def launch(self):
        cfg = self.session_config()
        n = cfg["session"]
        sdir = self.dir / "sessions" / f"{n:03d}"
        if sdir.exists():
            # A previous preparation stopped before recording an active launch.
            shutil.rmtree(sdir)
        sdir.mkdir(parents=True)

        if cfg["backend"] == "mock":
            input_root = sdir / "mock_input"
            input_root.mkdir(parents=True)
            shutil.copytree(self.dir / "bundle", input_root / "bundle")
            if cfg["previous_session"]:
                shutil.copytree(self.dir / self.state["checkpoint"], input_root / "checkpoint")
            folder = sdir / "kernel"
            render_worker((self.dir / "worker_source.py").read_text(), cfg, folder, [])
            self.state["active"] = {"session": n, "kernel": cfg["kernel"], "phase": "local_mock",
                                    "launched_at": time.time(), "version": None}
            self.save()
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
            # Execute the same self-contained worker script that would be pushed to Kaggle.
            boot = (
                "import runpy,sys; "
                "p=sys.argv[1]; ns=runpy.run_path(p); "
                "from pathlib import Path; "
                "sys.exit(ns['worker_main'](ns['EMBEDDED_CONFIG'],Path(sys.argv[2]),Path(sys.argv[3])))"
            )
            python = local_python()
            with open(sdir / "local_worker.log", "w") as log:
                p = subprocess.run([python, "-c", boot, str(folder / "worker.py"),
                                    str(input_root), str(sdir / "mock_output")],
                                   stdout=log, stderr=subprocess.STDOUT, env=env)
            self.state["active"].update(phase="launched", local_returncode=p.returncode)
            self.save()
            shutil.rmtree(input_root)
            return

        self.api.account()
        _, quota = self.api.call("quota")
        remaining = quota_remaining(quota)
        if remaining < 0.25:
            raise RuntimeError(f"Insufficient GPU quota: {remaining:.2f} hours remaining. Retain progress and resume after quota refresh.")
        grace = int(cfg.get("grace_seconds", 900))
        soft = int(float(cfg["max_hours"]) * 3600)
        # Leave a little quota for scheduling and reporting delays.
        available = int(remaining * 3600) - 300
        if soft + grace + 300 > available:
            soft = available - grace - 300
        if soft <= 0:
            raise RuntimeError(f"Insufficient GPU quota: {remaining:.2f} hours remaining")
        if soft < int(float(cfg["max_hours"]) * 3600):
            print(f"Reducing this session to {soft / 3600:.2f} hours to fit remaining quota.", flush=True)
        cfg["max_hours"] = soft / 3600
        hard_timeout = soft + grace + 300

        bundle_upload = self.ensure_dataset(self.dir / "bundle", "bundle_manifest.json")
        if cfg["previous_session"]:
            cp = sdir / "checkpoint_upload"
            cp.mkdir()
            root = self.dir / self.state["checkpoint"]
            shutil.copytree(root, cp, dirs_exist_ok=True)
            slug = short_name("ar-v2-ckpt", cfg["run_id"])
            write_json(cp / "dataset-metadata.json", dataset_metadata(slug))
            self.ensure_dataset(cp, "checkpoint_manifest.json")

        # Confirm the shared bundle did not change while preparing this session.
        info = self.api.dataset_info(bundle_upload["ref"])
        if info["current_version_number"] != bundle_upload["version"]:
            raise RuntimeError("Bundle dataset changed before kernel launch")

        ref = cfg["kernel"]
        if ref in self.list_my_kernels(ref):
            raise RuntimeError(f"Kernel {ref} already exists; refusing to overwrite it. Use a new run ID.")
        folder = sdir / "kernel"
        render_worker((self.dir / "worker_source.py").read_text(), cfg, folder, self.dataset_refs())
        meta = read_json(folder / "kernel-metadata.json")
        if meta["is_private"] is not True or meta["enable_tpu"] is not False:
            raise RuntimeError("Unsafe kernel metadata")

        self.state["active"] = {
            "session": n, "kernel": ref, "phase": "pushing",
            "launched_at": time.time(), "version": None, "timeout": hard_timeout,
        }
        self.state["status"] = "active"
        self.save()
        rc, out = self.api.call("kernels", "push", "-p", folder, "-t", str(hard_timeout),
                                "--accelerator", "NvidiaTeslaT4", check=False)
        atomic(sdir / "push.log", (out + "\n").encode())
        print(out, flush=True)
        if rc != 0 or "successfully pushed" not in out.lower():
            raise RuntimeError(
                f"Kernel push was not confirmed for {ref}. The controller retained the launch state; "
                "rerun the same command to check it, or use --abandon-unlaunched if it does not exist."
            )
        match = re.search(r"Kernel version\s+(\d+)", out, re.I)
        version = int(match.group(1)) if match else None
        self.state["active"].update(phase="launched", version=version)
        self.save()
        if "not valid" in out.lower() or "invalid" in out.lower():
            raise RuntimeError(f"Kaggle reported invalid kernel inputs: {out}")
        self.check_kernel_private(ref, sdir)

    def poll(self):
        a = self.state["active"]
        if self.cfg["backend"] == "mock":
            return "COMPLETE" if a.get("local_returncode") == 0 else "ERROR"
        ref = a["kernel"]
        target = f"{ref}/{a['version']}" if a.get("version") else ref
        deadline = a["launched_at"] + a.get("timeout", 32400) + 3600
        errors = 0
        queued_since = None
        warned = False
        while True:
            try:
                rc, out = self.api.call("kernels", "status", target, check=False)
            except subprocess.TimeoutExpired as exc:
                rc, out = 1, str(exc)
            match = re.search(r'(?:KernelWorkerStatus\.)?(QUEUED|RUNNING|COMPLETE|ERROR|CANCEL_REQUESTED|CANCEL_ACKNOWLEDGED|CANCELLED|CANCELED|NEW_SCRIPT)\b', out, re.I)
            if rc != 0 or not match:
                errors += 1
                print(f"Status check failed ({errors}/5): {out}", flush=True)
                if errors >= 5:
                    raise RuntimeError(f"Unable to get status for {ref}; rerun to continue monitoring")
            else:
                errors = 0
                status = match.group(1).upper()
                now = time.time()
                print(time.strftime("%Y-%m-%d %H:%M:%S %Z") + f" session {a['session']}: {status}", flush=True)
                if a.get("phase") == "pushing":
                    a["phase"] = "launched"
                    self.save()
                if status in FINAL:
                    return status
                if status == "QUEUED":
                    queued_since = queued_since or now
                    if not warned and now - queued_since > 2700:
                        print("Warning: kernel has been queued for more than 45 minutes.", flush=True)
                        warned = True
                else:
                    queued_since = None
            if time.time() > deadline:
                raise TimeoutError(f"Monitoring limit reached for {ref}; rerun to continue monitoring")
            time.sleep(self.args.poll_interval)

    def download(self):
        a = self.state["active"]
        sdir = self.dir / "sessions" / f"{a['session']:03d}"
        if self.cfg["backend"] == "mock":
            return sdir / "mock_output"
        ref = a["kernel"]
        target = f"{ref}/{a['version']}" if a.get("version") else ref
        last = None
        for attempt in range(1, 4):
            dest = sdir / f"download-{int(time.time() * 1000)}-{attempt}"
            dest.mkdir(parents=True)
            try:
                self.api.call("kernels", "output", target, "-p", dest, "-o", "-q", timeout=900)
                return dest
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                last = exc
                print(f"Download failed ({attempt}/3): {exc}", flush=True)
                if attempt < 3:
                    time.sleep(min(10, self.args.poll_interval))
        raise RuntimeError(f"Could not download {ref}: {last}")

    def verify_prompts(self, root):
        cfg_path = self.dir / "config.json"
        write_json(cfg_path, self.cfg)
        python = local_python()
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
        p = subprocess.run(
            [python, "-c", PROMPT_CHECK, str(self.dir / "bundle"), str(root),
             str(cfg_path), str(self.dir / "worker_source.py")],
            capture_output=True, text=True, env=env, timeout=300,
        )
        if p.returncode:
            raise ValueError("Prompt verification failed: " + p.stderr[-3000:])
        return json.loads(p.stdout.strip().splitlines()[-1])["verified_prompts"]

    def collect(self, remote_status):
        a = self.state["active"]
        n = a["session"]
        sdir = self.dir / "sessions" / f"{n:03d}"
        downloaded = self.download()
        units, models, previous, previous_data = self.current()
        if self.cfg["backend"] != "mock":
            self.check_kernel_private(a["kernel"], sdir)

        root = downloaded / "agentic_risk_output"
        manifest_path = root / "checkpoint_manifest.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else None
        salvaged = False
        repaired = []

        if manifest is not None:
            for key, value in {
                "kind": "agentic-risk-checkpoint",
                "run_id": self.cfg["run_id"],
                "fingerprint": self.cfg["fingerprint"],
                "bundle_id": self.cfg["bundle_id"],
                "session": n,
            }.items():
                if manifest.get(key) != value:
                    raise ValueError(f"Downloaded checkpoint has wrong {key}: {manifest.get(key)!r}")

        if manifest is not None and manifest.get("status") != "running":
            declared = manifest["files"]
            actual = {str(p.relative_to(root)) for p in (root / "shards").glob("*") if p.is_file()}
            if actual != set(declared):
                raise ValueError("Downloaded shard file list differs from checkpoint manifest")
            for rel, info in declared.items():
                data = safe_path(root, rel).read_bytes()
                if sha(data) != info["sha256"] or len(data) != info["bytes"]:
                    raise ValueError(f"Downloaded checksum mismatch: {rel}")
            records, data, repaired = read_results(root, units, self.cfg, models)
        elif remote_status != "COMPLETE":
            salvaged = True
            if root.exists() and (root / "shards").exists():
                records, data, repaired = read_results(root, units, self.cfg, models, repair_tail=True)
            else:
                records, data = {}, {}
            # A session that failed before restoring its inputs may have no previous records.
            if not records and previous:
                records, data = previous, previous_data
            else:
                # Merge independently valid salvage with the last accepted checkpoint.
                for cid in set(previous) & set(records):
                    if previous[cid] != records[cid]:
                        raise ValueError(f"Salvaged output conflicts with previous call: {cid}")
                merged_records = dict(previous)
                merged_data = dict(previous_data)
                for rel, blob in data.items():
                    additions = bytearray(merged_data.get(rel, b""))
                    for line in blob.splitlines(keepends=True):
                        obj = json.loads(line)
                        if obj["call_id"] not in merged_records:
                            additions.extend(line)
                            merged_records[obj["call_id"]] = obj
                    merged_data[rel] = bytes(additions)
                records, data = merged_records, merged_data
        else:
            raise ValueError(f"Completed kernel did not provide a final checkpoint manifest: {downloaded}")

        require_preserved(previous, records)
        summary = summarize(units, records)
        worker_status = manifest.get("status") if manifest else "missing"
        if worker_status == "completed" and not summary["complete"]:
            raise ValueError("Worker reported completion but expected calls are missing")

        accepted = self.dir / "accepted" / f"{n:03d}"
        if accepted.exists():
            shutil.rmtree(accepted)
        (accepted / "shards").mkdir(parents=True)
        files = {}
        for rel, blob in sorted(data.items()):
            atomic(accepted / rel, blob)
            files[rel] = {"sha256": sha(blob), "bytes": len(blob)}

        verified_prompts = self.verify_prompts(accepted)
        failed = remote_status != "COMPLETE" or worker_status == "failed"
        status = "completed" if summary["complete"] and not failed else ("failed" if failed else "partial")
        checkpoint = {
            "kind": "agentic-risk-checkpoint",
            "run_id": self.cfg["run_id"],
            "fingerprint": self.cfg["fingerprint"],
            "bundle_id": self.cfg["bundle_id"],
            "session": n,
            "status": status,
            "files": files,
        }
        write_json(accepted / "checkpoint_manifest.json", checkpoint)

        merged = {}
        for rel, blob in sorted(data.items()):
            u = units[rel]
            name = f"{u['experiment']}_{u['model']}.jsonl"
            merged.setdefault(name, bytearray()).extend(blob)
        result_dir = self.dir / "results"
        result_dir.mkdir(exist_ok=True)
        for name, blob in merged.items():
            atomic(result_dir / name, bytes(blob))

        report = {
            **summary,
            "session": n,
            "status": status,
            "remote_status": remote_status,
            "worker_status": worker_status,
            "error": manifest.get("error") if manifest else None,
            "salvaged": salvaged,
            "repaired_truncated_files": repaired,
            "verified_prompts": verified_prompts,
            "new_records": len(records) - len(previous),
            "files": {name: {"sha256": sha(bytes(blob)), "records": len(blob.splitlines())}
                      for name, blob in merged.items()},
        }
        write_json(sdir / "verification.json", report)
        write_json(self.dir / "verification.json", report)
        self.state["sessions"].append({
            "session": n, "kernel": a["kernel"], "status": status,
            "remote_status": remote_status, "completed": len(records),
            "new_records": report["new_records"],
        })
        self.state["checkpoint"] = str(accepted.relative_to(self.dir))
        self.state["checkpoint_session"] = n
        self.state["active"] = None
        self.state["status"] = status
        self.save()
        print(json.dumps({k: report[k] for k in ("session", "status", "expected", "completed", "remaining", "new_records", "error")}), flush=True)
        return report

    def verify_saved(self):
        units, models, records, data = self.current()
        root = self.dir / self.state["checkpoint"]
        mp = root / "checkpoint_manifest.json"
        if mp.exists():
            for rel, info in read_json(mp)["files"].items():
                if sha(safe_path(root, rel).read_bytes()) != info["sha256"]:
                    raise ValueError(f"Local checkpoint checksum mismatch: {rel}")
        summary = summarize(units, records)
        summary["verified_prompts"] = self.verify_prompts(root)
        expected_merged = {}
        for rel, blob in sorted(data.items()):
            u = units[rel]
            expected_merged.setdefault(f"{u['experiment']}_{u['model']}.jsonl", bytearray()).extend(blob)
        for name, blob in expected_merged.items():
            p = self.dir / "results" / name
            if not p.exists() or p.read_bytes() != bytes(blob):
                raise ValueError(f"Merged result differs from checkpoint: {name}")
        return summary

    def run(self):
        launched = 0
        while True:
            if self.state["active"]:
                status = self.poll()
                report = self.collect(status)
                if report["status"] == "failed":
                    print("Session failed. Verified progress was retained; inspect logs before rerunning to resume.", flush=True)
                    return 1
                if report["remaining"] and report["new_records"] == 0:
                    print("Session made no progress; stopped to avoid wasting quota.", flush=True)
                    return 2
            summary = self.verify_saved()
            if summary["complete"]:
                self.state["status"] = "completed"
                self.save()
                print(f"Complete: {summary['completed']}/{summary['expected']} calls. Results: {self.dir / 'results'}", flush=True)
                return 0
            if launched >= self.args.max_sessions:
                print(f"Session limit reached: {summary['completed']}/{summary['expected']} calls. Rerun the same command to resume.", flush=True)
                return 2
            self.launch()
            launched += 1


def local_python():
    # Use the current interpreter when it can import the runner dependencies.
    candidates = [Path(sys.executable), HERE.parent / "project/.venv/bin/python"]
    for p in candidates:
        if p.exists():
            check = subprocess.run([str(p), "-c", "import pydantic, numpy"], capture_output=True)
            if check.returncode == 0:
                return str(p)
    raise RuntimeError("No local Python with pydantic and numpy is available")


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True, help="Lowercase letters, digits, and hyphens")
    ap.add_argument("--experiments", help="Comma-separated experiments, or 'all'. Default: pilot")
    ap.add_argument("--models", help="Comma-separated models. Default: three main models, plus qwen3-4b for E6")
    ap.add_argument("--shards", type=int, help="Data shards per experiment and model (default: 2)")
    ap.add_argument("--select-shards", help="Comma-separated zero-based shard indices")
    ap.add_argument("--conditions", help="Comma-separated conditions")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--min-raw-sum", type=float)
    ap.add_argument("--max-raw-sum", type=float)
    ap.add_argument("--disable-prefix-caching", action="store_true", default=None)
    ap.add_argument("--max-hours", type=float, help="Graceful session limit, default and maximum 7.5")
    ap.add_argument("--max-sessions", type=int, default=6, help="Maximum new sessions in this invocation")
    ap.add_argument("--poll-interval", type=float, default=60)
    ap.add_argument("--dataset-wait", type=float, default=900)
    ap.add_argument("--backend", choices=["vllm", "mock"])
    ap.add_argument("--mock-stop-after-batches", type=int, help="Local mock testing only")
    ap.add_argument("--bundle", type=Path, default=HERE / "bundle")
    ap.add_argument("--runs-dir", type=Path, default=HERE / "runs")
    ap.add_argument("--execute", action="store_true", help="Actually upload private datasets and launch private GPU kernels")
    ap.add_argument("--approved-test-launch", action="store_true",
                    help="Confirm the frozen protocol before real non-pilot runs")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--abandon-unlaunched", action="store_true",
                      help="Clear an uncertain launch only if its kernel is absent from Kaggle")
    return ap


def csv_arg(value, field):
    result = [x.strip() for x in value.split(",") if x.strip()]
    if not result or len(set(result)) != len(result):
        raise ValueError(f"Invalid --{field}: {value}")
    return result


def desired_config(args, bundle, existing=None):
    if existing:
        cfg = json.loads(json.dumps(existing))
    else:
        m = verify_bundle(bundle)
        experiments = csv_arg(args.experiments or "pilot", "experiments")
        if experiments == ["all"]:
            experiments = list(m["briefings"])
        backend = args.backend or "vllm"
        meta = read_json(bundle / "dataset-metadata.json")
        owner, dataset = meta["id"].split("/")
        if owner != OWNER:
            raise ValueError(f"Bundle dataset must belong to {OWNER}")
        cfg = {
            "run_id": args.run_id,
            "experiments": experiments,
            "models": csv_arg(args.models, "models") if args.models else None,
            "shards": 2,
            "select_shards": None,
            "settings": dict(DEFAULT_SETTINGS),
            "backend": backend,
            "platform": "local_mock" if backend == "mock" else "kaggle_t4x2",
            "bundle_id": m["bundle_id"],
            "dataset": dataset,
            "max_hours": 7.5,
            "grace_seconds": 900,
            "mock_stop_after_batches": None,
        }

    changes = {}
    if args.experiments is not None:
        exps = csv_arg(args.experiments, "experiments")
        if exps == ["all"]:
            exps = list(read_json(bundle / "bundle_manifest.json")["briefings"])
        changes["experiments"] = exps
    if args.models is not None:
        changes["models"] = csv_arg(args.models, "models")
    if args.shards is not None:
        changes["shards"] = args.shards
    if args.select_shards is not None:
        changes["select_shards"] = [int(x) for x in csv_arg(args.select_shards, "select-shards")]
    if args.backend is not None:
        changes["backend"] = args.backend
    if args.max_hours is not None:
        changes["max_hours"] = args.max_hours
    if args.mock_stop_after_batches is not None:
        changes["mock_stop_after_batches"] = args.mock_stop_after_batches

    setting_args = {
        "conditions": args.conditions, "batch_size": args.batch_size,
        "max_tokens": args.max_tokens, "min_raw_sum": args.min_raw_sum,
        "max_raw_sum": args.max_raw_sum, "disable_prefix_caching": args.disable_prefix_caching,
    }
    differences = []
    for k, v in changes.items():
        if existing and cfg.get(k) != v:
            differences.append(k)
        cfg[k] = v
    for k, v in setting_args.items():
        if v is not None:
            if existing and cfg["settings"].get(k) != v:
                differences.append(k)
            cfg["settings"][k] = v
    if differences:
        raise ValueError(f"Existing run has different settings: {', '.join(differences)}. Use a new --run-id.")

    if not 0 < cfg["max_hours"] <= 7.5:
        raise ValueError("--max-hours must be greater than 0 and at most 7.5")
    if cfg["settings"]["batch_size"] < 1 or cfg["settings"]["max_tokens"] < 1:
        raise ValueError("Batch size and max tokens must be positive")
    if cfg["mock_stop_after_batches"] is not None:
        if cfg["backend"] != "mock" or cfg["mock_stop_after_batches"] < 1:
            raise ValueError("--mock-stop-after-batches requires mock backend and a positive number")
    identity = {k: v for k, v in cfg.items() if k not in {"fingerprint", "max_hours", "grace_seconds", "mock_stop_after_batches"}}
    cfg["fingerprint"] = sha(canon(identity))
    return cfg


def main(argv=None, api=None):
    args = parser().parse_args(argv)
    if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,30}[a-z0-9])?", args.run_id):
        raise ValueError("--run-id must be 1-32 lowercase letters, digits, or hyphens")
    if args.max_sessions < 1 or args.poll_interval < 0:
        raise ValueError("Invalid session limit or polling interval")
    runs = args.runs_dir.resolve()
    for protected in [(HERE.parent / "project").resolve(), (HERE.parent / "handoff").resolve()]:
        if runs == protected or runs.is_relative_to(protected):
            raise ValueError(f"Refusing to write into {protected}")
    run_dir = runs / args.run_id
    existing = (run_dir / "state.json").exists()

    if args.verify_only or args.status:
        if not existing:
            raise ValueError(f"No such run: {args.run_id}")
        c = Controller(run_dir, args, api)
        result = c.verify_saved() if args.verify_only else {
            "status": c.state["status"], "active": c.state["active"], "sessions": c.state["sessions"]
        }
        print(json.dumps(result, indent=2))
        return 0

    bundle = run_dir / "bundle" if existing else args.bundle.resolve()
    old = read_json(run_dir / "state.json")["config"] if existing else None
    cfg = desired_config(args, bundle, old)
    build_plan(bundle, cfg)

    if cfg["backend"] == "vllm" and not args.execute:
        if existing:
            Controller(run_dir, args, api).preview()
        else:
            # Dry runs do not freeze a run ID, so the bundle can still be rebuilt.
            preview_dir = runs / "_previews" / args.run_id
            units = build_plan(bundle, cfg)
            ncfg = dict(cfg, session=1, previous_session=0,
                        kernel=f"{OWNER}/" + short_name("ar-v2", args.run_id, "-s1"))
            meta = render_worker((HERE / "worker.py").read_text(), ncfg, preview_dir,
                                 [f"{OWNER}/{cfg['dataset']}"])
            print(json.dumps({
                "mode": "dry-run; nothing uploaded or launched",
                "kernel_metadata": meta,
                "settings": cfg["settings"],
                "summary": summarize(units, {}),
            }, indent=2))
        return 0

    if cfg["backend"] == "vllm" and any(e != "pilot" for e in cfg["experiments"]) and not args.approved_test_launch:
        raise ValueError("Real non-pilot runs require --approved-test-launch after protocol freeze.")

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another controller is using run {args.run_id}")
        c = Controller(run_dir, args, api)
        if c.state is None:
            c.initialize(cfg, bundle)
        else:
            desired_config(args, run_dir / "bundle", c.cfg)
        if args.abandon_unlaunched:
            a = c.state["active"]
            if not a or a.get("phase") != "pushing":
                raise ValueError("There is no uncertain kernel launch to abandon")
            if a["kernel"] in c.list_my_kernels(a["kernel"]):
                raise RuntimeError("The kernel exists; rerun the controller to monitor it")
            c.state["active"] = None
            c.save()
            print("Cleared uncertain launch.")
            return 0
        return c.run()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Controller interrupted. Active remote session state is saved; rerun to resume.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"ERROR: {redact(str(exc))}", file=sys.stderr)
        sys.exit(1)
