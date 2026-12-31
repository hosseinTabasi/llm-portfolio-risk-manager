#!/usr/bin/env python3
"""Local integration tests. Uses only mock inference and simulated Kaggle transport."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import controller
import package
import worker as w


class FakeKaggle(package.KaggleAPI):
    def __init__(self, root):
        self.root = root
        self.datasets = {}
        self.kernels = {}
        self.calls = []
        self.public = set()
        self.corrupt_next = False
        self.fail_status = 0

    def account(self):
        return {"username": package.OWNER}

    def dataset_exists(self, ref):
        return ref in self.datasets

    def dataset_info(self, ref):
        if ref in self.public:
            raise RuntimeError(f"Dataset {ref} is not private; stopping")
        return {"is_private": True, "current_version_number": self.datasets[ref]["version"]}

    def dataset_status(self, ref):
        return {"status": "ready", "current_version_number": self.datasets[ref]["version"]}

    def remote_manifest(self, ref, filename, version=None):
        return w.read_json(self.datasets[ref]["path"] / filename)

    def call(self, *args, check=True, timeout=300):
        args = [str(a) for a in args]
        self.calls.append(args)
        cmd = tuple(args[:2])

        def opt(name):
            return args[args.index(name) + 1]

        if cmd == ("quota",) or args[0] == "quota":
            return 0, "resource used remaining total refreshAt\nGPU 0.08h 29.92h 30.00h 2027-01-02"
        if cmd in [("datasets", "create"), ("datasets", "version")]:
            assert "--public" not in args and "-u" not in args
            folder = Path(opt("-p"))
            ref = w.read_json(folder / "dataset-metadata.json")["id"]
            dest = self.root / "datasets" / ref.split("/")[1]
            version = 1
            if ref in self.datasets:
                version = self.datasets[ref]["version"] + 1
                shutil.rmtree(dest)
            shutil.copytree(folder, dest)
            self.datasets[ref] = {"version": version, "path": dest}
            if cmd[1] == "create":
                return 0, "Your private Dataset is being created."
            return 0, "Dataset version is being created."
        if cmd == ("kernels", "list"):
            return 0, "ref,title\n" + "".join(f"{k},{k}\n" for k in self.kernels)
        if cmd == ("kernels", "push"):
            folder = Path(opt("-p"))
            meta = w.read_json(folder / "kernel-metadata.json")
            assert meta["is_private"] is True and meta["enable_tpu"] is False
            assert opt("--accelerator") == "NvidiaTeslaT4"
            ref = meta["id"]
            assert ref not in self.kernels
            kdir = self.root / "kernels" / ref.split("/")[1]
            inp = kdir / "input" / "datasets" / package.OWNER
            inp.mkdir(parents=True)
            for ds in meta["dataset_sources"]:
                shutil.copytree(self.datasets[ds]["path"], inp / ds.split("/")[1])
            # Simulate a remote kernel locally: run the frozen code with the mock backend.
            # The actual generated remote kernel remains untouched and uses vLLM.
            import runpy
            ns = runpy.run_path(str(folder / "worker.py"))
            cfg = dict(ns["EMBEDDED_CONFIG"])
            assert cfg["backend"] == "vllm"
            cfg["backend"] = "mock"
            cfg["mock_stop_after_batches"] = 1
            # Output records must retain the platform expected by the controller.
            cfg_path = kdir / "local_config.json"
            w.write_json(cfg_path, cfg)
            with open(kdir / "worker.log", "w") as log:
                p = subprocess.run(
                    [controller.local_python(), str(HERE / "worker.py"), "--config", str(cfg_path),
                     "--input-root", str(kdir / "input"), "--output-root", str(kdir / "output")],
                    stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                )
            # Give the simulated remote records GPU provenance expected by the real-run verifier.
            outroot = kdir / "output/agentic_risk_output"
            mf = outroot / "checkpoint_manifest.json"
            if mf.exists():
                m = w.read_json(mf)
                for rel in m["files"]:
                    fp = outroot / rel
                    rows = w.json_lines(fp.read_bytes())[0]
                    for row in rows:
                        row["gpu_name"] = "Tesla T4"
                    blob = b"".join((json.dumps(row) + "\n").encode() for row in rows)
                    fp.write_bytes(blob)
                    m["files"][rel] = {"sha256": w.sha(blob), "bytes": len(blob)}
                w.write_json(mf, m)
            self.kernels[ref] = {"dir": kdir, "meta": meta, "rc": p.returncode}
            return 0, "Kernel version 1 successfully pushed."
        if cmd == ("kernels", "pull"):
            ref = args[2]
            w.write_json(Path(opt("-p")) / "kernel-metadata.json", self.kernels[ref]["meta"])
            return 0, ""
        if cmd == ("kernels", "status"):
            if self.fail_status:
                self.fail_status -= 1
                return 1, "temporary network error"
            ref = "/".join(args[2].split("/")[:2])
            rc = self.kernels[ref]["rc"]
            return 0, f'{ref} has status "KernelWorkerStatus.{"COMPLETE" if rc == 0 else "ERROR"}"'
        if cmd == ("kernels", "output"):
            ref = "/".join(args[2].split("/")[:2])
            shutil.copytree(self.kernels[ref]["dir"] / "output", Path(opt("-p")), dirs_exist_ok=True)
            if self.corrupt_next:
                self.corrupt_next = False
                p = next((Path(opt("-p")) / "agentic_risk_output/shards").glob("*.jsonl"))
                with open(p, "ab") as f:
                    f.write(b"corrupt\n")
            return 0, ""
        raise AssertionError(f"Unexpected simulated command: {args}")


def invoke(runs, *args, api=None):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = controller.main(["--runs-dir", str(runs), "--poll-interval", "0", *map(str, args)], api=api)
    if rc not in (0, 2):
        print(buf.getvalue())
    return rc, buf.getvalue()


def must_fail(fn, contains=None):
    try:
        fn()
    except Exception as exc:
        if contains and contains.lower() not in str(exc).lower():
            raise AssertionError(f"Expected error containing {contains!r}, got {exc!r}") from exc
        return str(exc)
    raise AssertionError("Expected failure did not occur")


def records(run):
    result = {}
    for p in sorted((run / "results").glob("*.jsonl")):
        for row in w.json_lines(p.read_bytes())[0]:
            assert row["call_id"] not in result
            result[row["call_id"]] = row
    return result


def comparable(rows):
    ignored = {"run_id", "latency_s"}
    return {k: {f: v for f, v in row.items() if f not in ignored} for k, row in rows.items()}


def main():
    started = time.time()
    project = HERE.parent / "project"
    before = {str(p.relative_to(project)): w.sha(p.read_bytes())
              for p in (project / "src/llm").glob("*") if p.is_file()}
    checks = []

    def passed(name):
        checks.append(name)
        print("PASS:", name, flush=True)

    with tempfile.TemporaryDirectory(prefix="kaggle-launcher-test-") as td:
        tmp = Path(td)
        bundle = tmp / "bundle"
        runs = tmp / "runs"
        p = subprocess.run([sys.executable, str(HERE / "package.py"), "--dest", str(bundle)],
                           capture_output=True, text=True, check=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        manifest = w.verify_bundle(bundle)
        assert (bundle / "dataset-metadata.json").exists()
        passed("one-command package and bundle checksums")

        fake = FakeKaggle(tmp / "fake")
        rc, out = invoke(runs, "--run-id", "dry", "--experiments", "all", "--bundle", bundle, api=fake)
        assert rc == 0 and not fake.calls and not (runs / "dry").exists()
        preview = json.loads(out)
        assert preview["summary"]["expected"] == 8346, preview["summary"]
        assert preview["kernel_metadata"]["is_private"] is True
        passed("dry run plans 8,346 calls without remote actions")

        must_fail(lambda: invoke(runs, "--run-id", "blocked", "--experiments", "e1",
                                 "--bundle", bundle, "--execute", api=fake), "approved")
        assert not fake.calls
        passed("real non-pilot launch requires approval flag")

        # Build an independent fixture containing only development-pilot inputs.
        fixture = tmp / "fixture"
        shutil.copytree(bundle / "src", fixture / "src")
        (fixture / "data/processed").mkdir(parents=True)
        pilot = w.json_lines((bundle / "data/processed/briefings_pilot.jsonl").read_bytes())[0]
        data = fixture / "data/processed"
        def save(exp, rows):
            (data / f"briefings_{exp}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        save("pilot", pilot)

        probes = []
        for i, systems in enumerate([["M1", "M2"], ["MEM_PROBE"], ["ID_PROBE"]]):
            r = copy.deepcopy(pilot[i])
            r.update(experiment="e2", systems=systems, condition=f"synthetic_{i}")
            probes.append(r)
        save("e2", probes)
        e6 = []
        for i in range(4):
            r = copy.deepcopy(pilot[i])
            r.update(experiment="e6", systems=["TOP1"] if i < 2 else ["M1", "M2"],
                     condition="top1" if i < 2 else "qwen3_4b")
            e6.append(r)
        save("e6", e6)
        fb = tmp / "fixture-bundle"
        package.build_bundle(fixture, fb)

        rc, _ = invoke(runs, "--run-id", "baseline", "--backend", "mock",
                       "--experiments", "pilot", "--bundle", fb)
        assert rc == 0
        baseline = records(runs / "baseline")
        assert len(baseline) == 240

        # Compare against the unmodified runner CLI for one model.
        direct = tmp / "direct.jsonl"
        subprocess.run(
            [controller.local_python(), "-m", "src.llm.runner_v2",
             "--briefings", str(data / "briefings_pilot.jsonl"), "--out", str(direct),
             "--model", "qwen3-8b", "--backend", "mock", "--batch-size", "16",
             "--max-tokens", "512", "--min-raw-sum", "0.25", "--max-raw-sum", "4.0",
             "--run-id", "direct", "--platform", "local_mock"],
            cwd=bundle, check=True, capture_output=True, text=True,
            env=dict(os.environ, PYTHONPATH=str(bundle), PYTHONDONTWRITEBYTECODE="1"),
        )
        direct_rows = {r["call_id"]: r for r in w.json_lines(direct.read_bytes())[0]}
        assert comparable(direct_rows) == comparable({k: v for k, v in baseline.items() if v["model_key"] == "qwen3-8b"})
        passed("240-call dual-worker mock pilot matches direct runner output")

        rc, _ = invoke(runs, "--run-id", "resume", "--backend", "mock", "--bundle", fb,
                       "--mock-stop-after-batches", "1", "--max-sessions", "1")
        assert rc == 2
        partial = records(runs / "resume")
        assert 0 < len(partial) < 240
        first = w.read_json(runs / "resume/sessions/001/mock_output/agentic_risk_output/checkpoint_manifest.json")
        assert first["status"] == "partial"
        assert {t["gpu"] for t in first["tasks"]} == {"0", "1"}
        assert len({t["model"] for t in first["tasks"][:2]}) == 2
        rc, _ = invoke(runs, "--run-id", "resume", "--backend", "mock", "--max-sessions", "30")
        assert rc == 0
        resumed = records(runs / "resume")
        w.require_preserved(partial, resumed)
        assert comparable(resumed) == comparable(baseline)
        n_sessions = len(w.read_json(runs / "resume/state.json")["sessions"])
        rc, _ = invoke(runs, "--run-id", "resume", "--backend", "mock")
        assert rc == 0 and len(w.read_json(runs / "resume/state.json")["sessions"]) == n_sessions
        passed(f"checkpoint and resume across {n_sessions} local sessions without duplicates")

        rc, _ = invoke(runs, "--run-id", "other", "--backend", "mock", "--bundle", fb,
                       "--experiments", "e2,e6", "--shards", "3")
        assert rc == 0
        other = records(runs / "other")
        # E2: 3 models * 4 calls; E6: 3 models * 2 + 1 model * 4.
        assert len(other) == 12 + 10, len(other)
        assert all(r["condition"] == "qwen3_4b" for r in other.values() if r["model_key"] == "qwen3-4b")
        passed("probe, Top-1, and E6 model-specific sharding")

        rc, _ = invoke(runs, "--run-id", "single", "--backend", "mock", "--bundle", fb,
                       "--models", "qwen3-8b", "--shards", "4", "--select-shards", "0,2")
        assert rc == 0 and len(records(runs / "single")) == 40
        single = w.read_json(runs / "single/sessions/001/mock_output/agentic_risk_output/checkpoint_manifest.json")
        assert {t["gpu"] for t in single["tasks"]} == {"0", "1"}
        passed("selected shards and single-model distribution across two workers")

        # Simulate remote controller transport while executing only mock inference.
        rc, _ = invoke(runs, "--run-id", "transport", "--bundle", fb, "--execute",
                       "--max-sessions", "1", api=fake)
        assert rc == 2
        assert all(ds.startswith(package.OWNER + "/") for ds in fake.datasets)

        fake.corrupt_next = True
        old_state = w.read_json(runs / "transport/state.json")
        fake.fail_status = 1
        # Allow several sessions internally; corruption occurs on the next download.
        rc_error = must_fail(lambda: invoke(runs, "--run-id", "transport", "--execute",
                                            "--max-sessions", "1", api=fake), "checksum")
        assert rc_error
        after_bad = w.read_json(runs / "transport/state.json")
        assert after_bad["active"] is not None
        assert after_bad["checkpoint"] == old_state["checkpoint"]
        launched = len(fake.kernels)
        rc, _ = invoke(runs, "--run-id", "transport", "--execute", "--max-sessions", "30", api=fake)
        # Resuming downloads the same active session; no additional launch occurs before that collection.
        assert rc == 0
        assert len(records(runs / "transport")) == 240
        assert len(fake.kernels) > launched
        cp_ref = package.OWNER + "/" + controller.short_name("ar-v2-ckpt", "transport")
        assert cp_ref in fake.datasets
        shared = package.OWNER + "/" + package.DEFAULT_DATASET
        assert fake.datasets[shared]["version"] == 1
        passed("simulated remote upload, polling retry, corruption rejection, download, and resume")

        # A public existing dataset must prevent any upload.
        bad = FakeKaggle(tmp / "bad")
        bad.datasets[shared] = fake.datasets[shared]
        bad.public.add(shared)
        must_fail(lambda: package.upload_private_dataset(bad, fb), "not private")
        assert not bad.calls
        passed("refusal to use a public dataset")

        # Deadline already effectively expired: worker should save a checkpoint without losing data.
        c = controller.Controller(runs / "baseline", controller.parser().parse_args(["--run-id", "baseline"]))
        cfg = dict(c.cfg, run_id="deadline", session=1, previous_session=0, max_hours=1e-12)
        inp = tmp / "deadline-input"
        shutil.copytree(fb, inp / "bundle")
        with contextlib.redirect_stdout(io.StringIO()):
            rc = w.worker_main(cfg, inp, tmp / "deadline-output")
        assert rc == 0
        dm = w.read_json(tmp / "deadline-output/agentic_risk_output/checkpoint_manifest.json")
        assert dm["status"] == "partial"
        passed("wall-clock deadline produces a resumable partial checkpoint")

        # Hard-stopped worker recovery.
        rc, _ = invoke(runs, "--run-id", "salvage", "--backend", "mock", "--bundle", fb,
                       "--mock-stop-after-batches", "1", "--max-sessions", "1")
        sc = controller.Controller(runs / "salvage", controller.parser().parse_args(["--run-id", "salvage"]))
        previous = records(runs / "salvage")
        # Launch another local session, then pretend Kaggle terminated it before finalization.
        sc.launch()
        sroot = runs / "salvage/sessions/002/mock_output/agentic_risk_output"
        sm = w.read_json(sroot / "checkpoint_manifest.json")
        sm["status"] = "running"
        w.write_json(sroot / "checkpoint_manifest.json", sm)
        target = next((sroot / "shards").glob("*.jsonl"))
        with open(target, "ab") as f:
            f.write(b'{"truncated":')
        rep = sc.collect("ERROR")
        assert rep["salvaged"] and rep["repaired_truncated_files"]
        w.require_preserved(previous, records(runs / "salvage"))
        passed("recovery of an interrupted session with a truncated final line")

        must_fail(lambda: invoke(runs, "--run-id", "resume", "--backend", "mock", "--shards", "3"), "different settings")
        changed = fb / "src/llm/prompts_v2.py"
        with open(changed, "a") as f:
            f.write("\n# tampered\n")
        must_fail(lambda: w.verify_bundle(fb), "checksum")
        must_fail(lambda: package.build_bundle(project, project / "forbidden-bundle"), "protected")
        passed("conflicting resume settings, modified bundle, and protected project writes rejected")

    after = {str(p.relative_to(project)): w.sha(p.read_bytes())
             for p in (project / "src/llm").glob("*") if p.is_file()}
    report = {
        "passed": len(checks),
        "checks": checks,
        "seconds": round(time.time() - started, 2),
        "backend": "mock",
        "source_unchanged_during_test": before == after,
    }
    w.write_json(HERE / "mock_test_report.json", report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
