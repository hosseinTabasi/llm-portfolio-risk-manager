#!/usr/bin/env python3
"""Build the Kaggle bundle from project/ (read-only). Add --upload to publish it privately."""
from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from worker import atomic, canon, json_lines, load_models, read_json, safe_path, sha, verify_bundle, write_json

OWNER = "hosseintabasi"
DEFAULT_DATASET = "agentic-risk-v2-bundle"
KAGGLE_PY = Path(os.environ.get("KAGGLE_PYTHON", sys.executable))


def kaggle_bin():
    return shutil.which("kaggle") or str(Path.home() / ".local/bin/kaggle")


def redact(text):
    return re.sub(r"KGAT_[A-Za-z0-9_\-]+", "[REDACTED]", text or "")


def cli(*args, check=True, timeout=300):
    cmd = [kaggle_bin(), *map(str, args)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    out = redact((p.stdout or "") + ("\n" + p.stderr if p.stderr else "")).strip()
    if check and p.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(map(str, args))} failed ({p.returncode}): {out}")
    return p.returncode, out


def sdk_info(ref=None):
    """Read account and dataset visibility through the installed official Kaggle SDK."""
    script = r"""
import contextlib, io, json, sys
with contextlib.redirect_stdout(io.StringIO()):
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
result = {"username": api.get_config_value(api.CONFIG_NAME_USER)}
if len(sys.argv) > 1:
    owner, slug = sys.argv[1].split("/")
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
    with api.build_kaggle_client() as client:
        req = ApiGetDatasetRequest()
        req.owner_slug = owner
        req.dataset_slug = slug
        d = client.datasets.dataset_api_client.get_dataset(req)
        result.update(is_private=bool(d.is_private), current_version_number=int(d.current_version_number), ref=d.ref)
print(json.dumps(result))
"""
    py = str(KAGGLE_PY) if KAGGLE_PY.exists() else sys.executable
    p = subprocess.run([py, "-c", script] + ([ref] if ref else []), capture_output=True, text=True, timeout=120)
    if p.returncode:
        raise RuntimeError("Kaggle metadata check failed: " + redact(p.stderr[-2000:]))
    result = json.loads(p.stdout.strip().splitlines()[-1])
    if result.get("username") != OWNER:
        raise RuntimeError(f"Expected Kaggle account {OWNER}, found {result.get('username')}")
    if ref and result.get("is_private") is not True:
        raise RuntimeError(f"Dataset {ref} is not private; stopping")
    return result


class KaggleAPI:
    def call(self, *args, **kwargs):
        return cli(*args, **kwargs)

    def account(self):
        return sdk_info()

    def dataset_exists(self, ref):
        slug = ref.split("/")[1]
        _, out = cli("datasets", "list", "-m", "--csv", "-s", slug, "--page-size", "100")
        # CSV begins with a ref header; ignore any warning lines before it.
        lines = out.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("ref,"):
                return any(row.get("ref") == ref for row in csv.DictReader(io.StringIO("\n".join(lines[i:]))))
        if "No datasets found" in out or not out.strip():
            return False
        raise RuntimeError(f"Could not interpret Kaggle dataset listing: {out}")

    def dataset_info(self, ref):
        return sdk_info(ref)

    def dataset_status(self, ref):
        _, out = cli("datasets", "status", ref, "--format", "json")
        start = out.find("{")
        if start < 0:
            raise RuntimeError(f"Unexpected dataset status: {out}")
        return json.JSONDecoder().raw_decode(out[start:])[0]

    def remote_manifest(self, ref, filename, version=None):
        import gzip
        import zipfile
        target = f"{ref}/{version}" if version else ref
        with tempfile.TemporaryDirectory(prefix="kaggle-manifest-") as d:
            cli("datasets", "download", target, "-f", filename, "-p", d, "-o", "-q")
            for p in Path(d).iterdir():
                data = p.read_bytes()
                if data[:2] == b"\x1f\x8b":
                    data = gzip.decompress(data)
                if zipfile.is_zipfile(p):
                    with zipfile.ZipFile(p) as z:
                        for name in z.namelist():
                            if Path(name).name == filename:
                                return json.loads(z.read(name))
                else:
                    return json.loads(data)
        raise RuntimeError(f"Could not download {filename} from {ref}")


def dataset_metadata(slug):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{4,48}[a-z0-9]", slug):
        raise ValueError(f"Invalid dataset slug: {slug}")
    return {"title": slug, "id": f"{OWNER}/{slug}", "licenses": [{"name": "other"}]}


def upload_private_dataset(api, folder: Path, manifest_name="bundle_manifest.json",
                           wait_seconds=900, poll_seconds=10):
    """Create or version a private dataset; reuse the remote dataset if its content is identical."""
    meta = read_json(folder / "dataset-metadata.json")
    ref = meta["id"]
    if not ref.startswith(OWNER + "/"):
        raise ValueError(f"Dataset must belong to {OWNER}")
    local = read_json(folder / manifest_name)
    api.account()
    exists = api.dataset_exists(ref)
    before = 0
    if exists:
        info = api.dataset_info(ref)
        before = info["current_version_number"]
        st = api.dataset_status(ref)
        if st.get("status") != "ready":
            raise RuntimeError(f"Dataset {ref} is not ready: {st}")
        remote = api.remote_manifest(ref, manifest_name, before)
        if remote == local:
            print(f"Private dataset {ref} already contains this content (version {before}).", flush=True)
            return {"ref": ref, "version": before}
        _, out = api.call("datasets", "version", "-p", folder, "-m",
                          f"Update {manifest_name} {sha(canon(local))[:12]}", "-q", "-t", "-r", "zip")
        if "Dataset version is being created" not in out:
            raise RuntimeError(f"Dataset version upload was not confirmed: {out}")
    else:
        _, out = api.call("datasets", "create", "-p", folder, "-q", "-t", "-r", "zip")
        if "Your private Dataset is being created" not in out:
            raise RuntimeError(f"Private dataset creation was not confirmed: {out}")
    print(out, flush=True)
    deadline = time.time() + wait_seconds
    last = None
    while time.time() < deadline:
        try:
            st = api.dataset_status(ref)
            last = st
            if st.get("status") == "ready" and int(st.get("current_version_number") or 0) > before:
                version = int(st["current_version_number"])
                info = api.dataset_info(ref)
                remote = api.remote_manifest(ref, manifest_name, version)
                if remote != local:
                    raise ValueError(f"Uploaded dataset {ref} does not match local manifest")
                if info["current_version_number"] != version:
                    raise ValueError(f"Dataset {ref} changed while uploading")
                return {"ref": ref, "version": version}
            if st.get("status") in {"error", "failed"}:
                raise ValueError(f"Kaggle failed to process dataset {ref}: {st}")
        except RuntimeError as exc:
            last = str(exc)
        time.sleep(poll_seconds)
    raise TimeoutError(f"Timed out waiting for dataset {ref}: {last}")


def module_path(project: Path, module: str):
    parts = module.split(".")
    if not parts or parts[0] != "src":
        return []
    found = []
    for i in range(1, len(parts) + 1):
        base = project.joinpath(*parts[:i])
        init = base / "__init__.py"
        if init.is_file():
            found.append(init)
    base = project.joinpath(*parts)
    py = base.with_suffix(".py")
    if py.is_file():
        found.append(py)
    return found


def imports_of(project: Path, path: Path, data: bytes):
    tree = ast.parse(data, filename=str(path))
    rel = path.relative_to(project)
    package = list(rel.parts[:-1])
    deps = []
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                prefix = package[:len(package) - node.level + 1]
                base = ".".join(prefix + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            names = [base] + [base + "." + a.name for a in node.names if a.name != "*"]
        for name in names:
            if name == "src" or name.startswith("src."):
                deps.extend(module_path(project, name))
    return deps


def build_bundle(project: Path, dest: Path, dataset_slug=DEFAULT_DATASET, includes=()):
    project = project.resolve()
    dest = dest.resolve()
    base = HERE.parent.resolve()
    for protected in [project]:
        protected = protected.resolve()
        if dest == protected or dest.is_relative_to(protected) or protected.is_relative_to(dest):
            raise ValueError(f"Refusing to write bundle to protected or overlapping path: {dest}")
    if dest == HERE or dest == base or dest == Path("/"):
        raise ValueError(f"Refusing to replace {dest}")

    llm = project / "src/llm"
    if not (llm / "runner_v2.py").is_file():
        raise FileNotFoundError(llm / "runner_v2.py")

    def allowed(p):
        rel = p.relative_to(project)
        return not any(part == "__pycache__" or part.startswith(".") for part in rel.parts) and p.suffix not in {".pyc", ".pyo"}

    sources = set()
    for p in llm.rglob("*"):
        if p.is_symlink():
            raise ValueError(f"Refusing symlink: {p}")
        if p.is_file() and allowed(p):
            sources.add(p)
    briefings = sorted((project / "data/processed").glob("briefings_*.jsonl"))
    if not briefings:
        raise FileNotFoundError("No data/processed/briefings_*.jsonl files")
    sources.update(briefings)
    for item in includes:
        p = safe_path(project, item)
        if not p.exists():
            raise FileNotFoundError(p)
        candidates = [p] if p.is_file() else [x for x in p.rglob("*") if x.is_file()]
        for x in candidates:
            if x.is_symlink():
                raise ValueError(f"Refusing symlink: {x}")
            if allowed(x):
                sources.add(x)

    for attempt in range(3):
        contents = {}
        queue = sorted(sources)
        while queue:
            p = queue.pop(0)
            rel = str(p.relative_to(project))
            if rel in contents:
                continue
            if p.is_symlink():
                raise ValueError(f"Refusing symlink: {p}")
            data = p.read_bytes()
            if re.search(rb"KGAT_[A-Za-z0-9]{12,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", data):
                raise ValueError(f"Possible credential in {rel}; refusing to package")
            contents[rel] = data
            if p.suffix == ".py":
                queue.extend(x for x in imports_of(project, p, data) if str(x.relative_to(project)) not in contents)
        current_llm = {p for p in llm.rglob("*") if p.is_file() and allowed(p)}
        current_briefings = set((project / "data/processed").glob("briefings_*.jsonl"))
        initial_llm = {p for p in sources if p.is_relative_to(llm)}
        changed = current_llm != {project / r for r in contents if (project / r).is_relative_to(llm)}
        changed = changed or current_briefings != set(briefings)
        changed = changed or any(not (project / r).is_file() or (project / r).read_bytes() != b for r, b in contents.items())
        if not changed:
            break
        raise RuntimeError("project/ changed during packaging; rerun the same command after it settles")

    if "src/__init__.py" not in contents:
        contents["src/__init__.py"] = b""
    if "src/llm/__init__.py" not in contents:
        contents["src/llm/__init__.py"] = b""

    briefing_map = {}
    counts = {}
    for p in briefings:
        exp = p.stem[len("briefings_"):]
        if not re.fullmatch(r"[a-z0-9]+", exp):
            raise ValueError(f"Unsupported experiment filename: {p.name}")
        rel = str(p.relative_to(project))
        rows, _, _ = json_lines(contents[rel], rel)
        if not rows:
            raise ValueError(f"Empty briefing file: {rel}")
        for i, r in enumerate(rows, 1):
            for k in ("experiment", "condition", "portfolio", "decision_date", "seed", "temperature", "systems", "data_block"):
                if k not in r:
                    raise ValueError(f"{rel}:{i}: missing {k}")
            if r["experiment"] != exp:
                raise ValueError(f"{rel}:{i}: experiment is {r['experiment']!r}")
            if not isinstance(r["systems"], list) or not r["systems"]:
                raise ValueError(f"{rel}:{i}: systems must be a nonempty list")
            if "M2" in r["systems"] and "M1" not in r["systems"]:
                raise ValueError(f"{rel}:{i}: M2 requires M1")
        briefing_map[exp] = rel
        counts[exp] = {"briefings": len(rows), "calls_per_unfiltered_model": sum(len(r["systems"]) for r in rows)}

    body = {
        "kind": "agentic-risk-bundle",
        "format": 1,
        "files": {rel: sha(data) for rel, data in sorted(contents.items())},
        "briefings": briefing_map,
        "counts": counts,
    }
    manifest = dict(body, bundle_id=sha(canon(body)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".bundle-stage-", dir=dest.parent))
    backup = None
    try:
        for rel, data in contents.items():
            p = safe_path(stage, rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        write_json(stage / "bundle_manifest.json", manifest)
        write_json(stage / "dataset-metadata.json", dataset_metadata(dataset_slug))
        verify_bundle(stage)
        load_models(stage)
        if dest.exists():
            if not (dest / "bundle_manifest.json").is_file():
                raise RuntimeError(f"Refusing to replace unrecognized directory: {dest}")
            verify_marker = read_json(dest / "bundle_manifest.json")
            if verify_marker.get("kind") != "agentic-risk-bundle":
                raise RuntimeError(f"Refusing to replace unrecognized directory: {dest}")
            backup = Path(tempfile.mkdtemp(prefix=".bundle-old-", dir=dest.parent))
            backup.rmdir()
            os.replace(dest, backup)
        try:
            os.replace(stage, dest)
        except BaseException:
            if backup is not None:
                os.replace(backup, dest)
                backup = None
            raise
        if backup is not None:
            shutil.rmtree(backup)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, default=HERE.parents[1])
    ap.add_argument("--dest", type=Path, default=HERE / "bundle")
    ap.add_argument("--dataset", default=DEFAULT_DATASET, help="Dataset slug under hosseintabasi")
    ap.add_argument("--include", action="append", default=[], help="Additional file or directory relative to project/")
    ap.add_argument("--upload", action="store_true", help="Create or update the private Kaggle dataset")
    args = ap.parse_args()
    m = build_bundle(args.project, args.dest, args.dataset, args.include)
    print(json.dumps({"bundle": str(args.dest.resolve()), "bundle_id": m["bundle_id"],
                      "files": len(m["files"]), "briefings": m["counts"]}, indent=2))
    if args.upload:
        print(json.dumps(upload_private_dataset(KaggleAPI(), args.dest.resolve()), indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {redact(str(exc))}", file=sys.stderr)
        sys.exit(1)
