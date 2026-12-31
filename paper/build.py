#!/usr/bin/env python3
"""Build the core paper and online appendix with pdflatex and BibTeX."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent
sys.path.insert(0, str(PAPER))
from check_citations import check
from generate_results import verify

IDENTIFIERS = ["Hossein Tabasi", "Shoolini", "0009-0007-1923-1166", "husseintabasi8@gmail.com"]


def run(cmd: list[str], cwd: Path, env: dict[str, str], log: Path) -> None:
    r = subprocess.run(cmd, cwd=cwd, env=env, text=True, encoding="utf-8", errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log.write_text(r.stdout, encoding="utf-8")
    if r.returncode != 0:
        tail = "\n".join(r.stdout.splitlines()[-60:])
        raise RuntimeError(f"Command failed ({r.returncode}): {' '.join(cmd)}\n{tail}")


def unwrap_log(text: str) -> str:
    # pdfTeX wraps log lines at max_print_line characters.
    return text.replace("\r", "")


def compile_doc(doc: str, out: Path, generated: Path, identified: bool) -> list[str]:
    env = os.environ.copy()
    env["max_print_line"] = "10000"
    env["error_line"] = "254"
    env["half_error_line"] = "238"
    # Build directory precedes paper/, so paper-generated resolves to this build's inputs.
    env["TEXINPUTS"] = os.pathsep.join([str(out), str(PAPER), ""])
    env["BIBINPUTS"] = os.pathsep.join([str(PAPER), str(out), ""])
    link = out / "paper-generated"
    if link.is_symlink() or link.exists():
        if not link.is_symlink():
            raise RuntimeError(f"Unexpected file: {link}")
        link.unlink()
    link.symlink_to(generated, target_is_directory=True)

    prefix = r"\def\PaperIdentified{1}" if identified else ""
    latex = [
        "pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
        f"-jobname={doc}", f"-output-directory={out}", prefix + rf"\input{{{doc}.tex}}",
    ]
    # Remove stale auxiliary files so a deleted citation cannot survive.
    for ext in ("aux", "bbl", "blg", "log", "out", "pdf"):
        (out / f"{doc}.{ext}").unlink(missing_ok=True)
    run(latex, out, env, out / f"{doc}.pass1.txt")
    aux = (out / f"{doc}.aux").read_text(encoding="utf-8", errors="replace")
    if "\\citation{" in aux:
        run(["bibtex", doc], out, env, out / f"{doc}.bibtex.txt")
    run(latex, out, env, out / f"{doc}.pass2.txt")
    run(latex, out, env, out / f"{doc}.pass3.txt")

    log = unwrap_log((out / f"{doc}.log").read_text(encoding="utf-8", errors="replace"))
    errors = []
    for line in log.splitlines():
        if line.startswith("!") or re.search(r"^.*\.tex:\d+:", line):
            errors.append(f"{doc}: {line}")
        elif re.search(r"(?:Citation|Reference|There were undefined).*?(?:undefined|references)", line, re.I) or "There were undefined references" in line:
            errors.append(f"{doc}: {line}")
        elif "multiply defined" in line or "Missing character:" in line:
            errors.append(f"{doc}: {line}")
        m = re.search(r"Overfull \\hbox \(([\d.]+)pt too wide\)", line)
        if m and float(m.group(1)) > 2:
            errors.append(f"{doc}: {line}")
        mv = re.search(r"Overfull \\vbox \(([\d.]+)pt too high\)", line)
        if mv and float(mv.group(1)) > 2:
            errors.append(f"{doc}: {line}")
    blg = out / f"{doc}.blg"
    if blg.exists():
        b = blg.read_text(encoding="utf-8", errors="replace")
        metadata_warnings = []
        for line in b.splitlines():
            if re.search(r"Warning--|I didn't find|error message|^(?:I found no)", line):
                # These fields are absent from references_verified.csv and must not be invented.
                if re.search(r"Warning--(?:no number and no volume in |page numbers missing in both pages and numpages fields in |empty (?:address|publisher|pages|volume|number) in )", line):
                    metadata_warnings.append(line)
                else:
                    errors.append(f"{doc} BibTeX: {line}")
        if metadata_warnings:
            (out / f"{doc}.bibliography-gaps.txt").write_text("\n".join(metadata_warnings) + "\n", encoding="utf-8")
            print(f"{doc}: {len(metadata_warnings)} BibTeX warnings about bibliographic fields absent from references_verified.csv; "
                  f"see {out / (doc + '.bibliography-gaps.txt')}")
        else:
            (out / f"{doc}.bibliography-gaps.txt").unlink(missing_ok=True)

    info = subprocess.run(["pdfinfo", str(out / f"{doc}.pdf")], check=True, text=True, capture_output=True).stdout
    pages = int(re.search(r"^Pages:\s+(\d+)", info, re.M).group(1))
    text = subprocess.run(["pdftotext", "-layout", str(out / f"{doc}.pdf"), "-"], check=True, text=True, capture_output=True).stdout
    if re.search(r"\?\?|\[\?\]", text):
        errors.append(f"{doc}: PDF contains an unresolved reference or citation")
    if not identified:
        pdfmeta = info + text
        for s in IDENTIFIERS:
            if s.lower() in pdfmeta.lower():
                errors.append(f"{doc}: anonymous PDF reveals identifying text: {s}")
    print(f"{doc}: {pages} page(s) -> {out / (doc + '.pdf')}")
    if doc == "main":
        if pages > 8:
            errors.append(f"main: {pages} pages exceed the 8-page limit including references (D-005, D-009)")
        # Locate the beginning of the bibliography for a separate body-length report.
        for i, page in enumerate(text.split("\f"), start=1):
            if re.search(r"^\s*References\s*$", page, re.M):
                print(f"main: references begin on page {i}")
                break
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generated", type=Path, default=PAPER / "pending",
                    help="Output of generate_results.py; defaults to the placeholder skeleton")
    ap.add_argument("--out", type=Path, default=PAPER / "build")
    ap.add_argument("--identified", action="store_true", help="Show the author instead of anonymous review mode")
    ap.add_argument("--final", action="store_true", help="Require a completed manuscript with real results")
    a = ap.parse_args()
    generated, out = a.generated.resolve(), a.out.resolve()
    try:
        for tool in ("pdflatex", "bibtex", "pdfinfo", "pdftotext"):
            if not shutil.which(tool):
                raise RuntimeError(f"Required tool not found: {tool}")
        errors = check(generated, a.final)
        if errors:
            raise RuntimeError("\n".join(errors))
        trace = generated / "trace.json"
        if trace.exists():
            verify(generated)
            if json.loads(trace.read_text())["mock"]:
                root = PAPER.parent
                if out == root or root in out.parents:
                    raise RuntimeError("Mock builds must be written outside the repository (--out)")
        elif generated != (PAPER / "pending").resolve():
            raise RuntimeError(f"{generated} is neither pending/ nor a generated-results directory")
        out.mkdir(parents=True, exist_ok=True)
        for doc in ("main", "appendix"):
            errors.extend(compile_doc(doc, out, generated, a.identified))
        if errors:
            raise RuntimeError("\n".join(dict.fromkeys(errors)))
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print("Build passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
