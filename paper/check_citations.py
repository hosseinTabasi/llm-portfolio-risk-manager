#!/usr/bin/env python3
"""Check citation keys against references.bib and references_verified.csv; check result macros."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_references import PAPER, build, read_rows

CITE = re.compile(
    r"\\(?:[A-Za-z]*[Cc]ite[A-Za-z]*|nocite)\*?"
    r"(?:\s*\[[^\]]*\]){0,2}\s*\{([^{}]*)\}"
)
INPUT = re.compile(r"\\(?:input|include|subfile)\s*\{([^{}]+)\}")


def strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        i = 0
        cut = len(line)
        while i < len(line):
            if line[i] == "\\":
                i += 2
                continue
            if line[i] == "%":
                cut = i
                break
            i += 1
        out.append(line[:cut])
    return "\n".join(out)


def collect(roots: list[str], generated: Path) -> dict[Path, str]:
    seen: dict[Path, str] = {}

    def visit(p: Path):
        p = p.resolve()
        if p in seen:
            return
        if not p.is_file():
            raise ValueError(f"Missing TeX file: {p}")
        text = strip_comments(p.read_text(encoding="utf-8"))
        seen[p] = text
        for name in INPUT.findall(text):
            if name.startswith("paper-generated/"):
                q = generated / name.removeprefix("paper-generated/")
            else:
                q = PAPER / name
            if not q.suffix:
                q = q.with_suffix(".tex")
            visit(q)

    for r in roots:
        visit(PAPER / r)
    return seen


def check(generated: Path, final: bool = False) -> list[str]:
    errors: list[str] = []
    rows = read_rows(PAPER / "references_verified.csv")
    csv_keys = [r["key"] for r in rows]
    bib_text = (PAPER / "references.bib").read_text(encoding="utf-8")
    bib_keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text)
    for source, keys in (("references.bib", bib_keys), ("references_verified.csv", csv_keys)):
        for k, n in Counter(k.lower() for k in keys).items():
            if n > 1:
                errors.append(f"Duplicate key in {source}: {k}")
    for k in sorted(set(csv_keys) - set(bib_keys)):
        errors.append(f"Key in references_verified.csv but not references.bib: {k}")
    for k in sorted(set(bib_keys) - set(csv_keys)):
        errors.append(f"Key in references.bib but not references_verified.csv: {k}")
    expected, _ = build(rows)
    if bib_text != expected:
        errors.append("references.bib differs from the bibliography generated from references_verified.csv")

    files = collect(["main.tex", "appendix.tex"], generated)
    trace_path = generated / "trace.json"
    trace = json.loads(trace_path.read_text()) if trace_path.exists() else None
    values = trace["values"] if trace else {}

    cited: set[str] = set()
    for p, text in files.items():
        try:
            loc = str(p.relative_to(PAPER))
        except ValueError:
            loc = str(p)
        for m in CITE.finditer(text):
            for k in m.group(1).split(","):
                k = k.strip()
                if not k:
                    errors.append(f"{loc}: empty citation key")
                    continue
                if k == "*":
                    errors.append(f"{loc}: citing all bibliography entries with a wildcard is not allowed")
                    continue
                cited.add(k)
                if k not in bib_keys or k not in csv_keys:
                    line = text.count("\n", 0, m.start()) + 1
                    errors.append(f"{loc}:{line}: unknown citation key {k}")
        if p.name == "results.tex" and p.parent == generated.resolve():
            continue
        for k in re.findall(r"\\Res\{([^{}]*)\}", text):
            if trace is not None and k not in values:
                errors.append(f"{loc}: unknown result key {k}")
            elif trace is None and final:
                errors.append(f"{loc}: result key used without generated results: {k}")

    if final:
        for p, text in files.items():
            body = re.sub(r"\\newcommand\{\\PendingText\}\[1\].*", "", text)
            if "\\PendingText{" in body:
                errors.append(f"{p.name}: manuscript still contains pending text")
        if trace is None:
            errors.append("Final build requires generated scoring results")
        elif trace.get("mock"):
            errors.append("Final build cannot use mock results")
    print(f"Citation check: {len(cited)} cited keys, {len(bib_keys)} bibliography entries, {len(errors)} error(s).")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generated", type=Path, default=PAPER / "pending")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    try:
        errors = check(a.generated.resolve(), a.final)
    except (ValueError, OSError) as e:
        errors = [str(e)]
    for e in errors:
        print("error: " + e, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
