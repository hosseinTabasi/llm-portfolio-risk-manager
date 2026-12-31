"""Check that every raw output follows the pre-registered non-thinking format.

Usage: python -m src.scoring.reasoning_check results/raw/calls.jsonl
Each JSONL row must contain the raw generated text in "text" or "raw_output".
Tool-call responses are accepted when they are a single JSON object (optionally fenced).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

THINK_TAG = re.compile(r"<\s*/?\s*(?:think|thinking|analysis|reasoning)\b[^>]*>|\[/?THINK\]", re.I)
REASONING_START = re.compile(
    r"^\s*(?:okay[,!.]?\s+)?(?:let me (?:think|reason)|thinking process|chain[- ]of[- ]thought|"
    r"step[- ]by[- ]step reasoning|my reasoning|first,\s+i)\b", re.I)
REASONING_KEYS = {"thinking", "reasoning", "reasoning_content", "chain_of_thought", "thoughts"}


def check_output(record: str | dict) -> dict:
    """Return a flag record. The concise required JSON 'rationale' field is allowed."""
    if isinstance(record, dict):
        text = record.get("text", record.get("raw_output"))
        separate = record.get("reasoning_content") or record.get("reasoning")
    else:
        text, separate = record, None
    reasons = []
    if separate:
        reasons.append("separate_reasoning_field")
    if not isinstance(text, str):
        reasons.append("missing_output_text")
        return {"ok": False, "reasons": reasons}

    stripped = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.I | re.S)
    body = fence.group(1).strip() if fence else stripped
    if THINK_TAG.search(text):
        reasons.append("reasoning_tag")
    if REASONING_START.search(body):
        reasons.append("free_text_reasoning")
    try:
        obj = json.loads(body)
    except (json.JSONDecodeError, TypeError):
        reasons.append("not_a_single_json_object")
    else:
        if not isinstance(obj, dict):
            reasons.append("not_a_single_json_object")
        elif REASONING_KEYS.intersection(k.lower() for k in obj):
            reasons.append("reasoning_json_field")
    return {"ok": not reasons, "reasons": list(dict.fromkeys(reasons))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    args = ap.parse_args(argv)
    total = flagged = 0
    counts = {}
    with args.path.open() as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            total += 1
            result = check_output(json.loads(line))
            if not result["ok"]:
                flagged += 1
                for reason in result["reasons"]:
                    counts[reason] = counts.get(reason, 0) + 1
    print(json.dumps({"total": total, "flagged": flagged,
                      "flagged_share": round(flagged / total, 4) if total else None,
                      "reasons": counts}))
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
