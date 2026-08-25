#!/usr/bin/env python
"""Generate split and label counts without copying syntax strings."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def summarize(data_dir: Path) -> dict:
    result = {"splits": {}, "total": 0, "label_counts": Counter()}
    for split in ("train", "val", "test"):
        with (data_dir / f"{split}.json").open(encoding="utf-8") as handle:
            rows = json.load(handle)
        counts = Counter(row["label"] for row in rows)
        result["splits"][split] = {
            "total": len(rows),
            "label_counts": dict(sorted(counts.items())),
        }
        result["total"] += len(rows)
        result["label_counts"].update(counts)
    result["label_counts"] = dict(sorted(result["label_counts"].items()))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--word-full", type=Path, required=True)
    parser.add_argument("--word-balanced", type=Path, required=True)
    parser.add_argument("--syntax-full", type=Path, required=True)
    parser.add_argument("--syntax-balanced", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = {
        "word_full": summarize(args.word_full),
        "word_balanced": summarize(args.word_balanced),
        "syntax_full": {**summarize(args.syntax_full), "contains_text": False},
        "syntax_balanced": {
            **summarize(args.syntax_balanced),
            "contains_text": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
