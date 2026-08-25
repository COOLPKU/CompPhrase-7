#!/usr/bin/env python
"""Downsample each label within each split.

Use ``--paper-word-splits`` to reproduce the exact word-side balanced files
released with this artifact. The historical data-preparation notebook used one
seeded RNG and processed the three syntax splits before the three word splits.
Only the syntax split lengths are needed to advance that RNG state.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


PAPER_SYNTAX_SPLIT_SIZES = (154_616, 19_327, 19_327)


def balance(
    input_dir: Path,
    output_dir: Path,
    seed: int,
    prior_shuffle_sizes: tuple[int, ...] = (),
) -> None:
    rng = random.Random(seed)
    for size in prior_shuffle_sizes:
        # random.shuffle consumes RNG state based on list length, not values.
        placeholders = list(range(size))
        rng.shuffle(placeholders)

    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        with (input_dir / f"{split}.json").open(encoding="utf-8") as handle:
            rows = json.load(handle)
        minimum = min(Counter(row["label"] for row in rows).values())
        rng.shuffle(rows)
        seen = defaultdict(int)
        selected = []
        for row in rows:
            label = row["label"]
            if seen[label] < minimum:
                selected.append(row)
                seen[label] += 1
        with (output_dir / f"{split}.json").open(
            "w", encoding="utf-8", newline="\n"
        ) as handle:
            json.dump(selected, handle, ensure_ascii=False, indent=4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--paper-word-splits",
        action="store_true",
        help="Reproduce the exact released word-side balanced splits.",
    )
    args = parser.parse_args()
    prior_sizes = PAPER_SYNTAX_SPLIT_SIZES if args.paper_word_splits else ()
    balance(args.input_dir, args.output_dir, args.seed, prior_sizes)


if __name__ == "__main__":
    main()
