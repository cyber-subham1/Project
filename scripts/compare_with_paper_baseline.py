#!/usr/bin/env python3
"""Compare an evaluation JSON against the Goel et al. 2024 74% VQA baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", required=True)
    parser.add_argument("--metric", default="accuracy")
    parser.add_argument("--baseline", type=float, default=0.74)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    payload = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    value = float(payload[args.metric])
    report = {
        "metric": args.metric,
        "model_value": value,
        "paper_baseline": args.baseline,
        "absolute_delta": value - args.baseline,
        "relative_delta_percent": ((value / args.baseline) - 1.0) * 100.0 if args.baseline else None,
        "is_above_baseline": value > args.baseline,
    }
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
