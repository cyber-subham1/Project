#!/usr/bin/env python3
"""Tiny demo for the enhanced emotion VQA state and answerer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enhanced_vqa import EmotionQuestionAnswerer
from enhanced_vqa.dataset_tools import state_from_label


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="happily_surprised", help="Compound label for a label-only demo state.")
    parser.add_argument("--question", default="Is anyone happy?")
    args = parser.parse_args()

    state = state_from_label(args.label)
    result = EmotionQuestionAnswerer().answer(args.question, state)
    print(json.dumps({"state": state.to_dict(), "context": state.to_context(), "answer": result.__dict__}, indent=2))


if __name__ == "__main__":
    main()
