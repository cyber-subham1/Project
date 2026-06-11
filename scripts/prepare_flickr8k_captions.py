#!/usr/bin/env python3
"""Convert Flickr8k token and split files into captioning JSONL."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_split(path: str | None) -> set[str]:
    if not path:
        return set()
    with open(path, encoding="utf-8") as handle:
        return {line.strip() for line in handle if line.strip()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="code/Flickr8k.token.txt")
    parser.add_argument("--train-list", default="code/Flickr_8k.trainImages.txt")
    parser.add_argument("--test-list", default="code/Flickr_8k.testImages.txt")
    parser.add_argument("--image-root", default="")
    parser.add_argument("--out", default="data/flickr8k_captions.jsonl")
    args = parser.parse_args()

    train = read_split(args.train_list)
    test = read_split(args.test_list)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(args.tokens, encoding="utf-8") as source, open(args.out, "w", encoding="utf-8") as dest:
        first = source.readline()
        source.seek(0)
        if first.lower().startswith("image,caption"):
            reader = csv.DictReader(source)
            for row in reader:
                image_name = row["image"]
                split = "train" if image_name in train else "test" if image_name in test else "unknown"
                image_path = str(Path(args.image_root) / image_name) if args.image_root else image_name
                dest.write(json.dumps({"image_path": image_path, "caption": row["caption"], "split": split}) + "\n")
                count += 1
        else:
            for line in source:
                if not line.strip():
                    continue
                image_index, caption = line.rstrip("\n").split("\t", 1)
                image_name = image_index.split("#", 1)[0]
                split = "train" if image_name in train else "test" if image_name in test else "unknown"
                image_path = str(Path(args.image_root) / image_name) if args.image_root else image_name
                dest.write(json.dumps({"image_path": image_path, "caption": caption, "split": split}) + "\n")
                count += 1
    print(f"wrote {count} Flickr8k caption rows to {args.out}")


if __name__ == "__main__":
    main()
