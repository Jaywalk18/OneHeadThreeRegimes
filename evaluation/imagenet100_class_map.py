"""Build the ImageNet-100 class-name to WordNet-ID mapping used by the ImageNet-C evaluation.

Usage:
    python evaluation/imagenet100_class_map.py --in100-train data/in100/train --out evaluation/in100_classes.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

WNID_RE = re.compile(r"^(n\d{6,8})_")


def build_mapping(in100_train: Path) -> dict:
    if not in100_train.is_dir():
        raise FileNotFoundError(f"IN100 train root not found: {in100_train}")

    by_english: dict[str, str] = {}
    skipped: list[str] = []
    for cls_dir in sorted(in100_train.iterdir()):
        if not cls_dir.is_dir():
            continue
        english = cls_dir.name
        wnid: str | None = None
        for fp in cls_dir.iterdir():
            if not fp.is_file():
                continue
            m = WNID_RE.match(fp.name)
            if m:
                wnid = m.group(1)
                break
        if wnid is None and re.fullmatch(r"n\d{8}", english):
            wnid = english
        if wnid is None:
            skipped.append(english)
            continue
        by_english[english] = wnid

    by_wnid = {v: k for k, v in by_english.items()}

    if skipped:
        raise ValueError(f"[in100-map] {len(skipped)} class dirs had no wnid-prefixed file: {skipped}")
    if len(by_english) != 100 or len(by_wnid) != 100:
        raise ValueError(f"[in100-map] expected 100 IN100 classes, got {len(by_english)}")

    return {
        "by_english": by_english,
        "by_wnid": by_wnid,
        "wnids_sorted": sorted(by_wnid.keys()),
        "english_sorted": sorted(by_english.keys()),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in100-train", type=Path,
                   required=True)
    p.add_argument("--out", type=Path,
                   default=Path(__file__).resolve().parent / "in100_classes.json")
    p.add_argument("--rescan", action="store_true",
                   help="Force rescan even if --out already exists.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    mapping = build_mapping(args.in100_train)
    if args.out.is_file() and not args.rescan:
        cached = json.loads(args.out.read_text(encoding="utf-8"))
        if cached != mapping:
            raise ValueError(f"{args.out} differs from the training folders. Choose a new --out or pass --rescan")
        print(f"[in100-map] verified the class mapping in {args.out}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[in100-map] wrote {args.out}")
    print(f"[in100-map] n_classes={len(mapping['by_english'])}")
    sample = list(mapping["by_english"].items())[:5]
    print("[in100-map] sample (English -> wnid):")
    for k, v in sample:
        print(f"  {k:>20s} -> {v}")


if __name__ == "__main__":
    main()
