"""Evaluate cosine k-nearest-neighbor accuracy on the ImageNet-C subset using a clean training gallery."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from PIL import Image

if __package__:
    from .run_transfer_probe import eval_transform, extract_features, load_encoder
else:
    from run_transfer_probe import eval_transform, extract_features, load_encoder

HERE = Path(__file__).resolve().parent


class WnidImageFolder(Dataset):
    """ImageNet-C images from the ImageNet-100 WordNet-ID directories.

    `class_dirs` lists (directory, label index) pairs.
    """

    def __init__(self, class_dirs: list[tuple[Path, int]], transform):
        self.transform = transform
        self.samples: list[tuple[str, int]] = []
        for cls_dir, idx in class_dirs:
            for img in sorted(cls_dir.iterdir()):
                if img.suffix.lower() in (".jpeg", ".jpg", ".png", ".bmp"):
                    self.samples.append((str(img), idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, label = self.samples[i]
        with Image.open(path) as img:
            img = img.convert("RGB")
            return self.transform(img), label


def knn_top1(test_feat: torch.Tensor, test_labels: torch.Tensor,
             gallery_feat: torch.Tensor, gallery_labels: torch.Tensor,
             k: int, chunk: int) -> float:
    correct = 0
    total = 0
    for start in range(0, test_feat.shape[0], chunk):
        feat = test_feat[start:start + chunk]
        sim = feat @ gallery_feat.T
        idx = sim.topk(k=min(k, gallery_feat.shape[0]), dim=1).indices
        votes = gallery_labels[idx]
        pred = torch.mode(votes, dim=1).values
        target = test_labels[start:start + chunk]
        correct += (pred == target).sum().item()
        total += target.numel()
    return correct / max(1, total)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tag", type=str, required=True,
                   help="Run label stored in the output JSON.")
    p.add_argument("--in100-root", type=Path,
                   required=True)
    p.add_argument("--imagenet-c-root", type=Path,
                   required=True)
    p.add_argument("--class-map", type=Path,
                   default=HERE / "in100_classes.json")
    p.add_argument("--types", nargs="+",
                   default=["brightness", "contrast", "gaussian_noise",
                            "defocus_blur", "jpeg_compression"])
    p.add_argument("--severities", nargs="+", type=int, default=[1, 3, 5])
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--knn-k", type=int, default=200)
    p.add_argument("--knn-chunk", type=int, default=256)
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.batch_size, args.knn_k, args.knn_chunk) < 1:
        raise ValueError("Batch size, k and chunk size must be positive")

    device = torch.device(args.device)
    print(f"[ic-eval] device={device}")

    if not args.class_map.is_file():
        raise SystemExit(f"[ic-eval] missing class map {args.class_map}; "
                         f"run evaluation/imagenet100_class_map.py first.")
    cmap = json.loads(args.class_map.read_text(encoding="utf-8"))
    by_english: dict[str, str] = cmap["by_english"]

    train_dir = args.in100_root / "train"
    if not train_dir.is_dir():
        raise SystemExit(f"[ic-eval] missing IN100 train dir {train_dir}")
    tf = eval_transform()
    gallery_ds = datasets.ImageFolder(str(train_dir), transform=tf)
    gallery_index: dict[str, int] = gallery_ds.class_to_idx
    print(f"[ic-eval] gallery classes: {len(gallery_index)}")

    if set(gallery_index) == set(by_english.values()):
        wnid_to_idx = dict(gallery_index)
    elif set(gallery_index) == set(by_english):
        wnid_to_idx = {wnid: gallery_index[label] for label, wnid in by_english.items()}
    else:
        raise ValueError("Gallery classes differ from the supplied ImageNet-100 mapping")
    if len(wnid_to_idx) != 100:
        raise ValueError("Expected 100 unique WNIDs")

    t0 = time.perf_counter()
    encoder = load_encoder(args.checkpoint, device)

    gallery_loader = DataLoader(
        gallery_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )
    print(f"[ic-eval] extracting gallery features ({len(gallery_ds)} imgs)...")
    g_feat, g_labels = extract_features(encoder, gallery_loader, device)
    g_feat = F.normalize(g_feat, dim=1).to(device)
    g_labels = g_labels.to(device)
    print(f"[ic-eval] gallery features ready: shape={tuple(g_feat.shape)}")

    results = {}

    for ctype in args.types:
        ctype_dir = args.imagenet_c_root / ctype
        if not ctype_dir.is_dir():
            raise FileNotFoundError(f"Missing corruption: {ctype_dir}")
        results.setdefault(ctype, {})
        for sev in args.severities:
            sev_dir = ctype_dir / str(sev)
            if not sev_dir.is_dir():
                raise FileNotFoundError(f"Missing severity: {sev_dir}")
            class_dirs: list[tuple[Path, int]] = []
            for wnid, idx in wnid_to_idx.items():
                cand = sev_dir / wnid
                if cand.is_dir():
                    class_dirs.append((cand, idx))
                else:
                    raise FileNotFoundError(f"Missing corruption class: {cand}")
            ds = WnidImageFolder(class_dirs, tf)
            if set(label for _, label in ds.samples) != set(wnid_to_idx.values()):
                raise ValueError(f"One or more classes have no images under {sev_dir}")
            loader = DataLoader(
                ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.workers, pin_memory=True,
            )
            t_feat, t_labels = extract_features(encoder, loader, device)
            t_feat = F.normalize(t_feat, dim=1).to(device)
            t_labels = t_labels.to(device)
            top1 = knn_top1(t_feat, t_labels, g_feat, g_labels,
                            k=args.knn_k, chunk=args.knn_chunk)
            results[ctype][str(sev)] = round(top1, 6)
            print(f"[ic-eval] {ctype} sev={sev} top1={top1:.4f} (n={len(ds)}, "
                  f"wnids={len(class_dirs)})")

    out_json = {
        "checkpoint": str(args.checkpoint),
        "tag": args.tag,
        "imagenet_c_real": results,
        "wnids_used": len(wnid_to_idx),
        "k": args.knn_k,
        "knn_chunk": args.knn_chunk,
        "seconds": round(time.perf_counter() - t0, 2),
        "device": str(device),
        "in100_root": str(args.in100_root),
        "imagenet_c_root": str(args.imagenet_c_root),
        "types": args.types,
        "severities": args.severities,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\n[ic-eval] wrote {args.out}  ({out_json['seconds']:.1f}s)")


if __name__ == "__main__":
    main()
