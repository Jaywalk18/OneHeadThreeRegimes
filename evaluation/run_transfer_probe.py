"""Evaluate frozen ImageNet-100 encoders on Food-101, Oxford Pets, Flowers-102, DTD and SUN397."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224


def _make_in100_encoder() -> nn.Module:
    """ResNet-18 for 224-pixel inputs without the classifier."""
    m = resnet18(weights=None)
    m.fc = nn.Identity()
    return m


def load_encoder(path: Path, device: torch.device) -> nn.Module:
    """Load a frozen ImageNet-100 encoder from a trainer checkpoint or a state dict."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state: dict
    if isinstance(payload, dict):
        if "encoder" in payload and isinstance(payload["encoder"], dict):
            state = payload["encoder"]
        elif "encoder_state_dict" in payload:
            state = payload["encoder_state_dict"]
        else:
            state = payload
    else:
        raise RuntimeError(f"unrecognized checkpoint payload type: {type(payload)!r}")

    encoder = _make_in100_encoder().to(device)
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    leftover_missing = [k for k in missing if not k.startswith("fc.")]
    leftover_unexpected = [k for k in unexpected if not k.startswith("fc.")]
    if leftover_missing or leftover_unexpected:
        raise ValueError(f"[load_encoder] non-fc key mismatch missing={leftover_missing[:3]} "
              f"unexpected={leftover_unexpected[:3]}")
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


def eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class FileListDataset(Dataset):
    """Dataset over (path, label) pairs read from each benchmark's split files."""

    def __init__(self, samples: list[tuple[str, int]], transform: Callable):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, label = self.samples[i]
        with Image.open(path) as img:
            img = img.convert("RGB")
            return self.transform(img), label


def build_food101(data_root: Path) -> tuple[list, list, int]:
    """food-101 root layout: <root>/images/<class>/<id>.jpg and
    <root>/meta/{train,test,classes}.txt."""
    root = Path(data_root).expanduser()
    meta = root / "meta"
    images = root / "images"
    if not meta.is_dir() or not images.is_dir():
        raise FileNotFoundError(f"food-101 expects {root}/{{meta,images}}; got {root}")
    classes = [c.strip() for c in (meta / "classes.txt").read_text(
        encoding="utf-8").splitlines() if c.strip()]
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    def _load(split: str) -> list[tuple[str, int]]:
        out = []
        for line in (meta / f"{split}.txt").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            cls, stem = line.split("/")
            out.append((str(images / cls / f"{stem}.jpg"), cls_to_idx[cls]))
        return out

    return _load("train"), _load("test"), len(classes)


def build_pets(data_root: Path) -> tuple[list, list, int]:
    """Oxford-IIIT Pets: <root>/{images,annotations}/.
    annotations/trainval.txt + annotations/test.txt give `<stem> <cid_1based>
    <species> <breed_id>` per line. 37 classes."""
    root = Path(data_root).expanduser()
    images = root / "images"
    annos = root / "annotations"
    if not images.is_dir() or not annos.is_dir():
        raise FileNotFoundError(f"pets expects {root}/{{images,annotations}}; got {root}")

    def _load(split_file: str) -> list[tuple[str, int]]:
        out = []
        for line in (annos / split_file).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            stem, cid = parts[0], int(parts[1]) - 1
            out.append((str(images / f"{stem}.jpg"), cid))
        return out

    return _load("trainval.txt"), _load("test.txt"), 37


def build_flowers(data_root: Path) -> tuple[list, list, int]:
    """Oxford-102 Flower: <root>/jpg/image_NNNNN.jpg, plus imagelabels.mat
    and setid.mat. Standard split: trnid + valid -> train, tstid -> test.
    102 classes."""
    from scipy.io import loadmat
    root = Path(data_root).expanduser()
    jpg = root / "jpg"
    labels_mat = loadmat(str(root / "imagelabels.mat"))
    setid_mat = loadmat(str(root / "setid.mat"))
    if not jpg.is_dir():
        raise FileNotFoundError(f"flowers expects {root}/jpg/; got {root}")

    labels = labels_mat["labels"].ravel().astype(int)
    trnid = setid_mat["trnid"].ravel().astype(int)
    valid = setid_mat["valid"].ravel().astype(int)
    tstid = setid_mat["tstid"].ravel().astype(int)

    def _to_samples(ids) -> list[tuple[str, int]]:
        out = []
        for i in ids:
            path = jpg / f"image_{int(i):05d}.jpg"
            out.append((str(path), int(labels[int(i) - 1]) - 1))
        return out

    train = _to_samples(list(trnid)) + _to_samples(list(valid))
    test = _to_samples(list(tstid))
    return train, test, 102


def build_dtd(data_root: Path, partition: int = 1) -> tuple[list, list, int]:
    """DTD: <root>/dtd/{images,labels}/. Partition files
    train<p>.txt and test<p>.txt list relative paths `<class>/<img>.jpg`.
    47 classes."""
    root = Path(data_root).expanduser()
    base = root / "dtd"
    if not base.is_dir():
        base = root
    images = base / "images"
    labels = base / "labels"
    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError(f"dtd expects {base}/{{images,labels}}; got {base}")

    classes = sorted(p.name for p in images.iterdir() if p.is_dir())
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    def _load(name: str) -> list[tuple[str, int]]:
        out = []
        for line in (labels / name).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            cls = line.split("/")[0]
            out.append((str(images / line), cls_to_idx[cls]))
        return out

    return _load(f"train{partition}.txt"), _load(f"test{partition}.txt"), len(classes)


def build_sun397(data_root: Path) -> tuple[list, list, int]:
    """SUN397: <root>/SUN397/{a..z}/<class>/<img>.jpg, 397 classes.

    Builds a deterministic per-class half/half train/test split.
    """
    import random as _random
    root = Path(data_root).expanduser()
    base = root / "SUN397"
    cn_path = base / "ClassName.txt"
    if not cn_path.is_file():
        raise FileNotFoundError(f"sun397 expects {base}/ClassName.txt; got {root}")
    class_paths = [ln.strip().lstrip("/") for ln in cn_path.read_text().splitlines() if ln.strip()]
    if len(class_paths) != 397:
        raise ValueError(f"Expected 397 SUN classes, got {len(class_paths)}")
    train, test = [], []
    rng = _random.Random(42)
    for ci, cp in enumerate(class_paths):
        cls_dir = base / cp
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing SUN397 class: {cls_dir}")
        imgs = sorted(p.name for p in cls_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if len(imgs) < 2:
            raise ValueError(f"Both SUN397 splits need an image for {cp}")
        rng.shuffle(imgs)
        half = len(imgs) // 2
        for j, name in enumerate(imgs):
            entry = (str(cls_dir / name), ci)
            (train if j < half else test).append(entry)
    return train, test, 397


DATASET_BUILDERS: dict[str, Callable[[Path], tuple[list, list, int]]] = {
    "sun397": build_sun397,
    "food101": build_food101,
    "pets": build_pets,
    "flowers": build_flowers,
    "dtd": build_dtd,
}


@torch.no_grad()
def extract_features(encoder: nn.Module, loader: DataLoader,
                     device: torch.device) -> tuple[Tensor, Tensor]:
    feats, labels = [], []
    for images, target in loader:
        images = images.to(device, non_blocking=True)
        feats.append(encoder(images).cpu())
        labels.append(target.cpu() if isinstance(target, Tensor) else torch.as_tensor(target))
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


def linear_probe_on_features(
    train_feat: Tensor, train_labels: Tensor,
    test_feat: Tensor, test_labels: Tensor,
    n_classes: int, epochs: int, batch_size: int, lr: float,
    device: torch.device, weight_decay: float = 1e-4,
) -> float:
    """AdamW linear classifier on already-extracted features. Returns final
    test top-1. Features are passed to GPU here; classifier lives on GPU."""
    train_feat = train_feat.to(device)
    train_labels = train_labels.to(device)
    test_feat_d = test_feat.to(device)
    test_labels_d = test_labels.to(device)

    clf = nn.Linear(train_feat.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=weight_decay)
    n = train_feat.shape[0]

    for epoch in range(1, epochs + 1):
        clf.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            logits = clf(train_feat[idx])
            loss = F.cross_entropy(logits, train_labels[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            clf.eval()
            with torch.no_grad():
                pred = clf(test_feat_d).argmax(dim=1)
                acc = (pred == test_labels_d).float().mean().item()
            print(f"[linear] epoch={epoch} top1={acc:.4f}")
    clf.eval()
    with torch.no_grad():
        pred = clf(test_feat_d).argmax(dim=1)
        return (pred == test_labels_d).float().mean().item()


def knn_top1_on_features(
    train_feat: Tensor, train_labels: Tensor,
    test_feat: Tensor, test_labels: Tensor,
    k: int, chunk: int, device: torch.device,
) -> float:
    """Cosine k-NN, top-1 by mode of nearest k votes."""
    train_feat = F.normalize(train_feat, dim=1).to(device)
    test_feat = F.normalize(test_feat, dim=1).to(device)
    train_labels = train_labels.to(device)
    test_labels = test_labels.to(device)
    correct = 0
    total = 0
    k = min(k, train_feat.shape[0])
    for start in range(0, test_feat.shape[0], chunk):
        feat = test_feat[start:start + chunk]
        sim = feat @ train_feat.T
        idx = sim.topk(k=k, dim=1).indices
        votes = train_labels[idx]
        pred = torch.mode(votes, dim=1).values
        target = test_labels[start:start + chunk]
        correct += (pred == target).sum().item()
        total += target.numel()
    return correct / max(1, total)


@dataclass
class TransferSummary:
    checkpoint: str
    tag: str
    dataset: str
    n_train: int
    n_test: int
    n_classes: int
    linear_top1: float
    knn_top1: float
    epochs: int
    batch_size: int
    lr: float
    knn_k: int
    probe_seed: int | None
    seconds: float
    device: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--seed", type=int, help="Optional seed for the transfer classifier and minibatch order.")
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--dataset", choices=list(DATASET_BUILDERS.keys()), required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--knn-k", type=int, default=200)
    p.add_argument("--knn-chunk", type=int, default=512)
    p.add_argument("--feature-batch-size", type=int, default=256,
                   help="Batch size for feature extraction.")
    p.add_argument("--dtd-partition", type=int, default=1,
                   help="DTD partition index.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.epochs, args.batch_size, args.feature_batch_size, args.knn_k, args.knn_chunk) < 1:
        raise ValueError("Epochs, batch sizes, k and chunk size must be positive")

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = torch.device(args.device)
    t0 = time.perf_counter()
    print(f"[transfer] device={device} dataset={args.dataset} ckpt={args.checkpoint}")

    builder = DATASET_BUILDERS[args.dataset]
    if args.dataset == "dtd":
        train_samples, test_samples, n_classes = build_dtd(args.data_root,
                                                           partition=args.dtd_partition)
    else:
        train_samples, test_samples, n_classes = builder(args.data_root)
    if not train_samples or not test_samples:
        raise ValueError("Each transfer split must contain samples")
    print(f"[transfer] train={len(train_samples)} test={len(test_samples)} "
          f"classes={n_classes}")

    encoder = load_encoder(args.checkpoint, device)

    train_ds = FileListDataset(train_samples, eval_transform())
    test_ds = FileListDataset(test_samples, eval_transform())
    train_loader = DataLoader(train_ds, batch_size=args.feature_batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.feature_batch_size,
                             shuffle=False, num_workers=args.num_workers,
                             pin_memory=True)
    print(f"[transfer] extracting train features ({len(train_ds)} imgs)...")
    train_feat, train_labels = extract_features(encoder, train_loader, device)
    print(f"[transfer] extracting test features ({len(test_ds)} imgs)...")
    test_feat, test_labels = extract_features(encoder, test_loader, device)
    print(f"[transfer] train_feat={tuple(train_feat.shape)} "
          f"test_feat={tuple(test_feat.shape)}")

    print(f"[transfer] running linear probe ({args.epochs} epochs, "
          f"bs={args.batch_size}, lr={args.lr})...")
    linear_top1 = linear_probe_on_features(
        train_feat, train_labels, test_feat, test_labels,
        n_classes=n_classes, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, device=device,
    )

    print(f"[transfer] running k-NN probe (k={args.knn_k})...")
    knn_top1 = knn_top1_on_features(
        train_feat, train_labels, test_feat, test_labels,
        k=args.knn_k, chunk=args.knn_chunk, device=device,
    )

    summary = TransferSummary(
        checkpoint=str(args.checkpoint),
        tag=args.tag,
        dataset=args.dataset,
        n_train=len(train_samples),
        n_test=len(test_samples),
        n_classes=n_classes,
        linear_top1=round(linear_top1, 6),
        knn_top1=round(knn_top1, 6),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        knn_k=args.knn_k,
        probe_seed=args.seed,
        seconds=round(time.perf_counter() - t0, 2),
        device=str(device),
    )
    print("\n[transfer] summary:")
    for key, val in asdict(summary).items():
        print(f"  {key}: {val}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    print(f"\n[transfer] wrote {args.out}")


if __name__ == "__main__":
    main()
