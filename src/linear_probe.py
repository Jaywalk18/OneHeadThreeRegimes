"""Train a linear classifier on frozen encoder features and record final validation top-1."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

if __package__:
    from .simclr_cifar import build_backbone
else:
    from simclr_cifar import build_backbone


def eval_transform(dataset: str = "cifar10") -> transforms.Compose:
    if dataset in ("imagenet100", "imagenet1k"):
        return transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)),
        ]
    )


def load_encoder(ckpt_path: str, dataset: str, device: torch.device):
    """Restore the encoder architecture from checkpoint metadata and freeze its parameters."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    backbone = state.get("args", {}).get("backbone", "resnet18")
    enc, feat_dim = build_backbone(backbone, dataset)
    enc.load_state_dict(state["encoder"])
    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc.to(device), feat_dim


def probe_datasets(dataset, data_root, tfm):
    if dataset == "cifar10":
        n_cls = 10
        train_set = datasets.CIFAR10(data_root, train=True, download=True, transform=tfm)
        test_set = datasets.CIFAR10(data_root, train=False, download=True, transform=tfm)
    elif dataset == "cifar100":
        n_cls = 100
        train_set = datasets.CIFAR100(data_root, train=True, download=True, transform=tfm)
        test_set = datasets.CIFAR100(data_root, train=False, download=True, transform=tfm)
    elif dataset in ("imagenet100", "imagenet1k"):
        n_cls = 1000 if dataset == "imagenet1k" else 100
        train_dir = Path(data_root) / "train"
        val_dir = Path(data_root) / "val"
        train_set = datasets.ImageFolder(str(train_dir), transform=tfm)
        test_set = datasets.ImageFolder(str(val_dir if val_dir.exists() else Path(data_root) / "test"), transform=tfm)
        if train_set.class_to_idx != test_set.class_to_idx:
            raise ValueError("Training and validation class-to-index mappings differ")
    else:
        raise ValueError(dataset)
    return train_set, test_set, n_cls


def probe(args: argparse.Namespace) -> None:
    if args.epochs < 1:
        raise ValueError("Probe epochs must be positive")
    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = torch.device(args.device)
    encoder, feat_dim = load_encoder(args.ckpt, args.dataset, device)
    tfm = eval_transform(args.dataset)

    train_set, test_set, n_cls = probe_datasets(args.dataset, args.data_root, tfm)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    head = nn.Linear(feat_dim, n_cls).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()

    t0 = time.time()
    output = Path(args.out_dir) if args.out_dir else Path(args.ckpt).parent
    output.mkdir(parents=True, exist_ok=True)
    curve_path = output / "probe_curve.jsonl"
    curve_f = curve_path.open("x")
    best_acc = 0.0
    train_loss_ep = 0.0
    for ep in range(args.epochs):
        head.train()
        running_loss = 0.0
        n_batches = 0
        nonfinite_train_batches = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.no_grad():
                feat = encoder(x)
            logits = head(feat)
            loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            value = loss.item()
            running_loss += value
            nonfinite_train_batches += int(not math.isfinite(value))
            n_batches += 1
        sched.step()
        train_loss_ep = running_loss / n_batches if not nonfinite_train_batches else None

        head.eval()
        correct = total = nonfinite_val_rows = 0
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                logits = head(encoder(x))
                nonfinite_val_rows += (~torch.isfinite(logits).all(dim=1)).sum().item()
                correct += (logits.argmax(1) == y).sum().item()
                total += y.size(0)
        acc = correct / total
        best_acc = max(best_acc, acc)
        curve_f.write(json.dumps({
            "epoch": ep, "test_acc": round(acc, 6),
            "train_loss": round(train_loss_ep, 6) if train_loss_ep is not None else None,
            "nonfinite_train_batches": nonfinite_train_batches,
            "nonfinite_validation_rows": nonfinite_val_rows,
            "lr": opt.param_groups[0]["lr"],
            "elapsed_s": round(time.time() - t0, 1),
        }) + "\n")
        curve_f.flush()
        print(f"[probe ep {ep:03d}] test_acc={acc:.4f} best={best_acc:.4f} elapsed={time.time() - t0:.1f}s")

    curve_f.close()
    out = output / "probe_result.json"
    out.write_text(json.dumps({
        "test_acc": round(acc, 6),
        "test_acc_best": round(best_acc, 6),
        "epochs": args.epochs,
        "probe_seed": args.seed,
        "final_nonfinite_train_batches": nonfinite_train_batches,
        "final_nonfinite_validation_rows": nonfinite_val_rows,
        "ckpt": str(args.ckpt),
        "curve_path": str(curve_path),
    }, indent=2))
    print(f"[done] {out}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out-dir", help="Fresh probe output directory. Defaults to the checkpoint directory.")
    p.add_argument("--seed", type=int, help="Optional seed for the linear classifier and minibatch order.")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "imagenet100", "imagenet1k"], default="imagenet100")
    p.add_argument("--data-root", default="data")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    probe(parse_args())
