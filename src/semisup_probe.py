"""Fit a frozen-feature linear classifier on a stratified subset of training labels."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
if __package__:
    from .linear_probe import eval_transform, load_encoder, probe_datasets
else:
    from linear_probe import eval_transform, load_encoder, probe_datasets


def subsample_per_class(train_set, fraction: float, seed: int) -> Subset:
    """Shuffle each class with the subset seed and keep max(1, round(fraction * class size)) labels."""
    rng = random.Random(seed)
    by_label: dict[int, list[int]] = {}
    targets = getattr(train_set, "targets", None)
    if targets is None:
        targets = [train_set[i][1] for i in range(len(train_set))]
    for idx, lbl in enumerate(targets):
        by_label.setdefault(int(lbl), []).append(idx)
    kept: list[int] = []
    for lbl, idxs in by_label.items():
        idxs = list(idxs)
        rng.shuffle(idxs)
        n_keep = max(1, int(round(len(idxs) * fraction)))
        kept.extend(idxs[:n_keep])
    kept.sort()
    return Subset(train_set, kept)


@torch.no_grad()
def cache_features(encoder: nn.Module, dataset, device: torch.device,
                   batch_size: int, num_workers: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Run encoder once over the dataset, return (features [N, D], labels [N]) on CPU."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    feats, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        feats.append(encoder(x).detach().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def probe(args: argparse.Namespace) -> None:
    if args.epochs < 1:
        raise ValueError("Probe epochs must be positive")
    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = torch.device(args.device)
    encoder, _ = load_encoder(args.ckpt, args.dataset, device)
    tfm = eval_transform(args.dataset)

    full_train, test_set, n_cls = probe_datasets(args.dataset, args.data_root, tfm)

    if not 0 < args.label_fraction <= 1:
        raise ValueError("Label fraction must be in (0, 1]")
    train_subset = subsample_per_class(full_train, args.label_fraction, seed=args.subset_seed)
    print(f"[subset] kept {len(train_subset)} / {len(full_train)} "
          f"({100.0 * len(train_subset) / len(full_train):.2f}%) "
          f"@ fraction={args.label_fraction} seed={args.subset_seed}")

    t_cache = time.time()
    tr_feats, tr_labels = cache_features(encoder, train_subset, device,
                                         args.batch_size, args.num_workers)
    val_feats, val_labels = cache_features(encoder, test_set, device,
                                           args.batch_size, args.num_workers)
    tr_feats, tr_labels = tr_feats.to(device), tr_labels.to(device)
    val_feats, val_labels = val_feats.to(device), val_labels.to(device)
    print(f"[cache] train={tuple(tr_feats.shape)} val={tuple(val_feats.shape)} "
          f"in {time.time() - t_cache:.1f}s")

    head = nn.Linear(tr_feats.shape[1], n_cls).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()

    best_acc = 0.0
    t0 = time.time()
    n_train = tr_feats.shape[0]
    bs = args.batch_size
    tag = f"f{int(round(args.label_fraction * 1000)):04d}"
    output = Path(args.out_dir) if args.out_dir else Path(args.ckpt).parent
    output.mkdir(parents=True, exist_ok=True)
    curve_path = output / f"probe_subset_{tag}_curve.jsonl"
    curve_f = curve_path.open("x")
    for ep in range(args.epochs):
        head.train()
        perm = torch.randperm(n_train, device=device)
        running_loss = 0.0
        n_batches = 0
        nonfinite_train_batches = 0
        for i in range(0, n_train, bs):
            idx = perm[i:i + bs]
            logits = head(tr_feats[idx])
            loss = crit(logits, tr_labels[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            value = loss.item()
            running_loss += value
            nonfinite_train_batches += int(not math.isfinite(value))
            n_batches += 1
        sched.step()

        head.eval()
        with torch.no_grad():
            logits = head(val_feats)
            nonfinite_val_rows = (~torch.isfinite(logits).all(dim=1)).sum().item()
            preds = logits.argmax(1)
            acc = (preds == val_labels).float().mean().item()
        best_acc = max(best_acc, acc)
        curve_f.write(json.dumps({
            "epoch": ep, "test_acc": round(acc, 6),
            "train_loss": round(running_loss / n_batches, 6) if not nonfinite_train_batches else None,
            "nonfinite_train_batches": nonfinite_train_batches,
            "nonfinite_validation_rows": nonfinite_val_rows,
            "lr": opt.param_groups[0]["lr"],
            "elapsed_s": round(time.time() - t0, 2),
        }) + "\n")
        curve_f.flush()
        if ep % 10 == 0 or ep == args.epochs - 1:
            print(f"[semisup ep {ep:03d}] test_acc={acc:.4f} best={best_acc:.4f} "
                  f"elapsed={time.time() - t0:.1f}s")
    curve_f.close()

    out = output / f"probe_subset_{tag}.json"
    payload = {
        "test_acc_final": round(acc, 6),
        "test_acc_best": round(best_acc, 6),
        "epochs": args.epochs,
        "label_fraction": args.label_fraction,
        "subset_seed": args.subset_seed,
        "probe_seed": args.seed,
        "final_nonfinite_train_batches": nonfinite_train_batches,
        "final_nonfinite_validation_rows": nonfinite_val_rows,
        "n_train_kept": len(train_subset),
        "n_train_total": len(full_train),
        "ckpt": str(args.ckpt),
        "curve_path": str(curve_path),
    }
    out.write_text(json.dumps(payload, indent=2))
    print(f"[done] {out}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out-dir", help="Fresh probe output directory. Defaults to the checkpoint directory.")
    p.add_argument("--seed", type=int, help="Optional seed for the linear classifier and minibatch order.")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "imagenet100", "imagenet1k"], default="imagenet100")
    p.add_argument("--data-root", default="data")
    p.add_argument("--label-fraction", type=float, required=True,
                   help="Fraction of training labels kept per class.")
    p.add_argument("--subset-seed", type=int, default=0,
                   help="Seed for subset sampling.")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    probe(parse_args())
