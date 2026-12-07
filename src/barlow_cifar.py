"""Barlow Twins with configurable projection heads and correlation and variance controls."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

if __package__:
    from .simclr_cifar import (
        TwoViewTransform, simclr_augmentation,
        build_backbone,
    )
    from .eml import build_projection_head
else:
    from simclr_cifar import (
        TwoViewTransform, simclr_augmentation,
        build_backbone,
    )
    from eml import build_projection_head


def off_diagonal(M):
    """Return off-diagonal elements of a square matrix flattened."""
    n, m = M.shape
    assert n == m
    return M.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def barlow_loss(z1, z2, bn, lambd=5e-3, var_w=0.0, use_bn=True):
    """Cross-correlation loss with optional per-view standardization and a raw-coordinate variance penalty."""
    N = z1.size(0)
    if use_bn:
        z1n = bn(z1)
        z2n = bn(z2)
    else:
        z1n = z1
        z2n = z2
    C = (z1n.T @ z2n) / N
    on_diag = (torch.diagonal(C) - 1.0).pow(2).sum()
    off_diag = off_diagonal(C).pow(2).sum()
    loss = on_diag + lambd * off_diag
    if var_w > 0.0:
        std1 = torch.sqrt(z1.var(dim=0) + 1e-4)
        std2 = torch.sqrt(z2.var(dim=0) + 1e-4)
        var_loss = torch.relu(1.0 - std1).mean() + torch.relu(1.0 - std2).mean()
        loss = loss + var_w * var_loss
    return loss, on_diag.item(), off_diag.item()


class BarlowModel(nn.Module):
    def __init__(self, head_kind: str, dataset: str,
                 hidden_dim: int = 2048, proj_dim: int = 2048, backbone: str = "resnet18",
                 power: float = 3.0) -> None:
        super().__init__()
        self.encoder, feat_dim = build_backbone(backbone, dataset)
        self.projection = build_projection_head(head_kind, in_dim=feat_dim,
                                                hidden_dim=hidden_dim, out_dim=proj_dim, power=power)
        self.bn = nn.BatchNorm1d(proj_dim, affine=False)

    def forward(self, x):
        h = self.encoder(x)
        z = self.projection(h)
        return z


def train(args):
    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[setup] device={device} head={args.head} aug={args.aug} "
          f"dataset={args.dataset} epochs={args.epochs} method=barlow "
          f"lambda={args.lambd} proj_dim={args.proj_dim}")

    image_size = 224 if args.dataset in ("imagenet100", "imagenet1k") else 32
    transform = TwoViewTransform(simclr_augmentation(
        image_size=image_size, dataset=args.dataset, aug=args.aug,
        eml_aug_strength=args.eml_aug_strength, eml_aug_p=args.eml_aug_p,
        jitter_strength=args.jitter_strength, jitter_p=args.jitter_p,
        gray_p=args.gray_p,
    ))
    if args.dataset == "cifar10":
        ds = datasets.CIFAR10(args.data_root, train=True, download=True, transform=transform)
    elif args.dataset == "cifar100":
        ds = datasets.CIFAR100(args.data_root, train=True, download=True, transform=transform)
    elif args.dataset in ("imagenet100", "imagenet1k"):
        train_dir = Path(args.data_root) / "train"
        if not train_dir.is_dir():
            raise FileNotFoundError(f"Missing training split: {train_dir}")
        ds = datasets.ImageFolder(str(train_dir), transform=transform)
    else:
        raise ValueError(args.dataset)

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True,
                        drop_last=True, persistent_workers=args.num_workers > 0)

    if args.epochs < 1 or args.batch_size < 2 or not len(loader):
        raise ValueError("Pretraining requires positive epochs and a full minibatch of at least two images per device")

    model = BarlowModel(head_kind=args.head, dataset=args.dataset,
                        hidden_dim=args.hidden_dim, proj_dim=args.proj_dim,
                        backbone=args.backbone, power=args.power).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    log_f = (out / "train.jsonl").open("x")
    nan_steps = 0
    step = 0
    t_start = time.time()
    steps_per_epoch = len(loader)
    log_interval = max(1, steps_per_epoch // 10)

    for epoch in range(args.epochs):
        model.train()
        ep_loss = 0.0; ep_n = 0; ep_start = time.time()
        ep_on = ep_off = 0.0
        for (x1, x2), _ in loader:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)
            z1 = model(x1)
            z2 = model(x2)
            loss, l_on, l_off = barlow_loss(z1, z2, model.bn, lambd=args.lambd, var_w=args.var_w,
                                            use_bn=not args.no_bn)
            if not torch.isfinite(loss):
                nan_steps += 1
                opt.zero_grad(set_to_none=True); continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * x1.size(0)
            ep_on += l_on; ep_off += l_off
            ep_n += x1.size(0); step += 1
            if step % log_interval == 0:
                print(f"  [ep {epoch:03d} step {step}/{steps_per_epoch}] "
                      f"loss={loss.item():.2f} on_diag={l_on:.2f} off_diag={l_off:.0f} "
                      f"{time.time()-ep_start:.0f}s", flush=True)
        sched.step()
        n_batches = ep_n // args.batch_size
        avg = ep_loss / ep_n if ep_n else None
        record = {"epoch": epoch, "loss": avg,
                  "on_diag": ep_on / n_batches if n_batches else None, "off_diag": ep_off / n_batches if n_batches else None,
                  "lr": opt.param_groups[0]["lr"],
                  "nan_steps_total": nan_steps, "elapsed_s": time.time() - t_start}
        log_f.write(json.dumps(record) + "\n"); log_f.flush()
        print(f"[ep {epoch:03d}] loss={avg} on={record['on_diag']} "
              f"off={record['off_diag']} lr={record['lr']:.2e} "
              f"nan={nan_steps} ({time.time()-ep_start:.0f}s)", flush=True)

    log_f.close()
    ckpt = out / "encoder_final.pt"
    torch.save({"encoder": model.encoder.state_dict(), "head": args.head,
                "method": "barlow", "args": vars(args)}, ckpt)
    print(f"[done] saved {ckpt} (nan_steps={nan_steps})")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--head", choices=["mlp", "gelu", "silu", "mlp3", "eml", "signed_power", "tanh", "beml"], default="mlp")
    p.add_argument("--power", type=float, default=3.0,
                   help="Exponent of the Signed-Power head.")
    p.add_argument("--no-bn", action="store_true",
                   help="Compute cross-correlation with raw projections.")
    p.add_argument("--backbone", choices=["resnet18", "resnet50", "vit_s"], default="resnet18",
                   help="Encoder architecture.")
    p.add_argument("--var-w", type=float, default=0.0,
                   help="Weight of the added variance penalty on raw projections.")
    p.add_argument("--aug", choices=["standard", "eml-aug", "strong-jitter"], default="eml-aug")
    p.add_argument("--eml-aug-strength", type=float, default=0.35)
    p.add_argument("--eml-aug-p", type=float, default=0.8)
    p.add_argument("--jitter-strength", type=float, help="Override the selected view recipe.")
    p.add_argument("--jitter-p", type=float, help="Override the recipe probability for color jitter.")
    p.add_argument("--gray-p", type=float, default=0.2)
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "imagenet100", "imagenet1k"], default="imagenet100")
    p.add_argument("--data-root", default="data")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--lambd", type=float, default=5e-3)
    p.add_argument("--hidden-dim", type=int, default=2048)
    p.add_argument("--proj-dim", type=int, default=2048)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", required=True)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
