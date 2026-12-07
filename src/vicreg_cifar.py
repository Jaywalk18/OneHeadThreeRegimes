"""VICReg with configurable projection heads and post-head moment and rank diagnostics."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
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


def vicreg_loss(z1, z2, sim_w=25.0, std_w=25.0, cov_w=1.0, gamma=1.0, eps=1e-4):
    """VICReg loss on a batch of paired embeddings (z1, z2) ∈ R^{N×D}."""
    N, D = z1.shape
    sim_loss = F.mse_loss(z1, z2)
    z1c = z1 - z1.mean(dim=0, keepdim=True)
    z2c = z2 - z2.mean(dim=0, keepdim=True)
    std1 = torch.sqrt(z1c.var(dim=0) + eps)
    std2 = torch.sqrt(z2c.var(dim=0) + eps)
    std_loss = 0.5 * (F.relu(gamma - std1).mean() + F.relu(gamma - std2).mean())
    cov1 = (z1c.T @ z1c) / (N - 1)
    cov2 = (z2c.T @ z2c) / (N - 1)
    off_diag = lambda M: M.flatten()[:-1].view(M.size(0) - 1, M.size(0) + 1)[:, 1:].flatten()
    cov_loss = 0.5 * (off_diag(cov1).pow(2).sum() / D + off_diag(cov2).pow(2).sum() / D)
    return sim_w * sim_loss + std_w * std_loss + cov_w * cov_loss, sim_loss.item(), std_loss.item(), cov_loss.item()


@torch.no_grad()
def effective_rank(Z):
    """Entropy effective rank of the centered covariance spectrum, when defined."""
    Z = Z.detach().float()
    if not torch.isfinite(Z).all():
        return None
    Zc = Z - Z.mean(dim=0, keepdim=True)
    C = (Zc.T @ Zc) / max(1, Z.size(0) - 1)
    if not torch.isfinite(C).all():
        return None
    try:
        w = torch.linalg.eigvalsh(C).clamp_min(0.0)
    except torch.linalg.LinAlgError:
        return None
    s = w.sum()
    if not torch.isfinite(s) or s <= 0:
        return None
    p = (w / s)
    p = p[p > 1e-12]
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


class VICRegModel(nn.Module):
    def __init__(self, head_kind: str, dataset: str,
                 hidden_dim: int = 2048, proj_dim: int = 2048, backbone: str = "resnet18",
                 power: float = 3.0) -> None:
        super().__init__()
        self.encoder, feat_dim = build_backbone(backbone, dataset)
        self.projection = build_projection_head(head_kind, in_dim=feat_dim,
                                                hidden_dim=hidden_dim, out_dim=proj_dim, power=power)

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
          f"dataset={args.dataset} epochs={args.epochs} method=vicreg "
          f"sim_w={args.sim_w} std_w={args.std_w} cov_w={args.cov_w}")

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

    model = VICRegModel(head_kind=args.head, dataset=args.dataset,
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
        ep_sim = ep_std = ep_cov = 0.0
        ep_m2 = 0.0; ep_m2_n = 0; last_z = None
        for (x1, x2), _ in loader:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)
            z1 = model(x1)
            z2 = model(x2)
            loss, l_sim, l_std, l_cov = vicreg_loss(
                z1, z2, sim_w=args.sim_w, std_w=args.std_w, cov_w=args.cov_w,
                gamma=args.gamma, eps=args.eps)
            with torch.no_grad():
                m2 = z1.detach().pow(2).mean()
                if torch.isfinite(m2):
                    ep_m2 += m2.item(); ep_m2_n += 1; last_z = z1.detach()
            if not torch.isfinite(loss):
                nan_steps += 1
                opt.zero_grad(set_to_none=True); continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            opt.step()
            ep_loss += loss.item() * x1.size(0)
            ep_sim += l_sim; ep_std += l_std; ep_cov += l_cov
            ep_n += x1.size(0); step += 1
            if step % log_interval == 0:
                print(f"  [ep {epoch:03d} step {step}/{steps_per_epoch}] "
                      f"loss={loss.item():.3f} sim={l_sim:.3f} std={l_std:.3f} cov={l_cov:.3f} "
                      f"{time.time()-ep_start:.0f}s", flush=True)
        sched.step()
        n_batches = ep_n // args.batch_size
        avg = ep_loss / ep_n if ep_n else None
        m2_mean = ep_m2 / ep_m2_n if ep_m2_n else None
        erank = effective_rank(last_z) if last_z is not None else None
        record = {"epoch": epoch, "loss": avg,
                  "sim_loss": ep_sim / n_batches if n_batches else None, "std_loss": ep_std / n_batches if n_batches else None,
                  "cov_loss": ep_cov / n_batches if n_batches else None,
                  "z_second_moment": m2_mean, "eff_rank": erank, "n_finite_moment_batches": ep_m2_n,
                  "lr": opt.param_groups[0]["lr"],
                  "nan_steps_total": nan_steps, "elapsed_s": time.time() - t_start}
        log_f.write(json.dumps(record) + "\n"); log_f.flush()
        print(f"[ep {epoch:03d}] loss={avg} sim={record['sim_loss']} "
              f"std={record['std_loss']} cov={record['cov_loss']} "
              f"m2={m2_mean} erank={erank} "
              f"lr={record['lr']:.2e} nan={nan_steps} ({time.time()-ep_start:.0f}s)", flush=True)

    log_f.close()
    ckpt = out / "encoder_final.pt"
    torch.save({"encoder": model.encoder.state_dict(), "head": args.head, "head_state": model.projection.state_dict(),
                "method": "vicreg", "args": vars(args)}, ckpt)
    print(f"[done] saved {ckpt} (nan_steps={nan_steps})")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--head", choices=["mlp", "gelu", "silu", "mlp3", "eml", "signed_power", "tanh", "beml", "scalenorm", "fixedprofile"], default="mlp")
    p.add_argument("--backbone", choices=["resnet18", "resnet50", "vit_s"], default="resnet18",
                   help="Encoder architecture.")
    p.add_argument("--power", type=float, default=3.0,
                   help="Signed-Power exponent, fixed norm or coordinate-profile ratio, depending on the selected head.")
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
    p.add_argument("--sim-w", type=float, default=25.0)
    p.add_argument("--std-w", type=float, default=25.0)
    p.add_argument("--cov-w", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--eps", type=float, default=1e-4)
    p.add_argument("--clip-grad", type=float, default=0.0,
                   help="Maximum gradient norm; zero disables clipping.")
    p.add_argument("--hidden-dim", type=int, default=2048)
    p.add_argument("--proj-dim", type=int, default=2048)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", required=True)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
