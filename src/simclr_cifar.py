"""SimCLR with configurable projection heads and two augmented views."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision import datasets, transforms
from torchvision.models import resnet18, resnet50

if __package__:
    from .eml import build_projection_head, EMLPhotometricAugment
    from .ddp_utils import init_ddp, cleanup_ddp, is_main, gather_for_contrastive
else:
    from eml import build_projection_head, EMLPhotometricAugment
    from ddp_utils import init_ddp, cleanup_ddp, is_main, gather_for_contrastive


def make_cifar_resnet18(feature_dim: int = 512) -> nn.Module:
    """ResNet-18 for 32-pixel inputs: 3x3 first convolution, no max pooling, no classifier."""
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Identity()
    assert feature_dim == 512, "resnet18 fixed feature_dim=512"
    return m


def make_imagenet_resnet18(feature_dim: int = 512) -> nn.Module:
    """ResNet-18 for 224-pixel inputs without the classifier."""
    m = resnet18(weights=None)
    m.fc = nn.Identity()
    assert feature_dim == 512, "resnet18 fixed feature_dim=512"
    return m


def make_vit_s(feature_dim: int = 384) -> nn.Module:
    """Construct the 384-dimensional ViT-S/16 encoder for 224-pixel inputs."""
    import timm
    m = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0)
    assert feature_dim == 384, "vit_small_patch16_224 fixed embed_dim=384"
    return m


def build_backbone(backbone: str, dataset: str):
    """Return the encoder and its output width for the selected dataset and backbone."""
    if backbone == "resnet50":
        if dataset not in ("imagenet100", "imagenet1k"):
            raise ValueError("ResNet-50 requires ImageNet inputs")
        enc = resnet50(weights=None)
        enc.fc = nn.Identity()
        return enc, 2048
    if backbone == "vit_s":
        if dataset not in ("imagenet100", "imagenet1k"):
            raise ValueError("ViT-S/16 requires 224-pixel ImageNet inputs")
        return make_vit_s(), 384
    if backbone != "resnet18":
        raise ValueError(f"Unknown backbone: {backbone}")
    if dataset in ("imagenet100", "imagenet1k"):
        enc = make_imagenet_resnet18()
    else:
        enc = make_cifar_resnet18()
    return enc, 512


class TwoViewTransform:
    def __init__(self, base_transform: transforms.Compose) -> None:
        self.base = base_transform

    def __call__(self, x):
        return self.base(x), self.base(x)


def simclr_augmentation(
    image_size: int = 32,
    dataset: str = "cifar10",
    aug: str = "standard",
    eml_aug_strength: float = 0.35,
    eml_aug_p: float = 0.8,
    jitter_strength: float | None = None,
    jitter_p: float | None = None,
    gray_p: float = 0.2,
) -> transforms.Compose:
    """Construct the standard, strong-jitter or EML photometric view generator."""
    if jitter_strength is None:
        jitter_strength = 0.8 if aug == "strong-jitter" else 0.4
    if jitter_p is None:
        jitter_p = 1.0 if aug == "strong-jitter" else 0.8
    color_jitter = transforms.ColorJitter(
        jitter_strength, jitter_strength, jitter_strength, 0.25 * jitter_strength
    )
    if dataset in ("imagenet100", "imagenet1k"):
        norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    else:
        norm = transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616))
    ops: list = [
        transforms.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([color_jitter], p=jitter_p),
        transforms.RandomGrayscale(p=gray_p),
        transforms.ToTensor(),
    ]
    if aug == "eml-aug":
        ops.append(EMLPhotometricAugment(strength=eml_aug_strength, p=eml_aug_p))
    elif aug not in ("standard", "strong-jitter"):
        raise ValueError(f"unknown --aug: {aug!r}")
    ops.append(norm)
    return transforms.Compose(ops)


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5,
                 l2norm: bool = True) -> torch.Tensor:
    """Symmetric in-batch NT-Xent. The normalization ablation uses the raw projections."""
    n = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    if l2norm:
        z = F.normalize(z, dim=1)
    sim = z @ z.t() / temperature
    mask = torch.eye(2 * n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, float("-inf"))
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, targets)


class SimCLRModel(nn.Module):
    def __init__(self, head_kind: str, dataset: str = "cifar10",
                 hidden_dim: int = 512, proj_dim: int = 128, backbone: str = "resnet18",
                 power: float = 3.0) -> None:
        super().__init__()
        self.encoder, feat_dim = build_backbone(backbone, dataset)
        self.projection = build_projection_head(head_kind, in_dim=feat_dim, hidden_dim=hidden_dim,
                                                out_dim=proj_dim, power=power)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return self.projection(h)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    rank, world_size, local_rank = init_ddp()
    ddp = world_size > 1

    out = Path(args.out_dir)
    if is_main():
        out.mkdir(parents=True, exist_ok=True)

    if ddp:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if is_main():
        print(f"[setup] device={device} head={args.head} dataset={args.dataset} "
              f"epochs={args.epochs} world={world_size} per_gpu_bs={args.batch_size}")

    if args.dataset in ("imagenet100", "imagenet1k"):
        image_size = 224
    else:
        image_size = 32
    transform = TwoViewTransform(simclr_augmentation(
        image_size=image_size,
        dataset=args.dataset,
        aug=args.aug,
        eml_aug_strength=args.eml_aug_strength,
        eml_aug_p=args.eml_aug_p,
        jitter_strength=args.jitter_strength,
        jitter_p=args.jitter_p,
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

    sampler = DistributedSampler(ds, shuffle=True, drop_last=True) if ddp else None
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )

    if args.epochs < 1 or args.batch_size < 2 or not len(loader):
        raise ValueError("Pretraining requires positive epochs and a full minibatch of at least two images per device")

    model = SimCLRModel(head_kind=args.head, dataset=args.dataset,
                        hidden_dim=args.hidden_dim, proj_dim=args.proj_dim,
                        backbone=args.backbone, power=args.power).to(device)
    if ddp:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    log_f = (out / "train.jsonl").open("x") if is_main() else None
    nan_steps = 0
    step = 0
    t_start = time.time()
    steps_per_epoch = len(loader)
    log_interval = max(1, steps_per_epoch // 10)

    for epoch in range(args.epochs):
        if ddp:
            sampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0
        epoch_n = 0
        ep_start = time.time()
        for (x1, x2), _ in loader:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)
            z1 = model(x1)
            z2 = model(x2)
            z1_g = gather_for_contrastive(z1)
            z2_g = gather_for_contrastive(z2)
            loss = nt_xent_loss(z1_g, z2_g, temperature=args.temperature, l2norm=not args.no_l2norm)
            if not torch.isfinite(loss):
                nan_steps += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * x1.size(0)
            epoch_n += x1.size(0)
            step += 1
            if step % log_interval == 0 and is_main():
                elapsed = time.time() - ep_start
                print(f"  [ep {epoch:03d} step {step}/{steps_per_epoch}] "
                      f"loss={loss.item():.4f} {elapsed:.0f}s", flush=True)
        sched.step()
        avg = epoch_loss / epoch_n if epoch_n else None
        if is_main():
            record = {"epoch": epoch, "loss": avg, "lr": opt.param_groups[0]["lr"],
                      "nan_steps_total": nan_steps, "elapsed_s": time.time() - t_start,
                      "world_size": world_size}
            log_f.write(json.dumps(record) + "\n"); log_f.flush()
            print(f"[ep {epoch:03d}] loss={avg} lr={record['lr']:.2e} "
                  f"nan={nan_steps} ({time.time()-ep_start:.0f}s)", flush=True)

    if is_main():
        log_f.close()
        encoder_state = (model.module.encoder if ddp else model.encoder).state_dict()
        ckpt = out / "encoder_final.pt"
        torch.save({"encoder": encoder_state, "head": args.head, "args": vars(args)}, ckpt)
        print(f"[done] saved {ckpt} (nan_steps={nan_steps})")
    cleanup_ddp()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--head", choices=["mlp", "eml", "signed_power", "tanh", "beml"], default="mlp")
    p.add_argument("--backbone", choices=["resnet18", "vit_s"], default="resnet18",
                   help="Encoder architecture.")
    p.add_argument("--no-l2norm", action="store_true",
                   help="Compute NT-Xent using raw projection vectors.")
    p.add_argument("--power", type=float, default=3.0,
                   help="Exponent of the Signed-Power head.")
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "imagenet100", "imagenet1k"], default="imagenet100")
    p.add_argument("--aug", choices=["standard", "eml-aug", "strong-jitter"], default="eml-aug",
                   help="Two-view augmentation recipe.")
    p.add_argument("--eml-aug-strength", type=float, default=0.35)
    p.add_argument("--eml-aug-p", type=float, default=0.8)
    p.add_argument("--jitter-strength", type=float, help="Override the selected view recipe.")
    p.add_argument("--jitter-p", type=float, help="Override the recipe probability for color jitter.")
    p.add_argument("--gray-p", type=float, default=0.2)
    p.add_argument("--data-root", default="data")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--proj-dim", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", required=True)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
