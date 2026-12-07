"""Distributed helpers for the SimCLR trainer."""
from __future__ import annotations

import os
import torch
import torch.distributed as dist


def init_ddp() -> tuple[int, int, int]:
    """Initialize torch.distributed if LOCAL_RANK env is set; otherwise no-op.

    Returns (rank, world_size, local_rank). In single-GPU mode returns (0, 1, 0).
    """
    if "LOCAL_RANK" not in os.environ:
        return 0, 1, 0
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return dist.get_rank(), dist.get_world_size(), local_rank


def cleanup_ddp() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main() -> bool:
    """True on rank 0 (or single-GPU mode)."""
    return not dist.is_initialized() or dist.get_rank() == 0


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def gather_for_contrastive(t: torch.Tensor) -> torch.Tensor:
    """All-gather tensor across ranks for contrastive loss.

    Concatenates per-rank [B, D] tensors into [B * world, D]; gradients flow
    only into the local slice.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return t
    world = dist.get_world_size()
    rank = dist.get_rank()
    gathered = [torch.zeros_like(t) for _ in range(world)]
    dist.all_gather(gathered, t)
    gathered[rank] = t
    return torch.cat(gathered, dim=0)


def reduce_mean(t: torch.Tensor) -> torch.Tensor:
    """All-reduce a tensor by mean across ranks (for logging)."""
    if not dist.is_initialized():
        return t
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t / dist.get_world_size()
