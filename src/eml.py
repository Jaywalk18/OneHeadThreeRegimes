"""Guarded EML operator and projection-head modules for image SSL.

EML primitive: eml(x, y) = exp(x) - log(y).
Guarded form for stable training: exp(clamp(x, max=exp_clip)) - log(softplus(y) + eps).
"""
from __future__ import annotations

import torch
from torch import nn


class GuardedEML(nn.Module):
    """eml(x, y) = exp(clamp(x, max=exp_clip)) - log(softplus(y) + eps).

    softplus keeps the log argument positive, and the clamp bounds the exponential.
    """

    def __init__(self, exp_clip: float = 6.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.exp_clip = exp_clip
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_safe = torch.clamp(x, max=self.exp_clip)
        y_pos = torch.nn.functional.softplus(y) + self.eps
        return torch.exp(x_safe) - torch.log(y_pos)


class EMLProjectionHead(nn.Module):
    """Split a learned affine projection into the two EML operands, then apply a learned output layer."""

    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 128) -> None:
        super().__init__()
        self.fc_split = nn.Linear(in_dim, 2 * hidden_dim)
        self.eml = GuardedEML()
        self.fc_out = nn.Linear(hidden_dim, out_dim)
        self.hidden_dim = hidden_dim

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        xy = self.fc_split(h)
        x, y = xy[:, : self.hidden_dim], xy[:, self.hidden_dim :]
        z = self.eml(x, y)
        return self.fc_out(z)


class MLPProjectionHead(nn.Module):
    """Baseline projection head: Linear -> ReLU -> Linear."""

    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.fc1(h)))


class SmoothActivationProjectionHead(nn.Module):
    """Matched two-linear-layer MLP with GELU or SiLU hidden activation."""

    def __init__(self, in_dim: int, hidden_dim: int = 512,
                 out_dim: int = 128, activation: str = "gelu") -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.activation = nn.GELU() if activation == "gelu" else nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation(self.fc1(h)))


class ThreeLayerMLPProjectionHead(nn.Module):
    """Ordinary depth control: Linear-ReLU-Linear-ReLU-Linear, no hidden norm."""

    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.relu1 = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.relu2 = nn.ReLU(inplace=True)
        self.fc3 = nn.Linear(hidden_dim, out_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.relu2(self.fc2(self.relu1(self.fc1(h)))))


class EMLPhotometricAugment(nn.Module):
    """Mix an image in [0,1] with its per-channel spatially rescaled EML photometric transform."""

    def __init__(self, strength: float = 0.35, p: float = 0.8, eps: float = 1e-4) -> None:
        super().__init__()
        self.strength = strength
        self.p = p
        self.eps = eps

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) > self.p:
            return image
        centered = image - 0.5
        a = 1.0 + (torch.rand(()) * 2.0 - 1.0) * self.strength
        b = 1.0 + (torch.rand(()) * 2.0 - 1.0) * self.strength
        left = (a * centered).clamp(-2.0, 2.0)
        right = torch.nn.functional.softplus(b * centered + 1.0) + self.eps
        transformed = torch.exp(left) - torch.log(right)
        lo = transformed.amin(dim=(-2, -1), keepdim=True)
        hi = transformed.amax(dim=(-2, -1), keepdim=True)
        transformed = (transformed - lo) / (hi - lo + self.eps)
        mix = torch.rand(()) * self.strength
        return ((1.0 - mix) * image + mix * transformed).clamp(0.0, 1.0)


class SignedPowerProjectionHead(nn.Module):
    """Clipped polynomial high-gain probe followed by a learned linear layer.

    The hidden pre-power input is clipped to ``[-magnitude_clip, magnitude_clip]``
    before applying ``sign(z) * abs(z)**power``.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 128,
                 power: float = 3.0, magnitude_clip: float = 20.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.power = power
        self.magnitude_clip = magnitude_clip

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.fc1(h)
        z = torch.clamp(z, min=-self.magnitude_clip, max=self.magnitude_clip)
        z = torch.sign(z) * z.abs().pow(self.power)
        return self.fc2(z)


class TanhProjectionHead(nn.Module):
    """Saturating hidden-core control: Linear -> Tanh -> Linear."""

    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(h)))


class BridgedEMLProjectionHead(nn.Module):
    """B-EML: hidden EML activation followed by affine LayerNorm.

    Identical to EMLProjectionHead except a LayerNorm is inserted after the EML
    cell and before the learned output projection.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 128) -> None:
        super().__init__()
        self.fc_split = nn.Linear(in_dim, 2 * hidden_dim)
        self.eml = GuardedEML()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, out_dim)
        self.hidden_dim = hidden_dim

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        xy = self.fc_split(h)
        x, y = xy[:, : self.hidden_dim], xy[:, self.hidden_dim :]
        z = self.eml(x, y)
        z = self.norm(z)
        return self.fc_out(z)


class ScaleNormProjectionHead(nn.Module):
    """Fixed per-sample norm control.

    Applies Linear -> ReLU -> Linear, row normalizes the result, and multiplies
    it by ``scale``.
    """
    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 128, scale: float = 1.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.scale = float(scale)
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.fc2(self.relu(self.fc1(h)))
        z = torch.nn.functional.normalize(z, dim=1)
        return self.scale * z


class FixedProfileScaleNormProjectionHead(nn.Module):
    """Fixed coordinate-profile control at a constant per-sample norm.

    A deterministic geometric coordinate profile is applied before row
    normalization and multiplication by ``scale``.
    """
    def __init__(self, in_dim, hidden_dim=512, out_dim=128, power=1.0, scale=16.0, eps=1e-8):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.power = float(power)
        self.scale = float(scale)
        self.eps = float(eps)
        j = torch.arange(out_dim, dtype=torch.float32)
        w = float(power) ** (j / max(1, out_dim - 1))
        w = w / w.pow(2).mean().clamp_min(1e-12).sqrt()
        self.register_buffer("w", w)
    def forward(self, h):
        z = self.fc2(self.relu(self.fc1(h)))
        z = self.w * z
        z = torch.nn.functional.normalize(z, dim=1, eps=self.eps)
        return self.scale * z


def build_projection_head(kind: str, in_dim: int, hidden_dim: int = 512, out_dim: int = 128,
                          power: float = 3.0) -> nn.Module:
    if kind in ("gelu", "silu"):
        return SmoothActivationProjectionHead(in_dim, hidden_dim, out_dim, activation=kind)
    if kind == "mlp3":
        return ThreeLayerMLPProjectionHead(in_dim, hidden_dim, out_dim)
    if kind == "mlp":
        return MLPProjectionHead(in_dim, hidden_dim, out_dim)
    if kind == "eml":
        return EMLProjectionHead(in_dim, hidden_dim, out_dim)
    if kind == "signed_power":
        return SignedPowerProjectionHead(in_dim, hidden_dim, out_dim, power=power)
    if kind == "tanh":
        return TanhProjectionHead(in_dim, hidden_dim, out_dim)
    if kind == "beml":
        return BridgedEMLProjectionHead(in_dim, hidden_dim, out_dim)
    if kind == "scalenorm":
        return ScaleNormProjectionHead(in_dim, hidden_dim, out_dim, scale=power)
    if kind == "fixedprofile":
        return FixedProfileScaleNormProjectionHead(in_dim, hidden_dim, out_dim, power=power, scale=16.0)
    raise ValueError(f"unknown projection head kind: {kind!r}")


PROBE_HEADS = ("mlp", "eml", "signed_power", "tanh", "beml")
