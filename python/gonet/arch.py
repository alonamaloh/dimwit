"""Candidate network architectures: RMSNorm with convolutional or gated-MLP blocks.

All candidates take the same inputs and produce the same policy and ownership
outputs as gonet.model.Net. Normalization uses no batch statistics, so a network
behaves identically in training and inference and at any batch size.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from gonet.model import NUM_FEATURES, NUM_GLOBAL, encode, pool

RMS_EPS = 1e-6


@dataclass
class ArchConfig:
    block: str = "conv2"  # conv2, swiglu, or reglu.
    channels: int = 96
    blocks: int = 6
    hidden: int = 0  # Gated-MLP width. Unused by conv2.
    gpool_channels: int = 32
    policy_channels: int = 32
    ownership_channels: int = 64

    @property
    def activation(self):
        return F.silu if self.block == "swiglu" else F.relu

    @property
    def gpool_blocks(self):
        """Global pooling follows the middle and the last block."""
        return (self.blocks // 2 - 1, self.blocks - 1)

    def block_macs(self):
        """Multiplications per board point for one residual block."""
        c = self.channels
        if self.block == "conv2":
            return 2 * 9 * c * c
        return 9 * c * c + 2 * c * self.hidden + self.hidden * c

    def trunk_macs(self):
        return 9 * NUM_FEATURES * self.channels + self.blocks * self.block_macs()


class RMSNorm(nn.Module):
    """Normalizes each board point across channels, with a learned scale per channel."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x):
        scale = torch.rsqrt(x.square().mean(1, keepdim=True) + RMS_EPS)
        return x * scale * self.weight[None, :, None, None]


class ConvBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = cfg.channels
        self.act = cfg.activation
        self.norm1, self.norm2 = RMSNorm(c), RMSNorm(c)
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x):
        h = self.conv1(self.act(self.norm1(x)))
        return x + self.conv2(self.act(self.norm2(h)))


class GatedBlock(nn.Module):
    """A 3x3 convolution, then a per-point gated MLP, each with a residual connection."""

    def __init__(self, cfg):
        super().__init__()
        c = cfg.channels
        self.act = cfg.activation
        self.norm1, self.norm2 = RMSNorm(c), RMSNorm(c)
        self.conv = nn.Conv2d(c, c, 3, padding=1)
        self.gate_value = nn.Conv2d(c, 2 * cfg.hidden, 1, bias=False)
        self.out = nn.Conv2d(cfg.hidden, c, 1, bias=False)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        nn.init.zeros_(self.out.weight)

    def forward(self, x):
        x = x + self.conv(self.act(self.norm1(x)))
        gate, value = self.gate_value(self.norm2(x)).chunk(2, 1)
        return x + self.out(self.act(gate) * value)


class GlobalPool(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.count = cfg.gpool_channels
        self.norm = RMSNorm(cfg.channels)
        self.linear = nn.Linear(3 * cfg.gpool_channels, cfg.channels, bias=False)
        nn.init.zeros_(self.linear.weight)

    def forward(self, x):
        return x + self.linear(pool(self.norm(x)[:, : self.count]))[:, :, None, None]


class ArchNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c, cp, co = cfg.channels, cfg.policy_channels, cfg.ownership_channels
        block = ConvBlock if cfg.block == "conv2" else GatedBlock
        self.stem = nn.Conv2d(NUM_FEATURES, c, 3, padding=1)
        self.stem_global = nn.Linear(NUM_GLOBAL, c, bias=False)
        self.blocks = nn.ModuleList(block(cfg) for _ in range(cfg.blocks))
        self.pools = nn.ModuleDict({str(i): GlobalPool(cfg) for i in cfg.gpool_blocks})
        self.final_norm = RMSNorm(c)
        self.head = nn.Conv2d(c, 2 * cp + co, 1)
        self.policy_global = nn.Linear(3 * cp, cp + 1)
        self.policy_out = nn.Conv2d(cp, 1, 1)
        self.ownership_out = nn.Conv2d(co, 1, 1)

    def trunk(self, raw, glob):
        x = self.stem(encode(raw)) + self.stem_global(glob)[:, :, None, None]
        for i, block in enumerate(self.blocks):
            x = block(x)
            if str(i) in self.pools:
                x = self.pools[str(i)](x)
        return self.cfg.activation(self.final_norm(x))

    def outputs(self, z):
        cp = self.cfg.policy_channels
        h = self.head(z)
        p, g, o = h[:, :cp], F.relu(h[:, cp : 2 * cp]), F.relu(h[:, 2 * cp :])
        pg = self.policy_global(pool(g))
        p = F.relu(p + pg[:, :cp, None, None])
        policy = torch.cat([self.policy_out(p).flatten(1), pg[:, cp:]], 1)
        return policy, self.ownership_out(o).flatten(1)

    def forward(self, raw, glob):
        return self.outputs(self.trunk(raw, glob))


VARIANTS = {
    "rms_conv2_b6": ArchConfig(block="conv2", blocks=6),
    "swiglu_b8_h144": ArchConfig(block="swiglu", blocks=8, hidden=144),
    "reglu_b8_h144": ArchConfig(block="reglu", blocks=8, hidden=144),
    "swiglu_b6_h288": ArchConfig(block="swiglu", blocks=6, hidden=288),
    "reglu_b6_h288": ArchConfig(block="reglu", blocks=6, hidden=288),
}
