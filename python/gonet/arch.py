"""Candidate network architectures: RMSNorm with convolutional or gated-MLP blocks.

All candidates take the same inputs and produce the same policy and ownership
outputs as gonet.model.Net. Normalization uses no batch statistics, so a network
behaves identically in training and inference and at any batch size.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from gonet.chain import chain_graph, q_eyeish
from gonet.model import NUM_FEATURES, NUM_GLOBAL, encode, pool

RMS_EPS = 1e-6
CHAIN_SUMMARIES = 5  # Per channel: stone sum, mean and max; liberty sum and max.


@dataclass
class ArchConfig:
    block: str = "conv2"  # conv2, swiglu, or reglu.
    channels: int = 96
    blocks: int = 6
    hidden: int = 0  # Gated-MLP width. Unused by conv2.
    gpool_channels: int = 32
    policy_channels: int = 32
    ownership_channels: int = 64
    chain_blocks: tuple = ()  # Blocks followed by a chain layer.
    chain_channels: int = 32
    eyeish: bool = False  # Adds the two q_eyeish input planes.

    @property
    def num_features(self):
        return NUM_FEATURES + 2 * self.eyeish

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
        # Chain layers multiply once per chain, so counting one chain per point is an upper bound.
        chain = len(self.chain_blocks) * 2 * CHAIN_SUMMARIES * self.chain_channels * self.channels
        return 9 * self.num_features * self.channels + self.blocks * self.block_macs() + chain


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


class ChainPool(nn.Module):
    """Shares information along each chain and with its liberties.

    Each chain summarizes its stones and its liberties. Sums can count, for example the eyes
    among its liberties, and log1p keeps them in range on any board size. Every stone then
    receives its chain's message, and every empty point receives those of the chains around
    it, so chains that share a liberty can exchange information through it.
    """

    def __init__(self, channels, pool_channels):
        super().__init__()
        self.count = pool_channels
        self.norm = RMSNorm(channels)
        self.to_stones = nn.Linear(CHAIN_SUMMARIES * pool_channels, channels, bias=False)
        self.to_liberties = nn.Linear(CHAIN_SUMMARIES * pool_channels, channels, bias=False)
        nn.init.zeros_(self.to_stones.weight)
        nn.init.zeros_(self.to_liberties.weight)

    @staticmethod
    def summaries(values, graph):
        """values [points,P] -> [chains,5P]. Values must not be negative."""
        k, p = graph.chain_count, values.shape[1]
        blank = values.new_zeros(k, p)

        def total_and_max(index, part):
            return (blank.index_add(0, index, part),
                    blank.scatter_reduce(0, index[:, None].expand(-1, p), part, "amax"))

        stone_sum, stone_max = total_and_max(graph.stone_chain, values[graph.stones])
        liberty_sum, liberty_max = total_and_max(graph.edge_chain, values[graph.edge_point])
        stone_mean = stone_sum / graph.chain_size[:, None].clamp_min(1)
        return torch.cat([stone_sum.log1p(), stone_mean, stone_max, liberty_sum.log1p(), liberty_max], 1)

    def forward(self, x, graph):
        b, c, n, _ = x.shape
        values = F.relu(self.norm(x)[:, : self.count]).permute(0, 2, 3, 1).flatten(0, 2)
        summary = self.summaries(values, graph)
        update = x.new_zeros(b * n * n, c)
        update = update.index_add(0, graph.stones, self.to_stones(summary)[graph.stone_chain])
        update = update.index_add(0, graph.edge_point, self.to_liberties(summary)[graph.edge_chain])
        return x + update.reshape(b, n, n, c).permute(0, 3, 1, 2)


class ArchNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c, cp, co = cfg.channels, cfg.policy_channels, cfg.ownership_channels
        block = ConvBlock if cfg.block == "conv2" else GatedBlock
        self.stem = nn.Conv2d(cfg.num_features, c, 3, padding=1)
        self.stem_global = nn.Linear(NUM_GLOBAL, c, bias=False)
        self.blocks = nn.ModuleList(block(cfg) for _ in range(cfg.blocks))
        self.pools = nn.ModuleDict({str(i): GlobalPool(cfg) for i in cfg.gpool_blocks})
        self.chains = nn.ModuleDict({str(i): ChainPool(c, cfg.chain_channels) for i in cfg.chain_blocks})
        self.final_norm = RMSNorm(c)
        self.head = nn.Conv2d(c, 2 * cp + co, 1)
        self.policy_global = nn.Linear(3 * cp, cp + 1)
        self.policy_out = nn.Conv2d(cp, 1, 1)
        self.ownership_out = nn.Conv2d(co, 1, 1)

    def trunk(self, raw, glob):
        stone = raw[:, 0]
        features = encode(raw)
        if self.cfg.eyeish:
            features = torch.cat([features, q_eyeish(stone).to(features.dtype)], 1)
        graph = chain_graph(stone) if self.chains else None
        x = self.stem(features) + self.stem_global(glob)[:, :, None, None]
        for i, block in enumerate(self.blocks):
            x = block(x)
            if str(i) in self.chains:
                x = self.chains[str(i)](x, graph)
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
    "rms_conv2_b6_chain": ArchConfig(block="conv2", blocks=6, chain_blocks=(1, 3, 5)),
    "rms_conv2_b6_eyeish": ArchConfig(block="conv2", blocks=6, eyeish=True),
    "rms_conv2_b6_chain_eyeish": ArchConfig(block="conv2", blocks=6, chain_blocks=(1, 3, 5), eyeish=True),
    "swiglu_b8_h144": ArchConfig(block="swiglu", blocks=8, hidden=144),
    "swiglu_b8_h144_chain": ArchConfig(block="swiglu", blocks=8, hidden=144, chain_blocks=(1, 3, 5, 7)),
    "reglu_b8_h144": ArchConfig(block="reglu", blocks=8, hidden=144),
    "swiglu_b6_h288": ArchConfig(block="swiglu", blocks=6, hidden=288),
    "reglu_b6_h288": ArchConfig(block="reglu", blocks=6, hidden=288),
}
