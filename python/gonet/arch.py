"""Candidate network architectures: RMSNorm with convolutional or gated-MLP blocks.

All candidates take the same inputs and produce the same policy and ownership
outputs as gonet.model.Net. Normalization uses no batch statistics, so a network
behaves identically in training and inference and at any batch size.
"""
import struct
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from gonet.chain import chain_graph, q_eyeish
from gonet.ladder import CODES as LADDER_CODES
from gonet.ladder import ladder_codes
from gonet.race import ENCODED as RACE_FEATURES
from gonet.race import race_features
from gonet.model import NUM_FEATURES, NUM_GLOBAL, encode, pool

RMS_EPS = 1e-6
CHAIN_SUMMARIES = 5  # Per channel: stone sum, mean and max; liberty sum and max.


@dataclass
class ArchConfig:
    block: str = "conv2"  # conv2, swiglu, reglu, or bottleneck.
    channels: int = 96
    blocks: int = 6
    hidden: int = 0  # Gated width. Unused by conv2.
    bottleneck: int = 0  # Width after the 1x1 reduction. Used only by bottleneck blocks.
    gpool_channels: int = 32
    policy_channels: int = 32
    ownership_channels: int = 64
    chain_blocks: tuple = ()  # Blocks followed by a chain layer.
    chain_channels: int = 32
    eyeish: bool = False  # Adds the two q_eyeish input planes.
    ladder: bool = False  # Adds the one-hot ladder codes of gonet.ladder (src/go/ladder.h).
    race: bool = False  # Adds the capturing-race counts of gonet.race (src/go/race.h), after the ladder codes.
    reply_head: bool = False  # Predicts the search distribution of the opponent's next move.
    soft_policy: bool = False  # Training-only head for the search distribution flattened to the power 1/4.
    score_head: bool = False  # Predicts the distribution of the final area margin.
    max_margin: int = 81
    score_channels: int = 32
    score_hidden: int = 256
    gpool_at: tuple = ()  # Blocks followed by global pooling. Empty means the middle and the last.

    @property
    def num_features(self):
        return NUM_FEATURES + 2 * self.eyeish + LADDER_CODES * self.ladder + RACE_FEATURES * self.race

    @property
    def activation(self):
        return F.silu if self.block in ("swiglu", "bottleneck") else F.relu

    @property
    def gpool_blocks(self):
        return self.gpool_at or (self.blocks // 2 - 1, self.blocks - 1)

    def block_macs(self):
        """Multiplications per board point for one residual block."""
        c = self.channels
        if self.block == "conv2":
            return 2 * 9 * c * c
        if self.block == "bottleneck":
            return c * self.bottleneck + 9 * self.bottleneck * 2 * self.hidden + self.hidden * c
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


class GatedBottleneckBlock(nn.Module):
    """A 1x1 reduction, then a 3x3 convolution producing a SwiGLU's gate and value."""

    def __init__(self, cfg):
        super().__init__()
        c, b, g = cfg.channels, cfg.bottleneck, cfg.hidden
        self.norm = RMSNorm(c)
        self.reduce = nn.Conv2d(c, b, 1, bias=False)
        self.gate_value = nn.Conv2d(b, 2 * g, 3, padding=1, bias=False)
        self.expand = nn.Conv2d(g, c, 1, bias=False)
        nn.init.zeros_(self.expand.weight)  # The block starts as the identity.

    def forward(self, x):
        reduced = F.relu(self.reduce(self.norm(x)))
        gate, value = self.gate_value(reduced).chunk(2, 1)
        return x + self.expand(F.silu(gate) * value)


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


def ladder_features(raw):
    """[B, LADDER_CODES, N, N] one-hot ladder codes 1..5: raw's fifth plane, as the engine sends it,
    or computed from the stones with the engine's reader when only the four data planes are given."""
    if raw.shape[1] > 4:
        codes = raw[:, 4].long()
    else:
        codes = torch.from_numpy(ladder_codes(raw[:, :1].cpu().numpy())).to(raw.device).long()
    return torch.stack([codes == k for k in range(1, LADDER_CODES + 1)], 1)


class ArchNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c, cp, co = cfg.channels, cfg.policy_channels, cfg.ownership_channels
        block = {"conv2": ConvBlock, "bottleneck": GatedBottleneckBlock}.get(cfg.block, GatedBlock)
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
        if cfg.reply_head:
            self.reply_out = nn.Conv2d(cp, 1, 1)
            self.reply_pass = nn.Linear(cp + 1, 1)
        if cfg.soft_policy:
            self.soft_out = nn.Conv2d(cp, 1, 1)
            self.soft_pass = nn.Linear(cp + 1, 1)
        if cfg.score_head:
            self.score_conv = nn.Conv2d(c, cfg.score_channels, 1)
            self.score_hidden = nn.Linear(3 * cfg.score_channels + 1, cfg.score_hidden)
            self.score_out = nn.Linear(cfg.score_hidden, 2 * cfg.max_margin + 1)
            nn.init.zeros_(self.score_out.weight)
            nn.init.zeros_(self.score_out.bias)

    def trunk(self, raw, glob):
        stone = raw[:, 0]
        features = encode(raw)
        if self.cfg.eyeish:
            features = torch.cat([features, q_eyeish(stone).to(features.dtype)], 1)
        if self.cfg.ladder:
            features = torch.cat([features, ladder_features(raw).to(features.dtype)], 1)
        if self.cfg.race:
            features = torch.cat([features, race_features(raw).to(features.dtype)], 1)
        graph = chain_graph(stone) if self.chains else None
        x = self.stem(features) + self.stem_global(glob)[:, :, None, None]
        for i, block in enumerate(self.blocks):
            x = block(x)
            if str(i) in self.chains:
                x = self.chains[str(i)](x, graph)
            if str(i) in self.pools:
                x = self.pools[str(i)](x)
        return self.cfg.activation(self.final_norm(x))

    def head_features(self, z):
        cp = self.cfg.policy_channels
        h = self.head(z)
        p, g, o = h[:, :cp], F.relu(h[:, cp : 2 * cp]), F.relu(h[:, 2 * cp :])
        pg = self.policy_global(pool(g))
        p = F.relu(p + pg[:, :cp, None, None])
        policy = torch.cat([self.policy_out(p).flatten(1), pg[:, cp:]], 1)
        return policy, self.ownership_out(o).flatten(1), p, pg

    def outputs(self, z):
        return self.head_features(z)[:2]

    def training_outputs(self, z, soft=False):
        """(policy, ownership, reply logits or None, final-margin logits or None), and with soft the
        soft-policy logits as a fifth element."""
        policy, ownership, p, pg = self.head_features(z)
        reply = score = None
        if self.cfg.reply_head:
            reply = torch.cat([self.reply_out(p).flatten(1), self.reply_pass(pg)], 1)
        if self.cfg.score_head:
            margin = torch.tanh(ownership).mean(1, keepdim=True)
            pooled = pool(F.relu(self.score_conv(z)))
            score = self.score_out(F.silu(self.score_hidden(torch.cat([pooled, margin], 1))))
        if soft:
            return policy, ownership, reply, score, torch.cat([self.soft_out(p).flatten(1), self.soft_pass(pg)], 1)
        return policy, ownership, reply, score

    def forward(self, raw, glob):
        return self.outputs(self.trunk(raw, glob))


def read_gated(path):
    """(header, tensors by name) of a file written by export_gated. The header ends with the block flags."""
    data = bytearray(open(path, "rb").read())
    if data[:4] != b"GONN":
        raise ValueError(f"{path}: not a weights file")
    header = struct.unpack_from("<8I", data, 4)
    if header[0] != 2:
        raise ValueError(f"{path}: version {header[0]}, not 2")
    at = 36 + 8 * header[2]
    header += struct.unpack_from(f"<{2 * header[2]}I", data, 36)
    count = struct.unpack_from("<I", data, at)[0]
    at += 4
    tensors = {}
    for _ in range(count):
        length = struct.unpack_from("<I", data, at)[0]
        name = bytes(data[at + 4 : at + 4 + length]).decode()
        at += 4 + length
        ndim = struct.unpack_from("<I", data, at)[0]
        shape = struct.unpack_from(f"<{ndim}I", data, at + 4)
        at += 4 + 4 * ndim
        size = 1
        for dim in shape:
            size *= dim
        tensors[name] = torch.frombuffer(data, dtype=torch.float32, count=size, offset=at).clone().reshape(shape)
        at += 4 * size
    return header, tensors


@torch.no_grad()
def load_gated(model, path):
    """Loads the shared network, policy and ownership from a file written by export_gated."""
    cfg = model.cfg
    header, tensors = read_gated(path)
    expected = (2, cfg.channels, cfg.blocks, cfg.gpool_channels, cfg.policy_channels, cfg.ownership_channels,
                cfg.hidden, cfg.chain_channels)
    if header[:8] != expected:
        raise ValueError(f"{path}: header {header[:8]} does not match the network {expected}")

    def assign(param, value):
        param.copy_(value.to(param.device).reshape(param.shape))

    def conv(name, module):
        assign(module.weight, tensors[name + ".w"].permute(0, 3, 1, 2))
        assign(module.bias, tensors[name + ".b"])

    conv("stem", model.stem)
    assign(model.stem_global.weight, tensors["stem.global.w"])
    for i, block in enumerate(model.blocks):
        name = f"block{i}"
        assign(block.norm1.weight, tensors[name + ".norm1.w"])
        assign(block.norm2.weight, tensors[name + ".norm2.w"])
        conv(name + ".conv", block.conv)
        assign(block.gate_value.weight, tensors[name + ".gate.w"])
        assign(block.out.weight, tensors[name + ".out.w"])
        if str(i) in model.chains:
            chain = model.chains[str(i)]
            assign(chain.norm.weight, tensors[name + ".chain.norm.w"])
            assign(chain.to_stones.weight, tensors[name + ".chain.stones.w"])
            assign(chain.to_liberties.weight, tensors[name + ".chain.liberties.w"])
        if str(i) in model.pools:
            assign(model.pools[str(i)].norm.weight, tensors[name + ".pool.norm.w"])
            assign(model.pools[str(i)].linear.weight, tensors[name + ".pool.w"])
    assign(model.final_norm.weight, tensors["final.norm.w"])
    conv("head", model.head)
    assign(model.policy_global.weight, tensors["policy.global.w"])
    assign(model.policy_global.bias, tensors["policy.global.b"])
    assign(model.policy_out.weight, tensors["policy.out.w"])
    assign(model.policy_out.bias, tensors["policy.out.b"])
    assign(model.ownership_out.weight, tensors["ownership.out.w"])
    assign(model.ownership_out.bias, tensors["ownership.out.b"])


@torch.no_grad()
def export_gated(model, path, win_scale=None, win_size=9):
    """Writes a SwiGLU network, with or without chain layers, for the C++ engine (version 2).

    With win_scale C, it also writes the final-margin head, which the engine reads at any komi.
    """
    cfg = model.cfg
    if cfg.block != "swiglu" or cfg.eyeish:
        raise ValueError("the engine supports SwiGLU networks without q_eyeish inputs")
    tensors = {}

    def conv(name, module):
        tensors[name + ".w"] = module.weight.permute(0, 2, 3, 1)
        tensors[name + ".b"] = module.bias

    conv("stem", model.stem)
    tensors["stem.global.w"] = model.stem_global.weight
    for i, block in enumerate(model.blocks):
        name = f"block{i}"
        tensors[name + ".norm1.w"] = block.norm1.weight
        tensors[name + ".norm2.w"] = block.norm2.weight
        conv(name + ".conv", block.conv)
        tensors[name + ".gate.w"] = block.gate_value.weight.flatten(1)
        tensors[name + ".out.w"] = block.out.weight.flatten(1)
        if str(i) in model.chains:
            chain = model.chains[str(i)]
            tensors[name + ".chain.norm.w"] = chain.norm.weight
            tensors[name + ".chain.stones.w"] = chain.to_stones.weight
            tensors[name + ".chain.liberties.w"] = chain.to_liberties.weight
        if str(i) in model.pools:
            tensors[name + ".pool.norm.w"] = model.pools[str(i)].norm.weight
            tensors[name + ".pool.w"] = model.pools[str(i)].linear.weight
    tensors["final.norm.w"] = model.final_norm.weight
    conv("head", model.head)
    tensors["policy.global.w"] = model.policy_global.weight
    tensors["policy.global.b"] = model.policy_global.bias
    tensors["policy.out.w"] = model.policy_out.weight.flatten()
    tensors["policy.out.b"] = model.policy_out.bias
    tensors["ownership.out.w"] = model.ownership_out.weight.flatten()
    tensors["ownership.out.b"] = model.ownership_out.bias
    if win_scale is not None:
        conv("margin.conv", model.score_conv)
        tensors["margin.hidden.w"] = model.score_hidden.weight
        tensors["margin.hidden.b"] = model.score_hidden.bias
        tensors["margin.out.w"] = model.score_out.weight
        tensors["margin.out.b"] = model.score_out.bias
        tensors["win.scale"] = torch.tensor([float(win_scale)])
        tensors["win.size"] = torch.tensor([float(win_size)])

    with open(path, "wb") as f:
        f.write(b"GONN")
        f.write(struct.pack("<8I", 2, cfg.channels, cfg.blocks, cfg.gpool_channels, cfg.policy_channels,
                            cfg.ownership_channels, cfg.hidden, cfg.chain_channels))
        f.write(struct.pack(f"<{cfg.blocks}I", *(int(i in cfg.gpool_blocks) for i in range(cfg.blocks))))
        f.write(struct.pack(f"<{cfg.blocks}I", *(int(i in cfg.chain_blocks) for i in range(cfg.blocks))))
        f.write(struct.pack("<I", len(tensors)))
        for name, t in tensors.items():
            t = t.detach().float().cpu().contiguous()
            encoded = name.encode()
            f.write(struct.pack("<I", len(encoded)) + encoded)
            f.write(struct.pack(f"<I{t.dim()}I", t.dim(), *t.shape))
            f.write(t.numpy().tobytes())


VARIANTS = {
    "rms_conv2_b6": ArchConfig(block="conv2", blocks=6),
    "rms_conv2_b6_chain": ArchConfig(block="conv2", blocks=6, chain_blocks=(1, 3, 5)),
    "rms_conv2_b6_eyeish": ArchConfig(block="conv2", blocks=6, eyeish=True),
    "rms_conv2_b6_chain_eyeish": ArchConfig(block="conv2", blocks=6, chain_blocks=(1, 3, 5), eyeish=True),
    "swiglu_b8_h144": ArchConfig(block="swiglu", blocks=8, hidden=144),
    "swiglu_b8_h144_chain": ArchConfig(block="swiglu", blocks=8, hidden=144, chain_blocks=(1, 3, 5, 7)),
    "swiglu_b8_h144_chain_reply": ArchConfig(block="swiglu", blocks=8, hidden=144, chain_blocks=(1, 3, 5, 7),
                                             reply_head=True),
    "swiglu_b8_h144_chain_score": ArchConfig(block="swiglu", blocks=8, hidden=144, chain_blocks=(1, 3, 5, 7),
                                             score_head=True),
    "swiglu_b8_h144_chain_reply_score": ArchConfig(block="swiglu", blocks=8, hidden=144, chain_blocks=(1, 3, 5, 7),
                                                   reply_head=True, score_head=True),
    "swiglu_b8_c128_h192_chain_reply_score": ArchConfig(block="swiglu", channels=128, blocks=8, hidden=192,
                                                        chain_blocks=(1, 3, 5, 7), reply_head=True, score_head=True),
    "swiglu_b14_h144_chain_reply_score": ArchConfig(block="swiglu", blocks=14, hidden=144,
                                                    chain_blocks=(1, 3, 5, 7, 9, 11, 13), gpool_at=(3, 7, 11, 13),
                                                    reply_head=True, score_head=True),
    "swiglu_b14_c128_h192_chain_reply_score": ArchConfig(block="swiglu", channels=128, blocks=14, hidden=192,
                                                         chain_blocks=(1, 3, 5, 7, 9, 11, 13), gpool_at=(3, 7, 11, 13),
                                                         reply_head=True, score_head=True),
    "swiglu_b14_c192_h288_chain_reply_score": ArchConfig(block="swiglu", channels=192, blocks=14, hidden=288,
                                                         chain_blocks=(1, 3, 5, 7, 9, 11, 13), gpool_at=(3, 7, 11, 13),
                                                         reply_head=True, score_head=True),
    "swiglu_b20_h144_chain_reply_score": ArchConfig(block="swiglu", blocks=20, hidden=144,
                                                    chain_blocks=(1, 3, 5, 7, 9, 11, 13, 15, 17, 19),
                                                    gpool_at=(3, 7, 11, 15, 19), reply_head=True, score_head=True),
    "bottleneck_b8_c192":ArchConfig(block="bottleneck", channels=192, blocks=8, bottleneck=96, hidden=96),
    "bottleneck_b8_c192_chain": ArchConfig(block="bottleneck", channels=192, blocks=8, bottleneck=96, hidden=96,
                                           chain_blocks=(1, 3, 5, 7)),
    "reglu_b8_h144": ArchConfig(block="reglu", blocks=8, hidden=144),
    "swiglu_b6_h288": ArchConfig(block="swiglu", blocks=6, hidden=288),
    "reglu_b6_h288": ArchConfig(block="reglu", blocks=6, hidden=288),
}
# Each SwiGLU network with both auxiliary heads also comes with the ladder plane.
for _name, _cfg in list(VARIANTS.items()):
    if _cfg.block == "swiglu" and _cfg.reply_head and _cfg.score_head:
        VARIANTS[_name + "_ladder"] = replace(_cfg, ladder=True)
        VARIANTS[_name + "_ladder_soft"] = replace(_cfg, ladder=True, soft_policy=True)
        # Margins up to 19x19, for runs on boards larger than 9x9. Only the score head differs.
        VARIANTS[_name + "_ladder_soft_m361"] = replace(_cfg, ladder=True, soft_policy=True, max_margin=361)
        # The capturing-race counts on top (an experiment, 2026-12-10; the engine does not read them yet).
        VARIANTS[_name + "_ladder_soft_m361_race"] = replace(_cfg, ladder=True, soft_policy=True, max_margin=361,
                                                             race=True)
