"""Policy/ownership network. Each batch holds a single board size, so no masks.

The network takes raw integer planes and encodes them itself, so the C++ CUDA
implementation (src/nn/cuda_net.cu) can be checked against this file end to end.

The search value of a position is the expected score margin for the player to
move: the sum over all points of tanh(ownership logit).
"""
import struct
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# Raw input planes, from the perspective of the player to move.
RAW_STONE, RAW_LIBS, RAW_SIZE, RAW_KO = range(4)  # stone: 0 empty, 1 own, 2 opponent
NUM_FEATURES = 21
NUM_GLOBAL = 1  # previous move was a pass
BN_EPS = 1e-4


@dataclass
class Config:
    channels: int = 96
    blocks: int = 6
    gpool_blocks: tuple = (2, 5)
    gpool_channels: int = 32
    policy_channels: int = 32
    ownership_channels: int = 64


def encode(raw):
    """int16 [B,4,N,N] -> float [B,21,N,N].

    Liberties and chain size are one-hot for small counts, plus sqrt(count)/8,
    which keeps every exact count distinct while staying below 2.4 on 19x19.
    """
    stone, libs, size, ko = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]  # A fifth plane may follow.
    planes = [
        torch.ones_like(stone),  # Zero padding turns this into an edge detector.
        stone == 1,
        stone == 2,
        *[libs == k for k in range(1, 8)],
        libs >= 8,
        libs.float().sqrt() / 8,
        *[size == k for k in range(1, 7)],
        size >= 7,
        size.float().sqrt() / 8,
        ko,
    ]
    return torch.stack([p.float() for p in planes], dim=1)


def size_factor(n):
    return (n - 14) / 10


def pool(x):
    """[B,C,N,N] -> [B,3C]: mean, size-scaled mean, max."""
    mean = x.mean((2, 3))
    return torch.cat([mean, mean * size_factor(x.shape[-1]), x.amax((2, 3))], 1)


def expected_score(ownership):
    """Expected score margin for the mover, from ownership logits [B,N*N]."""
    return torch.tanh(ownership).sum(1)


class ConvBN(nn.Module):
    def __init__(self, cin, cout, k, zero_init=False):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=BN_EPS)
        if zero_init:
            nn.init.zeros_(self.bn.weight)

    def forward(self, x):
        return self.bn(self.conv(x))

    def folded(self):
        """Weights [Cout,k,k,Cin] and bias with batch norm folded in."""
        scale = self.bn.weight / torch.sqrt(self.bn.running_var + BN_EPS)
        w = self.conv.weight * scale[:, None, None, None]
        return w.permute(0, 2, 3, 1), self.bn.bias - self.bn.running_mean * scale


class Block(nn.Module):
    def __init__(self, c, gpool_channels):
        super().__init__()
        self.conv1 = ConvBN(c, c, 3)
        self.conv2 = ConvBN(c, c, 3, zero_init=True)
        self.gpool_channels = gpool_channels
        self.gpool = nn.Linear(3 * gpool_channels, c, bias=False) if gpool_channels else None

    def forward(self, x):
        h = self.conv1(x)
        if self.gpool is not None:
            g = pool(F.relu(h[:, : self.gpool_channels]))
            h = h + self.gpool(g)[:, :, None, None]
        return F.relu(x + self.conv2(F.relu(h)))


class Net(nn.Module):
    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        c, cp, co = cfg.channels, cfg.policy_channels, cfg.ownership_channels
        self.stem = ConvBN(NUM_FEATURES, c, 3)
        self.stem_global = nn.Linear(NUM_GLOBAL, c, bias=False)
        self.blocks = nn.ModuleList(
            Block(c, cfg.gpool_channels if i in cfg.gpool_blocks else 0) for i in range(cfg.blocks)
        )
        # One 1x1 convolution feeds all heads: policy, policy-global, ownership.
        self.head = ConvBN(c, 2 * cp + co, 1)
        self.policy_global = nn.Linear(3 * cp, cp + 1)  # Last output is the pass logit.
        self.policy_out = nn.Conv2d(cp, 1, 1)
        self.ownership_out = nn.Conv2d(co, 1, 1)

    def trunk(self, raw, glob):
        """The last residual block's output, after its ReLU: [B,C,N,N]."""
        x = self.stem(encode(raw))
        x = F.relu(x + self.stem_global(glob)[:, :, None, None])
        for block in self.blocks:
            x = block(x)
        return x

    def outputs(self, z):
        cp = self.cfg.policy_channels
        h = self.head(z)
        p, g, o = h[:, :cp], F.relu(h[:, cp : 2 * cp]), F.relu(h[:, 2 * cp :])
        pg = self.policy_global(pool(g))
        p = F.relu(p + pg[:, :cp, None, None])
        policy = torch.cat([self.policy_out(p).flatten(1), pg[:, cp:]], 1)
        return policy, self.ownership_out(o).flatten(1)

    def forward(self, raw, glob):
        """raw: int16 [B,4,N,N]; glob: float [B,1] = previous move was a pass.

        Returns policy logits [B,N*N+1] (pass last) and ownership logits [B,N*N],
        where tanh(logit) is the expected owner of the point (+1 is the mover).
        """
        return self.outputs(self.trunk(raw, glob))


MAGIC = b"GONN"
VERSION = 1


@torch.no_grad()
def export_weights(model, path):
    """Writes inference weights, batch norm folded, for the C++ engine."""
    assert not model.training, "export requires eval mode so batch norm statistics are final"
    cfg = model.cfg
    tensors = {}

    def conv(name, m):
        tensors[name + ".w"], tensors[name + ".b"] = m.folded()

    def linear(name, m):
        tensors[name + ".w"] = m.weight
        if m.bias is not None:
            tensors[name + ".b"] = m.bias

    def out_conv(name, m):
        tensors[name + ".w"] = m.weight.flatten()
        tensors[name + ".b"] = m.bias

    conv("stem", model.stem)
    linear("stem.global", model.stem_global)
    for i, block in enumerate(model.blocks):
        conv(f"block{i}.conv1", block.conv1)
        conv(f"block{i}.conv2", block.conv2)
        if block.gpool is not None:
            linear(f"block{i}.gpool", block.gpool)
    conv("head", model.head)
    linear("policy.global", model.policy_global)
    out_conv("policy.out", model.policy_out)
    out_conv("ownership.out", model.ownership_out)

    gpool_mask = [int(i in cfg.gpool_blocks) for i in range(cfg.blocks)]
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<6I", VERSION, cfg.channels, cfg.blocks, cfg.gpool_channels,
                            cfg.policy_channels, cfg.ownership_channels))
        f.write(struct.pack(f"<{cfg.blocks}I", *gpool_mask))
        f.write(struct.pack("<I", len(tensors)))
        for name, t in tensors.items():
            t = t.detach().float().cpu().contiguous()
            encoded = name.encode()
            f.write(struct.pack("<I", len(encoded)) + encoded)
            f.write(struct.pack(f"<I{t.dim()}I", t.dim(), *t.shape))
            f.write(t.numpy().tobytes())


def save_checkpoint(model, path, **extra):
    torch.save({"config": asdict(model.cfg), "model": model.state_dict(), **extra}, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    cfg["gpool_blocks"] = tuple(cfg["gpool_blocks"])
    model = Net(Config(**cfg)).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt
