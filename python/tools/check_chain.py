#!/usr/bin/env python
"""Checks the chain layer and q_eyeish on hand-built boards and on real self-play positions.

Runs on the CPU and only reads the run, so it is safe while the ladder trains.
"""
import copy
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from gonet.arch import VARIANTS, ArchNet, ChainPool  # noqa: E402
from gonet.chain import chain_graph, q_eyeish  # noqa: E402
from gonet.data import read_file  # noqa: E402

torch.set_num_threads(4)
SYMBOLS = {".": 0, "X": 1, "O": 2}


def board(text):
    rows = text.split()
    return torch.tensor([[SYMBOLS[c] for c in row] for row in rows])[None]


def at(n, x, y):
    return y * n + x


def expect(condition, message):
    if not condition:
        raise AssertionError(message)


def counts(stone, graph):
    """Chain size and liberties at every point, as the engine's raw planes define them."""
    points = stone.numel()
    libs = torch.bincount(graph.edge_chain, minlength=graph.chain_count)
    size = torch.zeros(points, dtype=torch.long)
    liberties = torch.zeros(points, dtype=torch.long)
    size[graph.stones] = graph.chain_size[graph.stone_chain]
    liberties[graph.stones] = libs[graph.stone_chain]
    return size.reshape(stone.shape), liberties.reshape(stone.shape)


def check_eyeish():
    def eye(text, x, y, player):
        stone = board(text)
        return bool(q_eyeish(stone)[0, player, y, x])

    center = """.....
                .XXX.
                .X.X.
                .XXX.
                ....."""
    expect(eye(center, 2, 2, 0), "a surrounded center point is an eye")
    expect(not eye(center, 2, 2, 1), "it is not the opponent's eye")
    expect(not eye(center.replace("XXX", "XOX", 1), 2, 2, 0), "a side of the other color breaks it")
    one = """.....
             .OXX.
             .X.X.
             .XXX.
             ....."""
    expect(eye(one, 2, 2, 0), "one hostile diagonal is allowed in the center")
    two = """.....
             .OXO.
             .X.X.
             .XXX.
             ....."""
    expect(not eye(two, 2, 2, 0), "two hostile diagonals are not")
    open_side = """.....
                   .XXX.
                   ...X.
                   .XXX.
                   ....."""
    expect(not eye(open_side, 2, 2, 0), "an empty side is not enclosed")
    edge = """X.X..
              XXX..
              .....
              .....
              ....."""
    expect(eye(edge, 1, 0, 0), "an edge point can be an eye")
    expect(not eye(edge.replace("XXX", "OXX", 1), 1, 0, 0), "no hostile diagonal is allowed on the edge")
    corner = """.X...
                XX...
                .....
                .....
                ....."""
    expect(eye(corner, 0, 0, 0), "a corner point can be an eye")
    expect(not eye(corner.replace("XX.", "XO.", 1), 0, 0, 0), "no hostile diagonal is allowed in the corner")
    expect(not eye(center, 1, 1, 0), "an occupied point is not an eye")


def check_graph_by_hand():
    stone = board("""XX.O.
                     X..O.
                     .XX..
                     ...O.
                     .....""")
    graph = chain_graph(stone)
    size, libs = counts(stone, graph)
    expect(graph.chain_count == 4, f"expected 4 chains, got {graph.chain_count}")
    expect(size[0, 0, 0] == 3 and libs[0, 0, 0] == 3, "L-shaped chain")  # (2,0), (1,1), (0,2).
    expect(size[0, 2, 1] == 2 and libs[0, 2, 1] == 6, "two-stone chain")
    expect(size[0, 0, 3] == 2 and libs[0, 0, 3] == 5, "vertical chain")
    expect(size[0, 3, 3] == 1 and libs[0, 3, 3] == 4, "lone stone")
    empty = chain_graph(torch.zeros(2, 5, 5, dtype=torch.long))
    expect(empty.chain_count == 0 and len(empty.edge_point) == 0, "an empty board has no chains")


def check_counts_eyes():
    """A channel holding q_eyeish gives each stone its chain's exact eye count."""
    stone = board("""XXXXX....
                     X.X.X....
                     XXXXX....
                     .........
                     .XXX.....
                     .X.X.....
                     .XXX.....
                     .........
                     .........""")
    graph = chain_graph(stone)
    values = q_eyeish(stone)[:, 0].float().flatten()[:, None]
    summary = ChainPool.summaries(values, graph)
    liberty_sum = summary[:, 3].expm1().round().long()
    eyes = {int(graph.stone_chain[(graph.stones == at(9, x, y)).nonzero()[0, 0]]): n
            for (x, y), n in {(0, 0): 2, (1, 4): 1}.items()}
    for chain, n in eyes.items():
        expect(liberty_sum[chain] == n, f"chain {chain} has {n} eyes, got {int(liberty_sum[chain])}")


def load_real(rows):
    data = []
    for generation in (60, 150, 207):  # Finished generations, which the ladder no longer writes.
        path = ROOT / "runs/main/data" / f"gen_{generation:05d}"
        data.append(read_file(sorted(path.glob("*.gosp"))[0])[1][:rows])
    return np.concatenate(data)


def check_against_engine(rows):
    """The engine's exact chain sizes and liberties, on every stone of real positions."""
    raw = torch.from_numpy(np.array(rows["raw"])).long()
    checked = 0
    for start in range(0, len(raw), 1024):
        part = raw[start:start + 1024]
        graph = chain_graph(part[:, 0])
        size, libs = counts(part[:, 0], graph)
        expect(torch.equal(size, part[:, 2]), "chain sizes differ from the engine's")
        expect(torch.equal(libs, part[:, 1]), "liberties differ from the engine's")
        checked += int((part[:, 0] > 0).sum())
    return checked


def transform(x, s):
    if s & 4:
        x = x.transpose(-1, -2)
    if s & 1:
        x = x.flip(-1)
    if s & 2:
        x = x.flip(-2)
    return x


def check_symmetry(raw):
    stone = raw[:64, 0]
    layer = ChainPool(16, 8)
    for parameter in (layer.to_stones.weight, layer.to_liberties.weight):
        torch.nn.init.normal_(parameter, std=0.2)
    torch.manual_seed(3)
    field = torch.randn(len(stone), 16, 9, 9)
    base = layer(field, chain_graph(stone))
    for s in range(8):
        turned = layer(transform(field, s), chain_graph(transform(stone, s)))
        expect(torch.allclose(turned, transform(base, s), atol=1e-5), f"not equivariant under symmetry {s}")
        expect(torch.equal(q_eyeish(transform(stone, s)), transform(q_eyeish(stone), s)),
               f"q_eyeish changes under symmetry {s}")


def check_batches_and_sizes(raw):
    stone = raw[:32, 0]
    together = chain_graph(stone)
    size, libs = counts(stone, together)
    for i in range(len(stone)):
        s, l = counts(stone[i:i + 1], chain_graph(stone[i:i + 1]))
        expect(torch.equal(s[0], size[i]) and torch.equal(l[0], libs[i]), "a position depends on its batch")
    for n in (5, 9, 13, 19):
        random = torch.randint(0, 3, (8, n, n))
        graph = chain_graph(random)
        expect(int(graph.chain_size.sum()) == int((random > 0).sum()), f"stones lost at size {n}")
        expect(q_eyeish(random).shape == (8, 2, n, n), f"bad q_eyeish shape at size {n}")


@torch.no_grad()
def check_compatibility(raw, glob):
    """Old networks load unchanged, and a new layer starts as the identity."""
    path = ROOT / "runs/arch_replay/rms_conv2_b6/net.pt"
    baseline = ArchNet(VARIANTS["rms_conv2_b6"])
    baseline.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["ema"])
    baseline.eval()
    chain = ArchNet(VARIANTS["rms_conv2_b6_chain"])
    missing = chain.load_state_dict(baseline.state_dict(), strict=False)
    expect(not missing.unexpected_keys, "unexpected keys")
    expect(all(k.startswith("chains.") for k in missing.missing_keys), "only chain weights may be new")
    chain.eval()
    p0, o0 = baseline(raw, glob)
    p1, o1 = chain(raw, glob)
    expect(torch.equal(p0, p1) and torch.equal(o0, o1), "a fresh chain layer changed the output")


def check_training(variant, raw, glob, rows):
    model = ArchNet(VARIANTS[variant])
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    visits = torch.from_numpy(np.array(rows["visits"]).astype(np.float32))
    target = visits / visits.sum(1, keepdim=True).clamp_min(1)
    own = torch.from_numpy(rows["ownership"].astype(np.float32)).flatten(1)
    for step in range(3):
        policy, ownership = model(raw, glob)
        loss = -(target * F.log_softmax(policy, 1)).sum(1).mean()
        loss = loss + 1.5 * F.binary_cross_entropy_with_logits(2 * ownership, (1 + own) / 2)
        expect(torch.isfinite(loss), f"{variant}: non-finite loss")
        optimizer.zero_grad()
        loss.backward()
        if step == 1 and model.chains:
            moved = [float(layer.to_stones.weight.grad.abs().max()) for layer in model.chains.values()]
            expect(all(g > 0 for g in moved), f"{variant}: a chain layer receives no gradient")
        optimizer.step()


@torch.no_grad()
def timing(raw, glob):
    results = {}
    for name in ("rms_conv2_b6", "rms_conv2_b6_eyeish", "rms_conv2_b6_chain", "rms_conv2_b6_chain_eyeish"):
        model = copy.deepcopy(ArchNet(VARIANTS[name])).eval()
        model(raw, glob)
        started = time.perf_counter()
        for _ in range(5):
            model(raw, glob)
        results[name] = (time.perf_counter() - started) / 5
    started = time.perf_counter()
    for _ in range(20):
        chain_graph(raw[:, 0])
    return results, (time.perf_counter() - started) / 20


def main():
    check_eyeish()
    check_graph_by_hand()
    check_counts_eyes()
    print("hand-built boards: ok", flush=True)

    rows = load_real(4000)
    print(f"engine agreement: ok on {check_against_engine(rows):,} stones in {len(rows):,} real positions", flush=True)

    rng = np.random.default_rng(1)
    sample = rows[rng.choice(len(rows), 256, replace=False)]
    raw = torch.from_numpy(np.array(sample["raw"]))
    glob = torch.from_numpy(sample["prev_pass"].astype(np.float32))[:, None]
    check_symmetry(raw.long())
    print("board symmetries: ok", flush=True)
    check_batches_and_sizes(raw.long())
    print("batch independence and board sizes 5, 9, 13, 19: ok", flush=True)
    check_compatibility(raw, glob)
    print("existing network loads, and a fresh chain layer leaves its output unchanged: ok", flush=True)
    for variant in ("rms_conv2_b6_chain", "rms_conv2_b6_eyeish", "rms_conv2_b6_chain_eyeish"):
        check_training(variant, raw, glob, sample)
    print("training steps with gradients through the chain layers: ok", flush=True)

    for name in ("rms_conv2_b6", "rms_conv2_b6_chain", "rms_conv2_b6_eyeish", "rms_conv2_b6_chain_eyeish"):
        cfg = VARIANTS[name]
        count = sum(p.numel() for p in ArchNet(cfg).parameters())
        print(f"{name}: {count:,} parameters, at most {cfg.trunk_macs():,} trunk MACs per point")
    times, graph_time = timing(raw, glob)
    base = times["rms_conv2_b6"]
    for name, seconds in times.items():
        print(f"{name}: {1000 * seconds:.1f} ms per 256 positions on CPU ({100 * (seconds / base - 1):+.1f}%)")
    print(f"building the chain graph: {1000 * graph_time:.2f} ms per 256 positions")
    print("all checks passed")


if __name__ == "__main__":
    main()
