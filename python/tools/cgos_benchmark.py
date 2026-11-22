#!/usr/bin/env python
"""Scores networks on positions from CGOS games against strong opponents.

These games were never used for training, and their final boards were decided by strong
play, so they test life and death in a way self-play data cannot. The first run freezes the
positions in a file, so later runs compare networks on exactly the same set.

Runs on the CPU and only reads networks, so it is safe while the ladder trains.

  python python/tools/cgos_benchmark.py runs/main/nets/net_00205.bin runs/main/nets/net_00230.bin
"""
import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from gonet.arch import VARIANTS, ArchNet  # noqa: E402
from gonet.chain import chain_graph  # noqa: E402
from gonet.model import BN_EPS, Config, Net  # noqa: E402

N = 9
LETTERS = "ABCDEFGHJ"
MIN_RATING = 2700
MIN_PLY = 20  # Earlier positions say little about life and death.
FIGHT_END = 70
NEIGHBORS = [[q for q, ok in ((p - N, p >= N), (p + N, p < N * N - N), (p - 1, p % N > 0), (p + 1, p % N < N - 1)) if ok]
             for p in range(N * N)]


def flood(board, start):
    color = board[start]
    group, stack, seen, free = [], [start], {start}, False
    while stack:
        p = stack.pop()
        group.append(p)
        for q in NEIGHBORS[p]:
            if board[q] == 0:
                free = True
            elif board[q] == color and q not in seen:
                seen.add(q)
                stack.append(q)
    return group, free


def play(board, p, color):
    """The board after the move, or None if the point is taken or the move is suicide."""
    if board[p] != 0:
        return None
    after = list(board)
    after[p] = color
    for q in NEIGHBORS[p]:
        if after[q] == 3 - color:
            group, free = flood(after, q)
            if not free:
                for r in group:
                    after[r] = 0
    return after if flood(after, p)[1] else None


def area_owner(board):
    """1 Black, 2 White, 0 neutral at each point, by Tromp-Taylor area."""
    owner = list(board)
    seen = set()
    for start in range(N * N):
        if board[start] != 0 or start in seen:
            continue
        region, stack, touches = [], [start], set()
        seen.add(start)
        while stack:
            p = stack.pop()
            region.append(p)
            for q in NEIGHBORS[p]:
                if board[q] != 0:
                    touches.add(board[q])
                elif q not in seen:
                    seen.add(q)
                    stack.append(q)
        if len(touches) == 1:
            color = next(iter(touches))
            for p in region:
                owner[p] = color
    return owner


def expected_margin(result):
    if result == "Draw":
        return 0.0
    match = re.fullmatch(r"([BW])\+([0-9.]+)", result or "")
    if not match:
        return None  # Resignation or time: the final board does not show the result.
    return float(match[2]) * (1 if match[1] == "B" else -1)


def read_game(path):
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    head = next(r for r in rows if r["type"] == "game")
    moves = [r for r in rows if r["type"] == "move"]
    result = next((r["result"] for r in reversed(rows) if r["type"] == "result"), None)
    return head, moves, result


def build_positions(directory):
    columns = {k: [] for k in ("stone", "ko", "prev_pass", "ownership", "game", "ply")}
    names = []
    for path in sorted(directory.glob("*.jsonl"), key=lambda p: int(p.stem.rsplit("-", 1)[1])):
        head, moves, result = read_game(path)
        rating = float(str(head.get("opponent_rating", "0")).rstrip("?") or 0)
        margin = expected_margin(result)
        if rating < MIN_RATING or margin is None or head.get("size") != N or not moves:
            continue

        board, seen, frames = [0] * (N * N), {bytes(N * N)}, []
        for i, move in enumerate(moves):
            color = 1 if move["color"] == "B" else 2
            ko = [0] * (N * N)
            for p in range(N * N):
                after = play(board, p, color)
                if after is not None and bytes(after) in seen:
                    ko[p] = 1
            frames.append((list(board), color, ko, i > 0 and moves[i - 1]["move"] == "pass", i))
            if move["move"] != "pass":
                x, y = LETTERS.index(move["move"][0]), N - int(move["move"][1:])
                board = play(board, y * N + x, color)
                if board is None:
                    raise ValueError(f"{path.name}: illegal move {move['move']} at ply {i + 1}")
            logged = [".XO".index(c) for c in move["board"]]
            if logged != board:
                raise ValueError(f"{path.name}: replay differs from the log at ply {i + 1}")
            seen.add(bytes(board))

        owner = area_owner(board)
        actual = sum(o == 1 for o in owner) - sum(o == 2 for o in owner) - float(head.get("komi", 7))
        if abs(actual - margin) > 1e-6:
            raise ValueError(f"{path.name}: final board scores {actual}, result says {margin}")

        game = len(names)
        names.append(f"{path.stem.rsplit('-', 1)[1]}:{head['opponent']}")
        for stones, color, ko, prev_pass, ply in frames:
            if ply < MIN_PLY:
                continue
            relative = [0 if s == 0 else 1 if s == color else 2 for s in stones]
            target = [0 if o == 0 else 1 if o == color else -1 for o in owner]
            columns["stone"].append(relative)
            columns["ko"].append(ko)
            columns["prev_pass"].append(prev_pass)
            columns["ownership"].append(target)
            columns["game"].append(game)
            columns["ply"].append(ply)
    data = {k: np.array(v, dtype=np.int16) for k, v in columns.items()}
    data["stone"] = data["stone"].reshape(-1, N, N)
    data["ko"] = data["ko"].reshape(-1, N, N)
    data["ownership"] = data["ownership"].reshape(-1, N, N)
    data["names"] = np.array(names)
    return data


def raw_planes(stone, ko):
    stone = torch.from_numpy(stone).long()
    graph = chain_graph(stone)
    libs = torch.bincount(graph.edge_chain, minlength=graph.chain_count)
    size = torch.zeros(stone.numel(), dtype=torch.long)
    liberties = torch.zeros(stone.numel(), dtype=torch.long)
    size[graph.stones] = graph.chain_size[graph.stone_chain]
    liberties[graph.stones] = libs[graph.stone_chain]
    return torch.stack([stone, liberties.reshape(stone.shape), size.reshape(stone.shape),
                        torch.from_numpy(ko).long()], 1).to(torch.int16)


@torch.no_grad()
def load_bin(path):
    """Loads an exported network. Its batch norm is already folded into the convolutions."""
    data = path.read_bytes()
    if data[:4] != b"GONN":
        raise ValueError(f"{path}: not a network file")
    version, channels, blocks, gpool, policy, ownership = struct.unpack_from("<6I", data, 4)
    if version != 1:
        raise ValueError(f"{path}: unsupported version {version}")
    at = 28
    mask = struct.unpack_from(f"<{blocks}I", data, at)
    at += 4 * blocks
    count = struct.unpack_from("<I", data, at)[0]
    at += 4
    tensors = {}
    for _ in range(count):
        length = struct.unpack_from("<I", data, at)[0]
        at += 4
        name = data[at:at + length].decode()
        at += length
        dim = struct.unpack_from("<I", data, at)[0]
        at += 4
        shape = struct.unpack_from(f"<{dim}I", data, at)
        at += 4 * dim
        size = int(np.prod(shape))
        tensors[name] = torch.from_numpy(np.frombuffer(data, "<f4", size, at).copy()).reshape(shape)
        at += 4 * size

    gpool_blocks = tuple(i for i, used in enumerate(mask) if used)
    model = Net(Config(channels=channels, blocks=blocks, gpool_blocks=gpool_blocks, gpool_channels=gpool,
                       policy_channels=policy, ownership_channels=ownership))

    def conv(module, name):
        module.conv.weight.copy_(tensors[name + ".w"].permute(0, 3, 1, 2))
        module.bn.weight.fill_(1)
        module.bn.bias.copy_(tensors[name + ".b"])
        module.bn.running_mean.zero_()
        module.bn.running_var.fill_(1 - BN_EPS)

    def linear(module, name):
        module.weight.copy_(tensors[name + ".w"])
        if module.bias is not None:
            module.bias.copy_(tensors[name + ".b"])

    def out(module, name):
        module.weight.copy_(tensors[name + ".w"].reshape(module.weight.shape))
        module.bias.copy_(tensors[name + ".b"].reshape(module.bias.shape))

    conv(model.stem, "stem")
    linear(model.stem_global, "stem.global")
    for i, block in enumerate(model.blocks):
        conv(block.conv1, f"block{i}.conv1")
        conv(block.conv2, f"block{i}.conv2")
        if block.gpool is not None:
            linear(block.gpool, f"block{i}.gpool")
    conv(model.head, "head")
    linear(model.policy_global, "policy.global")
    out(model.policy_out, "policy.out")
    out(model.ownership_out, "ownership.out")
    return model.eval()


def load_net(path):
    if path.suffix == ".bin":
        return load_bin(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ArchNet(VARIANTS[ckpt["variant"]])
    model.load_state_dict(ckpt["ema"])
    return model.eval()


@torch.no_grad()
def score(model, data):
    stone, ko = data["stone"], data["ko"]
    own = torch.from_numpy(data["ownership"].astype(np.float32)).flatten(1)
    glob = torch.from_numpy(data["prev_pass"].astype(np.float32))[:, None]
    logits = []
    for start in range(0, len(stone), 256):
        raw = raw_planes(stone[start:start + 256], ko[start:start + 256])
        logits.append(model(raw, glob[start:start + 256])[1])
    logits = torch.cat(logits)
    value = torch.tanh(logits)
    ce = F.binary_cross_entropy_with_logits(2 * logits, (1 + own) / 2, reduction="none")
    flat = torch.from_numpy(stone.astype(np.int64)).flatten(1)
    sign = (flat == 1).float() - (flat == 2).float()
    dead = (flat > 0) & (own == -sign)
    alive = (flat > 0) & (own == sign)
    ply = torch.from_numpy(data["ply"].astype(np.int64))
    fight = ply < FIGHT_END
    games = torch.from_numpy(data["game"].astype(np.int64))
    per_game = [float(ce[games == g].mean()) for g in range(len(data["names"]))]
    return {
        "ownership_ce": float(ce.mean()),
        "fight_ce": float(ce[fight].mean()),
        "dead_stone_prob": float(((1 - sign * value) / 2)[dead].mean()),
        "live_stone_prob": float(((1 + sign * value) / 2)[alive].mean()),
        "fight_dead_stone_prob": float(((1 - sign * value) / 2)[dead & fight[:, None]].mean()),
        "score_rmse": float((value.sum(1) - own.sum(1)).square().mean().sqrt()),
        "per_game": per_game,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("nets", nargs="+", type=Path, help="exported .bin networks or arch_replay net.pt files")
    parser.add_argument("--games", type=Path, default=ROOT / "external/cgos-k20p/analysis")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/benchmark")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    args.out.mkdir(parents=True, exist_ok=True)
    frozen = args.out / "cgos_positions.npz"
    if not frozen.exists():
        np.savez_compressed(frozen, **build_positions(args.games))
    with np.load(frozen) as stored:
        data = {k: stored[k] for k in stored.files}
    print(f"{len(data['stone']):,} positions from {len(data['names'])} games against opponents rated {MIN_RATING}+", flush=True)

    reference = None
    print("network: ownership loss (fight), P(dead stones die) (fight), P(live stones live), score RMSE, loss vs first")
    with open(args.out / "cgos_scores.jsonl", "a") as log:
        for path in args.nets:
            result = score(load_net(path), data)
            per_game = np.array(result["per_game"])
            if reference is None:
                reference = per_game
            change = per_game - reference
            se = change.std(ddof=1) / np.sqrt(len(change)) if np.any(change) else 0.0
            print(f"{path.parent.name}/{path.name}: {result['ownership_ce']:.4f} ({result['fight_ce']:.4f}), "
                  f"{result['dead_stone_prob']:.3f} ({result['fight_dead_stone_prob']:.3f}), "
                  f"{result['live_stone_prob']:.3f}, {result['score_rmse']:.2f}, "
                  f"{change.mean():+.4f} +/- {se:.4f}", flush=True)
            log.write(json.dumps({"net": str(path), **result}) + "\n")


if __name__ == "__main__":
    main()
