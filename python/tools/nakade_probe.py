#!/usr/bin/env python
"""Tests whether a network knows which eye shapes live and which die.

Each position has a White group whose only liberties form one eye space of a given shape, on the
bottom edge. A solid Black wall surrounds it, and Black owns the rest of the board with several
eyes, so only the White group's status is in question. Each shape is tried with Black (the
attacker) to move and with White (the defender) to move. The report shows the network's raw
ownership of the White group, from White's side (+1 alive, -1 dead), against the right answer,
and the policy's weight on the vital point.

  python python/tools/nakade_probe.py runs/main/latest.pt [more checkpoints...]
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from gonet.arch import VARIANTS, ArchNet  # noqa: E402

N = 9
COLS = "ABCDEFGHJ"
EMPTY, BLACK, WHITE = 0, 1, 2

# Eye spaces as (column, row) offsets, row 0 on the edge. "vital" is the killing and living point.
# status: "kill" = dead if Black moves first, alive if White does; "dead" and "alive" either way.
SHAPES = {
    "straight three": ([(0, 0), (1, 0), (2, 0)], (1, 0), "kill"),
    "bent three": ([(0, 0), (1, 0), (1, 1)], (1, 0), "kill"),
    "pyramid four": ([(0, 0), (1, 0), (2, 0), (1, 1)], (1, 0), "kill"),
    "bulky five": ([(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)], (1, 0), "kill"),
    "crossed five": ([(1, 0), (0, 1), (1, 1), (2, 1), (1, 2)], (1, 1), "kill"),
    "rabbity six": ([(1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (2, 2)], (1, 1), "kill"),
    "square four": ([(0, 0), (1, 0), (0, 1), (1, 1)], None, "dead"),
    "straight four": ([(0, 0), (1, 0), (2, 0), (3, 0)], None, "alive"),
    "bent four": ([(0, 0), (1, 0), (2, 0), (2, 1)], None, "alive"),
    "two eyes": ([(0, 0), (2, 0)], None, "alive"),
}


def neighbors(x, y):
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        if 0 <= x + dx < N and 0 <= y + dy < N:
            yield x + dx, y + dy


def ring(points):
    """Points within one step, diagonals included, that are not in points."""
    out = set()
    for x, y in points:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                q = (x + dx, y + dy)
                if 0 <= q[0] < N and 0 <= q[1] < N and q not in points:
                    out.add(q)
    return out


def chain(board, x, y):
    color, stones, libs, todo = board[y][x], {(x, y)}, set(), [(x, y)]
    while todo:
        for q in neighbors(*todo.pop()):
            c = board[q[1]][q[0]]
            if c == EMPTY:
                libs.add(q)
            elif c == color and q not in stones:
                stones.add(q)
                todo.append(q)
    return stones, libs


def build(shape):
    """Board (rows from the top) with the eye space on the bottom edge, centred."""
    offsets = shape[0]
    width = max(dx for dx, _ in offsets) + 1
    x0 = (N - width) // 2
    eye = {(x0 + dx, N - 1 - dy) for dx, dy in offsets}
    white = ring(eye)
    black_wall = ring(eye | white)
    board = [[BLACK] * N for _ in range(N)]
    for x, y in eye:
        board[y][x] = EMPTY
    for x, y in white:
        board[y][x] = WHITE
    # Black eyes: isolated empty points away from the White group.
    near_white = ring(white | eye) | white | eye
    eyes = 0
    for y in range(N):
        for x in range(N):
            if (x + 2 * y) % 5 == 0 and (x, y) not in near_white and (x, y) not in black_wall \
                    and all(board[q[1]][q[0]] == BLACK for q in neighbors(x, y)):
                board[y][x] = EMPTY
                eyes += 1
    whites = {(x, y) for y in range(N) for x in range(N) if board[y][x] == WHITE}
    stones, libs = chain(board, *next(iter(whites)))
    assert stones == whites and libs and libs <= eye, "the White group must be one chain living off the eye space"
    blacks = {(x, y) for y in range(N) for x in range(N) if board[y][x] == BLACK}
    bstones, blibs = chain(board, *next(iter(blacks)))
    assert bstones == blacks and eyes >= 2, "Black must be one chain with at least two eyes"
    vital = None if shape[1] is None else (x0 + shape[1][0], N - 1 - shape[1][1])
    return board, whites, vital


def raw_planes(board, me):
    raw = torch.zeros(4, N, N, dtype=torch.int16)
    for y in range(N):
        for x in range(N):
            c = board[y][x]
            if c:
                stones, libs = chain(board, x, y)
                raw[0, y, x] = 1 if c == me else 2
                raw[1, y, x] = len(libs)
                raw[2, y, x] = len(stones)
    return raw


@torch.no_grad()
def evaluate(model, raw):
    """Policy and ownership (mover's side) averaged over the 8 symmetries."""
    batch = []
    for s in range(8):
        t = torch.rot90(raw, s % 4, (1, 2))
        batch.append(torch.flip(t, (2,)) if s >= 4 else t)
    p, own = model(torch.stack(batch), torch.zeros(8, 1))
    grid = p.softmax(1)[:, :81].view(8, N, N)
    own = torch.tanh(own).view(8, N, N)
    pass_p = p.softmax(1)[:, 81].mean().item()
    back_p, back_o = [], []
    for s in range(8):
        g, o = grid[s], own[s]
        if s >= 4:
            g, o = torch.flip(g, (1,)), torch.flip(o, (1,))
        back_p.append(torch.rot90(g, -(s % 4), (0, 1)))
        back_o.append(torch.rot90(o, -(s % 4), (0, 1)))
    return torch.stack(back_p).mean(0), pass_p, torch.stack(back_o).mean(0)


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    variant = ckpt.get("variant") or ckpt.get("state", {}).get("variant")
    model = ArchNet(VARIANTS[variant]).eval()
    model.load_state_dict(ckpt["ema"])
    return model, variant


def vertex(point):
    return f"{COLS[point[0]]}{N - point[1]}"


def main():
    for path in sys.argv[1:]:
        model, variant = load(path)
        print(f"\n{path} ({variant})")
        print(f"{'shape':15} {'to move':8} {'answer':6} {'White own':>9}  {'ok':3} {'vital p':>8}  top moves")
        right = total = 0
        for name, shape in SHAPES.items():
            board, whites, vital = build(shape)
            for mover in (BLACK, WHITE):
                status = shape[2]
                alive = status == "alive" or (status == "kill" and mover == WHITE)
                policy, pass_p, own = evaluate(model, raw_planes(board, mover))
                white_own = sum(own[y, x].item() for x, y in whites) / len(whites)
                if mover == BLACK:
                    white_own = -white_own
                ok = (white_own > 0) == alive
                right += ok
                total += 1
                moves = sorted(((policy[y, x].item(), (x, y)) for y in range(N) for x in range(N)
                                if board[y][x] == EMPTY), reverse=True)[:3]
                top = " ".join(f"{vertex(q)} {p:.2f}" for p, q in moves) + f" pass {pass_p:.2f}"
                vital_p = f"{policy[vital[1], vital[0]].item():.3f}" if vital else "-"
                print(f"{name:15} {'Black' if mover == BLACK else 'White':8} {'alive' if alive else 'dead':6} "
                      f"{white_own:+9.2f}  {'yes' if ok else 'NO':3} {vital_p:>8}  {top}")
        print(f"ownership right in {right} of {total}")


if __name__ == "__main__":
    main()
