#!/usr/bin/env python
"""Tests whether a network reads ladders.

A White stone sits in a ladder shape near one corner of an otherwise empty board, so the ladder
runs diagonally across it. Variants: no breaker (the ladder works), a White breaker on the
ladder's path (it fails), and a White stone just off the path (it still works). A small ladder
reader checks every answer. Two kinds of positions are shown to the network:

  - White to move with the chain in atari: White's ownership of the chain (+1 escapes, -1 dies)
    and the policy on running away.
  - Black to move just before that atari: the policy on the chasing move.

--steps=K starts K rounds into the ladder, so the chain is bigger and the stakes are higher.

  python python/tools/ladder_probe.py --steps=5 runs/main/latest.pt [more checkpoints...]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "tools"))

from nakade_probe import BLACK, EMPTY, N, WHITE, chain, evaluate, load, neighbors, raw_planes, vertex  # noqa: E402


def point(name):
    return "ABCDEFGHJ".index(name[0]), N - int(name[1:])


def place(board, color, p):
    """Plays a stone and removes captured opponent chains. Returns the new board."""
    board = [row[:] for row in board]
    board[p[1]][p[0]] = color
    for q in neighbors(*p):
        if board[q[1]][q[0]] == 3 - color:
            stones, libs = chain(board, *q)
            if not libs:
                for x, y in stones:
                    board[y][x] = EMPTY
    return board


def captured(board, target, depth=40):
    """True if the attacker, to move, captures the chain at target by ladder (target has <= 2 libs)."""
    if depth == 0:
        return False
    stones, libs = chain(board, *target)
    if len(libs) == 1:
        return True
    if len(libs) > 2:
        return False
    attacker = 3 - board[target[1]][target[0]]
    for lib in libs:
        after = place(board, attacker, lib)
        _, own_libs = chain(after, *lib)
        if len(own_libs) == 0:
            continue
        if not escapes(after, target, depth - 1):
            return True
    return False


def escapes(board, target, depth):
    """True if the defender, to move with target in atari, saves it."""
    stones, libs = chain(board, *target)
    if len(libs) >= 2:
        return True
    defender = board[target[1]][target[0]]
    options = list(libs)
    # Capturing an attacker chain in atari next to the target also gains liberties.
    for s in stones:
        for q in neighbors(*s):
            if board[q[1]][q[0]] == 3 - defender:
                astones, alibs = chain(board, *q)
                if len(alibs) == 1:
                    options.append(next(iter(alibs)))
    for move in options:
        after = place(board, defender, move)
        _, new_libs = chain(after, *target)
        if len(new_libs) >= 3:
            return True
        if len(new_libs) == 2 and not captured(after, target, depth):
            return True
    return False


# White stone C7 in a ladder shape: Black above it (C8, D8) and to its left (B7).
SHAPE = {"white": ["C7"], "black": ["C8", "D8", "B7"]}
START = "C6"  # Black's atari that starts the ladder; White's only escape is then D7.
RUN = "D7"


def base():
    board = [[EMPTY] * N for _ in range(N)]
    for name in SHAPE["black"]:
        board = place(board, BLACK, point(name))
    for name in SHAPE["white"]:
        board = place(board, WHITE, point(name))
    return board


def ladder_path(board, target):
    """Points the defender runs through when it keeps extending and the attacker keeps chasing."""
    path = []
    for _ in range(30):
        _, libs = chain(board, *target)
        if len(libs) != 1:
            break
        move = next(iter(libs))
        path.append(move)
        board = place(board, WHITE, move)
        _, libs = chain(board, *target)
        if len(libs) != 2:
            break
        for lib in sorted(libs):
            after = place(board, BLACK, lib)
            if not escapes(after, target, 30):
                board = after
                break
        else:
            break
    return path


def advance(board, target, steps):
    """Plays `steps` rounds of White running and Black chasing along the working ladder.

    Returns (White to move with the chain in atari, Black to move just before that atari,
    Black's chasing move, White's running move)."""
    before, chase = None, None
    for _ in range(steps):
        _, libs = chain(board, *target)
        board = place(board, WHITE, next(iter(libs)))
        _, libs = chain(board, *target)
        before = board
        for lib in sorted(libs):
            after = place(board, BLACK, lib)
            if not escapes(after, target, 40):
                board, chase = after, lib
                break
    _, libs = chain(board, *target)
    return board, before, chase, next(iter(libs))


def variants(steps):
    start = place(base(), BLACK, point(START))
    target = point("C7")
    path = ladder_path(start, target)
    board, before, chase, run = advance(start, target, steps)
    remaining = path[steps:]
    cases = [("no breaker", board, before)]
    # A White breaker on each later point of the path, from the run's neighbour to the far edge.
    for step, p in enumerate(remaining[1:-1], start=2):
        cases.append((f"breaker {vertex(p)} ({step} ahead)", place(board, WHITE, p), place(before, WHITE, p)))
    far = remaining[-2]
    for dx, dy in ((-1, -1), (1, 1), (-2, 0), (0, -2), (-1, 1), (1, -1)):
        q = (far[0] + dx, far[1] + dy)
        if 0 <= q[0] < N and 0 <= q[1] < N and q not in path and board[q[1]][q[0]] == EMPTY:
            trial = place(board, WHITE, q)
            if not escapes(trial, target, 40):
                cases.append((f"off-path stone {vertex(q)}", trial, place(before, WHITE, q)))
                break
    return target, path, chase, run, cases


def show(board):
    for y in range(N):
        print(f"  {N - y} " + " ".join(".XO"[c] for c in board[y]))
    print("    " + " ".join("ABCDEFGHJ"))


def main():
    args = sys.argv[1:]
    steps = 0
    if args and args[0].startswith("--steps="):
        steps = int(args.pop(0).split("=")[1])
    target, path, chase, run, cases = variants(steps)
    print("ladder path when it works:", " ".join(vertex(p) for p in path))
    stones, _ = chain(cases[0][1], *target)
    print(f"after {steps} rounds: White chain of {len(stones)} stones in atari, runs at {vertex(run)}; "
          f"Black's chasing move was {vertex(chase) if chase else START}")
    show(cases[0][1])
    chase = chase or point(START)
    for path_name in args:
        model, variant = load(path_name)
        print(f"\n{path_name} ({variant})")
        print(f"{'position':26} {'ladder':7} {'W own':>6}  {'ok':3} {'p(run)':>7} {'p(chase)':>9}")
        right = 0
        for label, board, before in cases:
            works = not escapes(board, target, 40)
            chain_stones, _ = chain(board, *target)
            policy, _, own = evaluate(model, raw_planes(board, WHITE))
            white_own = sum(own[y, x].item() for x, y in chain_stones) / len(chain_stones)
            run_p = policy[run[1], run[0]].item()
            if steps == 0:
                before = [row[:] for row in board]
                before[chase[1]][chase[0]] = EMPTY
            bpolicy, _, _ = evaluate(model, raw_planes(before, BLACK))
            chase_p = bpolicy[chase[1], chase[0]].item()
            ok = (white_own < 0) == works
            right += ok
            print(f"{label:26} {'works' if works else 'fails':7} {white_own:+6.2f}  {'yes' if ok else 'NO':3} "
                  f"{run_p:7.3f} {chase_p:9.3f}")
        print(f"ownership right in {right} of {len(cases)}")


if __name__ == "__main__":
    main()
