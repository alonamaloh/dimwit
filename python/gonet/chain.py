"""Chains, their liberties, and eye-like points for a batch of positions.

Stones are given as [B,N,N] with 0 empty, 1 own, 2 opponent. Points are numbered across
the whole batch in row-major order, so point b*N*N + y*N + x is (x, y) of position b.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class ChainGraph:
    stones: torch.Tensor  # [S] point of each stone.
    stone_chain: torch.Tensor  # [S] chain of each stone.
    edge_point: torch.Tensor  # [E] liberty point, once per (chain, liberty) pair.
    edge_chain: torch.Tensor  # [E] chain owning that liberty.
    chain_size: torch.Tensor  # [K] stones per chain.
    chain_count: int


def _connected(flat, grid):
    """Labels each point with the lowest point connected to it through stones of one color."""
    a = torch.cat([grid[:, :, :-1].flatten(), grid[:, :-1, :].flatten()])
    b = torch.cat([grid[:, :, 1:].flatten(), grid[:, 1:, :].flatten()])
    same = (flat[a] == flat[b]) & (flat[a] > 0)
    a, b = a[same], b[same]
    parent = torch.arange(len(flat), device=flat.device)
    while True:
        low = torch.minimum(parent[a], parent[b])
        hooked = parent.clone()
        for target in (a, b, parent[a], parent[b]):
            hooked.scatter_reduce_(0, target, low, "amin")
        hooked = hooked[hooked]  # Labels only decrease, so this ends at one label per chain.
        if torch.equal(hooked, parent):
            return parent
        parent = hooked


@torch.no_grad()
def chain_graph(stone):
    """Builds the chains of every position in the batch and their exact liberties."""
    count, n = stone.shape[0], stone.shape[-1]
    device = stone.device
    flat = stone.flatten()
    grid = torch.arange(count * n * n, device=device).reshape(count, n, n)
    parent = _connected(flat, grid)

    stones = flat.nonzero().squeeze(1)
    roots = stones[parent[stones] == stones]
    dense = torch.full_like(flat, -1, dtype=torch.long)
    dense[roots] = torch.arange(len(roots), device=device)
    stone_chain = dense[parent[stones]]
    chain_of = torch.full_like(flat, -1, dtype=torch.long)
    chain_of[stones] = stone_chain
    chain_of = chain_of.reshape(count, n, n)

    # The chain beside each point in each direction; -1 for an empty point or off the board.
    north, south, west, east = (torch.full_like(chain_of, -1) for _ in range(4))
    north[:, 1:, :] = chain_of[:, :-1, :]
    south[:, :-1, :] = chain_of[:, 1:, :]
    west[:, :, 1:] = chain_of[:, :, :-1]
    east[:, :, :-1] = chain_of[:, :, 1:]

    empty = stone == 0
    points, chains, earlier = [], [], []
    for side in (north, south, west, east):
        keep = empty & (side >= 0)
        for other in earlier:
            keep = keep & (side != other)  # A chain touching a point twice has one liberty there.
        points.append(grid[keep])
        chains.append(side[keep])
        earlier.append(side)

    size = torch.bincount(stone_chain, minlength=len(roots))
    return ChainGraph(stones, stone_chain, torch.cat(points), torch.cat(chains), size, len(roots))


def q_eyeish(stone):
    """[B,N,N] -> bool [B,2,N,N]: points that look like an eye of the mover and of the opponent.

    The point is empty, every orthogonal neighbor on the board has that color, and at most one
    diagonal has the other color. On the edge or in a corner, no diagonal may have the other color.
    """
    off = -1
    p = F.pad(stone.long(), (1, 1, 1, 1), value=off)
    center = p[:, 1:-1, 1:-1]
    sides = [p[:, :-2, 1:-1], p[:, 2:, 1:-1], p[:, 1:-1, :-2], p[:, 1:-1, 2:]]
    corners = [p[:, :-2, :-2], p[:, :-2, 2:], p[:, 2:, :-2], p[:, 2:, 2:]]
    on_edge = torch.stack([s == off for s in sides]).any(0)
    allowed = (~on_edge).long()

    planes = []
    for color, other in ((1, 2), (2, 1)):
        enclosed = torch.stack([(s == color) | (s == off) for s in sides]).all(0)
        hostile = torch.stack([c == other for c in corners]).sum(0)
        planes.append((center == 0) & enclosed & (hostile <= allowed))
    return torch.stack(planes, dim=1)
