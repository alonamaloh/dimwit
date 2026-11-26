"""Faster training batches: symmetries by one gather per tensor, and rows prepared ahead of time.

train.to_aux_batch applies the 8 symmetries with about a hundred small GPU operations per batch.
to_aux_batch here gives each row a random symmetry through a precomputed index map, so each
tensor needs one gather. Prefetcher reads and pins the next batches in background threads
while the GPU trains on the current one.
"""
import queue
import threading

import numpy as np
import torch

N = 9


def symmetry_maps(n=N):
    """(8, n*n) index maps: transformed[p] = original[map[p]], for the ladder's 8 symmetries."""
    base = torch.arange(n * n).view(n, n)
    maps = []
    for s in range(8):
        part = base
        if s & 4:
            part = part.transpose(-1, -2)
        if s & 1:
            part = part.flip(-1)
        if s & 2:
            part = part.flip(-2)
        maps.append(part.reshape(-1))
    return torch.stack(maps)


_MAPS = {}


def maps_on(device):
    if device not in _MAPS:
        _MAPS[device] = symmetry_maps().to(device)
    return _MAPS[device]


def to_aux_batch(raw, visits, ownership, prev_pass, reply, device, augment):
    """Same outputs as train.to_aux_batch, from numpy arrays or (pinned) CPU tensors."""
    def put(x, dtype=None):
        t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(x))
        t = t.to(device, non_blocking=True)
        return t if dtype is None else t.to(dtype)

    raw = put(raw)
    visits = put(visits, torch.float32)
    reply = put(reply, torch.float32)
    own = put(ownership, torch.float32)
    glob = put(prev_pass, torch.float32)[:, None]
    policy = visits / visits.sum(1, keepdim=True)
    has_reply = reply.sum(1) > 0
    reply = reply / reply.sum(1, keepdim=True).clamp_min(1)
    own = own.reshape(len(own), -1)
    if augment:
        b = len(raw)
        index = maps_on(raw.device)[torch.randint(0, 8, (b,), device=raw.device)]  # (b, 81)
        planes = raw.shape[1]
        raw = torch.gather(raw.reshape(b, planes, -1), 2, index[:, None, :].expand(b, planes, -1)).view_as(raw)
        policy = torch.cat([torch.gather(policy[:, :-1], 1, index), policy[:, -1:]], 1)
        reply = torch.cat([torch.gather(reply[:, :-1], 1, index), reply[:, -1:]], 1)
        own = torch.gather(own, 1, index)
    return raw, glob, policy, own, reply, has_reply


class Prefetcher:
    """Wraps a sampler's take(count): background threads keep a few pinned batches ready."""

    def __init__(self, sampler, count, depth=4, threads=2):
        self.sampler, self.count = sampler, count
        self.queue = queue.Queue(maxsize=depth)
        self.lock = threading.Lock()
        self.stop = False
        self.threads = [threading.Thread(target=self.work, daemon=True) for _ in range(threads)]
        for t in self.threads:
            t.start()

    def work(self):
        while not self.stop:
            with self.lock:  # The sampler's order and position are shared state.
                index = self.sampler.next_index(self.count)
            arrays = self.sampler.gather(index)
            batch = tuple(torch.from_numpy(a).pin_memory() for a in arrays)
            self.queue.put(batch)

    def sample_with_reply(self, count, window, rng):
        return self.queue.get()
