"""Capturing-race counts for the network's input (src/go/race.h; the user's idea, 2026-12-10).

Computed by the engine's own C++ (the dimwit_race CMake target, a small shared library loaded with ctypes), so
training and the engine see the same counts. Planes, per chain (written on its stones; empty points 0):
  0-2 liberties at distance 1, 2, 3+ from the nearest enemy stone (the shortest path through empty points);
  3-5 second-order liberties (empty points next to a liberty, not liberties themselves), same classes;
  6   protected liberties (an enemy stone there would capture nothing and have at most one liberty);
  7   the fewest liberties among the enemy chains touching the chain.
The network sees each count one-hot for 1, 2, 3 and 4+, plus log1p(count)/2: ENCODED planes in all.
(Version 2, 2026-12-10: path distance and log1p; version 1, used by runs/race_replay/race, had Manhattan distance
and sqrt(count)/8.)
"""
import ctypes
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PLANES = 8
PER_PLANE = 5
ENCODED = PLANES * PER_PLANE
_lib = None


def _load():
    global _lib
    if _lib is None:
        candidates = [os.environ.get("DIMWIT_RACE_LIB")]
        candidates += [str(ROOT / d / "libdimwit_race.so") for d in ("build-race", "build")]
        path = next((c for c in candidates if c and Path(c).exists()), None)
        if path is None:
            raise FileNotFoundError("libdimwit_race.so not found: build the dimwit_race CMake target")
        lib = ctypes.CDLL(path)
        lib.dimwit_race_planes.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.dimwit_race_planes.restype = ctypes.c_int
        lib.dimwit_race_plane_count.restype = ctypes.c_int
        assert lib.dimwit_race_plane_count() == PLANES
        _lib = lib
    return _lib


def race_counts(raw):
    """int16 [B, planes, N, N], plane 0 the stones (0 empty, 1 to move, 2 opponent) -> int16 [B, PLANES, N, N]."""
    raw = np.ascontiguousarray(raw, dtype=np.int16)
    b, planes, n, _ = raw.shape
    out = np.zeros((b, PLANES, n, n), np.int16)
    status = _load().dimwit_race_planes(raw.ctypes.data, b, planes, n, out.ctypes.data)
    if status != 0:
        raise ValueError(f"the race counter rejected the positions (status {status})")
    return out


def race_features(raw):
    """[B, ENCODED, N, N] float planes from the stones of raw (a torch tensor on any device)."""
    counts = torch.from_numpy(race_counts(raw[:, :1].cpu().numpy())).to(raw.device)
    planes = []
    for k in range(PLANES):
        c = counts[:, k]
        planes += [c == 1, c == 2, c == 3, c >= 4, torch.log1p(c.float()) / 2]
    return torch.stack([p.float() for p in planes], 1)
