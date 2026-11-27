"""The network's ladder plane, computed by the engine's own reader (src/go/ladder.cpp).

The reader is a small shared library (the dimwit_ladder CMake target), loaded with ctypes, so
training sees exactly the codes the engine computes during search. Codes, for the player to move:
1 my chain in atari that cannot escape, 2 their two-liberty chain that a ladder I start captures,
3 my two-liberty chain that a ladder they started would capture, 4 an empty point that starts
such a working ladder for me, 5 their chain in atari that could not escape even moving first.
"""
import ctypes
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CODES = 5
_lib = None


def _load():
    global _lib
    if _lib is None:
        candidates = [os.environ.get("DIMWIT_LADDER_LIB")]
        candidates += [str(ROOT / d / "libdimwit_ladder.so") for d in ("build", "build-ladder")]
        path = next((c for c in candidates if c and Path(c).exists()), None)
        if path is None:
            raise FileNotFoundError("libdimwit_ladder.so not found: build the dimwit_ladder CMake target")
        lib = ctypes.CDLL(path)
        lib.dimwit_ladder_planes.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                             ctypes.c_void_p]
        lib.dimwit_ladder_planes.restype = ctypes.c_int
        _lib = lib
    return _lib


def ladder_codes(raw):
    """int16 [B, planes, N, N], plane 0 the stones (0 empty, 1 to move, 2 opponent) -> int16 [B, N, N]."""
    raw = np.ascontiguousarray(raw, dtype=np.int16)
    b, planes, n, _ = raw.shape
    out = np.zeros((b, n, n), np.int16)
    status = _load().dimwit_ladder_planes(raw.ctypes.data, b, planes, n, out.ctypes.data)
    if status != 0:
        raise ValueError(f"the ladder reader rejected the positions (status {status})")
    return out
