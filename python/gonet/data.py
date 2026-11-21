"""Reader for self-play data files written by src/selfplay/selfplay.cpp."""
import struct
from compression import zstd

import numpy as np

MAGIC = 0x50534F47  # "GOSP"
VERSION = 1


def record_dtype(n):
    area = n * n
    return np.dtype([
        ("game_id", "<u4"),
        ("move_number", "<u2"),
        ("root_visits", "<u2"),
        ("prev_pass", "u1"),
        ("has_policy", "u1"),
        ("capped", "u1"),
        ("reserved", "u1"),
        ("search_score", "<f4"),
        ("raw", "<i2", (4, n, n)),
        ("visits", "<u2", (area + 1,)),  # Pass last.
        ("ownership", "i1", (n, n)),  # +1 mover, -1 opponent, 0 neutral.
    ])


def read_file(path):
    """Returns (board size, structured array of positions)."""
    with open(path, "rb") as f:
        magic, version, n, count, raw_size = struct.unpack("<4IQ", f.read(24))
        if magic != MAGIC or version != VERSION:
            raise ValueError(f"{path}: not a version {VERSION} self-play file")
        payload = zstd.decompress(f.read())
    dtype = record_dtype(n)
    if len(payload) != raw_size or raw_size != count * dtype.itemsize:
        raise ValueError(f"{path}: size mismatch")
    return n, np.frombuffer(payload, dtype=dtype)
