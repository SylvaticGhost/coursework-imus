"""Independent random streams for the input processes (section 4.2, common random numbers).

Every random component of the inputs has its own NumPy PCG64 stream. The stream of a component
depends only on (base_seed, replication, component name), so changing a parameter of one stage
(e.g. p_insp, or the X2 sea shift) does not shift the variates of the others, and push and pull
see identical inputs within a replication.
"""

from __future__ import annotations

import numpy as np

# Order must NOT change: the index is part of the spawn key. Append new streams at the end only.
STREAMS: dict[str, int] = {
    "demand_0": 0,
    "demand_1": 1,
    "demand_2": 2,
    "demand_3": 3,
    "L_prod": 4,
    "L_sea": 5,
    "L_cust_base": 6,
    "insp_flag": 7,
    "L_insp": 8,
    "L_r": 9,
    "init": 10,
}


def demand_stream(i: int) -> str:
    """Stream name of the daily demand of region i (0-based)."""
    return f"demand_{i}"


class Streams:
    """Cached PCG64 generators of one replication, keyed by stream name."""

    def __init__(self, base_seed: int, rep: int) -> None:
        self.base_seed = base_seed
        self.rep = rep
        self._cache: dict[str, np.random.Generator] = {}

    def __getitem__(self, name: str) -> np.random.Generator:
        gen = self._cache.get(name)
        if gen is None:
            if name not in STREAMS:
                raise KeyError(f"unknown random stream {name!r}; add it to the end of STREAMS")
            seq = np.random.SeedSequence(self.base_seed, spawn_key=(self.rep, STREAMS[name]))
            gen = np.random.Generator(np.random.PCG64(seq))
            self._cache[name] = gen
        return gen
