from __future__ import annotations

import hashlib
import random

import numpy as np


def derive_seed(base: int, *tokens: object) -> int:
    h = hashlib.blake2b(digest_size=8)
    h.update(str(int(base)).encode())
    for t in tokens:
        h.update(b"\x1f")
        h.update(str(t).encode())
    return int.from_bytes(h.digest(), "big") & 0x7FFFFFFF


def rng_from(seed: int | np.random.Generator | None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
