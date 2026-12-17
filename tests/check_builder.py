"""Run with CuPy on CUDA. Pass the original .cu path to compare before and after."""
from pathlib import Path
import sys

import cupy as cp
import numpy as np


def check(path, fixed):
    module = cp.RawModule(code=Path(path).read_text())
    hh = module.get_function("ctx_hh_update125")
    add = module.get_function("sdm_add_tier125")
    for n in (200, 251, 40000):
        tokens = cp.full(n + 2, 42, cp.uint32)
        slots = cp.zeros((2, 8), cp.uint32)
        tags = cp.zeros(2, cp.uint32)
        totals = cp.zeros_like(tags)
        args = tuple(map(np.uint32, (n + 2, 1, 8, 1)))
        hh((16,), (128,), (tokens, slots, tags, totals, *args))
        value, total = int(slots.max()), int(totals.max())
        print(path, n, "token", value >> 8, "count", value & 255, "total", total, flush=True)
        if fixed:
            expected = n if n <= 250 else 126 + (n - 251) % 125
            assert value >> 8 == 42 and (value & 255) == total == expected
            assert int(cp.count_nonzero(slots)) == 1

    def accumulate(count):
        acc = cp.full(16, 0x80008000, cp.uint32)
        groups = cp.zeros(1, cp.uint32)
        args = tuple(map(np.uint32, (count + 2, 0, 16, 16, 0)))
        add((16,), (128,), (tokens, acc, groups, *args))
        assert int(groups[0]) == count
        return acc.get().view(np.uint16).astype(np.int32)

    direction = accumulate(1) - 32768
    assert set(direction) == {-1, 1}
    for count in (200, 32768, 40000):
        mismatches = np.count_nonzero(accumulate(count) != np.clip(32768 + count * direction, 0, 65535))
        print(count, "incorrect lanes", mismatches, flush=True)
        if fixed:
            assert mismatches == 0


if __name__ == "__main__":
    if len(sys.argv) == 2:
        check(sys.argv[1], False)
    check(Path(__file__).resolve().parents[1] / "axiom0/kernels/axiom0_kernels_9g.cu", True)
