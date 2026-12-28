"""Fast self-checks that need no dataset: weight counts, exactness on generated mazes, dense == window attention."""

from __future__ import annotations

import numpy as np

import maze_wsp as mw


def check_counts() -> None:
    W = mw.build_weights()
    assert sum(v.size for v in W.values()) == 19_936
    assert sum(int((v != 0).sum()) for v in W.values()) == 922
    assert W["W1"].shape[1] == 86


def check_generated_mazes(n: int = 40, side: int = 16) -> None:
    W = mw.build_weights()
    rng = np.random.default_rng(1)
    grids = np.stack([mw.generate(side, 0.37, rng) for _ in range(n)])
    h, fixed_at, _ = mw.run(W, grids, 2 * side * side)
    assert (fixed_at >= 0).all(), "a maze never reached a fixed point"
    for g, p in zip(grids, mw.readout(W, h), strict=True):
        ref, _ = mw.reference(g)
        assert (p == ref).all(), "transformer path differs from the reference BFS"


def check_dense_equals_window(side: int = 12) -> None:
    W = mw.build_weights()
    ids = mw.generate(side, 0.37, np.random.default_rng(2))[None]
    hd, hl = mw.embed(W, ids), mw.embed(W, ids)
    for _ in range(2 * side * side):
        hd, hl = mw.block(W, hd, mw.attn_dense), mw.block(W, hl, mw.attn_local)
        assert np.array_equal(hd, hl), "window attention diverged from full attention"


def check_extra_loops(side: int = 12) -> None:
    W = mw.build_weights()
    ids = mw.generate(side, 0.37, np.random.default_rng(3))[None]
    R = 2 * side * side
    _, _, snaps = mw.run(W, ids, 4 * R, stop_when_fixed=False, snapshots=(R, 2 * R, 4 * R))
    assert np.array_equal(snaps[R], snaps[2 * R]) and np.array_equal(snaps[R], snaps[4 * R])


if __name__ == "__main__":
    for fn in (check_counts, check_generated_mazes, check_dense_equals_window, check_extra_loops):
        fn()
        print(f"ok  {fn.__name__}")
