"""Reproduction of the written maze transformer of Looped Weight-Space Programming (arXiv 2612.41432).

Every weight is set by a formula from Appendix B. The forward pass is generic: embed, loop the same
block (attention then ReLU MLP, no norm), linear readout. No maze logic runs at inference.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DATA = HERE / "data"
CHARS = "# SGo"
D_MODEL, N_HEADS, D_HEAD = 35, 4, 8
SCALE = 100.0
ONE, ROW, COL, RR, WALL, START, GOAL = range(7)
M = (7, 8, 9)  # distance to goal mod 3, one-hot
PI = (10, 11, 12, 13)  # pointer toward the goal: down, left, right, up
ON = 14  # path flag
BUF = 15  # 4 heads x 5 copied flags
DIRS = ((1, 0), (0, -1), (0, 1), (-1, 0))  # down, left, right, up
OPP = (3, 2, 1, 0)

Weights = dict[str, np.ndarray]


def buf(head: int, j: int) -> int:
    return BUF + 5 * head + j


def build_weights(max_side: int = 128) -> Weights:
    """Return every tensor of the maze transformer, each set by a closed-form formula."""
    idx = np.arange(max_side, dtype=np.float64)
    E0 = np.zeros((max_side, D_MODEL))
    E0[:, ROW], E0[:, RR] = idx, idx**2
    E1 = np.zeros((max_side, D_MODEL))
    E1[:, COL], E1[:, RR] = idx, idx**2
    E2 = np.zeros((len(CHARS), D_MODEL))
    E2[:, ONE] = 1
    E2[0, WALL] = 1
    E2[2, START] = E2[2, ON] = 1  # path starts at S
    E2[3, GOAL] = E2[3, M[0]] = 1  # wave starts at G with distance 0

    Wq = np.zeros((D_MODEL, 32))
    Wk = np.zeros((D_MODEL, 32))
    Wv = np.zeros((D_MODEL, 32))
    Wo = np.zeros((32, D_MODEL))
    sq = np.sqrt(D_HEAD)  # folded into Wq so the sqrt(d_k) division cancels
    for h, (dr, dc) in enumerate(DIRS):
        o = 8 * h
        # score = 2s (p_c + delta) . p_u - s |p_u|^2 = -s |p_u - (p_c + delta)|^2 + const(c)
        Wq[ROW, o], Wq[ONE, o] = 2 * SCALE * sq, 2 * SCALE * dr * sq
        Wq[COL, o + 1], Wq[ONE, o + 1] = 2 * SCALE * sq, 2 * SCALE * dc * sq
        Wq[ONE, o + 2] = -SCALE * sq
        Wk[ROW, o], Wk[COL, o + 1], Wk[RR, o + 2] = 1, 1, 1
        # copy the neighbor's distance flags, its path flag and its pointer back at this cell
        for j, src in enumerate((M[0], M[1], M[2], ON, PI[OPP[h]])):
            Wv[src, o + j] = 1
            Wo[o + j, buf(h, j)] = 1

    ins: list[dict[int, float]] = []
    bias: list[float] = []
    outs: list[dict[int, float]] = []

    def neuron(coefs: dict[int, float], b: float, out: dict[int, float]) -> None:
        ins.append(coefs)
        bias.append(b)
        outs.append(out)

    def tau(coefs: dict[int, float], b: float, out_dim: int) -> None:
        neuron(coefs, b, {out_dim: 1.0})  # ReLU(z)
        neuron(coefs, b - 1.0, {out_dim: -1.0})  # - ReLU(z - 1)

    def clear(dim: int) -> None:
        neuron({dim: 1.0}, 0.0, {dim: -1.0})
        neuron({dim: -1.0}, 0.0, {dim: 1.0})

    for k in range(3):  # wave, eq. (6)
        coefs = {buf(h, k): 2.0 for h in range(4)}
        coefs.update({WALL: -8.0, M[0]: -8.0, M[1]: -8.0, M[2]: -8.0})
        tau(coefs, -0.5, M[(k + 1) % 3])
    for j in range(4):  # pointers, eq. (7)
        for k in range(3):
            kp = (k - 1) % 3
            coefs = {M[k]: 2.0, buf(j, kp): 2.0}
            coefs.update({buf(i, kp): -2.0 for i in range(j)})
            tau(coefs, -2.5, PI[j])
    for j in range(4):
        clear(PI[j])
    for h in range(4):  # path, eq. (8)
        tau({buf(h, 3): 2.0, buf(h, 4): 2.0, ON: -2.0}, -2.5, ON)
    for h in range(4):  # clean-up, eq. (9)
        for j in range(5):
            clear(buf(h, j))

    n = len(ins)
    assert n == 86, n
    W1 = np.zeros((D_MODEL, n))
    W2 = np.zeros((n, D_MODEL))
    for u in range(n):
        for d, v in ins[u].items():
            W1[d, u] = v
        for d, v in outs[u].items():
            W2[u, d] = v

    Wout = np.zeros((D_MODEL, len(CHARS)))  # eq. (10)
    Wout[WALL, 0] = 1
    Wout[ONE, 1], Wout[WALL, 1], Wout[START, 1], Wout[GOAL, 1] = 1, -1, -1, -1
    Wout[START, 2] = 3
    Wout[GOAL, 3] = 3
    Wout[ON, 4] = 2
    return {
        "E0": E0,
        "E1": E1,
        "E2": E2,
        "Wq": Wq,
        "Wk": Wk,
        "Wv": Wv,
        "Wo": Wo,
        "W1": W1,
        "b1": np.array(bias),
        "W2": W2,
        "b2": np.zeros(D_MODEL),
        "Wout": Wout,
        "bout": np.zeros(len(CHARS)),
    }


def embed(W: Weights, ids: np.ndarray) -> np.ndarray:
    _, H, Wd = ids.shape
    return W["E0"][np.arange(H)][None, :, None] + W["E1"][np.arange(Wd)][None, None, :] + W["E2"][ids]


def attn_dense(W: Weights, h: np.ndarray) -> np.ndarray:
    """Full softmax attention over all tokens, no mask."""
    B, H, Wd, _ = h.shape
    x = h.reshape(B, H * Wd, D_MODEL)
    q = (x @ W["Wq"]).reshape(B, -1, N_HEADS, D_HEAD)
    k = (x @ W["Wk"]).reshape(B, -1, N_HEADS, D_HEAD)
    v = (x @ W["Wv"]).reshape(B, -1, N_HEADS, D_HEAD)
    s = np.einsum("bihd,bjhd->bhij", q, k) / np.sqrt(D_HEAD)
    s -= s.max(-1, keepdims=True)
    a = np.exp(s)
    a /= a.sum(-1, keepdims=True)
    o = np.einsum("bhij,bjhd->bihd", a, v).reshape(B, H, Wd, N_HEADS * D_HEAD)
    return o @ W["Wo"]


def attn_local(W: Weights, h: np.ndarray, rad: int = 2) -> np.ndarray:
    """The same attention restricted to each token's (2rad+1)^2 grid window (the paper's shortcut)."""
    B, H, Wd, _ = h.shape
    q = (h @ W["Wq"]).reshape(B, H, Wd, N_HEADS, D_HEAD)
    pad = ((0, 0), (rad, rad), (rad, rad), (0, 0), (0, 0))
    kp = np.pad((h @ W["Wk"]).reshape(B, H, Wd, N_HEADS, D_HEAD), pad)
    vp = np.pad((h @ W["Wv"]).reshape(B, H, Wd, N_HEADS, D_HEAD), pad)
    valid = np.pad(np.ones((H, Wd), bool), rad)
    offs = [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)]
    scores = []
    for dy, dx in offs:
        sl = (slice(rad + dy, rad + dy + H), slice(rad + dx, rad + dx + Wd))
        sc = (q * kp[:, sl[0], sl[1]]).sum(-1) / np.sqrt(D_HEAD)
        scores.append(np.where(valid[sl][None, :, :, None], sc, -np.inf))
    S = np.stack(scores)
    S -= S.max(0)
    A = np.exp(S)
    A /= A.sum(0)
    out = np.zeros_like(q)
    for o, (dy, dx) in enumerate(offs):
        out += A[o][..., None] * vp[:, rad + dy : rad + dy + H, rad + dx : rad + dx + Wd]
    return out.reshape(B, H, Wd, N_HEADS * D_HEAD) @ W["Wo"]


def block(W: Weights, h: np.ndarray, attn) -> np.ndarray:
    h = h + attn(W, h)
    return h + np.maximum(h @ W["W1"] + W["b1"], 0) @ W["W2"] + W["b2"]


def readout(W: Weights, h: np.ndarray) -> np.ndarray:
    return np.argmax(h @ W["Wout"] + W["bout"], axis=-1)


def run(
    W: Weights,
    ids: np.ndarray,
    loops: int,
    attn=attn_local,
    stop_when_fixed: bool = True,
    snapshots: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Loop the block. Return the final state, the loop each item became fixed at (-1 if never), and snapshots."""
    h = embed(W, ids)
    fixed_at = np.full(len(ids), -1)
    snaps: dict[int, np.ndarray] = {}
    for t in range(1, loops + 1):
        new = block(W, h, attn)
        same = (new == h).reshape(len(ids), -1).all(1)
        fixed_at[(fixed_at < 0) & same] = t - 1
        fixed_at[~same] = -1
        h = new
        if t in snapshots:
            snaps[t] = readout(W, h)
        if stop_when_fixed and (fixed_at >= 0).all():
            break
    return h, fixed_at, snaps


def load(split: str) -> tuple[list[str], list[str]]:
    path = DATA / f"{split}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run ./download_data.sh first")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [r["question"] for r in rows], [r["answer"] for r in rows]


def to_ids(qs: list[str], side: int) -> np.ndarray:
    return np.array([[CHARS.index(ch) for ch in q] for q in qs]).reshape(len(qs), side, side)


def to_str(ids: np.ndarray) -> str:
    return "".join(CHARS[i] for i in ids.reshape(-1))


def bfs_dist(grid: np.ndarray, src: tuple[int | np.integer, ...]) -> np.ndarray:
    H, Wd = grid.shape
    dist = np.full((H, Wd), -1)
    dist[src] = 0
    dq = deque([src])
    while dq:
        r, c = dq.popleft()
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < Wd and grid[nr, nc] != 0 and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1
                dq.append((nr, nc))
    return dist


def reference(grid: np.ndarray) -> tuple[np.ndarray, int]:
    """Independent BFS answer: from S, step to the first of down/left/right/up that is one closer to G."""
    s = tuple(np.argwhere(grid == 2)[0])
    g = tuple(np.argwhere(grid == 3)[0])
    dist = bfs_dist(grid, g)
    out = grid.copy()
    cur = s
    while cur != g:
        for dr, dc in DIRS:
            nr, nc = cur[0] + dr, cur[1] + dc
            if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1] and dist[nr, nc] == dist[cur] - 1 >= 0:
                cur = (nr, nc)
                break
        if cur != g:
            out[cur] = 4
    return out, int(dist[s])


def is_shortest_path(grid: np.ndarray, pred: np.ndarray) -> bool:
    """True when pred is the input with 'o' on exactly the inner cells of some shortest S-G path."""
    marked = pred == 4
    if not (pred[~marked] == grid[~marked]).all() or (grid[marked] != 1).any():
        return False
    _, D = reference(grid)
    allowed = np.where(marked | (grid == 2) | (grid == 3), 1, 0)
    s = tuple(np.argwhere(grid == 2)[0])
    d = bfs_dist(allowed, s)
    g = tuple(np.argwhere(grid == 3)[0])
    return d[g] == D and marked.sum() == D - 1


def count_shortest(grid: np.ndarray) -> int:
    s = tuple(np.argwhere(grid == 2)[0])
    g = tuple(np.argwhere(grid == 3)[0])
    ds, dg = bfs_dist(grid, s), bfs_dist(grid, g)
    D = ds[g]
    ways = np.zeros(grid.shape, dtype=object)
    ways[s] = 1
    for layer in range(1, D + 1):
        for r, c in np.argwhere((ds == layer) & (dg == D - layer)):
            ways[r, c] = sum(
                ways[r - dr, c - dc]
                for dr, dc in DIRS
                if 0 <= r - dr < grid.shape[0] and 0 <= c - dc < grid.shape[1] and ds[r - dr, c - dc] == layer - 1
            )
    return int(ways[g])


def generate(side: int, wall_density: float, rng: np.random.Generator) -> np.ndarray:
    """Random walls at the given density; S and G at the two ends of an approximate diameter of the largest region."""
    while True:
        grid = np.where(rng.random((side, side)) < wall_density, 0, 1)
        opens = np.argwhere(grid == 1)
        seed = tuple(opens[rng.integers(len(opens))])
        d = bfs_dist(grid, seed)
        if (d >= 0).sum() < 0.3 * len(opens):
            continue
        a = tuple(np.unravel_index(np.argmax(d), d.shape))
        d = bfs_dist(grid, a)
        b = tuple(np.unravel_index(np.argmax(d), d.shape))
        grid[a], grid[b] = 2, 3
        return grid


def cmd_info(_: argparse.Namespace) -> None:
    W = build_weights()
    total = sum(v.size for v in W.values())
    nz = sum(int((v != 0).sum()) for v in W.values())
    print(f"weights: {total:,} total, {nz:,} nonzero (paper: 19,936 and 922)")
    print(f"MLP neurons: {W['W1'].shape[1]} (paper: 86)")


def cmd_data(_: argparse.Namespace) -> None:
    qs, ans = load("train")
    grids = to_ids(qs, 30)
    match = sum(to_str(reference(g)[0]) == a for g, a in zip(grids, ans, strict=True))
    ties = [count_shortest(g) for g in grids]
    print(f"train: reference tie-break (down,left,right,up from S) equals the given answer on {match}/{len(qs)}")
    print(
        f"train: mazes with more than one shortest path: {sum(t > 1 for t in ties)}/{len(ties)}, max count {max(ties)}"
    )
    print(
        f"train: wall density {(grids == 0).mean():.3f}, path lengths {min(reference(g)[1] for g in grids)}-"
        f"{max(reference(g)[1] for g in grids)}"
    )


def cmd_test(a: argparse.Namespace) -> None:
    W = build_weights()
    qs, ans = load(a.split)
    qs, ans = qs[: a.limit], ans[: a.limit]
    grids = to_ids(qs, 30)
    R = 2 * 900
    exact = valid = 0
    fixed: list[int] = []
    t0 = time.time()
    for i in range(0, len(qs), a.batch):
        h, fx, _ = run(W, grids[i : i + a.batch], R)
        assert (fx >= 0).all() and (fx <= R).all(), "some maze did not reach a fixed point within R loops"
        pred = readout(W, h)
        for g, p, an in zip(grids[i : i + a.batch], pred, ans[i : i + a.batch], strict=True):
            exact += to_str(p) == an
            valid += is_shortest_path(g, p)
        fixed += fx.tolist()
        print(f"  {i + len(fx)}/{len(qs)}  exact {exact}  shortest {valid}  {time.time() - t0:.0f}s", flush=True)
    print(f"{a.split}: marks a shortest path {valid}/{len(qs)}, equals the reference answer {exact}/{len(qs)}")
    print(f"state fixed after loop: median {int(np.median(fixed))}, max {max(fixed)} (R = 2n = {R})")


def cmd_loops(a: argparse.Namespace) -> None:
    W = build_weights()
    qs, ans = load("test")
    grids = to_ids(qs[: a.limit], 30)
    R = 1800
    _, _, snaps = run(W, grids, 4 * R, stop_when_fixed=False, snapshots=(R, 2 * R, 4 * R))
    same = sum(
        (snaps[R][i] == snaps[2 * R][i]).all() and (snaps[R][i] == snaps[4 * R][i]).all() for i in range(len(grids))
    )
    ok = sum(to_str(snaps[4 * R][i]) == ans[i] for i in range(len(grids)))
    print(
        f"readout identical at R, 2R, 4R ({R}, {2 * R}, {4 * R} loops, no early stop): {same}/{len(grids)}; "
        f"correct at 4R: {ok}/{len(grids)}"
    )


def cmd_dense(a: argparse.Namespace) -> None:
    W = build_weights()
    qs, ans = load("test")
    for i in range(a.limit):
        ids = to_ids([qs[i]], 30)
        hd, hl = embed(W, ids), embed(W, ids)
        maxdiff, t = 0.0, 0
        while True:
            t += 1
            nd, nl = block(W, hd, attn_dense), block(W, hl, attn_local)
            maxdiff = max(maxdiff, float(np.abs(nd - nl).max()))
            done = (nd == hd).all()
            hd, hl = nd, nl
            if done or t >= 1800:
                break
        ok = to_str(readout(W, hd)[0]) == ans[i]
        print(
            f"maze {i}: {t} loops, dense correct {ok}, max |dense - window| over all states {maxdiff:.1e}", flush=True
        )


def cmd_large(a: argparse.Namespace) -> None:
    qs, _ = load("train")
    density = float((to_ids(qs, 30) == 0).mean())
    rng = np.random.default_rng(a.seed)
    for side in a.sides:
        W = build_weights(max_side=side)  # same block; only the position tables are extended by their formula
        grid = generate(side, density, rng)
        ref, D = reference(grid)
        t0 = time.time()
        h, fx, _ = run(W, grid[None], 2 * side * side)
        pred = readout(W, h)[0]
        print(
            f"{side}x{side}: path {D} steps, fixed after {fx[0]} loops, exact {(pred == ref).all()}, "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )


def cmd_blend(a: argparse.Namespace) -> None:
    W = build_weights()
    qs, _ = load("test")
    grids = to_ids(qs[: a.limit], 30)
    for lam in a.lams:
        rng = np.random.default_rng(a.seed)
        Wb = {k: (1 - lam) * v + lam * rng.normal(0, v.std() or 0.0, v.shape) for k, v in W.items()}
        solved = 0
        with np.errstate(all="ignore"):
            for i in range(0, len(grids), a.batch):
                h, _, _ = run(Wb, grids[i : i + a.batch], 1800, stop_when_fixed=lam == 0)
                for g, p in zip(grids[i : i + a.batch], readout(Wb, h), strict=True):
                    solved += is_shortest_path(g, p)
        print(f"lambda {lam:g}: solved {solved}/{len(grids)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    sub.add_parser("info").set_defaults(f=cmd_info)
    sub.add_parser("data").set_defaults(f=cmd_data)
    t = sub.add_parser("test")
    t.add_argument("--split", default="test")
    t.add_argument("--limit", type=int, default=1000)
    t.add_argument("--batch", type=int, default=100)
    t.set_defaults(f=cmd_test)
    lo = sub.add_parser("loops")
    lo.add_argument("--limit", type=int, default=50)
    lo.set_defaults(f=cmd_loops)
    d = sub.add_parser("dense")
    d.add_argument("--limit", type=int, default=3)
    d.set_defaults(f=cmd_dense)
    lg = sub.add_parser("large")
    lg.add_argument("--sides", type=int, nargs="+", default=[60, 100, 200])
    lg.add_argument("--seed", type=int, default=0)
    lg.set_defaults(f=cmd_large)
    b = sub.add_parser("blend")
    b.add_argument("--lams", type=float, nargs="+", default=[0, 1e-6, 1e-5, 1e-4, 1e-3])
    b.add_argument("--limit", type=int, default=100)
    b.add_argument("--batch", type=int, default=50)
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(f=cmd_blend)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
