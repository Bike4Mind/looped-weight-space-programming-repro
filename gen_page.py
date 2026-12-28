"""Export real transformer traces and render the showcase page to page/index.html."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

import maze_wsp as mw

HERE = Path(__file__).parent


def trace_test_maze(i: int) -> dict:
    """Run the written transformer on test maze i, recording the loop each cell is reached and joins the path."""
    W = mw.build_weights()
    qs, ans = mw.load("test")
    ids = mw.to_ids([qs[i]], 30)
    h = mw.embed(W, ids)
    visit = np.where(h[0, :, :, mw.M[0]] > 0.5, 0, -1)
    path = np.where(h[0, :, :, mw.ON] > 0.5, 0, -1)
    t = 0
    while True:
        t += 1
        new = mw.block(W, h, mw.attn_local)
        reached = (new[0, :, :, 7:10] > 0.5).any(-1)
        visit[(visit < 0) & reached] = t
        path[(path < 0) & (new[0, :, :, mw.ON] > 0.5)] = t
        if (new == h).all():
            break
        h = new
    out = mw.to_str(mw.readout(W, h)[0])
    assert out == ans[i]
    return {"q": qs[i], "visit": visit.reshape(-1).tolist(), "path": path.reshape(-1).tolist(), "loops": t - 1}


def big_maze() -> dict:
    """Regenerate the 400x400 maze of the 'large' run (same seed and order) with its verified answer."""
    qs, _ = mw.load("train")
    density = float((mw.to_ids(qs, 30) == 0).mean())
    rng = np.random.default_rng(0)
    for side in (60, 100, 200, 400):
        grid = mw.generate(side, density, rng)
    ref, D = mw.reference(grid)  # the transformer's output equalled this cell for cell
    walls = base64.b64encode(np.packbits((grid == 0).reshape(-1))).decode()
    return {
        "side": 400,
        "walls": walls,
        "path": np.flatnonzero(ref.reshape(-1) == 4).tolist(),
        "s": int(np.flatnonzero(grid.reshape(-1) == 2)[0]),
        "g": int(np.flatnonzero(grid.reshape(-1) == 3)[0]),
        "steps": D,
    }


def main() -> None:
    data = {"small": trace_test_maze(0), "big": big_maze()}
    html = (
        (HERE / "page_template.html").read_text().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    )
    out = HERE / "page" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html)
    print(out, out.stat().st_size, "bytes; small maze loops", data["small"]["loops"])


if __name__ == "__main__":
    main()
