# Looped Weight-Space Programming: a reproduction

A reproduction of the maze transformer from *Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning* (Elsayed, Heakl, Shaker, Khan and Khan, MBZUAI, [arXiv 2612.41432](https://arxiv.org/abs/2612.41432)).

The paper has an LLM write one step of breadth-first search directly into the weights of a small transformer block, then loops that block as many times as the maze needs. Nothing is trained. We rebuilt the maze transformer from the formulas in the paper's Appendix B, in numpy, and re-ran the paper's main claims on a laptop CPU.

**Built from the paper alone.** The authors release their code and weights on GitHub. We did not open, download or use them. Every weight and every line of the forward pass here comes from the paper's text.

**Interactive write-up:** [Written, not trained](https://app.bike4mind.com/p/u/6539a090c2f71a8ee2c1bc3a/written-not-trained), which replays a test maze loop by loop from the transformer's own hidden state.

## Results

| Claim | This reproduction | Paper |
|---|---|---|
| Model size | 19,936 weights, 922 nonzero, 86 MLP neurons | Same |
| Maze-Hard test set | 1000/1000, each path identical to the dataset's answer | 100% |
| Tie-break rule | Down, left, right, up matches all 1000 training answers | Same rule |
| Extra loops change nothing | Same answer at 1,800, 3,600 and 7,200 loops (50/50 mazes) | Same |
| 5×5 window attention is exact | Identical to full attention on every loop (3 mazes) | Same |
| Larger mazes, same block | 60, 100, 200 and 400 per side, all exact | Up to 100,000 per side |
| Random-weight blend | 100% at λ = 10⁻⁶, 0% from λ = 10⁻⁵ (100 mazes, one seed) | 100% at ≤ 10⁻⁵, 0% at ≥ 10⁻⁴ |

The raw logs are in [`results/`](results/). Most test mazes reach a fixed state after about 225 loops (307 at most), well inside the paper's budget of R = 2n = 1,800.

The blend breaks one step earlier than the paper reports. The paper does not say how its random weights are drawn. Ours are Gaussian with each array's own standard deviation, which puts large random entries into the position tables (up to 127² = 16,129), and the paper names the position-writing weights as the most sensitive part. For λ > 0 we used the window shortcut and did not check it against full attention.

## Run it

Needs Python 3.10+ and numpy.

```bash
python3 check.py            # about 10 s, no dataset needed: weight counts, exact paths, dense == window, extra loops
./download_data.sh          # Maze-Hard train and test splits from Hugging Face into data/
python3 maze_wsp.py info    # weight and neuron counts
python3 maze_wsp.py data    # tie-break and shortest-path checks on the training split
python3 maze_wsp.py test    # all 1000 test mazes, about 12 min
python3 maze_wsp.py loops   # answers at R, 2R and 4R loops, about 10 min
python3 maze_wsp.py dense   # full attention against the 5x5 window shortcut
python3 maze_wsp.py large --sides 60 100 200 400   # the 400 maze takes about 11 min
python3 maze_wsp.py blend   # random-weight blend, about 30 min
python3 gen_page.py         # rebuilds page/index.html from real traces
```

## Files

- `maze_wsp.py`: every weight from a formula (`build_weights`), the generic looped forward pass, and the experiments as subcommands.
- `check.py`: self-checks that run without the dataset.
- `results/`: logs of the runs reported above, plus a screenshot of the solved test maze.
- `page/index.html`, `page_template.html`, `gen_page.py`: the interactive write-up and the script that builds it.

## How the forward pass stays generic

Inference is embed, then the same block looped R times (attention, then a ReLU MLP, no normalisation), then a linear readout. No maze logic runs outside the weights. For speed, `attn_local` restricts attention to each cell's 5×5 neighbourhood, as the paper does for large mazes. Outside that window the attention weight is below e⁻⁴⁰⁰, and `check.py` and `maze_wsp.py dense` confirm it gives bit-identical states to full attention.

## What this does not reproduce

- **The build.** The paper's builder, an LLM, worked from a task brief alone. We wrote the weights with the paper's Appendix B open, which reproduces the construction, not the claim that an LLM can find it.
- **The training experiments**, including the result that gradient descent on this architecture solves 0%.
- **Mazes beyond 400×400.** Our large mazes use random walls at the training density (37%), not the paper's exact recipe.

Built with Claude Opus 5.5 in the Bike4Mind desktop app.
