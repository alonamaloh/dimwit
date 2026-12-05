# The training ladder

`python/train.py` runs the whole loop for one board size: self-play, training, a gate, and every ten
generations a large match to measure progress. Since 2026-12-04, `python/mixed_ladder.py` runs the same loop
for 13x13 and 9x9 at once with one network (see [The combined ladder](#the-combined-ladder-since-december-2026)). It runs unattended and can be resumed. Every generation is
logged in `metrics.jsonl`. All of it, self-play included, runs on a single RTX 5080: a 13x13
generation of 1,000 games takes about 18 minutes.

```
       ┌──────────────────────────────────────────────────────────────────────┐
       ▼                                                                      │
 Self-play: 1,000 games with the best network                                 │
   90% from random openings, 10% from start positions (below)                 │
       │                                                                      │
       ▼                                                                      │
 Find start positions for the next generation:                                │
   the most surprising positions, and positions before big misjudgments       │
       │                                                                      │
       ▼                                                                      │
 Train on the replay window (about 4 samples per position), export the        │
 averaged weights as the candidate                                            │
       │                                                                      │
       ▼                                                                      │
 Gate: 200 games, candidate against the best network                          │
   promoted unless it is worse by more than 2 standard errors ────────────────┘
       │
       └── every 10 generations: 1,600-game check against the network of 10 generations before
```

Most of this is common practice. The table separates what we took from others from what we
believe is our own. We checked the second list against the KataGo paper and source, Leela Zero,
Leela Chess Zero and a web search (December 2026). Corrections are welcome.

## What everybody does

| Technique | Where it comes from | dimwit's settings |
|---|---|---|
| Self-play with search, training on visit distributions and game results | AlphaGo Zero / AlphaZero | |
| Generations, with a gate that compares the new network to the best one | AlphaGo Zero, Leela Zero, KataGo | See below |
| A gate that promotes unless the new network is clearly worse | Leela Chess Zero (2018: promote unless worse than −50 Elo) | Our test is in points (below) |
| Playout cap randomization: a few positions get full searches and become training rows, the rest get cheap ones | KataGo | 25% at 400 visits, the rest at 80 |
| Forced playouts and policy target pruning | KataGo | k_f = 2 |
| Policy surprise weighting: sample positions more often when the network's policy was most wrong | KataGo | Half the weight by surprise |
| Auxiliary targets: ownership, opponent's reply, soft policy | KataGo | See [architecture.md](architecture.md) |
| A replay window that grows sublinearly with the total data | KataGo's formula | α = 0.65, β = 0.4, from 100,000 to at most 4M rows |
| Random board symmetries for data augmentation | AlphaGo Zero | All 8 |
| An averaged copy of the weights is exported | Common (KataGo uses stochastic weight averaging) | EMA, decay 0.999 |
| SGD with momentum, learning-rate warm-up | Common | Nesterov 0.9, batch 512, LR 0.0125 |
| Training a larger network on the same batches alongside the main one | KataGo | Optional (`--shadow-variant`) |
| Self-play games started from chosen positions, with extra full searches after the start | KataGo (hint positions, chosen by hand) | See below for how ours are chosen |
| Games scored exactly from the final board | KataGo (games end once everything is pass-alive) | Ours are played out completely (below) |

## What is specific to dimwit

### Pure score, played to the bitter end

Self-play maximizes the expected final margin, not the chance of winning (see
[search.md](search.md)). That objective is unusual, though not unheard of. Games never resign and
are played out under Tromp-Taylor rules until nothing is left to capture or fill. KataGo also
scores its games exactly, but it lets a game end once every point is settled, with no need to
capture dead stones inside pass-alive territory. That costs time: 13x13 games average about 210 moves. In
return, every target is exact. The final position scores itself, so the ownership of every point
and the margin come straight from the board, with no dead-stone judgment and no resignation
guesses. A game that reaches 3 moves per point is cut short and its positions left out. This
is rare: none in the current generations.

### Openings: five random moves, then the best move

Each game starts with 5 uniformly random legal moves (3 Black, 2 White). After that every move
is the most visited one, with no temperature. All the variety comes from the opening and the root
noise, and every move after the opening is the search's real choice. 95% of random openings use
only the third line and above, so the opening isn't wasted on edge moves.

### A fail-safe gate, in points

The idea is Leela Chess Zero's. The details are ours. The gate plays 100 openings twice each, swapping colors, at 100 visits. The result is the mean
margin in points, with its standard error. The candidate is promoted **unless it is worse by more
than 2 standard errors**. A good-enough network moves on, so the ladder doesn't stall on noise,
while a clearly broken one is caught. On 13x13 the gate has rejected 6 of 221 candidates.

### Progress checks with honest statistics

Gates are too small to measure progress: 200 games give a standard error of about 0.8 points. So
every 10 generations, a **check** plays 800 openings twice (1,600 games) between the current best
network and the one from the previous check. The checks form a chain, and their sum measures
total progress. Results are reported in points and Elo with standard errors combined in
quadrature, and no trend is read from a single gate. On 13x13 the chain shows about +10 points
per game, or +141 ± 38 Elo, since generation 31.

### Start positions: surprises and blunders

10% of each generation's games start from positions chosen from earlier games instead of a
random opening:

- **Surprising positions.** The 2% of the latest generation's positions where the network's
  policy disagreed most with its own search, measured by the KL divergence. KataGo weights
  surprising positions in training. Starting new games from them is our addition.
- **Score swings, for life and death.** These are half the start positions. They are positions
  just before a large, lasting misjudgment:
  - the search's score moved by at least 20 points between the median of three positions and
    the median of three positions four moves later;
  - the game's final result agreed with the new score, not the old one;
  - the losing side's chain of at least 10 stones ended up the opponent's.

  These are mostly big groups whose life or death the network misjudged. Positions come from the
  last 10 generations, and held-out games are excluded. KataGo can start games from positions
  chosen by hand (hint positions), and KataGo's network was later trained on positions where
  adversarial bots beat it ("positional adversarial training", 2024). We have not found another
  engine that finds its own blunders automatically this way.
- **A cap per family.** A blunder found in a game that itself started from a swing position
  belongs to that position's family. No family may make up more than 5% of the pool, so one
  stubborn blunder cannot take over.
- **Deep searches for these games.** They are played first in each generation. Their first 8 moves
  get 4,000 visits, the next 8 get 1,600 and the next 16 get 400. All of these become training
  targets, so the network learns from much deeper reading exactly where it was wrong.

This was added at generation 138. On a fixed test of 104 big groups the network had misjudged,
the number judged correctly rose from 25 to about 35 at 400 visits, and from 32 to about 41 at
4,000 visits. It has stayed there for 50 generations (`runs/ld_bench` locally; the test tools are
in `python/tools/`).

### Measuring C for every network

The win value's conversion into points, C (see [search.md](search.md)), is measured on held-out
positions from the last 10 generations each time a network is exported, and written into the
network file. A bot can value wins at any K without retuning.

### Moving to a larger board

Because the network has no size-dependent layers, the 13x13 ladder started from the 9x9 network.
Only the score head's range grew, from ±81 to ±361. `python/tools/new_size_run.py` prepares such
a start.

## The combined ladder (since December 2026)

Since 2026-12-04 one ladder trains a single network on 13x13 and 9x9 at once: `python/mixed_ladder.py`. It
replaced the two single-size ladders, which ran `python/train.py` and stay as they were for reference.

**How it started.** `python/tools/mixed_train.py` trained a larger network (14 blocks, 192 channels) offline on
the saved games of the last 100 generations of the 13x13 ladder and the last 200 of the 9x9 ladder: half the
batches of each size, about 4 samples per position, the learning rate falling from 0.0125 to 0.001 on a
cosine. It took 5.2 hours. In 1,600-game matches it beat both ladders' best networks:

| | Equal visits (100 each) | Equal time |
|---|---|---|
| 13x13, against the 13x13 ladder's best | +10.5 ± 0.5 points per game (69% wins) | +8.1 ± 0.6 (64.5%) |
| 9x9, against the 9x9 ladder's best | +3.1 ± 0.3 (58%) | +2.3 ± 0.3 (54%) |

It is only 1.29 times slower per game than the 128-channel network, so at equal time it got 311 visits
against 400. It also judged more of the misjudged big groups correctly on both life-and-death collections. Part
of the gain may come from the low final learning rate rather than the width; that was not separated.

**How it differs from the single-size ladder.**

- Every generation plays self-play games on each size with the best network: 500 games of 13x13 and 1,000 of
  9x9, about the same number of positions of each.
- Each size has its own replay buffer, held-out games, start positions and life-and-death thresholds, and its
  own search settings (exploration 3.5 on 13x13, 2.5 on 9x9). Every training batch is one size, chosen half and
  half.
- The candidate is exported once per size, each file with its own C, and gated on both sizes. It is kept
  unless the mean of the two margins is worse by more than 2 standard errors.
- The progress checks run on each size, every 10 generations.
- The learning rate is a constant 0.002, well below the single-size ladders' 0.0125, and each size trains on a
  fixed window as wide as the offline run's: the newest 5 million 13x13 positions and 9.5 million 9x9 positions
  (about 100 and 200 generations of the old ladders). The board inputs are stored as bytes, which halves the
  memory; the buffers take about 15 GB.
- At the start, each buffer was filled from the single-size ladder's newest games (32 generations of 13x13,
  39 of 9x9; the 9x9 window grew to 3 million positions, as on its old ladder, from generation 3), so the new games replace them gradually.

**How those settings were chosen.** The first 12 generations trained at 0.005 on narrower windows (1.5 million
13x13 and 2-3 million 9x9 positions, the old ladders' own). Then `python/tools/replay_mixed.py` redid the
training of those generations from the starting network on the same games, with each generation's gate, a
1,600-game check per size against the starting network after 10 generations, and the life-and-death tests:

| After 10 generations, against the start | 13x13 | 9x9 |
|---|---|---|
| Narrow windows, learning rate 0.005 (the ladder as it ran) | -0.96 +/- 0.32 points | -0.55 +/- 0.15 |
| Narrow windows, 0.002 (replay) | -0.21 +/- 0.31 | -0.47 +/- 0.15 |
| Wide windows, 0.002 (replay) | -0.46 +/- 0.31 | +0.06 +/- 0.16 |

The lower learning rate kept the 13x13 strength, and the wide window the 9x9 strength; no run changed the
life-and-death results. From generation 13 the ladder continues from the wide replay's network
(`--reset-from`), keeping all its games.

More sizes, such as 19x19, can be added with `--sizes`.

## Settings of the combined ladder

```
python/mixed_ladder.py --run runs/mixed --init runs/mixed_c192/checkpoint.pt \
  --seed-run 13:runs/main13:277 --seed-run 9:runs/main:929 \
  --sizes 13,9 --games 500,1000 --shares 0.5,0.5 --lr 0.002 --reset-from runs/mixed/replay002wide/checkpoint.pt \
  --exploration 3.5,2.5 --branch-fraction 0.1,0.2 --swing-points 20,10 --swing-chain 10,5 \
  --window-max 5000000,9500000 --window-min 5000000,9500000
```

The other settings default to the 13x13 ladder's (below). `--init` and `--seed-run` matter only for the first
generation, and `--reset-from` acts only once per checkpoint. `touch runs/mixed/STOP` stops it after the current
generation; the same command resumes it.

## Settings of the 13x13 ladder (until 2026-12-04)

```
python/train.py --run runs/main13 --size 13 --games-per-gen 1000 \
  --full-visits 400 --cheap-visits 80 --policy-temperature 1.4 --exploration 3.5 --uniform-prior 0.02 \
  --lr 0.0125 --forced-playouts 2 --surprise-weight 0.5 --branch-fraction 0.1 \
  --high-opening-fraction 0.95 --check-every 10 --check-pairs 800 \
  --branch-first 1 --branch-deep-visits 4000 --branch-deep-moves 8 --branch-mid-visits 1600 \
  --branch-mid-moves 8 --branch-tail-moves 16 --swing-share 0.5 --swing-family-cap 0.05
```

`touch RUN/STOP` stops the ladder after the current generation. Running the same command again
resumes it from `latest.pt`.
