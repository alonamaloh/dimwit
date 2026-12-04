# dimwit

A Go engine trained from scratch by self-play. The search and the network inference are C++/CUDA; training
is PyTorch. The overall design follows KataGo (a residual network with global pooling, ownership and score
targets, a PUCT search, playout cap randomization), but several of its choices are its own.

Documentation: [the network](docs/architecture.md), [the search](docs/search.md) and
[the training ladder](docs/training.md). Each one separates what is common practice from what is specific
to dimwit.

## What makes it different

**It plays for points, not just for the win.** Self-play maximizes the expected final score. There is no value
head: the search values a position at the sum over all points of the predicted owner, which is the expected
final margin. A separate head predicts the whole probability distribution of the final area margin (from -361
to +361). The chance of
winning is read off that distribution for whatever komi is in force, with a draw counting as zero, so one
network serves any komi. Bots can mix the two: they maximize `(margin + K * win) * C / (K + C)`, where `C`
converts winning into points and is measured from held-out games.

**Tromp-Taylor rules, played to the bitter end.** Area scoring and positional superko, with one change: suicide
is illegal, as on CGOS, whose rules these match. Self-play never passes while anything is left to capture or fill. Every final position scores itself, so the
ownership and score targets are exact, with no dead-stone judgment anywhere in training.

**No move history.** The network sees only the position: stones, liberties, ko and superko, and whether the
last move was a pass. The same position always gets the same evaluation, however it was reached.

**Inputs and layers that know about chains.** An exact ladder reader (`src/go/ladder.cpp`, shared with the
Python training code as a library) gives each chain's ladder status as input planes. Chain layers pass
information along each chain and to its liberties, so the whole group shares what any of its stones knows.

**Exact values at the end of the game.** Right after the opponent passes, the search values ending the game
at its exact score and uses that as a floor, so a misjudged finished board cannot lead it astray. (Its
exploration is scaled by the spread of values below each node, in points, as KataGo also does.)

**It studies its own blunders.** Positions just before a large, lasting swing in the search's score, where a
big group was lost, become start positions for later self-play, with deep searches (4,000 visits) for the
first moves; positions where the network was most surprised are replayed too. A cap keeps any one blunder's
descendants from taking over the pool. On a fixed set of 104 misjudged big groups this raised the share judged
correctly at 4,000 visits from 32 to about 41.

**One network for every board size.** Nothing in it depends on the board size. The 13x13 ladder started from
the 9x9 network instead of from scratch, and the 13x13 network plays 19x19 without ever having seen it. Since
December 2026 a single ladder trains one network on 13x13 and 9x9 games at once.

**Careful measurement.** A new network replaces the old one unless a 200-game gate shows it is worse in
points (the idea of a fail-safe gate comes from Leela Chess Zero). Every ten generations a 1,600-game match
against the network of ten generations before measures real progress, with standard errors, in points and
Elo.

**Human-friendly scoring for people, strict rules for itself.** When playing a person (`gtp
--human-scoring`), it passes when a person would and proposes which stones are dead; the person can accept, or
dispute and play on with Tromp-Taylor scoring, where everything left on the board counts
(`docs/ideas/human_scoring.md`). Self-play and the CGOS
bots never use this. This is new and has not been thoroughly tested yet.

## Status

All training so far has run on a single GPU, an RTX 5080: self-play, training and every match.

- **9x9:** 930 generations on its own ladder. Bots on [CGOS](https://www.yss-aya.com/cgos/) reached about 3,100
  Elo (`dimwit-693`).
- **13x13:** 278 generations on its own ladder (about 18 minutes and 1,000 games per generation).
  `dimwit-57` is rated 3,573 (BayesElo, 100 games) on 13x13 CGOS.
- **Both at once:** since 2026-12-04 a combined ladder (`python/mixed_ladder.py`) plays 500 13x13 games and
  1,000 9x9 games every generation with one larger network. It started from a network trained offline on both
  ladders' recent games, which beat the 13x13 ladder's best by 8 points per game and the 9x9 ladder's best by 2
  at equal time. See [docs/training.md](docs/training.md#the-combined-ladder-since-december-2026).
- **Network:** 14 residual blocks (a 3x3 convolution and a SwiGLU MLP each), RMSNorm, chain layers and global
  pooling. The single-size ladders used 128 channels (3.7M parameters); the combined ladder uses 192.
  [docs/architecture.md](docs/architecture.md) describes it in full.

## Layout

| Path | What |
|---|---|
| `src/go/` | Board, rules, scoring, ladder reading |
| `src/nn/` | Network inputs and the CUDA inference kernels |
| `src/search/` | The search (`parallel.cpp` is the one in use) |
| `src/selfplay/` | Self-play and engine-vs-engine matches |
| `src/gtp/`, `src/tools/` | The GTP engine and command-line tools |
| `python/train.py` | The training ladder: self-play, train, gate, repeat |
| `python/mixed_ladder.py` | The combined ladder: the same loop for several board sizes and one network |
| `python/gonet/` | Network definitions, data reading, targets |
| `python/tools/` | Analysis and experiment tools, and the web page for playing the engine |
| `web/play/` | That page's HTML and JavaScript |
| `deploy/cgos/` | Networks and a setup script for running bots on CGOS |
| `tests/` | C++ tests |
| `docs/` | The network, search and training documents, and design notes |

## Building

You need an NVIDIA GPU with the CUDA toolkit, CMake 3.25 or later, a C++20 compiler and Ninja (or Make).
Training also needs Python 3 with PyTorch and NumPy.

```
cmake -S . -B build -G Ninja
cmake --build build
build/test_board && build/test_search && build/test_gtp && build/test_parallel
```

## Playing it

The engine speaks GTP, so any GTP front end works:

```
build/gtp --weights deploy/cgos/net_00375_k20.bin --size 9 --komi 7 --win-weight 20 --move-seconds 5
```

Run `build/gtp` with no arguments for all options. Networks for 13x13 are the `net13_*` files in
`deploy/cgos/` (use `--size 13 --komi 7.5`); `deploy/cgos/README.md` says what each one is.

There is also a small web page for playing from a phone or a browser (Python standard library only). By
default only the local machine can connect:

```
python3 python/tools/play_server.py --port 8770 --size 9 --komi 7 --weights deploy/cgos/net_00375_k20.bin
```

## Training

```
python python/train.py --run runs/NAME --size 13 --games-per-gen 1000 ...
```

The run directory holds the games, the networks and `metrics.jsonl`. `touch runs/NAME/STOP` stops it cleanly
after the current generation, and running the same command again resumes it. `python python/train.py --help`
lists the options.

The combined ladder works the same way, with per-size options:

```
python python/mixed_ladder.py --run runs/NAME --init CHECKPOINT --sizes 13,9 --games 500,1000 ...
```
