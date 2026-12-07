# Running the bot on CGOS from another machine

`net.bin` here is the network the CGOS bot plays with. The setup script builds the engine for
the local CPU and GPU, fetches the CGOS client with our draw fix, and writes a private config.

You need an NVIDIA GPU with the CUDA toolkit, CMake, a C++20 compiler, Python 3 and `git`.

```
git clone https://github.com/alonamaloh/dimwit.git
cd dimwit
deploy/cgos/setup.sh BOT_NAME
```

The script asks for the CGOS password and stores it only in the bot's `dimwit.cfg`, which git
ignores. It prints the commands to start the bot, stop it after the current game, and open the
local viewer.

To update, stop the bot, then run `git pull && deploy/cgos/setup.sh BOT_NAME`.

To play a different network from this directory, name it in `NET` the first time. Later runs
keep using it. `ENGINE_FLAGS` adds engine options when the config is first written:

```
NET=net_c192_00693_k20.bin ENGINE_FLAGS="--policy-temperature 1.4 --uniform-prior 0.02" \
    deploy/cgos/setup.sh dimwit-693
```

Engine options worth knowing for CGOS (2026-12-05):

- `--resign-settled 1` resigns when the game is settled and lost: ending it now, with the stones the network
  judges dead removed (as a person would score it), is worth the searched move, and that result loses. So the
  bot does not fill territory in a lost game. Replays of our CGOS games: lost games resign about 30% before
  the end; won games never.
- `--resign-below 0.005 --resign-moves 10` (2026-12-07) also resigns after 10 of the bot's own moves in a row with
  its win probability below 0.5% (needs `--win-weight` above 0, as the setup uses). In all our bots' CGOS games
  this would have resigned 262 lost games, about 22 moves earlier on 9x9 and 52 on 13x13, and given up one draw.
  Both rules can be on together.
- `--fixed-sigma-prior` is on by default since a0bcf14 (every node starts from the root's sigma prior). A bot
  rebuilt after that changes its search; add `--fixed-sigma-prior 0` to keep the earlier one.
- The terminal's "value for mover" includes komi since 3b05f5a, so 0 means an even game.

The bots play 9x9 unless `SIZE=13` is set the first time. That picks the 13x13 server (port 6813,
10 minutes per side) and komi 7.5, and needs a network made for 13x13. Later runs remember it:

```
SIZE=13 NET=net13_00056_k20.bin ENGINE_FLAGS="--policy-temperature 1.4 --uniform-prior 0.02" \
    deploy/cgos/setup.sh dimwit-57
```

Networks for 19x19 (`SIZE=19`: port 6819, komi 7.5, 15 minutes per side), with the final-margin head:

- `net19_gen69_k20.bin` (2026-12-06): the combined ladder's best network after generation 69, exported for
  19x19 (the same weights play 9x9 and 13x13). 19x19 joined the ladder at generation 43 (150 games per
  generation); its 200-game checks: generation 52 beat 42 (19x19 export of the starting weights) by +39.9 +/- 1.9
  points per game, 62 beat 52 by +5.0 +/- 1.8. Its win head's C was fitted on few held-out 19x19 games.

```
SIZE=19 NET=net19_gen69_k20.bin ENGINE_FLAGS="--policy-temperature 1.4 --uniform-prior 0.02 --resign-settled 1 --resign-below 0.005" \
    deploy/cgos/setup.sh dimwit-19-69
```

Networks for 13x13, with the final-margin head for `--win-weight 20`:

- `net13_c0_k20.bin` (bot dimwit-c0): 14 blocks, 192 channels. The combined ladder's starting network
  (2026-12-04), trained offline on the 13x13 ladder's games of generations 178-277 and the 9x9 ladder's of
  730-929 (python/tools/mixed_train.py), so the same file's weights also play 9x9. C = 4.017 at komi 7.5. In
  1,600-game matches without the win head it beat the 13x13 ladder's best network after generation 277 by
  +10.5 +/- 0.5 points per game at equal visits (100) and +8.1 +/- 0.6 at equal time (311 visits against 400;
  it is about 1.3x slower per visit than the 128-channel networks). It needs the current engine, so pull
  before running setup.sh. Set up like dimwit-241, so the two differ mainly in the network:

```
SIZE=13 NET=net13_c0_k20.bin ENGINE_FLAGS="--policy-temperature 1.4 --uniform-prior 0.02" \
    deploy/cgos/setup.sh dimwit-c0
```

- `net13_00240_k20.bin` (bot dimwit-241): the same size. The 13x13 ladder's best network after its generation 241
  (2026-12-03), with about 100 generations of the life-and-death training (deep searches from start positions
  where big groups were misjudged) and a 5% cap on any one family of those positions. C = 4.542 at komi 7.5. On
  the life-and-death collection from CGOS games it judges all 7 contested groups correctly at every visit count
  with these settings. In the ladder's progress matches (100 visits, no win head), the networks from generation 51
  to 241 gained about +9.5 +/- 1.8 points per game. Set up like dimwit-57, so the two differ mainly in the network:

```
SIZE=13 NET=net13_00240_k20.bin ENGINE_FLAGS="--policy-temperature 1.4 --uniform-prior 0.02" \
    deploy/cgos/setup.sh dimwit-241
```

- `net13_00149_k20.bin` (suggested bot dimwit-150, never run): the same size. The 13x13 ladder's network after its
  generation 150, trained with exploration 3.5 since generation 55 and, from generation 138, with deep
  searches from start positions where big groups were misjudged. C = 4.235 at komi 7.5 (win log loss
  0.244 on 25,786 held-out positions of generations 141-150, against 0.356 from the expected margin
  alone). In the ladder's progress matches, the networks from generation 51 to 141 gained about +6.5
  points per game (+69 Elo) at 100 visits without the win head, which is not CGOS's setting. Set up
  like dimwit-57, so the two differ mainly in the network:

```
SIZE=13 NET=net13_00149_k20.bin ENGINE_FLAGS="--policy-temperature 1.4 --uniform-prior 0.02" \
    deploy/cgos/setup.sh dimwit-150
```

- `net13_00056_k20.bin` (bot dimwit-57): 14 blocks, 128 channels. The 13x13 ladder's
  network after its generation 57, which started from the 9x9 ladder's final 128-channel network.
  Its head was trained alongside it, and C = 4.176 was measured at komi 7.5 (win log loss 0.245 on
  24,911 held-out positions, against 0.358 from the expected margin alone). It needs the current
  engine, so pull before running setup.sh.

Networks for 9x9 with the final-margin head, for `--win-weight 20`:

- `net_00375_k20.bin` (bot dimwit-375): 14 blocks, 96 channels, trained through generation 374.
- `net_00437_k20.bin` (bot dimwit-437): 14 blocks, 128 channels, trained through generation 435,
  with the head the ladder trained alongside it, C = 3.383. About 20% slower per visit than
  net_00375.
- `net_c192_00693_k20.bin` (suggested bot dimwit-693): 14 blocks, 192 channels. Retrained on the
  ladder's games of generations 50-693 with the ladder's recipe, starting from the shadow network,
  with the head trained alongside it, C = 3.395 (komi 7 win log loss 0.119, against 0.138 for
  net_00437). It beat the ladder's 128-channel net_00677 by +1.03 +/- 0.41 points per game at equal
  time (400 games; +0.61 +/- 0.37 at equal visits). About 1.3x slower per visit than the
  128-channel networks. It needs the current engine, so pull before running setup.sh; the engine
  is also about 4x faster per visit than before the kernel rewrite of 2026-11-28.

- Run a given bot name on only one machine at a time.
- Use a new name when the network or the hardware changes, because CGOS ratings assume that a
  name keeps the same strength.
- Don't train or run other GPU work on the machine while the bot plays. It would take time from
  the bot's clock.
