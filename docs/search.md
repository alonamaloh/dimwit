# The search

dimwit's search is mostly the standard AlphaZero/KataGo search. What differs is mainly **what it
maximizes**, points rather than the chance of winning, and a few consequences of that choice. The
code is in `src/search/mcts.{h,cpp}` (the sequential reference) and `src/search/parallel.{h,cpp}`
(the one every program uses).

## What everybody does

These are standard in AlphaZero, Leela Zero or KataGo, and dimwit does them in the usual way.

| Technique | Where it comes from |
|---|---|
| PUCT selection: Q(a) + c · P(a) · √N / (1 + N(a)) | AlphaGo Zero / AlphaZero |
| Dirichlet noise on the root priors in self-play (total α 10.83, weight 0.25) | AlphaZero; total α scaled with the number of moves as in KataGo |
| First-play urgency: unvisited moves start below the parent's value | Leela Zero, KataGo |
| Forced playouts at a noised root (k_f = 2), then pruning them from the policy target | KataGo |
| Policy softmax temperature for the priors | KataGo (at the root), Leela Chess Zero (its policy softmax temperature) |
| A random board symmetry for each network evaluation | AlphaGo Zero |
| Tree reuse: the chosen move's subtree is kept for the next move | Standard |
| Many leaves in flight at once, batched for the GPU, with several search threads on one tree | Standard (virtual loss in Leela Zero, KataGo) |
| Counting in-flight descents in the visit counts without changing Q, instead of a virtual loss | WU-UCT (Liu et al., ICLR 2020) |
| Early stop once the runner-up cannot catch the most visited move | Standard time management |
| Exploration scaled by the spread of utility below a node | KataGo (`cpuctUtilityStdevPrior`, `cpuctUtilityStdevScale`, on by default in its configs); see below |

## What is specific to dimwit

We checked these against the KataGo paper and source, Leela Zero, Leela Chess Zero and a web search
(December 2026). Where we found prior work, we say so below. Not finding something is not proof
that it is new, so corrections are welcome.

### It maximizes points, with values in points

The value of a position is the **expected final area margin** for the player to move, before komi,
in points. There is no value head: the margin is the sum of tanh(ownership logit) over the board,
the expected final owner of every point (see [architecture.md](architecture.md)). A finished game
is worth its exact margin.

Self-play and the training ladder maximize this margin alone. Engines trained by self-play usually
maximize the chance of winning. KataGo adds a score term to that, but winning stays its main
objective. SAI pushes for bigger wins with artificial bonus points, and score as a reward has been
studied (Pasqualini et al., "Score vs. Winrate in Score-Based Games", 2022). Deriving the value from
summed ownership, with no value head, is the part we have not seen elsewhere.

Programs that play against others (`gtp`, `match`) can also value winning:

```
utility = (margin + K · win) · C / (K + C)
```

- **win** is in [−1, 1]. It comes from the network's final-margin distribution at the game's komi:
  P(margin > komi) − P(margin < komi), so a draw is worth zero.
- **C** converts winning into points. It is the inverse slope of win against margin near an even
  game, measured on held-out positions each time a network is exported, and stored in the network
  file.

Because of C, one point of margin is worth one point of utility near an even game, whatever K is,
so the search constants need no retuning. K = 0 is the pure score search. The CGOS bots use
K = 20, which mostly cares about winning but still prefers bigger wins.

### Exploration measured in standard deviations

The exploration term is scaled by the standard deviation of the values seen below each node:

```
σ² = (w0 · σ_prior² + M2) / (w0 + visits)        w0 = 2 visits; M2 = sum of squared deviations
σ_eff = √(σ² + σ_min²)                            σ_min = 0.5 points
score(a) = Q(a) + k · σ_eff · P(a) · √(N + 0.01) / (1 + N(a))
```

The utility is in points, so its spread differs enormously between positions: half a point in a
quiet endgame, forty points in a big fight. A fixed exploration constant would explore far too
much in one and far too little in the other. Measured in standard deviations, the same k works
everywhere. The ladder uses k = 3.5 (2.5 before generation 55, and still the engine's default), chosen by
tuning matches. First-play urgency
is measured in the same units (0.5 σ below the parent).

**This is not new.** KataGo scales its exploration by the observed standard deviation of utility
in the same way (`cpuctUtilityStdevPrior`, `cpuctUtilityStdevScale`), and a 2025 paper studies the
idea for MCTS in general ("Investigating Scale Independent UCT"). In dimwit the scaling is
complete rather than partial, because its utility is in points, but the idea is KataGo's.

### Priors softened at every node, with a uniform share

The priors are (1 − u) · softmax(logits / T) + u / (number of legal moves), at every node. The
ladder uses T = 1.4 and u = 2%. Self-play then keeps reading moves the network dismisses, which
matters for life-and-death moves the network has not learned yet. A policy temperature is common
(see above). We have not seen the uniform share elsewhere, but it is a small change.

### Passing and the end of the game

- **After the opponent passes,** the player to move can end the game at once, at its exact score.
  The search uses that exact value as a floor on the network's value of the position (the "pass
  floor"). A network that misjudges a finished-looking board then cannot talk the search into a
  worse move.
- **Self-play never resigns,** and games are played to the bitter end under Tromp-Taylor rules, so
  every game ends with an exact score.
- **Human-style passing,** for the play page only (`gtp --human-scoring`; new and not thoroughly
  tested): finished games are scored with the stones the network judges dead removed, and
  whoever ends the game gets half a point, so the engine passes when a person would instead of
  capturing dead stones first. Self-play and the CGOS bots never use it.

### Parallel search details

- **A reservation raises the visit counts but leaves Q alone** (as in WU-UCT, above). A thread
  descending through a node reserves its path for the leaf it submits. That raises the
  exploration denominators but does not change the mean value, which a "virtual loss" would.
- **Threads wait for a pending best move.** If the best move is still waiting for its first
  evaluation, a thread waits for it instead of searching a worse move.
- **Same choices as the sequential search.** With one thread, one leaf in flight and no random
  symmetry, the parallel search selects exactly what the sequential `Search` does
  (`tests/test_parallel.cpp` checks this).

## Settings

| Setting | Self-play (13x13 ladder) | CGOS bots |
|---|---|---|
| Utility | Margin only (K = 0) | K = 20 |
| Visits | 400 full, 80 cheap (playout cap randomization, 25% full) | By the clock, pondering on the opponent's time |
| Exploration k | 3.5 | 2.5 (the default) |
| Prior temperature, uniform share | 1.4, 2% | 1.4, 2% on the 13x13 bots; 1, 0 by default |
| Root noise, forced playouts | Full searches only | No |
| Move choice | Most visited; variety comes from 5 random opening moves | Most visited |
