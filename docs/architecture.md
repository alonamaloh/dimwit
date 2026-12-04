# The network

This describes the network the 13x13 ladder trained until 2026-12-04. Its variant name is
`swiglu_b14_c128_h192_chain_reply_score_ladder_soft_m361` (`python/gonet/arch.py`). The same
architecture, with a smaller score head, plays 9x9. The combined ladder (13x13 and 9x9 together, see
[training.md](training.md#the-combined-ladder-since-december-2026)) trains the same design 1.5 times wider:
`swiglu_b14_c192_h288_chain_reply_score_ladder_soft_m361`, 192 channels and an MLP width of 288. The numbers
below are for the 128-channel network.

| | |
|---|---|
| Trunk | 14 residual blocks, 128 channels, each a 3x3 convolution then a SwiGLU MLP of width 192 |
| Extra layers | 7 chain layers (after blocks 1, 3, ..., 13); 4 global pooling layers (after blocks 3, 7, 11, 13) |
| Normalization | RMSNorm, no batch statistics |
| Inputs | 26 planes per point plus 1 global input; no move history |
| Outputs | Move, ownership of every point, final-margin distribution, opponent's reply, soft move (the last two for training only) |
| Parameters | 3.70M (3.56M for 9x9, whose score head covers margins up to ±81 rather than ±361) |
| Inference | Our own CUDA kernels, half-precision activations (`src/nn/cuda_net.cu`) |

Everything is computed from the point of view of the player to move, and nothing depends on the
board size, so one network runs on 9x9, 13x13 and 19x19.

```mermaid
flowchart TD
    IN["Inputs: 26 planes per point + 'last move was a pass'"] --> STEM["3x3 convolution, 26 → 128<br/>+ linear map of the global input"]
    STEM --> B["14 residual blocks<br/>(3x3 convolution, SwiGLU MLP)"]
    B -. "after odd blocks" .-> CH["Chain layer"]
    B -. "after blocks 3, 7, 11, 13" .-> GP["Global pooling"]
    B --> FN["RMSNorm, SiLU"]
    FN --> H["1x1 convolution → 32 policy + 32 pooled + 64 ownership channels"]
    H --> POL["Move logits (every point + pass)"]
    H --> OWN["Ownership logits per point<br/>tanh = expected owner"]
    OWN --> VAL["Search value = Σ tanh(ownership)<br/>= expected final margin"]
    FN --> SC["Score head: 723-way softmax over the<br/>final margin −361 … +361"]
    OWN --> SC
    SC --> WIN["Win value at any komi<br/>P(margin > komi) − P(margin < komi)"]
    H --> REP["Opponent's reply (training only)"]
    H --> SOFT["Soft policy (training only)"]
```

## Inputs

The engine sends five integer planes, and the network turns them into 26 feature planes itself
(`gonet.model.encode`, mirrored in the CUDA encode kernel):

| Planes | Feature |
|---|---|
| 1 | All ones. With zero padding outside the board this marks the edge. |
| 2 | My stones, their stones |
| 9 | Liberties of the chain at the point: one-hot 1 to 7, 8 or more, and √liberties / 8 |
| 8 | Size of the chain at the point: one-hot 1 to 6, 7 or more, and √size / 8 |
| 1 | Points where a move is illegal by positional superko |
| 5 | Ladder codes, one-hot (below) |
| **26** | |

One global input says whether the last move was a pass, so the network can tell when a pass
would end the game. There are no previous positions, so a position gets the same evaluation
however it was reached.

The **ladder codes** come from an exact ladder reader (`src/go/ladder.cpp`). Training calls the
same C++ code through a small shared library, so the network sees exactly the codes the engine
computes:

1. My chain in atari that cannot escape, even though I move first.
2. Their two-liberty chain that a ladder I start now captures.
3. My two-liberty chain that a ladder they started would capture.
4. An empty point where I can start a ladder that works.
5. Their chain in atari that could not escape even if they moved first.

## Trunk

**Stem.** A 3x3 convolution from 26 to 128 channels, plus a linear map of the global input
added at every point.

**Residual blocks.** Each of the 14 blocks has two pre-normalized residual branches:

```
x = x + Conv3x3(SiLU(RMSNorm(x)))                      128 → 128
g, v = split(Conv1x1(RMSNorm(x)))                     128 → 2 × 192
x = x + Conv1x1(SiLU(g) * v)                          192 → 128
```

The 3x3 convolution moves information between neighbouring points. The SwiGLU MLP mixes
channels within each point, which is cheaper than a second 3x3 convolution. Every branch's
last layer starts at zero, so each block starts as the identity. RMSNorm has no batch
statistics, so the network behaves the same in training and in inference at any batch size.

**Chain layers** (after blocks 1, 3, 5, 7, 9, 11, 13). A convolution only sees a 3x3
neighbourhood, so a long chain needs many layers before its far ends can learn about each other.
A chain layer connects all the stones of each chain directly:

- From the first 32 channels (normalized, then ReLU), each chain computes 5 summaries per channel:
  the sum (as log(1 + sum)), mean and max over its stones, and the sum (as log(1 + sum)) and max
  over its liberties.
- Two linear maps of these 160 numbers go back to 128 channels. One is added at every stone of
  the chain, the other at every liberty.

An empty point next to several chains receives all their messages, so chains that share a
liberty exchange information through it, as in a semeai. The chains and liberties are
recomputed exactly from the stones for each position.

**Global pooling** (after blocks 3, 7, 11, 13). The first 32 channels are normalized and pooled
over the board as their mean, their mean scaled by (N − 14) / 10 for an N x N board, and their
max. A linear map turns these 96 numbers into 128, added at every point. This carries
whole-board facts, such as who is ahead or where a ko threat might be, to every point. The
size-scaled mean tells the network how large the board is.

After the last block there is a final RMSNorm and a SiLU.

## Heads

One 1x1 convolution from the trunk produces three groups of channels: 32 for moves, 32 to pool
for the moves, and 64 for ownership.

**Moves.** The pooled group is summarized as above (mean, size-scaled mean, max) and mapped to 33
numbers: one bias per move channel, and the pass logit. The move channels, with those biases
added and a ReLU, give one logit per point through a 1x1 convolution.

**Ownership.** A 1x1 convolution from the 64 ownership channels gives one logit per point. The
loss is a binary cross-entropy on 2 × logit with target (1 + owner) / 2, where the owner is +1 or
−1 at the end of the game. That loss is minimized when tanh(logit) is the expected final owner of
the point.

**The search value comes from ownership.** There is no separate value head. Games are played to
the end under area scoring, so the final margin is exactly the sum of the final owners. The
search therefore values a position at Σ tanh(ownership logit), the expected final margin for the
player to move, before komi. Self-play maximizes this.

**Final-margin distribution.** A 1x1 convolution to 32 channels is pooled (96 numbers) and joined
with the mean of tanh(ownership). A hidden layer of 256 (SiLU) then gives a softmax over every
integer final margin from −361 to +361 (723 logits). The training loss treats each threshold s
as a separate yes/no question, "is the margin at least s?", and sums the logistic losses over
all thresholds (`gonet.targets.threshold_loss`). The distribution fixes the chance of winning at
any komi, P(margin > komi) − P(margin < komi), with a draw counting as zero. So one network
serves every komi without being trained for one. Bots that also value winning (`--win-weight K`)
maximize (margin + K · win) · C / (K + C). C converts a win into points; it is measured on
held-out positions and stored in the network file.

**Training-only heads.** These share the move channels and are not exported to the engine:

- **Reply:** the opponent's search distribution at the next move.
- **Soft policy:** the search distribution raised to the power 1/4 and renormalized, as in
  KataGo, so that moves other than the best one also get a useful signal.

## Training

| | |
|---|---|
| Move target | The search's visit distribution, with forced playouts pruned |
| Losses | moves 1, ownership 1.5, soft policy 1, reply 0.15, final margin 0.02 |
| Optimizer | SGD with Nesterov momentum 0.9, batch 512, weight decay 3·10⁻⁵ |
| Learning rate | 0.0125 on the 13x13 ladder, after a warm-up |
| Exported weights | An exponential moving average of the weights (decay 0.999) |
| Data | Each generation's 1,000 games enter a replay window; at most 64 positions per game; each position is trained on about 4 times |

The 13x13 network started from the 9x9 network of the same size. Only the score head's margin range had to
grow, from ±81 to ±361.

## Files

- `python/gonet/arch.py`: the network, its variants, and the export to the engine's file format.
- `python/gonet/model.py`: the input encoding, pooling, and the original batch-norm network.
- `python/gonet/chain.py`: chains and liberties for the chain layers.
- `python/gonet/targets.py`: the final-margin loss and the win value.
- `src/nn/cuda_net.cu`: the CUDA inference. `tests/nn_parity.cpp` and `python/tools/check_parity.py` check it
  against the PyTorch code.
- `src/go/ladder.cpp`: the ladder reader.
