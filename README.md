# AlphaZero — 8×8 Five-in-a-Row with the Pie Rule

A from-scratch C# implementation of **AlphaZero**: a residual network learns to play 8×8
five-in-a-row purely by playing against itself, guided by Monte-Carlo Tree Search. No human
games, no opening book, no hand-written heuristics — the only thing it is told is the rules.

Built with .NET 8 and [TorchSharp](https://github.com/dotnet/TorchSharp).

The trained network playing itself: 64 moves, every forced threat answered, drawn on a full board.

![Demo](assets/demo.gif)

---

## The game

Players alternate placing stones on an 8×8 grid; the first to line up **five** — horizontally,
vertically, or diagonally — wins. A full board is a draw.

**The pie rule.** Moving first is an advantage in games of this family, so the second player
may, *on their first turn only*, take over the opening stone instead of replying to it. This
makes the opening move worth roughly nothing: play something strong and it simply gets stolen.

This is more than a footnote, it shows up in what the agent learned. Early checkpoints opened
near the centre and were promptly swapped. The final model opens away from the centre and the
swap is declined. It worked out on its own that under the pie rule you should *not* open
strongly.

## Play against it

Three checkpoints from different points in training are included, so you can pick your
opposition:

| model | trained | how it plays |
|---|---|---|
| `weak.dat` | 7 iterations | scattered; leaves winning lines unblocked |
| `normal.dat` | 22 iterations | blocks some threats but not all — this is the one that likes the swap |
| `strong.dat` | 50 iterations | answers forced threats reliably |

```bash
dotnet run -c Release --project src -- play-human src/models/strong.dat
```

You are **O** and reply to the model's opening — which is exactly when the pie rule is on offer.
Enter moves as `x y` (column then row, both 0-based), or `swap` to take over the opening stone:

```
Your move ("x y", or "swap" to take over the opening stone): 3 4
```

Add `x` to play first instead: `-- play-human src/models/strong.dat x`.

## Watch it play itself

```bash
dotnet run -c Release --project src -- play src/models/strong.dat
```

Playing `weak.dat` against itself next to `strong.dat` is the quickest way to see what 43
iterations of self-play bought.

## How it works

The agent improves through the standard AlphaZero loop:

1. **Self-play.** The current network plays games against itself, choosing each move by MCTS
   whose search is guided by the network's policy and value outputs.
2. **Data.** Every position is stored with the MCTS visit-count distribution as a policy target
   and the eventual game result as a value target.
3. **Training.** The network is fitted to those targets — policy by cross-entropy, value by MSE.
4. Repeat, each generation playing a stronger version of itself.

**Network** (`ResNet`) — a shared residual trunk feeding a **policy head** (a distribution over
the 64 cells plus the swap) and a **value head** (`tanh`, the expected result from the side to
move's point of view).

**Encoding** (`Encoder`) — four 8×8 planes: opponent's stones, empty cells, current player's
stones, and a constant plane marking whether the swap is still available. That fourth plane is
load-bearing: a swap negates the stones rather than adding one, so the board before and after a
swap is *identical*, and without the plane the network could not tell the two apart.

**Search** (`NNMCTS`, `NNMCTSParallel`) — PUCT selection using the network's priors and values,
with Dirichlet noise at the root during self-play. The parallel variant searches many games at
once so each network call evaluates a full batch.

**Baseline** (`MCTS`) — plain Monte-Carlo Tree Search with random roll-outs and no network, for
comparison.

## Results

Trained for **50 iterations × 2048 self-play games** (~102k games, ~14 h on a Quadro P2000):

| | start | end |
|---|---|---|
| policy loss | 3.98 | ~1.30 |
| value loss | 0.89 | ~0.36 |
| moves per game | 33 | 48 |

Games getting *longer* is the interesting metric, it means defence is improving faster than
attack, so positions stop collapsing early.

Tactically, the final model reliably answers forced threats. In the demo game above it faced
four positions where the opponent threatened an immediate five and blocked all four. Earlier
checkpoints did not: at iteration 27 the model missed a win-in-one; at iteration 30 it found
wins and contiguous fours but still missed a *gapped* four (`X.XXX`); by iteration 50 those
misses are gone.

## Requirements

- [.NET SDK 8](https://dotnet.microsoft.com/) or newer
- TorchSharp — restored from NuGet on first build (the native libtorch runtime is a few hundred
  MB, so the first restore takes a while)
- A CUDA GPU is used automatically if present; otherwise it runs on CPU

## Build

```bash
dotnet build -c Release ./src
```

## Train

```bash
dotnet run -c Release --project src
```

Prints the policy and value loss each epoch and writes a checkpoint to `models/` every
iteration. All hyper-parameters live in `AlphaZeroConfig`.

## Configuration

`AlphaZeroConfig` is the single source of truth. The ones that matter most:

| field | meaning |
|---|---|
| `NumSearches` | MCTS simulations per move — sets the quality of the policy targets |
| `NumIterations` | self-play → train cycles |
| `NumSelfPlayIterations` | games per iteration |
| `NumParallelGames` | games searched at once (raise it until CUDA runs out of memory) |
| `ReplayBufferIterations` | how many recent iterations to train on |
| `NumEpochs`, `BatchSize` | training passes / batch size |
| `Temperature`, `TemperatureMoves` | exploration in the opening, greedy after |
| `DirichletEpsilon`, `DirichletAlpha` | root exploration noise |
| `InitialLearningRate`, `LearningRateDecay` | Adam LR and per-iteration decay |

**For playing rather than training**, set `DirichletEpsilon = 0` (no exploration noise) and
raise `NumSearches` — 5000 makes each move take a few seconds and plays visibly better. Neither
requires retraining: search depth at play time is independent of the weights.

## Project structure

```
src/
├── Program.cs           # entry point: train / play / play-human
├── AlphaZeroConfig.cs   # hyper-parameters
├── Game.cs              # rules, pie rule, and the board encoder
├── Network.cs           # ResNet (policy + value heads)
├── Mcts.cs              # plain MCTS and neural MCTS (sequential + parallel)
├── AlphaZero.cs         # self-play, training loop, replay buffer
└── models/              # weak.dat, normal.dat, strong.dat
```

## Implementation notes

The game logic and the search tree are **plain C#** — `int[64]` boards, no tensors. Tensors
appear in exactly two places: encoding a batch, and the network call itself. An earlier version
represented the board as a tensor, which meant every cell read dispatched through the native
library; moving the hot path to ordinary arrays made self-play about **35× faster** with
identical learning curves. Node positions are also derived lazily from the parent, since a
search visits only a handful of each node's 65 children.

## Possible improvements

- An arena that pits each new network against the previous best and keeps it only if it wins
- Evaluating NN-MCTS against the plain-MCTS baseline to quantify what the network contributes
- Virtual loss, to batch multiple leaves from within a single tree per network call
- Board symmetries (8× dihedral) as training-data augmentation

## License

MIT — see [LICENSE](LICENSE).

## Author

Radoslav Jochman