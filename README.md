# AlphaZero — Tic-Tac-Toe / Piškvorky (6×6, four-in-a-row)

A from-scratch C# implementation of the **AlphaZero** self-play reinforcement-learning
algorithm, applied to a 6×6 "four-in-a-row" board (generalized tic-tac-toe / *piškvorky*).
A residual neural network learns to play purely from self-play, guided by Monte-Carlo Tree
Search — with no human games and no hand-written heuristics.

Built with .NET 8 and [TorchSharp](https://github.com/dotnet/TorchSharp).

![Demo](assets/demo.gif)

> The trained network + MCTS playing a game against itself.

---

## Overview

The agent improves through the standard AlphaZero loop:

1. **Self-play.** The current network plays games against itself. Each move is chosen by
   Monte-Carlo Tree Search, whose search is guided by the network's policy and value outputs.
2. **Data.** Every position is stored with the MCTS visit-count distribution as a policy
   target and the eventual game result as a value target.
3. **Training.** The network is trained to match those targets — policy by cross-entropy,
   value by mean-squared error.
4. Repeat, each generation playing against a stronger version of itself.

## The game

A 6×6 board; players alternately place X and O; the first to line up **four in a row**
(horizontally, vertically, or diagonally) wins, and a full board is a draw. It belongs to the
m,n,k-game family — larger and less trivial than 3×3 tic-tac-toe, which is a solved draw.

## How it works

- **Network** (`ResNet`): a shared residual trunk feeding two heads — a **policy head**
  (a distribution over the 36 cells) and a **value head** (`tanh`, the expected outcome from
  the side-to-move's perspective).
- **Board encoding** (`Encoder`): three planes — opponent's pieces, empty cells, and current
  player's pieces — always from the side-to-move's perspective.
- **Search** (`NNMCTS`): PUCT selection using the network's priors and values, with Dirichlet
  noise added at the root for exploration during self-play.
- **Baseline** (`MCTS`): a plain Monte-Carlo Tree Search with random roll-outs and no network,
  useful as a point of comparison.
- **Self-play** comes in a sequential (`AlphaZero`) and a batched/parallel (`AlphaZeroParallel`)
  variant; the parallel one searches many games simultaneously for speed.

## Requirements

- [.NET SDK 8](https://dotnet.microsoft.com/) or newer
- TorchSharp — restored automatically from NuGet on first build (the native libtorch runtime
  is a few hundred MB, so the first restore takes a while)
- A CUDA GPU is used automatically if available; otherwise it runs on CPU

## Build

```bash
dotnet build -c Release ./src
```

## Train

```bash
dotnet run -c Release --project src
```

Training prints the policy and value loss each epoch and writes checkpoints to `models/` as
`model_<n>.dat`. All hyper-parameters live in `AlphaZeroConfig` (constructed in
`Program.Main`) — see [Configuration](#configuration).

## Watch it play

Once you have a trained model, run the play demo — it plays a full game (network + MCTS on
both sides) and prints the board after every move:

```bash
dotnet run -c Release --project src -- play models/model_200.dat
```

## Configuration

`AlphaZeroConfig` fields (with defaults):

| Field | Meaning |
|---|---|
| `C` | PUCT exploration constant |
| `NumSearches` | MCTS simulations per move |
| `NumResBlocks`, `NumHidden` | network depth / width |
| `NumIterations` | self-play → train cycles |
| `NumSelfPlayIterations` | self-play games per cycle |
| `NumEpochs`, `BatchSize` | training epochs / batch size |
| `Temperature` | exploration when sampling self-play moves |
| `NumParallelGames` | games searched at once (parallel path) |
| `DirichletEpsilon`, `DirichletAlpha` | root exploration noise |

For stronger play, raise `NumSearches` (into the hundreds) and `NumIterations`. For a quick
smoke test, shrink `NumHidden`, `NumResBlocks`, `NumSelfPlayIterations`, and `NumEpochs`.

## Project structure

```
src/
├── Program.cs           # entry point: configure + run training or the play demo
├── AlphaZeroConfig.cs   # hyper-parameters
├── Game.cs              # 6x6 four-in-a-row rules + board encoder
├── Network.cs           # ResNet (policy + value heads) and residual block
├── Mcts.cs              # plain MCTS and neural MCTS (sequential + parallel)
└── AlphaZero.cs         # self-play training loops
```

## Notes & possible improvements

- The `tanh` value is from the side-to-move's perspective; it is negated as it propagates up
  the alternating levels of the tree.
- Natural extensions: larger boards and win lengths; an arena that pits each new network
  against the previous best and keeps it only if it wins; temperature annealing over a game;
  and evaluation against the plain-MCTS baseline to quantify the network's strength.

## License

MIT — see [LICENSE](LICENSE).

## Author

Radoslav Jochman