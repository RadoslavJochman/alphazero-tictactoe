using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace AlphaZeroTicTacToe
{
    /// <summary>
    /// Self-play training examples: a position, the MCTS visit-count distribution to imitate,
    /// and the eventual game outcome from that position's point of view.
    ///
    /// Positions are kept as plain boards and only encoded into tensors at training time, in
    /// batches — storing pre-encoded tensors costs ~100x the memory for no benefit.
    /// </summary>
    public class TrainingData
    {
        public List<GameState> States { get; } = new();
        public List<double[]> Probs { get; } = new();
        public List<float> Values { get; } = new();

        public int Count => States.Count;

        public void Add(GameState state, double[] probs, float value)
        {
            States.Add(state);
            Probs.Add(probs);
            Values.Add(value);
        }

        public void Add(TrainingData other)
        {
            States.AddRange(other.States);
            Probs.AddRange(other.Probs);
            Values.AddRange(other.Values);
        }
    }

    /// <summary>Shared training/optimisation logic for the sequential and parallel variants.</summary>
    public abstract class AlphaZeroBase
    {
        protected readonly ResNet model;
        protected readonly Adam optimizer;
        protected readonly torch.optim.lr_scheduler.LRScheduler scheduler;
        protected readonly Game game;
        protected readonly AlphaZeroConfig config;
        protected readonly Encoder encoder;

        protected AlphaZeroBase(ResNet model, Adam optimizer, torch.optim.lr_scheduler.LRScheduler scheduler,
                                Encoder encoder, Game game, AlphaZeroConfig config)
        {
            this.model = model;
            this.optimizer = optimizer;
            this.scheduler = scheduler;
            this.encoder = encoder;
            this.game = game;
            this.config = config;
        }

        /// <summary>Plays out games and returns the positions gathered.</summary>
        protected abstract TrainingData SelfPlay();

        /// <summary>How many times <see cref="SelfPlay"/> is called per training iteration.</summary>
        protected abstract int SelfPlayCallsPerIteration { get; }

        /// <summary>
        /// Reweights visit counts before sampling a self-play move. A temperature of 1 samples in
        /// proportion to visits; near zero it becomes "always play the best move".
        /// </summary>
        protected static double[] ApplyTemperature(double[] probs, double temperature)
        {
            // Treat a near-zero temperature as an explicit argmax. Computing it as pow(p, 1/T)
            // with T = 0.01 means raising to the hundredth power, which only avoids underflowing
            // to all-zeros by luck.
            if (temperature <= 0.02)
            {
                double[] greedy = new double[probs.Length];
                int best = 0;
                for (int i = 1; i < probs.Length; i++)
                {
                    if (probs[i] > probs[best]) best = i;
                }
                greedy[best] = 1;
                return greedy;
            }

            double power = 1.0 / temperature;
            double[] result = new double[probs.Length];
            for (int i = 0; i < probs.Length; i++)
            {
                result[i] = Math.Pow(probs[i], power);
            }
            return result;
        }

        /// <summary>Temperature for a given ply: exploratory in the opening, greedy afterwards.</summary>
        protected double TemperatureForMove(int moveCount) =>
            moveCount < config.TemperatureMoves ? config.Temperature : 0.0;

        /// <summary>Visit-count distribution over actions at a search root.</summary>
        protected double[] GetActionProbs(NNNode root)
        {
            double[] probs = new double[game.ActionSize];
            double total = 0;
            foreach (NNNode child in root.Children)
            {
                probs[child.ActionTaken] = child.VisitCount;
                total += child.VisitCount;
            }
            if (total > 0)
            {
                for (int i = 0; i < probs.Length; i++) probs[i] /= total;
            }
            return probs;
        }

        /// <summary>One pass over the data: shuffle, then fit policy (cross-entropy) and value (MSE).</summary>
        public void Train(TrainingData data)
        {
            int n = data.Count;
            if (n == 0) return;

            int[] order = Enumerable.Range(0, n).ToArray();
            for (int i = n - 1; i > 0; i--)      // Fisher-Yates shuffle
            {
                int j = Random.Shared.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }

            int actions = game.ActionSize;
            float lastPolicyLoss = 0, lastValueLoss = 0, lastLoss = 0;

            for (int start = 0; start < n; start += config.BatchSize)
            {
                int size = Math.Min(config.BatchSize, n - start);

                GameState[] states = new GameState[size];
                float[] flatPolicy = new float[size * actions];
                float[] values = new float[size];

                for (int k = 0; k < size; k++)
                {
                    int idx = order[start + k];
                    states[k] = data.States[idx];
                    double[] p = data.Probs[idx];
                    for (int a = 0; a < actions; a++)
                    {
                        flatPolicy[k * actions + a] = (float)p[a];
                    }
                    values[k] = data.Values[idx];
                }

                using var scope = torch.NewDisposeScope();

                torch.Tensor input = encoder.Encode(states, model.Device);
                torch.Tensor policyTarget = torch.tensor(flatPolicy, new long[] { size, actions }).to(model.Device);
                torch.Tensor valueTarget = torch.tensor(values, new long[] { size, 1 }).to(model.Device);

                var output = model.forward(input);
                torch.Tensor policyLoss = torch.nn.functional.cross_entropy(output.Item1, policyTarget);
                torch.Tensor valueLoss = torch.nn.functional.mse_loss(output.Item2, valueTarget);
                torch.Tensor loss = policyLoss + valueLoss;

                optimizer.zero_grad();
                loss.backward();
                optimizer.step();

                lastPolicyLoss = policyLoss.item<float>();
                lastValueLoss = valueLoss.item<float>();
                lastLoss = loss.item<float>();
            }

            Console.WriteLine("Loss policy: {0}", lastPolicyLoss);
            Console.WriteLine("Loss value: {0}", lastValueLoss);
            Console.WriteLine("Loss: {0}", lastLoss);
        }

        /// <summary>The AlphaZero loop: self-play, train on the result, checkpoint, repeat.</summary>
        public void Learn(string savePath)
        {
            Directory.CreateDirectory(savePath);

            // Replay buffer holding the last N iterations of self-play. Training on only the
            // newest games makes each iteration overfit a small, freshly-generated sample and
            // partially forget the previous one; mixing in recent history keeps the value
            // targets stable and stops rare tactical positions from vanishing after one round.
            // Game outcomes are ground truth, so older entries stay valid targets — only their
            // policy distributions are slightly stale, which is the intended trade.
            Queue<TrainingData> replayBuffer = new();

            for (int iteration = 0; iteration < config.NumIterations; iteration++)
            {
                Console.WriteLine("iteration {0}", iteration);

                TrainingData fresh = new TrainingData();
                model.eval();
                for (int j = 0; j < SelfPlayCallsPerIteration; j++)
                {
                    Console.WriteLine("Self-play {0}", j + 1);
                    fresh.Add(SelfPlay());
                }

                replayBuffer.Enqueue(fresh);
                while (replayBuffer.Count > config.ReplayBufferIterations)
                {
                    replayBuffer.Dequeue();
                }

                TrainingData data = new TrainingData();
                foreach (TrainingData batch in replayBuffer)
                {
                    data.Add(batch);
                }
                Console.WriteLine("training on {0} positions ({1} fresh) from {2} iteration(s)",
                                  data.Count, fresh.Count, replayBuffer.Count);

                model.train();
                for (int epoch = 0; epoch < config.NumEpochs; epoch++)
                {
                    Console.WriteLine("epoch {0}", epoch);
                    Train(data);
                }

                scheduler.step();
                Console.WriteLine("Current LR: {0}", string.Join(",", scheduler.get_last_lr()));

                string path = Path.Combine(savePath, $"model_{config.NumSelfPlayIterations * (iteration + 1)}.dat");
                model.save(path);
            }
        }
    }

    /// <summary>Single-game self-play training loop.</summary>
    public class AlphaZero : AlphaZeroBase
    {
        private readonly NNMCTS nnmcts;

        public AlphaZero(ResNet model, Adam optimizer, torch.optim.lr_scheduler.LRScheduler scheduler,
                         Encoder encoder, Game game, AlphaZeroConfig config)
            : base(model, optimizer, scheduler, encoder, game, config)
        {
            this.nnmcts = new NNMCTS(game, config, model, encoder);
        }

        protected override int SelfPlayCallsPerIteration => config.NumSelfPlayIterations;

        protected override TrainingData SelfPlay()
        {
            TrainingData data = new TrainingData();
            List<GameState> states = new();
            List<double[]> probs = new();
            List<int> players = new();

            GameState state = game.GetInitialState();
            int player = 1;
            int moveCount = 0;

            while (true)
            {
                GameState neutral = game.ChangePerspective(state, player);
                double[] actionProbs = nnmcts.Search(neutral);

                states.Add(neutral);
                probs.Add(actionProbs);
                players.Add(player);

                double[] temperatureProbs = ApplyTemperature(actionProbs, TemperatureForMove(moveCount));
                int action = Sampling.SampleFromWeights(Random.Shared, temperatureProbs);

                state = game.GetNextState(state, action, player);

                if (game.GetTerminated(state, action, out int outcome))
                {
                    // `player` made the final move, so the outcome is from their perspective.
                    for (int i = 0; i < states.Count; i++)
                    {
                        float value = players[i] == player ? outcome : -outcome;
                        data.Add(states[i], probs[i], value);
                    }
                    return data;
                }
                player = game.GetOpponent(player);
                moveCount++;
            }
        }

        /// <summary>
        /// Play against the trained model from the console. Moves are entered as "x y" —
        /// column then row, both 0-based — or "swap" when the pie rule is on offer.
        /// </summary>
        /// <param name="humanPlayer">+1 to play as X (first), -1 to play as O (second).</param>
        public void PlayAgainstHuman(string modelPath, int humanPlayer)
        {
            model.load(modelPath);
            model.eval();

            GameState state = game.GetInitialState();
            int player = 1;

            Console.WriteLine();
            Console.WriteLine("You are {0}.  Enter moves as \"x y\" (column then row, 0-{1}).",
                              humanPlayer == 1 ? "X and move first" : "O and move second",
                              Game.Cols - 1);
            Console.WriteLine("Get {0} in a row to win.", Game.WinLength);
            game.PrintBoard(state);

            while (true)
            {
                int action;
                bool humanTurn = player == humanPlayer;

                if (humanTurn)
                {
                    action = ReadHumanMove(state);
                }
                else
                {
                    Console.WriteLine("\nThinking...");
                    GameState neutral = game.ChangePerspective(state, player);
                    double[] probs = nnmcts.Search(neutral);
                    action = 0;
                    for (int i = 1; i < probs.Length; i++)
                    {
                        if (probs[i] > probs[action]) action = i;
                    }
                }

                state = game.GetNextState(state, action, player);

                string who = humanTurn ? "You" : "Model";
                string mark = player == 1 ? "X" : "O";
                Console.WriteLine(action == game.SwapAction
                    ? $"\n{who} ({mark}) invoked the PIE RULE and swapped!"
                    : $"\n{who} ({mark}) played x={action % Game.Cols} y={action / Game.Cols}");

                game.PrintBoard(state);

                if (game.GetTerminated(state, action, out int outcome))
                {
                    if (outcome == 1)
                    {
                        Console.WriteLine(humanTurn ? "\nYou win!" : "\nThe model wins.");
                    }
                    else
                    {
                        Console.WriteLine("\nDraw - the board is full.");
                    }
                    return;
                }
                player = game.GetOpponent(player);
            }
        }

        /// <summary>Prompts until the person enters a legal move, then returns it as an action index.</summary>
        private int ReadHumanMove(GameState state)
        {
            bool[] valid = game.GetValidMoves(state);
            bool swapOffered = valid[game.SwapAction];

            while (true)
            {
                Console.Write(swapOffered
                    ? "\nYour move (\"x y\", or \"swap\" to take over the opening stone): "
                    : "\nYour move (\"x y\"): ");

                string? line = Console.ReadLine();
                if (line == null) Environment.Exit(0);       // stdin closed / Ctrl-D
                line = line.Trim().ToLowerInvariant();

                if (line == "swap")
                {
                    if (swapOffered) return game.SwapAction;
                    Console.WriteLine("The swap is only offered as a reply to the opening move, and only once.");
                    continue;
                }

                string[] parts = line.Split(new[] { ' ', ',' }, StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length != 2 || !int.TryParse(parts[0], out int x) || !int.TryParse(parts[1], out int y))
                {
                    Console.WriteLine("Enter two numbers, e.g. \"3 4\" for column 3, row 4.");
                    continue;
                }

                if (x < 0 || x >= Game.Cols || y < 0 || y >= Game.Rows)
                {
                    Console.WriteLine($"Coordinates must be between 0 and {Game.Cols - 1}.");
                    continue;
                }

                int action = y * Game.Cols + x;
                if (!valid[action])
                {
                    Console.WriteLine("That square is already taken.");
                    continue;
                }
                return action;
            }
        }

        /// <summary>
        /// Loads a trained model and plays a full game (network + MCTS on both sides), printing
        /// the board after every move so it can be watched or recorded.
        /// </summary>
        public void Play(string modelPath, int moveDelayMs = 700)
        {
            model.load(modelPath);
            model.eval();

            GameState state = game.GetInitialState();
            int player = 1;
            game.PrintBoard(state);

            while (true)
            {
                GameState neutral = game.ChangePerspective(state, player);
                double[] probs = nnmcts.Search(neutral);

                int action = 0;
                for (int i = 1; i < probs.Length; i++)
                {
                    if (probs[i] > probs[action]) action = i;
                }

                state = game.GetNextState(state, action, player);

                Console.WriteLine(action == game.SwapAction
                    ? $"\nPlayer {(player == 1 ? "X" : "O")} invokes the PIE RULE and SWAPS!"
                    : $"\nPlayer {(player == 1 ? "X" : "O")} plays cell {action} (row {action / Game.Cols}, col {action % Game.Cols})");

                game.PrintBoard(state);
                Thread.Sleep(moveDelayMs);

                if (game.GetTerminated(state, action, out int outcome))
                {
                    Console.WriteLine(outcome == 1
                        ? $"\nPlayer {(player == 1 ? "X" : "O")} wins!"
                        : "\nDraw!");
                    return;
                }
                player = game.GetOpponent(player);
            }
        }
    }

    /// <summary>
    /// Parallel self-play training loop: plays <c>NumParallelGames</c> games at once so every
    /// network call evaluates a full batch of positions.
    /// </summary>
    public class AlphaZeroParallel : AlphaZeroBase
    {
        private readonly NNMCTSParallel nnmcts;

        public AlphaZeroParallel(ResNet model, Adam optimizer, torch.optim.lr_scheduler.LRScheduler scheduler,
                                 Encoder encoder, Game game, AlphaZeroConfig config)
            : base(model, optimizer, scheduler, encoder, game, config)
        {
            this.nnmcts = new NNMCTSParallel(game, config, model, encoder);
        }

        protected override int SelfPlayCallsPerIteration =>
            Math.Max(1, config.NumSelfPlayIterations / config.NumParallelGames);

        protected override TrainingData SelfPlay()
        {
            TrainingData data = new TrainingData();

            SPG[] spgs = new SPG[config.NumParallelGames];
            for (int i = 0; i < spgs.Length; i++)
            {
                spgs[i] = new SPG(game);
            }

            int player = 1;
            int moveCount = 0;

            while (true)
            {
                // Only search games that are still running — as games finish, the batch shrinks.
                SPG[] active = spgs.Where(s => !s.Terminated).ToArray();
                if (active.Length == 0) break;

                GameState[] neutralStates = active.Select(s => game.ChangePerspective(s.State, player)).ToArray();
                nnmcts.Search(neutralStates, active);

                double temperature = TemperatureForMove(moveCount);

                foreach (SPG spg in active)
                {
                    double[] actionProbs = GetActionProbs(spg.Root!);
                    spg.AddEntry(spg.Root!.State, actionProbs, player);

                    double[] temperatureProbs = ApplyTemperature(actionProbs, temperature);
                    int action = Sampling.SampleFromWeights(Random.Shared, temperatureProbs);

                    spg.State = game.GetNextState(spg.State, action, player);

                    if (game.GetTerminated(spg.State, action, out int outcome))
                    {
                        spg.Terminated = true;

                        IReadOnlyList<GameState> gameStates = spg.GetStates();
                        IReadOnlyList<double[]> gameProbs = spg.GetProbs();
                        IReadOnlyList<int> gamePlayers = spg.GetPlayers();

                        for (int j = 0; j < gamePlayers.Count; j++)
                        {
                            float value = gamePlayers[j] == player ? outcome : -outcome;
                            data.Add(gameStates[j], gameProbs[j], value);
                        }
                    }
                }
                player = game.GetOpponent(player);
                moveCount++;
            }
            return data;
        }

        public bool AllGameTerminated(SPG[] spgs) => spgs.All(s => s.Terminated);

        public int CountNotTerminatedGames(SPG[] spgs) => spgs.Count(s => !s.Terminated);
    }
}
