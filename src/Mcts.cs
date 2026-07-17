using System;
using System.Collections.Generic;
using System.Linq;
using TorchSharp;
using static TorchSharp.torch;

namespace AlphaZeroTicTacToe
{
    /// <summary>
    /// Small sampling helpers implemented in plain C#, so the search loop never has to reach
    /// into the tensor library for scalars.
    /// </summary>
    internal static class Sampling
    {
        /// <summary>Standard normal via Box-Muller.</summary>
        private static double NextNormal(Random rng)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = rng.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
        }

        /// <summary>Gamma(shape, 1) via Marsaglia-Tsang.</summary>
        private static double NextGamma(Random rng, double shape)
        {
            if (shape < 1.0)
            {
                // Boost a sub-1 shape into the a >= 1 regime, then scale back.
                double u = rng.NextDouble();
                return NextGamma(rng, shape + 1.0) * Math.Pow(u, 1.0 / shape);
            }

            double d = shape - 1.0 / 3.0;
            double c = 1.0 / Math.Sqrt(9.0 * d);
            while (true)
            {
                double x = NextNormal(rng);
                double v = 1.0 + c * x;
                if (v <= 0) continue;
                v = v * v * v;
                double u = rng.NextDouble();
                if (Math.Log(u) < 0.5 * x * x + d - d * v + d * Math.Log(v))
                {
                    return d * v;
                }
            }
        }

        /// <summary>A symmetric Dirichlet(alpha, ..., alpha) sample of length <paramref name="n"/>.</summary>
        public static float[] Dirichlet(Random rng, int n, double alpha)
        {
            float[] sample = new float[n];
            double sum = 0;
            for (int i = 0; i < n; i++)
            {
                double g = NextGamma(rng, alpha);
                sample[i] = (float)g;
                sum += g;
            }
            if (sum <= 0) sum = 1;
            for (int i = 0; i < n; i++) sample[i] /= (float)sum;
            return sample;
        }

        /// <summary>Samples an index from unnormalised non-negative weights.</summary>
        public static int SampleFromWeights(Random rng, double[] weights)
        {
            double total = 0;
            for (int i = 0; i < weights.Length; i++) total += weights[i];

            if (total <= 0)
            {
                // Unreachable while NumSearches >= 1 (the root always accrues visits). Failing
                // loudly beats silently returning an arbitrary, possibly illegal, cell.
                throw new InvalidOperationException("SampleFromWeights: all weights are zero.");
            }

            double target = rng.NextDouble() * total;
            double running = 0;
            for (int i = 0; i < weights.Length; i++)
            {
                running += weights[i];
                // Strictly greater, and only for a positive weight: with >= a zero-weight entry
                // could be returned when target lands exactly on a cumulative boundary (e.g.
                // target == 0), which would mean playing an illegal move.
                if (weights[i] > 0 && running > target) return i;
            }
            // Floating-point round-off can leave `running` a hair under `target`; fall back to
            // the last action that actually has weight.
            for (int i = weights.Length - 1; i >= 0; i--)
            {
                if (weights[i] > 0) return i;
            }
            return 0;
        }

        /// <summary>Picks a uniformly random index among those marked legal.</summary>
        public static int SampleUniformLegal(Random rng, bool[] validMoves, int validCount)
        {
            int pick = rng.Next(validCount);
            for (int i = 0; i < validMoves.Length; i++)
            {
                if (!validMoves[i]) continue;
                if (pick == 0) return i;
                pick--;
            }
            throw new InvalidOperationException(
                $"SampleUniformLegal: validCount ({validCount}) disagrees with the mask.");
        }
    }

    /// <summary>Shared helpers for turning raw network priors into a legal, normalised policy.</summary>
    internal static class PolicyMath
    {
        /// <summary>Zeroes illegal moves and renormalises in place. Falls back to uniform-over-legal.</summary>
        public static void MaskAndNormalize(float[] policy, bool[] validMoves)
        {
            float sum = 0;
            for (int i = 0; i < policy.Length; i++)
            {
                if (!validMoves[i]) policy[i] = 0f;
                sum += policy[i];
            }

            if (sum > 0)
            {
                for (int i = 0; i < policy.Length; i++) policy[i] /= sum;
                return;
            }

            // The network put all its mass on illegal moves: spread evenly over the legal ones.
            int legal = 0;
            for (int i = 0; i < validMoves.Length; i++) if (validMoves[i]) legal++;
            if (legal == 0) return;
            for (int i = 0; i < policy.Length; i++) policy[i] = validMoves[i] ? 1f / legal : 0f;
        }

        /// <summary>Blends Dirichlet exploration noise into a root policy.</summary>
        public static void AddDirichletNoise(float[] policy, float[] noise, double epsilon)
        {
            for (int i = 0; i < policy.Length; i++)
            {
                policy[i] = (float)((1 - epsilon) * policy[i] + epsilon * noise[i]);
            }
        }
    }

    /// <summary>Plain Monte-Carlo Tree Search with random roll-outs (no neural network).</summary>
    public class MCTS
    {
        private readonly Game game;
        private readonly AlphaZeroConfig config;

        public MCTS(Game game, AlphaZeroConfig config)
        {
            this.game = game;
            this.config = config;
        }

        /// <summary>Returns visit-count probabilities over all actions for <paramref name="state"/>.</summary>
        public virtual double[] Search(GameState state)
        {
            Node root = new Node(game, config, state);

            for (int i = 0; i < config.NumSearches; i++)
            {
                Node node = root;
                while (node.IsFullyExpanded())
                {
                    node = node.Select();
                }

                bool terminated = game.GetTerminated(node.State, node.ActionTaken, out int outcome);
                double value = -outcome;

                if (!terminated)
                {
                    node = node.Expand();
                    value = node.Simulate();
                }
                node.Backpropagate(value);
            }

            double[] actionProbs = new double[game.ActionSize];
            double total = 0;
            foreach (Node child in root.Children)
            {
                actionProbs[child.ActionTaken] = child.VisitCount;
                total += child.VisitCount;
            }
            if (total > 0)
            {
                for (int i = 0; i < actionProbs.Length; i++) actionProbs[i] /= total;
            }
            return actionProbs;
        }
    }

    /// <summary>A node in the plain MCTS tree.</summary>
    public class Node
    {
        private readonly Game game;
        private readonly AlphaZeroConfig config;
        private readonly Node? parent;
        private readonly bool[] expandableMoves;
        private int expandableCount;
        private double valueSum;

        public GameState State { get; }
        public int ActionTaken { get; }
        public List<Node> Children { get; } = new();
        public int VisitCount { get; private set; }

        public Node(Game game, AlphaZeroConfig config, GameState state, Node? parent = null, int actionTaken = -1)
        {
            this.game = game;
            this.config = config;
            this.State = state;
            this.parent = parent;
            this.ActionTaken = actionTaken;
            this.expandableMoves = game.GetValidMoves(state);
            this.expandableCount = game.CountValidMoves(state);
        }

        public bool IsFullyExpanded() => expandableCount == 0 && Children.Count > 0;

        public double GetUcb(Node child)
        {
            // Child values are from the opponent's perspective, hence 1 - (...).
            double q = 1 - ((child.valueSum / child.VisitCount) + 1) / 2;
            return q + config.C * Math.Sqrt(Math.Log(VisitCount) / child.VisitCount);
        }

        public Node Select()
        {
            Node? best = null;
            double bestUcb = double.MinValue;
            foreach (Node child in Children)
            {
                double ucb = GetUcb(child);
                if (ucb > bestUcb)
                {
                    best = child;
                    bestUcb = ucb;
                }
            }
            return best!;
        }

        public Node Expand()
        {
            // Pick a uniformly random action among those not yet expanded.
            int action = Sampling.SampleUniformLegal(Random.Shared, expandableMoves, expandableCount);

            expandableMoves[action] = false;
            expandableCount--;

            GameState childState = game.GetNextState(State, action, 1);
            childState = game.ChangePerspective(childState, -1);

            Node child = new Node(game, config, childState, this, action);
            Children.Add(child);
            return child;
        }

        /// <summary>Plays the position out with uniformly random moves and returns the outcome.</summary>
        public int Simulate()
        {
            bool terminated = game.GetTerminated(State, ActionTaken, out int outcome);
            int value = -outcome;
            if (terminated) return value;

            GameState rollout = State;
            int rolloutPlayer = 1;

            while (true)
            {
                // Must go through the mask: the legal-action count includes the pie-rule swap,
                // which is not a cell, so scanning only the board would mis-index.
                bool[] valid = game.GetValidMoves(rollout);
                int action = Sampling.SampleUniformLegal(Random.Shared, valid, game.CountValidMoves(rollout));

                rollout = game.GetNextState(rollout, action, rolloutPlayer);
                terminated = game.GetTerminated(rollout, action, out outcome);
                value = outcome;
                if (rolloutPlayer == -1) value = -value;
                if (terminated) return value;

                rolloutPlayer = game.GetOpponent(rolloutPlayer);
            }
        }

        public void Backpropagate(double value)
        {
            valueSum += value;
            VisitCount++;
            parent?.Backpropagate(-value);
        }
    }

    /// <summary>A node in the neural MCTS tree, carrying a prior probability from the network.</summary>
    public class NNNode
    {
        private readonly Game game;
        private readonly AlphaZeroConfig config;
        private readonly NNNode? parent;
        private readonly double prior;
        private double valueSum;
        private GameState? state;

        public int ActionTaken { get; }
        public List<NNNode> Children { get; } = new();
        public int VisitCount { get; private set; }

        /// <summary>
        /// The position at this node, derived from the parent on first access and then cached.
        /// Expansion creates a child per legal action — 65 of them here — but a search only ever
        /// visits a handful, so materialising every child's board up front would allocate tens of
        /// gigabytes per move. Nodes are always reached through their parent, which has already
        /// been materialised, so this stays O(1).
        /// </summary>
        public GameState State
        {
            get
            {
                if (state == null)
                {
                    GameState next = game.GetNextState(parent!.State, ActionTaken, 1);
                    state = game.ChangePerspective(next, -1);
                }
                return state.Value;
            }
        }

        /// <summary>Creates a search root from a known position.</summary>
        public NNNode(Game game, AlphaZeroConfig config, GameState state, int visitCount = 0)
        {
            this.game = game;
            this.config = config;
            this.state = state;
            this.parent = null;
            this.ActionTaken = -1;
            this.prior = 0;
            this.VisitCount = visitCount;
        }

        /// <summary>Creates a child; its position is computed lazily from <paramref name="parent"/>.</summary>
        private NNNode(Game game, AlphaZeroConfig config, NNNode parent, int actionTaken, double prior)
        {
            this.game = game;
            this.config = config;
            this.state = null;
            this.parent = parent;
            this.ActionTaken = actionTaken;
            this.prior = prior;
            this.VisitCount = 0;
        }

        public bool IsFullyExpanded() => Children.Count > 0;

        public double GetUcb(NNNode child)
        {
            double q = child.VisitCount == 0
                ? 0
                : 1 - ((child.valueSum / child.VisitCount) + 1) / 2;
            return q + config.C * child.prior * (Math.Sqrt(VisitCount) / (child.VisitCount + 1));
        }

        public NNNode Select()
        {
            NNNode? best = null;
            double bestUcb = double.MinValue;
            foreach (NNNode child in Children)
            {
                double ucb = GetUcb(child);
                if (ucb > bestUcb)
                {
                    best = child;
                    bestUcb = ucb;
                }
            }
            return best!;
        }

        /// <summary>Creates one child per action with non-zero prior. No boards are built here.</summary>
        public void Expand(float[] policy)
        {
            for (int action = 0; action < policy.Length; action++)
            {
                if (policy[action] <= 0) continue;
                Children.Add(new NNNode(game, config, this, action, policy[action]));
            }
        }

        public void Backpropagate(double value)
        {
            valueSum += value;
            VisitCount++;
            parent?.Backpropagate(-value);
        }
    }

    /// <summary>
    /// Neural-network-guided MCTS for a single position.
    ///
    /// The tree is pure C#; the network is consulted through <see cref="Evaluate"/>, which is the
    /// only place a tensor exists.
    /// </summary>
    public class NNMCTS
    {
        private readonly ResNet model;
        private readonly Game game;
        private readonly AlphaZeroConfig config;
        private readonly Encoder encoder;

        public NNMCTS(Game game, AlphaZeroConfig config, ResNet model, Encoder encoder)
        {
            this.game = game;
            this.config = config;
            this.model = model;
            this.encoder = encoder;
        }

        /// <summary>One network call for one position. Returns the softmaxed priors and the value.</summary>
        private (float[] policy, float value) Evaluate(GameState state)
        {
            using var scope = torch.NewDisposeScope();
            using (torch.no_grad())
            {
                var output = model.forward(encoder.Encode(state, model.Device));
                float[] policy = torch.softmax(output.Item1, 1).cpu().data<float>().ToArray();
                float value = output.Item2.cpu().data<float>()[0];
                return (policy, value);
            }
        }

        public double[] Search(GameState state)
        {
            // visitCount starts at 1 so the sqrt(parent visits) term in PUCT is non-zero on the
            // first simulation; with 0 every child scores exactly 0 and the priors are ignored.
            // This matches NNMCTSParallel, which is the path the network was trained with.
            NNNode root = new NNNode(game, config, state, visitCount: 1);

            (float[] rootPolicy, _) = Evaluate(state);
            if (config.DirichletEpsilon > 0)
            {
                float[] noise = Sampling.Dirichlet(Random.Shared, game.ActionSize, config.DirichletAlpha);
                PolicyMath.AddDirichletNoise(rootPolicy, noise, config.DirichletEpsilon);
            }
            PolicyMath.MaskAndNormalize(rootPolicy, game.GetValidMoves(state));
            root.Expand(rootPolicy);

            for (int i = 0; i < config.NumSearches; i++)
            {
                NNNode node = root;
                while (node.IsFullyExpanded())
                {
                    node = node.Select();
                }

                bool terminated = game.GetTerminated(node.State, node.ActionTaken, out int outcome);
                double value = -outcome;

                if (!terminated)
                {
                    (float[] policy, float leafValue) = Evaluate(node.State);
                    PolicyMath.MaskAndNormalize(policy, game.GetValidMoves(node.State));
                    value = leafValue;
                    node.Expand(policy);
                }
                node.Backpropagate(value);
            }

            double[] actionProbs = new double[game.ActionSize];
            double total = 0;
            foreach (NNNode child in root.Children)
            {
                actionProbs[child.ActionTaken] = child.VisitCount;
                total += child.VisitCount;
            }
            if (total > 0)
            {
                for (int i = 0; i < actionProbs.Length; i++) actionProbs[i] /= total;
            }
            return actionProbs;
        }
    }

    /// <summary>
    /// Batched neural MCTS that searches many self-play games at once.
    ///
    /// Each search step gathers the leaf of every unfinished game and evaluates them all in a
    /// single network call, so the GPU sees a batch of <c>NumParallelGames</c> rather than one
    /// position at a time.
    /// </summary>
    public class NNMCTSParallel
    {
        private readonly ResNet model;
        private readonly Game game;
        private readonly AlphaZeroConfig config;
        private readonly Encoder encoder;

        public NNMCTSParallel(Game game, AlphaZeroConfig config, ResNet model, Encoder encoder)
        {
            this.game = game;
            this.config = config;
            this.model = model;
            this.encoder = encoder;
        }

        /// <summary>
        /// The single tensor boundary: encode a batch of positions, run the network, and bring
        /// the results back as plain arrays in one transfer.
        /// </summary>
        private (float[][] policies, float[] values) Evaluate(IReadOnlyList<GameState> states)
        {
            using var scope = torch.NewDisposeScope();
            using (torch.no_grad())
            {
                var output = model.forward(encoder.Encode(states, model.Device));
                float[] flatPolicy = torch.softmax(output.Item1, 1).cpu().data<float>().ToArray();
                float[] flatValue = output.Item2.cpu().data<float>().ToArray();

                int n = states.Count;
                int actions = game.ActionSize;
                float[][] policies = new float[n][];
                for (int i = 0; i < n; i++)
                {
                    policies[i] = new float[actions];
                    Array.Copy(flatPolicy, i * actions, policies[i], 0, actions);
                }
                return (policies, flatValue);
            }
        }

        public void Search(IReadOnlyList<GameState> neutralStates, SPG[] spGames)
        {
            if (neutralStates.Count != spGames.Length)
            {
                throw new ArgumentException(
                    $"Expected one position per game, got {neutralStates.Count} for {spGames.Length} games.");
            }

            // --- Root: one batched evaluation for every game ---
            (float[][] rootPolicies, _) = Evaluate(neutralStates);

            for (int i = 0; i < spGames.Length; i++)
            {
                float[] policy = rootPolicies[i];
                if (config.DirichletEpsilon > 0)
                {
                    float[] noise = Sampling.Dirichlet(Random.Shared, game.ActionSize, config.DirichletAlpha);
                    PolicyMath.AddDirichletNoise(policy, noise, config.DirichletEpsilon);
                }
                PolicyMath.MaskAndNormalize(policy, game.GetValidMoves(neutralStates[i]));

                spGames[i].Root = new NNNode(game, config, neutralStates[i], visitCount: 1);
                spGames[i].Root!.Expand(policy);
            }

            // --- Simulations ---
            for (int search = 0; search < config.NumSearches; search++)
            {
                // Walk every game's tree down to a leaf.
                for (int j = 0; j < spGames.Length; j++)
                {
                    spGames[j].Node = null;
                    NNNode node = spGames[j].Root!;
                    while (node.IsFullyExpanded())
                    {
                        node = node.Select();
                    }

                    bool terminated = game.GetTerminated(node.State, node.ActionTaken, out int outcome);
                    if (terminated)
                    {
                        node.Backpropagate(-outcome);
                    }
                    else
                    {
                        spGames[j].Node = node;      // needs a network evaluation
                    }
                }

                // Evaluate all pending leaves in one batch.
                List<int> pending = new();
                for (int j = 0; j < spGames.Length; j++)
                {
                    if (spGames[j].Node != null) pending.Add(j);
                }
                if (pending.Count == 0) continue;

                List<GameState> leafStates = new(pending.Count);
                foreach (int j in pending) leafStates.Add(spGames[j].Node!.State);

                (float[][] policies, float[] values) = Evaluate(leafStates);

                for (int k = 0; k < pending.Count; k++)
                {
                    NNNode node = spGames[pending[k]].Node!;
                    float[] policy = policies[k];
                    PolicyMath.MaskAndNormalize(policy, game.GetValidMoves(node.State));
                    node.Expand(policy);
                    node.Backpropagate(values[k]);
                }
            }
        }
    }

    /// <summary>Self-Play Game: per-game position and the memory of positions visited.</summary>
    public class SPG
    {
        public GameState State { get; set; }
        public NNNode? Root { get; set; }
        public NNNode? Node { get; set; }
        public bool Terminated { get; set; }

        private readonly List<GameState> statesMemory = new();
        private readonly List<double[]> probsMemory = new();
        private readonly List<int> playersMemory = new();

        public SPG(Game game)
        {
            State = game.GetInitialState();
            Root = null;
            Node = null;
            Terminated = false;
        }

        public void AddEntry(GameState state, double[] probs, int player)
        {
            statesMemory.Add(state);
            probsMemory.Add(probs);
            playersMemory.Add(player);
        }

        public IReadOnlyList<GameState> GetStates() => statesMemory;
        public IReadOnlyList<double[]> GetProbs() => probsMemory;
        public IReadOnlyList<int> GetPlayers() => playersMemory;
    }
}
