namespace AlphaZeroTicTacToe
{
    /// <summary>
    /// Hyper-parameters for MCTS search and AlphaZero training.
    /// This is the single source of truth — Program.Main constructs it with `new AlphaZeroConfig()`.
    /// </summary>
    public class AlphaZeroConfig
    {
        /// <summary>Exploration constant in the PUCT formula.</summary>
        public double C { get; init; } = 1.2;

        /// <summary>
        /// MCTS simulations per move. This sets the quality of the policy targets the network
        /// learns to imitate, so it matters more than network size on a board this small.
        /// </summary>
        public int NumSearches { get; init; } = 400;

        /// <summary>Residual blocks in the network.</summary>
        public int NumResBlocks { get; init; } = 6;

        /// <summary>Channels (hidden width) in the network.</summary>
        public int NumHidden { get; init; } = 128;

        /// <summary>Outer self-play -> train iterations.</summary>
        public int NumIterations { get; init; } = 50;

        /// <summary>Self-play games per iteration.</summary>
        public int NumSelfPlayIterations { get; init; } = 2048;

        /// <summary>
        /// Games searched simultaneously. Every network call evaluates this many positions.
        /// </summary>
        public int NumParallelGames { get; init; } = 2048;

        /// <summary>
        /// How many recent self-play iterations to train on. With 1 the network overfits each
        /// fresh sample and forgets the last one; a window of a few iterations keeps the value
        /// targets stable.
        /// </summary>
        public int ReplayBufferIterations { get; init; } = 5;

        /// <summary>
        /// Training epochs over the replay buffer each iteration. Keep this low: with a window
        /// of N iterations every position is already revisited across N rounds, so a high epoch
        /// count re-fits the same data many times over.
        /// </summary>
        public int NumEpochs { get; init; } = 5;

        /// <summary>Mini-batch size for training.</summary>
        public int BatchSize { get; init; } = 512;

        /// <summary>
        /// Temperature applied to visit counts when sampling self-play moves. 1.0 samples in
        /// proportion to visits; above 1.0 flattens the distribution and injects extra
        /// randomness into every move, including won endgames, which corrupts value targets.
        /// </summary>
        public double Temperature { get; init; } = 1.0;

        /// <summary>Weight of Dirichlet exploration noise at the root. Set to 0 for a deterministic demo.</summary>
        public double DirichletEpsilon { get; init; } = 0.25;

        /// <summary>Concentration of the Dirichlet noise.</summary>
        public double DirichletAlpha { get; init; } = 0.3;
        
        /// <summary>Initial learning rate for the Adam optimizer.</summary>
        public double InitialLearningRate { get; init; } = 0.001;

        /// <summary>
        /// Learning rate decay factor (gamma) applied by the scheduler after each iteration.
        /// e.g., 0.95 means the LR will drop by 5% each macro-iteration.
        /// </summary>
        public double LearningRateDecay { get; init; } = 0.95;
    }
}
