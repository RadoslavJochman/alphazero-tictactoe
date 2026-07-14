namespace AlphaZeroTicTacToe
{
    /// <summary>
    /// Hyper-parameters for MCTS search and AlphaZero training.
    /// Replaces the old stringly-typed Dictionary&lt;string, double&gt;.
    /// </summary>
    public class AlphaZeroConfig
    {
        /// <summary>Exploration constant in the PUCT formula.</summary>
        public double C { get; init; } = 1.2;
        /// <summary>MCTS simulations per move.</summary>
        public int NumSearches { get; init; } = 10;
        /// <summary>Residual blocks in the network.</summary>
        public int NumResBlocks { get; init; } = 6;
        /// <summary>Channels (hidden width) in the network.</summary>
        public int NumHidden { get; init; } = 256;
        /// <summary>Outer self-play -> train iterations.</summary>
        public int NumIterations { get; init; } = 1;
        /// <summary>Self-play games per iteration.</summary>
        public int NumSelfPlayIterations { get; init; } = 200;
        /// <summary>Training epochs over each self-play batch.</summary>
        public int NumEpochs { get; init; } = 150;
        /// <summary>Mini-batch size for training.</summary>
        public int BatchSize { get; init; } = 512;
        /// <summary>Temperature applied to visit counts when sampling moves.</summary>
        public double Temperature { get; init; } = 1.2;
        /// <summary>Games searched simultaneously in the parallel path.</summary>
        public int NumParallelGames { get; init; } = 100;
        /// <summary>Weight of Dirichlet exploration noise at the root.</summary>
        public double DirichletEpsilon { get; init; } = 0.25;
        /// <summary>Concentration of the Dirichlet noise.</summary>
        public double DirichletAlpha { get; init; } = 0.3;
    }
}
