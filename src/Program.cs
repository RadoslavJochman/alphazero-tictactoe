using System;
using System.Diagnostics;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.optim;

namespace AlphaZeroTicTacToe
{
    /// <summary>Entry point: trains AlphaZero, or replays a trained model with `play`.</summary>
    internal class Program
    {
        static void Main(string[] args)
        {
            // All hyper-parameters live in AlphaZeroConfig — edit them there.
            AlphaZeroConfig config = new AlphaZeroConfig();

            Game game = new Game();
            Device device = cuda.is_available() ? new Device("cuda") : new Device("cpu");
            Console.WriteLine("CUDA available: {0}  |  device: {1}", cuda.is_available(), device);

            ResNet model = new ResNet(game, config.NumResBlocks, config.NumHidden, device);
            Adam optimizer = new Adam(model.parameters(), lr: config.InitialLearningRate);
            var scheduler = lr_scheduler.ExponentialLR(optimizer, gamma: config.LearningRateDecay);
            Encoder encoder = new Encoder();

            // `play <model.dat>` watches a trained model play itself instead of training.
            if (args.Length > 0 && args[0] == "play")
            {
                string modelPath = args.Length > 1 ? args[1] : "models/model_best.dat";
                new AlphaZero(model, optimizer, scheduler, encoder, game, config).Play(modelPath);
                return;
            }

            AlphaZeroParallel alphaZero = new AlphaZeroParallel(model, optimizer, scheduler, encoder, game, config);

            Stopwatch watch = Stopwatch.StartNew();
            alphaZero.Learn("models/");
            watch.Stop();
            Console.WriteLine("Training time: {0:F1}s", watch.ElapsedMilliseconds / 1000.0);
        }
    }
}
