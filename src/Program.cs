using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using static TorchSharp.torch.nn.functional;
using static TorchSharp.TensorExtensionMethods;
using System.Diagnostics;

namespace AlphaZeroTicTacToe
{
    /// <summary>Entry point: configures and runs AlphaZero training.</summary>
    internal class Program
    {

        static void Main(string[] args)
        {
            AlphaZeroConfig config = new AlphaZeroConfig
            {
                C = 1.2,
                NumSearches = 10,
                NumResBlocks = 6,
                NumHidden = 256,
                NumIterations = 1,
                NumSelfPlayIterations = 200,
                NumEpochs = 150,
                BatchSize = 512,
                Temperature = 1.2,
                NumParallelGames = 100,
                DirichletEpsilon = 0.25,
                DirichletAlpha = 0.3,
            };

            string savePath = "models/";
            Directory.CreateDirectory(savePath);

            Game game = new Game();
            Device device = cuda.is_available() ? new Device("cuda") : new Device("cpu");

            ResNet model = new ResNet(game, config.NumResBlocks, config.NumHidden, device);
            // model.load("models/model_best.dat");   // uncomment to resume from a saved model
            Adam optimizer = new Adam(model.parameters());
            Encoder encoder = new Encoder();

            AlphaZeroParallel alphaZero = new AlphaZeroParallel(model, optimizer, encoder, game, config);

            Stopwatch watch = Stopwatch.StartNew();
            alphaZero.Learn(savePath);
            watch.Stop();
            Console.WriteLine("Training time: {0:F1}s", watch.ElapsedMilliseconds / 1000.0);
        }
    }
}
