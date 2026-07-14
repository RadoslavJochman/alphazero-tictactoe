using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using static TorchSharp.torch.nn.functional;
using static TorchSharp.TensorExtensionMethods;

namespace AlphaZeroTicTacToe
{
    /// <summary>Single-game self-play training loop.</summary>
    public class AlphaZero
    {
        ResNet model;
        Adam optimizer;
        Game game;
        AlphaZeroConfig config;
        NNMCTS nnmcts;
        Encoder encoder;
        StringBuilder sb = new StringBuilder();
        public AlphaZero(ResNet model, Adam optimizer, Encoder encoder, Game game, AlphaZeroConfig config)
        {
            this.model = model;
            this.optimizer = optimizer;
            this.game = game;
            this.config = config;
            this.encoder = encoder;
            this.nnmcts = new NNMCTS(game, config, model, encoder);
        }

        public Tuple<torch.Tensor, torch.Tensor, torch.Tensor> SelfPlay()
        {

            int player = 1;
            torch.Tensor state = game.GetInitialState();
            bool terminated = false;
            torch.Tensor actions = torch.arange(game.ActionSize);
            Tensor[] statesMemory = new Tensor[game.ActionSize+1]; 
            Tensor[] probsMemory = new Tensor[game.ActionSize+1];
            int[] playerMemory = new int[game.ActionSize+1];
            Tensor neutralState;
            Tensor actionProbs;
            Tensor temperatureActionProbs;
            int action;
            int index = 0;

            while (terminated == false)
            {
                
                neutralState = game.ChangePerspective(state, player);
                actionProbs = nnmcts.Search(neutralState);


                statesMemory[index] = encoder.encode(neutralState);
                probsMemory[index] = actionProbs;
                playerMemory[index] = player;
                
                temperatureActionProbs = actionProbs.pow((1 / config.Temperature));
                action = actions[torch.distributions.Categorical(temperatureActionProbs).sample(new torch.Size(1))].ToInt16();      //gets random action using temperatureActionProbs as probabilities
                state = game.GetNextState(state,action,player);
                terminated = game.GetTerminated(state, action);
                player = game.GetOpponent(player);
                index++;
            }
            player = game.GetOpponent(player);
            int value = game.GetValue();
            int[] valueMemory = new int[index];
                
            for (int i=0; i < index; i++)
            {
                if (playerMemory[i] == player)
                {
                    valueMemory[i] = value;
                    
                }
                else valueMemory[i] = game.GetOpponentValue(value);
            }
            Tensor states = torch.stack(statesMemory.Take<Tensor>(index).ToArray<Tensor>(), 0);
            Tensor probs = torch.stack(probsMemory.Take<Tensor>(index).ToArray<Tensor>(), 0);
            Tensor values = tensor(valueMemory);
            return new Tuple<torch.Tensor,torch.Tensor,torch.Tensor>(states,probs,values);

        }
        public void Train(torch.Tensor statesMemory, torch.Tensor probsMemory, torch.Tensor valueMemory)
        {
            torch.Tensor shuffle = torch.randperm(statesMemory.size(0));
            torch.Tensor states = statesMemory[shuffle].to(model.Device);            //shuffles dataset
            torch.Tensor policyTarget = probsMemory[shuffle].to(model.Device);
            torch.Tensor valueTarget = valueMemory[shuffle].to(model.Device);
            torch.Tensor batchStates;
            torch.Tensor batchPolicyTarget;
            torch.Tensor batchValueTarget;
            torch.Tensor loss=torch.zeros(1);
            torch.Tensor policyLoss= torch.zeros(1);
            torch.Tensor valueLoss = torch.zeros(1);
            for (int i=0; i<valueTarget.size(0); i+=config.BatchSize)
            {
                long start = i;
                long end = Math.Min(valueTarget.size(0) - i, config.BatchSize);
                batchStates = states.slice(0, start, start + end, 1);
                batchPolicyTarget = policyTarget.slice(0, start, start + end, 1);
                batchValueTarget = valueTarget.slice(0, start, start + end, 1);

                batchValueTarget = batchValueTarget.reshape(-1, 1);
                batchValueTarget = batchValueTarget.type(torch.ScalarType.Float32);
                batchPolicyTarget = batchPolicyTarget.type(torch.ScalarType.Float32);
                batchStates = batchStates.type(torch.ScalarType.Float32);

                Tuple<torch.Tensor, torch.Tensor> output = model.forward(batchStates);
                torch.Tensor outPolicy = output.Item1;
                torch.Tensor outValue = output.Item2;
                policyLoss = torch.nn.functional.cross_entropy(outPolicy, batchPolicyTarget);
                valueLoss = torch.nn.functional.mse_loss(outValue, batchValueTarget);
                loss = policyLoss + valueLoss;
                

                model.zero_grad();
                optimizer.zero_grad();
                loss.backward();
                optimizer.step();

            }
            Console.WriteLine("Loss policy: {0}", policyLoss.ToDouble());
            Console.WriteLine("Loss value: {0}", valueLoss.ToDouble());
            Console.WriteLine("Loss: {0}", loss.ToDouble());

        }

        public void Learn(string savePath)
        {

            for (int iteration = 0; iteration < config.NumIterations; iteration++)
            {
                Console.WriteLine("iteration {0}",iteration);
                torch.Tensor[] statesMemory = new Tensor[config.NumSelfPlayIterations];
                torch.Tensor[] probsMemory = new Tensor[config.NumSelfPlayIterations];
                torch.Tensor[] valueMemory = new Tensor[config.NumSelfPlayIterations];
                Tuple<torch.Tensor, torch.Tensor, torch.Tensor> temp;
                model.eval();
                for (int j = 0; j < config.NumSelfPlayIterations; j++)
                {
                    Console.WriteLine("Self-play {0}", j+1);
                    temp = SelfPlay();
                    statesMemory[j] = temp.Item1;
                    probsMemory[j] = temp.Item2;
                    valueMemory[j] = temp.Item3;
                }
                Tensor states = torch.cat(statesMemory, 0);
                Tensor probs = torch.cat(probsMemory, 0);
                Tensor values = torch.cat(valueMemory, 0);
                model.train();
                for (int epoch = 0; epoch < config.NumEpochs; epoch++)
                {
                    Console.WriteLine("epoch {0}",epoch);
                    Train(states, probs, values);
                }
                test(model);
                sb.Append(savePath);
                sb.Append("model_");
                sb.Append((config.NumSelfPlayIterations*(iteration+1)).ToString());
                sb.Append(".dat");
                model.save(sb.ToString());
                sb.Clear();
            }
        }
        private void test(ResNet model)
        {
            StringBuilder sb = new StringBuilder();
            Game ticTacToe = new Game();
            Encoder encoder = new Encoder();
            StreamReader inputReader = new StreamReader("input.txt");
            StreamReader outputReader = new StreamReader("output.txt");
            List<int> input = new List<int>();
            List<int> output = new List<int>();
            while (!inputReader.EndOfStream)
            {
                string line = inputReader.ReadLine()!;
                string[] values = line.Split(',');
                foreach (string value in values)
                {
                    if (value != "")
                    {
                        input.Add(int.Parse(value));
                    }

                }
            }
            while (!outputReader.EndOfStream)
            {
                string line = outputReader.ReadLine()!;
                string[] values = line.Split(',');
                foreach (string value in values)
                {
                    if (value != "")
                    {
                        output.Add(int.Parse(value));
                    }

                }
            }
            int possitive = 0;
            Tensor tensorInput = as_tensor(input);
            tensorInput = reshape(tensorInput, new long[] { 5, 6, 6 });
            for (int i = 0; i < tensorInput.shape[0]; i++)
            {
                ticTacToe.PrintBoard(tensorInput[i]);
                Tensor neutralState = ticTacToe.ChangePerspective(tensorInput[i], -1);
                Tuple<Tensor, Tensor> modelOutput = model.forward(encoder.encode(neutralState).unsqueeze(0));
                int action = torch.argmax(torch.softmax(modelOutput.Item1, 1)).ToInt32();
                double value = modelOutput.Item2.ToDouble();
                if (action == output[i]) possitive++;
                ticTacToe.PrintBoard(ticTacToe.GetNextState(tensorInput[i], action, -1));
                Console.WriteLine("Value: {0}", value);
            }
            Console.WriteLine("Match: {0}", possitive);
        }
    }
    /// <summary>Parallel self-play training loop (trains on many games per batch).</summary>
    public class AlphaZeroParallel
    {
        ResNet model;
        Adam optimizer;
        Game game;
        AlphaZeroConfig config;
        NNMCTSParallel nnmcts;
        Encoder encoder;
        StringBuilder sb = new StringBuilder();
        public AlphaZeroParallel(ResNet model, Adam optimizer, Encoder encoder, Game game, AlphaZeroConfig config)
        {
            this.model = model;
            this.optimizer = optimizer;
            this.game = game;
            this.config = config;
            this.encoder = encoder;
            this.nnmcts = new NNMCTSParallel(game, config, model, encoder);
        }


        public bool AllGameTerminated(SPG[] spgs)
        {
            foreach(SPG game in spgs)
            {
                if (game.Terminated==false)
                {
                    return false;
                }
            }
            return true;
        }

        public int CountNotTerminatedGames(SPG[] spgs)
        {
            int count = 0;
            foreach(SPG game in spgs)
            {
                if(game.Terminated==false)
                {
                    count++;
                }
            }
            return count;
        }
        public Tuple<torch.Tensor, torch.Tensor, torch.Tensor> SelfPlay()
        {

            int player = 1;
            bool terminated;
            int value;
            torch.Tensor[] statesMemory = new Tensor[game.ActionSize*config.NumParallelGames];
            torch.Tensor[] probsMemory = new Tensor[game.ActionSize * config.NumParallelGames];
            int[] valueMemory = new int[game.ActionSize * config.NumParallelGames];
            torch.Tensor temperatureActionProbs;
            SPG[] spgs = new SPG[config.NumParallelGames];
            for (int i = 0; i<config.NumParallelGames;i++)
            {
                spgs[i] = new SPG(game);
            }
            torch.Tensor actions = torch.arange(game.ActionSize);
            int index = 0;
            while (!AllGameTerminated(spgs))
            {
                Tensor[] temp = new Tensor[config.NumParallelGames];
                for (int i = 0; i < config.NumParallelGames; i++)
                {
                    temp[i] = spgs[i].State;
                }
                Tensor states = torch.stack(temp);
                torch.Tensor neutralStates = game.ChangePerspective(states, player);
                nnmcts.Search(neutralStates, spgs);

                for (int i = 0; i < spgs.Length; i++)
                {
                    if (spgs[i].Terminated == false)
                    {
                        SPG spg = spgs[i];
                        Tensor actionProbs = torch.zeros(game.ActionSize);
                        foreach (NNNode child in spg.Root!.Children)
                        {
                            actionProbs[child.ActionTaken] = child.VisitCount;
                        }
                        actionProbs /= actionProbs.sum();

                        spg.AddEntry(encoder.encode(spg.Root!.State), actionProbs, player);

                        temperatureActionProbs = actionProbs.pow((1 / config.Temperature));
                        int action = actions[torch.distributions.Categorical(temperatureActionProbs).sample(new torch.Size(1))].ToInt16();
                        spg.State = game.GetNextState(spg.State, action, player);
                        terminated = game.GetTerminated(spg.State, action);
                        value = game.GetValue();
                        if (terminated)
                        {
                            spg.Terminated = true;
                            Tensor[] gameStates = spg.GetStates();
                            Tensor[] gameProbs = spg.GetProbs();
                            int[] gamePlayers = spg.GetPlayers();
                            for(int j = 0; j<gamePlayers.Length; j++)
                            {
                                statesMemory[index] = gameStates[j];
                                probsMemory[index] = gameProbs[j];
                                if (gamePlayers[j] == player)
                                {
                                    valueMemory[index] = value;
                                }
                                else
                                {
                                    valueMemory[index] = game.GetOpponentValue(value);
                                }
                                index++;
                            }
                        }
                    }
                }
                player = game.GetOpponent(player);
            }
            Tensor returnStatesMemory = torch.stack(statesMemory.Take<Tensor>(index).ToArray<Tensor>());
            Tensor returnProbsMemory = torch.stack(probsMemory.Take<Tensor>(index).ToArray<Tensor>());
            Tensor returnValueMemory = tensor(valueMemory.Take<int>(index).ToArray<int>());
            return new Tuple<torch.Tensor, torch.Tensor, torch.Tensor>(returnStatesMemory, returnProbsMemory, returnValueMemory);
        }
        public void Train(torch.Tensor statesMemory, torch.Tensor probsMemory, torch.Tensor valueMemory)
        {
            torch.Tensor shuffle = torch.randperm(statesMemory.size(0));
            torch.Tensor states = statesMemory[shuffle].to(model.Device);
            torch.Tensor policyTarget = probsMemory[shuffle].to(model.Device);
            torch.Tensor valueTarget = valueMemory[shuffle].to(model.Device);
            torch.Tensor batchStates;
            torch.Tensor batchPolicyTarget;
            torch.Tensor batchValueTarget;
            torch.Tensor loss = torch.zeros(1);
            torch.Tensor policyLoss = torch.zeros(1);
            torch.Tensor valueLoss = torch.zeros(1);
            for (int i = 0; i < valueTarget.size(0); i += config.BatchSize)
            {
                long start = i;
                long end = Math.Min(valueTarget.size(0) - i, config.BatchSize);
                batchStates = states.slice(0, start, start + end, 1);
                batchPolicyTarget = policyTarget.slice(0, start, start + end, 1);
                batchValueTarget = valueTarget.slice(0, start, start + end, 1);

                batchValueTarget = batchValueTarget.reshape(-1, 1);
                batchValueTarget = batchValueTarget.type(torch.ScalarType.Float32);
                batchPolicyTarget = batchPolicyTarget.type(torch.ScalarType.Float32);
                batchStates = batchStates.type(torch.ScalarType.Float32);

                Tuple<torch.Tensor, torch.Tensor> output = model.forward(batchStates);
                torch.Tensor outPolicy = output.Item1;
                torch.Tensor outValue = output.Item2;
                policyLoss = torch.nn.functional.cross_entropy(outPolicy, batchPolicyTarget);
                valueLoss = torch.nn.functional.mse_loss(outValue, batchValueTarget);
                loss = policyLoss + valueLoss;


                model.zero_grad();
                optimizer.zero_grad();
                loss.backward();
                optimizer.step();

            }
            Console.WriteLine("Loss policy: {0}", policyLoss.ToDouble());
            Console.WriteLine("Loss value: {0}", valueLoss.ToDouble());
            Console.WriteLine("Loss: {0}", loss.ToDouble());

        }

        public void Learn(string savePath)
        {
            for (int iteration = 0; iteration < config.NumIterations; iteration++)
            {
                Console.WriteLine("iteration {0}", iteration);
                torch.Tensor[] statesMemory = new Tensor[Convert.ToInt32(config.NumSelfPlayIterations / config.NumParallelGames)];
                torch.Tensor[] probsMemory = new Tensor[Convert.ToInt32(config.NumSelfPlayIterations / config.NumParallelGames)];
                Tensor[] valueMemory = new Tensor[Convert.ToInt32(config.NumSelfPlayIterations / config.NumParallelGames)];
                Tuple<torch.Tensor, torch.Tensor, torch.Tensor> temp;
                model.eval();
                for (int j = 0; j < config.NumSelfPlayIterations/config.NumParallelGames; j++)
                {
                    Console.WriteLine("Self-play {0}", j + 1);
                    temp = SelfPlay();
                    statesMemory[j] = temp.Item1;
                    probsMemory[j] = temp.Item2;
                    valueMemory[j] = temp.Item3;
                }
                Tensor states = torch.cat(statesMemory);
                Tensor probs = torch.cat(probsMemory);
                Tensor values = torch.cat(valueMemory);
                model.train();
                for (int epoch = 0; epoch < config.NumEpochs; epoch++)
                {
                    Console.WriteLine("epoch {0}", epoch);
                    Train(states, probs, values);
                }
                sb.Append(savePath);
                sb.Append("model_");
                sb.Append((config.NumSelfPlayIterations * (iteration + 1)).ToString());
                sb.Append(".dat");
                model.save(sb.ToString());
                sb.Clear();
            }
        }
    }
}
