using System.Collections;
using TorchSharp;
using static TorchSharp.torch.nn;
using static TorchSharp.torch.nn.functional;
using static TorchSharp.TensorExtensionMethods;
using System.Text;
using TorchSharp.Modules;
using static TorchSharp.torch;
using System;
using static System.Reflection.Metadata.BlobBuilder;
using System.Linq;

namespace ZapocetPiskvorky
{
    public class Game
    {
        const int NUMROWS = 6;
        public int GetNUMROWS
        {
            get { return NUMROWS;}
        }
        const int NUMCOL = 6;
        public int GetNUMCOLS
        {
            get { return NUMCOL; }
        }
        int value = 0;
        int actionSize = NUMROWS* NUMCOL;
        public int ActionSize
        {
            get { return actionSize; }
        }

        public torch.Tensor GetInitialState()
        {
            return torch.zeros(NUMROWS, NUMCOL);
        }

        public torch.Tensor GetNextState(torch.Tensor state, int action, int player)
        {
            int row = action / NUMROWS;
            int col = action % NUMCOL;
            state[row, col] = player;
            return state;
        }

        public torch.Tensor GetValidMoves(torch.Tensor state)
        {
            return (state.reshape(-1) == 0);
        }
       
        private bool CheckWinner(torch.Tensor state, int action)
        {
            if (action < 0) return false;

            int row = action / NUMROWS;
            int col = action % NUMCOL;
            int player = state[row, col].ToInt16();
            int[,] directions = {
                { 1, 0 },               // Horizontal
                { 0, 1 },               // Vertical
                { 1, 1 },               // Diagonal (top-left to bottom-right)
                { -1, 1 } };            // Diagonal (top-right to bottom-left)


            for (int j = 0; j<4; j++)
                {
                    int dx = directions[j,0];
                    int dy = directions[j,1];
                    int count = 0;
                    for (int i = -3; i <= 3; i++)
                    {
                        int dxRow = row + i * dx;
                        int dyCol = col + i * dy;

                        if (dxRow >= 0 && dxRow < NUMROWS && dyCol >= 0 && dyCol < NUMCOL && state[dxRow, dyCol].eq(player).ToBoolean())
                    {
                            count++;
                            if (count == 4)
                            {
                            return true;
                            }
                        }
                        else
                        {
                            count = 0;
                        }
                    }
                }
            return false;
        }

        public bool GetTerminated(torch.Tensor state, int action)
        {
            if (CheckWinner(state, action)==true)
            {
                value = 1; //game ends with a winner
                return true;
            }
            if (GetValidMoves(state).sum().ToInt16()==0)
            {
                value = 0;  //draw
                return true;
            }
            value = 0; //not terminated
            return false;
        }

        public int GetValue()
        {
            return value;
        }

        public int GetOpponent(int player)
        {
            return -player;
        }

        public int GetOpponentValue(int values)
        {
            return -values;
        }

        public torch.Tensor ChangePerspective (torch.Tensor state, int player)
        {
            return player * state;
        }

        public virtual void PrintBoard(torch.Tensor state)
        {
            Console.WriteLine();
            Console.Write("  ");
            for (int i = 0; i < NUMCOL; i++) Console.Write("{0} ", i);
            Console.WriteLine();
            for (int i = 0; i < NUMROWS; i++)
            {
                Console.Write("{0} ", i);
                for (int j = 0; j < NUMCOL; j++)
                {
                    if (state[i, j].ToInt16() == 1)
                    {
                        Console.Write("X ");
                    }
                    else if (state[i, j].ToInt16() == -1)
                    {
                        Console.Write("O ");
                    }
                    else
                    {
                        Console.Write(". ");
                    }
                }
                System.Console.WriteLine();
            }
        }
    }
    public class ResNet:torch.nn.Module<Tensor,Tuple<Tensor,Tensor>>
    {
        TorchSharp.Modules.Sequential startBlock;
        TorchSharp.Modules.ModuleList<ResBlock> backBone;
        StringBuilder sb = new StringBuilder();
        TorchSharp.Modules.Sequential policyHead;
        TorchSharp.Modules.Sequential valueHead;
        Device device;
        public Device Device { get { return device; } }
        public ResNet(Game game, int numResBlocks, int numHidden, Device device) : base("ResNet")
        {
            this.device = device;
            startBlock = torch.nn.Sequential(torch.nn.Conv2d(3,numHidden,kernelSize:3, padding: 1),
                                             torch.nn.BatchNorm2d(numHidden),
                                             torch.nn.ReLU());
            backBone = torch.nn.ModuleList<ResBlock>();
            
            for (int i=0; i<numResBlocks; i++)
            {
                sb.Append("ResBlock_");
                sb.Append(i.ToString());
                backBone.add_module(sb.ToString(), new ResBlock(numHidden,sb.ToString()));
            }

            policyHead = torch.nn.Sequential(torch.nn.Conv2d(numHidden, 256, kernelSize: 3, padding: 1),
                                            torch.nn.BatchNorm2d(256),
                                            torch.nn.ReLU(),
                                            torch.nn.Flatten(),
                                            torch.nn.Linear(256*game.GetNUMCOLS*game.GetNUMROWS,game.ActionSize));
            valueHead = torch.nn.Sequential(torch.nn.Conv2d(numHidden, 36, kernelSize: 3, padding: 1),
                                            torch.nn.BatchNorm2d(36),
                                            torch.nn.ReLU(),
                                            torch.nn.Flatten(),
                                            torch.nn.Linear(36*game.GetNUMCOLS*game.GetNUMROWS,1),
                                            torch.nn.Tanh());
            RegisterComponents();
            this.to(device);
        }


        public override Tuple<torch.Tensor, torch.Tensor> forward(torch.Tensor input)
        {
            torch.Tensor output = startBlock.forward(input);
            foreach (ResBlock block in backBone)
            {
                output = block.forward(output);
            }
            torch.Tensor policy = policyHead.forward(output);
            torch.Tensor value = valueHead.forward(output);
            return new Tuple<torch.Tensor, torch.Tensor>(policy, value);

        }
    }
    public class ResBlock : torch.nn.Module<Tensor,Tensor>
    {
        TorchSharp.Modules.Conv2d conv1;
        TorchSharp.Modules.BatchNorm2d bn1;
        TorchSharp.Modules.Conv2d conv2;
        TorchSharp.Modules.BatchNorm2d bn2;
        public ResBlock(int numHidden,string name):base(name)
        {
            
            conv1 = torch.nn.Conv2d(numHidden, numHidden, kernelSize: 3, padding: 1);
            bn1 = torch.nn.BatchNorm2d(numHidden);
            conv2 = torch.nn.Conv2d(numHidden, numHidden, kernelSize: 3, padding: 1);
            bn2 = torch.nn.BatchNorm2d(numHidden);
            RegisterComponents();
        }

        public override torch.Tensor forward(torch.Tensor x)
        {
            torch.Tensor residual = x.clone();
            x = torch.nn.functional.relu(bn1.forward(conv1.forward(x)));
            x = bn2.forward(conv2.forward(x));
            x += residual;
            x = torch.nn.functional.relu(x);
            return x;
        }
    }
    public class MCTS
    {
        Game game;
        Dictionary<string, double> args;
        public MCTS(Game game, Dictionary<string, double> args)
        {
            this.game = game;
            this.args = args;
        }

        public virtual torch.Tensor Search(torch.Tensor state)
        {
            Node root = new Node(game, args, state);
            for (int i = 0; i < args["numSearches"];i++)
            {
                Node node = root;
                while (node.IsFullyExpanded()==true)
                {
                    node = node.Select();
                }
                bool terminated = game.GetTerminated(node.State, node.ActionTaken);
                int value = game.GetValue();
                value = game.GetOpponentValue(value);

                if (!terminated)
                {
                    node = node.Expand();
                    value = node.Simulate();
                }
                node.Backpropagate(value);
            }
            torch.Tensor action_probs = torch.zeros(game.ActionSize);
            foreach(Node child in root.Children)
            {
                action_probs[child.ActionTaken] = child.VisitCount;
            }
            action_probs /= action_probs.sum();
            return action_probs;
        }
    }
    public class Node
    {
        Game game;
        Dictionary<string, double> args;
        torch.Tensor state;
        public torch.Tensor State
        {
            get { return state; }
        }
        Node parent;
        int actionTaken;
        public int ActionTaken
        {
            get { return actionTaken; }
        }
        ArrayList children = new ArrayList();
        public ArrayList Children
        {
            get { return children; }
        }
        torch.Tensor expandableMoves;
        int visitCount = 0;
        public int VisitCount
        {
            get { return visitCount; }
        }
        double valueSum = 0;
        public Node(Game game, Dictionary<string, double> args, torch.Tensor state)
        {
            this.game = game;
            this.args = args;
            this.state = state;
            this.parent = null;
            this.actionTaken = -1;
            this.expandableMoves = game.GetValidMoves(state);

        }
        public Node(Game game, Dictionary<string, double> args, torch.Tensor state, Node parent, int actionTaken)
        {
            this.game = game;
            this.args = args;
            this.state = state;
            this.parent = parent;
            this.actionTaken = actionTaken;
            this.expandableMoves = game.GetValidMoves(state);
        }

        public bool IsFullyExpanded()
        {
            return expandableMoves.sum().ToInt16() == 0 && children.Count > 0;
        }

        public double GetUcb(Node child)
        {
            double q_value = 1 - ((child.valueSum / child.visitCount) + 1) / 2;
            return (q_value + args["C"] * Math.Sqrt(Math.Log(this.visitCount) / child.visitCount));
        }
        public Node Select()
        {
            Node bestChild = null;
            double bestUcb = double.MinValue;

            foreach (Node child in children)
            {
                double ucb = GetUcb(child);
                if (ucb > bestUcb)
                {
                    bestChild = child;
                    bestUcb = ucb;
                }
            }
            return bestChild;
        }

        public Node Expand()
        {

            torch.Tensor idx = expandableMoves.nonzero();
            int action = idx[torch.randint(idx.size(0), 1)].ToInt16();  //gets random possible action

            expandableMoves[action] = 0;

            torch.Tensor childState = state.clone();
            childState = game.GetNextState(childState, action, 1);
            childState = game.ChangePerspective(childState, -1);
            Node child = new Node(game, args, childState, this, action);
            this.children.Add(child);
            return child;
        }

        public int Simulate()
        {
            bool terminated = game.GetTerminated(this.State, this.ActionTaken);
            int value = game.GetValue();
            value = game.GetOpponentValue(value);

            if (terminated == true)
            {
                return value;
            }
            torch.Tensor rollOutState = state.clone();
            int rollOutPlayer = 1;
            while (!terminated)
            {
                torch.Tensor validMoves = game.GetValidMoves(rollOutState);
                torch.Tensor idx = validMoves.nonzero();
                int action = idx[torch.randint(idx.size(0), 1)].ToInt16();      //gets random possible action
                rollOutState = game.GetNextState(rollOutState, action, rollOutPlayer);
                terminated = game.GetTerminated(rollOutState, action);
                value = game.GetValue();
                if (rollOutPlayer == -1)
                {
                    value = game.GetOpponentValue(value);
                }
                rollOutPlayer = game.GetOpponent(rollOutPlayer);
            }
            return value;
        }

        public void Backpropagate(int value)
        {
            this.valueSum += value;
            this.visitCount++;

            value = game.GetOpponentValue(value);
            if (parent != null)
            {
                parent.Backpropagate(value);
            }
        }
    }
    public class NNMCTS
    {
        ResNet model;
        Game game;
        Dictionary<string, double> args;
        Encoder encoder;
        public NNMCTS(Game game, Dictionary<string, double> args, ResNet model, Encoder encoder)
        {
            this.game = game;
            this.args = args;
            this.model = model;
            this.encoder = encoder;
        }
        public  torch.Tensor Search(torch.Tensor state)
        {
            NNNode root = new NNNode(game, args, state);
            Tuple<Tensor, Tensor> output = model.forward(encoder.encode(state).to(model.Device));
            torch.Tensor policy = output.Item1;
            policy = softmax(policy, dim: 1);
            Dirichlet dirichlet = torch.distributions.Dirichlet(torch.full_like(policy, args["dirichletAlpha"]));
            policy = (1 - args["dirichletEpsilon"]) * policy + args["dirichletEpsilon"] * dirichlet.sample(new long[] { 1 }).squeeze();

            torch.Tensor validMoves = game.GetValidMoves(state);
            policy = policy * validMoves;
            policy /= policy.sum();
            root.Expand(policy);

            for (int i = 0; i < args["numSearches"]; i++)
            {
                NNNode node = root;
                while (node.IsFullyExpanded() == true)
                {
                    node = node.Select();
                }
                bool terminated = game.GetTerminated(node.State, node.ActionTaken);
                int value = game.GetValue();
                value = game.GetOpponentValue(value);

                if (!terminated)
                {
                    output = model.forward((encoder.encode(node.State).to(model.Device)).unsqueeze(0));
                    policy = output.Item1;
                    torch.Tensor tensorValue = output.Item2;
                    policy = torch.softmax(policy, dim: 1).squeeze(0);
                    validMoves = game.GetValidMoves(node.State);
                    policy = policy * validMoves;       //hides invalid moves
                    policy /= policy.sum();
                    value = tensorValue.ToInt32();
                    node.Expand(policy);
                }
                node.Backpropagate(value);
            }
            torch.Tensor actionProbs = torch.zeros(game.ActionSize);
            foreach (NNNode child in root.Children)
            {
                actionProbs[child.ActionTaken] = child.VisitCount;
            }
            actionProbs /= actionProbs.sum();
            return actionProbs;
        }
    }
    public class NNNode
    {
        Game game;
        Dictionary<string, double> args;
        torch.Tensor state;
        public torch.Tensor State
        {
            get { return state; }
        }
        NNNode parent;
        int actionTaken;
        public int ActionTaken
        {
            get { return actionTaken; }
        }
        ArrayList children = new ArrayList();
        public ArrayList Children
        {
            get { return children; }
        }
        int visitCount = 0;
        public int VisitCount
        {
            get { return visitCount; }
        }
        double valueSum = 0;
        double prior = 0;
        public NNNode(Game game, Dictionary<string, double> args, torch.Tensor state, NNNode parent=null, int actionTaken=-1, double prior = 0, int visitCount=0)
        {
            this.game = game;
            this.args = args;
            this.state = state;
            this.parent = parent;
            this.actionTaken = actionTaken;
            this.prior = prior;
            this.visitCount = visitCount;
        }

        public bool IsFullyExpanded()
        {
            return children.Count > 0;
        }

        public double GetUcb(NNNode child)
        {
            double q_value;
            if (child.visitCount == 0)
            {
                q_value = 0;
            }
            else
            {
                q_value = 1 - ((child.valueSum / child.visitCount) + 1) / 2;
            }
            return q_value + args["C"] * child.prior * (Math.Sqrt(visitCount) / (child.visitCount+1));

        }
        public NNNode Select()
        {
            NNNode bestChild = null;
            double bestUcb = double.MinValue;

            foreach (NNNode child in children)
            {
                double ucb = GetUcb(child);
                if (ucb > bestUcb)
                {
                    bestChild = child;
                    bestUcb = ucb;
                }
            }
            return bestChild;
        }

        public NNNode Expand(torch.Tensor policy)
        {
            NNNode child = null;
            for (int i=0; i < policy.size(0); i++)
            {
                if (policy[i].ToDouble()>0)
                {
                    int action = i;
                    torch.Tensor childState = state.clone();
                    childState = game.GetNextState(childState, action, 1);
                    childState = game.ChangePerspective(childState, -1);
                    child = new NNNode(game, args, childState, this, action, policy[i].ToDouble());
                    this.children.Add(child);
                }
            }
            return child;
        }

        public void Backpropagate(int value)
        {
            this.valueSum += value;
            this.visitCount++;

            value = game.GetOpponentValue(value);
            if (parent != null)
            {
                parent.Backpropagate(value);
            }
        }
    }
    public class Encoder
    {
        public torch.Tensor encode(torch.Tensor state)
        {

            torch.Tensor encoded = torch.stack(new torch.Tensor[] { state == -1, state == 0, state == 1}).type(torch.ScalarType.Float32);
            

            if (state.shape.Length == 3)
            {
                encoded = torch.swapaxes(encoded,0, 1);
            }
            return encoded;
        }
    }
    public class AlphaZero
    {
        ResNet model;
        Adam optimizer;
        Game game;
        Dictionary<string, double> args;
        NNMCTS nnmcts;
        Encoder encoder;
        StringBuilder sb = new StringBuilder();
        public AlphaZero(ResNet model, Adam optimizer, Encoder encoder, Game game, Dictionary<string, double> args)
        {
            this.model = model;
            this.optimizer = optimizer;
            this.game = game;
            this.args = args;
            this.encoder = encoder;
            this.nnmcts = new NNMCTS(game, args, model, encoder);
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


                statesMemory[index] = encoder.encode(state);
                probsMemory[index] = actionProbs;
                playerMemory[index] = player;
                
                temperatureActionProbs = actionProbs.pow((1 / args["temperature"]));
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
            for (int i=0; i<valueTarget.size(0); i+=(int)args["batchSize"])
            {
                long start = i;
                long end = Math.Min(valueTarget.size(0) - i, (int)args["batchSize"]);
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

            for (int iteration = 0; iteration < args["numIterations"]; iteration++)
            {
                Console.WriteLine("iteracia {0}",iteration);
                torch.Tensor[] statesMemory = new Tensor[(int)args["numSelfPlayIterations"]];
                torch.Tensor[] probsMemory = new Tensor[(int)args["numSelfPlayIterations"]];
                torch.Tensor[] valueMemory = new Tensor[(int)args["numSelfPlayIterations"]];
                Tuple<torch.Tensor, torch.Tensor, torch.Tensor> temp;
                model.eval();
                for (int j = 0; j < args["numSelfPlayIterations"]; j++)
                {
                    Console.WriteLine("Selfplay {0}", j+1);
                    temp = SelfPlay();
                    statesMemory[j] = temp.Item1;
                    probsMemory[j] = temp.Item2;
                    valueMemory[j] = temp.Item3;
                }
                Tensor states = torch.cat(statesMemory, 0);
                Tensor probs = torch.cat(probsMemory, 0);
                Tensor values = torch.cat(valueMemory, 0);
                model.train();
                for (int epoch = 0; epoch < args["numEpochs"]; epoch++)
                {
                    Console.WriteLine("epocha {0}",epoch);
                    Train(states, probs, values);
                }
                test(model);
                sb.Append(savePath);
                sb.Append("model_");
                sb.Append((args["numSelfPlayIterations"]*(iteration+1)).ToString());
                sb.Append(".dat");
                model.save(sb.ToString());
                sb.Clear();
            }
        }
        private void test(ResNet model)
        {
            StringBuilder sb = new StringBuilder();
            Game ticTacToe = new Game();
            int player = 1;
            Encoder encoder = new Encoder();
            StreamReader inputReader = new StreamReader(@"C:\Users\rdjch\source\repos\ZapocetPiskvorky\ZapocetPiskvorky\input.txt");
            StreamReader outputReader = new StreamReader(@"C:\Users\rdjch\source\repos\ZapocetPiskvorky\ZapocetPiskvorky\output.txt");
            List<int> input = new List<int>();
            List<int> output = new List<int>();
            while (!inputReader.EndOfStream)
            {
                string line = inputReader.ReadLine();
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
                string line = outputReader.ReadLine();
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
    public class NNMCTSParallel
    {
        ResNet model;
        Game game;
        Dictionary<string, double> args;
        Encoder encoder;
        public NNMCTSParallel(Game game, Dictionary<string, double> args, ResNet model, Encoder encoder)
        {
            this.game = game;
            this.args = args;
            this.model = model;
            this.encoder = encoder;
        }
        public void Search(torch.Tensor states, SPG[] spGames)
        {
            torch.Tensor tensorValue = null;
            Tuple<Tensor, Tensor> output = model.forward(encoder.encode(states).to(model.Device));
            torch.Tensor policy = output.Item1;
            policy = softmax(policy, dim: 1);
            Dirichlet dirichlet = torch.distributions.Dirichlet(torch.full_like(policy, args["dirichletAlpha"]));
            policy = (1 - args["dirichletEpsilon"]) * policy + args["dirichletEpsilon"] * dirichlet.sample(new long[] {1}).squeeze();

            for (int i = 0; i < spGames.Length; i++)
            {
                Tensor spgPolicy = policy[i];
                torch.Tensor validMoves = game.GetValidMoves(states[i]);
                spgPolicy = spgPolicy * validMoves;
                spgPolicy /= spgPolicy.sum();
                spGames[i].Root = new NNNode(game, args, states[i], visitCount:1);
                spGames[i].Root.Expand(spgPolicy);

            }

            for (int i = 0; i < args["numSearches"]; i++)
            {
                for (int j = 0; j < spGames.Length; j++)
                {
                    spGames[j].Node = null;
                    NNNode node = spGames[j].Root;
                    while (node.IsFullyExpanded() == true)
                    {
                        node = node.Select();
                    }
                    bool terminated = game.GetTerminated(node.State, node.ActionTaken);
                    int value = game.GetValue();
                    value = game.GetOpponentValue(value);

                    if (terminated)
                    {
                        node.Backpropagate(value);
                    }
                    else
                    {
                        spGames[j].Node = node;
                    }
                }
                Tensor expandableSpGame = torch.zeros(spGames.Length);
                for (int j = 0; j < spGames.Length; j++)
                {
                    if (spGames[j].Node != null)
                    {
                        expandableSpGame[j] = 1;
                    }
                }
                expandableSpGame = expandableSpGame.nonzero();
                if (expandableSpGame.numel() > 0)
                {
                    Tensor[] temp = new Tensor[expandableSpGame.size(0)];
                    for (int k = 0; k < expandableSpGame.size(0); k++)
                    {
                        temp[k] = spGames[expandableSpGame[k].ToInt16()].Node.State;
                    }
                    states = torch.stack(temp);

                    output = model.forward(encoder.encode(states).to(model.Device));
                    policy = output.Item1;
                    tensorValue = output.Item2;
                    policy = torch.softmax(policy, dim: 1);
                }
                for (int j = 0; j < expandableSpGame.numel(); j++)
                {
                    NNNode node = spGames[expandableSpGame[j].ToInt32()].Node;
                    Tensor spgPolicy = policy[j];
                    int spgValue = tensorValue[j].ToInt32();

                    torch.Tensor validMoves = game.GetValidMoves(node.State);
                    spgPolicy = spgPolicy * validMoves;
                    spgPolicy /= spgPolicy.sum();

                    node.Expand(spgPolicy);
                    node.Backpropagate(spgValue);
                }


            }
        }
    }
    public class AlphaZeroParallel
    {
        ResNet model;
        Adam optimizer;
        Game game;
        Dictionary<string, double> args;
        NNMCTSParallel nnmcts;
        Encoder encoder;
        StringBuilder sb = new StringBuilder();
        public AlphaZeroParallel(ResNet model, Adam optimizer, Encoder encoder, Game game, Dictionary<string, double> args)
        {
            this.model = model;
            this.optimizer = optimizer;
            this.game = game;
            this.args = args;
            this.encoder = encoder;
            this.nnmcts = new NNMCTSParallel(game, args, model, encoder);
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
            torch.Tensor[] statesMemory = new Tensor[game.ActionSize*(int)args["numParallelGames"]];
            torch.Tensor[] probsMemory = new Tensor[game.ActionSize * (int)args["numParallelGames"]];
            int[] valueMemory = new int[game.ActionSize * (int)args["numParallelGames"]];
            torch.Tensor temperatureActionProbs;
            SPG[] spgs = new SPG[(int)args["numParallelGames"]];
            for (int i = 0; i<args["numParallelGames"];i++)
            {
                spgs[i] = new SPG(game);
            }
            torch.Tensor actions = torch.arange(game.ActionSize);
            int index = 0;
            while (!AllGameTerminated(spgs))
            {
                Tensor[] temp = new Tensor[(int)args["numParallelGames"]];
                for (int i = 0; i < (int)args["numParallelGames"]; i++)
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
                        foreach (NNNode child in spg.Root.Children)
                        {
                            actionProbs[child.ActionTaken] = child.VisitCount;
                        }
                        actionProbs /= actionProbs.sum();

                        spg.AddEntry(encoder.encode(spg.Root.State), actionProbs, player);

                        temperatureActionProbs = actionProbs.pow((1 / args["temperature"]));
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
                                if(player==value)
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
            for (int i = 0; i < valueTarget.size(0); i += (int)args["batchSize"])
            {
                long start = i;
                long end = Math.Min(valueTarget.size(0) - i, (int)args["batchSize"]);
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
                optimizer.step();

            }
            Console.WriteLine("Loss policy: {0}", policyLoss.ToDouble());
            Console.WriteLine("Loss value: {0}", valueLoss.ToDouble());
            Console.WriteLine("Loss: {0}", loss.ToDouble());

        }

        public void Learn(string savePath)
        {
            for (int iteration = 0; iteration < args["numIterations"]; iteration++)
            {
                Console.WriteLine("iteracia {0}", iteration);
                torch.Tensor[] statesMemory = new Tensor[Convert.ToInt32(args["numSelfPlayIterations"] / args["numParallelGames"])];
                torch.Tensor[] probsMemory = new Tensor[Convert.ToInt32(args["numSelfPlayIterations"] / args["numParallelGames"])];
                Tensor[] valueMemory = new Tensor[Convert.ToInt32(args["numSelfPlayIterations"] / args["numParallelGames"])];
                Tuple<torch.Tensor, torch.Tensor, torch.Tensor> temp;
                model.eval();
                for (int j = 0; j < args["numSelfPlayIterations"]/args["numParallelGames"]; j++)
                {
                    Console.WriteLine("Selfplay {0}", j + 1);
                    temp = SelfPlay();
                    statesMemory[j] = temp.Item1;
                    probsMemory[j] = temp.Item2;
                    valueMemory[j] = temp.Item3;
                }
                Tensor states = torch.cat(statesMemory);
                Tensor probs = torch.cat(probsMemory);
                Tensor values = torch.cat(valueMemory);
                model.train();
                for (int epoch = 0; epoch < args["numEpochs"]; epoch++)
                {
                    Console.WriteLine("epocha {0}", epoch);
                    Train(states, probs, values);
                }
                sb.Append(savePath);
                sb.Append("model_");
                sb.Append((args["numSelfPlayIterations"] * (iteration + 1)).ToString());
                sb.Append(".dat");
                model.save(sb.ToString());
                sb.Clear();
            }
        }
    }
    public class SPG
    {
        Tensor state;
        public Tensor State
        {
            get { return state; }
            set { state = value; }
        }
        NNNode root;
        public NNNode Root
        {
            get { return root; }
            set { root = value; }
        }
        NNNode node;
        public NNNode Node
            {
                get { return node; }
                set { node = value; }
            }
        bool terminated;
        public bool Terminated
        {
            get { return terminated; }
            set { terminated = value;}
        }

        Tensor[] statesMemory;
        Tensor[] probsMemory;
        int[] playersMemory;
        int index;
        public SPG(Game game)
        {
            state = game.GetInitialState();
            index = 0;
            statesMemory = new Tensor[game.ActionSize+1];
            probsMemory = new Tensor[game.ActionSize+1];
            playersMemory = new int[game.ActionSize+1];
            root = null;
            node = null;
            terminated = false;
        }

        public void AddEntry(Tensor state, Tensor probs, int player)
        {
            statesMemory[index] = state;
            probsMemory[index] = probs;
            playersMemory[index] = player;
            index++;
        }

        public Tensor[] GetStates()
        {
            return statesMemory.Take<Tensor>(index).ToArray<Tensor>();
        }

        public Tensor[] GetProbs()
        {
            return probsMemory.Take<Tensor>(index).ToArray<Tensor>();
        }

        public int[] GetPlayers()
        {
            return playersMemory.Take<int>(index).ToArray<int>();
        }
    }
    
    internal class Program
    {

        static void Main(string[] args)
        {
            Dictionary<string,double> param = new Dictionary<string,double>();
            param.Add("C", 1.2);
            param.Add("numSearches", 10);
            param.Add("numResBlocks", 6);
            param.Add("numHidden", 256);
            param.Add("numIterations", 1);
            param.Add("numSelfPlayIterations", 200);
            param.Add("numEpochs", 150);
            param.Add("batchSize", 512);
            param.Add("temperature",1.2);
            param.Add("numParallelGames",100);

            param.Add("dirichletEpsilon", 0.25);
            param.Add("dirichletAlpha", 0.3);
            string loadPath = "C:\\Users\\rdjch\\source\\repos\\ZapocetPiskvorky\\ZapocetPiskvorky\\NumSearches10000\\model_900_Best.dat";
            string savePath = "C:\\Users\\rdjch\\source\\repos\\ZapocetPiskvorky\\ZapocetPiskvorky\\Test\\";
            Game game = new Game();
            Device device = new Device("cpu");
            if(torch.cuda.is_available())
            {
                device = new Device("cuda");
            }
            else
            {
                device = new Device("cpu");
            }
            ResNet model = new ResNet(game, (int)param["numResBlocks"], (int)param["numHidden"], device);
            //model.load(loadPath);
            Adam optimizer = new Adam(model.parameters());
            Encoder encoder= new Encoder();
            AlphaZeroParallel alphaZero = new AlphaZeroParallel(model, optimizer, encoder, game, param);
            System.Diagnostics.Stopwatch watch = System.Diagnostics.Stopwatch.StartNew();
            alphaZero.Learn(savePath);
            watch.Stop();
            float time = watch.ElapsedMilliseconds/1000.0f;
            Console.WriteLine(time);
        }
    }
}