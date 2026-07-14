using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using static TorchSharp.torch.nn.functional;
using static TorchSharp.TensorExtensionMethods;

namespace AlphaZeroTicTacToe
{
    /// <summary>Plain Monte-Carlo Tree Search with random roll-outs (no neural network).</summary>
    public class MCTS
    {
        Game game;
        AlphaZeroConfig config;
        public MCTS(Game game, AlphaZeroConfig config)
        {
            this.game = game;
            this.config = config;
        }

        public virtual torch.Tensor Search(torch.Tensor state)
        {
            Node root = new Node(game, config, state);
            for (int i = 0; i < config.NumSearches;i++)
            {
                Node node = root;
                while (node.IsFullyExpanded()==true)
                {
                    node = node.Select();
                }
                bool terminated = game.GetTerminated(node.State, node.ActionTaken);
                double value = game.GetValue();
                value = -value;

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
    /// <summary>A node in the plain MCTS tree.</summary>
    public class Node
    {
        Game game;
        AlphaZeroConfig config;
        torch.Tensor state;
        public torch.Tensor State
        {
            get { return state; }
        }
        Node? parent;
        int actionTaken;
        public int ActionTaken
        {
            get { return actionTaken; }
        }
        List<Node> children = new();
        public List<Node> Children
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
        public Node(Game game, AlphaZeroConfig config, torch.Tensor state)
        {
            this.game = game;
            this.config = config;
            this.state = state;
            this.parent = null;
            this.actionTaken = -1;
            this.expandableMoves = game.GetValidMoves(state);

        }
        public Node(Game game, AlphaZeroConfig config, torch.Tensor state, Node parent, int actionTaken)
        {
            this.game = game;
            this.config = config;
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
            return (q_value + config.C * Math.Sqrt(Math.Log(this.visitCount) / child.visitCount));
        }
        public Node Select()
        {
            Node? bestChild = null;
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
            return bestChild!;
        }

        public Node Expand()
        {

            torch.Tensor idx = expandableMoves.nonzero();
            int action = idx[torch.randint(idx.size(0), 1)].ToInt16();  //gets random possible action

            expandableMoves[action] = 0;

            torch.Tensor childState = state.clone();
            childState = game.GetNextState(childState, action, 1);
            childState = game.ChangePerspective(childState, -1);
            Node child = new Node(game, config, childState, this, action);
            this.children.Add(child);
            return child!;
        }

        public int Simulate()
        {
            bool terminated = game.GetTerminated(this.State, this.ActionTaken);
            int value = game.GetValue();
            value = -value;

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
                    value = -value;
                }
                rollOutPlayer = game.GetOpponent(rollOutPlayer);
            }
            return value;
        }

        public void Backpropagate(double value)
        {
            this.valueSum += value;
            this.visitCount++;

            value = -value;
            if (parent != null)
            {
                parent.Backpropagate(value);
            }
        }
    }
    /// <summary>Neural-network-guided MCTS: priors and leaf values come from the ResNet.</summary>
    public class NNMCTS
    {
        ResNet model;
        Game game;
        AlphaZeroConfig config;
        Encoder encoder;
        public NNMCTS(Game game, AlphaZeroConfig config, ResNet model, Encoder encoder)
        {
            this.game = game;
            this.config = config;
            this.model = model;
            this.encoder = encoder;
        }
        public  torch.Tensor Search(torch.Tensor state)
        {
            NNNode root = new NNNode(game, config, state);
            Tuple<Tensor, Tensor> output = model.forward(encoder.encode(state).to(model.Device));
            torch.Tensor policy = output.Item1;
            policy = softmax(policy, dim: 1);
            Dirichlet dirichlet = torch.distributions.Dirichlet(torch.full_like(policy, config.DirichletAlpha));
            policy = (1 - config.DirichletEpsilon) * policy + config.DirichletEpsilon * dirichlet.sample(new long[] { 1 }).squeeze();

            torch.Tensor validMoves = game.GetValidMoves(state);
            policy = policy * validMoves;
            policy /= policy.sum();
            root.Expand(policy);

            for (int i = 0; i < config.NumSearches; i++)
            {
                NNNode node = root;
                while (node.IsFullyExpanded() == true)
                {
                    node = node.Select();
                }
                bool terminated = game.GetTerminated(node.State, node.ActionTaken);
                double value = game.GetValue();
                value = -value;

                if (!terminated)
                {
                    output = model.forward((encoder.encode(node.State).to(model.Device)).unsqueeze(0));
                    policy = output.Item1;
                    torch.Tensor tensorValue = output.Item2;
                    policy = torch.softmax(policy, dim: 1).squeeze(0);
                    validMoves = game.GetValidMoves(node.State);
                    policy = policy * validMoves;       //hides invalid moves
                    policy /= policy.sum();
                    value = tensorValue.ToDouble();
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
    /// <summary>A node in the neural MCTS tree, carrying a prior probability.</summary>
    public class NNNode
    {
        Game game;
        AlphaZeroConfig config;
        torch.Tensor state;
        public torch.Tensor State
        {
            get { return state; }
        }
        NNNode? parent;
        int actionTaken;
        public int ActionTaken
        {
            get { return actionTaken; }
        }
        List<NNNode> children = new();
        public List<NNNode> Children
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
        public NNNode(Game game, AlphaZeroConfig config, torch.Tensor state, NNNode? parent=null, int actionTaken=-1, double prior = 0, int visitCount=0)
        {
            this.game = game;
            this.config = config;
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
            return q_value + config.C * child.prior * (Math.Sqrt(visitCount) / (child.visitCount+1));

        }
        public NNNode Select()
        {
            NNNode? bestChild = null;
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
            return bestChild!;
        }

        public NNNode Expand(torch.Tensor policy)
        {
            NNNode? child = null;
            for (int i=0; i < policy.size(0); i++)
            {
                if (policy[i].ToDouble()>0)
                {
                    int action = i;
                    torch.Tensor childState = state.clone();
                    childState = game.GetNextState(childState, action, 1);
                    childState = game.ChangePerspective(childState, -1);
                    child = new NNNode(game, config, childState, this, action, policy[i].ToDouble());
                    this.children.Add(child);
                }
            }
            return child!;
        }

        public void Backpropagate(double value)
        {
            this.valueSum += value;
            this.visitCount++;

            value = -value;
            if (parent != null)
            {
                parent.Backpropagate(value);
            }
        }
    }
    /// <summary>Batched neural MCTS that searches many self-play games at once.</summary>
    public class NNMCTSParallel
    {
        ResNet model;
        Game game;
        AlphaZeroConfig config;
        Encoder encoder;
        public NNMCTSParallel(Game game, AlphaZeroConfig config, ResNet model, Encoder encoder)
        {
            this.game = game;
            this.config = config;
            this.model = model;
            this.encoder = encoder;
        }
        public void Search(torch.Tensor states, SPG[] spGames)
        {
            torch.Tensor tensorValue = null!;
            Tuple<Tensor, Tensor> output = model.forward(encoder.encode(states).to(model.Device));
            torch.Tensor policy = output.Item1;
            policy = softmax(policy, dim: 1);
            Dirichlet dirichlet = torch.distributions.Dirichlet(torch.full_like(policy, config.DirichletAlpha));
            policy = (1 - config.DirichletEpsilon) * policy + config.DirichletEpsilon * dirichlet.sample(new long[] {1}).squeeze();

            for (int i = 0; i < spGames.Length; i++)
            {
                Tensor spgPolicy = policy[i];
                torch.Tensor validMoves = game.GetValidMoves(states[i]);
                spgPolicy = spgPolicy * validMoves;
                spgPolicy /= spgPolicy.sum();
                spGames[i].Root = new NNNode(game, config, states[i], visitCount:1);
                spGames[i].Root!.Expand(spgPolicy);

            }

            for (int i = 0; i < config.NumSearches; i++)
            {
                for (int j = 0; j < spGames.Length; j++)
                {
                    spGames[j].Node = null;
                    NNNode node = spGames[j].Root!;
                    while (node.IsFullyExpanded() == true)
                    {
                        node = node.Select();
                    }
                    bool terminated = game.GetTerminated(node.State, node.ActionTaken);
                    double value = game.GetValue();
                    value = -value;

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
                        temp[k] = spGames[expandableSpGame[k].ToInt16()].Node!.State;
                    }
                    states = torch.stack(temp);

                    output = model.forward(encoder.encode(states).to(model.Device));
                    policy = output.Item1;
                    tensorValue = output.Item2;
                    policy = torch.softmax(policy, dim: 1);
                }
                for (int j = 0; j < expandableSpGame.numel(); j++)
                {
                    NNNode node = spGames[expandableSpGame[j].ToInt32()].Node!;
                    Tensor spgPolicy = policy[j];
                    double spgValue = tensorValue[j].ToDouble();

                    torch.Tensor validMoves = game.GetValidMoves(node.State);
                    spgPolicy = spgPolicy * validMoves;
                    spgPolicy /= spgPolicy.sum();

                    node.Expand(spgPolicy);
                    node.Backpropagate(spgValue);
                }


            }
        }
    }
    /// <summary>Self-Play Game: per-game state and memory used during parallel self-play.</summary>
    public class SPG
    {
        Tensor state;
        public Tensor State
        {
            get { return state; }
            set { state = value; }
        }
        NNNode? root;
        public NNNode? Root
        {
            get { return root; }
            set { root = value; }
        }
        NNNode? node;
        public NNNode? Node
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
}
