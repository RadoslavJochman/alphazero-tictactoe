using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using static TorchSharp.torch.nn.functional;
using static TorchSharp.TensorExtensionMethods;

namespace AlphaZeroTicTacToe
{
    /// <summary>Residual network with a policy head and a value head (AlphaZero-style).</summary>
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
            startBlock = torch.nn.Sequential(torch.nn.Conv2d(Encoder.Planes, numHidden, kernelSize: 3, padding: 1),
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
    /// <summary>A single residual block: two conv + batch-norm layers with a skip connection.</summary>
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
}
