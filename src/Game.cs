using System.Text;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using static TorchSharp.torch.nn.functional;
using static TorchSharp.TensorExtensionMethods;

namespace AlphaZeroTicTacToe
{
    /// <summary>Rules of the 6x6 four-in-a-row game: state transitions, win/terminal checks, and perspective flips.</summary>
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
            int row = action / NUMCOL;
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

            int row = action / NUMCOL;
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
    /// <summary>Encodes a board into three planes (opponent / empty / current player) for the network.</summary>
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
}
