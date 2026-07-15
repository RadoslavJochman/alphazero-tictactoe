using System;
using System.Collections.Generic;
using TorchSharp;
using static TorchSharp.torch;

namespace AlphaZeroTicTacToe
{
    /// <summary>
    /// Rules of the 6x6 four-in-a-row game.
    ///
    /// The board is a plain <c>int[36]</c> in row-major order: +1 = player X, -1 = player O,
    /// 0 = empty. Everything here is ordinary C# — no tensors. Tensors are ~1000x slower for
    /// 36-element boards because every index and comparison allocates and dispatches through
    /// the native library, and this code runs millions of times per training iteration.
    ///
    /// All methods are pure (no shared mutable state), so they are safe to call concurrently.
    /// </summary>
    public class Game
    {
        public const int Rows = 6;
        public const int Cols = 6;
        public const int WinLength = 4;

        /// <summary>Number of distinct moves (one per cell).</summary>
        public int ActionSize => Rows * Cols;

        public int GetNUMROWS => Rows;
        public int GetNUMCOLS => Cols;

        /// <summary>An empty board.</summary>
        public int[] GetInitialState() => new int[Rows * Cols];

        /// <summary>Returns a new board with <paramref name="action"/> played by <paramref name="player"/>.</summary>
        public int[] GetNextState(int[] board, int action, int player)
        {
            int[] next = (int[])board.Clone();
            next[action] = player;
            return next;
        }

        /// <summary>Mask of empty cells; <c>true</c> means the move is legal.</summary>
        public bool[] GetValidMoves(int[] board)
        {
            bool[] valid = new bool[board.Length];
            for (int i = 0; i < board.Length; i++)
            {
                valid[i] = board[i] == 0;
            }
            return valid;
        }

        /// <summary>Number of empty cells.</summary>
        public int CountValidMoves(int[] board)
        {
            int count = 0;
            for (int i = 0; i < board.Length; i++)
            {
                if (board[i] == 0) count++;
            }
            return count;
        }

        // Direction vectors: horizontal, vertical, and the two diagonals.
        private static readonly int[] DirRow = { 0, 1, 1, 1 };
        private static readonly int[] DirCol = { 1, 0, 1, -1 };

        /// <summary>
        /// True if the piece just placed at <paramref name="action"/> completes a line of
        /// <see cref="WinLength"/>. Only lines through that cell can be new, so we scan
        /// outwards from it in each of the four directions.
        /// </summary>
        public bool CheckWinner(int[] board, int action)
        {
            if (action < 0) return false;

            int player = board[action];
            if (player == 0) return false;

            int row = action / Cols;
            int col = action % Cols;

            for (int d = 0; d < 4; d++)
            {
                int count = 1;                       // the piece we just placed
                count += CountInDirection(board, row, col, DirRow[d], DirCol[d], player);
                count += CountInDirection(board, row, col, -DirRow[d], -DirCol[d], player);
                if (count >= WinLength) return true;
            }
            return false;
        }

        /// <summary>Counts consecutive <paramref name="player"/> pieces walking away from (row, col).</summary>
        private static int CountInDirection(int[] board, int row, int col, int dRow, int dCol, int player)
        {
            int count = 0;
            int r = row + dRow;
            int c = col + dCol;
            while (r >= 0 && r < Rows && c >= 0 && c < Cols && board[r * Cols + c] == player)
            {
                count++;
                r += dRow;
                c += dCol;
            }
            return count;
        }

        /// <summary>
        /// Whether the game has ended after <paramref name="action"/>.
        /// <paramref name="value"/> is 1 if that move won, 0 for a draw or an unfinished game.
        /// </summary>
        public bool GetTerminated(int[] board, int action, out int value)
        {
            if (CheckWinner(board, action))
            {
                value = 1;
                return true;
            }
            if (CountValidMoves(board) == 0)
            {
                value = 0;      // draw
                return true;
            }
            value = 0;
            return false;
        }

        public int GetOpponent(int player) => -player;

        public int GetOpponentValue(int value) => -value;

        /// <summary>
        /// Returns the board as seen by <paramref name="player"/>, i.e. with that player's
        /// pieces as +1. Search always works in the "side to move is +1" frame.
        /// </summary>
        public int[] ChangePerspective(int[] board, int player)
        {
            int[] flipped = new int[board.Length];
            for (int i = 0; i < board.Length; i++)
            {
                flipped[i] = board[i] * player;
            }
            return flipped;
        }

        public void PrintBoard(int[] board)
        {
            Console.WriteLine();
            Console.Write("  ");
            for (int c = 0; c < Cols; c++) Console.Write("{0} ", c);
            Console.WriteLine();

            for (int r = 0; r < Rows; r++)
            {
                Console.Write("{0} ", r);
                for (int c = 0; c < Cols; c++)
                {
                    int cell = board[r * Cols + c];
                    Console.Write(cell == 1 ? "X " : cell == -1 ? "O " : ". ");
                }
                Console.WriteLine();
            }
        }
    }

    /// <summary>
    /// Turns boards into network input: three planes (opponent / empty / current player).
    ///
    /// This is the single place where boards become tensors. It encodes a whole batch into one
    /// contiguous buffer and makes exactly one tensor, so the GPU gets one transfer per network
    /// call instead of one per board.
    /// </summary>
    public class Encoder
    {
        private const int Planes = 3;

        /// <summary>Encodes a batch of boards into a <c>[N, 3, 6, 6]</c> float tensor on <paramref name="device"/>.</summary>
        public torch.Tensor Encode(IReadOnlyList<int[]> boards, torch.Device device)
        {
            int n = boards.Count;
            int cells = Game.Rows * Game.Cols;
            float[] data = new float[n * Planes * cells];

            for (int b = 0; b < n; b++)
            {
                int[] board = boards[b];
                int baseIndex = b * Planes * cells;
                for (int i = 0; i < cells; i++)
                {
                    int cell = board[i];
                    // plane 0: opponent, plane 1: empty, plane 2: current player
                    if (cell == -1) data[baseIndex + i] = 1f;
                    else if (cell == 0) data[baseIndex + cells + i] = 1f;
                    else data[baseIndex + 2 * cells + i] = 1f;
                }
            }

            return torch.tensor(data, new long[] { n, Planes, Game.Rows, Game.Cols }).to(device);
        }

        /// <summary>Encodes a single board into a <c>[1, 3, 6, 6]</c> tensor.</summary>
        public torch.Tensor Encode(int[] board, torch.Device device) => Encode(new[] { board }, device);
    }
}
