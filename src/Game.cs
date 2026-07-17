using System;
using System.Collections.Generic;
using TorchSharp;
using static TorchSharp.torch;

namespace AlphaZeroTicTacToe
{
    /// <summary>
    /// A position: the grid plus whether the pie-rule swap has already been spent.
    ///
    /// The flag has to live here rather than be derived from the board. Swapping negates the
    /// stones instead of adding one, so the board after a swap is indistinguishable from the
    /// board before it — without this flag the swap stays legal forever and the two players can
    /// swap back and forth indefinitely.
    /// </summary>
    public readonly struct GameState
    {
        /// <summary>Row-major cells: +1 = side to move, -1 = opponent, 0 = empty.</summary>
        public int[] Board { get; }

        /// <summary>True once the swap has been played; it may only ever be used once.</summary>
        public bool SwapUsed { get; }

        public GameState(int[] board, bool swapUsed)
        {
            Board = board;
            SwapUsed = swapUsed;
        }
    }

    /// <summary>
    /// Rules of 8x8 five-in-a-row with the pie rule.
    ///
    /// The board is a plain <c>int[64]</c>. Everything here is ordinary C# — no tensors. Tensors
    /// are ~1000x slower for boards this small because every index and comparison allocates and
    /// dispatches through the native library, and this code runs millions of times per iteration.
    ///
    /// The pie rule (as in Hex and Gomoku) offsets the first player's advantage: the second
    /// player may, on their first turn only, take over the opening stone instead of replying to
    /// it. That makes the opening move worth roughly nothing, which is the point.
    ///
    /// All methods are pure (no shared mutable state), so they are safe to call concurrently.
    /// </summary>
    public class Game
    {
        public const int Rows = 8;
        public const int Cols = 8;
        public const int WinLength = 5;
        public const int Cells = Rows * Cols;

        /// <summary>One move per cell, plus the pie-rule swap.</summary>
        public int ActionSize => Cells + 1;

        /// <summary>The action index that invokes the pie-rule swap.</summary>
        public int SwapAction => Cells;

        public int GetNUMROWS => Rows;
        public int GetNUMCOLS => Cols;

        /// <summary>An empty board with the swap still available.</summary>
        public GameState GetInitialState() => new GameState(new int[Cells], false);

        /// <summary>Returns a new state with <paramref name="action"/> played by <paramref name="player"/>.</summary>
        public GameState GetNextState(GameState state, int action, int player)
        {
            int[] next = (int[])state.Board.Clone();

            if (action == SwapAction)
            {
                // The pie rule: ownership of every stone changes hands. No stone is placed, so
                // the piece count is unchanged — which is exactly why SwapUsed must be recorded.
                for (int i = 0; i < next.Length; i++)
                {
                    next[i] = -next[i];
                }
                return new GameState(next, true);
            }

            next[action] = player;
            return new GameState(next, state.SwapUsed);
        }

        /// <summary>Mask over all <see cref="ActionSize"/> actions; <c>true</c> means legal.</summary>
        public bool[] GetValidMoves(GameState state)
        {
            bool[] valid = new bool[ActionSize];
            int pieceCount = 0;

            for (int i = 0; i < Cells; i++)
            {
                valid[i] = state.Board[i] == 0;
                if (state.Board[i] != 0) pieceCount++;
            }

            // Swapping is only offered as a reply to the opening stone, and only once per game.
            valid[SwapAction] = pieceCount == 1 && !state.SwapUsed;

            return valid;
        }

        /// <summary>Number of legal actions, including the swap when it is available.</summary>
        public int CountValidMoves(GameState state)
        {
            int count = 0;
            int pieceCount = 0;

            for (int i = 0; i < Cells; i++)
            {
                if (state.Board[i] == 0) count++;
                else pieceCount++;
            }

            if (pieceCount == 1 && !state.SwapUsed) count++;

            return count;
        }

        // Direction vectors: horizontal, vertical, and the two diagonals.
        private static readonly int[] DirRow = { 0, 1, 1, 1 };
        private static readonly int[] DirCol = { 1, 0, 1, -1 };

        /// <summary>
        /// True if the stone just placed at <paramref name="action"/> completes a line of
        /// <see cref="WinLength"/>. Only lines through that cell can be new, so we scan outwards
        /// from it in each of the four directions.
        /// </summary>
        public bool CheckWinner(GameState state, int action)
        {
            // A swap places no stone, so it can never be a winning move.
            if (action < 0 || action == SwapAction) return false;

            int[] board = state.Board;
            int player = board[action];
            if (player == 0) return false;

            int row = action / Cols;
            int col = action % Cols;

            for (int d = 0; d < 4; d++)
            {
                int count = 1;                       // the stone we just placed
                count += CountInDirection(board, row, col, DirRow[d], DirCol[d], player);
                count += CountInDirection(board, row, col, -DirRow[d], -DirCol[d], player);
                if (count >= WinLength) return true;
            }
            return false;
        }

        /// <summary>Counts consecutive <paramref name="player"/> stones walking away from (row, col).</summary>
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
        public bool GetTerminated(GameState state, int action, out int value)
        {
            if (CheckWinner(state, action))
            {
                value = 1;
                return true;
            }
            if (CountValidMoves(state) == 0)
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
        /// Returns the position as seen by <paramref name="player"/>, i.e. with that player's
        /// stones as +1. Search always works in the "side to move is +1" frame.
        /// </summary>
        public GameState ChangePerspective(GameState state, int player)
        {
            int[] flipped = new int[Cells];
            for (int i = 0; i < Cells; i++)
            {
                flipped[i] = state.Board[i] * player;
            }
            return new GameState(flipped, state.SwapUsed);
        }

        public void PrintBoard(GameState state)
        {
            Console.WriteLine();
            Console.Write("   ");
            for (int c = 0; c < Cols; c++) Console.Write("{0} ", c);
            Console.WriteLine();

            for (int r = 0; r < Rows; r++)
            {
                Console.Write("{0}  ", r);
                for (int c = 0; c < Cols; c++)
                {
                    int cell = state.Board[r * Cols + c];
                    Console.Write(cell == 1 ? "X " : cell == -1 ? "O " : ". ");
                }
                Console.WriteLine();
            }
        }
    }

    /// <summary>
    /// Turns positions into network input: four 8x8 planes — opponent stones, empty cells,
    /// current player's stones, and a constant plane marking whether the swap is still
    /// available. That fourth plane is what lets the network tell an opening reply apart from
    /// the identical-looking position that follows a swap.
    ///
    /// This is the single place where positions become tensors. It encodes a whole batch into
    /// one contiguous buffer and makes exactly one tensor, so the GPU gets one transfer per
    /// network call instead of one per board.
    /// </summary>
    public class Encoder
    {
        /// <summary>Number of input planes. Network.cs builds its first conv from this.</summary>
        public const int Planes = 4;

        /// <summary>Encodes a batch into an <c>[N, 4, 8, 8]</c> float tensor on <paramref name="device"/>.</summary>
        public torch.Tensor Encode(IReadOnlyList<GameState> states, torch.Device device)
        {
            int n = states.Count;
            int cells = Game.Cells;
            float[] data = new float[n * Planes * cells];

            for (int b = 0; b < n; b++)
            {
                GameState state = states[b];
                int[] board = state.Board;
                int baseIndex = b * Planes * cells;
                int pieceCount = 0;

                for (int i = 0; i < cells; i++)
                {
                    int cell = board[i];
                    // plane 0: opponent, plane 1: empty, plane 2: current player
                    if (cell == -1) data[baseIndex + i] = 1f;
                    else if (cell == 0) data[baseIndex + cells + i] = 1f;
                    else data[baseIndex + 2 * cells + i] = 1f;

                    if (cell != 0) pieceCount++;
                }

                // plane 3: all ones while the pie-rule swap is still on the table
                if (pieceCount == 1 && !state.SwapUsed)
                {
                    for (int i = 0; i < cells; i++)
                    {
                        data[baseIndex + 3 * cells + i] = 1f;
                    }
                }
            }

            return torch.tensor(data, new long[] { n, Planes, Game.Rows, Game.Cols }).to(device);
        }

        /// <summary>Encodes a single position into a <c>[1, 4, 8, 8]</c> tensor.</summary>
        public torch.Tensor Encode(GameState state, torch.Device device) => Encode(new[] { state }, device);
    }
}
