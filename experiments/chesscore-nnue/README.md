# chesscore-nnue

NNUE evaluation for the chess core. `Position` wraps `chesscore::Position` and
keeps the network's incremental accumulator in step: every move goes through
`make`/`unmake` here, and the accumulator is updated before the board changes.

Setup: the embedded net is not in git. Copy it before building:
`cp ../../stockfish-challenge/net/nnue.bin net/nnue.bin` (gitignored; embedded
at compile time). `Position::from_fen_plain` gives a position with no net, for
move-generation work; `evaluate` needs a net.

Tests: the evaluations on four reference positions match the values from the
engine before the split; the accumulator matches a full refresh after each move
of a randomised walk (captures, castling, en passant and promotions covered).
