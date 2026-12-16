//! Static evaluation wrapper.
//!
//! All the real work is in `nnue.rs`: the board already keeps the neural
//! network's incremental accumulators up to date, so evaluating a leaf is
//! just one forward pass through the small output head.

use crate::board::Board;
use crate::nnue;

/// NNUE scores run about twice as large as the old hand-crafted eval, so we
/// divide by 2 to keep the search's pruning margins sensible.
pub const NNUE_EVAL_DIV: i32 = 2;

/// Static evaluation from the side-to-move's point of view, in centipawns.
pub fn evaluate(board: &Board) -> i32 {
    let pieces = board.occ_all().count_ones();
    nnue::evaluate(&board.acc, board.side_to_move, pieces) / NNUE_EVAL_DIV
}
