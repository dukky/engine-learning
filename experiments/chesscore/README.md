# chesscore

The chess core shared by our engines and search experiments: the board,
move generation (bitboards, pin and check masks), make/unmake with an
incrementally maintained Zobrist key, FEN and UCI move text.

It has no evaluation and needs no net. Evaluation lives in layers built on top:
see `../chesscore-nnue` (NNUE attached to the position).

Public surface: `position::Position` (`startpos`, `from_fen`, `legal_moves`,
`legal_moves_into`, `legal_moves_mut`, `play`, `make`/`unmake`, `perft`,
`hash`, `to_fen`, `pieces`, `uci`, `parse_uci`, `insufficient_material`,
`is_in_check`, `side_to_move`, `halfmove_clock`).

Checks: perft 3 from the start = 8902 and Kiwipete depth 2 = 2039 (unit tests);
`perft_bench` checks full perft counts on four standard positions; `make_bench`
checks that unmake restores the FEN; the incremental key is compared with a full
recompute at every node.

Origin: the board, movegen and key code of the Rustduck engine. Its search,
UCI loop, tuning and evaluation code are not here.
