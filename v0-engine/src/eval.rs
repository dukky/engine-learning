//! Static evaluation: estimate who is better without searching ahead.
//!
//! The score is in centipawns from the side-to-move's point of view
//! (positive = good for the player who is about to move).
//!
//! Most of the evaluation comes from tuned piece-square tables (`psqt.rs`),
//! which already include material values: a knight on a central square is
//! worth more than a knight in the corner. On top of that we add a handful
//! of classic chess ideas:
//!   * bishop pair
//!   * pawn structure: doubled, isolated and passed pawns
//!   * rooks on open / semi-open files and on the seventh rank
//!   * simple pawn shield around the king
//!   * mobility (how many squares each piece can move to)
//!   * endgame mop-up: push the enemy king to the edge and bring our king
//!
//! Every term has a middlegame (mg) and an endgame (eg) value. At the end we
//! blend them according to how much material is left on the board ("phase").

use crate::board::Board;
use crate::psqt;
use crate::types::{file_of, rank_of, Color, PieceKind};

/// Phase weight for each piece kind. Total at the start is 24.
const PHASE_WEIGHT: [i32; 6] = [0, 1, 1, 2, 4, 0];

const BISHOP_PAIR: (i32, i32) = (13, 66);
const DOUBLED_PAWN: (i32, i32) = (8, 7);
const ISOLATED_PAWN: (i32, i32) = (5, 7);
const ROOK_OPEN_FILE: (i32, i32) = (42, -10);
const ROOK_SEMI_OPEN_FILE: (i32, i32) = (11, 12);
const ROOK_SEVENTH_RANK: (i32, i32) = (-5, 50);

/// Passed pawn bonus by relative rank (index 1 = rank 2, ..., 6 = rank 7).
const PASSED_PAWN: [(i32, i32); 8] = [
    (0, 0),
    (13, 37),
    (8, 17),
    (-30, 38),
    (10, 29),
    (91, -4),
    (25, -10),
    (0, 0),
];

/// Extra passed pawn bonus when the path to promotion is completely empty.
const PASSED_FREE_PATH: [(i32, i32); 8] = [
    (0, 0),
    (-7, 11),
    (-14, 7),
    (-7, 13),
    (14, 11),
    (35, 5),
    (71, 70),
    (0, 0),
];

/// Mobility bonus per reachable square, indexed by piece kind.
const MOBILITY: [(i32, i32); 6] = [
    (0, 0),
    (5, 4), // knight
    (6, 3), // bishop
    (3, 3), // rook
    (3, 3), // queen
    (0, 0),
];

const NON_PAWN_VALUE: [i32; 6] = [0, 320, 330, 500, 900, 0];

const TEMPO_BONUS: i32 = 10;

fn add(mg: &mut i32, eg: &mut i32, sign: i32, term: (i32, i32)) {
    *mg += sign * term.0;
    *eg += sign * term.1;
}

/// Evaluate `board` from the point of view of the side to move.
pub fn evaluate(board: &Board) -> i32 {
    let mut mg = 0;
    let mut eg = 0;
    let mut phase = 0;

    let mut pawn_files = [[0i32; 8]; 2];
    // Most advanced / least advanced pawn rank per file (sentinels if none).
    let mut pawn_min_rank = [[8i32; 8]; 2];
    let mut pawn_max_rank = [[-1i32; 8]; 2];
    let mut piece_counts = [[0i32; 6]; 2];

    // Pass 1: material + piece-square tables, phase, pawn file information.
    for sq in 0..64u8 {
        let Some(piece) = board.squares[sq as usize] else {
            continue;
        };
        let kind = piece.kind;
        let color_index = piece.color.index();
        let rel_sq = if piece.color == Color::White {
            sq as usize
        } else {
            // Flip ranks so black uses the same piece-square tables as white.
            (sq ^ 56) as usize
        };
        let sign = if piece.color == Color::White { 1 } else { -1 };

        mg += sign * psqt::PSQT_MG[kind.index()][rel_sq];
        eg += sign * psqt::PSQT_EG[kind.index()][rel_sq];
        phase += PHASE_WEIGHT[kind.index()];
        piece_counts[color_index][kind.index()] += 1;

        if kind == PieceKind::Pawn {
            let file = file_of(sq) as usize;
            let rank = rank_of(sq) as i32;
            pawn_files[color_index][file] += 1;
            pawn_min_rank[color_index][file] = pawn_min_rank[color_index][file].min(rank);
            pawn_max_rank[color_index][file] = pawn_max_rank[color_index][file].max(rank);
        }
    }

    let phase = phase.clamp(0, 24);

    // Pass 2: positional terms for every piece.
    for sq in 0..64u8 {
        let Some(piece) = board.squares[sq as usize] else {
            continue;
        };
        let color = piece.color;
        let sign = if color == Color::White { 1 } else { -1 };
        let color_index = color.index();
        let enemy_index = color.opposite().index();
        let file = file_of(sq) as usize;
        let rank = rank_of(sq) as i32;
        let rel_rank = if color == Color::White {
            rank
        } else {
            7 - rank
        };

        match piece.kind {
            PieceKind::Pawn => {
                // Doubled: another friendly pawn on the same file.
                if pawn_files[color_index][file] > 1 {
                    add(&mut mg, &mut eg, -sign, DOUBLED_PAWN);
                }

                // Isolated: no friendly pawn on the neighbouring files.
                let left = if file > 0 {
                    pawn_files[color_index][file - 1]
                } else {
                    0
                };
                let right = if file < 7 {
                    pawn_files[color_index][file + 1]
                } else {
                    0
                };
                if left == 0 && right == 0 {
                    add(&mut mg, &mut eg, -sign, ISOLATED_PAWN);
                }

                // Passed: no enemy pawn ahead on this file or neighbouring
                // files could stop it.
                let mut passed = true;
                for df in -1i32..=1 {
                    let nf = file as i32 + df;
                    if !(0..8).contains(&nf) {
                        continue;
                    }
                    let nf = nf as usize;
                    let enemy_ahead = if color == Color::White {
                        pawn_max_rank[enemy_index][nf] > rank
                    } else {
                        pawn_min_rank[enemy_index][nf] < rank
                    };
                    if enemy_ahead {
                        passed = false;
                        break;
                    }
                }
                if passed {
                    let r = rel_rank.clamp(1, 6) as usize;
                    add(&mut mg, &mut eg, sign, PASSED_PAWN[r]);

                    // Is every square in front of the pawn empty?
                    let step: i32 = if color == Color::White { 1 } else { -1 };
                    let mut r = rank + step;
                    let mut clear = true;
                    while (0..8).contains(&r) {
                        if board.squares[(r * 8 + file as i32) as usize].is_some() {
                            clear = false;
                            break;
                        }
                        r += step;
                    }
                    if clear {
                        add(&mut mg, &mut eg, sign, PASSED_FREE_PATH[r_of_rel(rel_rank)]);
                    }
                }
            }

            PieceKind::Rook => {
                let own_pawns = pawn_files[color_index][file];
                let enemy_pawns = pawn_files[enemy_index][file];
                if own_pawns == 0 {
                    if enemy_pawns == 0 {
                        add(&mut mg, &mut eg, sign, ROOK_OPEN_FILE);
                    } else {
                        add(&mut mg, &mut eg, sign, ROOK_SEMI_OPEN_FILE);
                    }
                }
                if rel_rank == 6 {
                    add(&mut mg, &mut eg, sign, ROOK_SEVENTH_RANK);
                }
            }

            PieceKind::Knight | PieceKind::Bishop | PieceKind::Queen => {
                let squares = mobility(board, sq, piece.kind, color);
                add(
                    &mut mg,
                    &mut eg,
                    sign,
                    (
                        MOBILITY[piece.kind.index()].0 * squares,
                        MOBILITY[piece.kind.index()].1 * squares,
                    ),
                );
            }

            PieceKind::King => {}
        }
    }

    // Bishop pair.
    for color in [Color::White, Color::Black] {
        if piece_counts[color.index()][PieceKind::Bishop.index()] >= 2 {
            let sign = if color == Color::White { 1 } else { -1 };
            add(&mut mg, &mut eg, sign, BISHOP_PAIR);
        }
    }

    // Simple king safety: a pawn shield near the king (middlegame only).
    for color in [Color::White, Color::Black] {
        let Some(king_sq) = board.king_square(color) else {
            continue;
        };
        let sign = if color == Color::White { 1 } else { -1 };
        let kf = file_of(king_sq) as i32;
        let kr = rank_of(king_sq) as i32;
        let forward: i32 = if color == Color::White { 1 } else { -1 };
        for df in -1i32..=1 {
            let file = kf + df;
            if !(0..8).contains(&file) {
                continue;
            }
            let mut has_shield = false;
            for step in 1..=2 {
                let rank = kr + forward * step;
                if (0..8).contains(&rank) {
                    let sq = (rank * 8 + file) as usize;
                    if board.squares[sq] == Some(crate::types::Piece::new(color, PieceKind::Pawn)) {
                        has_shield = true;
                    }
                }
            }
            if !has_shield {
                let penalty = if df == 0 { (-15, 0) } else { (-8, 0) };
                add(&mut mg, &mut eg, sign, penalty);
            }
        }
    }

    // Endgame mop-up: if one side is ahead by at least a rook, drive the
    // defending king to the edge and walk the attacking king closer.
    let npm_white = piece_counts[0][PieceKind::Knight.index()]
        * NON_PAWN_VALUE[PieceKind::Knight.index()]
        + piece_counts[0][PieceKind::Bishop.index()] * NON_PAWN_VALUE[PieceKind::Bishop.index()]
        + piece_counts[0][PieceKind::Rook.index()] * NON_PAWN_VALUE[PieceKind::Rook.index()]
        + piece_counts[0][PieceKind::Queen.index()] * NON_PAWN_VALUE[PieceKind::Queen.index()];
    let npm_black = piece_counts[1][PieceKind::Knight.index()]
        * NON_PAWN_VALUE[PieceKind::Knight.index()]
        + piece_counts[1][PieceKind::Bishop.index()] * NON_PAWN_VALUE[PieceKind::Bishop.index()]
        + piece_counts[1][PieceKind::Rook.index()] * NON_PAWN_VALUE[PieceKind::Rook.index()]
        + piece_counts[1][PieceKind::Queen.index()] * NON_PAWN_VALUE[PieceKind::Queen.index()];
    if phase <= 8 {
        if let (Some(white_king), Some(black_king)) = (
            board.king_square(Color::White),
            board.king_square(Color::Black),
        ) {
            if npm_white - npm_black >= 500 {
                let bonus = mop_up_bonus(white_king, black_king);
                add(&mut mg, &mut eg, 1, (0, bonus));
            } else if npm_black - npm_white >= 500 {
                let bonus = mop_up_bonus(black_king, white_king);
                add(&mut mg, &mut eg, -1, (0, bonus));
            }
        }
    }

    // Blend middlegame and endgame scores linearly with phase.
    let score = (mg * phase + eg * (24 - phase)) / 24;

    // `score` is White minus Black. Convert to side-to-move's point of view
    // and add a small bonus for having the move.
    if board.side_to_move == Color::White {
        score + TEMPO_BONUS
    } else {
        -score + TEMPO_BONUS
    }
}

fn r_of_rel(rel_rank: i32) -> usize {
    rel_rank.clamp(1, 6) as usize
}

fn mobility(board: &Board, from: u8, kind: PieceKind, color: Color) -> i32 {
    const KNIGHT_STEPS: [(i8, i8); 8] = [
        (1, 2),
        (2, 1),
        (2, -1),
        (1, -2),
        (-1, -2),
        (-2, -1),
        (-2, 1),
        (-1, 2),
    ];
    const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
    const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

    let start_file = file_of(from) as i8;
    let start_rank = rank_of(from) as i8;
    let mut count = 0;

    if kind == PieceKind::Knight {
        for &(df, dr) in &KNIGHT_STEPS {
            let file = start_file + df;
            let rank = start_rank + dr;
            if (0..8).contains(&file) && (0..8).contains(&rank) {
                match board.squares[(rank * 8 + file) as usize] {
                    None => count += 1,
                    Some(piece) if piece.color != color => count += 1,
                    Some(_) => {}
                }
            }
        }
        return count;
    }

    let mut count_dirs = |dirs: &[(i8, i8)]| {
        for &(df, dr) in dirs {
            let mut file = start_file + df;
            let mut rank = start_rank + dr;
            while (0..8).contains(&file) && (0..8).contains(&rank) {
                match board.squares[(rank * 8 + file) as usize] {
                    None => {
                        count += 1;
                        file += df;
                        rank += dr;
                    }
                    Some(piece) => {
                        if piece.color != color {
                            count += 1;
                        }
                        break;
                    }
                }
            }
        }
    };

    match kind {
        PieceKind::Bishop => count_dirs(&BISHOP_DIRS),
        PieceKind::Rook => count_dirs(&ROOK_DIRS),
        PieceKind::Queen => {
            count_dirs(&BISHOP_DIRS);
            count_dirs(&ROOK_DIRS);
        }
        _ => {}
    }
    count
}

fn distance_to_edge(sq: u8) -> i32 {
    let file = file_of(sq) as i32;
    let rank = rank_of(sq) as i32;
    file.min(7 - file).min(rank).min(7 - rank)
}

fn chebyshev_distance(a: u8, b: u8) -> i32 {
    let df = (file_of(a) as i32 - file_of(b) as i32).abs();
    let dr = (rank_of(a) as i32 - rank_of(b) as i32).abs();
    df.max(dr)
}

fn mop_up_bonus(strong_king: u8, weak_king: u8) -> i32 {
    let edge_bonus = 10 * (3 - distance_to_edge(weak_king));
    let king_bonus = 10 * (7 - chebyshev_distance(strong_king, weak_king));
    edge_bonus + king_bonus
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startpos_is_near_zero() {
        let score = evaluate(&Board::startpos());
        assert!(score.abs() < 50, "start position eval was {score}");
    }

    #[test]
    fn extra_queen_is_winning() {
        let board = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
        let score = evaluate(&board);
        assert!(score > 700, "extra queen eval was {score}");
    }

    #[test]
    fn evaluation_is_relative_to_side_to_move() {
        let white = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
        let black = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 b - - 0 1").unwrap();
        assert!(evaluate(&white) > 700);
        assert!(evaluate(&black) < -700);
    }

    #[test]
    fn passed_pawn_is_better_than_doubled() {
        let passed = Board::from_fen("4k3/8/8/8/4P3/8/8/4K3 w - - 0 1").unwrap();
        let blocked = Board::from_fen("4k3/8/8/8/4P3/3p4/8/4K3 w - - 0 1").unwrap();
        assert!(evaluate(&passed) > evaluate(&blocked));
    }
}
