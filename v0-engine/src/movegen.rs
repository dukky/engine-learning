//! Move generation.
//!
//! `pseudo_legal_moves` generates moves that follow the movement rules of
//! each piece but may leave the own king in check. `Board::legal_moves`
//! filters those out by actually playing each move on a copy of the board.

use crate::board::Board;
use crate::types::{file_of, rank_of, Color, Move, MoveKind, MoveList, Piece, PieceKind};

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

const KING_STEPS: [(i8, i8); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

fn square_from(file: i8, rank: i8) -> Option<u8> {
    if (0..8).contains(&file) && (0..8).contains(&rank) {
        Some((rank * 8 + file) as u8)
    } else {
        None
    }
}

pub fn pseudo_legal_moves(board: &Board) -> MoveList {
    let mut moves = MoveList::new();
    let us = board.side_to_move;
    let them = us.opposite();

    for from in 0..64u8 {
        let piece = match board.squares[from as usize] {
            Some(piece) if piece.color == us => piece,
            _ => continue,
        };

        match piece.kind {
            PieceKind::Pawn => generate_pawn_moves(board, from, us, them, &mut moves),
            PieceKind::Knight => generate_step_moves(board, from, them, &KNIGHT_STEPS, &mut moves),
            PieceKind::Bishop => generate_slider_moves(board, from, them, &BISHOP_DIRS, &mut moves),
            PieceKind::Rook => generate_slider_moves(board, from, them, &ROOK_DIRS, &mut moves),
            PieceKind::Queen => {
                generate_slider_moves(board, from, them, &BISHOP_DIRS, &mut moves);
                generate_slider_moves(board, from, them, &ROOK_DIRS, &mut moves);
            }
            PieceKind::King => {
                generate_step_moves(board, from, them, &KING_STEPS, &mut moves);
                generate_castling_moves(board, from, us, them, &mut moves);
            }
        }
    }

    moves
}

fn push_promotions(from: u8, to: u8, moves: &mut MoveList) {
    for kind in [
        PieceKind::Queen,
        PieceKind::Rook,
        PieceKind::Bishop,
        PieceKind::Knight,
    ] {
        moves.push(Move::new(from, to, MoveKind::Promotion(kind)));
    }
}

fn generate_pawn_moves(board: &Board, from: u8, us: Color, them: Color, moves: &mut MoveList) {
    let file = file_of(from) as i8;
    let rank = rank_of(from) as i8;
    let forward: i8 = if us == Color::White { 1 } else { -1 };
    let start_rank: i8 = if us == Color::White { 1 } else { 6 };
    let promotion_rank: i8 = if us == Color::White { 7 } else { 0 };
    let next_rank = rank + forward;

    // Pushes straight ahead.
    if let Some(one) = square_from(file, next_rank) {
        if board.squares[one as usize].is_none() {
            if next_rank == promotion_rank {
                push_promotions(from, one, moves);
            } else {
                moves.push(Move::new(from, one, MoveKind::Normal));
                // From the starting rank a pawn may move two squares if both
                // are empty.
                if rank == start_rank {
                    if let Some(two) = square_from(file, rank + 2 * forward) {
                        if board.squares[two as usize].is_none() {
                            moves.push(Move::new(from, two, MoveKind::DoublePawnPush));
                        }
                    }
                }
            }
        }
    }

    // Diagonal captures, including en passant.
    for df in [-1i8, 1] {
        let Some(to) = square_from(file + df, next_rank) else {
            continue;
        };
        if let Some(target) = board.squares[to as usize] {
            if target.color == them {
                if next_rank == promotion_rank {
                    push_promotions(from, to, moves);
                } else {
                    moves.push(Move::new(from, to, MoveKind::Normal));
                }
            }
        } else if board.en_passant == Some(to) {
            moves.push(Move::new(from, to, MoveKind::EnPassant));
        }
    }
}

fn generate_step_moves(
    board: &Board,
    from: u8,
    them: Color,
    steps: &[(i8, i8)],
    moves: &mut MoveList,
) {
    let file = file_of(from) as i8;
    let rank = rank_of(from) as i8;
    for &(df, dr) in steps {
        let Some(to) = square_from(file + df, rank + dr) else {
            continue;
        };
        match board.squares[to as usize] {
            None => moves.push(Move::new(from, to, MoveKind::Normal)),
            Some(piece) if piece.color == them => moves.push(Move::new(from, to, MoveKind::Normal)),
            _ => {}
        }
    }
}

fn generate_slider_moves(
    board: &Board,
    from: u8,
    them: Color,
    dirs: &[(i8, i8)],
    moves: &mut MoveList,
) {
    let start_file = file_of(from) as i8;
    let start_rank = rank_of(from) as i8;
    for &(df, dr) in dirs {
        let mut file = start_file + df;
        let mut rank = start_rank + dr;
        while let Some(to) = square_from(file, rank) {
            match board.squares[to as usize] {
                None => moves.push(Move::new(from, to, MoveKind::Normal)),
                Some(piece) if piece.color == them => {
                    moves.push(Move::new(from, to, MoveKind::Normal));
                    break;
                }
                Some(_) => break,
            }
            file += df;
            rank += dr;
        }
    }
}

fn generate_castling_moves(board: &Board, from: u8, us: Color, them: Color, moves: &mut MoveList) {
    let white_rook = Some(Piece::new(Color::White, PieceKind::Rook));
    let black_rook = Some(Piece::new(Color::Black, PieceKind::Rook));

    match us {
        Color::White if from == 4 => {
            // King e1 -> g1 (kingside): f1 and g1 empty, e1/f1/g1 not attacked.
            if board.castling.white_kingside
                && board.squares[7] == white_rook
                && board.squares[5].is_none()
                && board.squares[6].is_none()
                && !board.is_square_attacked(4, them)
                && !board.is_square_attacked(5, them)
                && !board.is_square_attacked(6, them)
            {
                moves.push(Move::new(4, 6, MoveKind::Castle));
            }
            // King e1 -> c1 (queenside): b1, c1, d1 empty, e1/d1/c1 not attacked.
            if board.castling.white_queenside
                && board.squares[0] == white_rook
                && board.squares[1].is_none()
                && board.squares[2].is_none()
                && board.squares[3].is_none()
                && !board.is_square_attacked(4, them)
                && !board.is_square_attacked(3, them)
                && !board.is_square_attacked(2, them)
            {
                moves.push(Move::new(4, 2, MoveKind::Castle));
            }
        }
        Color::Black if from == 60 => {
            // King e8 -> g8.
            if board.castling.black_kingside
                && board.squares[63] == black_rook
                && board.squares[61].is_none()
                && board.squares[62].is_none()
                && !board.is_square_attacked(60, them)
                && !board.is_square_attacked(61, them)
                && !board.is_square_attacked(62, them)
            {
                moves.push(Move::new(60, 62, MoveKind::Castle));
            }
            // King e8 -> c8.
            if board.castling.black_queenside
                && board.squares[56] == black_rook
                && board.squares[57].is_none()
                && board.squares[58].is_none()
                && board.squares[59].is_none()
                && !board.is_square_attacked(60, them)
                && !board.is_square_attacked(59, them)
                && !board.is_square_attacked(58, them)
            {
                moves.push(Move::new(60, 58, MoveKind::Castle));
            }
        }
        _ => {}
    }
}
