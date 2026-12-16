//! Bitboard move generation.
//!
//! `pseudo_legal_moves` generates moves that obey each piece's movement
//! rules but may leave our own king in check. `BoardCore::legal_moves`
//! filters those by playing each move and checking the king.
//!
//! With bitboards, a piece's destinations are one attack lookup AND-NOT our
//! own occupied squares, and then a simple loop over the set bits.

use crate::bitboard::{
    bishop_attacks, pop_lsb, queen_attacks, rook_attacks, KING_ATTACKS, KNIGHT_ATTACKS,
    PAWN_ATTACKS_FROM,
};
use crate::board::BoardCore;
use crate::types::{Color, Move, MoveKind, MoveList, Piece, PieceKind};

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

fn generate_pawn_moves(board: &BoardCore, us: Color, moves: &mut MoveList) {
    let them = us.opposite();
    let pawns = board.bb[us.index()][PieceKind::Pawn.index()];
    let own_occ = board.occ[us.index()];
    let enemy_occ = board.occ[them.index()];
    let empty = !(own_occ | enemy_occ);

    let forward: i8 = if us == Color::White { 8 } else { -8 };
    let start_rank: i8 = if us == Color::White { 1 } else { 6 };
    let promo_rank: i8 = if us == Color::White { 7 } else { 0 };

    let mut bits = pawns;
    while bits != 0 {
        let from = pop_lsb(&mut bits);
        let one = from as i8 + forward;

        // Straight push, if the square in front is empty.
        if (0..64).contains(&one) {
            let one_bit = 1u64 << one;
            if empty & one_bit != 0 {
                let to = one as u8;
                if (to >> 3) as i8 == promo_rank {
                    push_promotions(from, to, moves);
                } else {
                    moves.push(Move::new(from, to, MoveKind::Normal));
                    // From the starting rank a pawn may advance two squares.
                    if (from >> 3) as i8 == start_rank {
                        let two = (one + forward) as u8;
                        if empty & (1u64 << two) != 0 {
                            moves.push(Move::new(from, two, MoveKind::DoublePawnPush));
                        }
                    }
                }
            }
        }

        // Diagonal captures, including promotions.
        let mut targets = PAWN_ATTACKS_FROM[us.index()][from as usize] & enemy_occ;
        while targets != 0 {
            let to = pop_lsb(&mut targets);
            if (to >> 3) as i8 == promo_rank {
                push_promotions(from, to, moves);
            } else {
                moves.push(Move::new(from, to, MoveKind::Normal));
            }
        }

        // En passant: the target square is diagonally in front and empty,
        // but an enemy pawn just double-pushed past it.
        if let Some(ep) = board.en_passant {
            if PAWN_ATTACKS_FROM[us.index()][from as usize] & (1u64 << ep) != 0 {
                moves.push(Move::new(from, ep, MoveKind::EnPassant));
            }
        }
    }
}

fn generate_piece_moves(
    board: &BoardCore,
    us: Color,
    kind: PieceKind,
    moves: &mut MoveList,
) {
    let them = us.opposite();
    let own_occ = board.occ[us.index()];
    let all_occ = own_occ | board.occ[them.index()];
    let mut pieces = board.bb[us.index()][kind.index()];

    while pieces != 0 {
        let from = pop_lsb(&mut pieces);
        let attacks = match kind {
            PieceKind::Knight => KNIGHT_ATTACKS[from as usize],
            PieceKind::Bishop => bishop_attacks(from, all_occ),
            PieceKind::Rook => rook_attacks(from, all_occ),
            PieceKind::Queen => queen_attacks(from, all_occ),
            PieceKind::King => KING_ATTACKS[from as usize],
            PieceKind::Pawn => unreachable!(),
        };
        let mut targets = attacks & !own_occ;
        while targets != 0 {
            let to = pop_lsb(&mut targets);
            moves.push(Move::new(from, to, MoveKind::Normal));
        }
    }
}

fn generate_castling_moves(board: &BoardCore, us: Color, them: Color, moves: &mut MoveList) {
    let white_rook = Some(Piece::new(Color::White, PieceKind::Rook));
    let black_rook = Some(Piece::new(Color::Black, PieceKind::Rook));
    let occupied = board.occ_all();

    match us {
        Color::White if board.king_square(Color::White) == Some(4) => {
            // King e1 -> g1: f1 and g1 empty; e1, f1, g1 not attacked.
            if board.castling.white_kingside
                && board.squares[7] == white_rook
                && occupied & ((1u64 << 5) | (1u64 << 6)) == 0
                && !board.is_square_attacked(4, them)
                && !board.is_square_attacked(5, them)
                && !board.is_square_attacked(6, them)
            {
                moves.push(Move::new(4, 6, MoveKind::Castle));
            }
            // King e1 -> c1: b1, c1, d1 empty; e1, d1, c1 not attacked.
            if board.castling.white_queenside
                && board.squares[0] == white_rook
                && occupied & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3)) == 0
                && !board.is_square_attacked(4, them)
                && !board.is_square_attacked(3, them)
                && !board.is_square_attacked(2, them)
            {
                moves.push(Move::new(4, 2, MoveKind::Castle));
            }
        }
        Color::Black if board.king_square(Color::Black) == Some(60) => {
            // King e8 -> g8.
            if board.castling.black_kingside
                && board.squares[63] == black_rook
                && occupied & ((1u64 << 61) | (1u64 << 62)) == 0
                && !board.is_square_attacked(60, them)
                && !board.is_square_attacked(61, them)
                && !board.is_square_attacked(62, them)
            {
                moves.push(Move::new(60, 62, MoveKind::Castle));
            }
            // King e8 -> c8.
            if board.castling.black_queenside
                && board.squares[56] == black_rook
                && occupied & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59)) == 0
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

pub fn pseudo_legal_moves(board: &BoardCore) -> MoveList {
    let mut moves = MoveList::new();
    let us = board.side_to_move;
    let them = us.opposite();

    generate_pawn_moves(board, us, &mut moves);
    for kind in [
        PieceKind::Knight,
        PieceKind::Bishop,
        PieceKind::Rook,
        PieceKind::Queen,
        PieceKind::King,
    ] {
        generate_piece_moves(board, us, kind, &mut moves);
    }
    generate_castling_moves(board, us, them, &mut moves);
    moves
}
