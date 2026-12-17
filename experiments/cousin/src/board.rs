//! The chess board: bitboards, rules, move making, attacks and perft.
//!
//! The board has two parts:
//!
//! * `BoardCore` is the position itself: piece bitboards, a small mailbox
//!   for quick "what is on this square?" lookups, side to move, castling,
//!   en passant and the Zobrist hash.  It is tiny and cheap to copy.
//! * `Board` wraps a `BoardCore` and adds the NNUE accumulators (about 6 KB).
//!
//! Move legality only needs `BoardCore`, so `legal_moves` copies the tiny
//! core while search moves copy the whole `Board` and update the NNUE
//! accumulators incrementally.

use std::fmt;
use std::ops::Deref;

use crate::bitboard::{
    bishop_attacks, rook_attacks, KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKERS_OF,
};
use crate::movegen;
use crate::nnue;
use crate::types::{
    file_of, parse_square, rank_of, CastlingRights, Color, Move, MoveKind, MoveList, Piece,
    PieceKind,
};
use crate::zobrist::{castling_hash_for, compute_hash, Zobrist};

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// A position without the NNUE accumulators. Copying this is cheap.
#[derive(Clone, Copy)]
pub struct BoardCore {
    /// 64 squares, a1 = index 0, h8 = index 63. Kept in sync with `bb`.
    pub squares: [Option<Piece>; 64],
    /// `bb[color][kind]`: one bitboard per colour and piece kind.
    pub bb: [[u64; 6]; 2],
    /// `occ[color]`: all squares occupied by that colour.
    pub occ: [u64; 2],
    pub side_to_move: Color,
    pub castling: CastlingRights,
    /// The square a pawn just passed over when moving two squares, if any.
    pub en_passant: Option<u8>,
    pub halfmove_clock: u32,
    pub fullmove_number: u32,
    /// Zobrist hash of the position, updated incrementally in `make_move`.
    pub hash: u64,
}

impl BoardCore {
    pub fn startpos() -> BoardCore {
        BoardCore::from_fen(START_FEN).expect("start position FEN is valid")
    }

    pub fn from_fen(fen: &str) -> Result<BoardCore, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err("FEN needs at least 4 fields".to_string());
        }

        let mut squares = [None; 64];
        let mut bb = [[0u64; 6]; 2];
        let mut occ = [0u64; 2];
        let mut rank: i32 = 7;
        let mut file: i32 = 0;
        for ch in parts[0].chars() {
            match ch {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => {
                    file += ch.to_digit(10).unwrap() as i32;
                }
                _ => {
                    let color = if ch.is_ascii_uppercase() {
                        Color::White
                    } else {
                        Color::Black
                    };
                    let kind = PieceKind::from_char(ch)
                        .ok_or_else(|| format!("bad piece character in FEN: {ch}"))?;
                    if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                        return Err("FEN piece outside the board".to_string());
                    }
                    let sq = (rank * 8 + file) as u8;
                    let piece = Piece::new(color, kind);
                    squares[sq as usize] = Some(piece);
                    let bit = 1u64 << sq;
                    bb[color.index()][kind.index()] |= bit;
                    occ[color.index()] |= bit;
                    file += 1;
                }
            }
        }

        let side_to_move = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err("FEN side to move must be w or b".to_string()),
        };

        let castling = CastlingRights::from_fen(parts[2]);
        let en_passant = if parts[3] == "-" {
            None
        } else {
            Some(parse_square(parts[3]).ok_or_else(|| "bad en passant square in FEN".to_string())?)
        };
        let halfmove_clock = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        let fullmove_number = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);

        let mut core = BoardCore {
            squares,
            bb,
            occ,
            side_to_move,
            castling,
            en_passant,
            halfmove_clock,
            fullmove_number,
            hash: 0,
        };
        for color in [Color::White, Color::Black] {
            if core.king_square(color).is_none() {
                return Err("FEN has no king for one side".to_string());
            }
        }
        core.hash = compute_hash(&core);
        Ok(core)
    }

    /// Render the position as a FEN string.
    pub fn to_fen(&self) -> String {
        let mut placement = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match self.squares[(rank * 8 + file) as usize] {
                    None => empty += 1,
                    Some(piece) => {
                        if empty > 0 {
                            placement.push(char::from_digit(empty, 10).unwrap());
                            empty = 0;
                        }
                        let ch = piece.kind.to_char();
                        placement.push(if piece.color == Color::White {
                            ch.to_ascii_uppercase()
                        } else {
                            ch
                        });
                    }
                }
            }
            if empty > 0 {
                placement.push(char::from_digit(empty, 10).unwrap());
            }
            if rank > 0 {
                placement.push('/');
            }
        }
        let mut castling = String::new();
        if self.castling.white_kingside { castling.push('K'); }
        if self.castling.white_queenside { castling.push('Q'); }
        if self.castling.black_kingside { castling.push('k'); }
        if self.castling.black_queenside { castling.push('q'); }
        if castling.is_empty() { castling.push('-'); }
        let ep = self.en_passant
            .map(crate::types::square_name)
            .unwrap_or_else(|| "-".to_string());
        format!(
            "{placement} {} {castling} {ep} {} {}",
            if self.side_to_move == Color::White { "w" } else { "b" },
            self.halfmove_clock,
            self.fullmove_number
        )
    }

    pub fn king_square(&self, color: Color) -> Option<u8> {
        let bits = self.bb[color.index()][PieceKind::King.index()];
        if bits == 0 {
            None
        } else {
            Some(bits.trailing_zeros() as u8)
        }
    }

    pub fn occ_all(&self) -> u64 {
        self.occ[0] | self.occ[1]
    }

    /// Is `sq` attacked by any piece of colour `by`?
    pub fn is_square_attacked(&self, sq: u8, by: Color) -> bool {
        let c = by.index();
        let occupied = self.occ_all();

        if PAWN_ATTACKERS_OF[c][sq as usize] & self.bb[c][PieceKind::Pawn.index()] != 0 {
            return true;
        }
        if KNIGHT_ATTACKS[sq as usize] & self.bb[c][PieceKind::Knight.index()] != 0 {
            return true;
        }
        if KING_ATTACKS[sq as usize] & self.bb[c][PieceKind::King.index()] != 0 {
            return true;
        }
        let diagonal = self.bb[c][PieceKind::Bishop.index()] | self.bb[c][PieceKind::Queen.index()];
        if bishop_attacks(sq, occupied) & diagonal != 0 {
            return true;
        }
        let straight = self.bb[c][PieceKind::Rook.index()] | self.bb[c][PieceKind::Queen.index()];
        if rook_attacks(sq, occupied) & straight != 0 {
            return true;
        }
        false
    }

    pub fn is_in_check(&self, color: Color) -> bool {
        match self.king_square(color) {
            Some(king) => self.is_square_attacked(king, color.opposite()),
            None => false,
        }
    }

    /// Is this move a capture (including en passant)?
    pub fn is_capture(&self, mv: Move) -> bool {
        mv.kind == MoveKind::EnPassant || self.squares[mv.to as usize].is_some()
    }

    /// Generate all legal moves for the side to move.
    pub fn legal_moves(&self) -> MoveList {
        let pseudo = movegen::pseudo_legal_moves(self);
        let mut legal = MoveList::new();
        let us = self.side_to_move;
        for mv in pseudo.iter() {
            let next = self.make_move(mv);
            if !next.is_in_check(us) {
                legal.push(mv);
            }
        }
        legal
    }

    /// Play a pseudo-legal move on the cheap core, without NNUE updates.
    pub fn make_move(&self, mv: Move) -> BoardCore {
        let old = *self;
        let mut next = old;
        apply_move(&old, &mut next, mv);
        next
    }

    pub fn make_null_move(&self) -> BoardCore {
        let z = Zobrist::get();
        let mut next = *self;
        let mut hash = self.hash;
        if let Some(ep) = self.en_passant {
            hash ^= z.en_passant_file(file_of(ep));
        }
        hash ^= z.side_to_move();
        next.side_to_move = self.side_to_move.opposite();
        next.en_passant = None;
        next.halfmove_clock += 1;
        next.hash = hash;
        next
    }

    pub fn perft(&self, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let moves = self.legal_moves();
        if depth == 1 {
            return moves.len() as u64;
        }
        let mut nodes = 0;
        for mv in moves.iter() {
            let next = self.make_move(mv);
            nodes += next.perft(depth - 1);
        }
        nodes
    }

    /// True when neither side has enough material to checkmate.
    pub fn insufficient_material(&self) -> bool {
        let mut pawns = 0;
        let mut knights = 0;
        let mut bishops = 0;
        let mut rooks = 0;
        let mut queens = 0;
        let mut light_bishops = 0;
        let mut dark_bishops = 0;

        for sq in 0..64u8 {
            if let Some(piece) = self.squares[sq as usize] {
                match piece.kind {
                    PieceKind::Pawn => pawns += 1,
                    PieceKind::Knight => knights += 1,
                    PieceKind::Bishop => {
                        bishops += 1;
                        if (file_of(sq) + rank_of(sq)) % 2 == 0 {
                            light_bishops += 1;
                        } else {
                            dark_bishops += 1;
                        }
                    }
                    PieceKind::Rook => rooks += 1,
                    PieceKind::Queen => queens += 1,
                    PieceKind::King => {}
                }
            }
        }

        if pawns > 0 || rooks > 0 || queens > 0 {
            return false;
        }
        if bishops + knights <= 1 {
            return true;
        }
        knights == 0 && (light_bishops == 0 || dark_bishops == 0)
    }

    pub fn parse_uci_move(&self, text: &str) -> Option<Move> {
        self.legal_moves().iter().find(|mv| mv.to_uci() == text)
    }
}

impl fmt::Display for BoardCore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for rank in (0..8).rev() {
            write!(f, "{} ", rank + 1)?;
            for file in 0..8 {
                let ch = match self.squares[(rank * 8 + file) as usize] {
                    None => '.',
                    Some(piece) => {
                        let c = piece.kind.to_char();
                        if piece.color == Color::White {
                            c.to_ascii_uppercase()
                        } else {
                            c
                        }
                    }
                };
                write!(f, "{ch} ")?;
            }
            writeln!(f)?;
        }
        writeln!(f, "  a b c d e f g h")?;
        writeln!(
            f,
            "{} to move, castling: {}, en passant: {}",
            if self.side_to_move == Color::White {
                "White"
            } else {
                "Black"
            },
            {
                let bits = self.castling.hash_bits();
                if bits == 0 {
                    "-".to_string()
                } else {
                    let mut s = String::new();
                    if self.castling.white_kingside {
                        s.push('K');
                    }
                    if self.castling.white_queenside {
                        s.push('Q');
                    }
                    if self.castling.black_kingside {
                        s.push('k');
                    }
                    if self.castling.black_queenside {
                        s.push('q');
                    }
                    s
                }
            },
            match self.en_passant {
                Some(sq) => crate::types::square_name(sq),
                None => "-".to_string(),
            }
        )
    }
}

#[derive(Clone)]
struct Delta {
    removed: [(Piece, u8); 3],
    n_removed: usize,
    added: [(Piece, u8); 3],
    n_added: usize,
}

impl Delta {
    fn new() -> Delta {
        let dummy = (Piece::new(Color::White, PieceKind::Pawn), 0);
        Delta {
            removed: [dummy; 3],
            n_removed: 0,
            added: [dummy; 3],
            n_added: 0,
        }
    }
    fn remove(&mut self, piece: Piece, sq: u8) {
        self.removed[self.n_removed] = (piece, sq);
        self.n_removed += 1;
    }
    fn add(&mut self, piece: Piece, sq: u8) {
        self.added[self.n_added] = (piece, sq);
        self.n_added += 1;
    }
}

fn remove_piece(board: &mut BoardCore, sq: u8, piece: Piece) {
    let bit = !(1u64 << sq);
    board.bb[piece.color.index()][piece.kind.index()] &= bit;
    board.occ[piece.color.index()] &= bit;
    board.squares[sq as usize] = None;
}

fn add_piece(board: &mut BoardCore, sq: u8, piece: Piece) {
    let bit = 1u64 << sq;
    board.bb[piece.color.index()][piece.kind.index()] |= bit;
    board.occ[piece.color.index()] |= bit;
    board.squares[sq as usize] = Some(piece);
}

/// Apply `mv` from `old` into `next`, updating bitboards, mailbox, clock,
/// castling rights and hash. `next` starts as a copy of `old`.
fn apply_move(old: &BoardCore, next: &mut BoardCore, mv: Move) -> Delta {
    let z = Zobrist::get();
    let mut delta = Delta::new();

    let moving_piece = old.squares[mv.from as usize].expect("move from an empty square");
    let us = moving_piece.color;

    // Remove old en passant and castling from the hash before changing them.
    let mut hash = old.hash;
    if let Some(ep) = old.en_passant {
        hash ^= z.en_passant_file(file_of(ep));
    }
    hash ^= castling_hash_for(old.castling);

    // What is captured? En passant captures a pawn on a different square.
    let captured_sq = match mv.kind {
        MoveKind::EnPassant => Some(if us == Color::White { mv.to - 8 } else { mv.to + 8 }),
        _ => {
            if old.squares[mv.to as usize].is_some() {
                Some(mv.to)
            } else {
                None
            }
        }
    };
    let captured_piece = captured_sq.and_then(|sq| old.squares[sq as usize]);

    // Moving piece leaves its old square.
    delta.remove(moving_piece, mv.from);
    hash ^= z.piece(moving_piece.color, moving_piece.kind, mv.from);
    remove_piece(next, mv.from, moving_piece);

    // Captured piece leaves the board.
    if let (Some(sq), Some(piece)) = (captured_sq, captured_piece) {
        delta.remove(piece, sq);
        hash ^= z.piece(piece.color, piece.kind, sq);
        remove_piece(next, sq, piece);
    }

    // Moving piece arrives, possibly promoted.
    let placed_kind = mv.promotion().unwrap_or(moving_piece.kind);
    let placed_piece = Piece::new(us, placed_kind);
    delta.add(placed_piece, mv.to);
    hash ^= z.piece(placed_piece.color, placed_piece.kind, mv.to);
    add_piece(next, mv.to, placed_piece);

    // Castling also moves the rook.
    if mv.kind == MoveKind::Castle {
        let (rook_from, rook_to) = match (us, mv.to) {
            (Color::White, 6) => (7u8, 5u8),
            (Color::White, 2) => (0u8, 3u8),
            (Color::Black, 62) => (63u8, 61u8),
            (Color::Black, 58) => (56u8, 59u8),
            _ => unreachable!("bad castle destination"),
        };
        let rook = old.squares[rook_from as usize].expect("castle without a rook");
        delta.remove(rook, rook_from);
        hash ^= z.piece(rook.color, rook.kind, rook_from);
        remove_piece(next, rook_from, rook);
        delta.add(rook, rook_to);
        hash ^= z.piece(rook.color, rook.kind, rook_to);
        add_piece(next, rook_to, rook);
    }

    // Castling rights disappear when a king or a home rook moves, or when
    // a home rook is captured.
    if moving_piece.kind == PieceKind::King {
        next.castling.clear_for_king(us);
    }
    if moving_piece.kind == PieceKind::Rook {
        next.castling.clear_for_rook_square(mv.from);
    }
    if let (Some(sq), Some(piece)) = (captured_sq, captured_piece) {
        if piece.kind == PieceKind::Rook {
            next.castling.clear_for_rook_square(sq);
        }
    }

    next.en_passant = match mv.kind {
        MoveKind::DoublePawnPush => Some((mv.from + mv.to) / 2),
        _ => None,
    };

    if moving_piece.kind == PieceKind::Pawn || captured_piece.is_some() {
        next.halfmove_clock = 0;
    } else {
        next.halfmove_clock = old.halfmove_clock + 1;
    }
    if old.side_to_move == Color::Black {
        next.fullmove_number = old.fullmove_number + 1;
    }
    next.side_to_move = old.side_to_move.opposite();

    hash ^= z.side_to_move();
    hash ^= castling_hash_for(next.castling);
    if let Some(ep) = next.en_passant {
        hash ^= z.en_passant_file(file_of(ep));
    }
    next.hash = hash;
    delta
}

/// A board with both the position and its NNUE accumulators.
#[derive(Clone)]
pub struct Board {
    pub core: BoardCore,
    /// `acc[0]` is the White perspective, `acc[1]` the Black perspective.
    pub acc: [[i16; nnue::H]; 2],
}

impl Deref for Board {
    type Target = BoardCore;

    fn deref(&self) -> &BoardCore {
        &self.core
    }
}

impl Board {
    pub fn startpos() -> Board {
        let core = BoardCore::startpos();
        let mut acc = [[0i16; nnue::H]; 2];
        for persp in [Color::White, Color::Black] {
            let ksq = core.king_square(persp).unwrap_or(0);
            acc[persp.index()] = nnue::refresh_perspective(&core.bb, ksq, persp);
        }
        Board { core, acc }
    }

    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let core = BoardCore::from_fen(fen)?;
        let mut acc = [[0i16; nnue::H]; 2];
        for persp in [Color::White, Color::Black] {
            let ksq = core.king_square(persp).unwrap_or(0);
            acc[persp.index()] = nnue::refresh_perspective(&core.bb, ksq, persp);
        }
        Ok(Board { core, acc })
    }

    /// Play a pseudo-legal move and update the board and NNUE accumulators.
    pub fn make_move(&self, mv: Move) -> Board {
        let old = self.core;
        let mut next_core = old;
        let delta = apply_move(&old, &mut next_core, mv);
        let mut next = Board {
            core: next_core,
            acc: self.acc,
        };

        for persp in [Color::White, Color::Black] {
            let old_ksq = old.king_square(persp).unwrap_or(0);
            let new_ksq = next_core.king_square(persp).unwrap_or(0);
            let old_ctx = nnue::king_ctx(persp, old_ksq);
            let new_ctx = nnue::king_ctx(persp, new_ksq);
            if old_ctx != new_ctx {
                // King bucket or mirror changed: every feature of this
                // perspective may have a new row number, so rebuild it.
                next.acc[persp.index()] =
                    nnue::refresh_perspective(&next_core.bb, new_ksq, persp);
            } else {
                let acc = &mut next.acc[persp.index()];
                for &(piece, sq) in &delta.removed[..delta.n_removed] {
                    nnue::apply_piece(acc, persp, piece.color, piece.kind, sq, old_ctx, false);
                }
                for &(piece, sq) in &delta.added[..delta.n_added] {
                    nnue::apply_piece(acc, persp, piece.color, piece.kind, sq, old_ctx, true);
                }
            }
        }
        next
    }

    pub fn make_null_move(&self) -> Board {
        Board {
            core: self.core.make_null_move(),
            acc: self.acc,
        }
    }

    /// Static evaluation from the side-to-move's point of view, in cp.
    pub fn evaluate(&self) -> i32 {
        crate::eval::evaluate(self)
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.core, f)
    }
}

/// FEN string helpers used in tests.
#[allow(dead_code)]
#[cfg(test)]
pub fn fen_after_moves(moves: &[&str]) -> Board {
    let mut board = Board::startpos();
    for text in moves {
        let mv = board
            .parse_uci_move(text)
            .unwrap_or_else(|| panic!("illegal test move {text}"));
        board = board.make_move(mv);
    }
    board
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn start_position_has_20_moves() {
        assert_eq!(Board::startpos().legal_moves().len(), 20);
    }

    #[test]
    fn perft_startpos() {
        let b = BoardCore::startpos();
        assert_eq!(b.perft(1), 20);
        assert_eq!(b.perft(2), 400);
        assert_eq!(b.perft(3), 8_902);
        assert_eq!(b.perft(4), 197_281);
    }

    #[test]
    fn perft_kiwipete() {
        let b = BoardCore::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        assert_eq!(b.perft(1), 48);
        assert_eq!(b.perft(2), 2_039);
        assert_eq!(b.perft(3), 97_862);
    }

    #[test]
    fn perft_position_3() {
        let b = BoardCore::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1").unwrap();
        assert_eq!(b.perft(1), 14);
        assert_eq!(b.perft(2), 191);
        assert_eq!(b.perft(3), 2_812);
        assert_eq!(b.perft(4), 43_238);
        assert_eq!(b.perft(5), 674_624);
    }

    #[test]
    fn perft_position_4() {
        let b = BoardCore::from_fen(
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        )
        .unwrap();
        assert_eq!(b.perft(1), 6);
        assert_eq!(b.perft(2), 264);
        assert_eq!(b.perft(3), 9_467);
        assert_eq!(b.perft(4), 422_333);
    }

    #[test]
    fn perft_position_5() {
        let b = BoardCore::from_fen(
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        )
        .unwrap();
        assert_eq!(b.perft(1), 44);
        assert_eq!(b.perft(2), 1_486);
        assert_eq!(b.perft(3), 62_379);
    }

    #[test]
    fn hash_matches_recompute_after_moves() {
        let mut board = BoardCore::startpos();
        for text in ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"] {
            let mv = board.parse_uci_move(text).unwrap();
            board = board.make_move(mv);
            assert_eq!(board.hash, compute_hash(&board), "after {text}");
        }
    }

    #[test]
    fn castling_moves_both_pieces() {
        let board = Board::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let mv = board.parse_uci_move("e1g1").unwrap();
        let next = board.make_move(mv);
        assert_eq!(next.squares[6], Some(Piece::new(Color::White, PieceKind::King)));
        assert_eq!(next.squares[5], Some(Piece::new(Color::White, PieceKind::Rook)));
        assert_eq!(next.squares[4], None);
        assert_eq!(next.squares[7], None);
        assert_eq!(next.castling.hash_bits(), 0b1100);
    }

    #[test]
    fn en_passant_removes_pawn_behind_target() {
        let board = Board::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        let mv = board.parse_uci_move("e5d6").unwrap();
        let next = board.make_move(mv);
        assert_eq!(next.squares[43], Some(Piece::new(Color::White, PieceKind::Pawn)));
        assert_eq!(next.squares[35], None);
    }

    #[test]
    fn insufficient_material_cases() {
        let kk = BoardCore::from_fen("8/8/4k3/8/8/4K3/8/8 w - - 0 1").unwrap();
        let kn = BoardCore::from_fen("8/8/4k3/8/8/4K3/8/7N w - - 0 1").unwrap();
        let kr = BoardCore::from_fen("8/8/4k3/8/8/4K3/8/7R w - - 0 1").unwrap();
        assert!(kk.insufficient_material());
        assert!(kn.insufficient_material());
        assert!(!kr.insufficient_material());
    }

    #[test]
    fn incremental_nnue_matches_refresh_after_moves() {
        let mut board = Board::startpos();
        for text in ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6",
                     "e1g1", "f8e7", "f1e1", "b7b5", "a4b3", "d7d6", "c2c3", "e8g8"] {
            let mv = board.parse_uci_move(text).unwrap();
            board = board.make_move(mv);
            for persp in [Color::White, Color::Black] {
                let ksq = board.king_square(persp).unwrap();
                let fresh = nnue::refresh_perspective(&board.bb, ksq, persp);
                assert_eq!(board.acc[persp.index()], fresh, "after {text} ({persp:?})");
            }
        }
    }

    #[test]
    fn incremental_nnue_matches_refresh_over_random_games() {
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_random = || {
            seed ^= seed << 7;
            seed ^= seed >> 9;
            seed ^= seed << 8;
            seed
        };
        for _ in 0..24 {
            let mut board = Board::startpos();
            for ply in 0..160 {
                let moves = board.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let chosen = (next_random() as usize) % moves.len();
                let mv = moves.as_slice()[chosen];
                board = board.make_move(mv);
                for persp in [Color::White, Color::Black] {
                    let ksq = board.king_square(persp).unwrap();
                    let fresh = nnue::refresh_perspective(&board.bb, ksq, persp);
                    assert_eq!(
                        board.acc[persp.index()],
                        fresh,
                        "game move {ply} ({mv:?}, {persp:?})"
                    );
                }
            }
        }
    }
}
