//! The chess board: position state, rules, move making, attacks and perft.
//!
//! The engine uses **copy-make** instead of make/unmake. `make_move` takes
//! `&self` and returns a fresh `Board` for the next position. That copies a
//! small struct (about 100 bytes) but is much harder to get wrong than
//! manually undoing every field, which matters a lot in a learning engine.

use std::fmt;

use crate::eval;
use crate::movegen;
use crate::types::{
    file_of, parse_square, rank_of, CastlingRights, Color, Move, MoveKind, MoveList, Piece,
    PieceKind,
};
use crate::zobrist::{castling_hash_for, compute_hash, Zobrist};

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Clone)]
pub struct Board {
    /// 64 squares, a1 = index 0, h8 = index 63.
    pub squares: [Option<Piece>; 64],
    pub side_to_move: Color,
    pub castling: CastlingRights,
    /// The square a pawn just passed over when moving two squares, if any.
    pub en_passant: Option<u8>,
    /// Plies since the last pawn move or capture. At 100 the game is drawn
    /// by the fifty-move rule.
    pub halfmove_clock: u32,
    pub fullmove_number: u32,
    /// Zobrist hash of the position, updated incrementally in `make_move`.
    pub hash: u64,
}

impl Board {
    pub fn startpos() -> Board {
        Board::from_fen(START_FEN).expect("start position FEN is valid")
    }

    /// Parse a FEN string (Forsyth-Edwards Notation).
    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err("FEN needs at least 4 fields".to_string());
        }

        let mut squares = [None; 64];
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
                    squares[(rank * 8 + file) as usize] = Some(Piece::new(color, kind));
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

        let mut board = Board {
            squares,
            side_to_move,
            castling,
            en_passant,
            halfmove_clock,
            fullmove_number,
            hash: 0,
        };

        for color in [Color::White, Color::Black] {
            if board.king_square(color).is_none() {
                return Err("FEN has no king for one side".to_string());
            }
        }

        board.hash = compute_hash(&board);
        Ok(board)
    }

    pub fn king_square(&self, color: Color) -> Option<u8> {
        for sq in 0..64u8 {
            if let Some(piece) = self.squares[sq as usize] {
                if piece.color == color && piece.kind == PieceKind::King {
                    return Some(sq);
                }
            }
        }
        None
    }

    /// Is `sq` attacked by any piece of colour `by`?
    ///
    /// We look "backwards" from the square: pawns that could capture onto it,
    /// knights a knight's move away, the enemy king nearby, and then outward
    /// along every rook and bishop line until the first blocker.
    pub fn is_square_attacked(&self, sq: u8, by: Color) -> bool {
        let f = file_of(sq) as i32;
        let r = rank_of(sq) as i32;

        let piece_at = |file: i32, rank: i32| -> Option<Piece> {
            if (0..8).contains(&file) && (0..8).contains(&rank) {
                self.squares[(rank * 8 + file) as usize]
            } else {
                None
            }
        };

        // Pawns. White pawns attack towards higher ranks, black towards lower.
        let pawn_rank = if by == Color::White { r - 1 } else { r + 1 };
        for df in [-1, 1] {
            if let Some(p) = piece_at(f + df, pawn_rank) {
                if p.color == by && p.kind == PieceKind::Pawn {
                    return true;
                }
            }
        }

        // Knights.
        const KNIGHT_STEPS: [(i32, i32); 8] = [
            (1, 2),
            (2, 1),
            (2, -1),
            (1, -2),
            (-1, -2),
            (-2, -1),
            (-2, 1),
            (-1, 2),
        ];
        for (df, dr) in KNIGHT_STEPS {
            if let Some(p) = piece_at(f + df, r + dr) {
                if p.color == by && p.kind == PieceKind::Knight {
                    return true;
                }
            }
        }

        // Enemy king.
        for df in -1..=1 {
            for dr in -1..=1 {
                if df == 0 && dr == 0 {
                    continue;
                }
                if let Some(p) = piece_at(f + df, r + dr) {
                    if p.color == by && p.kind == PieceKind::King {
                        return true;
                    }
                }
            }
        }

        // Rook and queen lines.
        const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
        for (df, dr) in ROOK_DIRS {
            let mut file = f + df;
            let mut rank = r + dr;
            while (0..8).contains(&file) && (0..8).contains(&rank) {
                if let Some(p) = self.squares[(rank * 8 + file) as usize] {
                    if p.color == by && (p.kind == PieceKind::Rook || p.kind == PieceKind::Queen) {
                        return true;
                    }
                    break;
                }
                file += df;
                rank += dr;
            }
        }

        // Bishop and queen lines.
        const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
        for (df, dr) in BISHOP_DIRS {
            let mut file = f + df;
            let mut rank = r + dr;
            while (0..8).contains(&file) && (0..8).contains(&rank) {
                if let Some(p) = self.squares[(rank * 8 + file) as usize] {
                    if p.color == by && (p.kind == PieceKind::Bishop || p.kind == PieceKind::Queen)
                    {
                        return true;
                    }
                    break;
                }
                file += df;
                rank += dr;
            }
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
    ///
    /// Move generation first produces pseudo-legal moves (they follow how
    /// pieces move, but may leave the own king in check). Each one is then
    /// played on a copy and rejected if our king is attacked afterwards.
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

    /// Play a pseudo-legal move and return the resulting board.
    ///
    /// This does not check whether the move leaves our own king in check;
    /// `legal_moves` and UCI move matching already ensure we only play legal
    /// moves.
    pub fn make_move(&self, mv: Move) -> Board {
        let z = Zobrist::get();
        let mut next = self.clone();

        let moving_piece = self.squares[mv.from as usize].expect("move from an empty square");

        let mut hash = self.hash;
        // Remove the old en passant and castling contributions.
        if let Some(ep) = self.en_passant {
            hash ^= z.en_passant_file(file_of(ep));
        }
        hash ^= castling_hash_for(self.castling);

        // Remove the moving piece from its starting square.
        hash ^= z.piece(moving_piece.color, moving_piece.kind, mv.from);
        next.squares[mv.from as usize] = None;

        // Work out what is captured. En passant captures a pawn on a
        // different square from the destination.
        let captured_square = match mv.kind {
            MoveKind::EnPassant => {
                if moving_piece.color == Color::White {
                    Some(mv.to - 8)
                } else {
                    Some(mv.to + 8)
                }
            }
            _ => {
                if self.squares[mv.to as usize].is_some() {
                    Some(mv.to)
                } else {
                    None
                }
            }
        };
        let captured_piece = captured_square.and_then(|sq| self.squares[sq as usize]);
        if let (Some(sq), Some(piece)) = (captured_square, captured_piece) {
            hash ^= z.piece(piece.color, piece.kind, sq);
            next.squares[sq as usize] = None;
        }

        // Place the moving piece (possibly promoted) on its destination.
        let placed_kind = mv.promotion().unwrap_or(moving_piece.kind);
        let placed_piece = Piece::new(moving_piece.color, placed_kind);
        next.squares[mv.to as usize] = Some(placed_piece);
        hash ^= z.piece(placed_piece.color, placed_piece.kind, mv.to);

        // Castling also moves the rook.
        if mv.kind == MoveKind::Castle {
            let (rook_from, rook_to) = match (moving_piece.color, mv.to) {
                (Color::White, 6) => (7u8, 5u8),
                (Color::White, 2) => (0u8, 3u8),
                (Color::Black, 62) => (63u8, 61u8),
                (Color::Black, 58) => (56u8, 59u8),
                _ => unreachable!("bad castle destination"),
            };
            let rook = self.squares[rook_from as usize].expect("castle without a rook");
            hash ^= z.piece(rook.color, rook.kind, rook_from);
            next.squares[rook_from as usize] = None;
            next.squares[rook_to as usize] = Some(rook);
            hash ^= z.piece(rook.color, rook.kind, rook_to);
        }

        // Update castling rights.
        if moving_piece.kind == PieceKind::King {
            next.castling.clear_for_king(moving_piece.color);
        }
        if moving_piece.kind == PieceKind::Rook {
            next.castling.clear_for_rook_square(mv.from);
        }
        if let (Some(sq), Some(piece)) = (captured_square, captured_piece) {
            if piece.kind == PieceKind::Rook {
                next.castling.clear_for_rook_square(sq);
            }
        }

        // Update en passant target.
        next.en_passant = match mv.kind {
            MoveKind::DoublePawnPush => Some((mv.from + mv.to) / 2),
            _ => None,
        };

        // Halfmove clock and fullmove number.
        if moving_piece.kind == PieceKind::Pawn || captured_piece.is_some() {
            next.halfmove_clock = 0;
        } else {
            next.halfmove_clock = self.halfmove_clock + 1;
        }
        if self.side_to_move == Color::Black {
            next.fullmove_number = self.fullmove_number + 1;
        }
        next.side_to_move = self.side_to_move.opposite();

        // Add the new side-to-move, castling and en passant contributions.
        // XORing the side key once flips it from old side to new side.
        hash ^= z.side_to_move();
        hash ^= castling_hash_for(next.castling);
        if let Some(ep) = next.en_passant {
            hash ^= z.en_passant_file(file_of(ep));
        }
        next.hash = hash;

        next
    }

    /// Make a "null move": pass the turn without moving a piece.
    ///
    /// Used by null-move pruning in the search. It is not a legal chess move
    /// and must only be used when the side to move is not in check.
    pub fn make_null_move(&self) -> Board {
        let z = Zobrist::get();
        let mut next = self.clone();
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

    /// Count nodes in the move tree of a given depth. Used to test move
    /// generation correctness: perft counts are standard known values.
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
        // King vs king, or king and one minor piece vs king.
        if bishops + knights <= 1 {
            return true;
        }
        // Only bishops, all on squares of one colour.
        knights == 0 && (light_bishops == 0 || dark_bishops == 0)
    }

    /// Static evaluation from the side-to-move's point of view, in centipawns.
    pub fn evaluate(&self) -> i32 {
        eval::evaluate(self)
    }

    /// Parse a UCI move string and match it to a legal move.
    pub fn parse_uci_move(&self, text: &str) -> Option<Move> {
        self.legal_moves().iter().find(|mv| mv.to_uci() == text)
    }

    /// Export the position as a FEN string (the inverse of `from_fen`).
    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match self.squares[rank * 8 + file] {
                    None => empty += 1,
                    Some(piece) => {
                        if empty > 0 {
                            s.push_str(&empty.to_string());
                            empty = 0;
                        }
                        let c = piece.kind.to_char();
                        s.push(if piece.color == Color::White {
                            c.to_ascii_uppercase()
                        } else {
                            c
                        });
                    }
                }
            }
            if empty > 0 {
                s.push_str(&empty.to_string());
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s.push_str(if self.side_to_move == Color::White {
            " w "
        } else {
            " b "
        });
        let mut castling = String::new();
        if self.castling.white_kingside {
            castling.push('K');
        }
        if self.castling.white_queenside {
            castling.push('Q');
        }
        if self.castling.black_kingside {
            castling.push('k');
        }
        if self.castling.black_queenside {
            castling.push('q');
        }
        s.push_str(if castling.is_empty() { "-" } else { &castling });
        s.push(' ');
        s.push_str(
            &self
                .en_passant
                .map(crate::types::square_name)
                .unwrap_or_else(|| "-".to_string()),
        );
        s.push_str(&format!(" {} {}", self.halfmove_clock, self.fullmove_number));
        s
    }
}

impl fmt::Display for Board {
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

/// FEN string helpers used in tests.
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
    fn startpos_move_count() {
        assert_eq!(Board::startpos().legal_moves().len(), 20);
    }

    #[test]
    fn to_fen_roundtrip() {
        assert_eq!(Board::startpos().to_fen(), START_FEN);
        let board = fen_after_moves(&["e2e4", "d7d5", "e4e5", "f7f6"]);
        let fen = board.to_fen();
        let reparsed = Board::from_fen(&fen).unwrap();
        assert_eq!(reparsed.to_fen(), fen);
        assert_eq!(reparsed.hash, board.hash);
    }

    #[test]
    fn perft_startpos() {
        let b = Board::startpos();
        assert_eq!(b.perft(1), 20);
        assert_eq!(b.perft(2), 400);
        assert_eq!(b.perft(3), 8_902);
        assert_eq!(b.perft(4), 197_281);
    }

    #[test]
    fn perft_kiwipete() {
        let b =
            Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
                .unwrap();
        assert_eq!(b.perft(1), 48);
        assert_eq!(b.perft(2), 2_039);
        assert_eq!(b.perft(3), 97_862);
    }

    #[test]
    fn perft_position_3() {
        let b = Board::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1").unwrap();
        assert_eq!(b.perft(1), 14);
        assert_eq!(b.perft(2), 191);
        assert_eq!(b.perft(3), 2_812);
        assert_eq!(b.perft(4), 43_238);
    }

    #[test]
    fn perft_position_4() {
        let b = Board::from_fen("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1")
            .unwrap();
        assert_eq!(b.perft(1), 6);
        assert_eq!(b.perft(2), 264);
        assert_eq!(b.perft(3), 9_467);
    }

    #[test]
    fn perft_position_5() {
        let b =
            Board::from_fen("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8").unwrap();
        assert_eq!(b.perft(1), 44);
        assert_eq!(b.perft(2), 1_486);
        assert_eq!(b.perft(3), 62_379);
    }

    #[test]
    fn incremental_hash_matches_full_recompute() {
        fn walk(board: &Board, depth: u32) {
            assert_eq!(
                board.hash,
                compute_hash(board),
                "hash mismatch in FEN-like position after move"
            );
            if depth == 0 {
                return;
            }
            for mv in board.legal_moves().iter() {
                let next = board.make_move(mv);
                walk(&next, depth - 1);
            }
        }
        walk(&Board::startpos(), 2);
        let kiwipete =
            Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
                .unwrap();
        walk(&kiwipete, 2);
    }

    #[test]
    fn null_move_hash_matches_recompute() {
        let board = fen_after_moves(&["e2e4", "e7e5", "g1f3"]);
        let null_board = board.make_null_move();
        assert_eq!(null_board.hash, compute_hash(&null_board));
        assert_eq!(null_board.side_to_move, Color::White);
        assert_eq!(null_board.en_passant, None);
    }

    #[test]
    fn insufficient_material_examples() {
        let kk = Board::from_fen("8/8/4k3/8/8/4K3/8/8 w - - 0 1").unwrap();
        assert!(kk.insufficient_material());
        let kn = Board::from_fen("8/8/4k3/8/8/4K3/8/7N w - - 0 1").unwrap();
        assert!(kn.insufficient_material());
        let kr = Board::from_fen("8/8/4k3/8/8/4K3/8/7R w - - 0 1").unwrap();
        assert!(!kr.insufficient_material());
    }
}
