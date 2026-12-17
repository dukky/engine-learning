//! The public face of the chess core: an immutable position with legal move
//! generation, make-move (returns a new position), and the evaluation.
//! Search code works on `Position` values and never sees the internals.

use std::sync::{Arc, OnceLock};

use crate::nnue::Network;
use crate::{eval, Board, Color, Move, PieceType};

fn default_net() -> Arc<Network> {
    static NET: OnceLock<Arc<Network>> = OnceLock::new();
    NET.get_or_init(|| Arc::new(Network::from_bytes(crate::EMBEDDED_NET).expect("embedded net")))
        .clone()
}

/// An immutable chess position with the embedded NNUE attached.
#[derive(Clone)]
pub struct Position {
    board: Board,
}

impl Position {
    pub fn startpos() -> Self {
        let mut b = Board::new();
        b.set_startpos();
        Self::with_net(b)
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        if fen.split_whitespace().count() < 4 {
            return Err(format!("bad FEN: {fen}"));
        }
        let mut b = Board::new();
        b.set_fen(fen);
        Ok(Self::with_net(b))
    }

    fn with_net(mut board: Board) -> Self {
        board.attach_nnue(Some(default_net()));
        Position { board }
    }

    /// All legal moves in the position.
    pub fn legal_moves(&self) -> Vec<Move> {
        let mut b = self.board.clone();
        let mut buf = Vec::with_capacity(64);
        b.generate_legal_moves(false, &mut buf);
        buf
    }

    /// Legal moves, generated in place (no board copy). Make/unmake restores
    /// the board, so `self` is unchanged afterwards.
    pub fn legal_moves_mut(&mut self) -> Vec<Move> {
        let mut buf = Vec::with_capacity(64);
        self.board.generate_legal_moves(false, &mut buf);
        buf
    }

    /// The position after `mv` (which must be legal here).
    pub fn play(&self, mv: Move) -> Position {
        let mut b = self.board.clone();
        let _undo = b.make_move(mv);
        Position { board: b }
    }

    pub fn side_to_move(&self) -> Color {
        self.board.side_to_move
    }

    pub fn halfmove_clock(&self) -> u32 {
        self.board.halfmove_clock
    }

    pub fn is_in_check(&self) -> bool {
        self.board.is_in_check(self.board.side_to_move)
    }

    /// True when neither side can mate: K vs K, K+minor vs K, or K+B vs K+B
    /// with the bishops on the same colour (FIDE rule 5.2.2, the simple cases).
    pub fn insufficient_material(&self) -> bool {
        let mut minors = [0u32; 2];
        let mut bishops_light = [0u32; 2];
        let mut bishops_dark = [0u32; 2];
        for (sq, cell) in self.board.squares.iter().enumerate() {
            let Some(p) = cell else { continue };
            match p.kind {
                PieceType::King => {}
                PieceType::Knight => minors[p.color as usize] += 1,
                PieceType::Bishop => {
                    minors[p.color as usize] += 1;
                    let light = (sq / 8 + sq % 8) % 2 == 1;
                    if light {
                        bishops_light[p.color as usize] += 1;
                    } else {
                        bishops_dark[p.color as usize] += 1;
                    }
                }
                _ => return false, // a pawn, rook or queen can always mate
            }
        }
        match (minors[0], minors[1]) {
            (0, 0) => true,
            (1, 0) | (0, 1) => true,
            (1, 1) => {
                // Each side has one minor. Dead only if both are bishops on
                // the same colour (K+B vs K+B, same-coloured bishops).
                let light = bishops_light[0] + bishops_light[1];
                let dark = bishops_dark[0] + bishops_dark[1];
                light + dark == 2 && (light == 2 || dark == 2)
            }
            _ => false,
        }
    }

    /// Pieces on the board as (square 0..64, colour, kind), a1 = 0.
    pub fn pieces(&self) -> impl Iterator<Item = (u8, Color, PieceType)> + '_ {
        self.board
            .squares
            .iter()
            .enumerate()
            .filter_map(|(sq, cell)| cell.map(|p| (sq as u8, p.color, p.kind)))
    }

    /// UCI text of a move (e.g. "e2e4", "a7a8q").
    pub fn uci(mv: Move) -> String {
        crate::movegen::move_to_uci(mv)
    }

    /// Parse a UCI move in this position (`None` if it is not legal here).
    pub fn parse_uci(&self, text: &str) -> Option<Move> {
        let mut b = self.board.clone();
        crate::movegen::parse_uci_move(&mut b, text)
    }

    /// Static evaluation in centipawns from the side to move (NNUE when attached).
    /// `eval::evaluate` is White-relative, so flip it here.
    pub fn evaluate(&self) -> i32 {
        eval::eval_for_side(&self.board)
    }
}

/// Undo record for [`Position::make`]. Opaque; pass it back to `unmake`.
pub struct Undo(crate::Undo);

impl Position {
    /// Position without NNUE attached (handcrafted evaluation; no net needed).
    /// Use for move-generation work where evaluation is not called.
    pub fn from_fen_plain(fen: &str) -> Result<Self, String> {
        if fen.split_whitespace().count() < 4 {
            return Err(format!("bad FEN: {fen}"));
        }
        let mut b = Board::new();
        b.set_fen(fen);
        Ok(Position { board: b })
    }

    /// Zobrist hash of the position (side, placement, castling, en passant).
    pub fn hash(&self) -> u64 {
        self.board.key
    }

    /// Legal moves into `buf` (cleared first). No board copy.
    pub fn legal_moves_into(&mut self, buf: &mut Vec<Move>) {
        buf.clear();
        self.board.generate_legal_moves(false, buf);
    }

    /// Make `mv` in place. Returns the undo record for `unmake`.
    #[inline]
    pub fn make(&mut self, mv: Move) -> Undo {
        Undo(self.board.make_move(mv))
    }

    /// Undo a `make` of the same move, restoring the position exactly.
    #[inline]
    pub fn unmake(&mut self, mv: Move, undo: Undo) {
        self.board.undo_move(mv, undo.0);
    }

    /// Perft on the raw make/unmake path (bulk counting at the last ply).
    pub fn perft(&mut self, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let mut moves = Vec::with_capacity(64);
        self.legal_moves_into(&mut moves);
        if depth == 1 {
            return moves.len() as u64;
        }
        let mut nodes = 0;
        for mv in moves {
            let u = self.make(mv);
            nodes += self.perft(depth - 1);
            self.unmake(mv, u);
        }
        nodes
    }
}

/// Index of a piece kind, 0 = pawn .. 5 = king.
pub fn kind_index(kind: PieceType) -> usize {
    match kind {
        PieceType::Pawn => 0,
        PieceType::Knight => 1,
        PieceType::Bishop => 2,
        PieceType::Rook => 3,
        PieceType::Queen => 4,
        PieceType::King => 5,
    }
}

/// 0 for White, 1 for Black.
pub fn color_index(color: Color) -> usize {
    match color {
        Color::White => 0,
        Color::Black => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn perft(pos: &Position, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        pos.legal_moves().iter().map(|&m| perft(&pos.play(m), depth - 1)).sum()
    }

    #[test]
    fn facade_perft_matches_known_counts() {
        let start = Position::startpos();
        assert_eq!(perft(&start, 3), 8902);
        let kiwipete = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        assert_eq!(perft(&kiwipete, 2), 2039);
    }

    #[test]
    fn raw_perft_matches_facade() {
        let mut p = Position::startpos();
        assert_eq!(p.perft(3), 8902);
        let mut k = Position::from_fen_plain("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
        assert_eq!(k.perft(2), 2039);
    }

    #[test]
    fn insufficient_material_cases() {
        let draw = |f: &str| Position::from_fen(f).unwrap().insufficient_material();
        assert!(draw("8/8/8/4k3/8/8/8/4K3 w - - 0 1")); // K v K
        assert!(draw("8/8/8/4k3/8/8/8/3NK3 w - - 0 1")); // K+N v K
        assert!(draw("8/8/8/4k3/8/8/8/3BK3 w - - 0 1")); // K+B v K
        assert!(draw("5b2/8/8/4k3/8/8/8/2B1K3 w - - 0 1")); // same-colour bishops (both dark)
        assert!(!draw("5b2/8/8/4k3/8/8/2B5/4K3 w - - 0 1")); // opposite-colour bishops can mate
        assert!(!draw("8/8/8/4k3/8/8/4P3/4K3 w - - 0 1")); // a pawn can mate
    }
}

#[cfg(test)]
mod size_probe {
    #[test]
    #[ignore]
    fn print_sizes() {
        println!("Board {} bytes, NnueState {} bytes, Position {} bytes",
            std::mem::size_of::<crate::Board>(),
            std::mem::size_of::<crate::nnue::NnueState>(),
            std::mem::size_of::<super::Position>());
    }
}

#[cfg(test)]
mod clone_probe {
    use std::time::Instant;
    #[test]
    #[ignore]
    fn clone_cost_with_and_without_nnue() {
        let p = super::Position::startpos();
        let mut plain = crate::Board::new();
        plain.set_startpos();
        let n = 100_000;
        let t = Instant::now();
        let mut s = 0usize;
        for _ in 0..n {
            s += p.clone().halfmove_clock() as usize;
        }
        println!("nnue clone {:.0} ns ({s})", t.elapsed().as_nanos() as f64 / n as f64);
        let t = Instant::now();
        for _ in 0..n {
            s += plain.clone().halfmove_clock as usize;
        }
        println!("plain clone {:.0} ns ({s})", t.elapsed().as_nanos() as f64 / n as f64);
    }
}

impl Position {
    /// FEN of the position (placement, side, castling, en passant, clocks).
    pub fn to_fen(&self) -> String {
        let b = &self.board;
        let mut out = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match b.squares[rank * 8 + file] {
                    None => empty += 1,
                    Some(p) => {
                        if empty > 0 {
                            out.push_str(&empty.to_string());
                            empty = 0;
                        }
                        let c = match p.kind {
                            PieceType::Pawn => 'p',
                            PieceType::Knight => 'n',
                            PieceType::Bishop => 'b',
                            PieceType::Rook => 'r',
                            PieceType::Queen => 'q',
                            PieceType::King => 'k',
                        };
                        out.push(if p.color == Color::White { c.to_ascii_uppercase() } else { c });
                    }
                }
            }
            if empty > 0 {
                out.push_str(&empty.to_string());
            }
            if rank > 0 {
                out.push('/');
            }
        }
        out.push(' ');
        out.push(if b.side_to_move == Color::White { 'w' } else { 'b' });
        out.push(' ');
        let mut castle = String::new();
        for (bit, ch) in [(1u8, 'K'), (2, 'Q'), (4, 'k'), (8, 'q')] {
            if b.castling & bit != 0 {
                castle.push(ch);
            }
        }
        out.push_str(if castle.is_empty() { "-" } else { &castle });
        out.push(' ');
        match b.en_passant {
            Some(sq) => out.push_str(&format!("{}{}", (b'a' + sq % 8) as char, sq / 8 + 1)),
            None => out.push('-'),
        }
        out.push_str(&format!(" {} {}", b.halfmove_clock, b.fullmove_number));
        out
    }
}

#[cfg(test)]
mod hash_tests {
    use super::*;

    /// The incremental key must equal a from-scratch hash at every node.
    fn walk(p: &mut Position, depth: u32) -> u64 {
        let fresh = Position::from_fen_plain(&p.to_fen()).unwrap();
        assert_eq!(p.hash(), fresh.hash(), "hash drift at {}", p.to_fen());
        if depth == 0 {
            return 1;
        }
        let mut moves = Vec::new();
        p.legal_moves_into(&mut moves);
        let mut n = 0;
        for mv in moves {
            let u = p.make(mv);
            n += walk(p, depth - 1);
            p.unmake(mv, u);
        }
        n
    }

    #[test]
    fn incremental_hash_matches_recomputed() {
        let mut k = Position::from_fen_plain("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
        let before = k.hash();
        assert_eq!(walk(&mut k, 2), 2039);
        assert_eq!(k.hash(), before, "unmake must restore the key");
        let mut s = Position::startpos();
        assert_eq!(walk(&mut s, 3), 8902);
    }
}
