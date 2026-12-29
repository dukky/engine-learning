//! A chess position with the NNUE evaluation attached.
//!
//! Wraps the core `chesscore::Position`. Every move goes through `make` here so
//! the network's accumulator stays in step with the board.

use std::sync::{Arc, OnceLock};

use chesscore::{Color, Move, PieceType};

use crate::nnue::{Network, NnueState};
use crate::NNUE_EVAL_DIV;

fn default_net() -> Arc<Network> {
    static NET: OnceLock<Arc<Network>> = OnceLock::new();
    NET.get_or_init(|| Arc::new(Network::embedded()))
        .clone()
}

/// An immutable position with NNUE evaluation (or without it, for move-only work).
#[derive(Clone)]
pub struct Position {
    pos: chesscore::Position,
    nnue: Option<Box<NnueState>>,
}

impl Position {
    /// Start position with the embedded net.
    pub fn startpos() -> Self {
        let pos = chesscore::Position::startpos();
        Self::with_net(pos)
    }

    /// Position from FEN with the embedded net.
    pub fn from_fen(fen: &str) -> Result<Self, String> {
        Ok(Self::with_net(chesscore::Position::from_fen(fen)?))
    }

    /// Position from FEN with no net attached (move generation only; `evaluate` panics).
    pub fn from_fen_plain(fen: &str) -> Result<Self, String> {
        Ok(Position { pos: chesscore::Position::from_fen(fen)?, nnue: None })
    }

    /// A position with the embedded net attached, built from a core position
    /// (fresh accumulator: one full refresh, no history stack).
    pub fn from_core(pos: chesscore::Position) -> Self {
        Self::with_net(pos)
    }

    /// `from_fen_plain` for a core position: no net, no allocation.
    pub fn from_core_plain(pos: chesscore::Position) -> Self {
        Position { pos, nnue: None }
    }

    /// Whether a net is attached (positions from `from_fen_plain` have none).
    pub fn has_net(&self) -> bool {
        self.nnue.is_some()
    }

    /// Become `core` and evaluate it, reusing this position's net state and
    /// caches (no allocation): for evaluating many unrelated positions, e.g.
    /// MCTS leaves. The same value as `from_core(core).evaluate()`.
    pub fn evaluate_as(&mut self, core: &chesscore::Position) -> i32 {
        self.pos.clone_from(core);
        let b = self.pos.board();
        match self.nnue.as_mut() {
            Some(st) => st.evaluate_board(b) / NNUE_EVAL_DIV,
            None => {
                *self = Self::with_net(core.clone());
                self.evaluate()
            }
        }
    }

    /// `evaluate_as` of this position follows soon: load what it needs. A hint.
    pub fn ahead(&self, core: &chesscore::Position) {
        if let Some(st) = self.nnue.as_ref() {
            st.ahead(core.board());
        }
    }

    fn with_net(pos: chesscore::Position) -> Self {
        let nnue = NnueState::new(default_net(), pos.board());
        Position { pos, nnue: Some(Box::new(nnue)) }
    }

    /// Test helper: a position with a specific net attached.
    #[cfg(test)]
    pub(crate) fn with_custom_net(fen: &str, net: Arc<Network>) -> Self {
        let pos = chesscore::Position::from_fen(fen).unwrap();
        let nnue = NnueState::new(net, pos.board());
        Position { pos, nnue: Some(Box::new(nnue)) }
    }

    /// Test helper: the incremental accumulator state.
    #[cfg(test)]
    pub(crate) fn nnue_state(&self) -> &NnueState {
        self.nnue.as_deref().expect("net attached")
    }

    /// The core position (for move generation and the board).
    pub fn core(&self) -> &chesscore::Position {
        &self.pos
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        self.pos.legal_moves()
    }

    /// Legal moves, generated in place (no board copy).
    pub fn legal_moves_mut(&mut self) -> Vec<Move> {
        self.pos.legal_moves_mut()
    }

    /// Quiescence moves (captures and queen promotions), generated in place.
    pub fn captures_into(&mut self, buf: &mut Vec<Move>) {
        self.pos.captures_into(buf)
    }

    pub fn legal_moves_into(&mut self, buf: &mut Vec<Move>) {
        self.pos.legal_moves_into(buf)
    }

    /// The position after `mv` (which must be legal here).
    pub fn play(&self, mv: Move) -> Position {
        let mut next = self.clone();
        let _undo = next.make(mv);
        next
    }

    /// Make `mv` in place; the accumulator is updated before the board changes.
    pub fn make(&mut self, mv: Move) -> chesscore::position::Undo {
        if let Some(st) = self.nnue.as_mut() {
            st.push_move(self.pos.board(), mv);
        }
        self.pos.make(mv)
    }

    /// Undo a `make` of the same move.
    pub fn unmake(&mut self, mv: Move, undo: chesscore::position::Undo) {
        if let Some(st) = self.nnue.as_mut() {
            st.pop();
        }
        self.pos.unmake(mv, undo);
    }

    /// Perft with make/unmake (keeps the accumulator in step).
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

    /// Static evaluation in centipawns for the side to move.
    pub fn evaluate(&self) -> i32 {
        let st = self.nnue.as_ref().expect("evaluate needs a net: use Position::from_fen");
        let b = self.pos.board();
        st.evaluate_here(b) / NNUE_EVAL_DIV
    }

    pub fn side_to_move(&self) -> Color {
        self.pos.side_to_move()
    }

    pub fn halfmove_clock(&self) -> u32 {
        self.pos.halfmove_clock()
    }

    pub fn is_in_check(&self) -> bool {
        self.pos.is_in_check()
    }

    pub fn insufficient_material(&self) -> bool {
        self.pos.insufficient_material()
    }

    pub fn hash(&self) -> u64 {
        self.pos.hash()
    }

    pub fn to_fen(&self) -> String {
        self.pos.to_fen()
    }

    pub fn pieces(&self) -> impl Iterator<Item = (u8, Color, PieceType)> + '_ {
        self.pos.pieces()
    }

    pub fn uci(mv: Move) -> String {
        chesscore::Position::uci(mv)
    }

    pub fn parse_uci(&self, text: &str) -> Option<Move> {
        self.pos.parse_uci(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluations_match_the_pre_split_engine() {
        // By net file size. c4d48286: from the chesscore that had NNUE inside it.
        // cc39ca13: from Rustduck itself (469f2643), which agreed with this crate
        // on 2,043 game positions (22 Dec 2026).
        let wants = match crate::EMBEDDED_NET_FILE.len() {
            38_605_344 => [24, -261, 8, 74],
            76_354_088 => [26, -238, 11, 41],
            n => panic!("no reference values for a net of {n} bytes: record them from Rustduck"),
        };
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        for (fen, want) in fens.into_iter().zip(wants) {
            assert_eq!(Position::from_fen(fen).unwrap().evaluate(), want, "{fen}");
        }
    }

    #[test]
    fn incremental_eval_matches_fresh_after_moves() {
        let mut p = Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
        let mut moves = Vec::new();
        p.legal_moves_into(&mut moves);
        for mv in moves {
            let u = p.make(mv);
            let fresh = Position::from_fen(&p.to_fen()).unwrap();
            assert_eq!(p.evaluate(), fresh.evaluate(), "after {}", Position::uci(mv));
            p.unmake(mv, u);
        }
    }
}

#[cfg(test)]
mod reset_tests {
    use super::Position;

    /// `evaluate_as` gives exactly the value of a fresh position over a stream of
    /// related positions (a random walk), and so do the moves made after it.
    #[test]
    fn evaluate_as_matches_fresh() {
        let mut scratch = Position::startpos();
        let mut walk = chesscore::Position::startpos();
        let mut seed = 0x2545F4914F6CDD1Du64;
        for _ in 0..400 {
            let moves = walk.legal_moves();
            if moves.is_empty() {
                walk = chesscore::Position::startpos();
                continue;
            }
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            walk = walk.play(moves[(seed % moves.len() as u64) as usize]);
            let got = scratch.evaluate_as(&walk);
            let mut fresh = Position::from_core(walk.clone());
            assert_eq!(got, fresh.evaluate());
            assert_eq!(scratch.evaluate(), got);
            let next = walk.legal_moves();
            if let Some(&mv) = next.get(seed as usize % next.len().max(1)) {
                let (u, v) = (scratch.make(mv), fresh.make(mv));
                assert_eq!(scratch.evaluate(), fresh.evaluate());
                scratch.unmake(mv, u);
                fresh.unmake(mv, v);
            }
        }
    }
}
