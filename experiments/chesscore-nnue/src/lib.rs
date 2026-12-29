//! chesscore-nnue: the NNUE evaluator for the chess core.
//!
//! `Position` is the core position with an NNUE accumulator attached. Moves go
//! through `make`/`unmake` here so the accumulator stays in step with the board.
//! The default net (`net/nnue.bin`) is embedded; copy it from the Rustduck repo
//! before building (see README).

#[allow(dead_code)]
mod bitboard;
pub mod nnue;
pub mod position;
mod rel;

pub use position::Position;

pub(crate) use chesscore::{Board, Color, Piece, PieceType};

/// Marks the block it is called in as rarely run.
#[cold]
#[inline(always)]
pub(crate) fn cold_path() {}

pub(crate) fn color_index(c: Color) -> usize {
    c as usize
}

/// The default net, embedded so evaluation works out of the box: plain i16 or
/// Rustduck's compact 8-bit form. Its relation rows are in `net/rel.bin`.
pub(crate) const EMBEDDED_NET_FILE: &[u8] = include_bytes!("../net/nnue.bin");

const _: () = assert!(!EMBEDDED_NET_FILE.is_empty(), "net/nnue.bin is empty");

/// The embedded net as plain i16 bytes (tests).
#[cfg(test)]
pub(crate) static EMBEDDED_NET: EmbeddedNet = EmbeddedNet;

#[cfg(test)]
pub(crate) struct EmbeddedNet;

#[cfg(test)]
impl std::ops::Deref for EmbeddedNet {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        static PLAIN: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
        match nnue::unpack_i8(EMBEDDED_NET_FILE) {
            None => EMBEDDED_NET_FILE,
            Some(_) => PLAIN.get_or_init(|| nnue::unpack_i8(EMBEDDED_NET_FILE).unwrap().expect("embedded 8-bit net")),
        }
    }
}

/// NNUE scores run about twice the scale the search was tuned on.
pub(crate) const NNUE_EVAL_DIV: i32 = 2;

/// Environment lookup with the engine's `RUSTDUCK_` / `RUSTFISH_` prefixes.
pub(crate) fn env_var(name: &str) -> Result<String, std::env::VarError> {
    std::env::var(format!("RUSTDUCK_{name}")).or_else(|_| std::env::var(format!("RUSTFISH_{name}")))
}

/// Fixed positions for consistency checks (from the engine's bench list).
pub(crate) const BENCH_FENS: [&str; 13] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bq1rk1/pppn1ppp/3bpn2/3p4/2PP4/2N1PN2/PPQ2PPP/R1B1KB1R w KQ - 2 8",
    "r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3pk1/4P1p1/5P2/8 w - - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1 b - - 2 15",
    "6k1/6p1/6Pp/ppp5/3pn2P/1P3K2/1PP2P2/8 b - - 0 1",
    "8/8/8/8/5kp1/P7/8/1K1N4 w - - 0 80",
];
