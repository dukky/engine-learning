//! Move-generation speed on the raw make/unmake path.
//!
//! `perft_bench` prints one line per position: `name depth nodes secs mnps mode`.
//! `bulk` counts leaves without making them (perft's usual mode); `full` makes
//! and unmakes every leaf move; `deep` is `bulk` over the standard suite. Node counts are checked against the known
//! perft values; a mismatch exits non-zero.

use std::time::Instant;

use chesscore::{Move, Position};

const POSITIONS: [(&str, &str, u32, u64); 4] = [
    ("startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4_865_609),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4_085_603),
    ("pos3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11_030_083),
    ("pos4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15_833_292),
];

/// `deep`: the standard suite, 0.76 billion leaves.
const DEEP: [(&str, &str, u32, u64); 6] = [
    ("startpos", POSITIONS[0].1, 6, 119_060_324),
    ("kiwipete", POSITIONS[1].1, 5, 193_690_690),
    ("pos3", POSITIONS[2].1, 7, 178_633_661),
    ("pos4", POSITIONS[3].1, 5, 15_833_292),
    ("pos5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 5, 89_941_194),
    ("pos6", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 5, 164_075_551),
];

/// Make every leaf move (no bulk counting at the last ply).
fn full(p: &mut Position, depth: u32, buf: &mut Vec<Vec<Move>>, level: usize) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut moves = std::mem::take(&mut buf[level]);
    p.legal_moves_into(&mut moves);
    let mut nodes = 0;
    for &mv in &moves {
        let u = p.make(mv);
        nodes += full(p, depth - 1, buf, level + 1);
        p.unmake(mv, u);
    }
    buf[level] = moves;
    nodes
}

fn bulk(p: &mut Position, depth: u32) -> u64 {
    p.perft(depth)
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "bulk".into());
    let mut failed = false;
    let suite: &[_] = if mode == "deep" { &DEEP } else { &POSITIONS };
    for &(name, fen, depth, want) in suite {
        let mut p = Position::from_fen_plain(fen).expect("fen");
        let start = Instant::now();
        let nodes = match mode.as_str() {
            "full" => {
                let mut buf = vec![Vec::with_capacity(128); 128];
                full(&mut p, depth, &mut buf, 0)
            }
            _ => bulk(&mut p, depth),
        };
        let secs = start.elapsed().as_secs_f64();
        let ok = nodes == want;
        failed |= !ok;
        println!(
            "{name} {depth} {nodes} {secs:.4} {:.1} {mode}{}",
            nodes as f64 / secs / 1e6,
            if ok { "" } else { " MISMATCH" }
        );
    }
    if failed {
        std::process::exit(1);
    }
}
