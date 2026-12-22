//! Everything the core says about the positions of random games, one line per
//! position, to compare with another version of the core (build this file
//! there, `diff` the output) or with another engine (`crosscheck.py`).
//!
//! `crosscheck <games> <seed> [fen]`: fen | legal moves, * = gives check |
//! captures with SEE (both in generation order) | perft 2 | key | in check, dead draw | threat states | finer ones

use chesscore::{checking_flags, see, threat_states, threat_states_fine, Position};

const STARTS: [&str; 10] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r3k2r/1P4P1/8/2pPp3/8/8/1p4p1/R3K2R w KQkq e6 0 1",
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    "8/8/8/K2pP2r/8/8/8/7k w - d6 0 1",
    "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1",
];

fn line(p: &mut Position) -> (String, Vec<String>) {
    let moves = p.legal_moves();
    let checks = checking_flags(p.board(), &moves);
    let mut legal: Vec<String> = moves.iter().zip(&checks).map(|(&m, &c)| Position::uci(m) + if c { "*" } else { "" }).collect();
    let in_order = legal.join(" ");
    legal.sort();
    let mut caps = Vec::new();
    p.captures_into(&mut caps);
    let caps: Vec<String> = caps.iter().map(|&m| format!("{}={}", Position::uci(m), see(p.board(), m))).collect();
    let threats: String = threat_states(p.board()).iter().map(|&t| (b'0' + t) as char).collect();
    let fine: String = threat_states_fine(p.board()).iter().map(|&t| (b'0' + t) as char).collect();
    let text = format!(
        "{}|{}|{}|{}|{}|{:016x}|{}{}|{}",
        p.to_fen(),
        in_order,
        caps.join(" "),
        p.perft(2),
        p.hash(),
        p.is_in_check() as u8,
        p.insufficient_material() as u8,
        threats,
        fine
    );
    (text, legal)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let num = |i: usize, d: u64| args.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (games, mut rng) = (num(1, 100), num(2, 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for g in 0..games {
        let mut p = Position::from_fen(STARTS[g as usize % STARTS.len()]).unwrap();
        for _ in 0..160 {
            let (text, legal) = line(&mut p);
            use std::io::Write;
            writeln!(out, "{text}").unwrap();
            if legal.is_empty() || p.halfmove_clock() >= 100 {
                break;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let uci = legal[(rng >> 20) as usize % legal.len()].trim_end_matches('*').to_string();
            p = p.play(p.parse_uci(&uci).unwrap());
        }
    }
}
