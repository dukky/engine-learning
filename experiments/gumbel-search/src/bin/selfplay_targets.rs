//! Self-play with the Gumbel search; writes one JSON line per position with the
//! root visit counts (search targets), the root value and the game result.
//!
//! usage: selfplay_targets --net NET.rdpol --sims N --games G --seed S --out FILE
//!        [--opening-plies K] [--max-plies P]
//! Each game starts after K random legal moves (variety); both sides use the
//! search and play its best move. Result z is from the side to move's view.

use std::fs::File;
use std::io::{BufWriter, Write};

use chesscore_nnue::Position;
use gumbel_search::mcts::{search_one, Config};
use gumbel_search::policy::{NetEvaluator, PolicyNet};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let net = PolicyNet::load(arg(&args, "--net").expect("--net")).expect("load net");
    let sims: u32 = arg(&args, "--sims").expect("--sims").parse().unwrap();
    let games: u32 = arg(&args, "--games").expect("--games").parse().unwrap();
    let seed: u64 = arg(&args, "--seed").unwrap_or("1".into()).parse().unwrap();
    let out_path = arg(&args, "--out").expect("--out");
    let opening_plies: usize = arg(&args, "--opening-plies").unwrap_or("6".into()).parse().unwrap();
    let max_plies: usize = arg(&args, "--max-plies").unwrap_or("300".into()).parse().unwrap();

    let eval = NetEvaluator::new(&net);
    let mut out = BufWriter::new(File::create(&out_path).expect("create out"));
    let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let mut written = 0usize;

    for g in 0..games {
        // Random opening, then the search plays on.
        let mut pos = Position::startpos();
        let mut history: Vec<(String, Vec<(String, u32)>, f32)> = Vec::new();
        for _ in 0..opening_plies {
            let moves = pos.legal_moves();
            if moves.is_empty() {
                break;
            }
            let mv = moves[(rng.next() % moves.len() as u64) as usize];
            pos = pos.play(mv);
        }
        let mut cfg = Config { simulations: sims, max_considered: 16, seed: rng.next(), ..Config::default() };
        let result_white: f32;
        let reason: &str;
        let mut ply = 0usize;
        loop {
            let legal = pos.legal_moves();
            if legal.is_empty() {
                if pos.is_in_check() {
                    result_white = if pos.side_to_move() == chesscore::Color::White { 0.0 } else { 1.0 };
                    reason = "checkmate";
                } else {
                    result_white = 0.5;
                    reason = "stalemate";
                }
                break;
            }
            if pos.insufficient_material() {
                result_white = 0.5;
                reason = "insufficient";
                break;
            }
            if pos.halfmove_clock() >= 100 {
                result_white = 0.5;
                reason = "50-move";
                break;
            }
            if ply >= max_plies {
                result_white = 0.5;
                reason = "ply cap";
                break;
            }
            cfg.seed = rng.next();
            let rep = search_one(cfg.clone(), &pos, &eval);
            let visits: Vec<(String, u32)> = rep
                .edges
                .iter()
                .map(|e| (Position::uci(e.mv), e.visits))
                .collect();
            history.push((pos.to_fen(), visits, rep.root_value));
            let best = rep.best_move.expect("a move");
            pos = pos.play(best);
            ply += 1;
        }
        // Result from each side's view: white's result if white is to move, else its complement.
        let stm_white_at = |i: usize| -> bool { history[i].0.split_whitespace().nth(1) == Some("w") };
        for (i, (fen, visits, value)) in history.iter().enumerate() {
            let z = if stm_white_at(i) { result_white } else { 1.0 - result_white };
            let visits_json: Vec<String> = visits.iter().map(|(m, n)| format!("[\"{m}\",{n}]")).collect();
            writeln!(
                out,
                "{{\"game\":{g},\"ply\":{i},\"fen\":\"{fen}\",\"visits\":[{}],\"root_value\":{value:.4},\"z\":{z},\"end\":\"{reason}\"}}",
                visits_json.join(",")
            )
            .unwrap();
            written += 1;
        }
    }
    out.flush().unwrap();
    eprintln!("wrote {written} positions to {out_path}");
}
