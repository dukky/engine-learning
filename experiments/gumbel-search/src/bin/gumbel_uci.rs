//! UCI front end for the Gumbel MCTS search (for matches and gauntlets).
//!
//! `setoption name EvalFile value <net.rdpol>` loads the policy net (required);
//! `setoption name Sims value <n>` sets simulations per move (default 800);
//! `go nodes N` overrides the simulation count for one move.

use std::io::{self, BufRead, Write};

use chesscore_nnue::Position;
use gumbel_search::mcts::{search_one, Config};
use gumbel_search::policy::{NetEvaluator, PolicyNet};

fn main() {
    let stdin = io::stdin();
    let mut out = io::stdout();
    let mut pos = Position::startpos();
    // Default net from the environment (GUMBEL_NET), so match runners need no setoption.
    let mut net: Option<PolicyNet> = std::env::var("GUMBEL_NET").ok().and_then(|p| PolicyNet::load(p).ok());
    let mut sims: u32 = 800;
    // Leaf value: static NNUE (0) or capture-only search of this many plies (GUMBEL_QDEPTH).
    let qdepth: u32 = std::env::var("GUMBEL_QDEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(0);

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = tokens.first() else { continue };
        match cmd {
            "uci" => {
                writeln!(out, "id name gumbel-uci").ok();
                writeln!(out, "id author project").ok();
                writeln!(out, "option name EvalFile type string default").ok();
                writeln!(out, "option name Sims type spin default 800 min 1 max 1000000").ok();
                writeln!(out, "uciok").ok();
            }
            "isready" => {
                writeln!(out, "readyok").ok();
            }
            "ucinewgame" => {
                pos = Position::startpos();
            }
            "setoption" => {
                let text = line.as_str();
                if let Some(v) = text.split(" value ").nth(1) {
                    if text.contains("name EvalFile") {
                        net = PolicyNet::load(v.trim()).ok();
                        if net.is_none() {
                            eprintln!("could not load net {v}");
                        }
                    } else if text.contains("name Sims") {
                        sims = v.trim().parse().unwrap_or(sims);
                    }
                }
            }
            "position" => {
                pos = parse_position(&tokens[1..]);
            }
            "go" => {
                let mut n = sims;
                if let Some(i) = tokens.iter().position(|&t| t == "nodes") {
                    if let Some(v) = tokens.get(i + 1).and_then(|t| t.parse().ok()) {
                        n = v;
                    }
                }
                let best = match &net {
                    Some(net) => {
                        let mut eval = NetEvaluator::new(net);
                        eval.qdepth = qdepth;
                        let vscale: f32 = std::env::var("GUMBEL_VSCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.1);
                        let cfg = Config { simulations: n, max_considered: 16, seed: 1, value_scale: vscale, ..Config::default() };
                        let rep = search_one(cfg, &pos, &eval);
                        writeln!(out, "info depth 1 nodes {} score cp {}", rep.leaf_evals, (rep.root_value * 100.0) as i32).ok();
                        rep.best_move
                    }
                    None => {
                        // No net: fall back to the first legal move so the engine still plays.
                        pos.legal_moves().first().copied()
                    }
                };
                match best {
                    Some(mv) => writeln!(out, "bestmove {}", Position::uci(mv)).ok(),
                    None => writeln!(out, "bestmove 0000").ok(),
                };
            }
            "quit" => break,
            _ => {}
        }
        out.flush().ok();
    }
}

fn parse_position(tokens: &[&str]) -> Position {
    let mut pos;
    let mut i;
    if tokens.first() == Some(&"startpos") {
        pos = Position::startpos();
        i = 1;
    } else if tokens.first() == Some(&"fen") {
        let fen: Vec<&str> = tokens[1..].iter().take_while(|t| **t != "moves").copied().collect();
        pos = Position::from_fen(&fen.join(" ")).unwrap_or_else(|_| Position::startpos());
        i = 1 + fen.len();
    } else {
        return Position::startpos();
    }
    if tokens.get(i) == Some(&"moves") {
        for text in &tokens[i + 1..] {
            match pos.parse_uci(text) {
                Some(mv) => pos = pos.play(mv),
                None => break,
            }
        }
        i = tokens.len();
    }
    let _ = i;
    pos
}
