//! Minimal UCI wrapper around the Gumbel MCTS experiment, for running match
//! ladders with fastchess.  The search always uses a fixed number of root
//! simulations (`Sims`, default 64), ignoring the clock; configure with UCI
//! options or command-line flags:
//!
//!   gumbel_uci --sims 128 --m 16 --net ../policy-net/out/policy.rdpol
//!
//! UCI options: Sims, MaxConsidered, GumbelScale (x100), ValueScaleCp,
//! PolicyNet.

use std::env;
use std::io::{self, BufRead, Write};

use gumbel_mcts::mcts::{Config, EvalOut, Evaluator, GumbelMcts};
use gumbel_mcts::policy::{NetEvaluator, PolicyNet};
use v0_engine::board::Board;
use v0_engine::types::Move;

enum EvalChoice<'a> {
    Hand { value_scale_cp: f32 },
    Net(NetEvaluator<'a>),
}

impl Evaluator for EvalChoice<'_> {
    fn evaluate(&self, board: &Board, moves: &[Move]) -> EvalOut {
        match self {
            EvalChoice::Hand { value_scale_cp } => {
                let cp = board.evaluate() as f32;
                EvalOut {
                    logits: vec![0.0; moves.len()],
                    value: (cp / *value_scale_cp).tanh(),
                }
            }
            EvalChoice::Net(n) => n.evaluate(board, moves),
        }
    }
}

struct Engine {
    board: Board,
    sims: u32,
    max_considered: usize,
    gumbel_scale: f32,
    value_scale_cp: f32,
    seed: u64,
    net: Option<PolicyNet>,
}

impl Engine {
    fn new() -> Engine {
        Engine {
            board: Board::startpos(),
            sims: 64,
            max_considered: 16,
            gumbel_scale: 1.0,
            value_scale_cp: 400.0,
            seed: 1,
            net: None,
        }
    }

    fn load_net(&mut self, path: &str) -> Result<(), String> {
        if path.trim().is_empty() {
            self.net = None;
            return Ok(());
        }
        let net = PolicyNet::load(path)?;
        self.net = Some(net);
        Ok(())
    }

    fn set_position(&mut self, tokens: &[&str]) {
        let mut board;
        let mut idx;
        match tokens.get(1).copied() {
            Some("startpos") => {
                board = Board::startpos();
                idx = 2;
            }
            Some("fen") => {
                let start = 2;
                let mut end = start;
                while end < tokens.len() && tokens[end] != "moves" {
                    end += 1;
                }
                let fen = tokens[start..end].join(" ");
                match Board::from_fen(&fen) {
                    Ok(b) => board = b,
                    Err(e) => {
                        eprintln!("info string bad fen: {e}");
                        return;
                    }
                }
                idx = end;
            }
            _ => return,
        }
        if tokens.get(idx).copied() == Some("moves") {
            for m in &tokens[idx + 1..] {
                if let Some(mv) = board.parse_uci_move(m) {
                    board = board.make_move(mv);
                }
            }
        }
        self.board = board;
    }

    fn go(&mut self, out: &mut impl Write) {
        let cfg = Config {
            simulations: self.sims,
            max_considered: self.max_considered,
            gumbel_scale: self.gumbel_scale,
            seed: self.seed ^ self.board.hash,
            ..Config::default()
        };
        let eval = match &self.net {
            Some(net) => EvalChoice::Net(NetEvaluator {
                net,
                value_scale_cp: self.value_scale_cp,
            }),
            None => EvalChoice::Hand {
                value_scale_cp: self.value_scale_cp,
            },
        };
        let mut search = GumbelMcts::new(cfg, &eval);
        let report = search.search(&self.board);
        let cp = if report.root_value.abs() < 0.995 {
            (report.root_value.atanh() * self.value_scale_cp).round() as i32
        } else if report.root_value > 0.0 {
            30000
        } else {
            -30000
        };
        match report.best_move {
            Some(mv) => {
                let _ = writeln!(
                    out,
                    "info depth 1 nodes {} score cp {} pv {}",
                    report.nodes,
                    cp,
                    mv.to_uci()
                );
                let _ = writeln!(out, "bestmove {}", mv.to_uci());
            }
            None => {
                let _ = writeln!(out, "bestmove 0000");
            }
        }
        let _ = out.flush();
    }
}

fn usage() -> &'static str {
    "usage: gumbel_uci [--sims N] [--m N] [--gumbel-scale F] [--net PATH] [--value-scale F] [--seed N]\n\
     or run without arguments and speak UCI on stdin/stdout."
}

fn main() {
    let mut engine = Engine::new();
    let argv: Vec<String> = env::args().skip(1).collect();
    let mut i = 0usize;
    while i < argv.len() {
        let need = |i: &mut usize| -> String {
            *i += 1;
            argv.get(*i).cloned().unwrap_or_default()
        };
        match argv[i].as_str() {
            "--sims" => engine.sims = need(&mut i).parse().unwrap_or(64),
            "--m" => engine.max_considered = need(&mut i).parse().unwrap_or(16),
            "--gumbel-scale" => engine.gumbel_scale = need(&mut i).parse().unwrap_or(1.0),
            "--value-scale" => engine.value_scale_cp = need(&mut i).parse().unwrap_or(400.0),
            "--seed" => engine.seed = need(&mut i).parse().unwrap_or(1),
            "--net" => {
                let path = need(&mut i);
                if let Err(e) = engine.load_net(&path) {
                    eprintln!("error: {e}");
                    std::process::exit(2);
                }
            }
            "--help" | "-h" => {
                println!("{}", usage());
                return;
            }
            other => {
                eprintln!("error: unknown argument {other}\n{}", usage());
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        match tokens[0] {
            "uci" => {
                let _ = writeln!(out, "id name gumbel-mcts");
                let _ = writeln!(out, "id author engine-learning experiments");
                let _ = writeln!(out, "option name Sims type spin default {} min 1 max 1000000", engine.sims);
                let _ = writeln!(out, "option name MaxConsidered type spin default {} min 2 max 256", engine.max_considered);
                let _ = writeln!(out, "option name GumbelScale type spin default {} min 0 max 500", (engine.gumbel_scale * 100.0).round() as i32);
                let _ = writeln!(out, "option name ValueScaleCp type spin default {} min 10 max 5000", engine.value_scale_cp.round() as i32);
                let _ = writeln!(out, "option name PolicyNet type string default");
                let _ = writeln!(out, "uciok");
                let _ = out.flush();
            }
            "isready" => {
                let _ = writeln!(out, "readyok");
                let _ = out.flush();
            }
            "ucinewgame" => {
                engine.board = Board::startpos();
            }
            "setoption" => {
                let mut name_parts: Vec<&str> = Vec::new();
                let mut value_parts: Vec<&str> = Vec::new();
                let mut reading_value = false;
                for &tok in tokens.iter().skip(1) {
                    if tok == "name" && name_parts.is_empty() && !reading_value {
                        continue;
                    }
                    if tok == "value" {
                        reading_value = true;
                        continue;
                    }
                    if reading_value {
                        value_parts.push(tok);
                    } else {
                        name_parts.push(tok);
                    }
                }
                let name = name_parts.join(" ");
                let value = value_parts.join(" ");
                match name.as_str() {
                    "Sims" => {
                        if let Ok(v) = value.parse::<i64>() {
                            engine.sims = v.clamp(1, 1_000_000) as u32;
                        }
                    }
                    "MaxConsidered" => {
                        if let Ok(v) = value.parse::<i64>() {
                            engine.max_considered = v.clamp(2, 256) as usize;
                        }
                    }
                    "GumbelScale" => {
                        if let Ok(v) = value.parse::<i64>() {
                            engine.gumbel_scale = v as f32 / 100.0;
                        }
                    }
                    "ValueScaleCp" => {
                        if let Ok(v) = value.parse::<f32>() {
                            engine.value_scale_cp = v.clamp(10.0, 5000.0);
                        }
                    }
                    "PolicyNet" => {
                        if let Err(e) = engine.load_net(&value) {
                            eprintln!("info string policy net error: {e}");
                        }
                    }
                    _ => {}
                }
            }
            "position" => engine.set_position(&tokens),
            "go" => engine.go(&mut out),
            "stop" => {}
            "ponderhit" => {}
            "quit" => break,
            other => {
                let _ = writeln!(out, "info string unknown command {other}");
                let _ = out.flush();
            }
        }
    }
}
