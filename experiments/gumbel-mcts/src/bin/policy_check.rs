//! Print the policy-net logits for a position, for parity checks against the
//! Python implementation (`experiments/policy-net/model_io.py`).

use std::env;
use std::process;

use gumbel_mcts::policy::{features, PolicyNet};
use v0_engine::board::Board;

fn main() {
    let argv: Vec<String> = env::args().skip(1).collect();
    let mut net_path: Option<String> = None;
    let mut fen: Option<String> = None;
    let mut moves: Vec<String> = Vec::new();
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--net" => {
                i += 1;
                net_path = argv.get(i).cloned();
            }
            "--fen" => {
                i += 1;
                fen = argv.get(i).cloned();
            }
            "--moves" => {
                i += 1;
                moves = argv
                    .get(i)
                    .map(|s| s.split_whitespace().map(|x| x.to_string()).collect())
                    .unwrap_or_default();
            }
            other => {
                eprintln!("error: unknown argument {other}");
                process::exit(2);
            }
        }
        i += 1;
    }
    let Some(net_path) = net_path else {
        eprintln!("usage: policy-check --net PATH --fen FEN [--moves \"e2e4 ...\"]");
        process::exit(2);
    };
    let mut board = match fen {
        Some(f) => Board::from_fen(&f).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            process::exit(2);
        }),
        None => Board::startpos(),
    };
    for m in &moves {
        let mv = board.parse_uci_move(m).unwrap_or_else(|| {
            eprintln!("error: illegal move {m}");
            process::exit(2);
        });
        board = board.make_move(mv);
    }
    let net = PolicyNet::load(&net_path).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        process::exit(2);
    });
    let feats = features(&board);
    println!(
        "features {}",
        feats
            .iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(" ")
    );
    let out = net.logits(&board);
    println!(
        "from {}",
        out[..64]
            .iter()
            .map(|v| format!("{v:.6}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "to {}",
        out[64..]
            .iter()
            .map(|v| format!("{v:.6}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let legal = board.legal_moves();
    let scores = net.move_scores(&board, legal.as_slice());
    for (mv, score) in legal.iter().zip(scores.iter()) {
        println!("move {} {:.6}", mv.to_uci(), score);
    }
}
