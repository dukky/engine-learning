//! CLI for the Gumbel MCTS experiment.
//!
//! Examples:
//!   cargo run --release -- --fen "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1" --sims 64
//!   cargo run --release -- --moves "e2e4 e7e5" --sims 256
//!   cargo run --release -- --selfplay 20 --sims 64
//!   cargo run --release -- --net ../policy-net/out/policy.rdpol --sims 256

use std::env;
use std::process;

use gumbel_mcts::mcts::{Config, Evaluator, GumbelMcts, HandcraftedEvaluator, SearchReport};
use gumbel_mcts::policy::{NetEvaluator, PolicyNet};
use v0_engine::board::Board;

struct Args {
    fen: Option<String>,
    moves: Vec<String>,
    sims: u32,
    max_considered: usize,
    gumbel_scale: f32,
    seed: u64,
    net: Option<String>,
    value_scale_cp: f32,
    selfplay: Option<u32>,
    top: usize,
    puct_interior: bool,
    cpuct: f32,
}

impl Default for Args {
    fn default() -> Self {
        let cfg = Config::default();
        Args {
            fen: None,
            moves: Vec::new(),
            sims: cfg.simulations,
            max_considered: cfg.max_considered,
            gumbel_scale: cfg.gumbel_scale,
            seed: cfg.seed,
            net: None,
            value_scale_cp: 400.0,
            selfplay: None,
            top: 12,
            puct_interior: !cfg.full_gumbel_interior,
            cpuct: cfg.cpuct,
        }
    }
}

fn usage() -> &'static str {
    "usage: gumbel-mcts [--fen FEN | --moves \"e2e4 e7e5 ...\"] [options]\n\
     options:\n\
       --sims N           simulations at the root (default 128)\n\
       --m N              max considered actions at the root (default 16)\n\
       --gumbel-scale F   scale of the root Gumbel noise (default 1.0; 0 for greedy)\n\
       --seed N           RNG seed (default 1)\n\
       --net PATH         .rdpol policy net for priors (default: uniform)\n\
       --value-scale F    cp scale for tanh(value) with the handcrafted eval (default 400)\n\
       --selfplay N       play N plies from the position, printing each move\n\
       --top N            root edges to print (default 12)\n\
       --puct-interior    ablation: use PUCT below the root instead of the paper's rule\n\
       --cpuct F          PUCT constant for --puct-interior (default 1.5)\n\
       --help             show this help"
}

fn parse_args() -> Args {
    let mut args = Args::default();
    let argv: Vec<String> = env::args().skip(1).collect();
    let mut i = 0usize;
    while i < argv.len() {
        let a = argv[i].as_str();
        let mut next = || -> String {
            i += 1;
            if i >= argv.len() {
                eprintln!("error: missing value for {a}\n{}", usage());
                process::exit(2);
            }
            argv[i].clone()
        };
        match a {
            "--fen" => args.fen = Some(next()),
            "--moves" => {
                args.moves = next().split_whitespace().map(|s| s.to_string()).collect()
            }
            "--sims" => args.sims = next().parse().expect("--sims needs a number"),
            "--m" => args.max_considered = next().parse().expect("--m needs a number"),
            "--gumbel-scale" => {
                args.gumbel_scale = next().parse().expect("--gumbel-scale needs a number")
            }
            "--seed" => args.seed = next().parse().expect("--seed needs a number"),
            "--net" => args.net = Some(next()),
            "--value-scale" => {
                args.value_scale_cp = next().parse().expect("--value-scale needs a number")
            }
            "--selfplay" => args.selfplay = Some(next().parse().expect("--selfplay needs a number")),
            "--top" => args.top = next().parse().expect("--top needs a number"),
            "--puct-interior" => args.puct_interior = true,
            "--cpuct" => args.cpuct = next().parse().expect("--cpuct needs a number"),
            "--help" | "-h" => {
                println!("{}", usage());
                process::exit(0);
            }
            other => {
                eprintln!("error: unknown argument {other}\n{}", usage());
                process::exit(2);
            }
        }
        i += 1;
    }
    args
}

fn build_board(args: &Args) -> Result<Board, String> {
    let mut board = if let Some(fen) = &args.fen {
        Board::from_fen(fen)?
    } else {
        Board::startpos()
    };
    for m in &args.moves {
        let mv = board
            .parse_uci_move(m)
            .ok_or_else(|| format!("illegal or unknown move: {m}"))?;
        board = board.make_move(mv);
    }
    Ok(board)
}

fn print_report(report: &SearchReport, cfg: &Config, evaluator_name: &str, top: usize) {
    let total = report.total_visits().max(1) as f64;
    println!("evaluator: {evaluator_name}");
    println!(
        "config: sims={} m={} gumbel_scale={} seed={} interior={} (maxvisit_init={} value_scale={} mixed_value={} rescale={})",
        cfg.simulations,
        cfg.max_considered,
        cfg.gumbel_scale,
        cfg.seed,
        if cfg.full_gumbel_interior { "full-gumbel" } else { "puct" },
        cfg.maxvisit_init,
        cfg.value_scale,
        cfg.use_mixed_value,
        cfg.rescale_values
    );
    println!(
        "time: {:.2} ms | nodes: {} | leaf evals: {} | {:.0} sims/s",
        report.elapsed_ms,
        report.nodes,
        report.leaf_evals,
        report.total_visits() as f64 / (report.elapsed_ms / 1000.0).max(1e-9)
    );
    println!("root value (side to move): {:+.3}", report.root_value);
    if let Some(mv) = report.best_move {
        print!("bestmove: {}", mv.to_uci());
    } else {
        print!("bestmove: (none)");
    }
    if let Some(mv) = report.policy_move {
        print!("  |  policy argmax: {}", mv.to_uci());
    }
    println!();
    println!(
        "  {:<6} {:>8} {:>9} {:>8} {:>9}",
        "move", "visits", "visit%", "q", "prior"
    );
    let mut edges: Vec<_> = report.edges.iter().collect();
    edges.sort_by(|a, b| b.visits.cmp(&a.visits));
    for e in edges.into_iter().take(top) {
        println!(
            "  {:<6} {:>8} {:>8.1}% {:>+8.3} {:>8.3}  improved {:.3}",
            e.mv.to_uci(),
            e.visits,
            100.0 * e.visits as f64 / total,
            e.q_value,
            e.prior,
            e.improved
        );
    }
}

fn main() {
    let args = parse_args();
    let mut board = match build_board(&args) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(2);
        }
    };

    let cfg = Config {
        simulations: args.sims,
        max_considered: args.max_considered,
        gumbel_scale: args.gumbel_scale,
        seed: args.seed,
        full_gumbel_interior: !args.puct_interior,
        cpuct: args.cpuct,
        ..Config::default()
    };

    let net = args.net.as_ref().map(|path| {
        PolicyNet::load(path).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            process::exit(2);
        })
    });
    enum EvalChoice<'a> {
        Hand(HandcraftedEvaluator),
        Net(NetEvaluator<'a>),
    }
    impl Evaluator for EvalChoice<'_> {
        fn evaluate(&self, board: &Board, moves: &[v0_engine::types::Move]) -> gumbel_mcts::mcts::EvalOut {
            match self {
                EvalChoice::Hand(h) => h.evaluate(board, moves),
                EvalChoice::Net(n) => n.evaluate(board, moves),
            }
        }
    }
    let eval_choice = match &net {
        Some(net_ref) => EvalChoice::Net(NetEvaluator {
            net: net_ref,
            value_scale_cp: args.value_scale_cp,
        }),
        None => EvalChoice::Hand(HandcraftedEvaluator {
            value_scale_cp: args.value_scale_cp,
        }),
    };
    let evaluator: &dyn Evaluator = &eval_choice;
    let evaluator_name = match &args.net {
        Some(path) => format!("policy net {path} + handcrafted value"),
        None => format!(
            "handcrafted eval (uniform policy, value_scale={}cp)",
            args.value_scale_cp
        ),
    };

    if let Some(plies) = args.selfplay {
        println!("selfplay: {plies} plies, sims={}, m={}", cfg.simulations, cfg.max_considered);
        for ply in 0..plies {
            let mut ply_cfg = cfg.clone();
            ply_cfg.seed = cfg.seed.wrapping_add(ply as u64);
            let mut search = GumbelMcts::new(ply_cfg, evaluator);
            let report = search.search(&board);
            let Some(mv) = report.best_move else {
                println!("ply {ply}: no legal moves (game over)");
                return;
            };
            let info = report
                .edges
                .iter()
                .find(|e| e.mv == mv)
                .map(|e| (e.visits, e.q_value))
                .unwrap_or((0, 0.0));
            println!(
                "ply {ply:>3}: {:<5} visits={:<4} q={:+.3} nodes={:<4} {:.1}ms",
                mv.to_uci(),
                info.0,
                info.1,
                report.nodes,
                report.elapsed_ms
            );
            board = board.make_move(mv);
            let legal = board.legal_moves();
            if legal.is_empty() {
                if board.is_in_check(board.side_to_move) {
                    let winner = match board.side_to_move {
                        v0_engine::types::Color::White => "Black",
                        v0_engine::types::Color::Black => "White",
                    };
                    println!("result: checkmate, {winner} wins");
                } else {
                    println!("result: stalemate");
                }
                return;
            }
            if board.halfmove_clock >= 100 || board.insufficient_material() {
                println!("result: draw (rule / material)");
                return;
            }
        }
    } else {
        let mut search = GumbelMcts::new(cfg.clone(), evaluator);
        let report = search.search(&board);
        println!("fen: {}", board.to_fen());
        print_report(&report, &cfg, &evaluator_name, args.top);
    }
}
