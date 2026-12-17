//! A small, readable chess engine.
//!
//! It speaks the Universal Chess Interface (UCI), so it can be loaded into a
//! chess GUI or played against other engines. The interesting parts live in:
//!
//!   * `types.rs`    - colours, pieces, squares, moves
//!   * `bitboard.rs` - bitboards and attack lookups
//!   * `board.rs`    - position state, make_move, attacks, perft
//!   * `movegen.rs`  - generating pseudo-legal moves from bitboards
//!   * `zobrist.rs`  - position hashing
//!   * `nnue.rs`     - neural network evaluation and incremental accumulators
//!   * `eval.rs`     - evaluation wrapper
//!   * `search.rs`   - alpha-beta search
//!   * `tt.rs`       - transposition table

mod bitboard;
pub mod mcts;
pub mod policy;
mod board;
mod eval;
mod movegen;
mod nnue;
mod search;
mod tt;
mod types;
mod zobrist;

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;

use board::Board;
use search::{Search, SearchLimits};
use tt::TranspositionTable;

/// Set by the input thread when the GUI sends `stop` during a search.
static STOP: AtomicBool = AtomicBool::new(false);
/// True while the main thread is inside a search.
static SEARCHING: AtomicBool = AtomicBool::new(false);

struct Engine {
    board: Board,
    tt: TranspositionTable,
    /// Hashes of all positions in the current game, for repetition draws.
    history: Vec<u64>,
}

impl Engine {
    fn new() -> Engine {
        let board = Board::startpos();
        let history = vec![board.hash];
        Engine {
            board,
            tt: TranspositionTable::new(32),
            history,
        }
    }

    fn set_hash(&mut self, megabytes: usize) {
        let megabytes = megabytes.clamp(1, 1024);
        self.tt = TranspositionTable::new(megabytes);
    }

    fn handle_position(&mut self, tokens: &[&str]) {
        let mut index = 1;
        let mut board;

        if tokens.get(1) == Some(&"startpos") {
            board = Board::startpos();
            index = 2;
        } else if tokens.get(1) == Some(&"fen") {
            index = 2;
            let fen_start = index;
            while index < tokens.len() && tokens[index] != "moves" {
                index += 1;
            }
            let fen = tokens[fen_start..index].join(" ");
            match Board::from_fen(&fen) {
                Ok(parsed) => board = parsed,
                Err(error) => {
                    println!("info string invalid FEN: {error}");
                    return;
                }
            }
        } else {
            board = Board::startpos();
        }

        if tokens.get(index) == Some(&"moves") {
            index += 1;
        }

        let mut history = vec![board.hash];
        while index < tokens.len() {
            let text = tokens[index];
            index += 1;
            match board.parse_uci_move(text) {
                Some(mv) => {
                    board = board.make_move(mv);
                    history.push(board.hash);
                }
                None => {
                    println!("info string illegal or unknown move: {text}");
                    break;
                }
            }
        }

        self.board = board;
        self.history = history;
    }

    fn handle_go(&mut self, tokens: &[&str]) {
        let mut limits = SearchLimits::default();
        let mut index = 1;
        while index < tokens.len() {
            let token = tokens[index];
            let next_value = tokens.get(index + 1);
            match token {
                "depth" => {
                    if let Some(value) = next_value.and_then(|s| s.parse().ok()) {
                        limits.depth = Some(value);
                    }
                    index += 2;
                }
                "movetime" => {
                    if let Some(value) = next_value.and_then(|s| s.parse().ok()) {
                        limits.movetime = Some(value);
                    }
                    index += 2;
                }
                "wtime" => {
                    limits.wtime = next_value.and_then(|s| s.parse().ok());
                    index += 2;
                }
                "btime" => {
                    limits.btime = next_value.and_then(|s| s.parse().ok());
                    index += 2;
                }
                "winc" => {
                    limits.winc = next_value.and_then(|s| s.parse().ok()).unwrap_or(0);
                    index += 2;
                }
                "binc" => {
                    limits.binc = next_value.and_then(|s| s.parse().ok()).unwrap_or(0);
                    index += 2;
                }
                "movestogo" => {
                    limits.movestogo = next_value.and_then(|s| s.parse().ok());
                    index += 2;
                }
                "nodes" => {
                    limits.nodes = next_value.and_then(|s| s.parse().ok());
                    index += 2;
                }
                "infinite" => {
                    limits.infinite = true;
                    index += 1;
                }
                _ => index += 1,
            }
        }

        STOP.store(false, Ordering::SeqCst);
        SEARCHING.store(true, Ordering::SeqCst);

        let best_move = {
            let mut search = Search::new(&mut self.tt, &STOP, &self.board, &limits, &self.history);
            search.search(&self.board)
        };

        SEARCHING.store(false, Ordering::SeqCst);

        match best_move {
            Some(mv) => println!("bestmove {}", mv.to_uci()),
            None => println!("bestmove 0000"),
        }
        let _ = io::stdout().flush();
    }
}

fn print_uci_identity() {
    println!("id name v2-engine");
    println!("id author dukky");
    println!("option name Hash type spin default 32 min 1 max 1024");
    println!("option name Clear Hash type button");
    println!("uciok");
    let _ = io::stdout().flush();
}

fn handle_setoption(engine: &mut Engine, tokens: &[&str]) {
    let name_start = tokens.iter().position(|t| t.eq_ignore_ascii_case("name"));
    let value_pos = tokens.iter().position(|t| t.eq_ignore_ascii_case("value"));
    let Some(name_start) = name_start else {
        return;
    };
    let name_end = value_pos.unwrap_or(tokens.len());
    let name = tokens[name_start + 1..name_end]
        .join(" ")
        .to_ascii_lowercase();

    if name == "clear hash" {
        engine.tt.clear();
    } else if name == "hash" {
        if let Some(pos) = value_pos {
            if let Some(mb) = tokens.get(pos + 1).and_then(|s| s.parse::<usize>().ok()) {
                engine.set_hash(mb);
            }
        }
    }
}

fn handle_perft(engine: &Engine, tokens: &[&str]) {
    let depth = tokens
        .get(1)
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(3);
    let start = std::time::Instant::now();
    let nodes = engine.board.perft(depth);
    let elapsed = start.elapsed();
    let micros = elapsed.as_micros().max(1);
    let nps = nodes as u128 * 1_000_000 / micros;
    println!(
        "info string perft({depth}) = {nodes} nodes in {} ms ({nps} nps)",
        elapsed.as_millis()
    );
    let _ = io::stdout().flush();
}

fn handle_divide(engine: &Engine, tokens: &[&str]) {
    let depth = tokens
        .get(1)
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(3);
    if depth == 0 {
        println!("info string divide needs depth >= 1");
        return;
    }
    let mut total = 0;
    for mv in engine.board.legal_moves().iter() {
        let next = engine.board.make_move(mv);
        let count = next.perft(depth - 1);
        total += count;
        println!("{}: {}", mv.to_uci(), count);
    }
    println!("total: {total}");
    let _ = io::stdout().flush();
}

fn main() {
    let (sender, receiver) = mpsc::channel::<String>();

    // Read stdin on a separate thread so `stop` can interrupt a running
    // search. Everything else is passed in order to the main thread.
    thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "stop" {
                if SEARCHING.load(Ordering::SeqCst) {
                    STOP.store(true, Ordering::SeqCst);
                }
                continue;
            }
            if trimmed == "quit" {
                let _ = sender.send(line);
                break;
            }
            if trimmed == "isready" && SEARCHING.load(Ordering::SeqCst) {
                println!("readyok");
                let _ = io::stdout().flush();
                continue;
            }
            if sender.send(line).is_err() {
                break;
            }
        }
    });

    let mut engine = Engine::new();

    for line in receiver {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        match tokens[0] {
            "uci" => print_uci_identity(),
            "isready" => {
                println!("readyok");
                let _ = io::stdout().flush();
            }
            "setoption" => handle_setoption(&mut engine, &tokens),
            "ucinewgame" => {
                engine.board = Board::startpos();
                engine.history = vec![engine.board.hash];
                engine.tt.clear();
            }
            "position" => engine.handle_position(&tokens),
            "go" => engine.handle_go(&tokens),
            "perft" => handle_perft(&engine, &tokens),
            "divide" => handle_divide(&engine, &tokens),
            "eval" => {
                let score = engine.board.evaluate();
                println!("info string static eval (side to move): {score} cp");
                let _ = io::stdout().flush();
            }
            "d" => {
                print!("{}", engine.board);
                println!("FEN: {}", engine.board.to_fen());
                let _ = io::stdout().flush();
            }
            "fen" => {
                println!("{}", engine.board.to_fen());
                let _ = io::stdout().flush();
            }
            "incheck" => {
                let in_check = engine.board.is_in_check(engine.board.side_to_move);
                println!("info string in check: {in_check}");
                let _ = io::stdout().flush();
            }
            "simd" => {
                println!("{}", nnue::simd_name());
                let _ = io::stdout().flush();
            }
            "quit" => break,
            _ => {}
        }
    }
}
