//! Reads FEN lines on stdin, prints the NNUE evaluation (cp, side to move) per line.
//! Used to check the value against game results (see gumbel-search/README.md).

use std::io::{self, BufRead, Write};

use chesscore_nnue::Position;

fn main() {
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in io::stdin().lock().lines() {
        let fen = line.expect("read");
        let fen = fen.trim();
        if fen.is_empty() {
            continue;
        }
        match Position::from_fen(fen) {
            Ok(p) => writeln!(out, "{}", p.evaluate()).unwrap(),
            Err(e) => writeln!(out, "NaN # {e}").unwrap(),
        }
    }
}
