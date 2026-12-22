//! leaf_values NET.mcn...: FENs on stdin; per line the capture gain, NNUE + gain in cp, and for each
//! net its value (W - L, side to move) at the position and at the end of the best capture line.
use chesscore_nnue::Position;
use gumbel_search::mcnet::{McNet, McNetEvaluator};
use gumbel_search::mcts::Evaluator;
use std::io::{BufRead, Write};

fn main() {
    let nets: Vec<McNet> = std::env::args().skip(1).map(|p| McNet::load(p).expect("net")).collect();
    let mut scratch: Option<Position> = None;
    let out = std::io::stdout();
    let mut out = std::io::BufWriter::new(out.lock());
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let b = Position::from_fen_plain(&l).expect("fen");
        let gain = gumbel_search::policy::material_q(b.core(), 0, 30_000, 8);
        let cp = scratch.get_or_insert_with(|| Position::from_core(b.core().clone())).evaluate_as(b.core()) + gain;
        write!(out, "{l}\t{gain}\t{cp}").unwrap();
        for n in &nets {
            for r in [false, true] {
                let mut e = McNetEvaluator::new(n);
                e.vnet = Some(n);
                e.qdepth = 8;
                e.vresolve = r;
                write!(out, "\t{:.4}", e.evaluate(&b, &[]).value).unwrap();
            }
        }
        writeln!(out).unwrap();
    }
}
