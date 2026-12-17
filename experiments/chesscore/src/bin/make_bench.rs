//! Make/unmake cost: every legal move of a position, made and unmade many times.
//! Prints the median ns per make+unmake pair over 5 rounds, after checking that
//! unmake restores the position exactly (FEN before == FEN after).

use std::time::Instant;

use chesscore::Position;

fn main() {
    let fens = [
        ("startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ];
    let nnue = std::env::args().nth(1).as_deref() == Some("nnue");
    for (name, fen) in fens {
        let mut p = if nnue { Position::from_fen(fen).unwrap() } else { Position::from_fen_plain(fen).unwrap() };
        let mut moves = Vec::new();
        p.legal_moves_into(&mut moves);

        let mut check = if nnue { Position::from_fen(fen).unwrap() } else { Position::from_fen_plain(fen).unwrap() };
        for &mv in &moves {
            let u = check.make(mv);
            check.unmake(mv, u);
            assert_eq!(check.to_fen(), fen, "unmake did not restore {name} after {}", Position::uci(mv));
        }

        let reps = 20_000usize;
        let mut samples = Vec::new();
        for _ in 0..15 {
            let t = Instant::now();
            for _ in 0..reps {
                for &mv in &moves {
                    let u = p.make(mv);
                    p.unmake(mv, std::hint::black_box(u));
                }
            }
            samples.push(t.elapsed().as_nanos() as f64 / (reps * moves.len()) as f64);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("{name}{} moves {} min_ns_per_pair {:.2} median {:.2}", if nnue { " nnue" } else { "" }, moves.len(), samples[0], samples[2]);
    }
}
