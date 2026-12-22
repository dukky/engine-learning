//! Static NNUE value (centipawns, side to move) of each FEN on stdin, and 1 if
//! the side to move has a capture or promotion that wins material, else 0.
//! To compare two embedded nets, build once per `net/nnue.bin`.
use std::io::BufRead;

fn main() {
    let mut scratch = chesscore_nnue::Position::startpos();
    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
        let Ok(p) = chesscore::Position::from_fen(line.trim()) else { continue };
        let b = p.board();
        let unquiet = p.is_in_check()
            || p.legal_moves().iter().any(|&m| (b.squares[m.to() as usize].is_some() || m.is_en_passant() || m.promotion().is_some()) && chesscore::see(b, m) > 0);
        println!("{}\t{}\t{}", line.trim(), scratch.evaluate_as(&p), unquiet as u8);
    }
}
