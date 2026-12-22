//! Zobrist keys.
use super::*;

#[derive(Clone)]
pub(crate) struct Zobrist {
    pub(crate) piece: [[u64; 64]; 12],
    pub(crate) castling: [u64; 16],
    /// By en passant square; zero at `NO_SQUARE`.
    pub(crate) ep: [u64; 65],
    pub(crate) side: u64,
}

impl Zobrist {
    pub(crate) const fn new() -> Self {
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut piece = [[0u64; 64]; 12];
        let mut p = 0;
        while p < 12 {
            let mut sq = 0;
            while sq < 64 {
                piece[p][sq] = splitmix64(&mut seed);
                sq += 1;
            }
            p += 1;
        }
        let mut castling = [0u64; 16];
        let mut i = 0;
        while i < 16 {
            castling[i] = splitmix64(&mut seed);
            i += 1;
        }
        let mut ep = [0u64; 65];
        let mut f = 0;
        while f < 8 {
            let key = splitmix64(&mut seed);
            let mut r = 0;
            while r < 8 {
                ep[r * 8 + f] = key;
                r += 1;
            }
            f += 1;
        }
        let side = splitmix64(&mut seed);

        Self {
            piece,
            castling,
            ep,
            side,
        }
    }
}

pub const fn splitmix64(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// The engine's Zobrist keys, a compile-time table (no lazy-init check per move).
pub(crate) static ZOBRIST: Zobrist = Zobrist::new();

#[inline(always)]
pub(crate) fn zobrist() -> &'static Zobrist {
    &ZOBRIST
}

/// The key from scratch (FEN parsing and tests).
pub(crate) fn board_hash(board: &Board, zobrist: &Zobrist) -> u64 {
    let mut key = zobrist.castling[board.castling as usize] ^ zobrist.ep[board.ep as usize];
    for sq in 0..64 {
        if let Some(p) = board.piece_on(sq) {
            key ^= zobrist.piece[p.color as usize * 6 + p.kind as usize][sq as usize];
        }
    }
    if board.side_to_move == Color::Black {
        key ^= zobrist.side;
    }
    key
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key_after(moves: &[&str]) -> (u64, Option<u8>) {
        let mut board = Board::new();
        for m in moves {
            let mv = crate::movegen::parse_uci_move(&board, m).unwrap();
            board.make_move(mv);
        }
        assert_eq!(board.key, board_hash(&board, zobrist()));
        (board.key, board.en_passant())
    }

    #[test]
    fn en_passant_square_only_kept_when_capturable() {
        // Same position by two move orders, each ending with a double push
        // nothing can capture: one key, no en passant square.
        let a = key_after(&["d2d4", "g8f6", "e2e4"]);
        let b = key_after(&["e2e4", "g8f6", "d2d4"]);
        assert_eq!(a, b);
        assert_eq!(a.1, None);
        // A black pawn beside the pushed pawn keeps it.
        let c = key_after(&["e2e4", "d7d5", "e4e5", "f7f5"]);
        assert_eq!(c.1, Some(45));
    }
}
