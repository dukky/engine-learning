//! Relations: which piece attacks which, as inputs of a net. One row per (attacker, victim) pair where the attacker's plain
//! attack set (present occupancy, no x-rays, no pins) holds the victim's square: both colours, kinds and squares, in the frame
//! of the side to move (squares mirrored when Black moves). The victim is no king: whether a king is attacked the threat
//! states say. Used by the trainer's data (`t80-bootstrap/src/pack.rs`) and by the engine, so that there is one definition.

use crate::{movegen::piece_attacks, Color, Piece, PieceType};

/// (From, to) pairs of one colour's pieces on an empty board.
pub const PAIRS: usize = 3752;
/// Rows of one attacker's colour; the other side's follow.
pub const SIDE: usize = PAIRS * 10;
pub const ROWS: usize = 2 * SIDE;
/// No more relations than this can stand on a board: 32 pieces with at most 8 victims each.
pub const MOST: usize = 256;

const KINDS: [PieceType; 6] = [PieceType::Pawn, PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen, PieceType::King];

/// Squares a piece reaches on an empty board; kind 6 is a pawn that moves down.
const fn reach(kind: usize, s: usize) -> u64 {
    let (f, r) = ((s % 8) as i32, (s / 8) as i32);
    let (mut m, mut t) = (0u64, 0);
    while t < 64 {
        let (df, dr) = ((t % 8) as i32 - f, (t / 8) as i32 - r);
        let (af, ar) = (df.abs(), dr.abs());
        let diagonal = af == ar && af > 0;
        let line = (af == 0) != (ar == 0);
        let on = match kind {
            0 => af == 1 && dr == 1 && r > 0 && r < 7,
            6 => af == 1 && dr == -1 && r > 0 && r < 7,
            1 => af * ar == 2,
            2 => diagonal,
            3 => line,
            4 => diagonal || line,
            _ => (diagonal || line) && af <= 1 && ar <= 1,
        };
        if on {
            m |= 1 << t;
        }
        t += 1;
    }
    m
}

/// Per attacker (theirs * 6 + kind) and square: its reach and the row of its first pair.
static FROM: [[(u64, u32); 64]; 12] = {
    let mut t = [[(0, 0); 64]; 12];
    let mut c = 0;
    while c < 2 {
        let (mut k, mut n) = (0, 0);
        while k < 6 {
            let mut s = 0;
            while s < 64 {
                let m = reach(if c == 1 && k == 0 { 6 } else { k }, s);
                t[c * 6 + k][s] = (m, ((c * PAIRS) as u32 + n) * 10);
                n += m.count_ones();
                s += 1;
            }
            k += 1;
        }
        assert!(n as usize == PAIRS);
        c += 1;
    }
    t
};

/// The rows of a position, those of the side to move's attackers first; returns how many there are and how many of them are those.
/// `mirror`: with the files reversed (for a net that sees its king on files e to h).
#[inline]
pub fn relations(board: &crate::Board, mirror: bool, out: &mut [u32; MOST]) -> (usize, usize) {
    let us = board.side_to_move;
    let flip = if us == Color::Black { 56 } else { 0 } ^ if mirror { 7 } else { 0 };
    let occ = board.occ_all();
    let victims = occ & !board.kinds[5];
    let (mut n, mut own) = (0, 0);
    for theirs in 0..2 {
        let color = if theirs == 0 { us } else { us.opposite() };
        for (k, &kind) in KINDS.iter().enumerate() {
            let mut left = board.kinds[k] & board.occ[color as usize];
            while left != 0 {
                let a = left.trailing_zeros() as u8;
                left &= left - 1;
                let (reach, first) = FROM[theirs * 6 + k][(a ^ flip) as usize];
                let mut hit = piece_attacks(a, Piece { color, kind }, occ) & victims;
                while hit != 0 {
                    let v = hit.trailing_zeros() as u8;
                    hit &= hit - 1;
                    let vk = (0..5).find(|&j| board.kinds[j] >> v & 1 != 0).unwrap_or(0) as u32;
                    let vc = (board.occ[us as usize] >> v & 1 == 0) as u32;
                    out[n] = first + (reach & !(!0u64 << (v ^ flip))).count_ones() * 10 + vc * 5 + vk;
                    n += 1;
                }
            }
        }
        if theirs == 0 {
            own = n;
        }
    }
    (n, own)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Position;

    fn rows(fen: &str) -> (Vec<u32>, usize) {
        let mut o = [0; MOST];
        let (n, own) = relations(Position::from_fen(fen).unwrap().board(), false, &mut o);
        (o[..n].to_vec(), own)
    }

    /// The same position with colours exchanged gives the same rows; all are in range, distinct and split by side.
    #[test]
    fn frame_and_range() {
        for (a, b) in [
            ("r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1", "r3k2r/ppqbbppp/2n2n2/1P2p3/2Pp4/BN2PNP1/P1PPQPB1/R3K2R b KQkq - 0 1"),
            ("8/2p5/3p4/KP5r/1R3pk1/4P1p1/5P2/8 w - - 0 1", "8/5p2/4p1P1/1r3PK1/kp5R/3P4/2P5/8 b - - 0 1"),
        ] {
            let ((mut x, m), (mut y, k)) = (rows(a), rows(b));
            assert!(x.len() > 8 && m == k);
            assert!(x[..m].iter().all(|&r| (r as usize) < SIDE) && x[m..].iter().all(|&r| (SIDE..ROWS).contains(&(r as usize))));
            x.sort_unstable();
            y.sort_unstable();
            assert_eq!(x, y);
            y.dedup();
            assert_eq!(x.len(), y.len());
        }
    }

    /// The mirrored position gives the rows that `mirror` gives (no castling, no en passant here).
    #[test]
    fn mirrored() {
        let get = |fen: &str, m| {
            let mut o = [0; MOST];
            let (n, own) = relations(Position::from_fen(fen).unwrap().board(), m, &mut o);
            let mut v = o[..n].to_vec();
            v.sort_unstable();
            (v, own)
        };
        assert_eq!(get("2kr3r/pp1n1p2/2p1b1pp/8/3P4/2N1BP2/PPP3PP/1K1R3R b - - 3 1", true), get("r3rk2/2p1n1pp/pp1b1p2/8/4P3/2PB1N2/PP3PPP/R3R1K1 b - - 3 1", false));
    }

    /// Counted by hand: the rook on a1 attacks the pawn on a7 and is attacked by nothing; the pawn on b2 is defended by nobody.
    #[test]
    fn by_hand() {
        let (r, own) = rows("4k3/p7/8/8/8/8/1P6/R3K3 w - - 0 1");
        assert_eq!((r.len(), own), (1, 1));
        let (reach, first) = FROM[3][0];
        assert_eq!(r[0], first + (reach & !(!0u64 << 48)).count_ones() * 10 + 5);
        // Black to move sees the same relation as one of the other side's
        let (r, own) = rows("4k3/p7/8/8/8/8/1P6/R3K3 b - - 0 1");
        assert_eq!((r.len(), own), (1, 0));
    }
}
