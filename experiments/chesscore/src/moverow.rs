//! What a move does, as rows of a table (policy nets add them to the move's own row, see `gumbel-search/src/mcnet.rs`, `More`).
//! Squares in the frame of the side to move. Four rows a move, each in a part of the table of its own:
//!
//! - takes: moving piece, captured piece (none, pawn .. queen), target square;
//! - lands: moving piece, state of the target square, target square;
//! - hits: moving piece, the dearest enemy piece it attacks from there (none, pawn .. king), target square;
//! - leaves: moving piece, state of the square it leaves, that square.
//!
//! State of a square: the cheapest enemy attacker (none, pawn, knight or bishop, anything else), and whether another piece of ours covers it.
//! Attacks as the board stands before the move; only for `hits` the piece's old square counts as empty. An underpromoted pawn hits as what it
//! becomes, one that becomes a queen hits nothing: so the nets were trained.

use crate::{movegen::piece_attacks, movegen::threat_maps, Board, Color, Move, Piece, PieceType};

pub const TAKES: usize = 0;
pub const LANDS: usize = TAKES + 6 * 6 * 64;
pub const HITS: usize = LANDS + 6 * 8 * 64;
pub const LEAVES: usize = HITS + 6 * 7 * 64;
pub const ROWS: usize = LEAVES + 6 * 8 * 64;

const KINDS: [PieceType; 6] = [PieceType::Pawn, PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen, PieceType::King];

/// The four rows of each move; `out` is as long as `moves`.
#[inline]
pub fn move_rows(board: &Board, moves: &[Move], out: &mut [[u16; 4]]) {
    let us = board.side_to_move;
    let flip = if us == Color::Black { 56 } else { 0 };
    let (own, enemy) = (board.occ[us as usize], board.occ[us.opposite() as usize]);
    let occ = own | enemy;
    let t = threat_maps(board, us.opposite());
    // our own attacks: squares attacked at least once, at least twice, and by the piece on each square
    let (mut once, mut twice) = (0u64, 0u64);
    let mut by = [0u64; 64];
    for (k, &kind) in KINDS.iter().enumerate() {
        let mut left = board.kinds[k] & own;
        while left != 0 {
            let s = left.trailing_zeros() as u8;
            left &= left - 1;
            let a = piece_attacks(s, Piece { color: us, kind }, occ);
            by[s as usize] = a;
            twice |= once & a;
            once |= a;
        }
    }
    // none 0, pawn 1, minor 2, other 3 (the maps are nested)
    let (high, low) = (t.all & !t.pawn, t.pawn | t.all & !t.minor);
    let state = |s: u8, ours: bool| ((high >> s & 1) << 2 | (low >> s & 1) << 1) as usize + ours as usize;
    for (&mv, out) in moves.iter().zip(out) {
        let (f, to) = (mv.from(), mv.to());
        let k = board.kind_on(f);
        let at = (to ^ flip) as usize;
        let taken = if enemy >> to & 1 != 0 { board.kind_on(to) + 1 } else { mv.is_en_passant() as usize };
        // covered by another piece than the one that moves
        let covered = if by[(f & 63) as usize] >> to & 1 != 0 { twice } else { once } >> to & 1 != 0;
        let hit = match mv.promotion() {
            Some(PieceType::Queen) => 0,
            p => piece_attacks(to, Piece { color: us, kind: p.unwrap_or(KINDS[k]) }, occ & !(1 << f)) & enemy,
        };
        // without branches: the place of the highest kind that is hit
        let on = |j: usize| ((board.kinds[j] & hit != 0) as u32) << j;
        let dearest = (32 - (on(0) | on(1) | on(2) | on(3) | on(4) | on(5)).leading_zeros()) as usize;
        *out = [
            (TAKES + (k * 6 + taken) * 64 + at) as u16,
            (LANDS + (k * 8 + state(to, covered)) * 64 + at) as u16,
            (HITS + (k * 7 + dearest) * 64 + at) as u16,
            (LEAVES + (k * 8 + state(f, once >> f & 1 != 0)) * 64 + (f ^ flip) as usize) as u16,
        ];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Position;

    fn rows(fen: &str) -> Vec<(String, [u16; 4])> {
        let p = Position::from_fen(fen).unwrap();
        let m = p.legal_moves();
        let mut o = vec![[0; 4]; m.len()];
        move_rows(p.board(), &m, &mut o);
        m.iter().map(|&m| crate::movegen::move_to_uci(m)).zip(o).collect()
    }

    /// Worked out by hand. White: Kg1, Re1, Nf3, pawns d4, a7; Black: Kg8, Bg4 (attacks f3), pawns c5, e5 is empty, Nb8.
    #[test]
    fn by_hand() {
        let r = rows("1n4k1/P7/8/2p5/3P2b1/5N2/8/4R1K1 w - - 0 1");
        let get = |m: &str| r.iter().find(|x| x.0 == m).unwrap().1.map(|x| x as usize);
        let sq = |s: &str| (s.as_bytes()[1] - b'1') as usize * 8 + (s.as_bytes()[0] - b'a') as usize;
        // d4 takes the pawn on c5, which nobody defends; no other piece of ours covers c5; from c5 the pawn hits nothing; d4 is attacked by a pawn, covered by the knight
        assert_eq!(get("d4c5"), [TAKES + 64 + sq("c5"), LANDS + sq("c5"), HITS + sq("c5"), LEAVES + 3 * 64 + sq("d4")]);
        // the knight to e5: covered by pawn and rook, not attacked; hits the bishop; f3 is attacked by a minor piece, uncovered
        assert_eq!(get("f3e5"), [TAKES + 6 * 64 + sq("e5"), LANDS + (8 + 1) * 64 + sq("e5"), HITS + (7 + 3) * 64 + sq("e5"), LEAVES + (8 + 4) * 64 + sq("f3")]);
        // the rook to e8: check; e8 attacked by no one but the king? the king on g8 does not reach e8
        assert_eq!(get("e1e8"), [TAKES + 18 * 64 + sq("e8"), LANDS + 24 * 64 + sq("e8"), HITS + (21 + 6) * 64 + sq("e8"), LEAVES + (24 + 1) * 64 + sq("e1")]);
        // a7 takes b8 and becomes a queen: hits nothing by rule; as a knight it hits nothing either; as a rook it gives check
        assert_eq!(get("a7b8q")[2], HITS + sq("b8"));
        assert_eq!(get("a7b8r")[2], HITS + 6 * 64 + sq("b8"));
        assert_eq!(get("a7b8q")[0], TAKES + 2 * 64 + sq("b8"));
        // the king to g2: f3 not covered by another; the king's own cover does not count
        assert_eq!(get("g1g2")[1], LANDS + 40 * 64 + sq("g2"));
        // d5: a push covers nothing by itself, attacked by none; c6 and e6 are empty
        assert_eq!(get("d4d5"), [TAKES + sq("d5"), LANDS + sq("d5"), HITS + sq("d5"), LEAVES + 3 * 64 + sq("d4")]);
    }

    /// Colours exchanged: the same rows for the mirrored moves.
    #[test]
    fn frame() {
        let (a, b) = (rows("r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1"), rows("r3k2r/ppqbbppp/2n2n2/1P2p3/2Pp4/BN2PNP1/P1PPQPB1/R3K2R b KQkq - 0 1"));
        assert_eq!(a.len(), b.len());
        for (m, r) in a {
            let turned: String = m.chars().map(|c| if c.is_ascii_digit() { (b'9' - c as u8 + b'0') as char } else { c }).collect();
            assert_eq!(b.iter().find(|x| x.0 == turned).unwrap().1, r, "{m}");
        }
    }
}
