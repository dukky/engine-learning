//! Bitboards and attack lookup.
//!
//! A bitboard is one `u64` with one bit per square: bit 0 is a1, bit 63 is
//! h8.  A set of pieces is just the union (OR) of their squares' bits, so
//! "which squares can a knight on e4 reach?" is one table lookup and
//! "which of those are empty?" is one AND-NOT with the occupancy bitboard.
//!
//! v2 uses **magic bitboards** for sliders.  The old v1 code walked outward
//! from the square one step at a time; a magic lookup instead multiplies the
//! relevant occupancy bits by a constant, shifts them down, and indexes a
//! precomputed attack table.  The table is built at compile time, so there is
//! no runtime initialisation or lazy check.

#[cfg(test)]
use crate::types::Color;

const KNIGHT_STEPS: [(i8, i8); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];
const KING_STEPS: [(i8, i8); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

const fn step_table(steps: [(i8, i8); 8]) -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let f = (sq % 8) as i8;
        let r = (sq / 8) as i8;
        let mut i = 0;
        while i < 8 {
            let nf = f + steps[i].0;
            let nr = r + steps[i].1;
            if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                table[sq] |= 1u64 << (nr * 8 + nf);
            }
            i += 1;
        }
        sq += 1;
    }
    table
}

/// Squares a knight on `sq` attacks.
pub const KNIGHT_ATTACKS: [u64; 64] = step_table(KNIGHT_STEPS);
/// Squares a king on `sq` attacks.
pub const KING_ATTACKS: [u64; 64] = step_table(KING_STEPS);

/// Squares a pawn of `color` on `sq` attacks.
const fn build_pawn_attacks() -> [[u64; 64]; 2] {
    let mut table = [[0u64; 64]; 2];
    let mut color = 0;
    while color < 2 {
        let dr = if color == 0 { 1 } else { -1 };
        let mut sq = 0usize;
        while sq < 64 {
            let f = (sq % 8) as i8;
            let r = (sq / 8) as i8;
            let nr = r + dr;
            if nr >= 0 && nr < 8 {
                if f > 0 {
                    table[color][sq] |= 1u64 << (nr * 8 + f - 1);
                }
                if f < 7 {
                    table[color][sq] |= 1u64 << (nr * 8 + f + 1);
                }
            }
            sq += 1;
        }
        color += 1;
    }
    table
}

/// `PAWN_ATTACKS_FROM[color][sq]`: squares attacked by a pawn on `sq`.
pub const PAWN_ATTACKS_FROM: [[u64; 64]; 2] = build_pawn_attacks();

/// Squares from which a pawn of `color` attacks `sq`.
const fn build_pawn_attackers() -> [[u64; 64]; 2] {
    let mut table = [[0u64; 64]; 2];
    let mut color = 0;
    while color < 2 {
        let mut from = 0usize;
        while from < 64 {
            let mut bits = PAWN_ATTACKS_FROM[color][from];
            while bits != 0 {
                let sq = bits.trailing_zeros() as usize;
                table[color][sq] |= 1u64 << from;
                bits &= bits - 1;
            }
            from += 1;
        }
        color += 1;
    }
    table
}

/// `PAWN_ATTACKERS_OF[color][sq]`: squares of `color` pawns that attack `sq`.
pub const PAWN_ATTACKERS_OF: [[u64; 64]; 2] = build_pawn_attackers();

const ROOK_DIRS: [(i32, i32); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (-1, 1), (1, -1), (-1, -1)];

/// Sum over squares of `2^popcount(mask)`: 102400 for rooks, 5248 for
/// bishops, so one shared attack array avoids a second allocation.
const ROOK_TABLE_SIZE: usize = 102_400;
const SLIDER_TABLE_SIZE: usize = ROOK_TABLE_SIZE + 5_248;

/// Relevant-occupancy mask (ray squares excluding the board edge) when
/// `mask_only`, otherwise the exact attack set over occupancy `occ`.
const fn slide(sq: usize, occ: u64, dirs: &[(i32, i32); 4], mask_only: bool) -> u64 {
    let f0 = (sq % 8) as i32;
    let r0 = (sq / 8) as i32;
    let mut att = 0u64;
    let mut d = 0;
    while d < 4 {
        let (df, dr) = dirs[d];
        let mut f = f0 + df;
        let mut r = r0 + dr;
        while f >= 0 && f < 8 && r >= 0 && r < 8 {
            if mask_only {
                let nf = f + df;
                let nr = r + dr;
                if !(nf >= 0 && nf < 8 && nr >= 0 && nr < 8) {
                    break;
                }
            }
            let bit = 1u64 << (r * 8 + f);
            att |= bit;
            if occ & bit != 0 {
                break;
            }
            f += df;
            r += dr;
        }
        d += 1;
    }
    att
}

#[derive(Copy, Clone)]
struct Magic {
    mask: u64,
    magic: u64,
    offset: u32,
    shift: u32,
}

#[rustfmt::skip]
const ROOK_MAGICS: [u64; 64] = [
    0x0080008040002018, 0x0040100040002001, 0x09000d0010200040, 0x8080080010008004,
    0xa280080002340080, 0x2500050024000208, 0x0280010000800200, 0x1100144380220100,
    0xa92080048c204002, 0x0802804003200080, 0x0108802000100089, 0x8060800800801002,
    0xa002000822000410, 0x950a001002000824, 0x1202000408010200, 0x02950008408a0100,
    0x40a0a18000814000, 0x0080848020004011, 0x0800828010002000, 0x0500420010200a00,
    0x0008818004000802, 0x0000808004000200, 0x0000040001020810, 0x0081120000442081,
    0x0522400180002090, 0x2800200040401000, 0x402004a180100481, 0x0880420200200810,
    0x000a040080800800, 0x080a000404001020, 0x0000010400820810, 0x4000d08200004c09,
    0x0100804000800020, 0xcc01028026004200, 0x0081002001004010, 0x0000800800801000,
    0x0009800401802800, 0x0002000902000410, 0x0000180144001022, 0x00008100c6002884,
    0x1200800040008024, 0x2000200050044000, 0x0090882200420010, 0x6a1810200a020040,
    0x0480040008008080, 0x0206001108160014, 0xc010040200010100, 0x000001018046000c,
    0x00b0400880042080, 0x0040002010080220, 0x0020004228110100, 0x0150000804004140,
    0x0028008004000980, 0x0801000804000300, 0x2c80210208900400, 0x0000040130408200,
    0x4001409100258001, 0x0005004002883021, 0x019041e003001019, 0x8000200900041001,
    0x4021001002040801, 0x0011000400080201, 0x1600010210408804, 0x2010810084003042,
];
#[rustfmt::skip]
const BISHOP_MAGICS: [u64; 64] = [
    0x0032482800818200, 0x0819022820450000, 0x4242108204880008, 0x8044404080410224,
    0x1407104000080100, 0x1b01100210004000, 0x0b0c0888841010c1, 0x08a0108201104020,
    0x00003888654c0410, 0x0010220202520a00, 0x4003048400820001, 0x1007022082000002,
    0x3c22040420040a18, 0x3440508820080030, 0x1204208090082100, 0x0000930501012000,
    0x0010842002d00100, 0x0202000404484208, 0x0008000100410602, 0x0088000404200800,
    0xa004100202020232, 0x0004200100a01002, 0x0201000208020200, 0x2022010022020200,
    0x80100410100410b0, 0x3010704848011100, 0x2000380010048320, 0x8068080000202120,
    0x0001010080104000, 0x4808004120806000, 0x5000821000823008, 0x0004010000504224,
    0x0088044010040808, 0x0812022000032814, 0xa000280800110202, 0x2882200802010105,
    0x0508082400024100, 0x8001010200030800, 0x4001260e00019820, 0x0c02040308507180,
    0x0880884441009000, 0x20a84202a0011000, 0x00010410820c1000, 0x4000002018000108,
    0x0080091124004a00, 0x0409010302010700, 0x0088128802040040, 0x1801010408801100,
    0x0184010190110800, 0x0000404208210000, 0x0000120908880000, 0x9006180020884020,
    0x900000400488410a, 0x0410218401020100, 0x0004d00428008100, 0x0002021404008400,
    0x0911410150222026, 0x0300202088041040, 0x0100a06124122800, 0x001c042000420200,
    0x0004018208030400, 0x0044040405080200, 0x040820200402b680, 0x0204200411020410,
];

const fn build_magics(magics: &[u64; 64], dirs: &[(i32, i32); 4], base: usize) -> [Magic; 64] {
    let mut out = [Magic {
        mask: 0,
        magic: 0,
        offset: 0,
        shift: 0,
    }; 64];
    let mut offset = base;
    let mut sq = 0;
    while sq < 64 {
        let mask = slide(sq, 0, dirs, true);
        let bits = mask.count_ones();
        out[sq] = Magic {
            mask,
            magic: magics[sq],
            offset: offset as u32,
            shift: 64 - bits,
        };
        offset += 1usize << bits;
        sq += 1;
    }
    out
}

static ROOK_MAGIC: [Magic; 64] = build_magics(&ROOK_MAGICS, &ROOK_DIRS, 0);
static BISHOP_MAGIC: [Magic; 64] = build_magics(&BISHOP_MAGICS, &BISHOP_DIRS, ROOK_TABLE_SIZE);

const fn fill_table(
    t: &mut [u64; SLIDER_TABLE_SIZE],
    magics: &[Magic; 64],
    dirs: &[(i32, i32); 4],
) {
    let mut sq = 0;
    while sq < 64 {
        let m = magics[sq];
        // Carry-rippler enumeration of every subset of the mask.
        let mut sub = 0u64;
        loop {
            let idx = m.offset as usize + (sub.wrapping_mul(m.magic) >> m.shift) as usize;
            t[idx] = slide(sq, sub, dirs, false);
            sub = sub.wrapping_sub(m.mask) & m.mask;
            if sub == 0 {
                break;
            }
        }
        sq += 1;
    }
}

const fn build_slider_table() -> [u64; SLIDER_TABLE_SIZE] {
    let mut t = [0u64; SLIDER_TABLE_SIZE];
    fill_table(&mut t, &ROOK_MAGIC, &ROOK_DIRS);
    fill_table(&mut t, &BISHOP_MAGIC, &BISHOP_DIRS);
    t
}

#[allow(long_running_const_eval)]
static SLIDER_ATTACKS: [u64; SLIDER_TABLE_SIZE] = build_slider_table();

#[inline(always)]
fn magic_lookup(m: &Magic, occ: u64) -> u64 {
    let idx = m.offset as usize + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
    SLIDER_ATTACKS[idx]
}

/// Squares a bishop on `sq` attacks, given the occupied squares.
#[inline]
pub fn bishop_attacks(sq: u8, occupied: u64) -> u64 {
    magic_lookup(&BISHOP_MAGIC[sq as usize], occupied)
}

/// Squares a rook on `sq` attacks, given the occupied squares.
#[inline]
pub fn rook_attacks(sq: u8, occupied: u64) -> u64 {
    magic_lookup(&ROOK_MAGIC[sq as usize], occupied)
}

/// Squares a queen on `sq` attacks (bishop plus rook rays).
#[inline]
pub fn queen_attacks(sq: u8, occupied: u64) -> u64 {
    bishop_attacks(sq, occupied) | rook_attacks(sq, occupied)
}

#[inline]
pub fn pop_lsb(bits: &mut u64) -> u8 {
    let sq = bits.trailing_zeros() as u8;
    *bits &= *bits - 1;
    sq
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knight_and_king_tables() {
        assert_eq!(KNIGHT_ATTACKS[0].count_ones(), 2);
        assert_eq!(KING_ATTACKS[0].count_ones(), 3);
        assert_eq!(KNIGHT_ATTACKS[27].count_ones(), 8);
    }

    #[test]
    fn rook_on_empty_board_attacks_14_squares() {
        assert_eq!(rook_attacks(27, 0).count_ones(), 14);
        assert_eq!(bishop_attacks(27, 0).count_ones(), 13);
    }

    #[test]
    fn blockers_stop_sliders_and_are_included() {
        let occupied = (1u64 << 28) | (1u64 << 43);
        let attacks = rook_attacks(27, occupied);
        assert!(attacks & (1u64 << 28) != 0);
        assert!(attacks & (1u64 << 43) != 0);
        assert!(attacks & (1u64 << 29) == 0);
        assert!(attacks & (1u64 << 59) == 0);
    }

    #[test]
    fn pawn_attackers() {
        // A white pawn on e4 (28) attacks d5 (35) and f5 (37).
        assert_eq!(PAWN_ATTACKS_FROM[Color::White.index()][28], (1 << 35) | (1 << 37));
        assert_eq!(PAWN_ATTACKERS_OF[Color::White.index()][35], (1 << 28) | (1 << 26));
        assert_eq!(PAWN_ATTACKERS_OF[Color::Black.index()][35], 1 << 42 | 1 << 44);
    }

    fn slow_slider(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> u64 {
        let f0 = (sq % 8) as i32;
        let r0 = (sq / 8) as i32;
        let mut att = 0u64;
        for &(df, dr) in dirs {
            let mut f = f0 + df;
            let mut r = r0 + dr;
            while (0..8).contains(&f) && (0..8).contains(&r) {
                let bit = 1u64 << (r * 8 + f);
                att |= bit;
                if occ & bit != 0 {
                    break;
                }
                f += df;
                r += dr;
            }
        }
        att
    }

    #[test]
    fn slider_attacks_exhaustive_over_relevant_occupancies() {
        // Every subset of every square's relevant mask, plus noise on the
        // edge/irrelevant squares that the magic lookup must ignore.
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        for sq in 0..64 {
            for (magics, dirs, f) in [
                (&ROOK_MAGIC, ROOK_DIRS, rook_attacks as fn(u8, u64) -> u64),
                (&BISHOP_MAGIC, BISHOP_DIRS, bishop_attacks as fn(u8, u64) -> u64),
            ] {
                let mask = magics[sq].mask;
                let mut sub = 0u64;
                loop {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    for occ in [sub, sub | (rng & !mask), sub | !mask] {
                        assert_eq!(
                            f(sq as u8, occ),
                            slow_slider(sq, occ, &dirs),
                            "sq {sq} occ {occ:#x}"
                        );
                    }
                    sub = sub.wrapping_sub(mask) & mask;
                    if sub == 0 {
                        break;
                    }
                }
            }
        }
    }

    #[test]
    fn slider_attacks_match_reference_scan() {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..200_000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let occ = rng;
            let sq = (rng >> 32) as usize % 64;
            assert_eq!(
                bishop_attacks(sq as u8, occ),
                slow_slider(sq, occ, &[(1, 1), (-1, 1), (1, -1), (-1, -1)]),
                "bishop sq {sq} occ {occ:#x}"
            );
            assert_eq!(
                rook_attacks(sq as u8, occ),
                slow_slider(sq, occ, &[(0, 1), (1, 0), (0, -1), (-1, 0)]),
                "rook sq {sq} occ {occ:#x}"
            );
        }
    }
}
