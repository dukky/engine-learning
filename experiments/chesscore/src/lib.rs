//! chesscore: the shared chess core under our engines and experiments.
//! Board, hyper-optimised move generation, NNUE and handcrafted evaluation,
//! transposition table. No search and no UCI loop here: those live in the
//! engines built on top (see `README.md`).
mod bitboard;
mod eval;
mod evalcache;
mod eval_params;
mod hugemem;
mod movegen;
mod nnue;
mod psqt;
mod tt;

pub mod position;
pub use position::Position;
pub use crate::{Color as Side};

use std::cmp::Reverse;
use std::io::{self, BufRead, Write};
use std::thread;
use std::time::{Duration, Instant};

use eval::eval_for_side;
#[cfg(test)]
use movegen::{generate_pseudo_moves, is_square_attacked_occ};
use movegen::{generate_legal_moves_fused, in_bounds, is_square_attacked, piece_attacks, move_to_uci, parse_square, parse_uci_move};
use tt::{approx_child_hash, board_hash, child_hash, null_move_hash, score_from_tt, score_to_tt, Bound, TransTable, Zobrist};

const MATE_SCORE: i32 = 30_000;
const INF: i32 = 1_000_000;
const MAX_PLY: usize = 128;

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub(crate) enum BookStyle {
    Normal,
    Grinder,
    Chaos,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum Color {
    White,
    Black,
}

impl Color {
    fn opposite(self) -> Self {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

fn color_index(color: Color) -> usize {
    match color {
        Color::White => 0,
        Color::Black => 1,
    }
}

fn square_mask(sq: u8) -> u64 {
    1u64 << sq
}

/// Reference oracle for the ray masks `legal_filter_state` builds from the
/// bitboard ray tables.
#[cfg(test)]
fn ray_mask_inclusive(from: u8, to: u8) -> u64 {
    let ff = (from % 8) as i8;
    let fr = (from / 8) as i8;
    let tf = (to % 8) as i8;
    let tr = (to / 8) as i8;
    let df = tf - ff;
    let dr = tr - fr;

    let (step_f, step_r) = if df == 0 {
        (0, dr.signum())
    } else if dr == 0 {
        (df.signum(), 0)
    } else if df.abs() == dr.abs() {
        (df.signum(), dr.signum())
    } else {
        return 0;
    };

    let mut mask = 0u64;
    let mut f = ff;
    let mut r = fr;
    loop {
        let sq = (r as u8) * 8 + (f as u8);
        mask |= square_mask(sq);
        if f == tf && r == tr {
            break;
        }
        f += step_f;
        r += step_r;
    }
    mask
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum PieceType {
    Pawn,
    Knight,
    Bishop,
    Rook,
    Queen,
    King,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
struct Piece {
    color: Color,
    kind: PieceType,
}

#[derive(Copy, Clone, Eq, PartialEq)]
pub struct Move(pub(crate) std::num::NonZeroU16);

impl Move {
    /// Pack a legal move into 15 bits plus a set high bit (so the
    /// `NonZeroU16` niche makes `Option<Move>` two bytes): from[0..6],
    /// to[6..12], kind[12..15] = normal / N,B,R,Q promotion / en passant /
    /// castle.
    #[inline(always)]
    fn new(from: u8, to: u8, promotion: Option<PieceType>, is_en_passant: bool, is_castle: bool) -> Self {
        let kind: u16 = match promotion {
            Some(PieceType::Knight) => 1,
            Some(PieceType::Bishop) => 2,
            Some(PieceType::Rook) => 3,
            Some(PieceType::Queen) => 4,
            Some(PieceType::Pawn | PieceType::King) | None => {
                if is_en_passant { 5 } else if is_castle { 6 } else { 0 }
            }
        };
        let bits = 0x8000 | from as u16 | ((to as u16) << 6) | (kind << 12);
        // SAFETY: bit 15 is set, so the value is never zero.
        Move(unsafe { std::num::NonZeroU16::new_unchecked(bits) })
    }

    #[inline(always)]
    fn raw(self) -> u16 {
        self.0.get()
    }

    /// Rebuild from `raw()` output (or any bit pattern with bit 15 set).
    #[inline(always)]
    fn from_raw(bits: u16) -> Self {
        debug_assert!(bits & 0x8000 != 0);
        // SAFETY: bit 15 is set, so the value is never zero.
        Move(unsafe { std::num::NonZeroU16::new_unchecked(bits) })
    }

    #[inline(always)]
    pub fn from(self) -> u8 {
        (self.0.get() & 0x3f) as u8
    }

    #[inline(always)]
    pub fn to(self) -> u8 {
        ((self.0.get() >> 6) & 0x3f) as u8
    }

    #[inline(always)]
    pub fn promotion(self) -> Option<PieceType> {
        match (self.0.get() >> 12) & 7 {
            1 => Some(PieceType::Knight),
            2 => Some(PieceType::Bishop),
            3 => Some(PieceType::Rook),
            4 => Some(PieceType::Queen),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn is_en_passant(self) -> bool {
        ((self.0.get() >> 12) & 7) == 5
    }

    #[inline(always)]
    pub fn is_castle(self) -> bool {
        ((self.0.get() >> 12) & 7) == 6
    }
}

impl std::fmt::Debug for Move {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Move")
            .field("from", &self.from())
            .field("to", &self.to())
            .field("promotion", &self.promotion())
            .field("is_en_passant", &self.is_en_passant())
            .field("is_castle", &self.is_castle())
            .finish()
    }
}

/// `Option<Move>` relies on the `NonZeroU16` niche staying two bytes.
const _: () = assert!(std::mem::size_of::<Option<Move>>() == 2);

const NO_SQUARE: u8 = 64;

/// Castling-rights bits kept after a move from or to each square: a1, e1, h1,
/// a8, e8, h8 clear the rights tied to them (bits: 1 = K, 2 = Q, 4 = k, 8 = q).
const CASTLE_MASK: [u8; 64] = {
    let mut t = [0xFFu8; 64];
    t[0] = !2; // a1: white queenside
    t[4] = !(1 | 2); // e1: white king
    t[7] = !1; // h1: white kingside
    t[56] = !8; // a8: black queenside
    t[60] = !(4 | 8); // e8: black king
    t[63] = !4; // h8: black kingside
    t
};

#[derive(Copy, Clone, Debug)]

struct Undo {
    key: u64,
    captured: Option<Piece>,
    captured_sq: u8,
    castling: u8,
    en_passant: u8,
    halfmove_clock: u32,
    fullmove_number: u32,
    moved_piece: Piece,
}

const _: () = assert!(std::mem::size_of::<Undo>() == 24);

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct EvalAcc {
    mg: i32,
    eg: i32,
    phase: i32,
    npm: [i32; 2],
    queens: [i8; 2],
    bishops: [i8; 2],
}

/// Non-pawn material (`piece_value` for N/B/R/Q, 0 for P/K) and game
/// phase weight, indexed by `PieceType as usize`.
const ACC_NPM: [i32; 6] = [0, 320, 330, 500, 900, 0];
const ACC_PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];

impl EvalAcc {
    #[inline]
    fn apply(&mut self, sq: u8, p: Piece, sign: i32) {
        let k = p.kind as usize;
        let rel = if p.color == Color::White { sq } else { sq ^ 56 } as usize;
        let mg = psqt::PSQT_MG[k][rel];
        let eg = psqt::PSQT_EG[k][rel];
        let side_sign = if p.color == Color::White { sign } else { -sign };
        self.mg += side_sign * mg;
        self.eg += side_sign * eg;

        let c = color_index(p.color);
        self.npm[c] += sign * ACC_NPM[k];
        self.phase += sign * ACC_PHASE[k];
        self.queens[c] += sign as i8 * (p.kind == PieceType::Queen) as i8;
        self.bishops[c] += sign as i8 * (p.kind == PieceType::Bishop) as i8;
    }

    /// Same result as `apply(from, p, -1)` then `apply(to, p, 1)`: material
    /// and phase cancel, only the PSQT delta remains (exact integer sums).
    #[inline]
    fn shift(&mut self, from: u8, to: u8, p: Piece) {
        let k = p.kind as usize;
        let (f, t) = if p.color == Color::White {
            (from as usize, to as usize)
        } else {
            ((from ^ 56) as usize, (to ^ 56) as usize)
        };
        let dmg = psqt::PSQT_MG[k][t] - psqt::PSQT_MG[k][f];
        let deg = psqt::PSQT_EG[k][t] - psqt::PSQT_EG[k][f];
        if p.color == Color::White {
            self.mg += dmg;
            self.eg += deg;
        } else {
            self.mg -= dmg;
            self.eg -= deg;
        }
    }
}

#[cfg(test)]
mod eval_acc_tests {
    use super::*;

    const KINDS: [PieceType; 6] = [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ];

    #[test]
    fn tables_match_piece_value_and_phase() {
        for kind in KINDS {
            let minor_major = !matches!(kind, PieceType::Pawn | PieceType::King);
            let npm = if minor_major { piece_value(kind) } else { 0 };
            assert_eq!(ACC_NPM[kind as usize], npm);
            let phase = match kind {
                PieceType::Knight | PieceType::Bishop => 1,
                PieceType::Rook => 2,
                PieceType::Queen => 4,
                _ => 0,
            };
            assert_eq!(ACC_PHASE[kind as usize], phase);
        }
    }

    #[test]
    fn shift_equals_remove_then_add() {
        let base = EvalAcc { mg: 17, eg: -9, phase: 12, npm: [1000, 2000], queens: [1, 1], bishops: [2, 1] };
        for color in [Color::White, Color::Black] {
            for kind in KINDS {
                let p = Piece { color, kind };
                for from in 0..64u8 {
                    for to in 0..64u8 {
                        let mut a = base;
                        a.apply(from, p, -1);
                        a.apply(to, p, 1);
                        let mut b = base;
                        b.shift(from, to, p);
                        assert_eq!(a, b);
                    }
                }
            }
        }
    }
}

#[derive(Clone, Eq)]
struct Board {
    squares: [Option<Piece>; 64],
    side_to_move: Color,
    castling: u8,
    en_passant: Option<u8>,
    halfmove_clock: u32,
    fullmove_number: u32,
    white_king_sq: Option<u8>,
    black_king_sq: Option<u8>,
    eval_acc: EvalAcc,
    /// Zobrist key of the position, maintained by make/unmake.
    key: u64,
    /// True when the handcrafted accumulator is kept up to date (no NNUE attached).
    /// With NNUE attached the accumulator is not needed, so moves skip it.
    hce_live: bool,
    bb: bitboard::BoardBB,
    /// NNUE accumulator stack; `None` (the default) costs one branch per
    /// make/undo and leaves the HCE path untouched.
    nnue: Option<Box<nnue::NnueState>>,
}

#[derive(Copy, Clone, Debug)]
struct LegalState {
    check_count: usize,
    evasion_mask: u64,
    pinned: u64,
    pin_rays: [u64; 8],
}

impl LegalState {
    /// Legal destination mask for a non-king piece on `sq`.
    #[inline(always)]
    fn allowed(&self, sq: u8) -> u64 {
        let mut allowed = self.evasion_mask;
        let bit = square_mask(sq);
        if self.pinned & bit != 0 {
            for &r in &self.pin_rays {
                if r & bit != 0 {
                    allowed &= r;
                    break;
                }
            }
        }
        allowed
    }
}

impl PartialEq for Board {
    fn eq(&self, other: &Self) -> bool {
        self.squares == other.squares
            && self.side_to_move == other.side_to_move
            && self.castling == other.castling
            && self.en_passant == other.en_passant
            && self.halfmove_clock == other.halfmove_clock
            && self.fullmove_number == other.fullmove_number
            && self.white_king_sq == other.white_king_sq
            && self.black_king_sq == other.black_king_sq
    }
}

impl Board {
    fn new() -> Self {
        let mut b = Self {
            squares: [None; 64],
            side_to_move: Color::White,
            castling: 0,
            en_passant: None,
            halfmove_clock: 0,
            fullmove_number: 1,
            white_king_sq: None,
            black_king_sq: None,
            eval_acc: EvalAcc::default(),
            key: 0,
            hce_live: true,
            bb: bitboard::BoardBB::default(),
            nnue: None,
        };
        b.set_startpos();
        b
    }

    fn acc_add(&mut self, sq: u8, p: Piece) {
        if self.hce_live {
            self.eval_acc.apply(sq, p, 1);
        }
        self.bb.toggle(sq, p);
    }

    fn acc_remove(&mut self, sq: u8, p: Piece) {
        if self.hce_live {
            self.eval_acc.apply(sq, p, -1);
        }
        self.bb.toggle(sq, p);
    }

    /// `acc_remove(from, p)` + `acc_add(to, p)` in one step.
    #[inline]
    fn acc_shift(&mut self, from: u8, to: u8, p: Piece) {
        if self.hce_live {
            self.eval_acc.shift(from, to, p);
        }
        let bits = square_mask(from) | square_mask(to);
        let c = color_index(p.color);
        self.bb.pieces[c][p.kind as usize] ^= bits;
        self.bb.occ[c] ^= bits;
    }

    fn recompute_eval_acc(&self) -> EvalAcc {
        let mut acc = EvalAcc::default();
        for sq in 0..64u8 {
            if let Some(p) = self.squares[sq as usize] {
                acc.apply(sq, p, 1);
            }
        }
        acc
    }

    fn recompute_bb(&self) -> bitboard::BoardBB {
        let mut bb = bitboard::BoardBB::default();
        for sq in 0..64u8 {
            if let Some(p) = self.squares[sq as usize] {
                bb.toggle(sq, p);
            }
        }
        bb
    }

    fn set_startpos(&mut self) {
        self.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    }

    fn set_fen(&mut self, fen: &str) {
        self.squares = [None; 64];
        self.castling = 0;
        self.en_passant = None;
        self.halfmove_clock = 0;
        self.fullmove_number = 1;
        self.white_king_sq = None;
        self.black_king_sq = None;

        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            self.set_startpos();
            return;
        }

        let mut rank = 7_i32;
        let mut file = 0_i32;
        for ch in parts[0].chars() {
            if ch == '/' {
                rank -= 1;
                file = 0;
                continue;
            }
            if ch.is_ascii_digit() {
                file += ch.to_digit(10).unwrap_or(0) as i32;
                continue;
            }
            let color = if ch.is_ascii_uppercase() {
                Color::White
            } else {
                Color::Black
            };
            let kind = match ch.to_ascii_lowercase() {
                'p' => PieceType::Pawn,
                'n' => PieceType::Knight,
                'b' => PieceType::Bishop,
                'r' => PieceType::Rook,
                'q' => PieceType::Queen,
                'k' => PieceType::King,
                _ => continue,
            };
            if rank >= 0 && rank < 8 && file >= 0 && file < 8 {
                let sq = (rank * 8 + file) as usize;
                self.squares[sq] = Some(Piece { color, kind });
                if kind == PieceType::King {
                    if color == Color::White {
                        self.white_king_sq = Some(sq as u8);
                    } else {
                        self.black_king_sq = Some(sq as u8);
                    }
                }
            }
            file += 1;
        }

        self.side_to_move = if parts[1] == "w" {
            Color::White
        } else {
            Color::Black
        };

        if parts[2].contains('K') {
            self.castling |= 1;
        }
        if parts[2].contains('Q') {
            self.castling |= 2;
        }
        if parts[2].contains('k') {
            self.castling |= 4;
        }
        if parts[2].contains('q') {
            self.castling |= 8;
        }

        if parts[3] != "-" {
            self.en_passant = parse_square(parts[3]);
        }

        if parts.len() >= 5 {
            self.halfmove_clock = parts[4].parse().unwrap_or(0);
        }
        if parts.len() >= 6 {
            self.fullmove_number = parts[5].parse().unwrap_or(1);
        }

        self.eval_acc = self.recompute_eval_acc();
        self.bb = self.recompute_bb();
        // Same rule as make_move: drop an en passant square no pawn can capture on.
        let capturer = self.side_to_move;
        self.en_passant = self.en_passant.filter(|&ep| {
            let pushed = if capturer == Color::White { ep.wrapping_sub(8) } else { ep + 8 };
            pushed < 64 && self.ep_capturable(pushed, capturer)
        });
        if let Some(mut st) = self.nnue.take() {
            st.refresh(self);
            self.nnue = Some(st);
        }
        self.key = tt::board_hash(self, tt::zobrist());
    }

    /// Attach (refreshing from scratch) or detach the NNUE accumulators.
    fn attach_nnue(&mut self, net: Option<std::sync::Arc<nnue::Network>>) {
        self.hce_live = net.is_none();
        if self.hce_live {
            self.eval_acc = self.recompute_eval_acc();
        }
        self.nnue = net.map(|n| Box::new(nnue::NnueState::new(n, self)));
    }

    fn king_square(&self, color: Color) -> Option<u8> {
        match color {
            Color::White => self.white_king_sq,
            Color::Black => self.black_king_sq,
        }
    }

    fn is_in_check(&self, color: Color) -> bool {
        if let Some(ksq) = self.king_square(color) {
            is_square_attacked(self, ksq, color.opposite())
        } else {
            false
        }
    }

    /// Checkers and pins for `color`'s king, consumed by the fused legal
    /// generator. A pinned piece's legal targets are the one `pin_rays` entry
    /// containing it (king..pinner inclusive); `pinned` marks those pieces.
    #[inline(always)]
    fn legal_state(&self, color: Color) -> LegalState {
        let mut st = LegalState {
            check_count: 0,
            evasion_mask: u64::MAX,
            pinned: 0,
            pin_rays: [0; 8],
        };
        let Some(king_sq) = self.king_square(color) else {
            return st;
        };
        use crate::bitboard::{DIAG_RAYS, KING_ATTACKS, KNIGHT_ATTACKS, ORTHO_RAYS, PAWN_ATTACKERS};

        let c = color_index(color);
        let e = 1 - c;
        let bb = &self.bb;
        let k = king_sq as usize;
        let king_bit = square_mask(king_sq);
        let own = bb.occ[c];
        let occ = own | bb.occ[e];

        let mut leapers = (PAWN_ATTACKERS[e][k] & bb.pieces[e][0])
            | (KNIGHT_ATTACKS[k] & bb.pieces[e][1])
            | (KING_ATTACKS[k] & bb.pieces[e][5]);
        while leapers != 0 {
            let sq = leapers.trailing_zeros() as u8;
            leapers &= leapers - 1;
            st.check_count += 1;
            st.evasion_mask = if st.check_count == 1 { square_mask(sq) } else { 0 };
        }

        let diag = bb.pieces[e][2] | bb.pieces[e][4];
        let ortho = bb.pieces[e][3] | bb.pieces[e][4];
        for (slot_base, rays, sliders) in [(0usize, &DIAG_RAYS, diag), (4usize, &ORTHO_RAYS, ortho)] {
            if sliders == 0 {
                continue;
            }
            for d in 0..4 {
                let ray = rays[d][k];
                if ray & sliders == 0 {
                    continue;
                }
                let first_of = |b: u64| -> usize {
                    if d < 2 {
                        b.trailing_zeros() as usize
                    } else {
                        63 - b.leading_zeros() as usize
                    }
                };
                let blockers = ray & occ;
                let b1 = first_of(blockers);
                let b1_bit = 1u64 << b1;
                if b1_bit & own == 0 {
                    if b1_bit & sliders != 0 {
                        st.check_count += 1;
                        st.evasion_mask = if st.check_count == 1 {
                            (ray & !rays[d][b1]) | king_bit
                        } else {
                            0
                        };
                    }
                    continue;
                }
                let rest = blockers & rays[d][b1];
                if rest == 0 {
                    continue;
                }
                let b2 = first_of(rest);
                if (1u64 << b2) & sliders != 0 {
                    st.pinned |= b1_bit;
                    st.pin_rays[slot_base + d] = (ray & !rays[d][b2]) | king_bit;
                }
            }
        }

        st
    }

    #[cfg(test)]
    fn legal_filter_state(&self, color: Color) -> (usize, u64, [u64; 64]) {
        let mut pin_masks = [u64::MAX; 64];
        let mut check_count = 0usize;
        let mut evasion_mask = u64::MAX;
        let Some(king_sq) = self.king_square(color) else {
            return (check_count, evasion_mask, pin_masks);
        };
        use crate::bitboard::{DIAG_RAYS, KING_ATTACKS, KNIGHT_ATTACKS, ORTHO_RAYS, PAWN_ATTACKERS};

        let c = color_index(color);
        let e = 1 - c;
        let bb = &self.bb;
        let k = king_sq as usize;
        let king_bit = square_mask(king_sq);
        let own = bb.occ[c];
        let occ = own | bb.occ[e];

        // Leaper checkers: the evasion target is the checker's square.
        let mut leapers = (PAWN_ATTACKERS[e][k] & bb.pieces[e][0])
            | (KNIGHT_ATTACKS[k] & bb.pieces[e][1])
            | (KING_ATTACKS[k] & bb.pieces[e][5]);
        while leapers != 0 {
            let sq = leapers.trailing_zeros() as u8;
            leapers &= leapers - 1;
            check_count += 1;
            evasion_mask = if check_count == 1 { square_mask(sq) } else { 0 };
        }

        // Sliders: walk each of the 8 rays from the king. The first piece is
        // either an enemy checker or an own piece that may be pinned by the
        // second piece. Masks run king..slider inclusive (ray_mask_inclusive).
        let diag = bb.pieces[e][2] | bb.pieces[e][4];
        let ortho = bb.pieces[e][3] | bb.pieces[e][4];
        for (rays, sliders) in [(&DIAG_RAYS, diag), (&ORTHO_RAYS, ortho)] {
            if sliders == 0 {
                continue;
            }
            for d in 0..4 {
                let ray = rays[d][k];
                if ray & sliders == 0 {
                    continue;
                }
                let first_of = |b: u64| -> usize {
                    if d < 2 {
                        b.trailing_zeros() as usize
                    } else {
                        63 - b.leading_zeros() as usize
                    }
                };
                let blockers = ray & occ;
                let b1 = first_of(blockers);
                let b1_bit = 1u64 << b1;
                if b1_bit & own == 0 {
                    if b1_bit & sliders != 0 {
                        check_count += 1;
                        evasion_mask = if check_count == 1 {
                            (ray & !rays[d][b1]) | king_bit
                        } else {
                            0
                        };
                    }
                    continue;
                }
                let rest = blockers & rays[d][b1];
                if rest == 0 {
                    continue;
                }
                let b2 = first_of(rest);
                if (1u64 << b2) & sliders != 0 {
                    pin_masks[b1] = (ray & !rays[d][b2]) | king_bit;
                }
            }
        }

        (check_count, evasion_mask, pin_masks)
    }

    /// Whether a `capturer` pawn stands beside the pawn just double-pushed to `pushed_to`.
    fn ep_capturable(&self, pushed_to: u8, capturer: Color) -> bool {
        let file = pushed_to % 8;
        let mut beside = 0u64;
        if file > 0 {
            beside |= 1u64 << (pushed_to - 1);
        }
        if file < 7 {
            beside |= 1u64 << (pushed_to + 1);
        }
        self.bb.pieces[color_index(capturer)][0] & beside != 0
    }

    fn make_move(&mut self, mv: Move) -> Undo {
        if let Some(mut st) = self.nnue.take() {
            st.push_move(self, mv);
            self.nnue = Some(st);
        }
        let zob = tt::zobrist();
        let old_key = self.key;
        let mut key = old_key ^ zob.side ^ zob.castling[self.castling as usize];
        if let Some(ep) = self.en_passant {
            key ^= zob.ep_file[(ep % 8) as usize];
        }
        let moving_piece = self.squares[mv.from() as usize].unwrap();
        key ^= zob.piece[tt::piece_index(moving_piece)][mv.from() as usize];
        let mut captured = self.squares[mv.to() as usize];
        let mut captured_sq = if captured.is_some() { mv.to() } else { NO_SQUARE };

        let undo = Undo {
            key: old_key,
            captured,
            captured_sq,
            castling: self.castling,
            en_passant: self.en_passant.unwrap_or(NO_SQUARE),
            halfmove_clock: self.halfmove_clock,
            fullmove_number: self.fullmove_number,
            moved_piece: moving_piece,
        };

        if moving_piece.kind == PieceType::Pawn || captured.is_some() {
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock += 1;
        }

        self.squares[mv.from() as usize] = None;

        if mv.is_en_passant() {
            let cap_sq = if moving_piece.color == Color::White {
                mv.to() - 8
            } else {
                mv.to() + 8
            };
            captured = self.squares[cap_sq as usize];
            captured_sq = cap_sq;
            if let Some(cp) = captured {
                self.acc_remove(cap_sq, cp);
                key ^= zob.piece[tt::piece_index(cp)][cap_sq as usize];
            }
            self.squares[cap_sq as usize] = None;
        } else if let Some(cp) = captured {
            self.acc_remove(mv.to(), cp);
            key ^= zob.piece[tt::piece_index(cp)][mv.to() as usize];
        }

        let mut placed = moving_piece;
        if let Some(promo) = mv.promotion() {
            placed.kind = promo;
            self.acc_remove(mv.from(), moving_piece);
            self.acc_add(mv.to(), placed);
        } else {
            self.acc_shift(mv.from(), mv.to(), moving_piece);
        }
        key ^= zob.piece[tt::piece_index(placed)][mv.to() as usize];
        self.squares[mv.to() as usize] = Some(placed);
        if moving_piece.kind == PieceType::King {
            if moving_piece.color == Color::White {
                self.white_king_sq = Some(mv.to());
            } else {
                self.black_king_sq = Some(mv.to());
            }
        }

        if mv.is_castle() {
            let rook_shift = match mv.to() {
                6 => Some((7u8, 5u8, Color::White)),
                2 => Some((0, 3, Color::White)),
                62 => Some((63, 61, Color::Black)),
                58 => Some((56, 59, Color::Black)),
                _ => None,
            };
            if let Some((rook_from, rook_to, rook_color)) = rook_shift {
                let rook = Piece {
                    color: rook_color,
                    kind: PieceType::Rook,
                };
                self.squares[rook_from as usize] = None;
                key ^= zob.piece[tt::piece_index(rook)][rook_from as usize] ^ zob.piece[tt::piece_index(rook)][rook_to as usize];
                self.squares[rook_to as usize] = Some(rook);
                self.acc_shift(rook_from, rook_to, rook);
            }
        }

        self.en_passant = None;
        if moving_piece.kind == PieceType::Pawn {
            let from_rank = mv.from() / 8;
            let to_rank = mv.to() / 8;
            // Only record the square when an enemy pawn stands beside the
            // pushed pawn: otherwise no capture is possible, and keeping it
            // would give the same position two hash keys (1.d4 .. 2.e4 vs
            // 1.e4 .. 2.d4) and hide repetitions and transpositions.
            let double = (moving_piece.color == Color::White && from_rank == 1 && to_rank == 3)
                || (moving_piece.color == Color::Black && from_rank == 6 && to_rank == 4);
            if double && self.ep_capturable(mv.to(), moving_piece.color.opposite()) {
                self.en_passant = Some((mv.from() + mv.to()) / 2);
            }
        }

        // Castling rights: a king or rook leaving its home square, or a capture
        // on a rook's home square, removes the matching rights (one table lookup each).
        self.castling &= CASTLE_MASK[mv.from() as usize] & CASTLE_MASK[mv.to() as usize];

        key ^= zob.castling[self.castling as usize];
        if let Some(ep) = self.en_passant {
            key ^= zob.ep_file[(ep % 8) as usize];
        }
        self.key = key;

        if self.side_to_move == Color::Black {
            self.fullmove_number += 1;
        }
        self.side_to_move = self.side_to_move.opposite();

        Undo {
            captured,
            captured_sq,
            ..undo
        }
    }

    fn undo_move(&mut self, mv: Move, undo: Undo) {
        if let Some(st) = self.nnue.as_mut() {
            st.pop();
        }
        self.key = undo.key;
        self.side_to_move = self.side_to_move.opposite();
        self.castling = undo.castling;
        self.en_passant = if undo.en_passant == NO_SQUARE { None } else { Some(undo.en_passant) };
        self.halfmove_clock = undo.halfmove_clock;
        self.fullmove_number = undo.fullmove_number;

        if let Some(promo) = mv.promotion() {
            let mut placed = undo.moved_piece;
            placed.kind = promo;
            self.acc_remove(mv.to(), placed);
            self.acc_add(mv.from(), undo.moved_piece);
        } else {
            self.acc_shift(mv.to(), mv.from(), undo.moved_piece);
        }

        self.squares[mv.to() as usize] = None;
        self.squares[mv.from() as usize] = Some(undo.moved_piece);
        if undo.moved_piece.kind == PieceType::King {
            if undo.moved_piece.color == Color::White {
                self.white_king_sq = Some(mv.from());
            } else {
                self.black_king_sq = Some(mv.from());
            }
        }

        if mv.is_castle() {
            let rook_shift = match mv.to() {
                6 => Some((7u8, 5u8, Color::White)),
                2 => Some((0, 3, Color::White)),
                62 => Some((63, 61, Color::Black)),
                58 => Some((56, 59, Color::Black)),
                _ => None,
            };
            if let Some((rook_from, rook_to, rook_color)) = rook_shift {
                let rook = Piece {
                    color: rook_color,
                    kind: PieceType::Rook,
                };
                self.squares[rook_to as usize] = None;
                self.squares[rook_from as usize] = Some(rook);
                self.acc_shift(rook_to, rook_from, rook);
            }
        }

        if let Some(cp) = undo.captured {
            if undo.captured_sq != NO_SQUARE {
                self.squares[undo.captured_sq as usize] = Some(cp);
                self.acc_add(undo.captured_sq, cp);
            }
        }
    }

    /// `captures_only` is the quiescence move set: captures (with every
    /// promotion piece) plus non-capturing queen promotions.
    fn generate_legal_moves(&mut self, captures_only: bool, buf: &mut Vec<Move>) {
        let side = self.side_to_move;
        let st = self.legal_state(side);
        // En passant is the one case the pin/check masks cannot decide
        // (both pawns leave the rank), so it keeps the make/undo test, run
        // up front for the at most two candidate pawns.
        let mut ep_legal_from = 0u64;
        if let Some(ep) = self.en_passant {
            use crate::bitboard::PAWN_ATTACKERS;
            let c = color_index(side);
            let ep_bit = square_mask(ep);
            let mut pawns = self.bb.pieces[c][0];
            while pawns != 0 {
                let sq = pawns.trailing_zeros() as u8;
                pawns &= pawns - 1;
                if PAWN_ATTACKERS[1 - c][sq as usize] & ep_bit != 0 {
                    let mv = Move::new(sq, ep, None, true, false);
                    let undo = self.make_move(mv);
                    let legal = !self.is_in_check(side);
                    self.undo_move(mv, undo);
                    if legal {
                        ep_legal_from |= square_mask(sq);
                    }
                }
            }
        }
        generate_legal_moves_fused(self, captures_only, &st, ep_legal_from, buf);
    }

    #[cfg(test)]
    fn generate_legal_moves_reference(&mut self, captures_only: bool, buf: &mut Vec<Move>) {
        let side = self.side_to_move;
        let (check_count, evasion_mask, pin_masks) = self.legal_filter_state(side);
        generate_pseudo_moves(self, captures_only, buf);
        let enemy = side.opposite();
        // King destinations are tested with the king lifted off the board so
        // sliders x-ray through its origin square: no make/undo needed.
        let king_sq = self.king_square(side);
        let occ_no_king = match king_sq {
            Some(k) => self.bb.occ_all() & !square_mask(k),
            None => self.bb.occ_all(),
        };
        // Filter in-place: write index tracks legal moves kept
        let mut write = 0usize;
        for read in 0..buf.len() {
            let mv = buf[read];
            if Some(mv.from()) == king_sq {
                if is_square_attacked_occ(self, mv.to(), enemy, occ_no_king) {
                    continue;
                }
            } else if mv.is_en_passant() {
                let undo = self.make_move(mv);
                let legal = !self.is_in_check(side);
                self.undo_move(mv, undo);
                if !legal {
                    continue;
                }
            } else {
                if check_count >= 2 {
                    continue;
                }
                if check_count == 1 && (evasion_mask & square_mask(mv.to())) == 0 {
                    continue;
                }
                let pin_mask = pin_masks[mv.from() as usize];
                if pin_mask != u64::MAX && (pin_mask & square_mask(mv.to())) == 0 {
                    continue;
                }
            }
            buf[write] = mv;
            write += 1;
        }
        buf.truncate(write);
    }
}


/// The default net (`net/nnue.bin`), embedded so the NNUE evaluation works
/// out of the box. Copy the file from the Rustduck repo (see README).
pub(crate) const EMBEDDED_NET: &[u8] = include_bytes!("../net/nnue.bin");

/// Non-pawn material value used by the evaluation (N/B/R/Q; P and K are 0 here).
pub(crate) fn piece_value(kind: PieceType) -> i32 {
    match kind {
        PieceType::Pawn => 100,
        PieceType::Knight => 320,
        PieceType::Bishop => 330,
        PieceType::Rook => 500,
        PieceType::Queen => 900,
        PieceType::King => 20_000,
    }
}

/// Environment lookup with the engine's `RUSTDUCK_` / `RUSTFISH_` prefixes.
pub(crate) fn env_var(name: &str) -> Result<String, std::env::VarError> {
    std::env::var(format!("RUSTDUCK_{name}")).or_else(|_| std::env::var(format!("RUSTFISH_{name}")))
}

/// Fixed positions for consistency checks (from the engine's bench list).
pub(crate) const BENCH_FENS: [&str; 13] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bq1rk1/pppn1ppp/3bpn2/3p4/2PP4/2N1PN2/PPQ2PPP/R1B1KB1R w KQ - 2 8",
    "r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3pk1/4P1p1/5P2/8 w - - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1 b - - 2 15",
    "6k1/6p1/6Pp/ppp5/3pn2P/1P3K2/1PP2P2/8 b - - 0 1",
    "8/8/8/8/5kp1/P7/8/1K1N4 w - - 0 80",
];
