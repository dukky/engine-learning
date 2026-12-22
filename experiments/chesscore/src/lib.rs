//! chesscore: the chess core under the MCTS engine and the experiments.
//!
//! Our own code: it began as the board, move generator and key code of
//! Rustduck, and the board was rebuilt in December 2026 for tree search. A
//! tree keeps one position per node, copies it to make a child and needs the
//! whole legal move list only once per expanded node, so a position is 80
//! bytes of bitboards (no mailbox, no undo record): making a move copies it.
pub mod bitboard;
pub(crate) mod emit;
pub(crate) mod fill;
pub mod hugemem;
pub mod movegen;
pub use movegen::{captured_kind, checking_flags, piece_codes, see, see_ge, threat_states, MoveList};
pub mod tt;

pub mod position;
pub use crate::Color as Side;
pub use position::Position;

#[cfg(test)]
use movegen::generate_pseudo_moves;
use movegen::{is_square_attacked, is_square_attacked_occ, parse_square};

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum Color {
    White,
    Black,
}

impl Color {
    #[inline(always)]
    pub fn opposite(self) -> Self {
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
pub struct Piece {
    pub color: Color,
    pub kind: PieceType,
}

#[derive(Copy, Clone, Eq, PartialEq)]
#[repr(transparent)]
pub struct Move(pub(crate) std::num::NonZeroU16);

impl Move {
    /// Pack a legal move into 15 bits plus a set high bit (so the
    /// `NonZeroU16` niche makes `Option<Move>` two bytes): from[0..6],
    /// to[6..12], kind[12..15] = normal / N,B,R,Q promotion / en passant /
    /// castle.
    #[inline(always)]
    pub fn new(from: u8, to: u8, promotion: Option<PieceType>, is_en_passant: bool, is_castle: bool) -> Self {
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

    #[cfg(test)]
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

/// Piece kinds by index.
pub const KINDS: [PieceType; 6] =
    [PieceType::Pawn, PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen, PieceType::King];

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

/// A chess position in 80 bytes: one bitboard per piece kind (both colours),
/// one per colour, the Zobrist key and the state bytes. `Copy`, so a tree node
/// can hold it and a move is made on a copy.
#[derive(Copy, Clone, Eq)]
#[repr(C)]
pub struct Board {
    /// Pawns, knights, bishops, rooks, queens, kings of both colours.
    pub(crate) kinds: [u64; 6],
    /// White's and Black's pieces.
    pub(crate) occ: [u64; 2],
    /// Zobrist key of the position, maintained by `make_move`.
    key: u64,
    halfmove_clock: u16,
    fullmove_number: u16,
    castling: u8,
    /// En passant square, or `NO_SQUARE`.
    ep: u8,
    pub side_to_move: Color,
}

const _: () = assert!(std::mem::size_of::<Board>() == 80);

/// The position before a move; `undo_move` puts it back.
#[derive(Copy, Clone)]
pub struct Undo(Board);

#[derive(Copy, Clone, Debug)]
pub(crate) struct LegalState {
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
    /// Same position and clocks. The key follows from the rest.
    fn eq(&self, other: &Self) -> bool {
        self.kinds == other.kinds
            && self.occ == other.occ
            && self.side_to_move == other.side_to_move
            && self.castling == other.castling
            && self.ep == other.ep
            && self.halfmove_clock == other.halfmove_clock
            && self.fullmove_number == other.fullmove_number
    }
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

impl Board {
    /// Castling rights: 1 = K, 2 = Q, 4 = k, 8 = q.
    pub fn castling_rights(&self) -> u8 {
        self.castling
    }

    pub fn new() -> Self {
        let mut b = Self::empty();
        b.set_startpos();
        b
    }

    fn empty() -> Self {
        Self {
            kinds: [0; 6],
            occ: [0; 2],
            key: 0,
            halfmove_clock: 0,
            fullmove_number: 1,
            castling: 0,
            ep: NO_SQUARE,
            side_to_move: Color::White,
        }
    }

    /// Bitboards by colour and kind.
    #[inline(always)]
    pub(crate) fn view(&self) -> bitboard::BoardBB {
        bitboard::BoardBB { pieces: self.pieces_by_color(), occ: self.occ }
    }

    /// Piece bitboards `[colour][kind]`.
    #[inline(always)]
    pub fn pieces_by_color(&self) -> [[u64; 6]; 2] {
        [self.kinds.map(|k| k & self.occ[0]), self.kinds.map(|k| k & self.occ[1])]
    }

    #[inline(always)]
    pub fn occ_all(&self) -> u64 {
        self.occ[0] | self.occ[1]
    }

    /// Kind index (0 pawn .. 5 king) of the piece on an occupied square.
    #[inline(always)]
    pub(crate) fn kind_on(&self, sq: u8) -> usize {
        let b = |k: usize| (self.kinds[k] >> sq) & 1;
        (b(1) + 2 * b(2) + 3 * b(3) + 4 * b(4) + 5 * b(5)) as usize
    }

    #[inline(always)]
    pub fn piece_on(&self, sq: u8) -> Option<Piece> {
        let bit = square_mask(sq);
        if self.occ_all() & bit == 0 {
            return None;
        }
        let color = if self.occ[0] & bit != 0 { Color::White } else { Color::Black };
        Some(Piece { color, kind: KINDS[self.kind_on(sq)] })
    }

    /// The en passant square, kept only when a pawn stands ready to capture.
    #[inline(always)]
    pub fn en_passant(&self) -> Option<u8> {
        (self.ep != NO_SQUARE).then_some(self.ep)
    }

    fn set_ep(&mut self, ep: Option<u8>) {
        self.ep = ep.unwrap_or(NO_SQUARE);
    }

    /// Put a piece on a square (replacing what stands there). FEN parsing only:
    /// the key is not updated.
    fn put(&mut self, sq: u8, p: Piece) {
        let bit = square_mask(sq);
        for b in self.kinds.iter_mut().chain(self.occ.iter_mut()) {
            *b &= !bit;
        }
        self.kinds[p.kind as usize] |= bit;
        self.occ[p.color as usize] |= bit;
    }

    pub fn set_startpos(&mut self) {
        self.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    }

    pub fn set_fen(&mut self, fen: &str) {
        *self = Self::empty();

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
                self.put((rank * 8 + file) as u8, Piece { color, kind });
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
            self.set_ep(parse_square(parts[3]));
        }

        if parts.len() >= 5 {
            self.halfmove_clock = parts[4].parse().unwrap_or(0);
        }
        if parts.len() >= 6 {
            self.fullmove_number = parts[5].parse().unwrap_or(1);
        }

        // Same rule as make_move: drop an en passant square no pawn can capture on.
        let capturer = self.side_to_move;
        self.set_ep(self.en_passant().filter(|&ep| {
            let pushed = if capturer == Color::White { ep.wrapping_sub(8) } else { ep + 8 };
            pushed < 64 && self.ep_capturable(pushed, capturer)
        }));
        self.key = tt::board_hash(self, tt::zobrist());
    }

    #[inline(always)]
    pub fn king_square(&self, color: Color) -> Option<u8> {
        let k = self.kinds[5] & self.occ[color as usize];
        (k != 0).then(|| k.trailing_zeros() as u8)
    }

    #[inline]
    fn is_in_check(&self, color: Color) -> bool {
        match self.king_square(color) {
            Some(ksq) => is_square_attacked(self, ksq, color.opposite()),
            None => false,
        }
    }

    /// Checkers and pins for `color`'s king, consumed by the fused legal
    /// generator. A pinned piece's legal targets are the one `pin_rays` entry
    /// containing it (king..pinner inclusive); `pinned` marks those pieces.
    #[inline(always)]
    pub(crate) fn legal_state(&self, color: Color) -> LegalState {
        let mut st = LegalState {
            check_count: 0,
            evasion_mask: u64::MAX,
            pinned: 0,
            pin_rays: [0; 8],
        };
        let Some(king_sq) = self.king_square(color) else {
            return st;
        };
        use crate::bitboard::{BETWEEN, EMPTY_BISHOP, EMPTY_ROOK, KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKERS};

        let c = color_index(color);
        let e = 1 - c;
        let bb = &self.view();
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
        // Enemy sliders on an empty-board line with the king: with nothing
        // between, a checker; with one own piece between, a pin.
        let mut snipers = (EMPTY_BISHOP[k] & diag) | (EMPTY_ROOK[k] & ortho);
        let mut slot = 0;
        while snipers != 0 {
            let s = snipers.trailing_zeros() as usize;
            snipers &= snipers - 1;
            let line = BETWEEN[k][s];
            let b = line & occ;
            if b == 0 {
                st.check_count += 1;
                st.evasion_mask = if st.check_count == 1 { line | (1u64 << s) | king_bit } else { 0 };
            } else if b & (b - 1) == 0 && b & own != 0 {
                st.pinned |= b;
                st.pin_rays[slot] = line | (1u64 << s) | king_bit;
                slot += 1;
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
        let bb = &self.view();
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
    #[inline(always)]
    pub fn ep_capturable(&self, pushed_to: u8, capturer: Color) -> bool {
        let bit = square_mask(pushed_to);
        let beside = ((bit << 1) & !0x0101_0101_0101_0101) | ((bit >> 1) & !0x8080_8080_8080_8080);
        self.kinds[0] & self.occ[capturer as usize] & beside != 0
    }

    /// Make a legal move. The returned record is the position before it.
    #[inline]
    pub fn make_move(&mut self, mv: Move) -> Undo {
        let before = *self;
        let zob = tt::zobrist();
        let (from, to) = (mv.from(), mv.to());
        let (from_bit, to_bit) = (square_mask(from), square_mask(to));
        let us = self.side_to_move as usize;
        let them = 1 - us;
        let kind = self.kind_on(from);
        let mut key = self.key ^ zob.side ^ zob.castling[self.castling as usize] ^ zob.ep[self.ep as usize];
        self.halfmove_clock += 1;

        if self.occ[them] & to_bit != 0 {
            let k = self.kind_on(to);
            self.kinds[k] ^= to_bit;
            self.occ[them] ^= to_bit;
            key ^= zob.piece[them * 6 + k][to as usize];
            self.halfmove_clock = 0;
        }

        self.kinds[kind] ^= from_bit | to_bit;
        self.occ[us] ^= from_bit | to_bit;
        key ^= zob.piece[us * 6 + kind][from as usize] ^ zob.piece[us * 6 + kind][to as usize];
        self.ep = NO_SQUARE;

        if kind == 0 {
            self.halfmove_clock = 0;
            if let Some(promo) = mv.promotion() {
                self.kinds[0] ^= to_bit;
                self.kinds[promo as usize] ^= to_bit;
                key ^= zob.piece[us * 6][to as usize] ^ zob.piece[us * 6 + promo as usize][to as usize];
            } else if mv.is_en_passant() {
                let cap = to ^ 8;
                self.kinds[0] ^= square_mask(cap);
                self.occ[them] ^= square_mask(cap);
                key ^= zob.piece[them * 6][cap as usize];
            } else if from ^ to == 16 && self.ep_capturable(to, self.side_to_move.opposite()) {
                // Only record the square when an enemy pawn stands beside the
                // pushed pawn: otherwise no capture is possible, and keeping it
                // would give the same position two hash keys (1.d4 .. 2.e4 vs
                // 1.e4 .. 2.d4) and hide repetitions and transpositions.
                self.ep = (from + to) / 2;
            }
        } else if mv.is_castle() {
            let (rf, rt) = if to & 7 == 6 { (to + 1, to - 1) } else { (to - 2, to + 1) };
            self.kinds[3] ^= square_mask(rf) | square_mask(rt);
            self.occ[us] ^= square_mask(rf) | square_mask(rt);
            key ^= zob.piece[us * 6 + 3][rf as usize] ^ zob.piece[us * 6 + 3][rt as usize];
        }

        // Castling rights: a king or rook leaving its home square, or a capture
        // on a rook's home square, removes the matching rights (one table lookup each).
        self.castling &= CASTLE_MASK[from as usize] & CASTLE_MASK[to as usize];
        self.key = key ^ zob.castling[self.castling as usize] ^ zob.ep[self.ep as usize];
        self.fullmove_number += us as u16;
        self.side_to_move = self.side_to_move.opposite();
        Undo(before)
    }

    /// Take back a move: `undo` is the whole earlier position.
    #[inline(always)]
    pub fn undo_move(&mut self, undo: Undo) {
        *self = undo.0;
    }

    /// Pawns whose en passant capture is legal. The pin and check masks cannot
    /// decide it (two pawns leave the rank), so the king is tested against the
    /// occupancy after the capture.
    #[inline(always)]
    pub(crate) fn ep_legal_sources(&self) -> u64 {
        if self.ep == NO_SQUARE {
            return 0;
        }
        self.ep_legal_sources_slow()
    }

    #[inline(never)]
    fn ep_legal_sources_slow(&self) -> u64 {
        let us = self.side_to_move as usize;
        let (ep_bit, cap_bit) = (square_mask(self.ep), square_mask(self.ep ^ 8));
        let mut from = bitboard::PAWN_ATTACKERS[us][self.ep as usize] & self.kinds[0] & self.occ[us];
        let Some(king) = self.king_square(self.side_to_move) else { return from };
        let mut legal = 0;
        while from != 0 {
            let bit = from & from.wrapping_neg();
            from ^= bit;
            let mut after = *self;
            after.kinds[0] ^= bit | cap_bit | ep_bit;
            after.occ[us] ^= bit | ep_bit;
            after.occ[1 - us] ^= cap_bit;
            if !is_square_attacked_occ(&after, king, self.side_to_move.opposite(), after.occ_all()) {
                legal |= bit;
            }
        }
        legal
    }

    /// `captures_only` is the quiescence move set: captures (with every
    /// promotion piece) plus non-capturing queen promotions.
    pub fn generate_legal_moves(&self, captures_only: bool, buf: &mut Vec<Move>) {
        let mut list = MoveList::new();
        movegen::generate(self, captures_only, &mut list);
        buf.clear();
        buf.extend_from_slice(&list);
    }

    #[cfg(test)]
    pub fn generate_legal_moves_reference(&self, captures_only: bool, buf: &mut Vec<Move>) {
        let side = self.side_to_move;
        let (check_count, evasion_mask, pin_masks) = self.legal_filter_state(side);
        generate_pseudo_moves(self, captures_only, buf);
        let enemy = side.opposite();
        // King destinations are tested with the king lifted off the board so
        // sliders x-ray through its origin square: no make/undo needed.
        let king_sq = self.king_square(side);
        let occ_no_king = match king_sq {
            Some(k) => self.occ_all() & !square_mask(k),
            None => self.occ_all(),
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
                let mut after = *self;
                after.make_move(mv);
                let legal = !after.is_in_check(side);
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
