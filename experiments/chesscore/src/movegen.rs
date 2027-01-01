use super::*;
use crate::fill::pawn_attacks;

#[cfg(test)]
pub(crate) fn generate_pseudo_moves(board: &Board, captures_only: bool, moves: &mut Vec<Move>) {
    use crate::bitboard::{
        bishop_attacks, rook_attacks, KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKERS,
    };

    moves.clear();

    let us = board.side_to_move;
    let c = color_index(us);
    let them_idx = 1 - c;
    let bb = &board.view();
    let own = bb.occ[c];
    let them = bb.occ[them_idx];
    let occ = own | them;
    let target_mask = if captures_only { them } else { !own };

    let push_move = |moves: &mut Vec<Move>, from: u8, to: u8| {
        moves.push(Move::new(from, to, None, false, false));
    };
    let push_promos = |moves: &mut Vec<Move>, from: u8, to: u8| {
        for promo in [
            PieceType::Queen,
            PieceType::Rook,
            PieceType::Bishop,
            PieceType::Knight,
        ] {
            moves.push(Move::new(from, to, Some(promo), false, false));
        }
    };

    let ep_bit = board.en_passant().map(|e| 1u64 << e).unwrap_or(0);
    let promo_from_rank: u8 = if us == Color::White { 6 } else { 1 };
    let start_rank: u8 = if us == Color::White { 1 } else { 6 };

    let mut pawns = bb.pieces[c][0];
    while pawns != 0 {
        let sq = pawns.trailing_zeros() as u8;
        pawns &= pawns - 1;
        let r = sq / 8;
        let is_promo = r == promo_from_rank;

        if !captures_only {
            let one = if us == Color::White { sq + 8 } else { sq - 8 };
            if occ & (1u64 << one) == 0 {
                if is_promo {
                    push_promos(moves, sq, one);
                } else {
                    push_move(moves, sq, one);
                    if r == start_rank {
                        let two = if us == Color::White { sq + 16 } else { sq - 16 };
                        if occ & (1u64 << two) == 0 {
                            push_move(moves, sq, two);
                        }
                    }
                }
            }
        } else if is_promo {
            let one = if us == Color::White { sq + 8 } else { sq - 8 };
            if occ & (1u64 << one) == 0 {
                moves.push(Move::new(sq, one, Some(PieceType::Queen), false, false));
            }
        }

        // A pawn's attack squares equal the enemy pawn-attacker set of its
        // own square (mirrored table).
        let attacks = PAWN_ATTACKERS[them_idx][sq as usize];
        let mut caps = attacks & them;
        while caps != 0 {
            let to = caps.trailing_zeros() as u8;
            caps &= caps - 1;
            if is_promo {
                push_promos(moves, sq, to);
            } else {
                push_move(moves, sq, to);
            }
        }
        if attacks & ep_bit != 0 {
            moves.push(Move::new(sq, ep_bit.trailing_zeros() as u8, None, true, false));
        }
    }

    let mut knights = bb.pieces[c][1];
    while knights != 0 {
        let sq = knights.trailing_zeros() as u8;
        knights &= knights - 1;
        let mut targets = KNIGHT_ATTACKS[sq as usize] & target_mask;
        while targets != 0 {
            let to = targets.trailing_zeros() as u8;
            targets &= targets - 1;
            push_move(moves, sq, to);
        }
    }

    for kind in [PieceType::Bishop, PieceType::Rook, PieceType::Queen] {
        let mut sliders = bb.pieces[c][crate::bitboard::kind_index(kind)];
        while sliders != 0 {
            let sq = sliders.trailing_zeros() as u8;
            sliders &= sliders - 1;
            let attacks = match kind {
                PieceType::Bishop => bishop_attacks(sq as usize, occ),
                PieceType::Rook => rook_attacks(sq as usize, occ),
                _ => bishop_attacks(sq as usize, occ) | rook_attacks(sq as usize, occ),
            };
            let mut targets = attacks & target_mask;
            while targets != 0 {
                let to = targets.trailing_zeros() as u8;
                targets &= targets - 1;
                push_move(moves, sq, to);
            }
        }
    }

    let kings = bb.pieces[c][5];
    if kings != 0 {
        let sq = kings.trailing_zeros() as u8;
        let mut targets = KING_ATTACKS[sq as usize] & target_mask;
        while targets != 0 {
            let to = targets.trailing_zeros() as u8;
            targets &= targets - 1;
            push_move(moves, sq, to);
        }

        if !captures_only {
            if us == Color::White && sq == 4 {
                if board.castling & 1 != 0
                    && board.piece_on(7)
                        == Some(Piece {
                            color: Color::White,
                            kind: PieceType::Rook,
                        })
                    && board.piece_on(5).is_none()
                    && board.piece_on(6).is_none()
                    && !is_square_attacked(board, 4, Color::Black)
                    && !is_square_attacked(board, 5, Color::Black)
                    && !is_square_attacked(board, 6, Color::Black)
                {
                    moves.push(Move::new(4, 6, None, false, true));
                }
                if board.castling & 2 != 0
                    && board.piece_on(0)
                        == Some(Piece {
                            color: Color::White,
                            kind: PieceType::Rook,
                        })
                    && board.piece_on(3).is_none()
                    && board.piece_on(2).is_none()
                    && board.piece_on(1).is_none()
                    && !is_square_attacked(board, 4, Color::Black)
                    && !is_square_attacked(board, 3, Color::Black)
                    && !is_square_attacked(board, 2, Color::Black)
                {
                    moves.push(Move::new(4, 2, None, false, true));
                }
            }
            if us == Color::Black && sq == 60 {
                if board.castling & 4 != 0
                    && board.piece_on(63)
                        == Some(Piece {
                            color: Color::Black,
                            kind: PieceType::Rook,
                        })
                    && board.piece_on(61).is_none()
                    && board.piece_on(62).is_none()
                    && !is_square_attacked(board, 60, Color::White)
                    && !is_square_attacked(board, 61, Color::White)
                    && !is_square_attacked(board, 62, Color::White)
                {
                    moves.push(Move::new(60, 62, None, false, true));
                }
                if board.castling & 8 != 0
                    && board.piece_on(56)
                        == Some(Piece {
                            color: Color::Black,
                            kind: PieceType::Rook,
                        })
                    && board.piece_on(59).is_none()
                    && board.piece_on(58).is_none()
                    && board.piece_on(57).is_none()
                    && !is_square_attacked(board, 60, Color::White)
                    && !is_square_attacked(board, 59, Color::White)
                    && !is_square_attacked(board, 58, Color::White)
                {
                    moves.push(Move::new(60, 58, None, false, true));
                }
            }
        }
    }
}

/// Upper bound on the legal moves of a position (218 is the known maximum).
const MAX_LEGAL_MOVES: usize = 256;

/// A list of legal moves on the stack: no allocation and no initialisation.
pub struct MoveList {
    len: usize,
    buf: [std::mem::MaybeUninit<Move>; MAX_LEGAL_MOVES],
}

impl MoveList {
    #[inline(always)]
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        MoveList { len: 0, buf: [const { std::mem::MaybeUninit::uninit() }; MAX_LEGAL_MOVES] }
    }
}

impl std::ops::Deref for MoveList {
    type Target = [Move];
    #[inline(always)]
    fn deref(&self) -> &[Move] {
        // SAFETY: the generator initialised the first `len` moves (`generate`
        // is the only writer of `len`).
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr() as *const Move, self.len) }
    }
}

impl MoveList {
    #[inline(always)]
    fn push(&mut self, mv: Move) {
        self.buf[self.len].write(mv);
        self.len += 1;
    }

    /// One move from `from` to each square of `targets`, in square order.
    #[inline(always)]
    fn push_all(&mut self, from: u8, mut targets: u64) {
        while targets != 0 {
            let to = targets.trailing_zeros() as u8;
            targets &= targets - 1;
            self.push(Move::new(from, to, None, false, false));
        }
    }

    #[inline(always)]
    fn push_promotions(&mut self, from: u8, to: u8) {
        for kind in [PieceType::Queen, PieceType::Rook, PieceType::Bishop, PieceType::Knight] {
            self.push(Move::new(from, to, Some(kind), false, false));
        }
    }
}

/// Legal pawn moves, pawn by pawn in square order: push, double push,
/// captures, en passant.
#[inline(always)]
fn gen_pawns(board: &Board, captures_only: bool, st: &LegalState, moves: &mut MoveList) {
    use crate::bitboard::PAWN_ATTACKERS;

    let us = board.side_to_move;
    let white = us == Color::White;
    let them = board.occ[us.opposite() as usize];
    let empty = !board.occ_all();
    let promo_rank = if white { 0xffu64 << 48 } else { 0xffu64 << 8 };
    let third_rank = if white { 0xffu64 << 16 } else { 0xffu64 << 40 };
    let forward = |b: u64| if white { b << 8 } else { b >> 8 };
    let en_passant = board.ep_legal_sources();

    let mut pawns = board.kinds[0] & board.occ[us as usize];
    if captures_only {
        // pawns with something to capture, on the last rank before promotion, or taking en passant
        pawns &= pawn_attacks(them, us.opposite()) | promo_rank | en_passant;
    }
    while pawns != 0 {
        let sq = pawns.trailing_zeros() as u8;
        let bit = 1u64 << sq;
        pawns &= pawns - 1;
        // Double check: only the king moves (and en passant, tested on its own).
        let allowed = if st.check_count < 2 { st.allowed(sq) } else { 0 };
        let one = forward(bit) & empty;
        let captures = PAWN_ATTACKERS[us.opposite() as usize][sq as usize] & them & allowed;
        if bit & promo_rank != 0 {
            if one & allowed != 0 {
                let to = one.trailing_zeros() as u8;
                if captures_only {
                    // Quiescence set: a quiet promotion to a queen only.
                    moves.push(Move::new(sq, to, Some(PieceType::Queen), false, false));
                } else {
                    moves.push_promotions(sq, to);
                }
            }
            let mut targets = captures;
            while targets != 0 {
                moves.push_promotions(sq, targets.trailing_zeros() as u8);
                targets &= targets - 1;
            }
        } else {
            if !captures_only {
                let two = forward(one & third_rank) & empty;
                let ahead = (one | two) & allowed;
                // the single push first: the lower square for White only
                if white {
                    moves.push_all(sq, ahead);
                } else {
                    moves.push_all(sq, ahead & one);
                    moves.push_all(sq, ahead & two);
                }
            }
            moves.push_all(sq, captures);
        }
        if en_passant & bit != 0 {
            moves.push(Move::new(sq, board.ep, None, true, false));
        }
    }
}

/// Legal king moves and castling. The enemy's attack map is taken with the
/// king lifted off the board, so sliders x-ray through its square; castling
/// uses the same map (a slider reaching a transit square through the king's
/// square would also attack the king, which is not in check).
#[inline(always)]
fn gen_king_moves(board: &Board, captures_only: bool, st: &LegalState, target_mask: u64, moves: &mut MoveList) {
    use crate::bitboard::KING_ATTACKS;

    let us = board.side_to_move;
    let own = board.occ[us as usize];
    let kings = board.kinds[5] & own;
    if kings == 0 {
        return;
    }
    let sq = kings.trailing_zeros() as u8;
    let targets = KING_ATTACKS[sq as usize] & target_mask;
    let (base, rights) = if us == Color::White { (0u8, board.castling & 3) } else { (56, board.castling >> 2) };
    let castling = !captures_only && rights != 0 && st.check_count == 0 && sq == base + 4;
    if targets == 0 && !castling {
        return;
    }
    let occ = board.occ_all();
    let danger = crate::fill::attack_map(board, us.opposite(), occ & !kings);
    moves.push_all(sq, targets & !danger);
    if castling {
        let rook = board.kinds[3] & own;
        let clear = |b: u64| occ & (b << base) == 0;
        let safe = |b: u64| danger & (b << base) == 0;
        if rights & 1 != 0 && rook & (0x80 << base) != 0 && clear(0x60) && safe(0x60) {
            moves.push(Move::new(sq, base + 6, None, false, true));
        }
        if rights & 2 != 0 && rook & (1 << base) != 0 && clear(0x0e) && safe(0x0c) {
            moves.push(Move::new(sq, base + 2, None, false, true));
        }
    }
}

/// Legal move generation: exactly the list of `generate_pseudo_moves` (tests)
/// followed by the legality filter, in the same order, with the check and pin
/// masks applied per piece instead of per move. Ties in the search (equal
/// priors, equal captures) and the root noise depend on this order.
#[inline]
pub(crate) fn generate(board: &Board, captures_only: bool, moves: &mut MoveList) {
    generate_with(board, captures_only, &board.legal_state(board.side_to_move), moves)
}

/// Whether the side to move has a legal move: false is mate or stalemate.
/// Nearly always settled by one free pawn push or knight move.
#[inline]
pub(crate) fn has_legal_move(board: &Board) -> bool {
    let st = board.legal_state(board.side_to_move);
    if st.check_count == 0 {
        let own = board.occ[board.side_to_move as usize];
        let free = own & !st.pinned;
        let pawns = board.kinds[0] & free;
        let ahead = if board.side_to_move == Color::White { pawns << 8 } else { pawns >> 8 };
        if ahead & !board.occ_all() != 0 || crate::fill::knight_attacks(board.kinds[1] & free) & !own != 0 {
            return true;
        }
    }
    let mut list = MoveList::new();
    generate_with(board, false, &st, &mut list);
    !list.is_empty()
}

#[inline(always)]
fn generate_with(board: &Board, captures_only: bool, st: &LegalState, moves: &mut MoveList) {
    use crate::bitboard::{bishop_attacks, rook_attacks, KNIGHT_ATTACKS};

    moves.len = 0;
    let own = board.occ[board.side_to_move as usize];
    let occ = board.occ_all();
    let target_mask = if captures_only { occ & !own } else { !own };

    gen_pawns(board, captures_only, st, moves);

    // Double check: only the king moves.
    if st.check_count < 2 {
        // A pinned knight never has a legal move.
        let mut knights = board.kinds[1] & own & !st.pinned;
        while knights != 0 {
            let sq = knights.trailing_zeros() as u8;
            knights &= knights - 1;
            moves.push_all(sq, KNIGHT_ATTACKS[sq as usize] & target_mask & st.evasion_mask);
        }
        for kind in 2..5 {
            let mut sliders = board.kinds[kind] & own;
            while sliders != 0 {
                let sq = sliders.trailing_zeros() as u8;
                sliders &= sliders - 1;
                let mut attacks = 0;
                if kind != 3 {
                    attacks |= bishop_attacks(sq as usize, occ);
                }
                if kind != 2 {
                    attacks |= rook_attacks(sq as usize, occ);
                }
                moves.push_all(sq, attacks & target_mask & st.allowed(sq));
            }
        }
    }

    gen_king_moves(board, captures_only, st, target_mask, moves);
}

/// Squares attacked by `piece` standing on `sq`, given occupancy `occ`.
#[inline(always)]
pub(crate) fn piece_attacks(sq: u8, piece: Piece, occ: u64) -> u64 {
    use crate::bitboard::{
        bishop_attacks, rook_attacks, KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKERS,
    };

    let s = sq as usize;
    match piece.kind {
        // A pawn's attack squares equal the squares an enemy pawn would
        // attack this square from, so the attacker table works mirrored.
        PieceType::Pawn => PAWN_ATTACKERS[color_index(piece.color.opposite())][s],
        PieceType::Knight => KNIGHT_ATTACKS[s],
        PieceType::Bishop => bishop_attacks(s, occ),
        PieceType::Rook => rook_attacks(s, occ),
        PieceType::Queen => bishop_attacks(s, occ) | rook_attacks(s, occ),
        PieceType::King => KING_ATTACKS[s],
    }
}

/// Squares attacked by one side, accumulated by attacker value: `pawn` holds
/// pawn attacks, `minor` adds knights and bishops, `rook` adds rooks, `queen`
/// adds queens, `all` adds the king.
#[derive(Copy, Clone, Default)]
pub(crate) struct ThreatMaps {
    pub(crate) pawn: u64,
    pub(crate) minor: u64,
    pub(crate) rook: u64,
    pub(crate) queen: u64,
    pub(crate) all: u64,
}

#[inline(always)]
pub(crate) fn threat_maps(board: &Board, by: Color) -> ThreatMaps {
    let own = board.occ[by as usize];
    let occ = board.occ_all();
    let p = board.kinds.map(|k| k & own);
    let (bishops, rooks) = crate::fill::slider_map_split(p[2], p[3], occ);
    let pawn = crate::fill::pawn_attacks(p[0], by);
    let minor = pawn | crate::fill::knight_attacks(p[1]) | bishops;
    let rook = minor | rooks;
    let king = if p[5] != 0 { crate::bitboard::KING_ATTACKS[p[5].trailing_zeros() as usize] } else { 0 };
    let queen = rook | crate::fill::slider_map(p[4], p[4], occ);
    ThreatMaps { pawn, minor, rook, queen, all: queen | king }
}

/// Per-node data for a gives-check test without make_move (side to move =
/// the checking side): the squares from which each piece kind would attack
/// the enemy king, and our pieces whose departure would uncover a check by
/// one of our sliders (discovered-check candidates).
pub(crate) struct CheckInfo {
    king: u8,
    /// Indexed by `kind_index`: pawn, knight, bishop, rook, queen, king (0).
    check_squares: [u64; 6],
    discoverers: u64,
    diag: u64,
    ortho: u64,
}

impl CheckInfo {
    pub(crate) fn new(board: &Board) -> Self {
        use crate::bitboard::{bishop_attacks, rook_attacks, KNIGHT_ATTACKS, PAWN_ATTACKERS};

        let c = color_index(board.side_to_move);
        let bb = &board.view();
        let p = &bb.pieces[c];
        let diag = p[2] | p[4];
        let ortho = p[3] | p[4];
        let Some(king) = board.king_square(board.side_to_move.opposite()) else {
            return Self { king: 0, check_squares: [0; 6], discoverers: 0, diag, ortho };
        };
        let k = king as usize;
        let occ = bb.occ_all();
        let (b_att, r_att) = (bishop_attacks(k, occ), rook_attacks(k, occ));
        let check_squares = [PAWN_ATTACKERS[c][k], KNIGHT_ATTACKS[k], b_att, r_att, b_att | r_att, 0];

        // Our sliders on an empty-board line with the king; a lone own piece
        // between one of them and the king is a discovered-check candidate.
        let king_bit = 1u64 << king;
        let mut snipers = (bishop_attacks(k, 0) & diag) | (rook_attacks(k, 0) & ortho);
        let mut discoverers = 0u64;
        while snipers != 0 {
            let s = snipers.trailing_zeros() as usize;
            snipers &= snipers - 1;
            let s_bit = 1u64 << s;
            let between = if bishop_attacks(k, 0) & s_bit != 0 {
                bishop_attacks(k, s_bit) & bishop_attacks(s, king_bit)
            } else {
                rook_attacks(k, s_bit) & rook_attacks(s, king_bit)
            };
            let blockers = between & occ;
            if blockers.count_ones() == 1 && blockers & bb.occ[c] != 0 {
                discoverers |= blockers;
            }
        }
        Self { king, check_squares, discoverers, diag, ortho }
    }

    /// Whether `mv` (a legal move of the side to move) gives check. Exact for
    /// every move kind; ordinary moves cost a table lookup or two, and only
    /// discovered-check candidates, promotions, castling and en passant
    /// trace slider attacks over the post-move occupancy.
    #[inline]
    pub(crate) fn gives_check(&self, board: &Board, mv: Move) -> bool {
        use crate::bitboard::{bishop_attacks, rook_attacks};

        let Some(piece) = board.piece_on(mv.from()) else {
            return false;
        };
        let k = self.king as usize;
        let (from_bit, to_bit) = (1u64 << mv.from(), 1u64 << mv.to());
        let occ = board.occ_all();

        if mv.is_castle() {
            let (rook_from, rook_to) = match mv.to() {
                6 => (7u8, 5u8),
                2 => (0, 3),
                62 => (63, 61),
                _ => (56, 59),
            };
            let (rf, rt) = (1u64 << rook_from, 1u64 << rook_to);
            let occ2 = occ ^ from_bit ^ to_bit ^ rf ^ rt;
            let ortho = (self.ortho & !rf) | rt;
            return rook_attacks(k, occ2) & ortho != 0 || bishop_attacks(k, occ2) & self.diag != 0;
        }
        if mv.is_en_passant() {
            if self.check_squares[0] & to_bit != 0 {
                return true;
            }
            let cap = if board.side_to_move == Color::White { mv.to() - 8 } else { mv.to() + 8 };
            let occ2 = (occ ^ from_bit ^ (1u64 << cap)) | to_bit;
            return rook_attacks(k, occ2) & self.ortho != 0 || bishop_attacks(k, occ2) & self.diag != 0;
        }

        if let Some(promo) = mv.promotion() {
            // The vacated from-square may lie between `to` and the king.
            let promoted = Piece { color: piece.color, kind: promo };
            if piece_attacks(mv.to(), promoted, occ ^ from_bit) & (1u64 << self.king) != 0 {
                return true;
            }
        } else if self.check_squares[crate::bitboard::kind_index(piece.kind)] & to_bit != 0 {
            return true;
        }

        if self.discoverers & from_bit != 0 {
            let occ2 = (occ ^ from_bit) | to_bit;
            return rook_attacks(k, occ2) & self.ortho & !from_bit != 0
                || bishop_attacks(k, occ2) & self.diag & !from_bit != 0;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gives_check_matches_make_move() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/1P4P1/8/2pPp3/8/8/1p4p1/R3K2R w KQkq e6 0 1",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "5k2/8/8/8/8/8/8/4K2R w K - 0 1",
            "8/2k5/8/3pP3/8/8/8/4K3 w - d6 0 1",
            "3k4/8/8/8/8/8/8/R3K3 w Q - 0 1",
        ];
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut legal = Vec::new();
        let (mut checks, mut kinds) = (0u32, [0u32; 4]);
        for fen in fens {
            for _ in 0..40 {
                let mut board = Board::new();
                board.set_fen(fen);
                for _ in 0..60 {
                    board.generate_legal_moves(false, &mut legal);
                    if legal.is_empty() {
                        break;
                    }
                    let info = CheckInfo::new(&board);
                    for mv in legal.clone() {
                        let fast = info.gives_check(&board, mv);
                        let undo = board.make_move(mv);
                        let slow = board.is_in_check(board.side_to_move);
                        board.undo_move(undo);
                        assert_eq!(fast, slow, "{mv:?} in a line from {fen}");
                        if slow {
                            checks += 1;
                            let disc = info.discoverers >> mv.from() & 1 == 1;
                            let i = if mv.is_castle() {
                                0
                            } else if mv.is_en_passant() {
                                1
                            } else if mv.promotion().is_some() {
                                2
                            } else {
                                3 * disc as usize
                            };
                            kinds[i] += 1;
                        }
                    }
                    let r = crate::tt::splitmix64(&mut rng);
                    let mv = legal[(r >> 8) as usize % legal.len()];
                    board.make_move(mv);
                }
            }
        }
        assert!(checks > 1000 && kinds.iter().all(|&n| n > 0), "{checks} {kinds:?}");
    }

    #[test]
    fn threat_maps_match_square_attacks() {
        let mut board = Board::new();
        for fen in [
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ] {
            board.set_fen(fen);
            for by in [Color::White, Color::Black] {
                let t = threat_maps(&board, by);
                for sq in 0..64u8 {
                    assert_eq!(
                        t.all >> sq & 1 == 1,
                        is_square_attacked(&board, sq, by),
                        "{fen} sq {sq}"
                    );
                }
                assert_eq!(t.pawn & !t.minor, 0);
                assert_eq!(t.minor & !t.rook, 0);
                assert_eq!(t.rook & !t.all, 0);
            }
        }
    }

    /// `piece_codes` and `threat_states` against their definition, square by
    /// square, along random games.
    #[test]
    fn piece_codes_match_their_definition() {
        let mut rng = 0x0dd5_eed5_0dd5_eed5u64;
        for game in 0..200 {
            let mut board = Board::new();
            if game % 2 == 1 {
                board.set_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
            }
            for _ in 0..80 {
                let us = board.side_to_move;
                let flip = if us == Color::Black { 56 } else { 0 };
                let (mut with, mut without) = ([0u8; 64], [0u8; 64]);
                piece_codes(&board, true, &mut with);
                piece_codes(&board, false, &mut without);
                let states = threat_states(&board);
                let mut with_fine = [0u8; 64];
                piece_codes_fine(&board, &mut with_fine);
                let fine = threat_states_fine(&board);
                for sq in 0..64u8 {
                    let at = (sq ^ flip) as usize;
                    let Some(p) = board.piece_on(sq) else {
                        assert_eq!((with[at], without[at], states[sq as usize]), (0, 0, 0));
                        assert_eq!((with_fine[at], fine[sq as usize]), (0, 0));
                        continue;
                    };
                    // attackers of the square, worth less than the piece standing there
                    let worth = |k: PieceType| [1, 3, 3, 5, 9, 0][k as usize];
                    let lesser = (0..64u8).any(|a| {
                        board.piece_on(a).is_some_and(|q| {
                            q.color != p.color
                                && q.kind != PieceType::King
                                && worth(q.kind) < worth(p.kind)
                                && piece_attacks(a, q, board.occ_all()) >> sq & 1 == 1
                        })
                    });
                    let state = is_square_attacked(&board, sq, p.color.opposite()) as u8
                        + lesser as u8
                        + 3 * is_square_attacked(&board, sq, p.color) as u8;
                    let piece = 1 + 6 * (p.color != us) as u8 + p.kind as u8;
                    assert_eq!(states[sq as usize], state);
                    // the finer state, by class of the cheapest attacker and defender
                    let class = |k: PieceType| [1, 2, 2, 3, 4, 5][k as usize];
                    let cheapest = |by: Color| {
                        (0..64u8)
                            .filter_map(|a| board.piece_on(a).map(|q| (a, q)))
                            .filter(|&(a, q)| q.color == by && piece_attacks(a, q, board.occ_all()) >> sq & 1 == 1)
                            .map(|(_, q)| class(q.kind))
                            .min()
                            .unwrap_or(0)
                    };
                    let (att, def) = (cheapest(p.color.opposite()), cheapest(p.color).min(2));
                    // pinned: without the piece, a slider would attack its king
                    let king = board.king_square(p.color).unwrap();
                    let pinned = p.kind != PieceType::King && {
                        let without = board.occ_all() & !(1u64 << sq);
                        (0..64u8).any(|a| {
                            board.piece_on(a).is_some_and(|q| {
                                q.color != p.color
                                    && matches!(q.kind, PieceType::Bishop | PieceType::Rook | PieceType::Queen)
                                    && piece_attacks(a, q, without) >> king & 1 == 1
                                    && piece_attacks(a, q, board.occ_all()) >> king & 1 == 0
                            })
                        })
                    };
                    assert_eq!(fine[sq as usize], att + 6 * def + 18 * pinned as u8);
                    assert_eq!(with_fine[at], piece + 12 * (att + 6 * def));
                    // the coarse state follows from the fine one
                    let lesser_up_to = [0, 1, 1, 2, 3, 0][p.kind as usize];
                    assert_eq!(state, (att > 0) as u8 + (att > 0 && att <= lesser_up_to) as u8 + 3 * (def > 0) as u8);
                    assert_eq!(without[at], piece);
                    assert_eq!(with[at], piece + 12 * state);
                }
                let mut moves = MoveList::new();
                generate(&board, false, &mut moves);
                if moves.is_empty() {
                    break;
                }
                let r = crate::tt::splitmix64(&mut rng);
                board.make_move(moves[(r >> 8) as usize % moves.len()]);
            }
        }
    }

    /// The fused generator must produce exactly the move list of the
    /// pseudo-legal generator plus the reference legality filter, in order, for both
    /// move sets, along random games from positions rich in pins, checks,
    /// promotions and en passant.
    #[test]
    fn fused_matches_reference_filter() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "r3k2r/1P4P1/8/2pPp3/8/8/1p4p1/R3K2R w KQkq e6 0 1",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
            "8/8/8/K2pP2r/8/8/8/7k w - d6 0 1",
            "4k3/8/8/1b6/8/3P4/4K3/8 w - - 0 1",
        ];
        let mut rng = 0x1234_5678_9abc_def1u64;
        let (mut fast, mut slow) = (Vec::new(), Vec::new());
        let mut positions = 0u32;
        for fen in fens {
            for _ in 0..60 {
                let mut board = Board::new();
                board.set_fen(fen);
                for _ in 0..80 {
                    for captures_only in [false, true] {
                        board.generate_legal_moves(captures_only, &mut fast);
                        board.generate_legal_moves_reference(captures_only, &mut slow);
                        assert_eq!(fast, slow, "captures_only={captures_only} in a line from {fen}");
                    }
                    positions += 1;
                    board.generate_legal_moves(false, &mut fast);
                    assert_eq!(has_legal_move(&board), !fast.is_empty());
                    let mut caps = MoveList::new();
                    generate(&board, true, &mut caps);
                    for &m in caps.iter().filter(|&&m| captured_kind(&board, m).is_some()) {
                        for t in [-300, -100, 0, 1, 90, 220] {
                            assert_eq!(see_ge(&board, m, t), see(&board, m) >= t, "{m:?} {t}");
                        }
                    }
                    if fast.is_empty() {
                        break;
                    }
                    let r = crate::tt::splitmix64(&mut rng);
                    let mv = fast[(r >> 8) as usize % fast.len()];
                    board.make_move(mv);
                }
            }
        }
        assert!(positions > 10_000, "{positions}");
    }

    #[test]
    fn castling_requires_rook_on_rook_square() {
        let mut board = Board::new();
        let mut moves = Vec::new();

        board.set_fen("4k3/8/8/8/8/8/8/4K3 w K - 0 1");
        board.generate_legal_moves(false, &mut moves);
        assert!(moves.iter().all(|mv| !mv.is_castle()));

        board.set_fen("4k3/8/8/8/8/8/8/4K3 b k - 0 1");
        board.generate_legal_moves(false, &mut moves);
        assert!(moves.iter().all(|mv| !mv.is_castle()));
    }
}
pub(crate) fn is_square_attacked(board: &Board, sq: u8, by: Color) -> bool {
    is_square_attacked_occ(board, sq, by, board.occ_all())
}

/// `is_square_attacked` with slider rays traced over `occ` instead of the
/// board's real occupancy (e.g. with the moving king lifted off).
#[inline(always)]
pub(crate) fn is_square_attacked_occ(board: &Board, sq: u8, by: Color, occ: u64) -> bool {
    use crate::bitboard::{
        bishop_attacks, rook_attacks, KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKERS,
    };

    let c = color_index(by);
    let bb = &board.view();
    let s = sq as usize;

    if PAWN_ATTACKERS[c][s] & bb.pieces[c][0] != 0 {
        return true;
    }
    if KNIGHT_ATTACKS[s] & bb.pieces[c][1] != 0 {
        return true;
    }
    if KING_ATTACKS[s] & bb.pieces[c][5] != 0 {
        return true;
    }

    let diag_sliders = bb.pieces[c][2] | bb.pieces[c][4];
    if diag_sliders != 0 && bishop_attacks(s, occ) & diag_sliders != 0 {
        return true;
    }
    let ortho_sliders = bb.pieces[c][3] | bb.pieces[c][4];
    if ortho_sliders != 0 && rook_attacks(s, occ) & ortho_sliders != 0 {
        return true;
    }

    false
}

pub fn parse_uci_move(board: &Board, s: &str) -> Option<Move> {
    if s.len() < 4 {
        return None;
    }
    let from = parse_square(&s[0..2])?;
    let to = parse_square(&s[2..4])?;
    let promotion = if s.len() >= 5 {
        match s.chars().nth(4)?.to_ascii_lowercase() {
            'q' => Some(PieceType::Queen),
            'r' => Some(PieceType::Rook),
            'b' => Some(PieceType::Bishop),
            'n' => Some(PieceType::Knight),
            _ => None,
        }
    } else {
        None
    };

    let mut legal = Vec::new();
    board.generate_legal_moves(false, &mut legal);
    legal.into_iter().find(|m| m.from() == from && m.to() == to && m.promotion() == promotion)
}

pub(crate) fn parse_square(s: &str) -> Option<u8> {
    if s.len() != 2 {
        return None;
    }
    let bytes = s.as_bytes();
    let file = bytes[0].to_ascii_lowercase();
    let rank = bytes[1];
    if !(b'a'..=b'h').contains(&file) || !(b'1'..=b'8').contains(&rank) {
        return None;
    }
    let f = file - b'a';
    let r = rank - b'1';
    Some(r * 8 + f)
}

pub fn move_to_uci(mv: Move) -> String {
    let mut out = format!("{}{}", square_to_string(mv.from()), square_to_string(mv.to()));
    if let Some(p) = mv.promotion() {
        out.push(match p {
            PieceType::Queen => 'q',
            PieceType::Rook => 'r',
            PieceType::Bishop => 'b',
            PieceType::Knight => 'n',
            _ => 'q',
        });
    }
    out
}

pub(crate) fn square_to_string(sq: u8) -> String {
    let f = (sq % 8) as u8;
    let r = (sq / 8) as u8;
    let file = (b'a' + f) as char;
    let rank = (b'1' + r) as char;
    format!("{}{}", file, rank)
}

/// For each legal move of the side to move: does it give check?
pub fn checking_flags(board: &Board, moves: &[Move]) -> Vec<bool> {
    let info = CheckInfo::new(board);
    moves.iter().map(|&mv| info.gives_check(board, mv)).collect()
}

/// Threat state of every occupied square: 0 not attacked, 1 attacked by the
/// other side, 2 attacked by one of its lesser pieces; +3 if defended.
pub fn threat_states(board: &Board) -> [u8; 64] {
    let mut codes = [0u8; 64];
    piece_codes(board, true, &mut codes);
    let flip = if board.side_to_move == Color::Black { 56 } else { 0 };
    std::array::from_fn(|sq| codes[sq ^ flip].saturating_sub(1) / 12)
}

/// The board as one byte per square, side-to-move frame (squares mirrored when
/// Black moves): 0 = empty, else `1 + theirs * 6 + kind`, plus 12 times the
/// threat state of the piece (see `threat_states`) when `threats` is set.
#[inline]
pub fn piece_codes(board: &Board, threats: bool, out: &mut [u8; 64]) {
    let us = board.side_to_move;
    let turn = |b: u64| if us == Color::Black { b.swap_bytes() } else { b };
    let (own, opp) = (board.occ[us as usize], board.occ[us.opposite() as usize]);
    // Bit planes to add up: (squares, value).
    let (mut attacked, mut lesser, mut defended) = (0, 0, 0);
    if threats {
        let (m, t) = (threat_maps(board, us), threat_maps(board, us.opposite()));
        let k = &board.kinds;
        let hit = |t: &ThreatMaps| ((k[1] | k[2]) & t.pawn) | (k[3] & t.minor) | (k[4] & t.rook);
        attacked = (own & t.all) | (opp & m.all);
        lesser = (own & hit(&t)) | (opp & hit(&m));
        defended = (own & m.all) | (opp & t.all);
    }
    let planes = [
        (turn(own | opp), 1u8),
        (turn(opp), 6),
        (turn(board.kinds[1]), 1),
        (turn(board.kinds[2]), 2),
        (turn(board.kinds[3]), 3),
        (turn(board.kinds[4]), 4),
        (turn(board.kinds[5]), 5),
        (turn(attacked), 12),
        (turn(lesser), 12),
        (turn(defended), 36),
    ];
    write_planes(&planes, out);
}

/// Finer threat state of every occupied square, 0..36:
/// cheapest attacker (0 none, 1 pawn, 2 minor, 3 rook, 4 queen, 5 king only)
/// + 6 * cheapest defender (0 none, 1 pawn, 2 other) + 18 * pinned to its own
/// king. Attacks and defences by pinned pieces count, as in `threat_states`.
pub fn threat_states_fine(board: &Board) -> [u8; 64] {
    let mut codes = [0u8; 64];
    piece_codes_fine(board, &mut codes);
    let flip = if board.side_to_move == Color::Black { 56 } else { 0 };
    let pinned = board.legal_state(Color::White).pinned | board.legal_state(Color::Black).pinned;
    std::array::from_fn(|sq| codes[sq ^ flip].saturating_sub(1) / 12 + 18 * (pinned >> sq & 1) as u8)
}

/// `piece_codes` with the 18 finer states: 0 = empty, else
/// `1 + theirs * 6 + kind + 12 * (threat_states_fine % 18)`, at most 216.
#[inline]
pub fn piece_codes_fine(board: &Board, out: &mut [u8; 64]) {
    piece_codes_from(board, &Attacks::of(board), out)
}

/// What both sides attack, for `piece_codes_from` and `moverow::move_rows`, which need the same maps.
#[derive(Clone, Copy)]
pub struct Attacks {
    /// Of the side to move, and of the other side.
    pub(crate) ours: ThreatMaps,
    pub(crate) theirs: ThreatMaps,
}

impl Attacks {
    #[inline]
    pub fn of(board: &Board) -> Attacks {
        let us = board.side_to_move;
        Attacks { ours: threat_maps(board, us), theirs: threat_maps(board, us.opposite()) }
    }
}

/// `piece_codes_fine` with the maps at hand.
#[inline]
pub fn piece_codes_from(board: &Board, maps: &Attacks, out: &mut [u8; 64]) {
    let us = board.side_to_move;
    let turn = |b: u64| if us == Color::Black { b.swap_bytes() } else { b };
    let (own, opp) = (board.occ[us as usize], board.occ[us.opposite() as usize]);
    let (m, t) = (&maps.ours, &maps.theirs);
    let attacked = |f: fn(&ThreatMaps) -> u64| turn((own & f(t)) | (opp & f(m)));
    let defended = |f: fn(&ThreatMaps) -> u64| turn((own & f(m)) | (opp & f(t)));
    // The maps are nested, so each cheaper class of attacker takes one state
    // off the 5 of "attacked", and a pawn takes one off the 2 of "defended"
    // (bytes wrap; the sums do not).
    const LESS: u8 = 0u8.wrapping_sub(12);
    let planes = [
        (turn(own | opp), 1u8),
        (turn(opp), 6),
        (turn(board.kinds[1]), 1),
        (turn(board.kinds[2]), 2),
        (turn(board.kinds[3]), 3),
        (turn(board.kinds[4]), 4),
        (turn(board.kinds[5]), 5),
        (attacked(|m| m.all), 5 * 12),
        (attacked(|m| m.queen), LESS),
        (attacked(|m| m.rook), LESS),
        (attacked(|m| m.minor), LESS),
        (attacked(|m| m.pawn), LESS),
        (defended(|m| m.all), 2 * 6 * 12),
        (defended(|m| m.pawn), 0u8.wrapping_sub(6 * 12)),
    ];
    write_planes(&planes, out);
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
#[inline(always)]
fn write_planes<const N: usize>(planes: &[(u64, u8); N], out: &mut [u8; 64]) {
    use std::arch::x86_64::*;
    // SAFETY: AVX-512F/BW are enabled for the whole build (cfg above); `out` is 64 bytes.
    unsafe {
        let mut v = _mm512_setzero_si512();
        for &(bits, value) in planes {
            v = _mm512_mask_add_epi8(v, bits, v, _mm512_set1_epi8(value as i8));
        }
        _mm512_storeu_si512(out.as_mut_ptr() as *mut _, v);
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw")))]
#[inline(always)]
fn write_planes<const N: usize>(planes: &[(u64, u8); N], out: &mut [u8; 64]) {
    *out = [0; 64];
    let mut left = planes[0].0;
    while left != 0 {
        let sq = left.trailing_zeros();
        left &= left - 1;
        out[sq as usize] = planes.iter().fold(0, |c, &(b, v)| c.wrapping_add(((b >> sq) & 1) as u8 * v));
    }
}

/// Piece values of the exchange evaluations.
const SEE_VALUE: [i32; 6] = [100, 320, 330, 500, 900, 20000];

/// The kind a move captures, if any.
#[inline(always)]
pub fn captured_kind(board: &Board, mv: Move) -> Option<PieceType> {
    if board.occ_all() & (1u64 << mv.to()) != 0 {
        Some(KINDS[board.kind_on(mv.to())])
    } else if mv.is_en_passant() {
        Some(PieceType::Pawn)
    } else {
        None
    }
}

/// `see(board, mv) >= 0` for a capture, without the full swap list: most
/// captures are settled by the first two values, before any attack lookup.
#[inline]
pub fn see_ge(board: &Board, mv: Move, threshold: i32) -> bool {
    let mover = board.kind_on(mv.from());
    let mut gain = captured_kind(board, mv).map_or(0, |k| SEE_VALUE[k as usize]);
    let mut on_square = SEE_VALUE[mover];
    if let Some(p) = mv.promotion() {
        gain += SEE_VALUE[p as usize] - 100;
        on_square = SEE_VALUE[p as usize];
    }
    // balance the side that just captured keeps, relative to the threshold
    let balance = gain - threshold;
    if balance < 0 {
        return false;
    }
    // Losing the piece at once still meets the threshold.
    if balance - on_square >= 0 {
        return true;
    }
    see_ge_swap(board, mv, balance - on_square)
}

/// The rest of `see_ge`: `balance` (< 0) is ours if the moved piece is lost.
#[inline(never)]
fn see_ge_swap(board: &Board, mv: Move, mut balance: i32) -> bool {
    use crate::bitboard::{bishop_attacks, rook_attacks, KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKERS};
    let to = mv.to() as usize;
    let k = &board.kinds;
    let mut occ = board.occ_all() & !(1u64 << mv.from());
    if mv.is_en_passant() {
        occ ^= 1u64 << (mv.to() ^ 8);
    }
    let (diag, ortho) = (k[2] | k[4], k[3] | k[4]);
    let mut attackers = (PAWN_ATTACKERS[0][to] & k[0] & board.occ[0])
        | (PAWN_ATTACKERS[1][to] & k[0] & board.occ[1])
        | (KNIGHT_ATTACKS[to] & k[1])
        | (KING_ATTACKS[to] & k[5])
        | (bishop_attacks(to, occ) & diag)
        | (rook_attacks(to, occ) & ortho);
    // The side to recapture; it wins the exchange by leaving the other side
    // below zero. `ours` says whose turn it is.
    let mut side = 1 - board.side_to_move as usize;
    let mut ours = false;
    loop {
        attackers &= occ;
        let mine = attackers & board.occ[side];
        if mine == 0 {
            return !ours;
        }
        let mut kind = 0;
        while mine & k[kind] == 0 {
            kind += 1;
        }
        let bit = mine & k[kind] & (mine & k[kind]).wrapping_neg();
        occ ^= bit;
        if kind == 0 || kind == 2 || kind >= 4 {
            attackers |= bishop_attacks(to, occ) & diag;
        }
        if kind >= 3 {
            attackers |= rook_attacks(to, occ) & ortho;
        }
        if kind == 5 {
            // the king may take only when nothing recaptures
            let defended = attackers & occ & board.occ[1 - side] != 0;
            return if defended { !ours } else { ours };
        }
        // `balance` seen by the side that recaptured: it now risks this piece
        balance = -balance - 1 - SEE_VALUE[kind];
        if balance >= 0 {
            return ours;
        }
        ours = !ours;
        side = 1 - side;
    }
}

/// Static exchange evaluation of a capture (centipawns, from the mover's view):
/// the swap-list sequence of least-valuable recaptures on the target square,
/// x-rays through the moved pieces. Pins and checks are ignored.
pub fn see(board: &Board, mv: Move) -> i32 {
    use crate::bitboard::{bishop_attacks, rook_attacks, KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKERS};
    let to = mv.to() as usize;
    let from = mv.from() as usize;
    let bb = &board.view();
    let Some(mover) = board.piece_on(mv.from()) else { return 0 };
    let mut gain = [0i32; 32];
    gain[0] = if mv.is_en_passant() { 100 } else { board.piece_on(mv.to()).map_or(0, |p| SEE_VALUE[crate::bitboard::kind_index(p.kind)]) };
    if let Some(p) = mv.promotion() {
        gain[0] += SEE_VALUE[crate::bitboard::kind_index(p)] - 100;
    }
    let mut occ = bb.occ_all() ^ (1u64 << from);
    if mv.is_en_passant() {
        let cap = if mover.color == Color::White { to - 8 } else { to + 8 };
        occ ^= 1u64 << cap;
    }
    let mut on_square = mv.promotion().map_or(SEE_VALUE[crate::bitboard::kind_index(mover.kind)], |p| SEE_VALUE[crate::bitboard::kind_index(p)]);
    let mut side = 1 - color_index(mover.color);
    let mut d = 0usize;
    loop {
        let attackers = |c: usize, occ: u64| -> [u64; 6] {
            [
                PAWN_ATTACKERS[c][to] & bb.pieces[c][0] & occ,
                KNIGHT_ATTACKS[to] & bb.pieces[c][1] & occ,
                bishop_attacks(to, occ) & bb.pieces[c][2] & occ,
                rook_attacks(to, occ) & bb.pieces[c][3] & occ,
                (bishop_attacks(to, occ) | rook_attacks(to, occ)) & bb.pieces[c][4] & occ,
                KING_ATTACKS[to] & bb.pieces[c][5] & occ,
            ]
        };
        let att = attackers(side, occ);
        let Some(k) = (0..6).find(|&k| att[k] != 0) else { break };
        d += 1;
        if d >= 31 {
            break;
        }
        gain[d] = on_square - gain[d - 1];
        on_square = SEE_VALUE[k];
        let bit = att[k] & att[k].wrapping_neg();
        occ ^= bit;
        side = 1 - side;
        if k == 5 {
            // a king capture is only legal if the square is not defended
            let opp = attackers(side, occ);
            if opp.iter().any(|&b| b != 0) {
                d -= 1;
            }
            break;
        }
    }
    while d > 0 {
        gain[d - 1] = -(-gain[d - 1]).max(gain[d]);
        d -= 1;
    }
    gain[0]
}

#[cfg(test)]
mod see_tests {
    use crate::Position;

    fn see_of(fen: &str, uci: &str) -> i32 {
        let p = Position::from_fen(fen).unwrap();
        let mv = p.parse_uci(uci).unwrap();
        super::see(p.board(), mv)
    }

    #[test]
    fn see_basic() {
        // pawn takes a knight defended by a pawn: +320 - 100
        assert_eq!(see_of("4k3/8/2p5/3n4/4P3/8/8/4K3 w - - 0 1", "e4d5"), 220);
        // queen takes a pawn defended by a pawn: -800
        assert_eq!(see_of("4k3/8/2p5/3p4/8/8/3Q4/4K3 w - - 0 1", "d2d5"), -800);
        // rook takes an undefended knight
        assert_eq!(see_of("4k3/8/8/3n4/8/8/8/3RK3 w - - 0 1", "d1d5"), 320);
        // x-ray: R takes p defended by r, backed by our second rook: 100 - 500 + 500 = +100
        assert_eq!(see_of("3rk3/8/8/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5"), 100);
    }
}
