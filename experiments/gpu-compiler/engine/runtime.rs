//! What the shared search rules (search_rules_shared.rs, written once for this engine and for the graphics card) may ask for, by this
//! engine's own means: its board, move picker, tables, prefetches and net. A child of `search`, whose private parts it uses.
use super::*;
pub(crate) use std::cmp::{max, min};
use std::mem::MaybeUninit;

pub(crate) type Score = i32;
pub(crate) type Eval = i32;
pub(crate) type Depth = i32;
pub(crate) type Ply = i32;
pub(crate) type Count = i32;
pub(crate) type Ext = i32;
pub(crate) type Move = u16; // Move::raw, 0 for none
pub(crate) type Entry = u64; // the hash table's own word, 0 for none
pub(crate) type Board = u64;
pub(crate) const INF: i32 = super::INF;
pub(crate) const MATE: i32 = MATE_SCORE;
pub(crate) const NO_EVAL: i32 = super::NO_EVAL;
pub(crate) const NONE: i32 = i16::MIN as i32;
pub(crate) const EXACT: i32 = 0;
pub(crate) const LOWER: i32 = 1;
pub(crate) const UPPER: i32 = 2;
pub(crate) const DRAW: i32 = 1;
pub(crate) const UPCOMING: i32 = 2;
pub(crate) const FIFTY: i32 = 3;
pub(crate) const KNIGHTS: i32 = 4;
pub(crate) const CAPTURES: i32 = 0;
pub(crate) const EVASIONS: i32 = 1;
pub(crate) const PROBCUT: i32 = 2;
pub(crate) const ALL: i32 = 3;
pub(crate) const TT: i32 = 0;
pub(crate) const PRIORITY: i32 = 2;
pub(crate) const QUIET: i32 = 3;
pub(crate) const BAD: i32 = 4;
#[derive(Copy, Clone, PartialEq)]
pub(crate) enum T { Asp, Cut, Prio, Nmp, Rfp2, Rfp3, Fut, SeeQ, Sem, TtPv, Child, Extra, SeDbl, FullPct }
pub(crate) const ASP: T = T::Asp;
pub(crate) const CUT: T = T::Cut;
pub(crate) const PRIO: T = T::Prio;
pub(crate) const NMP: T = T::Nmp;
pub(crate) const RFP2: T = T::Rfp2;
pub(crate) const RFP3: T = T::Rfp3;
pub(crate) const FUT: T = T::Fut;
pub(crate) const SEEQ: T = T::SeeQ;
pub(crate) const SEM: T = T::Sem;
pub(crate) const TTPV: T = T::TtPv;
pub(crate) const CHILD: T = T::Child;
pub(crate) const EXTRA: T = T::Extra;
pub(crate) const SEDBL: T = T::SeDbl;
pub(crate) const FULLPCT: T = T::FullPct;

type Mv = crate::Move;
#[inline(always)]
fn mv_of(m: Move) -> Option<Mv> { if m == 0 { None } else { Some(Mv::from_raw(m)) } }
#[inline(always)]
fn sure(m: Move) -> Mv { Mv::from_raw(m) }
#[inline(always)]
fn raw(m: Option<Mv>) -> Move { m.map_or(0, Mv::raw) }

#[inline(always)]
pub(crate) fn abs(v: i32) -> i32 { v.abs() }
#[inline(always)]
pub(crate) fn clamp(v: i32, lo: i32, hi: i32) -> i32 { v.max(lo).min(hi) }
#[inline(always)]
pub(crate) fn from_tt(s: i32, ply: i32) -> i32 { score_from_tt(s, ply as usize) }
#[inline(always)]
pub(crate) fn tt_score(e: Entry) -> i32 { (e >> 17) as i16 as i32 }
#[inline(always)]
pub(crate) fn tt_bound(e: Entry) -> i32 { ((e >> 57) & 3) as i32 }
#[inline(always)]
pub(crate) fn tt_depth(e: Entry) -> i32 { ((e >> 49) & 0xff) as i32 - 1 }
#[inline(always)]
pub(crate) fn tt_eval(e: Entry) -> i32 { (e >> 33) as i16 as i32 }
#[inline(always)]
pub(crate) fn tt_best(e: Entry) -> Move { e as u16 }
#[inline(always)]
pub(crate) fn tt_was_pv(e: Entry) -> bool { e >> 63 != 0 }
#[inline(always)]
pub(crate) fn is_queening(m: Move) -> bool { (m >> 12) & 7 == 4 }
#[inline(always)]
pub(crate) fn refine(e: Entry, v: i32, ply: i32) -> i32 {
    if e == 0 { return v; }
    let s = from_tt(tt_score(e), ply);
    if s.abs() >= MATE_SCORE - 1000 { return v; }
    match tt_bound(e) { LOWER => v.max(s), UPPER => v.min(s), _ => s }
}

/// A node's moves: the engine's picker, made in place by `gen`.
pub(crate) struct Picker {
    pub(crate) n: i32,
    pub(crate) stage: i32,
    made: bool,
    m: MaybeUninit<MovePicker>,
    check: Option<CheckInfo>,
    early: u64, // the key the picked move's child was asked for with
}
#[inline(always)]
pub(crate) fn lists() -> Picker { Picker { n: 0, stage: 0, made: false, m: MaybeUninit::uninit(), check: None, early: 0 } }
impl Drop for Picker {
    #[inline(always)]
    fn drop(&mut self) { if self.made { unsafe { self.m.assume_init_drop() } } }
}
impl Picker {
    // SAFETY of the two: the rules look at a picker only after `gen` has found moves and made it.
    #[inline(always)]
    fn get(&self) -> &MovePicker { debug_assert!(self.made); unsafe { self.m.assume_init_ref() } }
    #[inline(always)]
    fn get_mut(&mut self) -> &mut MovePicker { debug_assert!(self.made); unsafe { self.m.assume_init_mut() } }
    #[inline(always)]
    pub(crate) fn quiets_wait(&self) -> bool {
        let m = self.get();  // also before the first move, if the table has none: the scores want this node's refutations
        !m.bufs.unscored_quiets.is_empty() && m.bufs.good_captures.is_empty() && (m.tt_yielded || m.tt_move.is_none())
    }
    #[inline(always)]
    pub(crate) fn drop_waiting(&mut self) { self.get_mut().bufs.unscored_quiets.clear() }
    #[inline(always)]
    pub(crate) fn drop_quiets(&mut self) { self.get_mut().bufs.quiets.clear() }
}
#[derive(Copy, Clone)]
pub(crate) struct Corr { idx: MaybeUninit<CorrIdx>, eval: i32 }
#[inline(always)]
pub(crate) fn no_corr() -> Corr { Corr { idx: MaybeUninit::uninit(), eval: 0 } }

pub(crate) struct Search<'a> {
    pub(crate) board: &'a mut crate::Board,
    pub(crate) of: &'a mut super::Search,
    pub(crate) engine: &'a mut EngineState,
    pub(crate) rep: &'a mut Vec<u64>,
    pub(crate) key: u64,
    pub(crate) ply: usize,
    pub(crate) undo: [MaybeUninit<(Undo, Mv, u64)>; UNDOS],
}
/// Quiescence has no limit of its own on plies; captures and evasions end well before this.
pub(crate) const UNDOS: usize = MAX_PLY + 128;

impl Search<'_> {
    #[inline(always)]
    pub(crate) fn stopped(&self) -> bool { if self.of.stop { cold_path(); true } else { false } }
    #[inline(always)]
    pub(crate) fn enter(&mut self, below: bool, ex: Move) -> i32 {
        self.of.nodes += 1;
        if self.of.should_stop() { cold_path(); return 0; }
        let clock = self.board.halfmove_clock;
        if clock >= 100 { cold_path(); return FIFTY; }
        if is_repetition(self.rep, self.key, clock) { return DRAW; }
        if is_insufficient_material(self.board) {
            cold_path();
            return if (self.board.bb.pieces[0][1] | self.board.bb.pieces[1][1]).count_ones() == 2 { KNIGHTS } else { DRAW };
        }
        if below {
            let back = self.rep.len() - 1 - self.of.null_idx;
            if crate::cycle::upcoming_repetition(self.board, self.rep, self.key, back)
                && mv_of(ex).is_none_or(|mv| crate::cycle::upcoming_repetition_except(self.board, self.rep, self.key, back, mv)) {
                return UPCOMING;
            }
        }
        0
    }
    #[inline(always)]
    pub(crate) fn probe(&mut self) -> Entry { self.engine.tt.probe_word(self.key) }
    #[inline(always)]
    pub(crate) fn fits(&self, e: Entry) -> bool {
        let s = tt_score(e).abs();
        s < MATE_SCORE - 1000 || MATE_SCORE - s <= 100 - self.board.halfmove_clock as i32
    }
    #[inline(always)]
    pub(crate) fn expect_null(&mut self) {
        if crate::emit::vector_lists() {
            let key = null_move_hash(self.key, self.board.en_passant, &self.engine.zobrist);
            self.engine.tt.prefetch(key);
            self.engine.eval_cache.prefetch(key);
        }
    }
    #[inline(always)]
    pub(crate) fn corrections(&mut self, prev: Move) -> Corr {
        let idx = CorrIdx::new(self.board, mv_of(prev));
        self.engine.corr.prefetch(&idx);
        Corr { idx: MaybeUninit::new(idx), eval: 0 }
    }
    #[inline(always)]
    pub(crate) fn corrected(&mut self, c: &mut Corr, v: Eval) -> i32 {
        // SAFETY: the rules ask only after `corrections`.
        c.eval = self.engine.corr.apply(unsafe { c.idx.assume_init_ref() }, scale_static_eval(self.board, v, &self.engine.search_params));
        c.eval
    }
    #[inline(always)]
    pub(crate) fn correct(&mut self, c: &Corr, depth: i32, best: i32, best_move: Move, bound: i32) {
        update_correction(self.engine, self.board, unsafe { c.idx.assume_init_ref() }, depth, best, mv_of(best_move), c.eval, bound_of(bound));
    }
    #[inline(always)]
    pub(crate) fn eval(&mut self) -> Eval { self.engine.eval_cache.eval(self.board, self.key) }
    #[inline(always)]
    pub(crate) fn eval_child(&mut self) -> Eval { self.engine.eval_cache.eval(self.board, self.key) }
    #[inline(always)]
    pub(crate) fn set_eval(&mut self, v: i32) { self.of.static_evals[self.ply] = v; }
    #[inline(always)]
    pub(crate) fn is_improving(&self, v: i32) -> bool {
        self.ply >= 2 && self.of.static_evals[self.ply - 2] != NO_EVAL && v > self.of.static_evals[self.ply - 2]
    }
    #[inline(always)]
    pub(crate) fn fullness(&self) -> i32 { fullness(self.board) }
    #[inline(always)]
    pub(crate) fn has_pieces(&self) -> bool {
        let p = &self.board.bb.pieces[color_index(self.board.side_to_move)];
        p[1] | p[2] | p[3] | p[4] != 0
    }
    #[cold]
    #[inline(never)]
    pub(crate) fn any_move(&mut self) -> bool { !no_king_or_pawn_move(self.board, &mut self.of.move_buf) }
    #[cold]
    #[inline(never)]
    pub(crate) fn two_knights(&mut self) -> i32 { two_knights_score(self.board, self.ply) }

    #[inline(always)]
    pub(crate) fn gen(&mut self, pk: &mut Picker, kind: i32, tt_move: Move) -> Board {
        let (board, engine, buf) = (&*self.board, &*self.engine, &mut self.of.move_buf);
        debug_assert!(!pk.made);
        if kind == PROBCUT { cold_path(); }
        let captures = kind == CAPTURES || kind == PROBCUT;
        let maps = if captures { None } else if kind == ALL { Some(node_threat_maps(board, &engine.search_params)) } else { None };
        self.board.generate_legal_moves_with(captures, maps.and_then(|m| (m.all != 0).then_some(m.all)), buf);
        let board = &*self.board;
        pk.n = buf.len() as i32;
        if buf.is_empty() { cold_path(); return 0; }
        let maps = if kind == EVASIONS { Some(node_threat_maps(board, &engine.search_params)) } else { maps };
        let early = crate::emit::vector_lists();
        if early && kind == CAPTURES { for &mv in &*buf { prefetch_child(self.key, board, mv, engine); } }
        fill(&mut pk.m, board, engine, mv_of(tt_move), maps, buf);
        pk.made = true;
        if kind != PROBCUT && !(early && kind == CAPTURES) { prefetch_captures(self.key, board, pk.get(), engine); }
        pk.get().threats
    }
    /// The quiets' scores, with this node's refutations.
    #[inline(always)]
    pub(crate) fn score(&mut self, pk: &mut Picker, k0: Move, k1: Move, counter: Move, prev: Move, _threats: Board) {
        let m = pk.get_mut();
        m.killers = [mv_of(k0), mv_of(k1)];
        m.counter_move = mv_of(counter);
        m.prev_move = mv_of(prev);
        m.score_quiets(self.board, self.engine);
    }
    #[inline(always)]
    pub(crate) fn pick(&mut self, pk: &mut Picker, _tt_move: Move) -> Move {
        let Some((mv, stage)) = pk.get_mut().next(self.board, self.engine) else { return 0 };
        pk.stage = match stage { Stage::Tt => TT, Stage::GoodCapture => 1, Stage::PriorityQuiet => PRIORITY, Stage::Quiet => QUIET, Stage::BadCapture => BAD };
        pk.early = prefetch_child(self.key, self.board, mv, self.engine);
        mv.raw()
    }
    #[inline(always)]
    pub(crate) fn any_special(&mut self, pk: &mut Picker, k0: Move, k1: Move, counter: Move, ex: Move) -> bool {
        let board = &*self.board;
        let ci = pk.check.get_or_insert_with(|| CheckInfo::new(board));
        let list = unsafe { pk.m.assume_init_ref() };
        list.bufs.unscored_quiets.iter().any(|&mv| { let m = mv.raw(); m == k0 || m == k1 || m == counter || m == ex || ci.gives_check(board, mv) })
    }
    #[inline(always)]
    pub(crate) fn gives_check(&mut self, pk: &mut Picker, mv: Move) -> bool {
        let board = &*self.board;
        pk.check.get_or_insert_with(|| CheckInfo::new(board)).gives_check(board, sure(mv))
    }
    #[inline(always)]
    pub(crate) fn retain(&mut self, pk: &mut Picker, k0: Move, k1: Move, counter: Move) {
        let board = &*self.board;
        let ci = pk.check.get_or_insert_with(|| CheckInfo::new(board));
        unsafe { pk.m.assume_init_mut() }.retain_quiets(|mv| { let m = mv.raw(); m == k0 || m == k1 || m == counter || ci.gives_check(board, mv) });
    }
    #[inline(always)]
    pub(crate) fn see_ge(&self, mv: Move, least: i32) -> bool { see_ge(self.board, sure(mv), least) }
    #[inline(always)]
    pub(crate) fn make(&mut self, pk: &mut Picker, mv: Move) -> bool {
        if cfg!(target_vendor = "apple") || crate::emit::vector_lists() {
            let stage = match pk.stage { PRIORITY => Stage::PriorityQuiet, QUIET => Stage::Quiet, _ => Stage::Tt };
            if let Some(next) = pk.get_mut().peek(stage) { prefetch_child(self.key, self.board, next, self.engine); }
        }
        let mv = sure(mv);
        let undo = self.board.make_move(mv);
        let child = prefetched_child_key(pk.early, self.key, self.board, mv, undo, self.engine);
        if let Some(st) = self.board.nnue.as_deref() { st.prefetch_pending(); }
        // Part by part, as `make_move` has just written it: one wide load of it would wait for all those stores (a stall at every node).
        let part = |k: usize| unsafe { (&raw const undo).cast::<u8>().add(k) };
        let at = self.undo[self.ply].as_mut_ptr();
        unsafe {
            use std::mem::offset_of;
            macro_rules! copy { ($($f:ident: $t:ty),*) => { $( (&raw mut (*at).0).cast::<u8>().add(offset_of!(Undo, $f)).cast::<$t>().write(part(offset_of!(Undo, $f)).cast::<$t>().read_volatile()); )* } }
            copy!(captured: Option<Piece>, captured_sq: u8, castling: u8, en_passant: u8, halfmove_clock: u32, fullmove_number: u32, moved_piece: Piece);
            (*at).1 = mv;
            (*at).2 = self.key;
        }
        self.down(child);
        self.board.is_in_check(self.board.side_to_move)
    }
    pub(crate) fn make_root(&mut self, _mv: Move) -> bool { unreachable!() } // the engine keeps its own root
    #[inline(always)]
    fn down(&mut self, key: u64) { self.rep.push(key); self.key = key; self.ply += 1; }
    #[inline(always)]
    pub(crate) fn unmake(&mut self) {
        self.rep.pop();
        self.ply -= 1;
        // SAFETY: written by `make` at this ply.
        let u = unsafe { self.undo[self.ply].assume_init_ref() };  // field by field: a wide load of what was just written in parts would stall
        self.key = u.2;
        self.board.undo_move(u.1, u.0);
    }
    #[inline(always)]
    pub(crate) fn make_null(&mut self) -> i32 {
        let b = &mut *self.board;
        let child = null_move_hash(self.key, b.en_passant, &self.engine.zobrist);
        self.engine.tt.prefetch(child);
        self.engine.eval_cache.prefetch(child);
        self.of.null_undo[self.ply] = (self.key, b.en_passant, b.halfmove_clock, b.fullmove_number);
        b.en_passant = None;
        if b.side_to_move == Color::Black { b.fullmove_number = b.fullmove_number.saturating_add(1); }
        b.side_to_move = b.side_to_move.opposite();
        b.halfmove_clock = b.halfmove_clock.saturating_add(1);
        self.down(child);
        let was = self.of.null_idx;
        self.of.null_idx = self.rep.len() - 1;
        was as i32
    }
    #[inline(always)]
    pub(crate) fn unmake_null(&mut self, was: i32) {
        self.rep.pop();
        self.ply -= 1;
        self.of.null_idx = was as usize;
        let b = &mut *self.board;
        (self.key, b.en_passant, b.halfmove_clock, b.fullmove_number) = self.of.null_undo[self.ply];
        b.side_to_move = b.side_to_move.opposite();
    }
    #[inline(always)]
    pub(crate) fn killer(&self, k: i32) -> Move { raw(self.of.killers[self.ply][k as usize]) }
    #[inline(always)]
    pub(crate) fn set_killer(&mut self, mv: Move) {
        let k = &mut self.of.killers[self.ply];
        if raw(k[0]) != mv { k[1] = k[0]; k[0] = mv_of(mv); }
    }
    #[inline(always)]
    pub(crate) fn counter(&self, prev: Move) -> Move { raw(counter_move_for(self.engine, self.board.side_to_move, mv_of(prev))) }
    #[inline(always)]
    pub(crate) fn set_counter(&mut self, prev: Move, mv: Move) {
        if let Some(p) = mv_of(prev) { self.engine.counter_moves[color_index(self.board.side_to_move)][p.from() as usize][p.to() as usize] = mv_of(mv); }
    }
    #[inline(always)]
    pub(crate) fn is_capture(&self, mv: Move) -> bool { is_capture_move(self.board, sure(mv)) }
    #[inline(always)]
    pub(crate) fn rook_takes_minor(&self, mv: Move) -> bool {
        let at = |s: u8| self.board.squares[s as usize].map(|p| p.kind);
        at(sure(mv).from()) == Some(PieceType::Rook) && matches!(at(sure(mv).to()), Some(PieceType::Knight | PieceType::Bishop))
    }
    #[inline(always)]
    pub(crate) fn touches(&self, thr: Board, mv: Move) -> bool { thr & (1 << sure(mv).from() | 1 << sure(mv).to()) != 0 }
    #[inline(always)]
    pub(crate) fn capture_history(&self, mv: Move) -> i32 { capture_history_score(self.engine, self.board.side_to_move, self.board, sure(mv)) }
    #[inline(always)]
    pub(crate) fn quiet_is_good(&self, mv: Move, prev: Move, thr: Board) -> bool {
        history_score(&self.engine.history, self.board.side_to_move, thr, sure(mv)) > 0
            || continuation_history_score(self.engine, self.board, mv_of(prev), sure(mv)) > 0
    }
    #[inline(always)]
    pub(crate) fn lmr(&self, depth: i32, idx: i32) -> i32 { self.engine.lmr_table[(depth & 63) as usize][(idx & 63) as usize] }
    // The tried moves of a node: quiets from the front, captures from the back, in the room of the picker's list.
    #[inline(always)]
    pub(crate) fn set_tried(&mut self, pk: &mut Picker, i: i32, mv: Move) {
        let v = &mut pk.get_mut().bufs.quiets_tried;
        debug_assert!((i as usize) < v.capacity());
        unsafe { v.as_mut_ptr().add(i as usize & (PICK_CAP - 1)).write(sure(mv)) }
    }
    #[inline(always)]
    pub(crate) fn tried(&self, pk: &Picker, i: i32) -> Move { unsafe { pk.get().bufs.quiets_tried.as_ptr().add(i as usize & (PICK_CAP - 1)).read().raw() } }
    #[inline(always)]
    pub(crate) fn add_capture(&mut self, mv: Move, d: i32) { apply_capture_history_delta(self.engine, self.board.side_to_move, self.board, sure(mv), d) }
    #[inline(always)]
    pub(crate) fn add_quiet(&mut self, mv: Move, prev: Move, thr: Board, d: i32) {
        apply_history_delta(self.engine, self.board.side_to_move, thr, sure(mv), d);
        apply_continuation_history_delta(self.engine, self.board, mv_of(prev), sure(mv), d);
    }
    #[inline(always)]
    pub(crate) fn store(&mut self, depth: i32, score: i32, has_eval: bool, v: Eval, bound: i32, mv: Move, pv: bool) {
        self.engine.tt.store(self.key, depth, score_to_tt(score, self.ply), has_eval.then_some(v), bound_of(bound), mv_of(mv), pv);
    }
    #[inline(always)]
    pub(crate) fn tuned(&self, k: T) -> i32 {
        use crate::tunables as t;
        let p = &self.engine.search_params;
        match k {
            T::Asp => t::aspiration_window(), T::Cut => p.lmr_cut_node_1024, T::Prio => t::lmr_priority_1024(), T::Nmp => p.null_reduction_base_1024,
            T::Rfp2 => p.reverse_futility_margin_d2, T::Rfp3 => p.reverse_futility_margin_d3, T::Fut => p.futility_margin_d1, T::SeeQ => t::see_quiet_margin(),
            T::Sem => t::se_margin_per_depth_16(), T::TtPv => t::tt_pv_lmr_1024(), T::Child => t::lmr_child_eval_1024(), T::Extra => t::lmr_extra_1024(),
            T::SeDbl => t::se_double_margin(), T::FullPct => t::margin_full_pct(),
        }
    }
    // The root of the shared rules is not used here: the engine's own has the clock, threads and output.
    pub(crate) fn no_move(&mut self, _: bool) { unreachable!() }
    pub(crate) fn next_depth(&mut self, _: i32) -> i32 { unreachable!() }
    pub(crate) fn last_score(&self) -> i32 { unreachable!() }
    pub(crate) fn order_root(&mut self, _: Move, _: i32) { unreachable!() }
    pub(crate) fn root_move(&self, _: i32) -> Move { unreachable!() }
    pub(crate) fn root_mark(&mut self) { unreachable!() }
    pub(crate) fn root_count(&mut self, _: Move, _: i32) { unreachable!() }
    pub(crate) fn depth_done(&mut self, _: i32, _: Move, _: i32) { unreachable!() }
}
/// Out of line: four places in the rules ask for it.
#[inline(never)]
fn fill(at: &mut MaybeUninit<MovePicker>, board: &crate::Board, engine: &EngineState, tt_move: Option<Mv>, maps: Option<ThreatMaps>, buf: &mut Vec<Mv>) {
    at.write(MovePicker::new(board, engine, tt_move, None, None, &[None, None], None, maps, buf));
}
#[inline(always)]
fn bound_of(b: i32) -> Bound { match b { LOWER => Bound::Lower, UPPER => Bound::Upper, _ => Bound::Exact } }

/// The engine's `negamax` as its root calls it, by the shared rules.
#[inline(never)]
pub(super) fn negamax(
    board: &mut crate::Board, depth: i32, alpha: i32, beta: i32, ply: usize, search: &mut super::Search, engine: &mut EngineState, rep: &mut Vec<u64>, key: u64,
    prev: Option<Mv>, allow_null: bool, known_check: Option<bool>, cut: bool,
) -> i32 {
    let check = known_check.unwrap_or_else(|| board.is_in_check(board.side_to_move));
    let mut s = Search { board, of: search, engine, rep, key, ply, undo: [const { MaybeUninit::uninit() }; UNDOS] };
    super::shared::negamax(&mut s, ply as i32, depth, alpha, beta, raw(prev), allow_null, check, cut, 0, 0)
}
