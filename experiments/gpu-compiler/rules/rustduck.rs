//! The search rules of Rustduck, written once. rustc compiles this file as it is, as part of the engine; a small compiler
//! (rulec.py, repository engine-learning, experiments/gpu-compiler) makes the graphics card's program from the same text.
//!
//! To change the search, edit this file. It is an ordinary recursive search in a subset of Rust: `let`, `if`, `loop`, `while`,
//! `for` without a call of the search inside, early returns, plain functions of numbers, calls of the search as `x = f(..)`,
//! `x = -f(..)` or `return f(..)`. Everything about boards, moves, tables, threads and time is behind `s.` (`runtime.rs` here,
//! `rt.h` on the card). `name()` without `s.` is a constant of `tunables.rs`, `p.name` a value of `SearchParams`.
//! What the card leaves out (endgame tables, stopping, options that are off) is said in the compiler's lists, not here.
use super::runtime::*;

// ---- Numbers only: used by the search below and by both runtimes ----

/// Scores from here on come from a tablebase or a mate, also after a pruning margin was taken off (24,387 for a tablebase
/// win was seen). The net's own scores end at 20,000.
pub(crate) const DECIDED_SCORE: i32 = 22_500;
/// Safety stop: a mate found by the null move comes back cut to the window edge, so the score does not always tell how far
/// away the result lies.
pub(crate) const ASPIRATION_STEP_FAILS: i32 = 40;
/// Bound of the quiet, continuation and capture histories, and the unit of the options that read them (*HistMul*).
pub(crate) const HIST_UNIT: i32 = 16_384;
/// Tablebase results, also with a pruning margin taken off. Above TB_WIN, below the mates, lie only mates less such a margin.
pub(crate) const TB_FLOOR: i32 = 24_000;
/// Highest fifty-move clock at which a stored tablebase score is reused. Half the count is more than most wins need, and refusing
/// them at every clock would throw away the savings of the tables.
pub(crate) const TB_CLOCK: i32 = 50;
/// Non-pawn material against its middle is held to this either way (`fullness`).
pub(crate) const FULL_SPAN: i32 = 22;

/// Reverse futility pruning up to this depth.
pub(crate) const RFP_MAX_DEPTH: i32 = 7;

/// The new place of a window edge that `score` failed (written for the upper edge; the lower one passes negated values).
/// Ordinary scores move it by `step`. A decided score lies thousands of points from an ordinary edge: stepping there took
/// hundreds of searches, so the side opens at once.
pub(crate) fn widened_edge(edge: i32, score: i32, step: i32, fails: i32) -> i32 {
    if score >= DECIDED_SCORE || abs(edge) >= DECIDED_SCORE || fails > ASPIRATION_STEP_FAILS { INF } else { min(edge + step, INF) }
}
/// `margin` with MarginFullPct % more on a full board and as much less on an empty one.
pub(crate) fn by_fullness(margin: i32, full: i32) -> i32 { margin + margin * margin_full_pct() * full / (100 * FULL_SPAN) }
pub(crate) fn lift(v: i32, floor: bool) -> i32 { if floor { max(v, 0) } else { v } }
/// Quiets looked at before the move-count prune, at depths 1 to 3. At least one: a node with every move pruned has no score.
pub(crate) fn lmp_limit(p: &SearchParams, depth: i32) -> i32 {
    if depth == 1 { max(p.lmp_limit_d1, 1) } else if depth == 2 { max(p.lmp_limit_d2, 1) }
    else if depth == 3 { max(p.lmp_limit_d3, 1) } else { 2147483647 }
}
pub(crate) fn tt_cuts(tt: u64, ply: i32, alpha: i32, beta: i32) -> bool {
    let v = from_tt(tt_score(tt), ply);
    let b = tt_bound(tt);
    b == EXACT || (b == LOWER && v >= beta) || (b == UPPER && v <= alpha)
}
/// Whether a stored mate or tablebase score can still be trusted at this fifty-move clock, which the position's key leaves out.
/// `score` is as stored: a mate's distance counts from this position, not from the root. An entry cannot prove a zeroing move on
/// the line, so a mate that would run past 100 is searched again; mate exactly on the hundredth halfmove still takes precedence.
/// A tablebase score comes from a table read at clock zero and does not say how long the win takes: not reused above TB_CLOCK.
pub(crate) fn fits_clock(score: i32, clock: i32) -> bool {
    abs(score) < TB_FLOOR || (if abs(score) >= MATE - 1000 { MATE - abs(score) <= 100 - clock } else { abs(score) > TB_WIN || clock <= TB_CLOCK })
}
/// Tightens a static eval with the table entry's score, if that is not a mate or a tablebase score the clock has overtaken.
pub(crate) fn refined(tt: u64, v: i32, ply: i32, clock: i32) -> i32 {
    if tt == 0 { return v; }
    let t = from_tt(tt_score(tt), ply);
    let b = tt_bound(tt);
    if abs(t) >= MATE - 1000 || !fits_clock(tt_score(tt), clock) { v } else if b == LOWER { max(v, t) } else if b == UPPER { min(v, t) } else { t }
}
/// Plies to extend a singular move whose alternatives stayed `gap` below the singular beta: two when far below, not at PV nodes.
pub(crate) fn singular_plies(gap: i32, pv: bool) -> i32 { if !pv && gap > se_double_margin() { 2 } else { 1 } }
/// The late move reduction in 1/1024 ply: `base` from the table and every term in the same unit.
pub(crate) fn late_reduction(p: &SearchParams, base: i32, depth: i32, extra: bool, gives_check: bool, history: i32, cut: bool, pv: bool, was_pv: bool,
                  improving: bool, near_alpha: bool) -> i32 {
    let mut r = base - history;
    if extra { r += lmr_extra_1024(); }
    if gives_check { r -= lmr_check_1024(); }  // more forcing than ordinary quiets
    if cut { r += p.lmr_cut_node_1024; }
    if pv { r -= p.lmr_pv_node * 1024; }
    if !pv && !cut && lmr_all_node_slope_1024() != 0 { r += lmr_all_node_slope_1024() * max(depth - lmr_all_node_min_depth(), 0); }
    if was_pv { r -= tt_pv_lmr_1024(); }
    if !improving { r += p.lmr_not_improving * 1024 + lmr_not_improving_1024(); }
    if near_alpha { r -= lmr_child_eval_1024(); }  // this is where a reduction hides a fail high
    r
}
/// As whole plies, leaving at least one to search.
pub(crate) fn whole_plies(r: i32, depth: i32) -> i32 { clamp((r + lmr_round_1024()) >> 10, 0, max(depth - 2, 0)) }
/// A tablebase result; wins and losses sit below mate scores.
pub(crate) fn tables_score(wdl: i32, ply: i32) -> i32 { if wdl == 2 { TB_WIN - ply } else if wdl == -2 { ply - TB_WIN } else { clamp(wdl, -1, 1) } }
pub(crate) fn tables_bound(wdl: i32) -> i32 { if wdl == 2 { LOWER } else if wdl == -2 { UPPER } else { EXACT } }

// Order of moves.
/// Winning captures: victim first, then the exchange, then the cheapest attacker. Losing ones: how close to equal, then victim and attacker.
pub(crate) fn capture_score(victim: i32, attacker: i32, exchange: i32) -> i32 {
    if exchange >= 0 { (victim * 16 + exchange) * 1024 - min(attacker, 1023) } else { exchange * 16 + victim - attacker }
}
pub(crate) fn refutation_bonus(k0: bool, k1: bool, counter: bool) -> i32 { if k0 { 30_000 } else if counter { 20_000 } else if k1 { 10_000 } else { 0 } }
/// Quiets that are looked at before the others.
pub(crate) fn comes_first(refutation: bool, history: i32, continuation: i32) -> bool { refutation || history > 0 || continuation > 0 }
/// `bonus`: refutation, promotion, castling, less a pawn.
pub(crate) fn quiet_score(first: bool, history: i32, continuation: i32, bonus: i32, escape: i32) -> i32 {
    let v = history + continuation + bonus;
    (if first { v } else { max(v, history) }) + escape
}
pub(crate) fn root_score(table_move: bool, capture: bool, exchange: i32, history: i32, bonus: i32, escape: i32) -> i32 {
    if table_move { 2_000_000 } else if capture { 1_000_000 + exchange * 12 } else { history + bonus + escape }
}

// Histories and the correction of the static eval.
/// Linear in depth: 82% of fail highs happen at depth 1 to 3.
pub(crate) fn history_bonus(depth: i32) -> i32 { min(history_bonus_mul() * depth, history_bonus_max()) }
/// Large values move less in their own direction and more against it, so entries stay within `limit`.
pub(crate) fn aged(v: i32, delta: i32, limit: i32) -> i32 { v + delta - v * abs(delta) / limit }
/// The net's value fades towards 0 as the fifty-move clock runs.
pub(crate) fn faded(raw: i32, clock: i32, div: i32) -> i32 { raw * (div - min(clock, 100)) / div }
pub(crate) fn correction(pawn: i32, white: i32, black: i32, minor: i32, cont: i32) -> i32 {
    (corr_weight_pawn() * pawn + corr_weight_nonpawn() * white + corr_weight_nonpawn() * black + corr_weight_minor() * minor + corr_weight_cont() * cont) >> 10
}
/// Does a node's result say something about its static eval's error? Tablebase and mate scores do not; captures are left out by the caller.
pub(crate) fn teaches(best: i32, eval: i32, bound: i32) -> bool {
    abs(best) < TB_WIN - MAX_PLY && !(bound == LOWER && best <= eval) && !(bound == UPPER && best >= eval)
}
pub(crate) fn correction_step(residual: i32, depth: i32) -> i32 { clamp(residual * depth / corr_bonus_depth_div(), -(corr_limit() / 4), corr_limit() / 4) }

// ---- Quiescence ----

/// `handed`: the same position from `negamax`, which has counted it and looked for draws.
pub(crate) fn quiescence(s: &mut Search, ply: Ply, mut alpha: Score, beta: Score, prev: Move, check: bool, handed: bool) -> Score {
    if s.recorded(0, -1) { return s.record_quiescence(ply, alpha, beta, prev, check, handed); }
    let mut floor = false;
    if !handed {
        let draw = s.enter(alpha < 0, 0, false);
        if s.stopped() { return 0; }
        if draw != 0 {
            if draw == FIFTY && check { return if s.any_move() { 0 } else { ply - MATE }; }
            if draw == KNIGHTS { return s.two_knights(); }
            if draw != UPCOMING || beta <= 0 { return 0; }
            alpha = 0;
            floor = true;
        }
    }
    let alpha0: Score = alpha;
    let tt = s.probe(check, prev);
    let tt_move: Move = tt_best(tt);
    if tt != 0 && tt_cuts(tt, ply, alpha, beta) && fits_clock(tt_score(tt), s.clock()) { return lift(from_tt(tt_score(tt), ply), floor); }
    // Fail-soft: `best` is the highest score seen, standing pat included, and what a fail-low node returns.
    let mut best: Score = if floor { 0 } else { -INF };
    let mut best_move: Move = 0;
    let mut raw: Eval = 0;
    let mut pk: Picker = lists();
    let thr: Board;
    if check {
        thr = s.gen(&mut pk, EVASIONS, tt_move);
        if pk.n == 0 { return ply - MATE; }
    } else {
        let mut corr: Corr = s.corrections(prev);
        raw = if tt != 0 { tt_eval(tt) } else { NONE };
        if raw == NONE { raw = s.eval(); }
        // Stand pat on the corrected eval; the table keeps the raw one.
        let se: Eval = refined(tt, s.corrected(&mut corr, raw), ply, s.clock());
        // Stalemate: only a side left with king and pawns is examined.
        if se >= beta { return if s.has_pieces() || s.any_move() { se } else { 0 }; }
        best = max(best, se);
        alpha = max(alpha, se);
        thr = s.gen(&mut pk, CAPTURES, tt_move);
        if pk.n == 0 { return if s.has_pieces() || s.any_move() { best } else { 0 }; }
    }
    loop {
        if pk.quiets_wait() { s.score(&mut pk, 0, 0, 0, 0, thr); }
        let mv = s.pick(&mut pk, tt_move);
        if mv == 0 { break; }
        // In check every evasion is needed, even a losing capture.
        if !check && pk.stage == TT && !s.see_ge(mv, 0) { continue; }
        let gives = s.make(&mut pk, mv);
        let v = -quiescence(s, ply + 1, -beta, -alpha, mv, gives, false);
        s.unmake();
        if s.stopped() { return 0; }
        if v >= beta {
            s.store(0, v, !check, raw, LOWER, mv, false);
            return v;
        }
        best = max(best, v);
        if v > alpha { alpha = v; best_move = mv; }
    }
    if best == -INF { best = alpha; }
    s.store(0, best, !check, raw, if best <= alpha0 { UPPER } else { EXACT }, if best_move != 0 { best_move } else { tt_move }, false);
    return best;
}

// ---- The main search ----

/// `cut`: a null-window node whose parent expects it to fail high. `ex`: the move a singular test leaves out (0: none).
/// `xs`: plies of singular extension on the path from the root.
pub(crate) fn negamax(s: &mut Search, ply: Ply, mut depth: Depth, mut alpha: Score, mut beta: Score, prev: Move, allow_null: bool,
           check: bool, cut: bool, ex: Move, xs: Count) -> Score {
    if s.recorded(ex, xs) { return s.record_negamax(ply, depth, alpha, beta, prev, allow_null, check, cut, ex, xs); }
    let draw = s.enter(alpha < 0, ex, true);
    if s.stopped() { return 0; }
    let mut floor = false;
    if draw != 0 {
        if s.too_deep(draw) { return s.plain_eval(); }
        if draw == FIFTY && check { return if s.any_move() { 0 } else { ply - MATE }; }
        if draw == KNIGHTS { return s.two_knights(); }
        if draw != UPCOMING || beta <= 0 { return 0; }
        // The side to move can repeat, so the node is worth at least the draw score: search with alpha raised to it and never
        // report less. A value below 0 would tell the parent its opponent cannot draw here. The table keeps the bound without
        // the floor: the draw depends on the path, the subtree's bound does not.
        alpha = 0;
        floor = true;
    }
    if check { depth += 1; }
    alpha = max(alpha, ply - MATE);
    beta = min(beta, MATE - ply - 1);
    if alpha >= beta { return lift(alpha, floor); }
    if depth <= 0 {
        if ex == 0 {
            if !floor { return quiescence(s, ply, alpha, beta, prev, check, true); }
            let v = quiescence(s, ply, alpha, beta, prev, check, true);
            return max(v, 0);
        }
        depth = 1;  // quiescence would search the move left out
    }
    let alpha0: Score = alpha;
    let pv = beta - alpha > 1;
    let tt = s.probe(check, prev);
    let tt_move: Move = tt_best(tt);
    let tt_pv = pv || tt_was_pv(tt);
    // Without a stored move this node takes the ply below, so its search is exactly as deep as an entry one ply shallower.
    if tt != 0 && ex == 0 && !pv && tt_depth(tt) >= (if tt_move == 0 && depth >= iir_min_depth() { depth - 1 } else { depth })
        && tt_cuts(tt, ply, alpha, beta) && fits_clock(tt_score(tt), s.clock()) { return lift(from_tt(tt_score(tt), ply), floor); }
    // Endgame tables, only right after a zeroing move, where their fifty-move rule is exact.
    if ex == 0 && s.tables() {
        let wdl = s.probe_tables();
        if wdl != NONE {
            let v = tables_score(wdl, ply);
            let b = tables_bound(wdl);
            if b == EXACT || (b == LOWER && v >= beta) || (b == UPPER && v <= alpha) {
                s.store(min(depth + 6, MAX_PLY), v, false, 0, b, 0, false);
                return lift(v, floor);
            }
        }
    }

    // raw: the net's value, which the table keeps. se: corrected and tightened by the table's bound; drives every pruning decision.
    let mut raw: Eval = 0;
    let mut se: Eval = 0;
    let mut improving = false;  // our static eval beats the one from our previous move
    let mut corr: Corr = no_corr();
    if allow_null && ex == 0 && depth >= 3 && !check && !pv { s.expect_null(); }
    let full: Ext = if lmr_full_1024() != 0 || margin_full_pct() != 0 { s.fullness() } else { 0 };
    if check {
        s.set_eval(NO_EVAL);
        if tt_move == 0 && depth >= iir_min_depth() { depth -= 1; }
    } else {
        corr = s.corrections(prev);
        raw = if tt != 0 { tt_eval(tt) } else { NONE };
        if raw == NONE { raw = s.eval(); }
        se = refined(tt, s.corrected(&mut corr, raw), ply, s.clock());
        s.set_eval(se);
        improving = s.is_improving(se);
        if ex == 0 && !pv {
            if depth <= 2 && se + (if depth == 1 { razor_margin_d1() } else { razor_margin_d2() }) <= alpha {  // razoring
                if !floor { return quiescence(s, ply, alpha, beta, prev, false, true); }
                let v = quiescence(s, ply, alpha, beta, prev, false, true);
                return max(v, 0);
            }
            if depth <= RFP_MAX_DEPTH && abs(beta) < MATE - 1000 {  // reverse futility
                let mut margin = if depth == 1 { s.params().reverse_futility_margin_d1 } else if depth == 2 { s.params().reverse_futility_margin_d2 }
                    else { s.params().reverse_futility_margin_d3 + (depth - 3) * rfp_deep_step() };
                if improving { margin -= margin / 4; }
                if se - by_fullness(margin, full) >= beta { return lift(se, floor); }
            }
        }
        // No stored move: the node is likely poorly ordered, so it is searched a ply shallower. After the prunes above, which are
        // decided on the true depth, before the null move and the moves.
        if tt_move == 0 && depth >= iir_min_depth() { depth -= 1; }
        if allow_null && ex == 0 && depth >= 3 && !pv && se >= beta + nmp_eval_margin() && s.has_pieces() {
            let null_save: Depth = s.make_null();
            let less = 1 + (s.params().null_reduction_base_1024 + depth * s.params().null_reduction_depth_1024) / 1024;
            let v = -negamax(s, ply + 1, depth - less, -beta, -beta + 1, 0, false, false, !cut, 0, xs);
            s.unmake_null(null_save);
            if s.stopped() { return 0; }
            // A mate found after passing is not proven for the real position.
            if v >= beta { return lift(if v >= MATE - MAX_PLY { beta } else { v }, floor); }
        }
        // ProbCut: a good capture that beats beta by a wide margin in quiescence and in a shallow search.
        if ex == 0 && !pv && depth >= probcut_min_depth() && abs(beta) < MATE - 2 * MAX_PLY
            && !(tt != 0 && tt_depth(tt) >= depth - 3 && from_tt(tt_score(tt), ply) < beta + probcut_margin()) {
            let mut pk: Picker = lists();
            s.gen(&mut pk, PROBCUT, tt_move);
            loop {
                if pk.n == 0 { break; }
                let mv = s.pick(&mut pk, tt_move);
                if mv == 0 { break; }
                if !s.see_ge(mv, beta + probcut_margin() - se) { continue; }
                let gives = s.make(&mut pk, mv);
                let mut v = -quiescence(s, ply + 1, -(beta + probcut_margin()), -(beta + probcut_margin()) + 1, mv, gives, false);
                if v >= beta + probcut_margin() && !s.stopped() {
                    v = -negamax(s, ply + 1, depth - 4, -(beta + probcut_margin()), -(beta + probcut_margin()) + 1, mv, true, gives, !cut, 0, xs);
                }
                s.unmake();
                if s.stopped() { return 0; }
                if v >= beta + probcut_margin() {
                    s.store(depth - 3, v, true, raw, LOWER, mv, tt_pv);
                    return lift(v, floor);
                }
            }
        }
    }

    let mut pk: Picker = lists();
    let thr = s.gen(&mut pk, ALL, tt_move);
    if pk.n == 0 { return lift(if check { ply - MATE } else { 0 }, floor); }
    let counter = s.counter(prev);
    let k0 = s.killer(0);
    let k1 = s.killer(1);
    let mut best: Score = -INF;
    let mut best_move: Move = 0;
    let mut idx: Count = 0;
    let mut quiets: Count = 0;
    let mut captures: Count = 0;
    // What a quiet can reach at most, by the futility rule: one value for the node, worked out only where the rule may apply.
    let reach: Eval = if check || depth > futility_max_depth() { 0 } else { se + futility_base() + by_fullness(s.params().futility_margin_d1 * depth / 2, full) };
    // Without a history in that value and with a fixed alpha, once a move has been searched either no ordinary quiet passes or
    // all do. Where none does, only checks, killers and the counter move are left to look at.
    let mut futile = !check && beta - alpha <= 1 && depth <= futility_max_depth() && futility_hist_mul() == 0 && lmp_hist_mul_16() == 0 && reach <= alpha;
    loop {
        if pk.quiets_wait() {
            if futile && idx > 0 && !s.any_special(&mut pk, k0, k1, counter, ex) {
                pk.drop_waiting();
                if best <= 1000 - MATE || idx < lmp_limit(s.params(), depth) { best = max(best, reach); }
            } else {
                s.score(&mut pk, k0, k1, counter, prev, thr);
            }
        }
        let mv = s.pick(&mut pk, tt_move);
        if mv == 0 { break; }
        if mv == ex { continue; }
        let mut ext: Ext = 0;
        // Singular: is any other move as good as the table's? At most one ply of extension per SePathPliesX4 / 4 plies of the path.
        if pk.stage == TT && ex == 0 && xs * se_path_plies_x4() < 4 * ply && depth >= se_min_depth() && tt_bound(tt) != UPPER
            && tt_depth(tt) >= depth - se_tt_depth_slack() && abs(from_tt(tt_score(tt), ply)) < MATE - MAX_PLY {
            let below = from_tt(tt_score(tt), ply) - se_margin_per_depth_16() * depth / 16;
            // `depth` already carries this node's check extension and the test enters the node again.
            let v = negamax(s, ply, (depth - se_verify_depth_offset()) / 2 - (check as i32), below - 1, below, prev, false, check, cut, mv, xs);
            if s.stopped() { return 0; }
            let far = from_tt(tt_score(tt), ply);
            let edge = far - se_margin_per_depth_16() * depth / 16;
            if v < edge { ext = singular_plies(edge - v, beta - alpha0 > 1); }
            else if edge >= beta && beta - alpha <= 1 { return lift(edge - (edge - beta) * se_multicut_blend_16() / 16, floor); }  // two moves beat beta
            else if far >= beta { ext = -s.params().se_negative_extension; }
        }
        let stage = pk.stage;
        let quiet = if stage == TT { !(is_queening(mv) || s.is_capture(mv)) } else { stage == PRIORITY || stage == QUIET };
        let exempt = quiet && (mv == k0 || mv == k1 || mv == counter);
        // The options that couple prunes and reductions to the quiet histories; all off by default.
        let coupled: i32 = if quiet && lmp_hist_mul_16() | futility_hist_mul() | see_quiet_hist_mul() | lmr_hist_continuous() != 0 { s.quiet_history(&pk, mv, prev, thr) } else { 0 };
        if !check && beta - alpha <= 1 {
            if quiet && !exempt {
                // Not while every move searched so far is mated: the pruned moves never had a chance to refute that.
                if depth <= 3 && best > 1000 - MATE
                    && idx >= (if lmp_hist_mul_16() == 0 { lmp_limit(s.params(), depth) } else { lmp_with_history(s.params(), depth, coupled) }) {
                    if lmp_hist_mul_16() == 0 { pk.drop_quiets(); }
                    continue;
                }
                if idx > 0 {
                    let hope = reach + coupled * futility_hist_mul() / HIST_UNIT;
                    if depth <= futility_max_depth() && hope <= alpha && !s.gives_check(&mut pk, mv) {
                        best = max(best, hope);  // fail-soft: the pruned move is assumed to score up to this
                        if futile {
                            futile = false;
                            s.retain(&mut pk, k0, k1, counter);
                        }
                        continue;
                    }
                    // Quiets that hang material. `safe`: a move between two squares the opponent does not attack loses nothing.
                    if depth <= see_quiet_max_depth() && best > 1000 - MATE {
                        let least = -(see_quiet_margin() * depth * depth + coupled * see_quiet_hist_mul() / HIST_UNIT);
                        if !(least <= 0 && s.safe(&pk, thr, mv)) && !s.see_ge(mv, least) { continue; }
                    }
                }
            }
            // A rook taking a minor piece is kept at depth 1: it proves right more often than other losing captures.
            if stage == BAD && depth <= see_capture_max_depth() && idx > 0 && best > 1000 - MATE && !(depth == 1 && s.rook_takes_minor(mv))
                && !s.see_ge(mv, -see_capture_margin() * depth - s.capture_history(mv) / capture_history_see_div()) { continue; }
        }
        let late = quiet && !check && depth >= s.params().lmr_min_depth && idx >= s.params().lmr_min_move_index;
        let good = late && (exempt || (lmr_hist_continuous() == 0 && s.quiet_is_good(mv, prev, thr)));  // read before the move is made
        let gives = s.make(&mut pk, mv);
        let mut v: Score;
        let path: Count = if ext > 0 { min(255, xs + ext) } else { xs };
        if idx == 0 {
            v = -negamax(s, ply + 1, depth - 1 + ext, -beta, -alpha, mv, true, gives, beta - alpha0 <= 1 && !cut, 0, path);
        } else {
            let mut red: Depth = 0;
            if late {
                let mut near = false;  // the position after the move is not far below alpha
                if !gives { near = -s.eval_child() > alpha - lmr_child_eval_margin(); }
                let history = if lmr_hist_continuous() != 0 && !exempt { lmr_hist_offset_1024() + coupled * lmr_hist_mul_1024() / HIST_UNIT }
                    else if good { lmr_priority_1024() } else { 0 };
                let extra = depth >= s.params().lmr_extra_depth && idx >= s.params().lmr_extra_move_index;
                let base = s.lmr(min(depth, 63), min(idx, 63)) + lmr_full_1024() * full / FULL_SPAN;
                red = whole_plies(late_reduction(s.params(), base, depth, extra, gives, history, cut, beta - alpha0 > 1, tt_pv && beta - alpha0 <= 1, improving, near), depth);
            } else if lmr_capture_1024() > 0 && !quiet && !check && depth >= s.params().lmr_min_depth && idx >= s.params().lmr_min_move_index
                && (stage == BAD || (lmr_capture_bad_only() == 0 && stage == GOOD)) {
                let mut r = s.lmr(min(depth, 63), min(idx, 63)) * lmr_capture_1024() / 1024;
                if gives { r -= lmr_check_1024(); }
                if cut { r += s.params().lmr_cut_node_1024; }
                red = whole_plies(r, depth);
            }
            v = -negamax(s, ply + 1, max(depth - 1 - red, 0), -alpha - 1, -alpha, mv, true, gives, red > 0 || !cut, 0, path);
            if red > 0 && v > alpha && !s.stopped() {
                v = -negamax(s, ply + 1, depth - 1, -alpha - 1, -alpha, mv, true, gives, !cut, 0, path);
            }
            if v > alpha && v < beta && !s.stopped() {
                v = -negamax(s, ply + 1, depth - 1, -beta, -alpha, mv, true, gives, false, 0, path);
            }
        }
        s.unmake();
        if s.stopped() { return 0; }
        if v > best { best = v; best_move = mv; }
        if v > alpha { alpha = v; }
        if alpha >= beta {
            // Update sizes in % of the bonus (all 100 by default).
            let bonus = history_bonus(depth);
            let malus = bonus * history_malus_pct() / 100;
            if !quiet && s.is_capture(mv) { s.add_capture(mv, bonus * capture_history_bonus_pct() / 100); }
            for i in 0..captures { s.add_capture(s.tried(&pk, pk.n - 1 - i), -(bonus * capture_history_malus_pct() / 100)); }
            if quiet {
                s.set_counter(prev, mv);
                s.set_killer(mv);
                s.add_quiet(&pk, mv, prev, thr, bonus, bonus * cont_history_pct() / 100);
                for i in 0..quiets { s.add_quiet(&pk, s.tried(&pk, i), prev, thr, -malus, -(malus * cont_history_pct() / 100)); }
            }
            if ex == 0 {
                if !check { s.correct(&corr, depth, best, best_move, LOWER); }
                s.store(depth, alpha, !check, raw, LOWER, best_move, tt_pv);
            }
            return lift(alpha, floor);
        }
        if quiet { s.set_tried(&mut pk, quiets, mv); quiets += 1; }
        else if s.is_capture(mv) { let at = pk.n - 1 - captures; s.set_tried(&mut pk, at, mv); captures += 1; }
        idx += 1;
    }
    if ex != 0 { return lift(if best == -INF { alpha } else { best }, floor); }
    let bound = if best <= alpha0 { UPPER } else { EXACT };
    if !check { s.correct(&corr, depth, best, best_move, bound); }
    // A fail-low node's best move is only the highest of scores that all failed low: none is stored, so the entry keeps an older proven one.
    s.store(depth, best, !check, raw, bound, if bound == UPPER { 0 } else { best_move }, tt_pv);
    return lift(best, floor);
}
/// Good history lets a quiet through the move-count gate later, bad history closes it sooner.
pub(crate) fn lmp_with_history(p: &SearchParams, depth: i32, coupled: i32) -> i32 {
    max((if depth == 1 { p.lmp_limit_d1 } else if depth == 2 { p.lmp_limit_d2 } else { p.lmp_limit_d3 }) + coupled * lmp_hist_mul_16() / (16 * HIST_UNIT), 1)
}

// ---- The root ----

/// The root's moves, once, in the window `low` to `high`. The best move is kept by the runtime (`set_window_move`).
pub(crate) fn search_window(s: &mut Search, ply: Ply, n: Count, check: bool, depth: Depth, low: Score, high: Score) -> Score {
    let tt = s.probe(check, 0);
    let tt_move: Move = s.root_move_first(tt_best(tt));
    if check { s.set_eval(NO_EVAL); }
    else {
        let mut corr: Corr = s.corrections(0);
        let mut raw: Eval = if tt != 0 { tt_eval(tt) } else { NONE };
        if raw == NONE { raw = s.eval(); }
        let se: Eval = refined(tt, s.corrected(&mut corr, raw), 0, s.clock());
        s.set_eval(se);
    }
    s.order_root(tt_move, n);
    let mut alpha: Score = low;
    let mut best: Score = -INF;
    let mut best_move: Move = 0;
    let mut idx: Count = 0;
    loop {
        if s.told_to_stop() { return 0; }
        let mv = s.root_move(idx);
        s.root_mark();
        let gives = s.make_root(mv);
        let mut v: Score;
        if idx == 0 { v = -negamax(s, ply + 1, depth - 1, -high, -alpha, mv, true, gives, false, 0, 0); }
        else {
            let red = idx >= 4 && depth >= 5;  // late moves a ply shallower first
            v = -negamax(s, ply + 1, depth - 1 - (red as i32), -alpha - 1, -alpha, mv, true, gives, true, 0, 0);
            if red && v > alpha && !s.stopped() { v = -negamax(s, ply + 1, depth - 1, -alpha - 1, -alpha, mv, true, gives, true, 0, 0); }
            if v > alpha && v < high && !s.stopped() { v = -negamax(s, ply + 1, depth - 1, -high, -alpha, mv, true, gives, false, 0, 0); }
        }
        s.unmake();
        if s.stopped() { return 0; }
        s.root_count(mv, n);
        if v > best { best = v; best_move = mv; }
        if v > alpha { alpha = v; }
        idx += 1;
        if alpha >= high || idx >= n { break; }
    }
    let bound = if best <= low { UPPER } else if best >= high { LOWER } else { EXACT };
    s.set_window_move(best_move);
    s.store_root(depth, best, bound, if bound == UPPER { 0 } else { best_move });
    return best;
}

/// One depth, with a window around the last depth's score that is widened and searched again when the score lies outside.
pub(crate) fn aspiration(s: &mut Search, ply: Ply, n: Count, check: bool, depth: Depth, last: Score) -> Score {
    let mut low: Score = -INF;
    let mut high: Score = INF;
    // A helper thread whose first depth is 4 or more has no score yet.
    if depth >= 4 && last > -INF { low = last - aspiration_window(); high = last + aspiration_window(); }
    let mut widen: i32 = aspiration_window() * aspiration_widen_mul();
    let mut fails: Count = 0;
    let mut best: Score;
    loop {
        best = search_window(s, ply, n, check, depth, low, high);
        if s.stopped() { return 0; }
        if depth < 4 || (best > low && best < high) { break; }
        fails += 1;
        if best <= low { low = -widened_edge(-low, -best, widen, fails); } else { high = widened_edge(high, best, widen, fails); }
        if aspiration_widen_growth_pct() != 0 { widen = min(widen + widen * aspiration_widen_growth_pct() / 100, INF); }
    }
    return best;
}

/// Iterative deepening. The runtime says which depth comes next, 0 to end: it has the clock, the node limits and the other threads.
pub(crate) fn root(s: &mut Search, ply: Ply, n: Count, check: bool) -> Score {
    if n == 0 { s.no_move(check); return 0; }
    loop {
        let depth = s.next_depth(n);
        if depth == 0 { return 0; }
        let last = s.last_score();
        let best = aspiration(s, ply, n, check, depth, last);
        if s.stopped() { return 0; }
        let best_move: Move = s.window_move();
        s.depth_done(best, best_move, n);
    }
}
