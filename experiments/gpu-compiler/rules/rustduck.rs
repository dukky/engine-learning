// The search rules of Rustduck 1.1, once, as an ordinary recursive search in a subset of Rust (see ../README.md).
// rulec.py makes from it the recursive CPU form and the state machine for the graphics card.
use crate::runtime::*;

fn lmp_limit(d: i32) -> i32 { if d == 1 { 6 } else if d == 2 { 9 } else if d == 3 { 13 } else { 2147483647 } }
fn by_fullness(m: i32, full: i32, pct: i32) -> i32 { m + m * pct * full / 2200 }  // more or less by how full the board is
fn lift(v: i32, floor: bool) -> i32 { if floor { max(v, 0) } else { v } }
fn tt_cuts(tt: u64, ply: i32, alpha: i32, beta: i32) -> bool {
    let v = from_tt(tt_score(tt), ply);
    let b = tt_bound(tt);
    b == EXACT || (b == LOWER && v >= beta) || (b == UPPER && v <= alpha)
}
fn root_edge(edge: i32, score: i32, step: i32, fails: i32) -> i32 {
    if score >= 22500 || edge >= 22500 || edge <= -22500 || fails > 40 { INF } else { min(edge + step, INF) }
}

fn quiescence(s: &mut Search, ply: Ply, mut alpha: Score, beta: Score, prev: Move, check: bool, handed: bool) -> Score {
    let mut floor = false;
    if !handed {
        let draw = s.enter(alpha < 0, 0);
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
    let tt = s.probe();
    let tt_move: Move = tt_best(tt);
    if tt != 0 && tt_cuts(tt, ply, alpha, beta) && s.fits(tt) { return lift(from_tt(tt_score(tt), ply), floor); }
    let mut best: Score = if floor { 0 } else { -INF };
    let mut best_move: Move = 0;
    let mut raw: Eval = 0;
    let mut corr: Corr = no_corr();
    let mut pk: Picker = lists();
    let thr: Board;
    if check {
        thr = s.gen(&mut pk, EVASIONS, tt_move);
        if pk.n == 0 { return ply - MATE; }
    } else {
        corr = s.corrections(prev);
        raw = if tt != 0 { tt_eval(tt) } else { NONE };
        if raw == NONE { raw = s.eval(); }
        let se: Eval = refine(tt, s.corrected(&mut corr, raw), ply);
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

fn negamax(s: &mut Search, ply: Ply, mut depth: Depth, mut alpha: Score, mut beta: Score, prev: Move, allow_null: bool,
           check: bool, cut: bool, ex: Move, xs: Count) -> Score {
    let draw = s.enter(alpha < 0, ex);
    if s.stopped() { return 0; }
    let mut floor = false;
    if draw != 0 {
        if draw == FIFTY && check { return if s.any_move() { 0 } else { ply - MATE }; }
        if draw == KNIGHTS { return s.two_knights(); }
        if draw != UPCOMING || beta <= 0 { return 0; }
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
        depth = 1;
    }
    let alpha0: Score = alpha;
    let pv = beta - alpha > 1;
    let tt = s.probe();
    let tt_move: Move = tt_best(tt);
    let tt_pv = pv || tt_was_pv(tt);
    if tt != 0 && ex == 0 && !pv && tt_depth(tt) >= (if tt_move == 0 && depth >= 4 { depth - 1 } else { depth })
        && tt_cuts(tt, ply, alpha, beta) && s.fits(tt) { return lift(from_tt(tt_score(tt), ply), floor); }

    let mut raw: Eval = 0;
    let mut se: Eval = 0;
    let mut improving = false;
    let mut corr: Corr = no_corr();
    if allow_null && ex == 0 && depth >= 3 && !check && !pv { s.expect_null(); }
    let full: Ext = s.fullness();
    if check {
        s.set_eval(NO_EVAL);
        if tt_move == 0 && depth >= 4 { depth -= 1; }
    } else {
        corr = s.corrections(prev);
        raw = if tt != 0 { tt_eval(tt) } else { NONE };
        if raw == NONE { raw = s.eval(); }
        se = refine(tt, s.corrected(&mut corr, raw), ply);
        s.set_eval(se);
        improving = s.is_improving(se);
        if ex == 0 && !pv {
            if depth <= 2 && se + (if depth == 1 { 117 } else { 226 }) <= alpha {  // razoring
                if !floor { return quiescence(s, ply, alpha, beta, prev, false, true); }
                let v = quiescence(s, ply, alpha, beta, prev, false, true);
                return max(v, 0);
            }
            if depth <= 7 && abs(beta) < MATE - 1000 {  // reverse futility
                let mut margin = if depth == 1 { 43 } else if depth == 2 { s.tuned(RFP2) } else { s.tuned(RFP3) + (depth - 3) * 91 };
                if improving { margin -= margin / 4; }
                if se - by_fullness(margin, full, s.tuned(FULLPCT)) >= beta { return lift(se, floor); }
            }
        }
        if tt_move == 0 && depth >= 4 { depth -= 1; }
        if allow_null && ex == 0 && depth >= 3 && !pv && se >= beta + 7 && s.has_pieces() {
            let null_save: Depth = s.make_null();
            let less = 1 + (s.tuned(NMP) + depth * 259) / 1024;
            let v = -negamax(s, ply + 1, depth - less, -beta, -beta + 1, 0, false, false, !cut, 0, xs);
            s.unmake_null(null_save);
            if s.stopped() { return 0; }
            if v >= beta { return lift(if v >= MATE - 128 { beta } else { v }, floor); }
        }
        if ex == 0 && !pv && depth >= 5 && abs(beta) < MATE - 256
            && !(tt != 0 && tt_depth(tt) >= depth - 3 && from_tt(tt_score(tt), ply) < beta + 223) {  // probcut
            let mut pk: Picker = lists();
            s.gen(&mut pk, PROBCUT, tt_move);
            loop {
                if pk.n == 0 { break; }
                let mv = s.pick(&mut pk, tt_move);
                if mv == 0 { break; }
                if !s.see_ge(mv, beta + 223 - se) { continue; }
                let gives = s.make(&mut pk, mv);
                let mut v = -quiescence(s, ply + 1, -(beta + 223), -(beta + 223) + 1, mv, gives, false);
                if v >= beta + 223 && !s.stopped() {
                    v = -negamax(s, ply + 1, depth - 4, -(beta + 223), -(beta + 223) + 1, mv, true, gives, !cut, 0, xs);
                }
                s.unmake();
                if s.stopped() { return 0; }
                if v >= beta + 223 {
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
    let mut futile = !check && beta - alpha <= 1 && depth <= 8 && se + by_fullness(s.tuned(FUT) * depth / 2, full, s.tuned(FULLPCT)) <= alpha;
    loop {
        if pk.quiets_wait() {
            if futile && idx > 0 && !s.any_special(&mut pk, k0, k1, counter, ex) {
                pk.drop_waiting();
                if best <= 1000 - MATE || idx < lmp_limit(depth) { best = max(best, se + by_fullness(s.tuned(FUT) * depth / 2, full, s.tuned(FULLPCT))); }
            } else {
                s.score(&mut pk, k0, k1, counter, prev, thr);
            }
        }
        let mv = s.pick(&mut pk, tt_move);
        if mv == 0 { break; }
        if mv == ex { continue; }
        let mut ext: Ext = 0;
        if pk.stage == TT && ex == 0 && xs * 8 < 4 * ply && depth >= 7 && tt_bound(tt) != UPPER && tt_depth(tt) >= depth - 3
            && abs(from_tt(tt_score(tt), ply)) < MATE - 128 {  // singular: is any other move as good?
            let below = from_tt(tt_score(tt), ply) - s.tuned(SEM) * depth / 16;
            let v = negamax(s, ply, (depth - 1) / 2 - (check as i32), below - 1, below, prev, false, check, cut, mv, xs);
            if s.stopped() { return 0; }
            let far = from_tt(tt_score(tt), ply);
            let edge = far - s.tuned(SEM) * depth / 16;
            if v < edge { ext = if beta - alpha0 <= 1 && edge - v > s.tuned(SEDBL) { 2 } else { 1 }; }
            else if edge >= beta && beta - alpha <= 1 { return lift(edge, floor); }
            else if far >= beta { ext = -1; }
        }
        let stage = pk.stage;
        let quiet = if stage == TT { !(is_queening(mv) || s.is_capture(mv)) } else { stage == PRIORITY || stage == QUIET };
        let exempt = quiet && (mv == k0 || mv == k1 || mv == counter);
        if !check && beta - alpha <= 1 {
            if quiet && !exempt {
                if depth <= 3 && best > 1000 - MATE && idx >= lmp_limit(depth) { pk.drop_quiets(); continue; }
                if depth <= 8 && idx > 0 {
                    if se + by_fullness(s.tuned(FUT) * depth / 2, full, s.tuned(FULLPCT)) <= alpha && !s.gives_check(&mut pk, mv) {
                        best = max(best, se + by_fullness(s.tuned(FUT) * depth / 2, full, s.tuned(FULLPCT)));
                        if futile {
                            futile = false;
                            s.retain(&mut pk, k0, k1, counter);
                        }
                        continue;
                    }
                    if best > 1000 - MATE && s.touches(thr, mv) && !s.see_ge(mv, -(s.tuned(SEEQ) * depth * depth)) { continue; }
                }
            }
            if stage == BAD && depth <= 6 && idx > 0 && best > 1000 - MATE && !(depth == 1 && s.rook_takes_minor(mv))
                && !s.see_ge(mv, -96 * depth - s.capture_history(mv) / 64) { continue; }
        }
        let late = quiet && !check && depth >= 3 && idx >= 3;
        let good = late && (exempt || s.quiet_is_good(mv, prev, thr));  // read before the move is made
        let gives = s.make(&mut pk, mv);
        let mut v: Score;
        let path: Count = if ext > 0 { min(255, xs + ext) } else { xs };
        if idx == 0 {
            v = -negamax(s, ply + 1, depth - 1 + ext, -beta, -alpha, mv, true, gives, beta - alpha0 <= 1 && !cut, 0, path);
        } else {
            let mut red: Depth = 0;
            if late {
                let mut near = false;  // the position after the move is not far below alpha
                if !gives { near = -s.eval_child() > alpha - 13; }
                let mut r = s.lmr(min(depth, 63), min(idx, 63));
                if depth >= 5 && idx >= 7 { r += s.tuned(EXTRA); }
                if gives { r -= 963; }
                if good { r -= s.tuned(PRIO); }
                if cut { r += s.tuned(CUT); }
                if tt_pv && beta - alpha0 <= 1 { r -= s.tuned(TTPV); }
                if !improving { r += 304; }
                if near { r -= s.tuned(CHILD); }
                red = clamp((r + 512) >> 10, 0, max(depth - 2, 0));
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
            let bonus = min(154 * depth, 1132);
            let taken = !quiet && s.is_capture(mv);
            if taken { s.add_capture(mv, bonus); }
            for i in 0..captures { s.add_capture(s.tried(&pk, pk.n - 1 - i), -bonus); }
            if quiet {
                s.set_counter(prev, mv);
                s.set_killer(mv);
                s.add_quiet(mv, prev, thr, bonus);
                for i in 0..quiets { s.add_quiet(s.tried(&pk, i), prev, thr, -bonus); }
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
    s.store(depth, best, !check, raw, bound, if bound == UPPER { 0 } else { best_move }, tt_pv);
    return lift(best, floor);
}

// Iterative deepening with a window around the last score.
fn root(s: &mut Search, ply: Ply, n: Count, check: bool) -> Score {
    if n == 0 { s.no_move(check); return 0; }
    loop {
        let depth = s.next_depth(n);
        if depth == 0 { return 0; }
        let mut low: Score = -INF;
        let mut high: Score = INF;
        if depth >= 4 && s.last_score() > -INF { low = s.last_score() - s.tuned(ASP); high = s.last_score() + s.tuned(ASP); }
        let mut fails: Count = 0;
        loop {
            let tt = s.probe();
            let tt_move: Move = tt_best(tt);
            if check { s.set_eval(NO_EVAL); }
            else {
                let mut corr: Corr = s.corrections(0);
                let mut raw: Eval = if tt != 0 { tt_eval(tt) } else { NONE };
                if raw == NONE { raw = s.eval(); }
                let se: Eval = refine(tt, s.corrected(&mut corr, raw), 0);
                s.set_eval(se);
            }
            s.order_root(tt_move, n);
            let mut alpha: Score = low;
            let beta: Score = high;
            let mut best: Score = -INF;
            let mut best_move: Move = 0;
            let mut idx: Count = 0;
            loop {
                let mv = s.root_move(idx);
                s.root_mark();
                let gives = s.make_root(mv);
                let mut v: Score;
                if idx == 0 { v = -negamax(s, ply + 1, depth - 1, -beta, -alpha, mv, true, gives, false, 0, 0); }
                else {
                    let red = idx >= 4 && depth >= 5;
                    v = -negamax(s, ply + 1, depth - 1 - (red as i32), -alpha - 1, -alpha, mv, true, gives, true, 0, 0);
                    if red && v > alpha && !s.stopped() { v = -negamax(s, ply + 1, depth - 1, -alpha - 1, -alpha, mv, true, gives, true, 0, 0); }
                    if v > alpha && v < beta && !s.stopped() { v = -negamax(s, ply + 1, depth - 1, -beta, -alpha, mv, true, gives, false, 0, 0); }
                }
                s.unmake();
                if s.stopped() { return 0; }
                s.root_count(mv, n);
                if v > best { best = v; best_move = mv; }
                if v > alpha { alpha = v; }
                idx += 1;
                if alpha >= beta || idx >= n { break; }
            }
            let bound = if best <= low { UPPER } else if best >= beta { LOWER } else { EXACT };
            s.store(depth, best, false, 0, bound, if bound == UPPER { 0 } else { best_move }, true);
            if depth >= 4 && best <= low { fails += 1; low = -root_edge(-low, -best, 2 * s.tuned(ASP), fails); continue; }
            if depth >= 4 && best >= high { fails += 1; high = root_edge(high, best, 2 * s.tuned(ASP), fails); continue; }
            s.depth_done(best, best_move, n);
            break;
        }
    }
}
