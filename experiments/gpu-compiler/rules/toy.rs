// A small but real search, to test the translation: alpha-beta with quiescence, hash table, null move, late move reductions, killers,
// a history, and a singular extension that calls the search on the same node. The numbers are simple ones; nobody has tuned them.
use super::runtime::*;

fn tt_cuts(tt: u64, ply: i32, alpha: i32, beta: i32) -> bool {
    let v = from_tt(tt_score(tt), ply);
    let b = tt_bound(tt);
    b == EXACT || (b == LOWER && v >= beta) || (b == UPPER && v <= alpha)
}

fn quiescence(s: &mut Searcher, ply: Ply, mut alpha: Score, beta: Score, check: bool) -> Score {
    if s.enter(false, None, false) != Draw::No { return 0; }
    if s.stopped() { return 0; }
    let mut best: Score = ply - MATE;
    let mut pk: Picker = lists();
    let thr: Board;
    if check { thr = s.gen(&mut pk, EVASIONS, 0); }
    else {
        best = s.eval(NO_ENTRY);
        if best >= beta { return best; }
        alpha = max(alpha, best);
        thr = s.gen(&mut pk, CAPTURES, 0);
    }
    while pk.n > 0 {
        if pk.quiets_wait() { s.score(&mut pk, None, None, None, None); }
        let mv = s.pick(&mut pk, 0);
        if mv == 0 { break; }
        let gives = s.make(&mut pk, mv);
        let v = -quiescence(s, ply + 1, -beta, -alpha, gives);
        s.unmake();
        if s.stopped() { return 0; }
        best = max(best, v);
        alpha = max(alpha, v);
        if alpha >= beta { break; }
    }
    return best;
}

fn negamax(s: &mut Searcher, ply: Ply, mut depth: Depth, mut alpha: Score, beta: Score, check: bool, allow_null: bool, ex: Move) -> Score {
    if check { depth += 1; }
    if depth <= 0 { return quiescence(s, ply, alpha, beta, check); }
    if s.enter(false, ex, true) != Draw::No { return 0; }
    if s.stopped() { return 0; }
    let tt = s.probe();
    let tt_move: Move = tt_best(tt);
    let pv = beta - alpha > 1;
    if tt != 0 && ex == 0 && !pv && tt_depth(tt) >= depth && tt_cuts(tt, ply, alpha, beta) { return from_tt(tt_score(tt), ply); }
    if allow_null && !check && !pv && depth >= 3 && s.has_pieces() && s.eval(NO_ENTRY) >= beta {
        let null_save: Depth = s.make_null();
        let v = -negamax(s, ply + 1, depth - 3, -beta, -beta + 1, false, false, 0);
        s.unmake_null(null_save);
        if s.stopped() { return 0; }
        if v >= beta { return beta; }
    }
    let mut pk: Picker = lists();
    let thr = s.gen(&mut pk, ALL, tt_move);
    if pk.n == 0 { return if check { ply - MATE } else { 0 }; }
    let k0 = s.killer(0);
    let k1 = s.killer(1);
    let mut best: Score = -INF;
    let mut best_move: Move = 0;
    let mut idx: Count = 0;
    let mut bound: Count = UPPER;
    loop {
        if pk.quiets_wait() { s.score(&mut pk, k0, k1, 0, 0, thr); }
        let mv = s.pick(&mut pk, tt_move);
        if mv == 0 { break; }
        if mv == ex { continue; }
        let mut ext: Ext = 0;
        if pk.stage == TT && ex == 0 && depth >= 6 && tt_bound(tt) != UPPER && tt_depth(tt) >= depth - 3 {
            let edge: Score = tt_score(tt) - 2 * depth;
            let v = negamax(s, ply, depth / 2, edge - 1, edge, check, false, mv);
            if s.stopped() { return 0; }
            if v < edge { ext = 1; }
        }
        let quiet = !s.is_capture(mv);
        let gives = s.make(&mut pk, mv);
        let mut v: Score;
        if idx == 0 { v = -negamax(s, ply + 1, depth - 1 + ext, -beta, -alpha, gives, true, 0); }
        else {
            let red: Depth = if quiet && !check && !gives && depth >= 3 && idx >= 3 { 1 + (idx >= 10) as i32 } else { 0 };
            v = -negamax(s, ply + 1, depth - 1 - red, -alpha - 1, -alpha, gives, true, 0);
            if v > alpha && (red > 0 || v < beta) && !s.stopped() { v = -negamax(s, ply + 1, depth - 1, -beta, -alpha, gives, true, 0); }
        }
        s.unmake();
        if s.stopped() { return 0; }
        idx += 1;
        if v > best { best = v; best_move = mv; }
        if v > alpha { alpha = v; bound = EXACT; }
        if alpha >= beta {
            if quiet { s.set_killer(mv); s.add_quiet(&pk, mv, 0, thr, min(depth * depth, 400), min(depth * depth, 400)); }
            bound = LOWER;
            break;
        }
    }
    if ex != 0 { return if idx == 0 { alpha } else { best }; }
    s.store(depth, best, false, 0, bound, best_move, pv);
    return best;
}

fn root(s: &mut Searcher, ply: Ply, n: Count, check: bool) -> Score {
    if n == 0 { s.no_move(check); return 0; }
    loop {
        let depth = s.next_depth(n);
        if depth == 0 { return 0; }
        let tt = s.probe();
        s.order_root(tt_best(tt), n);
        let mut alpha: Score = -INF;
        let mut best_move: Move = 0;
        let mut idx: Count = 0;
        while idx < n {
            let mv = s.root_move(idx);
            let gives = s.make_root(mv);
            let mut v: Score = alpha + 1;
            if idx > 0 { v = -negamax(s, ply + 1, depth - 1, -alpha - 1, -alpha, gives, true, 0); }
            if v > alpha && !s.stopped() { v = -negamax(s, ply + 1, depth - 1, -INF, -alpha, gives, true, 0); }
            s.unmake();
            if s.stopped() { return 0; }
            if v > alpha { alpha = v; best_move = mv; }
            idx += 1;
        }
        s.store(depth, alpha, false, 0, EXACT, best_move, true);
        s.depth_done(alpha, best_move, n);
    }
}
