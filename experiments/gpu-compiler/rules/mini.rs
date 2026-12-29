use super::runtime::*;

/// Captures only, until the position is quiet.
fn quiescence(s: &mut Searcher, ply: Ply, mut alpha: Score, beta: Score, check: bool) -> Score {
    if s.enter(false, None, false) != Draw::No || s.stopped() { return 0; }
    let mut best: Score = ply - MATE;
    let mut pk: Picker = lists();
    if check { s.gen(&mut pk, Wanted::Evasions, None); }
    else {
        best = s.eval(None);
        if best >= beta { return best; }
        alpha = max(alpha, best);
        s.gen(&mut pk, Wanted::Captures, None);
    }
    if pk.count() == 0 { return best; }
    loop {
        if pk.quiets_wait() { s.score(&mut pk, None, None, None, None); }
        let Some(mv) = s.pick(&mut pk) else { break; };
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

/// Plain alpha-beta.
fn negamax(s: &mut Searcher, ply: Ply, depth: Depth, mut alpha: Score, beta: Score, check: bool) -> Score {
    if depth <= 0 { return quiescence(s, ply, alpha, beta, check); }
    if s.enter(false, None, true) != Draw::No || s.stopped() { return 0; }
    let mut pk: Picker = lists();
    s.gen(&mut pk, Wanted::All, None);
    if pk.count() == 0 { return if check { ply - MATE } else { 0 }; }
    let mut best: Score = -INF;
    loop {
        if pk.quiets_wait() { s.score(&mut pk, None, None, None, None); }
        let Some(mv) = s.pick(&mut pk) else { break; };
        let gives = s.make(&mut pk, mv);
        let v = -negamax(s, ply + 1, depth - 1, -beta, -alpha, gives);
        s.unmake();
        if s.stopped() { return 0; }
        best = max(best, v);
        alpha = max(alpha, v);
        if alpha >= beta { break; }
    }
    return best;
}

/// One depth after another, until the runtime says stop.
fn root(s: &mut Searcher, ply: Ply, n: Count, check: bool) -> Score {
    if n == 0 { s.no_move(); return 0; }
    loop {
        let depth = s.next_depth();
        if depth == 0 { return 0; }
        let mut alpha: Score = -INF;
        let mut best_move: Option<Move> = None;
        let mut idx: Count = 0;
        while idx < n {
            let mv = s.root_move(idx);
            let gives = s.make_root(mv);
            let v = -negamax(s, ply + 1, depth - 1, -INF, -alpha, gives);
            s.unmake();
            if s.stopped() { return 0; }
            if v > alpha { alpha = v; best_move = Some(mv); }
            idx += 1;
        }
        s.depth_done(alpha, best_move);
    }
}
