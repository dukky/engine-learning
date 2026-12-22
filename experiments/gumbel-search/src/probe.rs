//! Tactical probe: a small alpha-beta (iterative deepening, transposition
//! table, capture search, late-move reductions; textbook parts, our own code
//! and round constants) that runs beside the tree for a share of the budget.
//! Its line only raises priors in the tree (`Tree::promote`); values stay the
//! tree's own. Why: 100 lost games showed that most decisive errors are
//! forcing replies a few plies deep with a tiny prior, still missed at 8 times
//! the simulations (README, "Loss ledger").

use chesscore::{Move, PieceType};
use chesscore_nnue::Position as Board;

const MATE: i32 = 30_000;
const INF: i32 = 32_000;
const MAX_PLY: usize = 64;
/// Scores beyond this are mates.
const MATE_BAND: i32 = MATE - 200;

#[derive(Clone, Copy)]
struct Entry {
    key: u64,
    mv: Option<Move>,
    score: i16,
    depth: i8,
    /// 1 lower bound, 2 upper bound, 3 exact (0 = empty).
    bound: u8,
}

pub struct Probe {
    tt: Vec<Entry>,
    pos: Option<Board>,
    history: Vec<i32>, // [side][from][to]
    killers: [[Option<Move>; 2]; MAX_PLY],
    path: Vec<u64>,
    nodes: u64,
    limit: u64,
    stop: bool,
    bufs: Vec<Vec<Move>>,
}

pub struct ProbeResult {
    /// Best line from the probed position (at least one move).
    pub line: Vec<Move>,
    /// Centipawns for the side to move.
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
}

fn value_of(k: PieceType) -> i32 {
    match k {
        PieceType::Pawn => 100,
        PieceType::Knight => 320,
        PieceType::Bishop => 330,
        PieceType::Rook => 500,
        PieceType::Queen => 900,
        PieceType::King => 0,
    }
}

impl Default for Probe {
    fn default() -> Self {
        Probe {
            tt: vec![Entry { key: 0, mv: None, score: 0, depth: 0, bound: 0 }; 1 << 17],
            pos: None,
            history: vec![0; 2 * 64 * 64],
            killers: [[None; 2]; MAX_PLY],
            path: Vec::new(),
            nodes: 0,
            limit: 0,
            stop: false,
            bufs: (0..=MAX_PLY).map(|_| Vec::with_capacity(64)).collect(),
        }
    }
}

impl Probe {
    /// Search `root` for about `limit` nodes. Leaves are valued by `eval`
    /// (centipawns, side to move), or by the embedded NNUE if there is none. `history` holds the keys of the
    /// positions before it (repetitions are draws).
    pub fn run(&mut self, root: &Board, history: &[u64], limit: u64, eval: Option<&dyn Fn(&Board) -> i32>) -> Option<ProbeResult> {
        let mut pos = match self.pos.take() {
            _ if eval.is_some() => root.clone(),
            Some(mut p) => {
                p.evaluate_as(root.core());
                p
            }
            None => Board::from_core(root.core().clone()),
        };
        self.killers = [[None; 2]; MAX_PLY];
        self.history.iter_mut().for_each(|h| *h /= 4);
        self.path.clear();
        self.path.extend_from_slice(history);
        (self.nodes, self.limit, self.stop) = (0, limit, false);
        let mut out = None;
        for depth in 1..MAX_PLY as i32 / 2 {
            let score = self.search(&mut pos, depth, 0, -INF, INF, eval);
            if self.stop {
                break;
            }
            let line = self.line(root);
            if line.is_empty() {
                break;
            }
            out = Some(ProbeResult { line, score, depth, nodes: self.nodes });
            if score.abs() > MATE_BAND || self.nodes * 2 > limit {
                break;
            }
        }
        if let Some(o) = &mut out {
            o.nodes = self.nodes;
        }
        self.pos = Some(pos).filter(|_| eval.is_none());
        out
    }

    /// The best line stored in the table.
    fn line(&self, root: &Board) -> Vec<Move> {
        let (mut p, mut v, mut seen) = (root.core().clone(), Vec::new(), Vec::new());
        while v.len() < 12 {
            let k = p.hash();
            let e = self.tt[k as usize & (self.tt.len() - 1)];
            let Some(mv) = e.mv.filter(|_| e.bound != 0 && e.key == k && !seen.contains(&k)) else { break };
            if !p.legal_moves().contains(&mv) {
                break;
            }
            seen.push(k);
            v.push(mv);
            p = p.play(mv);
        }
        v
    }

    fn search(&mut self, pos: &mut Board, mut depth: i32, ply: usize, mut alpha: i32, beta: i32, ev: Option<&dyn Fn(&Board) -> i32>) -> i32 {
        self.nodes += 1;
        if self.nodes >= self.limit {
            self.stop = true;
        }
        if self.stop {
            return 0;
        }
        let key = pos.hash();
        if ply > 0 && (pos.halfmove_clock() >= 100 && pos.core().has_legal_move() || pos.insufficient_material() || self.path.contains(&key)) {
            return 0;
        }
        let check = pos.is_in_check();
        depth += check as i32;
        if depth <= 0 || ply >= MAX_PLY - 1 {
            return self.captures(pos, ply, alpha, beta, ev);
        }
        let pv = beta - alpha > 1;
        let slot = key as usize & (self.tt.len() - 1);
        let e = self.tt[slot];
        let hit = e.bound != 0 && e.key == key;
        if hit && !pv && ply > 0 && e.depth as i32 >= depth {
            let s = from_tt(e.score as i32, ply);
            if e.bound == 3 || e.bound == 1 && s >= beta || e.bound == 2 && s <= alpha {
                return s;
            }
        }
        let first = e.mv.filter(|_| hit);
        let eval = if check { -INF } else { value(pos, ev) };
        // far above beta near the leaves: enough
        if !pv && !check && depth <= 4 && eval - 100 * depth >= beta && beta.abs() < MATE_BAND {
            return eval;
        }
        let mut moves = std::mem::take(&mut self.bufs[ply]);
        pos.legal_moves_into(&mut moves);
        if moves.is_empty() {
            self.bufs[ply] = moves;
            return if check { ply as i32 - MATE } else { 0 };
        }
        let side = pos.side_to_move() as usize;
        let board = pos.core().board();
        let mut scored: Vec<(i32, bool, Move)> = moves
            .iter()
            .map(|&mv| {
                let victim = board.piece_on(mv.to()).map(|p| value_of(p.kind)).or(mv.is_en_passant().then_some(100));
                let gain = victim.unwrap_or(0) + mv.promotion().map_or(0, value_of);
                let noisy = gain > 0;
                let s = if Some(mv) == first {
                    10_000_000
                } else if noisy {
                    let attacker = board.piece_on(mv.from()).map_or(0, |p| value_of(p.kind));
                    if chesscore::see(board, mv) >= 0 { 1_000_000 + 16 * gain - attacker } else { -1_000_000 + gain }
                } else if self.killers[ply].contains(&Some(mv)) {
                    900_000
                } else {
                    self.history[side * 4096 + mv.from() as usize * 64 + mv.to() as usize]
                };
                (s, noisy, mv)
            })
            .collect();
        self.bufs[ply] = moves;
        scored.sort_by(|a, b| b.0.cmp(&a.0));
        self.path.push(key);
        let (mut best, mut best_mv, start) = (-INF, None, alpha);
        for (i, &(s, noisy, mv)) in scored.iter().enumerate() {
            let undo = pos.make(mv);
            let gives = pos.is_in_check();
            let quiet = !noisy && !gives && !check;
            // near the leaves late quiet moves, and quiet moves far below alpha, are skipped
            if !pv && quiet && best > -MATE_BAND && depth <= 3 && (i as i32 > 4 + 3 * depth * depth || eval + 120 * depth + 60 < alpha) {
                pos.unmake(mv, undo);
                continue;
            }
            let r = if depth >= 3 && i >= 3 && (quiet || s < -500_000) {
                ((depth as f32).ln() * (i as f32).ln() * 0.5 + 0.5) as i32 - pv as i32
            } else {
                0
            };
            let r = r.clamp(0, depth - 2 + (depth < 2) as i32);
            let mut v;
            if i == 0 {
                v = -self.search(pos, depth - 1, ply + 1, -beta, -alpha, ev);
            } else {
                v = -self.search(pos, depth - 1 - r, ply + 1, -alpha - 1, -alpha, ev);
                if v > alpha && r > 0 {
                    v = -self.search(pos, depth - 1, ply + 1, -alpha - 1, -alpha, ev);
                }
                if v > alpha && v < beta {
                    v = -self.search(pos, depth - 1, ply + 1, -beta, -alpha, ev);
                }
            }
            pos.unmake(mv, undo);
            if self.stop {
                self.path.pop();
                return 0;
            }
            if v > best {
                best = v;
                if v > alpha {
                    alpha = v;
                    best_mv = Some(mv);
                }
            }
            if alpha >= beta {
                if !noisy {
                    if self.killers[ply][0] != Some(mv) {
                        self.killers[ply] = [Some(mv), self.killers[ply][0]];
                    }
                    let h = &mut self.history[side * 4096 + mv.from() as usize * 64 + mv.to() as usize];
                    *h = (*h + depth * depth).min(800_000);
                }
                break;
            }
        }
        self.path.pop();
        let bound = if best >= beta { 1 } else if best > start { 3 } else { 2 };
        self.tt[slot] = Entry { key, mv: best_mv.or(first), score: to_tt(best, ply) as i16, depth: depth.min(100) as i8, bound };
        best
    }

    /// Captures and queen promotions that do not lose material; every move when in check.
    fn captures(&mut self, pos: &mut Board, ply: usize, mut alpha: i32, beta: i32, ev: Option<&dyn Fn(&Board) -> i32>) -> i32 {
        let check = pos.is_in_check();
        if ply >= MAX_PLY - 1 {
            return value(pos, ev);
        }
        let mut best = if check { ply as i32 - MATE } else { value(pos, ev) };
        if best >= beta {
            return best;
        }
        alpha = alpha.max(best);
        let mut moves = std::mem::take(&mut self.bufs[ply]);
        if check { pos.legal_moves_into(&mut moves) } else { pos.captures_into(&mut moves) }
        let board = pos.core().board();
        let stand = best;
        let mut scored: Vec<(i32, Move)> = moves
            .iter()
            .filter_map(|&mv| {
                let gain = board.piece_on(mv.to()).map_or(if mv.is_en_passant() { 100 } else { 0 }, |p| value_of(p.kind)) + mv.promotion().map_or(0, value_of);
                (check || stand + gain + 200 > alpha && chesscore::see(board, mv) >= 0).then_some((gain, mv))
            })
            .collect();
        self.bufs[ply] = moves;
        scored.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, mv) in scored {
            self.nodes += 1;
            if self.nodes >= self.limit {
                self.stop = true;
                return 0;
            }
            let undo = pos.make(mv);
            let v = -self.captures(pos, ply + 1, -beta, -alpha, ev);
            pos.unmake(mv, undo);
            if self.stop {
                return 0;
            }
            if v > best {
                best = v;
                alpha = alpha.max(v);
                if alpha >= beta {
                    break;
                }
            }
        }
        best
    }
}

fn value(pos: &Board, ev: Option<&dyn Fn(&Board) -> i32>) -> i32 {
    #[cfg(test)]
    tests::review_check(pos, ev.is_none());
    ev.map_or_else(|| pos.evaluate(), |f| f(pos).clamp(200 - MATE_BAND, MATE_BAND - 200))
}

/// Material balance for the side to move.
pub fn material(pos: &Board) -> i32 {
    let us = pos.side_to_move();
    pos.pieces().map(|(_, c, k)| if c == us { value_of(k) } else { -value_of(k) }).sum()
}

/// Mate scores are stored as distances from the stored node.
fn to_tt(s: i32, ply: usize) -> i32 {
    if s > MATE_BAND { s + ply as i32 } else if s < -MATE_BAND { s - ply as i32 } else { s }
}

fn from_tt(s: i32, ply: usize) -> i32 {
    if s > MATE_BAND { s - ply as i32 } else if s < -MATE_BAND { s + ply as i32 } else { s }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local!(static CHECK: std::cell::RefCell<(bool, u64, Option<Board>)> = const { std::cell::RefCell::new((false, 0, None)) });
    /// Review: with the switch on, every evaluated node is compared with a net state built from scratch.
    pub(super) fn review_check(pos: &Board, nnue: bool) {
        CHECK.with_borrow_mut(|c| {
            if c.0 && nnue {
                c.1 += 1;
                let fresh = Board::from_fen(&pos.to_fen()).unwrap();
                assert_eq!(pos.evaluate(), fresh.evaluate(), "{}", pos.to_fen());
                assert_eq!(pos.hash(), fresh.hash(), "{}", pos.to_fen());
            }
        })
    }

    /// Review: over random games (one probe, reused): net state equals from scratch at every
    /// evaluated node, the root state is restored, the line is legal, and mate scores are true
    /// (a plain full-width solver confirms those of up to 5 plies).
    #[test]
    fn review_state_and_mates() {
        fn mated_in(p: &Board, plies: i32) -> bool { // side to move is mated within plies
            let m = p.legal_moves();
            if m.is_empty() { return p.is_in_check(); }
            plies >= 2 && m.iter().all(|&a| mates(&p.play(a), plies - 1))
        }
        fn mates(p: &Board, plies: i32) -> bool {
            plies >= 1 && p.legal_moves().iter().any(|&a| mated_in(&p.play(a), plies - 1))
        }
        CHECK.with_borrow_mut(|c| c.0 = true);
        let starts = ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", "4k3/P6P/8/8/8/8/p6p/4K3 w - - 0 1", "3r2k1/5ppp/8/8/3Q4/8/5PPP/6K1 w - - 90 60"];
        let (mut pr, mut seed, mut mate, mut n, mut stops) = (Probe::default(), 0x2545F4914F6CDD1Du64, 0, 0, 0);
        for g in 0..60 {
            let mut p = Board::from_fen_plain(starts[g % 5]).unwrap();
            let mut hist = vec![];
            for _ in 0..60 {
                let m = p.legal_moves();
                if m.is_empty() { break; }
                seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                let limit = 200 + seed % 1500;
                let r = pr.run(&p, &hist, limit, None);
                let q = pr.pos.as_ref().unwrap();
                assert_eq!(q.to_fen(), p.to_fen());
                assert_eq!(q.evaluate(), Board::from_fen(&p.to_fen()).unwrap().evaluate());
                assert!(pr.path == hist);
                stops += pr.stop as u32;
                n += 1;
                if let Some(r) = &r {
                    assert!(m.contains(&r.line[0]));
                    let plies = MATE - r.score.abs();
                    if r.score.abs() > MATE_BAND && plies <= 5 {
                        mate += 1;
                        assert!(if r.score > 0 { mates(&p, plies) } else { mated_in(&p, plies) }, "{} {}", p.to_fen(), r.score);
                    }
                }
                hist.push(p.hash());
                let mv = if seed >> 40 & 1 == 0 { r.map_or(m[0], |r| r.line[0]) } else { m[(seed >> 20) as usize % m.len()] };
                p = p.play(mv);
                if p.halfmove_clock() == 0 { hist.clear(); }
            }
        }
        println!("probes {n}, stopped {stops}, nodes checked {}, mates {mate}", CHECK.with_borrow(|c| c.1));
        CHECK.with_borrow_mut(|c| c.0 = false);
    }

    /// Review: rules at the root and one ply below it.
    #[test]
    fn review_rules() {
        let show = |fen: &str| { let b = Board::from_fen_plain(fen).unwrap(); let r = Probe::default().run(&b, &[], 5000, None); println!("{fen}: {:?}", r.map(|r| (Board::uci(r.line[0]), r.score, r.depth, r.nodes))) };
        for f in ["7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 99 90", "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 100 90", "8/8/8/8/8/5k2/8/4QK2 w - - 99 90",
            "7k/8/8/8/8/8/R7/1R4K1 w - - 98 90", "8/8/8/8/8/k7/2q5/K7 w - - 0 1", "k7/8/8/8/8/8/8/K6N w - - 0 1"] { show(f) }
    }

    fn best(fen: &str, nodes: u64) -> (String, i32, i32) {
        let b = Board::from_fen_plain(fen).unwrap();
        let r = Probe::default().run(&b, &[], nodes, None).unwrap();
        (Board::uci(r.line[0]), r.score, r.depth)
    }

    #[test]
    fn finds_mates_and_wins_material() {
        assert_eq!(best("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", 10_000).0, "a1a8");
        // mate in two: 1.Rb7 and 2.Ra8 (or the mirror)
        let (_, s, _) = best("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", 50_000);
        assert!(s > MATE_BAND, "{s}");
        // a fork: Nc7+ wins the queen
        let (m, s, _) = best("q3k3/pp4pp/8/3N4/8/8/PP4PP/6K1 w - - 0 1", 50_000);
        assert_eq!(m, "d5c7");
        assert!(s > 100, "{s}");
    }

    #[test]
    fn repetition_is_a_draw_and_state_survives_reuse() {
        let b = Board::from_fen_plain("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1").unwrap();
        let mut p = Probe::default();
        let a = p.run(&b, &[], 30_000, None).unwrap();
        // another position in between, then the same one again: same verdict
        p.run(&Board::from_fen_plain("4k3/8/8/4q3/8/8/4Q3/4K3 b - - 0 1").unwrap(), &[], 5_000, None).unwrap();
        let c = p.run(&b, &[], 30_000, None).unwrap();
        assert!(a.score > MATE_BAND && c.score > MATE_BAND);
        // bare queen ending where the only non-losing move repeats a game position
        let k = Board::from_fen_plain("8/8/8/8/8/6k1/4q3/7K w - - 10 80").unwrap();
        let mv = k.parse_uci("h1g1").unwrap();
        let r = Probe::default().run(&k, &[k.play(mv).hash()], 5_000, None).unwrap();
        assert_eq!((r.line[0], r.score), (mv, 0));
    }

    #[test]
    fn works_without_the_nnue() {
        let b = Board::from_fen_plain("q3k3/pp4pp/8/3N4/8/8/PP4PP/6K1 w - - 0 1").unwrap();
        let r = Probe::default().run(&b, &[], 20_000, Some(&material)).unwrap();
        assert_eq!(Board::uci(r.line[0]), "d5c7");
        assert_eq!(material(&b), -580);
        assert!(r.score > 100, "{}", r.score);
    }

    #[test]
    fn stays_near_its_node_limit() {
        let b = Board::from_fen_plain("r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4").unwrap();
        for n in [500, 5_000, 50_000] {
            let r = Probe::default().run(&b, &[], n, None).unwrap();
            assert!(r.nodes <= n && r.depth >= 1, "{} {}", r.nodes, r.depth);
        }
    }
}
