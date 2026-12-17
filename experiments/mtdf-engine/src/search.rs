//! MTD(f): drive the search with repeated null-window probes.
//!
//! A normal engine searches each iteration with an open window `(alpha, beta)`
//! and widens it when the score falls outside. MTD(f) instead runs a series of
//! **null-window** searches, each of width one, and uses the transposition
//! table to remember the lower and upper bounds those probes proved:
//!
//! ```text
//! lower = -MATE, upper = MATE, guess = static eval
//! while lower < upper:
//!     beta = guess (or guess + 1 when guess == lower)
//!     score = search(beta - 1, beta)
//!     if score < beta: upper = score      # fail low
//!     else:            lower = score      # fail high
//!     guess = score
//! return lower
//! ```
//!
//! Every probe is a fail-soft null-window search, which is the cheapest kind
//! of alpha-beta call: most subtrees cut off after a single move. The table
//! turns the bound from one probe into useful information for the next, so
//! the interval `[lower, upper]` shrinks until the score is pinned down.
//!
//! What this experiment keeps from `v0-engine`:
//!
//! * transposition table, iterative deepening, quiescence
//! * MVV-LVA / killers / history move ordering
//! * null-move pruning, reverse futility pruning, late-move reductions
//! * check extensions and repetition / fifty-move / material draws
//!
//! What is different:
//!
//! * No aspiration windows and no wide root window: the root is always
//!   searched through MTD(f).
//! * No PV array is maintained during the search; the PV is recovered
//!   afterwards by walking the transposition table's best moves from the root.
//! * The best root move is recorded on the probe that fails high, because a
//!   null-window search does not order the root moves by exact score.

use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use v0_engine::board::Board;
use v0_engine::eval;
use v0_engine::tt::{Bound, TranspositionTable};
use v0_engine::types::{Color, Move, MoveKind, PieceKind};

pub const MATE_SCORE: i32 = 30_000;
const INF: i32 = 32_000;
const MAX_PLY: usize = 64;
const MAX_HISTORY: i32 = 50_000;
/// Safety net: a well-behaved MTD(f) converges in a handful of probes.
const MAX_MTD_PROBES: usize = 64;

/// Search limits parsed from a UCI `go` command.
#[derive(Clone, Debug, Default)]
pub struct SearchLimits {
    pub depth: Option<i32>,
    pub movetime: Option<u64>,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: u64,
    pub binc: u64,
    pub movestogo: Option<u64>,
    pub nodes: Option<u64>,
    pub infinite: bool,
}

pub struct Search<'a> {
    tt: &'a mut TranspositionTable,
    stop_flag: &'a AtomicBool,
    start_time: Instant,
    deadline: Option<Instant>,
    soft_deadline: Option<Instant>,
    node_limit: Option<u64>,
    max_depth: i32,

    nodes: u64,
    stopped: bool,

    killers: [[Option<Move>; 2]; MAX_PLY],
    history: [[[i32; 64]; 64]; 2],
    rep_stack: Vec<u64>,

    /// Best move from the most recent null-window probe, set on a fail high.
    root_best: Option<Move>,
    /// Number of MTD(f) probes used by the last depth.
    mtd_probes: usize,
    /// Root position, kept for recovering the PV from the table.
    root_board: Board,
}

impl<'a> Search<'a> {
    pub fn new(
        tt: &'a mut TranspositionTable,
        stop_flag: &'a AtomicBool,
        board: &Board,
        limits: &SearchLimits,
        game_history: &[u64],
    ) -> Search<'a> {
        let now = Instant::now();
        let mut deadline = None;
        let mut soft_deadline = None;

        if !limits.infinite {
            if let Some(ms) = limits.movetime {
                let hard = ms.saturating_sub(10).max(1);
                deadline = Some(now + Duration::from_millis(hard));
            } else if let Some(time_left) = match board.side_to_move {
                Color::White => limits.wtime,
                Color::Black => limits.btime,
            } {
                let increment = match board.side_to_move {
                    Color::White => limits.winc,
                    Color::Black => limits.binc,
                };
                let movestogo = limits.movestogo.unwrap_or(25).max(1);
                let safe_left = time_left.saturating_sub(10).max(1);
                let allocation = (time_left / movestogo + increment * 3 / 4).max(1);
                let soft = allocation.min(safe_left);
                let hard = (allocation * 2).min(safe_left);
                soft_deadline = Some(now + Duration::from_millis(soft));
                deadline = Some(now + Duration::from_millis(hard));
            }
        }

        let timed = limits.depth.is_none()
            && (limits.movetime.is_some()
                || limits.wtime.is_some()
                || limits.btime.is_some()
                || limits.nodes.is_some()
                || limits.infinite);
        let max_depth = limits
            .depth
            .unwrap_or(if timed { MAX_PLY as i32 } else { 5 });

        let mut rep_stack = game_history.to_vec();
        if rep_stack.last() != Some(&board.hash) {
            rep_stack.push(board.hash);
        }

        Search {
            tt,
            stop_flag,
            start_time: now,
            deadline,
            soft_deadline,
            node_limit: limits.nodes,
            max_depth: max_depth.clamp(1, MAX_PLY as i32),
            nodes: 0,
            stopped: false,
            killers: [[None; 2]; MAX_PLY],
            history: [[[0; 64]; 64]; 2],
            rep_stack,
            root_best: None,
            mtd_probes: 0,
            root_board: board.clone(),
        }
    }

    /// Run iterative deepening and return the best move found.
    pub fn search(&mut self, board: &Board) -> Option<Move> {
        let root_moves = board.legal_moves();
        if root_moves.is_empty() {
            return None;
        }

        let mut best_move = root_moves.as_slice()[0];
        let mut prev_score = eval::evaluate(board);

        for depth in 1..=self.max_depth {
            let (score, mv) = self.mtd(board, depth, prev_score);
            if self.stopped {
                break;
            }
            if let Some(mv) = mv {
                best_move = mv;
            }
            prev_score = score;
            self.print_info(depth, score);
            if self.stop_between_iterations() {
                break;
            }
        }

        Some(best_move)
    }

    /// MTD(f) driver for one depth.
    ///
    /// Returns the converged score (the lower bound, which equals the upper
    /// bound) and the root move from the last fail-high probe.
    fn mtd(&mut self, board: &Board, depth: i32, guess: i32) -> (i32, Option<Move>) {
        let mut lower = -MATE_SCORE;
        let mut upper = MATE_SCORE;
        let mut guess = guess.clamp(lower, upper);

        let legal = board.legal_moves();
        let mut best_move = self
            .tt
            .probe(board.hash)
            .and_then(|entry| entry.best_move)
            .filter(|mv| legal.iter().any(|candidate| candidate == *mv));

        let mut probes = 0;
        while lower < upper && probes < MAX_MTD_PROBES {
            // A probe at `beta - 1, beta` proves either `score <= beta - 1`
            // or `score >= beta`. When the guess is already the lower bound,
            // nudge beta up so the window still has width one.
            let beta = if guess == lower { guess + 1 } else { guess };

            self.root_best = None;
            let score = self.negamax(board, depth, 0, beta - 1, beta, true);
            probes += 1;

            if self.stopped {
                break;
            }
            if let Some(mv) = self.root_best {
                best_move = Some(mv);
            }
            if score < beta {
                upper = score;
            } else {
                lower = score;
            }
            if lower >= upper {
                break;
            }
            guess = score;
        }

        // A probe budget hit or a stuck pair of bounds leaves a non-empty
        // interval. Close it with one ordinary search so the returned score
        // is exact and the best move is pinned down.
        if !self.stopped && lower < upper {
            self.root_best = None;
            let score = self.negamax(board, depth, 0, lower - 1, upper, true);
            if self.stopped {
                return (lower, best_move);
            }
            if let Some(mv) = self.root_best {
                best_move = Some(mv);
            }
            lower = score;
        }

        self.mtd_probes = probes;
        (lower, best_move)
    }

    fn print_info(&self, depth: i32, score: i32) {
        let elapsed = self.start_time.elapsed();
        let time_ms = elapsed.as_millis() as u64;
        let nps = if time_ms > 0 {
            self.nodes * 1000 / time_ms
        } else {
            self.nodes
        };

        let score_text = if score >= MATE_SCORE - 1000 {
            let plies = MATE_SCORE - score;
            format!("mate {}", (plies + 1) / 2)
        } else if score <= -MATE_SCORE + 1000 {
            let plies = MATE_SCORE + score;
            format!("mate -{}", (plies + 1) / 2)
        } else {
            format!("cp {score}")
        };

        let pv = self.extract_pv(&self.root_board);
        let mut pv_text = String::new();
        for (i, mv) in pv.iter().enumerate() {
            if i > 0 {
                pv_text.push(' ');
            }
            pv_text.push_str(&mv.to_uci());
        }

        if pv_text.is_empty() {
            println!(
                "info depth {depth} score {score_text} nodes {} nps {nps} time {time_ms}",
                self.nodes
            );
        } else {
            println!(
                "info depth {depth} score {score_text} nodes {} nps {nps} time {time_ms} pv {pv_text}",
                self.nodes
            );
        }
        println!("info string mtd probes {}", self.mtd_probes);
        let _ = io::stdout().flush();
    }

    fn extract_pv(&self, board: &Board) -> Vec<Move> {
        let mut pv = Vec::new();
        let mut pos = board.clone();
        for _ in 0..MAX_PLY {
            let Some(entry) = self.tt.probe(pos.hash) else {
                break;
            };
            let Some(mv) = entry.best_move else {
                break;
            };
            if !pos.legal_moves().iter().any(|candidate| candidate == mv) {
                break;
            }
            pv.push(mv);
            pos = pos.make_move(mv);
        }
        pv
    }

    fn check_stop(&mut self) {
        if self.stopped {
            return;
        }
        if let Some(limit) = self.node_limit {
            if self.nodes >= limit {
                self.stopped = true;
                return;
            }
        }
        if self.nodes & 1023 == 0 {
            if self.stop_flag.load(Ordering::Relaxed) {
                self.stopped = true;
                return;
            }
            if let Some(deadline) = self.deadline {
                if Instant::now() >= deadline {
                    self.stopped = true;
                }
            }
        }
    }

    fn stop_between_iterations(&mut self) -> bool {
        if self.stopped {
            return true;
        }
        if self.stop_flag.load(Ordering::Relaxed) {
            self.stopped = true;
            return true;
        }
        if let Some(soft) = self.soft_deadline {
            if Instant::now() >= soft {
                return true;
            }
        }
        if let Some(limit) = self.node_limit {
            if self.nodes >= limit {
                return true;
            }
        }
        false
    }

    fn is_repetition(&self, key: u64) -> bool {
        self.rep_stack.iter().filter(|&&h| h == key).count() >= 2
    }

    fn move_score(&self, board: &Board, mv: Move, tt_move: Option<Move>, ply: usize) -> i32 {
        if Some(mv) == tt_move {
            return 1_000_000;
        }

        let mut score = 0;
        if board.is_capture(mv) {
            let victim_value = match mv.kind {
                MoveKind::EnPassant => PieceKind::Pawn.value(),
                _ => board.squares[mv.to as usize]
                    .map(|piece| piece.kind.value())
                    .unwrap_or(0),
            };
            let attacker_value = board.squares[mv.from as usize]
                .map(|piece| piece.kind.value())
                .unwrap_or(0);
            score += 100_000 + victim_value * 10 - attacker_value;
        }
        if let Some(promotion) = mv.promotion() {
            score += 90_000 + promotion.value();
        }
        if score != 0 {
            return score;
        }

        if ply < MAX_PLY {
            if self.killers[ply][0] == Some(mv) {
                return 80_001;
            }
            if self.killers[ply][1] == Some(mv) {
                return 80_000;
            }
        }
        self.history[board.side_to_move.index()][mv.from as usize][mv.to as usize]
            .clamp(0, MAX_HISTORY)
    }

    fn store_killer(&mut self, ply: usize, mv: Move) {
        if ply >= MAX_PLY || self.killers[ply][0] == Some(mv) {
            return;
        }
        self.killers[ply][1] = self.killers[ply][0];
        self.killers[ply][0] = Some(mv);
    }

    fn update_history(&mut self, color: Color, mv: Move, depth: i32) {
        let bonus = (depth * depth * 16).min(4000);
        let entry = &mut self.history[color.index()][mv.from as usize][mv.to as usize];
        *entry = (*entry + bonus).min(MAX_HISTORY);
    }

    fn negamax(
        &mut self,
        board: &Board,
        mut depth: i32,
        ply: usize,
        mut alpha: i32,
        beta: i32,
        can_null: bool,
    ) -> i32 {
        self.nodes += 1;
        self.check_stop();
        if self.stopped {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return eval::evaluate(board);
        }

        if ply > 0 {
            if board.halfmove_clock >= 100 {
                return 0;
            }
            if self.is_repetition(board.hash) {
                return 0;
            }
            if board.insufficient_material() {
                return 0;
            }
        }

        let in_check = board.is_in_check(board.side_to_move);

        if in_check && ply < MAX_PLY - 2 {
            depth += 1;
        }

        if depth <= 0 {
            return self.quiescence(board, ply, alpha, beta);
        }

        let alpha_orig = alpha;
        let mut tt_move = None;
        if let Some(entry) = self.tt.probe(board.hash) {
            tt_move = entry.best_move;
            if ply > 0 && entry.depth >= depth {
                let score = score_from_tt(entry.score, ply);
                match entry.bound {
                    Bound::Exact => return score,
                    Bound::Lower if score >= beta => return score,
                    Bound::Upper if score <= alpha => return score,
                    _ => {}
                }
            }
        }

        let static_eval = eval::evaluate(board);

        if !in_check
            && depth <= 3
            && static_eval - 100 * depth >= beta
            && beta < MATE_SCORE - MAX_PLY as i32
        {
            return static_eval;
        }

        if can_null
            && !in_check
            && depth >= 3
            && static_eval >= beta
            && has_non_pawn_material(board, board.side_to_move)
        {
            let null_board = board.make_null_move();
            let reduction = 2 + depth / 6;
            self.rep_stack.push(null_board.hash);
            let score = -self.negamax(
                &null_board,
                depth - 1 - reduction,
                ply + 1,
                -beta,
                -beta + 1,
                false,
            );
            self.rep_stack.pop();
            if self.stopped {
                return 0;
            }
            if score >= beta {
                return if score >= MATE_SCORE - MAX_PLY as i32 {
                    beta
                } else {
                    score
                };
            }
        }

        let moves = board.legal_moves();
        if moves.is_empty() {
            return if in_check {
                -(MATE_SCORE - ply as i32)
            } else {
                0
            };
        }

        let mut scored: [(i32, Move); 256] = [(0, Move::NULL); 256];
        let n = moves.len();
        for (i, mv) in moves.as_slice().iter().enumerate() {
            scored[i] = (self.move_score(board, *mv, tt_move, ply), *mv);
        }
        scored[..n].sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let mut best_score = -INF;
        let mut best_move = Move::NULL;
        let mut searched = 0usize;

        for &(_, mv) in &scored[..n] {
            let next = board.make_move(mv);
            let is_quiet = !is_tactical(board, mv);

            self.rep_stack.push(next.hash);
            let mut score;
            if searched == 0 {
                score = -self.negamax(&next, depth - 1, ply + 1, -beta, -alpha, true);
            } else {
                let mut reduction = 0;
                if depth >= 3 && searched >= 3 && is_quiet && !in_check {
                    reduction = 1;
                    if searched >= 8 && depth >= 5 {
                        reduction = 2;
                    }
                }

                score = -self.negamax(
                    &next,
                    depth - 1 - reduction,
                    ply + 1,
                    -alpha - 1,
                    -alpha,
                    true,
                );
                if !self.stopped && score > alpha && reduction > 0 {
                    score = -self.negamax(&next, depth - 1, ply + 1, -alpha - 1, -alpha, true);
                }
                if !self.stopped && score > alpha && score < beta {
                    score = -self.negamax(&next, depth - 1, ply + 1, -beta, -alpha, true);
                }
            }
            self.rep_stack.pop();
            if self.stopped {
                return 0;
            }
            searched += 1;

            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if ply == 0 {
                        self.root_best = Some(mv);
                    }
                    if alpha >= beta {
                        if is_quiet {
                            self.store_killer(ply, mv);
                            self.update_history(board.side_to_move, mv, depth);
                        }
                        break;
                    }
                }
            }
        }

        let bound = if best_score <= alpha_orig {
            Bound::Upper
        } else if best_score >= beta {
            Bound::Lower
        } else {
            Bound::Exact
        };
        self.tt.store(
            board.hash,
            depth,
            score_to_tt(best_score, ply),
            bound,
            if best_move == Move::NULL {
                None
            } else {
                Some(best_move)
            },
        );

        best_score
    }

    fn quiescence(&mut self, board: &Board, ply: usize, mut alpha: i32, beta: i32) -> i32 {
        self.nodes += 1;
        self.check_stop();
        if self.stopped {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return eval::evaluate(board);
        }

        if ply > 0 {
            if board.halfmove_clock >= 100 {
                return 0;
            }
            if self.is_repetition(board.hash) {
                return 0;
            }
            if board.insufficient_material() {
                return 0;
            }
        }

        let in_check = board.is_in_check(board.side_to_move);

        if in_check {
            let moves = board.legal_moves();
            if moves.is_empty() {
                return -(MATE_SCORE - ply as i32);
            }
            let mut scored: [(i32, Move); 256] = [(0, Move::NULL); 256];
            let n = moves.len();
            for (i, mv) in moves.as_slice().iter().enumerate() {
                scored[i] = (self.move_score(board, *mv, None, ply), *mv);
            }
            scored[..n].sort_unstable_by(|a, b| b.0.cmp(&a.0));

            let mut best_score = -INF;
            for &(_, mv) in &scored[..n] {
                let next = board.make_move(mv);
                self.rep_stack.push(next.hash);
                let score = -self.quiescence(&next, ply + 1, -beta, -alpha);
                self.rep_stack.pop();
                if self.stopped {
                    return 0;
                }
                if score > best_score {
                    best_score = score;
                    if score > alpha {
                        alpha = score;
                        if alpha >= beta {
                            break;
                        }
                    }
                }
            }
            return best_score;
        }

        let stand_pat = eval::evaluate(board);
        if stand_pat >= beta {
            return stand_pat;
        }
        if stand_pat > alpha {
            alpha = stand_pat;
        }
        let mut best_score = stand_pat;

        let moves = board.legal_moves();
        let mut scored: [(i32, Move); 256] = [(0, Move::NULL); 256];
        let mut n = 0;
        for mv in moves.iter() {
            if is_tactical(board, mv) {
                scored[n] = (self.move_score(board, mv, None, ply), mv);
                n += 1;
            }
        }
        scored[..n].sort_unstable_by(|a, b| b.0.cmp(&a.0));

        for &(_, mv) in &scored[..n] {
            let gain = match mv.promotion() {
                Some(promotion) => promotion.value(),
                None => match mv.kind {
                    MoveKind::EnPassant => PieceKind::Pawn.value(),
                    _ => board.squares[mv.to as usize]
                        .map(|piece| piece.kind.value())
                        .unwrap_or(0),
                },
            };
            if stand_pat + gain + 200 < alpha {
                continue;
            }

            let next = board.make_move(mv);
            self.rep_stack.push(next.hash);
            let score = -self.quiescence(&next, ply + 1, -beta, -alpha);
            self.rep_stack.pop();
            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }

        best_score
    }
}

fn is_tactical(board: &Board, mv: Move) -> bool {
    board.is_capture(mv) || mv.promotion().is_some()
}

fn has_non_pawn_material(board: &Board, color: Color) -> bool {
    board.squares.iter().any(|slot| {
        matches!(
            slot,
            Some(piece)
                if piece.color == color
                    && matches!(
                        piece.kind,
                        PieceKind::Knight | PieceKind::Bishop | PieceKind::Rook | PieceKind::Queen
                    )
        )
    })
}

fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_SCORE - MAX_PLY as i32 {
        score + ply as i32
    } else if score <= -MATE_SCORE + MAX_PLY as i32 {
        score - ply as i32
    } else {
        score
    }
}

fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_SCORE - MAX_PLY as i32 {
        score - ply as i32
    } else if score <= -MATE_SCORE + MAX_PLY as i32 {
        score + ply as i32
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn depth_limits(depth: i32) -> SearchLimits {
        SearchLimits {
            depth: Some(depth),
            ..Default::default()
        }
    }

    #[test]
    fn returns_legal_move_from_startpos() {
        let board = Board::startpos();
        let mut tt = TranspositionTable::new(8);
        let stop = AtomicBool::new(false);
        let limits = depth_limits(4);
        let mut search = Search::new(&mut tt, &stop, &board, &limits, &[board.hash]);

        let mv = search.search(&board).expect("startpos has legal moves");
        assert!(board.legal_moves().iter().any(|legal| legal == mv));
    }

    #[test]
    fn finds_mate_in_one() {
        let board =
            Board::from_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1").expect("valid FEN");
        let mut tt = TranspositionTable::new(8);
        let stop = AtomicBool::new(false);
        let limits = depth_limits(3);
        let mut search = Search::new(&mut tt, &stop, &board, &limits, &[board.hash]);

        let mv = search.search(&board).expect("there is a mate in one");
        assert_eq!(mv.to_uci(), "a1a8");
    }

    #[test]
    fn mtd_converges_to_full_window_mate_score() {
        let board =
            Board::from_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1").expect("valid FEN");
        let mut tt = TranspositionTable::new(16);
        let stop = AtomicBool::new(false);
        let limits = depth_limits(4);

        let mtd_score = {
            let mut search = Search::new(&mut tt, &stop, &board, &limits, &[board.hash]);
            let (score, _) = search.mtd(&board, 3, eval::evaluate(&board));
            score
        };

        tt.clear();
        let full_score = {
            let mut search = Search::new(&mut tt, &stop, &board, &limits, &[board.hash]);
            search.negamax(&board, 3, 0, -INF, INF, true)
        };

        assert_eq!(mtd_score, full_score);
        assert_eq!(full_score, MATE_SCORE - 1);
    }
}
