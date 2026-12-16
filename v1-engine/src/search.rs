//! Search: how the engine chooses a move.
//!
//! This is a classic alpha-beta engine:
//!
//! * **Iterative deepening**: search depth 1, then 2, then 3, ... and keep
//!   the best move from the last completed depth. Shallower searches improve
//!   move ordering for deeper ones and give a usable move if time runs out.
//! * **Negamax + alpha-beta**: assume both sides play their best move. Alpha
//!   and beta bound the score we care about; branches that cannot improve our
//!   result are cut off immediately.
//! * **Quiescence search**: at the leaves, keep searching captures and
//!   promotions until the position is quiet. This avoids the "horizon effect"
//!   where the engine stops right in the middle of a capture sequence.
//! * **Transposition table**: cache results by Zobrist hash.
//! * **Move ordering**: try the transposition-table move, captures (MVV-LVA),
//!   promotions, killers and history moves first, so good moves are searched
//!   first and more cutoffs happen.
//! * **Pruning and reductions**: null-move pruning, reverse futility pruning,
//!   late-move reductions and check extensions. These are standard safe-ish
//!   shortcuts that let the engine search much deeper for the same time.

use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::board::Board;
use crate::eval;
use crate::tt::{Bound, TranspositionTable};
use crate::types::{Color, Move, MoveKind, PieceKind};

pub const MATE_SCORE: i32 = 30_000;
const INF: i32 = 32_000;
const MAX_PLY: usize = 64;
const MAX_HISTORY: i32 = 50_000;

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

    /// Killer moves: quiet moves that caused a beta cutoff at each ply.
    killers: [[Option<Move>; 2]; MAX_PLY],
    /// History heuristic: how often a quiet move caused a cutoff.
    history: [[[i32; 64]; 64]; 2],
    /// Hashes of positions on the current search path (for repetition draws).
    rep_stack: Vec<u64>,
    /// Principal variation table, one row per ply.
    pv: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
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
            pv: [[Move::NULL; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
        }
    }

    /// Run iterative deepening and return the best move found.
    pub fn search(&mut self, board: &Board) -> Option<Move> {
        let root_moves = board.legal_moves();
        if root_moves.is_empty() {
            return None;
        }

        let mut best_move = root_moves.as_slice()[0];
        let mut best_score = 0;

        for depth in 1..=self.max_depth {
            self.pv_len[0] = 0;
            let score = self.negamax(board, depth, 0, -INF, INF, true);
            if self.stopped {
                break;
            }
            if self.pv_len[0] > 0 {
                best_move = self.pv[0][0];
            }
            best_score = score;
            self.print_info(depth, score);
            if self.stop_between_iterations() {
                break;
            }
        }

        let _ = best_score;
        Some(best_move)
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

        let mut pv_text = String::new();
        for i in 0..self.pv_len[0] {
            if i > 0 {
                pv_text.push(' ');
            }
            pv_text.push_str(&self.pv[0][i].to_uci());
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
        let _ = io::stdout().flush();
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
            // Most Valuable Victim - Least Valuable Attacker.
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
        self.pv_len[ply] = 0;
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

        // Check extension: being in check is forcing, so look one ply deeper.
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

        // Reverse futility pruning: if our static evaluation is already far
        // above beta at shallow depth, assume the position is that good.
        if !in_check
            && depth <= 3
            && static_eval - 100 * depth >= beta
            && beta < MATE_SCORE - MAX_PLY as i32
        {
            return static_eval;
        }

        // Null-move pruning: "pass" the turn. If the opponent cannot beat
        // beta even when we do nothing, the position is good enough to cut.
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
                // Avoid returning a mate score from a pruned line.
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
                // Late move reductions: quiet moves late in the list are
                // searched to a smaller depth first, then re-searched if they
                // look promising.
                let mut reduction = 0;
                if depth >= 3 && searched >= 3 && is_quiet && !in_check {
                    reduction = 1;
                    if searched >= 8 && depth >= 5 {
                        reduction = 2;
                    }
                }

                // Principal variation search: a null window is enough to
                // prove most later moves are worse than the first move.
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

                    // Save the principal variation for this node.
                    self.pv[ply][0] = mv;
                    let child_len = self.pv_len[ply + 1].min(MAX_PLY - 1);
                    for i in 0..child_len {
                        self.pv[ply][i + 1] = self.pv[ply + 1][i];
                    }
                    self.pv_len[ply] = 1 + child_len;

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
        self.pv_len[ply] = 0;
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
            // When in check we cannot "stand pat"; search every legal move.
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

        // Stand pat: we may choose not to make any capture.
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
            // Delta pruning: even winning this piece cannot improve alpha.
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

/// Mate scores depend on the distance from the root. Convert them to a
/// ply-independent value before storing in the transposition table.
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
