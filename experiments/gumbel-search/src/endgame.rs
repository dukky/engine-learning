//! Conversion search for won endgames (21 Dec 2026). At 10+0.1 the MCTS reached
//! won endgames (queen vs bare king) and drew them by the 50-move rule: once the
//! value saturates, visit counts give no direction towards mate. This is a small
//! alpha-beta (iterative deepening, mate scores, repetitions as draws) over material, pawn advancement and a mop-up term (drive the weaker king to the edge, bring our king close),
//! used only when the side to move is clearly winning a reduced position.
//! Our own code: standard textbook alpha-beta, nothing ported.

use chesscore::{Move, PieceType};
use chesscore_nnue::Position as Board;
use std::time::Instant;

const MATE: i32 = 30000;

fn piece_value(k: PieceType) -> i32 {
    match k {
        PieceType::Pawn => 100,
        PieceType::Knight => 320,
        PieceType::Bishop => 330,
        PieceType::Rook => 500,
        PieceType::Queen => 900,
        PieceType::King => 0,
    }
}

/// (material incl. pawns, non-pawn material) per colour, and king squares.
fn census(pos: &Board) -> ([i32; 2], [i32; 2], [u8; 2]) {
    let (mut all, mut np, mut k) = ([0; 2], [0; 2], [0u8; 2]);
    for (sq, c, kind) in pos.pieces() {
        let i = c as usize;
        if kind == PieceType::King {
            k[i] = sq;
        }
        all[i] += piece_value(kind);
        if kind != PieceType::Pawn {
            np[i] += piece_value(kind);
        }
    }
    (all, np, k)
}

/// True when the side to move should convert with this search: at least a
/// rook ahead, and the opponent has at most a rook's worth of pieces left.
pub fn should_convert(pos: &Board) -> bool {
    let (all, np, _) = census(pos);
    let us = pos.side_to_move() as usize;
    let them = 1 - us;
    all[us] - all[them] >= 450 && np[them] <= 500
}

/// Static eval for conversion, side to move: material, pawn advancement and
/// mop-up. NNUE is not used: in these positions it saturates and gives no
/// direction.
fn static_eval(pos: &Board) -> i32 {
    let (all, _, _) = census(pos);
    let us = pos.side_to_move() as usize;
    let mut v = all[us] - all[1 - us];
    for (sq, c, kind) in pos.pieces() {
        if kind == PieceType::Pawn {
            let rank = (sq >> 3) as i32;
            let adv = if c as usize == 0 { rank - 1 } else { 6 - rank };
            let b = 8 * adv * adv;
            v += if c as usize == us { b } else { -b };
        }
    }
    v + mopup(pos)
}

fn qsearch(pos: &mut Board, mut alpha: i32, beta: i32, ply: usize, cx: &mut Ctx) -> i32 {
    cx.nodes += 1;
    let stand = static_eval(pos);
    if stand >= beta || ply >= 120 {
        return stand;
    }
    alpha = alpha.max(stand);
    let mut caps = std::mem::take(&mut cx.bufs[ply]);
    pos.captures_into(&mut caps);
    let list = caps.clone();
    cx.bufs[ply] = caps;
    let mut best = stand;
    for mv in list {
        let undo = pos.make(mv);
        let v = -qsearch(pos, -beta, -alpha, ply + 1, cx);
        pos.unmake(mv, undo);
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

fn mopup(pos: &Board) -> i32 {
    let (all, _, k) = census(pos);
    let us = pos.side_to_move() as usize;
    let them = 1 - us;
    let d = all[us] - all[them];
    if d.abs() < 300 {
        return 0;
    }
    let (strong, weak) = if d > 0 { (us, them) } else { (them, us) };
    let (ws, ss) = (k[weak] as i32, k[strong] as i32);
    let centre = |s: i32| {
        let (f, r) = (s & 7, s >> 3);
        (3 - f).max(f - 4) + (3 - r).max(r - 4)
    };
    let dist = ((ws & 7) - (ss & 7)).abs() + ((ws >> 3) - (ss >> 3)).abs();
    let bonus = 12 * centre(ws) + 6 * (14 - dist);
    if strong == us { bonus } else { -bonus }
}

struct Ctx<'a> {
    deadline: Instant,
    nodes: u64,
    stop: bool,
    path: Vec<u64>,
    history: &'a [u64],
    bufs: Vec<Vec<Move>>,
}

fn search(pos: &mut Board, depth: i32, ply: i32, mut alpha: i32, beta: i32, cx: &mut Ctx, first: Option<Move>) -> i32 {
    cx.nodes += 1;
    if cx.nodes & 1023 == 0 && Instant::now() >= cx.deadline {
        cx.stop = true;
    }
    if cx.stop {
        return 0;
    }
    let h = pos.hash();
    if ply > 0 && (cx.path.contains(&h) || cx.history.contains(&h) || pos.halfmove_clock() >= 100 || pos.insufficient_material()) {
        return 0;
    }
    let mut moves = std::mem::take(&mut cx.bufs[ply as usize]);
    pos.legal_moves_into(&mut moves);
    if moves.is_empty() {
        cx.bufs[ply as usize] = moves;
        return if pos.is_in_check() { -MATE + ply } else { 0 };
    }
    let in_check = pos.is_in_check();
    if depth <= 0 && !in_check {
        cx.bufs[ply as usize] = moves;
        return qsearch(pos, alpha, beta, ply as usize, cx);
    }
    // order: the given first move, captures by victim value, the rest
    let board = pos.core().board();
    let mut scored: Vec<(i32, Move)> = moves
        .iter()
        .map(|&mv| {
            let s = if Some(mv) == first {
                1_000_000
            } else {
                board.squares[mv.to() as usize].map_or(0, |p| 1000 + piece_value(p.kind))
            };
            (s, mv)
        })
        .collect();
    cx.bufs[ply as usize] = moves;
    scored.sort_by(|a, b| b.0.cmp(&a.0));
    cx.path.push(h);
    let mut best = -MATE;
    for (_, mv) in scored {
        let undo = pos.make(mv);
        let ext = if pos.is_in_check() { 1 } else { 0 };
        let v = -search(pos, depth - 1 + ext.min(1) * (ply < 2 * depth) as i32, ply + 1, -beta, -alpha, cx, None);
        pos.unmake(mv, undo);
        if cx.stop {
            break;
        }
        if v > best {
            best = v;
        }
        if v > alpha {
            alpha = v;
        }
        if alpha >= beta {
            break;
        }
    }
    cx.path.pop();
        eprintln!("all -MATE at ply {ply} depth {depth} a {alpha} b {beta} fen {}", pos.to_fen());
    }
    best
}

/// Iterative deepening until `deadline`; returns the best move of the last
/// completed depth (or the partial one if it improved), its score and depth.
pub fn convert(pos: &mut Board, deadline: Instant, history: &[u64]) -> Option<(Move, i32, i32)> {
    let mut root = Vec::new();
    pos.legal_moves_into(&mut root);
    if root.is_empty() {
        return None;
    }
    let mut cx = Ctx { deadline, nodes: 0, stop: false, path: Vec::new(), history, bufs: (0..128).map(|_| Vec::with_capacity(64)).collect() };
    let mut best: Option<(Move, i32, i32)> = None;
    let h0 = pos.hash();
    for depth in 1..40 {
        let mut order = root.clone();
        if let Some((m, _, _)) = best {
            order.retain(|&x| x != m);
            order.insert(0, m);
        }
        let (mut a, b) = (-MATE - 1, MATE + 1);
        let mut it_best: Option<(Move, i32)> = None;
        cx.path.push(h0);
        for &mv in &order {
            let undo = pos.make(mv);
            let v = -search(pos, depth - 1, 1, -b, -a, &mut cx, None);
            pos.unmake(mv, undo);
            if cx.stop {
                break;
            }
            if it_best.map_or(true, |(_, s)| v > s) {
                it_best = Some((mv, v));
            }
            if v > a {
                a = v;
            }
        }
        cx.path.pop();
        if let Some((m, s)) = it_best {
            if !cx.stop || best.map_or(true, |(_, bs, _)| s > bs) {
                best = Some((m, s, depth));
            }
        }
        if cx.stop || best.map_or(false, |(_, s, _)| s > MATE - 200) {
            break;
        }
    }
    best
}

