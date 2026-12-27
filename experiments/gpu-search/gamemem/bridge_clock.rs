// Built beside the pinned Rustduck sources by build_rustduck.sh.
use super::*;
use std::ffi::{c_char, CStr};
use std::sync::{Arc, OnceLock};

fn net() -> Arc<nnue::Network> {
    static NET: OnceLock<Arc<nnue::Network>> = OnceLock::new();
    // RD_NETFILE: another net of the same king layout (16-bit file) in place of the built-in one.
    NET.get_or_init(|| {
        Arc::new(match std::env::var_os("RD_NETFILE") {
            Some(path) => nnue::Network::from_bytes(&std::fs::read(path).expect("RD_NETFILE")).expect("a net of this layout"),
            None => nnue::Network::embedded(),
        })
    })
    .clone()
}

unsafe fn set_fen(board: &mut Board, ptr: *const c_char) {
    // The experiment passes a live, NUL-terminated ASCII FEN for this call.
    board.set_fen(CStr::from_ptr(ptr).to_str().expect("valid FEN bytes"));
}

fn unpack(m: u16) -> Move {
    let flag = m >> 12;
    let promotion = (flag >= 8).then(|| match flag & 3 {
        0 => PieceType::Knight,
        1 => PieceType::Bishop,
        2 => PieceType::Rook,
        _ => PieceType::Queen,
    });
    Move::new(
        (m & 63) as u8,
        ((m >> 6) & 63) as u8,
        promotion,
        flag == 5,
        flag == 2 || flag == 3,
    )
}

fn pack(board: &Board, mv: Move) -> u16 {
    let from = mv.from();
    let to = mv.to();
    let capture = board.squares[to as usize].is_some();
    let flag = if let Some(kind) = mv.promotion() {
        let offset = match kind {
            PieceType::Knight => 0,
            PieceType::Bishop => 1,
            PieceType::Rook => 2,
            PieceType::Queen => 3,
            _ => unreachable!("illegal promotion"),
        };
        (if capture { 12 } else { 8 }) + offset
    } else if mv.is_castle() {
        if to > from {
            2
        } else {
            3
        }
    } else if mv.is_en_passant() {
        5
    } else if capture {
        4
    } else if board.squares[from as usize].is_some_and(|p| p.kind == PieceType::Pawn)
        && from.abs_diff(to) == 16
    {
        1
    } else {
        0
    };
    u16::from(from) | (u16::from(to) << 6) | (flag << 12)
}

pub struct Eval {
    board: Board,
    undo: Vec<(Move, Undo)>,
    null_ep: Vec<(Option<u8>, u32)>,
}

#[no_mangle]
pub extern "C" fn rd_eval_new() -> *mut Eval {
    let mut board = Board::new();
    board.attach_nnue(Some(net()));
    Box::into_raw(Box::new(Eval {
        board,
        undo: Vec::with_capacity(MAX_PLY),
        null_ep: Vec::new(),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn rd_eval_free(ctx: *mut Eval) {
    drop(Box::from_raw(ctx));
}

#[no_mangle]
pub unsafe extern "C" fn rd_eval_reset(ctx: *mut Eval, fen: *const c_char) {
    let ctx = &mut *ctx;
    assert!(
        ctx.undo.is_empty(),
        "prototype left moves on the evaluator stack"
    );
    set_fen(&mut ctx.board, fen);
}

#[no_mangle]
pub unsafe extern "C" fn rd_eval_push(ctx: *mut Eval, bits: u16) {
    let ctx = &mut *ctx;
    let mv = unpack(bits);
    let undo = ctx.board.make_move(mv);
    ctx.undo.push((mv, undo));
}

#[no_mangle]
pub unsafe extern "C" fn rd_eval_pop(ctx: *mut Eval) {
    let ctx = &mut *ctx;
    let (mv, undo) = ctx.undo.pop().expect("prototype evaluator stack underflow");
    ctx.board.undo_move(mv, undo);
}

// A null move only passes the turn: the net input does not change.
#[no_mangle]
pub unsafe extern "C" fn rd_eval_push_null(ctx: *mut Eval) {
    let ctx = &mut *ctx;
    let ep = ctx.board.en_passant;
    ctx.null_ep.push((ep, ctx.board.halfmove_clock));
    ctx.board.halfmove_clock = 0; // as the experiment's search does
    ctx.board.en_passant = None;
    ctx.board.side_to_move = ctx.board.side_to_move.opposite();
}

#[no_mangle]
pub unsafe extern "C" fn rd_eval_pop_null(ctx: *mut Eval) {
    let ctx = &mut *ctx;
    ctx.board.side_to_move = ctx.board.side_to_move.opposite();
    (ctx.board.en_passant, ctx.board.halfmove_clock) = ctx.null_ep.pop().expect("no null move to undo");
}

#[no_mangle]
pub unsafe extern "C" fn rd_eval_score(ctx: *const Eval) -> i32 {
    eval_for_side(&(*ctx).board)
}

#[no_mangle]
pub unsafe extern "C" fn rd_eval_check(ctx: *const Eval, fen: *const c_char) -> i32 {
    let live = &(*ctx).board;
    let mut fresh = Board::new();
    set_fen(&mut fresh, fen);
    if live.squares != fresh.squares
        || live.side_to_move != fresh.side_to_move
        || live.castling != fresh.castling
        || live.en_passant != fresh.en_passant
        || live.halfmove_clock != fresh.halfmove_clock
    {
        return 0;
    }
    fresh.attach_nnue(Some(net()));
    i32::from(eval_for_side(live) == eval_for_side(&fresh))
}

pub struct Full {
    board: Board,
    engine: EngineState,
}

#[repr(C)]
pub struct ResultRow {
    mv: u32,
    score: i32,
    nodes: u32,
    depth: i32,
}

#[no_mangle]
pub extern "C" fn rd_full_new(hash_mb: u32) -> *mut Full {
    let mut engine = EngineState::new();
    if hash_mb != engine.hash_mb as u32 {
        engine.set_hash(hash_mb as usize);
    }
    memlab::from_env(&mut engine); // the tables of RD_MEM, if it is set
    Box::into_raw(Box::new(Full {
        board: Board::new(),
        engine,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn rd_full_free(ctx: *mut Full) {
    drop(Box::from_raw(ctx));
}

#[no_mangle]
pub unsafe extern "C" fn rd_full_reset(ctx: *mut Full, fen: *const c_char) {
    let ctx = &mut *ctx;
    ctx.engine.clear_for_new_game();
    set_fen(&mut ctx.board, fen);
    ctx.engine
        .position_history
        .push(board_hash(&ctx.board, &ctx.engine.zobrist));
}

#[no_mangle]
pub unsafe extern "C" fn rd_full_play(ctx: *mut Full, bits: u16) {
    let ctx = &mut *ctx;
    ctx.board.make_move(unpack(bits));
    ctx.engine
        .position_history
        .push(board_hash(&ctx.board, &ctx.engine.zobrist));
}

#[no_mangle]
pub unsafe extern "C" fn rd_full_go(ctx: *mut Full, nodes: u32, depth: i32) -> ResultRow {
    go_text(ctx, &format!("go nodes {nodes} depth {depth}"))
}
unsafe fn go_text(ctx: *mut Full, command: &str) -> ResultRow {
    let ctx = &mut *ctx;
    ctx.engine.last_search_nodes = 0;
    // RD_COLD: forget everything but the game's positions before each search, as a lane without
    // state from move to move does.
    if std::env::var_os("RD_COLD").is_some() {
        let history = ctx.engine.position_history.clone();
        ctx.engine.clear_for_new_game();
        ctx.engine.position_history = history;
    }
    search::LAST_SEARCH_DEPTH.with(|d| d.set(0));
    let quiet = search::QUIET_SEARCH.with(|q| q.replace(true));
    let best = search::handle_go(
        command,
        &mut ctx.board,
        &mut ctx.engine,
    );
    search::QUIET_SEARCH.with(|q| q.set(quiet));
    let depth = search::LAST_SEARCH_DEPTH.with(|d| d.get());
    let score = if depth > 0 {
        search::LAST_SEARCH_SCORE.with(|s| s.get())
    } else if best.is_none() && ctx.board.is_in_check(ctx.board.side_to_move) {
        -MATE_SCORE
    } else {
        0
    };
    let mv = best
        .map(|text| {
            let native =
                parse_uci_move(&mut ctx.board, &text).expect("Rustduck returned a legal move");
            u32::from(pack(&ctx.board, native))
        })
        .unwrap_or(0);
    ResultRow {
        mv,
        score,
        nodes: ctx.engine.last_search_nodes as u32,
        depth,
    }
}

// An option as `setoption` sets it; the constants of a tune need the engine built with its `tune` feature, and count for
// every engine of the process from then on (each engine's reduction table: until the next such call on that engine).
#[no_mangle]
pub unsafe extern "C" fn rd_full_option(ctx: *mut Full, name: *const c_char, value: i32) {
    let name = CStr::from_ptr(name).to_str().expect("option name");
    uci::handle_setoption(&format!("setoption name {name} value {value}"), &mut (*ctx).engine);
}

// Only with the engine copy of experiments/gpu-search/gamemem (its `NodeClock`): a search on a clock that counts nodes, and the clock alone.
#[no_mangle]
pub unsafe extern "C" fn rd_full_clock(ctx: *mut Full, own: i64, inc: i64, other: i64, other_inc: i64, depth: i32) -> ResultRow {
    let (own, other) = (own.max(1), other.max(1));
    (*ctx).engine.node_clock = true;
    let white = (*ctx).board.side_to_move == Color::White;
    let (w, b, wi, bi) = if white { (own, other, inc, other_inc) } else { (other, own, other_inc, inc) };
    let row = go_text(ctx, &format!("go wtime {w} btime {b} winc {wi} binc {bi} depth {depth}"));
    (*ctx).engine.node_clock = false;
    row
}
#[no_mangle]
pub unsafe extern "C" fn rd_clock_limits(own: u64, inc: u64, other: u64, other_inc: u64, base_pct: u64, opponent_pct: i32, out: *mut u64) {
    let (soft, hard) = search::clock_limits(own, inc, None, 0, base_pct, Some((other, other_inc)), opponent_pct);
    *out = soft;
    *out.add(1) = hard;
}
