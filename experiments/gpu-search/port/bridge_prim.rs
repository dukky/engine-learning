// Board primitives for the C++ port of Rustduck's search (port/rd_search.h). Appended to the bridge by
// build_rustduck.sh. Move generation, make/undo, exchange evaluation and the net are Rustduck's own, so
// that the first comparison is of search logic alone.
pub struct Prim {
    board: Board,
    zobrist: tt::Zobrist,
    undo: Vec<(Move, Undo)>,
    nulls: Vec<(Option<u8>, u32, u32)>,
    moves: Vec<Move>,
}

#[repr(C)]
pub struct PrimState {
    pieces: [[u64; 6]; 2],
    occ: [u64; 2],
    squares: [u8; 64], // 0 empty, else 1 + colour * 6 + kind
    stm: u32,
    halfmove: u32,
}

#[no_mangle]
pub extern "C" fn rd_p_new() -> *mut Prim {
    let mut board = Board::new();
    board.attach_nnue(Some(net()));
    Box::into_raw(Box::new(Prim {
        board,
        zobrist: tt::Zobrist::new(),
        undo: Vec::new(),
        nulls: Vec::new(),
        moves: Vec::new(),
    }))
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_set(p: *mut Prim, fen: *const c_char) -> u64 {
    let p = &mut *p;
    p.undo.clear();
    p.nulls.clear();
    set_fen(&mut p.board, fen);
    tt::board_hash(&p.board, &p.zobrist)
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_state(p: *const Prim, out: *mut PrimState) {
    let b = &(*p).board;
    let out = &mut *out;
    out.pieces = b.bb.pieces;
    out.occ = b.bb.occ;
    for sq in 0..64 {
        out.squares[sq] = b.squares[sq].map_or(0, |pc| 1 + tt::piece_index(pc) as u8);
    }
    out.stm = color_index(b.side_to_move) as u32;
    out.halfmove = b.halfmove_clock;
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_gen(p: *mut Prim, captures: u32, threats: u64, out: *mut u16) -> u32 {
    let p = &mut *p;
    if threats != 0 {
        p.board.generate_legal_moves_with(captures != 0, Some(threats), &mut p.moves);
    } else {
        p.board.generate_legal_moves(captures != 0, &mut p.moves);
    }
    for (i, m) in p.moves.iter().enumerate() {
        *out.add(i) = m.raw();
    }
    p.moves.len() as u32
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_make(p: *mut Prim, mv: u16, key: u64) -> u64 {
    let p = &mut *p;
    let mv = Move::from_raw(mv);
    let undo = p.board.make_move(mv);
    let child = tt::child_hash(key, &p.board, mv, undo, &p.zobrist);
    p.undo.push((mv, undo));
    child
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_undo(p: *mut Prim) {
    let p = &mut *p;
    let (mv, undo) = p.undo.pop().expect("nothing to undo");
    p.board.undo_move(mv, undo);
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_null(p: *mut Prim, key: u64) -> u64 {
    let p = &mut *p;
    let b = &mut p.board;
    let old = (b.en_passant, b.halfmove_clock, b.fullmove_number);
    let black = b.side_to_move == Color::Black;
    b.en_passant = None;
    b.side_to_move = b.side_to_move.opposite();
    b.halfmove_clock = b.halfmove_clock.saturating_add(1);
    if black {
        b.fullmove_number = b.fullmove_number.saturating_add(1);
    }
    p.nulls.push(old);
    tt::null_move_hash(key, old.0, &p.zobrist)
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_unnull(p: *mut Prim) {
    let p = &mut *p;
    let old = p.nulls.pop().expect("no null move");
    let b = &mut p.board;
    (b.en_passant, b.halfmove_clock, b.fullmove_number) = old;
    b.side_to_move = b.side_to_move.opposite();
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_in_check(p: *const Prim) -> u32 {
    let b = &(*p).board;
    u32::from(b.is_in_check(b.side_to_move))
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_see(p: *const Prim, mv: u16) -> i32 {
    search::see(&(*p).board, Move::from_raw(mv))
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_see_ge(p: *const Prim, mv: u16, threshold: i32) -> u32 {
    u32::from(search::see_ge(&(*p).board, Move::from_raw(mv), threshold))
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_eval(p: *const Prim) -> i32 {
    let b = &(*p).board;
    eval::nnue_for_side(b, b.nnue.as_ref().expect("net attached"))
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_eval_for_side(p: *const Prim) -> i32 {
    eval_for_side(&(*p).board)
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_threats(p: *const Prim, out: *mut u64) {
    let b = &(*p).board;
    let m = movegen::threat_maps(b, b.side_to_move.opposite());
    for (i, v) in [m.pawn, m.minor, m.rook, m.all, movegen::pawn_attacks(b, b.side_to_move.opposite())]
        .into_iter()
        .enumerate()
    {
        *out.add(i) = v;
    }
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_gives_check(p: *const Prim, mv: u16) -> u32 {
    let b = &(*p).board;
    u32::from(movegen::CheckInfo::new(b).gives_check(b, Move::from_raw(mv)))
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_upcoming(
    p: *const Prim,
    history: *const u64,
    len: usize,
    key: u64,
    max_back: usize,
    except: u16,
) -> u32 {
    let b = &(*p).board;
    let history = std::slice::from_raw_parts(history, len);
    let any = cycle::upcoming_repetition(b, history, key, max_back)
        && (except == 0
            || cycle::upcoming_repetition_except(b, history, key, max_back, Move::from_raw(except)));
    u32::from(any)
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_insufficient(p: *const Prim) -> u32 {
    u32::from(search::is_insufficient_material(&(*p).board))
}
#[no_mangle]
pub unsafe extern "C" fn rd_p_stalemated(p: *mut Prim) -> u32 {
    let p = &mut *p;
    u32::from(search::stalemated(&mut p.board, &mut p.moves))
}
