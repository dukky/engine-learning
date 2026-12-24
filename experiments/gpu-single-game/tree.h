// One alpha-beta tree over many lanes. A node whose first move is done (or that is expected to need all its moves)
// gives its other moves to other lanes and waits; each result comes back as if the lane had searched the move
// itself. Included by tree_lane.h, inside its namespace, after the frame functions.
//
// Nothing blocks: a lane only marks children it wants (K_WANTED). Between two steps `tree_spawn` starts them in free
// lanes, `tree_deliver` hands results back, and a lane whose place at its parent has been cleared (`serial`) gives up.
// A lane that waits (PH_JOIN with no result) is left out of the launch and costs only its memory.

// May this node give a move away now? The oldest child of an expected cut node is usually enough, so such a node has
// at most `cutk` out until `open` moves have failed.
#define TREE_OUT (f.out > 0)
#define TREE_CAN (g.split && L->t.out < KIDS && f.depth >= g.split && *g.free_lanes > g.reserve)
#define tree_split_here(g, f) ((f).out || (f).idx >= ((f).cut ? (g).cutk : 1))
#define tree_eager(g, f) ((g).eager && (f).beta - (f).alpha <= 1 && !(f).ex && (!(f).cut || (g).eager > 1))
#define tree_hold(g, L, f) ((f).out && ((L)->t.out >= KIDS || *(g).free_lanes <= (g).reserve || ((f).cut && (f).out >= (g).cutk && (f).idx - (f).out < (g).open)))

INL void tree_free(Lane* L, Kid& k, int fp_done) {
    if (k.state == K_DONE) L->t.done--;
    k.state = K_FREE; k.serial++;
    L->t.out--;
}
INL Kid& tree_put(Lane* L, int fp, Frame& f, int resume, int depth, int alpha, int beta, bool cut) {
    int i = 0;
    while (L->t.kid[i].state != K_FREE) i++;
    Kid& k = L->t.kid[i];
    k.mv = resume == R_NULL ? 0 : f.cur; k.depth = (short)depth; k.alpha = alpha; k.beta = beta; k.resume = (u8)resume;
    k.quiet = f.quiet; k.gives = f.gives; k.cut = cut; k.fp = (u8)fp; k.late = 0;
    k.xs = resume >= RR_FIRST ? 0 : f.ext > 0 && resume != R_NULL ? (u8)imin(255, f.xs + 1) : f.xs;
    k.null_idx = L->null_idx;
    k.state = K_WANTED;
    L->t.out++; f.out++;
    return k;
}
// A move of the open node goes to another lane; the node counts it as searched at once.
#define TREE_PUT(resume, depth, alpha, beta, cut) \
    { tree_put(L, fp, f, resume, depth, alpha, beta, cut); f.idx++; phase = f.mode == M_ROOT ? PH_ROOTNEXT : PH_NEXT; }
#define TREE_GIVE(resume, depth, alpha, beta, cut) if (TREE_CAN) { TREE_PUT(resume, depth, alpha, beta, cut) break; }
// The same move again, with full depth or a wider window.
#define TREE_AGAIN(resume, depth, alpha, beta, cut) if (TREE_CAN && f.out) { TREE_PUT(resume, depth, alpha, beta, cut) break; }

INL void tree_drop(Lane* L, int fp) {  // node fp is finished: children of it and of deeper nodes are useless
    if (!L->t.out) return;
    for (int i = 0; i < KIDS; i++) if (L->t.kid[i].state != K_FREE && L->t.kid[i].fp >= fp) tree_free(L, L->t.kid[i], 0);
}
// Takes results of the open node back. All that change nothing but the best score are used up here; the first that
// needs more (a better move, a cutoff, a search again) goes through the usual step for a returned child: true.
INL bool tree_take(Lane* L, int fp, Frame& f, const BPos& cur, int& ret) {
    if (!L->t.done || !f.out) return false;
    for (int i = 0; i < KIDS; i++) {
        Kid& k = L->t.kid[i];
        if (k.state != K_DONE || k.fp != fp) continue;
        const int score = -k.ret;
        tree_free(L, k, 1);
        f.out--;
        if (k.resume == R_NULL) {
            if (score < f.beta) continue;
            f.null_save = (short)k.null_idx; f.resume = R_NULL;
            ret = k.ret;
            return true;
        }
        if (score <= f.alpha) {
            if (score > f.best) { f.best = score; f.best_move = k.mv; }
            if (f.mode != M_ROOT) {
                u16* tried = L->tried + f.base;
                if (k.quiet) tried[f.ntq++] = k.mv;
                else if (is_capture(cur, k.mv)) tried[f.n - 1 - f.ntc++] = k.mv;
            }
            continue;
        }
        f.idx--;
        f.cur = k.mv; f.quiet = k.quiet; f.gives = k.gives; f.resume = k.resume; f.ext = 0;
        BPos d;
        make(cur, k.mv, d);
        const int ply = f.ply;
        L->P[ply + 1] = d;
        L->K[L->ngame + ply + 1] = d.key; L->KT[L->ngame + ply + 1] = (u16)(d.key >> 48);
        ret = k.ret;
        return true;
    }
    return false;
}
#define TREE_TAKE \
    if (phase == PH_NEXT || phase == PH_ROOTNEXT || phase == PH_JOIN) { \
        if (tree_take(L, fp, f, cur, ret)) phase = PH_RET; \
        else if (phase == PH_JOIN) phase = f.mode == M_ROOT ? PH_ROOTNEXT : PH_NEXT; \
    }
// A result for a node further up that cuts it off ends whatever the lane is doing below it.
INL bool tree_news(Lane* L, int& fp, Frame& f, BPos& cur, int& phase) {
    L->t.news = 0;
    int top = fp, at = -1;
    for (int i = 0; i < KIDS; i++) {
        const Kid& k = L->t.kid[i];
        if (k.state != K_DONE || k.fp >= top || k.resume == R_RED || k.resume == RR_RED) continue;
        if (-k.ret >= L->F[k.fp].beta) { top = k.fp; at = i; }
    }
    if (at < 0) return false;
    L->null_idx = L->t.kid[at].null_idx;
    tree_drop(L, top + 1);
    fp = top; f = L->F[fp]; cur = L->P[f.ply];
    phase = PH_JOIN;
    return true;
}

// Starts child k of lane `from` in lane `to`.
INL void tree_spawn(Lane* lanes, int from, int k, int to) {
    Lane *L = lanes + from, *C = lanes + to;
    Kid& kid = L->t.kid[k];
    kid.state = K_OUT; kid.lane = to;
    const Frame& pf = L->F[kid.fp];
    const int ply = pf.ply, null = kid.resume == R_NULL;
    C->age = L->age; C->ngame = L->ngame; C->null_idx = null ? L->ngame + ply + 1 : kid.null_idx;
    BPos d;
    if (null) make_null(L->P[ply], d);
    else make(L->P[ply], kid.mv, d);
    C->P[ply + 1] = d;
    for (int i = 0; i <= L->ngame + ply; i++) { C->K[i] = L->K[i]; C->KT[i] = L->KT[i]; }
    C->K[L->ngame + ply + 1] = d.key; C->KT[L->ngame + ply + 1] = (u16)(d.key >> 48);
    for (int i = 0; i <= ply; i++) C->se[i] = L->se[i];
    for (int i = 0; i < RG_PLY + 2; i++) { C->kill[i][0] = L->kill[i][0]; C->kill[i][1] = L->kill[i][1]; }
    Frame f = {};
    f.mode = M_NEG; f.depth = kid.depth; f.alpha = kid.alpha; f.beta = kid.beta; f.ply = (u8)(ply + 1);
    f.prev = kid.mv; f.allow_null = !null; f.known = (signed char)(null ? 0 : kid.gives); f.cut = kid.cut; f.xs = kid.xs; f.est = -32768;
    f.thr = kid.late_r;
    C->F[0] = f;
    C->fp = 0; C->phase = kid.late ? PH_LATE : PH_ENTER; C->ret = 0; C->nodes = 0; C->overflow = 0; C->rq = 0; C->max_fp = C->max_arena = 0;
    C->ev_key[0] = C->ev_key[1] = 0;
    TreePart& t = C->t;
    for (int i = 0; i < KIDS; i++) t.kid[i].state = K_FREE;
    t.out = t.done = t.news = 0; t.parent = from; t.parent_serial = kid.serial; t.parent_kid = k; t.stagger = 0; t.ndefer = 0; t.red = 0;
}
INL bool tree_dead(const Lane* lanes, const Lane* L) { return L->t.parent >= 0 && lanes[L->t.parent].t.kid[L->t.parent_kid].serial != L->t.parent_serial; }
INL void tree_deliver(Lane* lanes, Lane* L) {
    Lane* P = lanes + L->t.parent;
    Kid& k = P->t.kid[L->t.parent_kid];
    if (k.late && !L->t.red) k.resume = R_ZW;  // searched at full depth after all
    k.ret = L->ret; k.state = K_DONE;
    P->t.done++; P->t.news = 1;
}
INL void tree_end(Lane* L) {  // the lane stops: so must the lanes that work for it
    for (int i = 0; i < KIDS; i++) if (L->t.kid[i].state != K_FREE) { L->t.kid[i].state = K_FREE; L->t.kid[i].serial++; }
    L->t.out = L->t.done = L->t.news = 0;
}
INL bool tree_waits(const Lane* L) {
    if (L->phase != PH_JOIN || L->t.news) return false;
    if (L->t.done) for (int i = 0; i < KIDS; i++) if (L->t.kid[i].state == K_DONE && L->t.kid[i].fp == L->fp) return false;
    return true;
}

// Moves another lane is searching right now (marked by the child's key) are put off to the end of the node.
INL u32 mark_of(u64 key) { return (u32)(key >> 32) | 1; }
#define TREE_MARKED (g.mark && f.mode == M_NEG && f.pick == PK_MAIN && f.depth >= g.mark)
constexpr u32 MARKS = 1u << 20;
#define TREE_DEFER \
    if (TREE_MARKED) { \
        u32& at = g.marks[(u32)d.key & (MARKS - 1)]; \
        if (f.idx && !f.again && at == mark_of(d.key) && L->t.ndefer < 256) { \
            L->t.put_off[L->t.ndefer++] = f.cur | (u32)f.quiet << 16 | (u32)f.exempt << 17 | (u32)f.stage << 18; \
            f.ndef++; phase = PH_NEXT; break; \
        } \
        at = mark_of(d.key); \
    }
#define TREE_UNMARK \
    if (TREE_MARKED) { u32& at = g.marks[(u32)L->P[ply + 1].key & (MARKS - 1)]; if (at == mark_of(L->P[ply + 1].key)) at = 0; }
