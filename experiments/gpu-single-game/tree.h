// One alpha-beta tree over many lanes. A node whose first move is done (or that is expected to need all its moves)
// gives its other moves to other lanes and waits; each result comes back as if the lane had searched the move
// itself. Included by tree_lane.h, inside its namespace, after the frame functions.
//
// Nothing blocks: a lane only marks children it wants (K_WANTED). Between two steps `tree_spawn` starts them in free
// lanes, `tree_deliver` hands results back, and a lane whose parent's `epoch` has moved on gives up.
// A lane that waits (PH_JOIN with no result) is left out of the launch and costs only its memory.

INL bool tree_split_here(int split, int cutk, bool out, const Frame& f) {
    if (out) return true;
    return split && f.depth >= split && f.idx >= (f.cut ? cutk : 1);
}
#define TREE_CAN (g.split && (L->t.split_fp < 0 || L->t.split_fp == fp))
#define TREE_OUT (L->t.split_fp == fp && L->t.out > 0)
#define tree_split_here(g, f) tree_split_here(g.split, g.cutk, TREE_OUT, f)
#define tree_eager(g, f) (g.eager && !(f).cut && (f).beta - (f).alpha <= 1 && (f).depth >= g.split && !(f).ex)

INL int tree_slot(const Lane* L) {
    for (int i = 0; i < KIDS; i++) if (L->t.kid[i].state == K_FREE) return i;
    return -1;
}
INL bool tree_full(const Lane* L) { return L->t.out >= KIDS; }
INL void tree_put(Lane* L, int fp, const Frame& f, int resume, int depth, int alpha, int beta, bool cut) {
    Kid& k = L->t.kid[tree_slot(L)];
    k.mv = f.cur; k.depth = (short)depth; k.alpha = alpha; k.beta = beta; k.resume = (u8)resume;
    k.quiet = f.quiet; k.gives = f.gives; k.cut = cut; k.lane = -1;
    k.xs = resume >= RR_FIRST ? 0 : f.ext > 0 ? (u8)imin(255, f.xs + 1) : f.xs;
    k.state = K_WANTED;
    L->t.split_fp = fp;
    L->t.out++;
}
// A move of the open node goes to another lane; the node counts it as searched at once.
#define TREE_PUT(resume, depth, alpha, beta, cut) \
    { tree_put(L, fp, f, resume, depth, alpha, beta, cut); f.idx++; phase = f.mode == M_ROOT ? PH_ROOTNEXT : PH_NEXT; }
#define TREE_GIVE(resume, depth, alpha, beta, cut) \
    if (TREE_CAN && f.depth >= g.split) { TREE_PUT(resume, depth, alpha, beta, cut) break; }
// The same move again, with full depth or a wider window. While other children are out it must go to a lane too.
#define TREE_AGAIN(resume, depth, alpha, beta, cut) \
    if (TREE_OUT) { TREE_PUT(resume, depth, alpha, beta, cut) break; }

INL void tree_drop(Lane* L, int fp) {  // the open node is finished: children still out are useless
    if (L->t.split_fp != fp) return;
    if (L->t.out) {
        L->t.epoch++;
        for (int i = 0; i < KIDS; i++) L->t.kid[i].state = K_FREE;
    }
    L->t.split_fp = -1; L->t.out = L->t.done = 0;
}
// Takes results back. All that change nothing but the best score are used up here; the first that needs more
// (a better move, a cutoff, a search again) goes through the usual step for a returned child: true.
INL bool tree_take(Lane* L, int fp, Frame& f, const BPos& cur, int& ret) {
    for (int i = 0; i < KIDS && L->t.done; i++) {
        Kid& k = L->t.kid[i];
        if (k.state != K_DONE) continue;
        k.state = K_FREE;
        L->t.out--; L->t.done--;
        const int score = -k.ret;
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
        if (!L->t.out) L->t.split_fp = -1;  // deeper nodes of this lane may split again
        return true;
    }
    if (!L->t.out) L->t.split_fp = -1;
    return false;
}
#define TREE_TAKE \
    if (L->t.split_fp == fp && (phase == PH_NEXT || phase == PH_ROOTNEXT || phase == PH_JOIN)) { \
        if (L->t.done && tree_take(L, fp, f, cur, ret)) phase = PH_RET; \
        else if (phase == PH_JOIN) phase = f.mode == M_ROOT ? PH_ROOTNEXT : PH_NEXT; \
    }

// Starts child k of lane `from` in lane C.
INL void tree_spawn(Lane* lanes, int from, int k, int to) {
    Lane *L = lanes + from, *C = lanes + to;
    Kid& kid = L->t.kid[k];
    kid.state = K_OUT; kid.lane = to;
    const Frame& pf = L->F[L->t.split_fp];
    const int ply = pf.ply;
    C->age = L->age; C->ngame = L->ngame; C->null_idx = L->null_idx;
    BPos d;
    make(L->P[ply], kid.mv, d);
    C->P[ply + 1] = d;
    for (int i = 0; i <= L->ngame + ply; i++) { C->K[i] = L->K[i]; C->KT[i] = L->KT[i]; }
    C->K[L->ngame + ply + 1] = d.key; C->KT[L->ngame + ply + 1] = (u16)(d.key >> 48);
    for (int i = 0; i <= ply; i++) C->se[i] = L->se[i];
    for (int i = 0; i < RG_PLY + 2; i++) { C->kill[i][0] = L->kill[i][0]; C->kill[i][1] = L->kill[i][1]; }
    Frame f = {};
    f.mode = M_NEG; f.depth = kid.depth; f.alpha = kid.alpha; f.beta = kid.beta; f.ply = (u8)(ply + 1);
    f.prev = kid.mv; f.allow_null = 1; f.known = (signed char)kid.gives; f.cut = kid.cut; f.xs = kid.xs; f.est = -32768;
    C->F[0] = f;
    C->fp = 0; C->phase = PH_ENTER; C->ret = 0; C->nodes = 0; C->overflow = 0; C->rq = 0; C->max_fp = C->max_arena = 0;
    C->ev_key[0] = C->ev_key[1] = 0;
    TreePart& t = C->t;
    for (int i = 0; i < KIDS; i++) t.kid[i].state = K_FREE;
    t.split_fp = -1; t.out = t.done = 0; t.parent = from; t.parent_epoch = L->t.epoch; t.parent_kid = k; t.stagger = 0; t.ndefer = 0;
    // epoch goes on counting: old children of this lane must not take the new job for theirs
}
INL bool tree_dead(const Lane* lanes, const Lane* L) { return L->t.parent >= 0 && lanes[L->t.parent].t.epoch != L->t.parent_epoch; }
INL void tree_deliver(Lane* lanes, Lane* L) {
    if (!tree_dead(lanes, L)) {
        Lane* P = lanes + L->t.parent;
        Kid& k = P->t.kid[L->t.parent_kid];
        k.ret = L->ret; k.state = K_DONE;
        P->t.done++;
    }
    L->t.epoch++;
}
INL bool tree_waits(const Lane* L) { return L->phase == PH_JOIN && L->t.out && !L->t.done; }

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
