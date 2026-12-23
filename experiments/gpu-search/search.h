// Evaluation and fixed-node alpha-beta search; included after chess.h by both the CPU and GPU builds.
#ifndef SEARCH_H
#define SEARCH_H

// ---- evaluation: material + a table-free piece-square score, integers only ----
INL int pst_score(int pt, int c, int sq) {
    int f = sq & 7, r = sq >> 3; if (c) r = 7 - r;
    int cf = f < 4 ? f : 7 - f, cr = r < 4 ? r : 7 - r, cen = cf + cr;
    switch (pt) {
        case PAWN: return 100 + 6 * (r - 1) * (r > 0) + 2 * cf + (r == 6 ? 40 : 0);
        case KNIGHT: return 320 + 7 * cen - (r == 0 ? 15 : 0);
        case BISHOP: return 330 + 3 * cen;
        case ROOK: return 500 + (r == 6 ? 20 : 0) + cf;
        case QUEEN: return 900 + cen;
        default: return (r == 0 ? 12 : 0) - 5 * cen;
    }
}
INL int eval_stm(const TH Pos& p) {
#ifdef EVAL_FAST
    return (p.stm ? -1 : 1) * (int)(POPC(p.col[0]) - POPC(p.col[1]));
#endif  // centipawns from the side to move's view
    int s[2] = {0, 0};
    for (int c = 0; c < 2; c++)
        for (int pt = 0; pt < 6; pt++) {
            u64 b = p.bb[pt] & p.col[c];
            while (b) { s[c] += pst_score(pt, c, CTZ(b)); b &= b - 1; }
        }
    return (p.stm ? s[1] - s[0] : s[0] - s[1]) + 8;
}

// ---- search ----
#ifndef S_MAXPLY
#define S_MAXPLY 48
#endif
#ifndef S_MVCAP
#define S_MVCAP 3072
#endif
#define S_INF 32000
#define S_MATE 30000

struct Frame { int alpha, beta, best, dep, base, n, idx, legal; u16 cur, bestmv, killer; u8 qs, chk; };
struct SearchResult { u32 move; int score; u32 nodes; int depth; };

INL int mvv_lva(const TH Pos& p, u16 m) {
    int fl = MV_FL(m), v = 0;
    if (fl == 5) v = PAWN; else if (fl == 4 || fl >= 12) v = piece_at(p, MV_TO(m));
    int a = piece_at(p, MV_FROM(m)), s = 0;
    if (fl == 4 || fl == 5 || fl >= 12) s = 10000 + v * 16 - a;
    if (fl >= 8) s += (fl & 3) == 3 ? 9000 : 0;
    return s;
}

// Resumable lane: the whole search state lives in LaneMem (device memory on the GPU), so a
// lane can run a slice of nodes, yield, and be resumed by a later dispatch; a finished lane
// is refilled with a new position by the kernel.
struct LaneMem {
    Pos st[S_MAXPLY + 2];
    Frame F[S_MAXPLY + 1];
    u16 mv[S_MVCAP]; short sc[S_MVCAP];
    Pos root, cur;
    SearchResult res;
    int ply, ret, phase, D, aborted, finished, state, item, max_depth;
    u32 nodes, node_limit, pv_move, pad;
};

template <class LP> INL void search_init(LP L, const TH Pos& root, u32 node_limit, int max_depth) {
    for (int i = 0; i <= S_MAXPLY; i++) L->F[i].killer = 0;
    L->root = root; L->cur = root;
    L->res.move = 0; L->res.score = 0; L->res.nodes = 0; L->res.depth = 0;
    L->ply = 0; L->ret = 0; L->phase = 0; L->D = 1; L->aborted = 0; L->finished = 0;
    L->nodes = 0; L->node_limit = node_limit; L->max_depth = max_depth; L->pv_move = 0;
    L->F[0].alpha = -S_INF; L->F[0].beta = S_INF; L->F[0].dep = 1;
}

// Runs up to `slice` more nodes; returns true when the search is finished (result in L->res).
// Iterative deepening to a node budget. Plain alpha-beta, check extension,
// MVV-LVA + one killer, quiescence on captures. No transposition table.
template <class LP> INL bool search_step(LP L, u32 slice) {
    if (L->finished) return true;
    int ply = L->ply, ret = L->ret, phase = L->phase, D = L->D;
    u32 nodes = L->nodes, start = nodes, node_limit = L->node_limit;
    bool aborted = L->aborted != 0, finished = false;
    Pos cur = L->cur;
    u16 pv_move = (u16)L->pv_move;
    for (;;) {
        if (phase == 0) {
            if (nodes - start >= slice) break;  // yield
            nodes++;
            bool done = false;
            if (nodes > node_limit) { aborted = true; ret = 0; done = true; }
            else if (ply > 0 && cur.hm >= 100) { ret = 0; done = true; }
            else if (ply > 0) {
                for (int k = 2; k <= cur.hm && k <= ply; k += 2)
                    if (L->st[ply - k].key == cur.key) { ret = 0; done = true; break; }
            }
            if (!done && ply >= S_MAXPLY) { ret = eval_stm(cur); done = true; }
            if (!done) {
                bool chk = in_check(cur);
                L->F[ply].chk = chk;
                int dp = L->F[ply].dep;
                if (chk && dp > 0) dp++;
                L->F[ply].dep = dp;
                bool q = dp <= 0;
                L->F[ply].qs = q;
                L->F[ply].best = -S_INF; L->F[ply].bestmv = 0; L->F[ply].legal = 0;
                if (q) {
                    int stand = eval_stm(cur);
                    if (stand >= L->F[ply].beta) { ret = stand; done = true; }
                    else { L->F[ply].best = stand; if (stand > L->F[ply].alpha) L->F[ply].alpha = stand; }
                }
            }
            if (!done) {
                int b = ply == 0 ? 0 : L->F[ply - 1].base + L->F[ply - 1].n;
                L->F[ply].base = b;
                if (b + 256 > S_MVCAP) { ret = eval_stm(cur); done = true; }
                else {
                    int cnt = gen_moves(cur, L->mv + b, L->F[ply].qs);
                    L->F[ply].n = cnt; L->F[ply].idx = 0;
                    u16 kl = L->F[ply].killer;
                    for (int i = 0; i < cnt; i++) {
                        u16 m = L->mv[b + i]; int s = mvv_lva(cur, m);
                        if (s == 0 && m == kl) s = 5000;
                        if (ply == 0 && m == pv_move) s = 20000;
                        L->sc[b + i] = (short)s;
                    }
                }
            }
            phase = done ? 2 : 1;
        } else if (phase == 1) {
            int b = L->F[ply].base, ix = L->F[ply].idx, cnt = L->F[ply].n;
            if (ix >= cnt) {
                if (!L->F[ply].qs && L->F[ply].legal == 0) ret = L->F[ply].chk ? -S_MATE + ply : 0;
                else ret = L->F[ply].best;
                phase = 2; continue;
            }
            int bi = ix;
            for (int i = ix + 1; i < cnt; i++) if (L->sc[b + i] > L->sc[b + bi]) bi = i;
            u16 m = L->mv[b + bi]; short ss = L->sc[b + bi];
            L->mv[b + bi] = L->mv[b + ix]; L->sc[b + bi] = L->sc[b + ix];
            L->mv[b + ix] = m; L->sc[b + ix] = ss; L->F[ply].idx = ix + 1;
            Pos child; make_move(cur, m, child);
            if (!legal_after(child, cur.stm)) continue;
            L->F[ply].legal++; L->F[ply].cur = m;
            L->F[ply + 1].alpha = -L->F[ply].beta; L->F[ply + 1].beta = -L->F[ply].alpha;
            L->F[ply + 1].dep = L->F[ply].dep - 1;
            L->st[ply] = cur; cur = child;
            ply++; phase = 0;
        } else if (phase == 2) {
            if (ply == 0) {  // iteration finished
                if (aborted) { finished = true; break; }
                L->res.move = L->F[0].bestmv; L->res.score = ret; L->res.depth = D; pv_move = L->F[0].bestmv;
                if (ret > S_MATE - 100 || ret < -S_MATE + 100 || D >= L->max_depth) { finished = true; break; }
                D++; cur = L->root; L->F[0].alpha = -S_INF; L->F[0].beta = S_INF; L->F[0].dep = D;
                phase = 0; continue;
            }
            ply--; cur = L->st[ply]; ret = -ret; phase = 3;
        } else {
            if (aborted) { ret = 0; phase = 2; continue; }
            if (ret > L->F[ply].best) { L->F[ply].best = ret; L->F[ply].bestmv = L->F[ply].cur; }
            if (ret > L->F[ply].alpha) L->F[ply].alpha = ret;
            if (L->F[ply].alpha >= L->F[ply].beta) {
                if (mvv_lva(cur, L->F[ply].cur) == 0) L->F[ply].killer = L->F[ply].cur;
                ret = L->F[ply].best; phase = 2;
            } else phase = 1;
        }
    }
    L->ply = ply; L->ret = ret; L->phase = phase; L->D = D; L->nodes = nodes; L->aborted = aborted;
    L->cur = cur; L->pv_move = pv_move;
    if (finished) {
        if (L->res.move == 0) {  // budget ran out inside depth 1: play the first legal move
            Pos r0 = L->root; u16 m0[256]; int k = gen_moves(r0, m0, false); Pos d;
            for (int i = 0; i < k; i++) { make_move(r0, m0[i], d); if (legal_after(d, r0.stm)) { L->res.move = m0[i]; break; } }
            L->res.score = 0;
        }
        L->res.nodes = nodes; L->finished = 1;
    }
    return finished;
}
#ifndef __METAL_VERSION__
INL SearchResult search_run(const Pos& root, u32 node_limit, int max_depth) {
    static thread_local LaneMem* L = nullptr;
    if (!L) L = (LaneMem*)calloc(1, sizeof(LaneMem));
    search_init(L, root, node_limit, max_depth);
    while (!search_step(L, 1u << 30)) {}
    return L->res;
}
#endif
#endif
