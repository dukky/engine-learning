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

// Iterative deepening to a node budget. Plain alpha-beta, check extension,
// MVV-LVA + one killer, quiescence on captures. No transposition table.
INL SearchResult search_run(const TH Pos& root, u32 node_limit, int max_depth) {
    Pos st[S_MAXPLY + 2];
    u16 mv[S_MVCAP]; short sc[S_MVCAP];
    Frame F[S_MAXPLY + 1];
    for (int i = 0; i <= S_MAXPLY; i++) F[i].killer = 0;
    SearchResult res; res.move = 0; res.score = 0; res.nodes = 0; res.depth = 0;
    u32 nodes = 0; bool aborted = false;
    u16 pv_move = 0;
    st[0] = root;
    for (int D = 1; D <= max_depth; D++) {
        F[0].alpha = -S_INF; F[0].beta = S_INF; F[0].dep = D;
        int ply = 0, ret = 0, phase = 0;  // 0 enter, 1 next move, 2 return, 3 child returned
        for (;;) {
            if (phase == 0) {
                nodes++;
                bool done = false;
                if (nodes > node_limit) { aborted = true; ret = 0; done = true; }
                else if (ply > 0 && (st[ply].hm >= 100)) { ret = 0; done = true; }
                else if (ply > 0) {
                    for (int k = 2; k <= st[ply].hm && k <= ply; k += 2)
                        if (st[ply - k].key == st[ply].key) { ret = 0; done = true; break; }
                }
                if (!done && ply >= S_MAXPLY) { ret = eval_stm(st[ply]); done = true; }
                if (!done) {
                    F[ply].chk = in_check(st[ply]);
                    if (F[ply].chk && F[ply].dep > 0) F[ply].dep++;
                    F[ply].qs = F[ply].dep <= 0;
                    F[ply].best = -S_INF; F[ply].bestmv = 0; F[ply].legal = 0;
                    if (F[ply].qs) {
                        int stand = eval_stm(st[ply]);
                        if (stand >= F[ply].beta) { ret = stand; done = true; }
                        else { F[ply].best = stand; if (stand > F[ply].alpha) F[ply].alpha = stand; }
                    }
                }
                if (!done) {
                    F[ply].base = ply == 0 ? 0 : F[ply - 1].base + F[ply - 1].n;
                    if (F[ply].base + 256 > S_MVCAP) { ret = eval_stm(st[ply]); done = true; }
                    else {
                        F[ply].n = gen_moves(st[ply], mv + F[ply].base, F[ply].qs); F[ply].idx = 0;
                        for (int i = 0; i < F[ply].n; i++) {
                            u16 m = mv[F[ply].base + i]; int s = mvv_lva(st[ply], m);
                            if (s == 0 && m == F[ply].killer) s = 5000;
                            if (ply == 0 && m == pv_move) s = 20000;
                            sc[F[ply].base + i] = (short)s;
                        }
                    }
                }
                phase = done ? 2 : 1;
            } else if (phase == 1) {
                int b = F[ply].base;
                if (F[ply].idx >= F[ply].n) {
                    if (!F[ply].qs && F[ply].legal == 0) ret = F[ply].chk ? -S_MATE + ply : 0;
                    else ret = F[ply].best;
                    phase = 2; continue;
                }
                int bi = F[ply].idx;  // selection of the best-scored remaining move
                for (int i = bi + 1; i < F[ply].n; i++) if (sc[b + i] > sc[b + bi]) bi = i;
                u16 m = mv[b + bi]; short ss = sc[b + bi];
                mv[b + bi] = mv[b + F[ply].idx]; sc[b + bi] = sc[b + F[ply].idx];
                mv[b + F[ply].idx] = m; sc[b + F[ply].idx] = ss; F[ply].idx++;
                make_move(st[ply], m, st[ply + 1]);
                if (!legal_after(st[ply + 1], st[ply].stm)) continue;
                F[ply].legal++; F[ply].cur = m;
                F[ply + 1].alpha = -F[ply].beta; F[ply + 1].beta = -F[ply].alpha; F[ply + 1].dep = F[ply].dep - 1;
                ply++; phase = 0;
            } else if (phase == 2) {
                if (ply == 0) break;
                ply--; ret = -ret; phase = 3;
            } else {
                if (aborted) { ret = 0; phase = 2; continue; }
                if (ret > F[ply].best) { F[ply].best = ret; F[ply].bestmv = F[ply].cur; }
                if (ret > F[ply].alpha) F[ply].alpha = ret;
                if (F[ply].alpha >= F[ply].beta) {
                    if (mvv_lva(st[ply], F[ply].cur) == 0) F[ply].killer = F[ply].cur;
                    ret = F[ply].best; phase = 2;
                } else phase = 1;
            }
        }
        if (aborted) break;
        res.move = F[0].bestmv; res.score = ret; res.depth = D; pv_move = F[0].bestmv;
        if (ret > S_MATE - 100 || ret < -S_MATE + 100) break;
    }
    if (res.move == 0) {  // budget ran out inside depth 1: play the first legal move
        u16 m0[256]; int k = gen_moves(root, m0, false); Pos d;
        for (int i = 0; i < k; i++) { make_move(root, m0[i], d); if (legal_after(d, root.stm)) { res.move = m0[i]; break; } }
        res.score = 0;
    }
    res.nodes = nodes;
    return res;
}
#endif
