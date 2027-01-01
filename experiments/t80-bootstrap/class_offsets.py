#!/usr/bin/env python3
"""Ceiling test of NETS-DESIGN.md, step 0: how much policy loss do offsets for move classes remove? No training.

  convert classes 384 < VAL.f > CLASSES
  class_offsets.py VAL.f CLASSES LOGITS.f32          the test (numpy)
  class_offsets.py --check VAL.f CLASSES [N]         classes of N records against python-chess and a plain exchange search

VAL.f: held-out records, 384 bytes, whole games in order (a new game starts where the ply does not rise). LOGITS.f32 (class_logits.py): the net's float
logit of each of the 64 move slots. The games are split at random in two halves: offsets are fitted (Newton, the loss is convex) on one
and reported on the other. Intervals: 95%, resampling the reporting half's games, offsets kept."""
import sys
import numpy as np

CLASS = ["quiet, safe", "check, safe", "quiet, losing", "check, losing"]
KIND = ["pawn", "knight", "bishop", "rook", "queen", "king"]


def u16(a):
    return np.ascontiguousarray(a).view("<u2")


def read(val, classes):
    v = np.fromfile(val, np.uint8).reshape(-1, 384)
    c = np.fromfile(classes, np.uint8).reshape(-1, 192)
    assert len(v) == len(c)
    return v, c[:, :64].copy(), np.ascontiguousarray(c[:, 64:]).view("<i2")


def boards(v):
    return np.stack([v[:, :32] & 15, v[:, :32] >> 4], 2).reshape(-1, 64)


class Data:
    """Moves of a set of positions in one list; `pos` says whose each is."""

    def __init__(self, z, t, ok, sel):
        self.n = len(sel)
        self.at = ok[sel]
        self.pos = np.nonzero(self.at)[0]
        self.z, self.t = z[sel][self.at].astype(np.float64), t[sel][self.at]
        self.sel = sel

    def take(self, a):
        return a[self.sel][self.at]

    def logp(self, z):
        m = np.full(self.n, -np.inf)
        np.maximum.at(m, self.pos, z)
        s = np.bincount(self.pos, np.exp(z - m[self.pos]), self.n)
        return z - m[self.pos] - np.log(s)[self.pos]

    def loss(self, z):
        return -np.bincount(self.pos, self.t * self.logp(z), self.n)


def fit(d, z, g, k):
    """Offsets of groups 0..k-1 (g = -1: none), minimising the mean loss of z + offset."""
    w, on = np.zeros(k), g >= 0
    pos, gg = d.pos[on], g[on]
    target = np.bincount(gg, d.t[on], k)
    ridge = 1e-3  # holds groups that never occur at 0
    for _ in range(30):
        zz = z.copy()
        zz[on] += w[gg]
        p = np.exp(d.logp(zz))[on]
        P = np.bincount(pos * k + gg, p, d.n * k).reshape(d.n, k)
        s = P.sum(0)
        step = np.linalg.solve(np.diag(s + ridge) - P.T @ P, target - s - ridge * w)
        w += np.clip(step, -1, 1)
        if np.abs(step).max() < 1e-6:
            break
    return w


def apply(z, g, w):
    return z + np.where(g >= 0, w[np.maximum(g, 0)], 0.0)


def main():
    v, cl, ex = read(*sys.argv[1:3])
    z = np.fromfile(sys.argv[3], np.float32).reshape(-1, 64)
    ok = cl != 255
    codes = u16(v[:, 64:192])
    assert (ok == (codes != 0xFFFF)).all() and (ok == (z > -1e8)).all()
    assert (((ex >= 0) == (cl & 2 == 0)) | ~ok).all(), "see and see_ge disagree"
    t = u16(v[:, 192:320]) * ok / 65535.0
    t /= t.sum(1, keepdims=True)
    ply, bd = u16(v[:, 58:60])[:, 0].astype(int), boards(v)
    game = np.cumsum(np.r_[0, np.diff(ply) <= 0])
    ng = game[-1] + 1
    men = (bd > 0).sum(1)
    phase = np.where(men > 24, 0, np.where(men > 12, 1, 2))
    kind = np.take_along_axis(bd, (codes & 63).astype(int), 1).astype(int) - 1
    to = (codes >> 6 & 63).astype(int)
    takes = np.take_along_axis(bd, to, 1) > 6
    c = np.where(ok, cl, 0).astype(int)

    half = np.random.default_rng(1230).permutation(ng) < ng // 2
    A, B = (Data(z, t, ok, np.nonzero(half[game] == h)[0]) for h in (True, False))
    boot = np.random.default_rng(1).multinomial(np.bincount(game[B.sel]).astype(bool).sum(), np.ones(ng)[np.bincount(game[B.sel], minlength=ng) > 0] / (ng - ng // 2), 4000)
    _, gb = np.unique(game[B.sel], return_inverse=True)
    size = boot @ np.bincount(gb)

    def ci(x):
        return "%+.4f [%+.4f, %+.4f]" % (x.mean(), *np.percentile(boot @ np.bincount(gb, x) / size, [2.5, 97.5]))

    everything = Data(z, t, ok, np.arange(len(v)))
    print(f"{len(v)} positions, {ng} games; fitted on {A.n}, reported on {B.n}; loss on all {everything.loss(everything.z).mean():.4f}")
    pr = np.exp(everything.logp(everything.z))
    for k in range(4):
        m = everything.take(c) == k
        print(f"  {CLASS[k]:14} {100 * m.mean():5.1f}% of moves, target {100 * everything.t[m].sum() / len(v):6.2f}%, net {100 * pr[m].sum() / len(v):6.2f}%, "
              f"most visited move in {100 * (c[:, 0] == k).mean():5.2f}%")

    chk = (c & 1).astype(float)
    top = lambda d: np.searchsorted(d.pos, np.arange(d.n))  # slot 0 is the most visited move
    rare = lambda d, zz: 100.0 * (np.exp(d.logp(zz))[top(d)] < 0.05)
    ga, gb3 = A.take(c) - 1, B.take(c) - 1
    for temp in (1.0, 1.2):
        a, b = A.z / temp, B.z / temp
        ca, cb = A.take(chk) / temp, B.take(chk) / temp
        plain, played = B.loss(b), B.loss(b + cb)
        print(f"\nTemperature {temp}: loss without bonus {plain.mean():.4f}, with +1 {played.mean():.4f}; best move under 5% prior {rare(B, b).mean():.2f}%, {rare(B, b + cb).mean():.2f}%")
        w1 = fit(A, a, np.where(ca > 0, 0, -1), 1)
        w3 = fit(A, a, ga, 3)
        wl = fit(A, a + ca, np.where(ga >= 1, 0, -1), 1)
        w2 = fit(A, a + ca, np.where(ga >= 1, ga - 1, -1), 2)
        for name, zz, w in (
            ("check offset alone", apply(b, np.where(cb > 0, 0, -1), w1), w1),
            ("three offsets", apply(b, gb3, w3), w3),
            ("+1 kept, one losing offset", apply(b + cb, np.where(gb3 >= 1, 0, -1), wl), wl),
            ("+1 kept, two losing offsets", apply(b + cb, np.where(gb3 >= 1, gb3 - 1, -1), w2), w2),
        ):
            l, r = B.loss(zz), rare(B, zz)
            print(f"  {name:28} {l.mean():.4f}  offsets {np.round(w * temp, 3)}  fall from plain {ci(plain - l)}, from played {ci(played - l)}; "
                  f"under 5%: {r.mean():.2f}%, change from plain {ci(r - rare(B, b))}, from played {ci(r - rare(B, b + cb))}")
    w3 = fit(A, A.z, ga, 3)
    back = fit(B, B.z, gb3, 3)
    print(f"\nHalves swapped: offsets {np.round(back, 3)}, fall {(A.loss(A.z) - A.loss(apply(A.z, ga, back))).mean():+.4f}")
    plain, three = B.loss(B.z), B.loss(apply(B.z, gb3, w3))
    print("Three offsets, fall from plain by phase (men on the board):")
    for i, name in enumerate(("over 24", "13 to 24", "12 or fewer")):
        m = phase[B.sel] == i
        print(f"  {name:12} {m.sum():6} positions {(plain - three)[m].mean():+.4f}")

    print("More classes, fitted and reported the same way (fall from plain; beyond the three offsets):")
    big = np.digitize(-ex, [1, 150, 400])  # not losing, up to a pawn, a piece, more
    pp = np.broadcast_to(phase[:, None], c.shape)
    splits = [
        ("class x phase", (c - 1) * 3 + pp, 9), ("class x moving piece", (c - 1) * 6 + kind, 18), ("class x capture", (c - 1) * 2 + takes, 6),
        ("class x size of the loss", np.where(big > 0, 1 + (c & 1) * 3 + big - 1, 0) - (c == 0), 7),
        ("class x piece x phase", ((c - 1) * 6 + kind) * 3 + pp, 54), ("class x to-square", (c - 1) * 64 + to, 192),
    ]
    for name, g, k in splits:
        g = np.where(c == 0, -1, g)
        w = fit(A, A.z, A.take(g), k)
        l = B.loss(apply(B.z, B.take(g), w))
        print(f"  {name:28} {k:3} offsets  {ci(plain - l)}  {ci(three - l)}")
        if k in (9, 18):
            for q in range(3):
                print(f"      {CLASS[q + 1]:14} {np.round(w.reshape(3, -1)[q], 2)}")
    print("Controls without classes:")
    for name, g, k in (("moving piece x capture", kind * 2 + takes, 12), ("moving piece x phase", kind * 3 + pp, 18)):
        w = fit(A, A.z, A.take(np.where(g == 0, -1, g)), k)
        print(f"  {name:28} {k - 1:3} offsets  {ci(plain - B.loss(apply(B.z, B.take(np.where(g == 0, -1, g)), w)))}")
    best = min((A.loss(A.z / x).mean(), x) for x in np.arange(0.9, 1.11, 0.01))[1]
    print(f"  temperature {best:.2f}                          {ci(plain - B.loss(B.z / best))}")


def check():
    import chess

    v, cl, ex = read(*sys.argv[2:4])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
    value = dict(zip(range(1, 7), (100, 320, 330, 500, 900, 20000)))

    def recapture(b, sq, side):
        """What `side` wins by taking on sq with its cheapest piece, or 0 if it had better not."""
        frm = sorted(b.attackers(side, sq), key=lambda s: (b.piece_type_at(s), s))
        if not frm:
            return 0
        won, b = value[b.piece_type_at(sq)], b.copy(stack=False)
        p = b.remove_piece_at(frm[0])
        b.set_piece_at(sq, p)
        if p.piece_type == chess.KING and b.attackers(not side, sq):
            return 0
        return max(0, won - recapture(b, sq, not side))

    moves = bad_check = bad_loss = bad_kind = 0
    count = np.zeros(4, int)
    for i in np.random.default_rng(7).choice(len(v), n, replace=False):
        b = chess.Board(None)
        for s, p in enumerate(boards(v[i:i + 1])[0]):
            if p:
                b.set_piece_at(s, chess.Piece((int(p) - 1) % 6 + 1, bool(p <= 6)))
        for bit, s in enumerate((chess.H1, chess.A1, chess.H8, chess.A8)):
            if v[i, 32] >> bit & 1:
                b.castling_rights |= chess.BB_SQUARES[s]
        assert b.is_valid(), b.fen()
        legal = set(b.legal_moves)
        codes = u16(v[i:i + 1, 64:192])[0]
        assert v[i, 34] == 64 or len(legal) == v[i, 34]
        for k in range(v[i, 34]):
            f, t, pr = int(codes[k]) & 63, int(codes[k]) >> 6 & 63, int(codes[k]) >> 12
            piece = b.piece_type_at(f)
            promo = [chess.QUEEN if piece == chess.PAWN and t >= 56 else None, chess.KNIGHT, chess.ROOK, chess.BISHOP][pr]
            m = chess.Move(f, t, promo)
            assert m in legal, (b.fen(), m)
            gain = value[b.piece_type_at(t)] if b.piece_at(t) else 0
            a = b.copy(stack=False)
            a.remove_piece_at(f)
            a.set_piece_at(t, chess.Piece(promo or piece, True))
            if promo:
                gain += value[promo] - 100
            see = gain - recapture(a, t, chess.BLACK)
            bad_check += b.gives_check(m) != bool(cl[i, k] & 1)
            bad_loss += (see < 0) != bool(cl[i, k] & 2)
            bad_kind += see != ex[i, k]
            count[cl[i, k]] += 1
            moves += 1
    print(f"{n} positions, {moves} moves, classes {count}: check differs {bad_check}, losing differs {bad_loss}, exchange value differs {bad_kind}")
    sys.exit(bool(bad_check or bad_loss))


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check()
    else:
        main()
