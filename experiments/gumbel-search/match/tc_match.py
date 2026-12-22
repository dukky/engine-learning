"""Clock match between two UCI engines (e.g. 10+0.1), games in parallel.

Each opening is played twice with colours swapped. Rules from python-chess
(mate, stalemate, insufficient material, 50-move, threefold, ply cap); a
flag (time used > clock + grace) or an illegal move loses. Engine options go
in the command's environment (e.g. MCTS_NET=..), so no setoption is sent.

usage: tc_match.py --a CMD --b CMD --tc 10+0.1 --openings FILE --pairs 100 --concurrency 2 --jsonl out
"""
import argparse, json, math, random, shlex, subprocess, time
from multiprocessing import Pool

import chess

from match import load_openings, elo


class Uci:
    def __init__(self, cmd):
        self.p = subprocess.Popen(shlex.split(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        self.challenger = None
        try:
            self.send("uci"); self.wait("uciok"); self.send("isready"); self.wait("readyok")
        except BaseException:
            self.close()
            raise

    def send(self, line):
        self.p.stdin.write(line + "\n"); self.p.stdin.flush()

    def wait(self, prefix):
        for line in self.p.stdout:
            if line.startswith("info string challenger "):
                self.challenger = line.split()[3]
            if line.startswith(prefix):
                return line
        raise RuntimeError("engine exited")

    def close(self):
        try:
            self.send("quit"); self.p.wait(timeout=5)
        except Exception:
            if self.p.poll() is None:
                self.p.kill()
            self.p.wait()
        finally:
            self.p.stdin.close()
            self.p.stdout.close()


def play(job):
    a_cmd, b_cmd, *settings = job
    ea = Uci(a_cmd)
    try:
        eb = Uci(b_cmd)
        try:
            return play_opening(ea, eb, *settings)
        finally:
            eb.close()
    finally:
        ea.close()


def play_opening(ea, eb, op, a_white, base, inc, plies, grace, nodes, nodes_b, movetime):
    start, op_moves = op
    board = chess.Board() if start == "startpos" else chess.Board(start[4:])
    moves = list(op_moves)
    for m in op_moves:
        board.push_uci(m)
    start_turn = board.turn
    clock = {chess.WHITE: base, chess.BLACK: base}
    eng = {chess.WHITE: ea if a_white else eb, chess.BLACK: eb if a_white else ea}
    for e in (ea, eb):
        e.send("ucinewgame")
        if movetime:
            e.send("isready")
            e.wait("readyok")
    ms = []  # wall time of every move in ms, from the first engine move
    challengers = []
    res_w, reason = None, None
    while res_w is None:
        if board.is_checkmate():
            res_w, reason = (0.0 if board.turn == chess.WHITE else 1.0), "checkmate"; break
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw() or board.halfmove_clock >= 100:
            res_w, reason = 0.5, "draw"; break
        if len(moves) >= plies:
            res_w, reason = 0.5, "ply cap"; break
        e = eng[board.turn]
        e.challenger = None
        e.send("position " + start + (" moves " + " ".join(moves) if moves else ""))
        t0 = time.perf_counter()
        if movetime:
            e.send(f"go movetime {movetime}")
        elif nodes:
            e.send(f"go nodes {nodes if e is ea else nodes_b}")
        else:
            e.send(f"go wtime {int(clock[chess.WHITE]*1000)} btime {int(clock[chess.BLACK]*1000)} winc {int(inc*1000)} binc {int(inc*1000)}")
        line = e.wait("bestmove")
        used = time.perf_counter() - t0
        ms.append(round(used * 1000))
        if movetime:
            challengers.append(e.challenger)
        if not (nodes or movetime):
            clock[board.turn] -= used
        if (movetime and used > movetime / 1000 + grace) or clock[board.turn] < -grace:
            res_w, reason = (0.0 if board.turn == chess.WHITE else 1.0), "time"; break
        clock[board.turn] = max(clock[board.turn], 0.0) + inc
        bm = line.split()[1]
        try:
            mv = chess.Move.from_uci(bm)
        except ValueError:
            mv = None
        if mv is None or mv not in board.legal_moves:
            res_w, reason = (0.0 if board.turn == chess.WHITE else 1.0), f"illegal {bm}"; break
        board.push(mv); moves.append(bm)
    res_a = res_w if a_white else 1.0 - res_w
    return {"start": start, "clock_left": {"a": round(clock[a_white], 2), "b": round(clock[not a_white], 2)}, "a_white": a_white, "res_a": res_a, "reason": reason, "plies": len(moves), "moves": moves, "ms": ms, "challengers": challengers, "first_mover_a": (start_turn == chess.WHITE) == a_white}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--tc", default="10+0.1"); ap.add_argument("--openings", required=True)
    ap.add_argument("--pairs", type=int, default=100); ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--plies", type=int, default=400); ap.add_argument("--grace", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--jsonl", default=None)
    ap.add_argument("--skip", type=int, default=0, help="skip this many openings (for sharding)")
    ap.add_argument("--nodes", type=int, default=0, help="go nodes N for both engines instead of a clock")
    ap.add_argument("--nodes-b", type=int, default=0, help="nodes for B when they differ (with --nodes)")
    ap.add_argument("--movetime", type=int, default=0, help="fixed milliseconds per move for both engines")
    args = ap.parse_args()
    if args.movetime < 0 or (args.movetime and (args.nodes or args.nodes_b)):
        ap.error("--movetime must be positive and cannot be combined with node limits")
    base, inc = (float(x) for x in args.tc.split("+"))
    ops = load_openings(args.openings)
    random.Random(args.seed).shuffle(ops)
    jobs = [(args.a, args.b, op, w, base, inc, args.plies, args.grace, args.nodes, args.nodes_b or args.nodes, args.movetime) for op in ops[args.skip: args.skip + args.pairs] for w in (True, False)]
    log = open(args.jsonl, "w") if args.jsonl else None
    w = d = l = 0
    with Pool(args.concurrency) as pool:
        for r in pool.imap_unordered(play, jobs):
            w += r["res_a"] == 1.0; d += r["res_a"] == 0.5; l += r["res_a"] == 0.0
            if log:
                log.write(json.dumps(r) + "\n"); log.flush()
            n = w + d + l
            s = (w + 0.5 * d) / n
            de, h = elo(s, n)
            print(f"{n:4d} games  A {w}W {d}D {l}L  score {s:.3f}  Elo {de:+.0f} +- {h:.0f}  ({r['reason']})", flush=True)
    n = w + d + l
    s = (w + 0.5 * d) / n
    de, h = elo(s, n)
    print(f"FINAL {n} games: A {w}W {d}D {l}L, score {s:.3f}, Elo A-B {de:+.1f} +- {h:.1f}")


if __name__ == "__main__":
    main()
