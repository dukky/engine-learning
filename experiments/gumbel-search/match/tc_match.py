"""Clock match between two UCI engines (e.g. 10+0.1), games in parallel.

Each opening is played twice with colours swapped. Rules from python-chess
(mate, stalemate, insufficient material, 50-move, threefold, ply cap); a
flag (time used > clock + grace) or an illegal move loses. Engine options go
in the command's environment (e.g. MCTS_NET=..) or in --a-option and --b-option
(a name that the engine does not list stops the match). A crash is a loss.

usage: tc_match.py --a CMD --b CMD --tc 10+0.1 --openings FILE --pairs 100 --concurrency 2 --jsonl out
"""
import argparse, json, math, os, random, shlex, subprocess, tempfile, threading, time
from multiprocessing import Pool, Queue

import chess

from match import drawn, load_openings, elo


class Uci:
    def __init__(self, cmd, options=()):
        self.err = tempfile.TemporaryFile()
        self.p = subprocess.Popen(shlex.split(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.err, text=True, bufsize=1)
        self.hung, self.nodes = False, 0  # nodes: of the last search, as the engine reports them
        self.nps, self.cpu, self.rss = 0, 0.0, 0
        self.names = set()  # of the options the engine says it has
        self.send("uci"); self.wait("uciok")
        for o in options:
            name, value = o.split("=", 1)
            # an engine passes over a name it does not know, and the match would be played without the option
            if name.lower() not in self.names:
                self.p.kill()
                raise RuntimeError(f"{cmd}: no option {name!r}; it has {', '.join(sorted(self.names)) or 'none'}")
            self.send(f"setoption name {name} value {value}")
        self.send("isready"); self.wait("readyok")

    def send(self, line):
        self.p.stdin.write(line + "\n"); self.p.stdin.flush()

    def tell(self, line):
        """`send` during a game: an engine that is gone stops nothing here, `wait` finds its answer missing."""
        try:
            self.send(line)
        except (BrokenPipeError, ValueError):  # (ValueError: closed below, an earlier time)
            try:
                self.p.stdin.close()
            except BrokenPipeError:
                pass

    def gone(self):
        """The exit code of an engine that gave no answer (killed if it still runs)."""
        self.hung, hung = True, self.hung
        try:
            return self.p.wait(None if hung else 5)
        except subprocess.TimeoutExpired:
            self.p.kill()
            return self.p.wait()

    def wait(self, prefix, limit=120):
        """The line that starts with `prefix`, or None if the engine is silent for `limit` seconds (it is killed then)."""
        timer = threading.Timer(limit, self.kill_hung)
        timer.start()
        try:
            for line in self.p.stdout:
                if line.startswith("option name "):
                    self.names.add(line[len("option name "):].split(" type ")[0].strip().lower())
                if "works with one thread only" in line:
                    raise RuntimeError(f"not the threads asked for: {line.strip()}")
                if line.startswith("info ") and " nodes " in line:
                    self.nodes = int(line.split(" nodes ")[1].split()[0])
                    if " nps " in line:
                        self.nps = int(line.split(" nps ")[1].split()[0])
                if line.startswith(prefix):
                    return line
        finally:
            timer.cancel()
        if prefix == "bestmove":  # hung or gone: the game is lost
            return None
        raise RuntimeError(f"no {prefix}: engine " + ("hung" if self.hung else "exited"))

    def usage(self):
        """Seconds of CPU used so far and peak memory in MB (Linux; the command must be the engine itself, or `env`)."""
        try:
            f = open(f"/proc/{self.p.pid}/stat").read().rsplit(")", 1)[1].split()
            self.cpu = (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
            self.rss = next(int(l.split()[1]) // 1024 for l in open(f"/proc/{self.p.pid}/status") if l.startswith("VmHWM"))
        except (OSError, StopIteration):
            pass
        return self.cpu

    def kill_hung(self):
        self.hung = True
        self.p.kill()

    def close(self):
        if self.hung:  # killed already
            self.p.wait()
            return
        try:
            self.send("quit"); self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def pin(q):
    """Each worker keeps to its own CPUs; the engines it starts inherit them."""
    if q is not None:
        os.sched_setaffinity(0, q.get())


def play(job):
    a_cmd, b_cmd, op, a_white, base, inc, plies, grace, nodes, nodes_b, opt_a, opt_b, odds = job
    ea, eb = Uci(a_cmd, opt_a), Uci(b_cmd, opt_b)
    start, op_moves = op
    board = chess.Board() if start == "startpos" else chess.Board(start[4:])
    moves = list(op_moves)
    for m in op_moves:
        board.push_uci(m)
    start_turn = board.turn
    # time odds: A's clock and increment are `odds` times B's
    times = {a_white: odds, not a_white: 1.0}
    clock = {c: base * times[c] for c in (chess.WHITE, chess.BLACK)}
    incs = {c: inc * times[c] for c in (chess.WHITE, chess.BLACK)}
    eng = {chess.WHITE: ea if a_white else eb, chess.BLACK: eb if a_white else ea}
    for e in (ea, eb):
        e.tell("ucinewgame")
    cpu0, took, nps = {e: e.usage() for e in (ea, eb)}, {ea: 0.0, eb: 0.0}, {ea: [], eb: []}
    nodes_of = {ea: [], eb: []}  # reported nodes per search (our engine: positions evaluated)
    ms = []  # wall time of every move in ms, from the first engine move
    res_w, reason = None, None
    while res_w is None:
        if board.is_checkmate():
            res_w, reason = (0.0 if board.turn == chess.WHITE else 1.0), "checkmate"; break
        if drawn(board):
            res_w, reason = 0.5, "draw"; break
        if len(moves) >= plies:
            res_w, reason = 0.5, "ply cap"; break
        e = eng[board.turn]
        e.tell("position " + start + (" moves " + " ".join(moves) if moves else ""))
        t0 = time.perf_counter()
        if nodes:
            e.tell(f"go nodes {nodes if e is ea else nodes_b}")
        else:
            e.tell(f"go wtime {int(clock[chess.WHITE]*1000)} btime {int(clock[chess.BLACK]*1000)} winc {int(incs[chess.WHITE]*1000)} binc {int(incs[chess.BLACK]*1000)}")
        # a hung engine loses the game: with a clock 30 s after its flag, with fixed nodes after 10 minutes
        line = e.wait("bestmove", 600 if nodes else clock[board.turn] + grace + 30)
        if line is None:
            what = "hung" if e.hung else "crashed"
            e.err.seek(0)
            print(f"{what.upper()}: {'A' if e is ea else 'B'} after {len(moves)} plies, exit {e.gone()}: position {start} moves {' '.join(moves)}\n{e.err.read()[-1500:].decode(errors='replace')}", flush=True)
            res_w, reason = (0.0 if board.turn == chess.WHITE else 1.0), what; break
        used = time.perf_counter() - t0
        ms.append(round(used * 1000))
        nodes_of[e].append(e.nodes)
        nps[e].append(e.nps)
        took[e] += used
        e.nodes = e.nps = 0
        clock[board.turn] -= 0 if nodes else used
        if clock[board.turn] < -grace:
            res_w, reason = (0.0 if board.turn == chess.WHITE else 1.0), "time"; break
        clock[board.turn] = max(clock[board.turn], 0.0) + incs[board.turn]
        bm = line.split()[1]
        try:
            mv = chess.Move.from_uci(bm)
        except ValueError:
            mv = None
        if mv is None or mv not in board.legal_moves:
            res_w, reason = (0.0 if board.turn == chess.WHITE else 1.0), f"illegal {bm}"; break
        board.push(mv); moves.append(bm)
    use = {k: {"s": round(took[e], 2), "cpu": round(e.usage() - cpu0[e], 2), "mb": e.rss, "nps": sorted(nps[e])[len(nps[e]) // 2] if nps[e] else 0} for k, e in (("a", ea), ("b", eb))}
    ea.close(); eb.close()
    early = {}  # searches that our engine gave up because its memory was full (it says so on stderr)
    for k, e in (("a", ea), ("b", eb)): e.err.seek(0); early[k] = e.err.read().count(b"SEARCH ENDED EARLY")
    res_a = res_w if a_white else 1.0 - res_w
    return {"start": start, "clock_left": {"a": round(clock[a_white], 2), "b": round(clock[not a_white], 2)}, "a_white": a_white, "res_a": res_a, "reason": reason, "plies": len(moves), "moves": moves, "early": early, "ms": ms, "use": use,
            "nodes": {"a": sum(nodes_of[ea]), "b": sum(nodes_of[eb]), "moves_a": len(nodes_of[ea]), "moves_b": len(nodes_of[eb])}, "first_mover_a": (start_turn == chess.WHITE) == a_white}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--tc", default="10+0.1"); ap.add_argument("--openings", required=True)
    ap.add_argument("--pairs", type=int, default=100); ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--plies", type=int, default=400); ap.add_argument("--grace", type=float, default=0.2)
    ap.add_argument("--a-time", type=float, default=1.0, help="time odds: A gets this many times B's clock and increment")
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--jsonl", default=None)
    ap.add_argument("--skip", type=int, default=0, help="skip this many openings (for sharding)")
    ap.add_argument("--nodes", type=int, default=0, help="go nodes N for both engines instead of a clock")
    ap.add_argument("--nodes-b", type=int, default=0, help="nodes for B when they differ (with --nodes)")
    ap.add_argument("--a-option", action="append", default=[], help="NAME=VALUE, sent as setoption"); ap.add_argument("--b-option", action="append", default=[])
    ap.add_argument("--pin", default="", help="CPUs for each game at a time, e.g. '0;2' or '0,1,2,3' (Linux)")
    args = ap.parse_args()
    base, inc = (float(x) for x in args.tc.split("+"))
    ops = load_openings(args.openings)
    random.Random(args.seed).shuffle(ops)
    jobs = [(args.a, args.b, op, w, base, inc, args.plies, args.grace, args.nodes, args.nodes_b or args.nodes, args.a_option, args.b_option, args.a_time) for op in ops[args.skip: args.skip + args.pairs] for w in (True, False)]
    log = open(args.jsonl, "w") if args.jsonl else None
    w = d = l = 0
    cpus = None
    if args.pin:
        sets = [{int(c) for c in s.split(",")} for s in args.pin.split(";")]
        assert len(sets) == args.concurrency, "--pin needs one set for each game at a time"
        cpus = Queue()
        for s in sets:
            cpus.put(s)
    with Pool(args.concurrency, pin, (cpus,)) as pool:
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
