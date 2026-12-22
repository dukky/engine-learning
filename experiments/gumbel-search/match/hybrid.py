#!/usr/bin/env python3
"""UCI adapter: MCTS proposes a move, Rustduck decides (question 14 in t80-bootstrap/MATCHES.md).

  hybrid.py --rustduck BIN --mcts BIN     the hybrid, for `go movetime N`:
     0-60%    MCTS alone picks an incumbent
    60-75%    Rustduck picks a challenger among all other moves
    75-100%   Rustduck searches only these two and decides
  hybrid.py --rustduck BIN --share 0.4    the control: plain Rustduck with the last 40% of N, the
                                          time Rustduck has in the hybrid

From root_hybrid.py on branch rustduck-p1b-shortlist (4ebcb6a), cut to these two modes, with an
orderly shutdown (the reader thread is joined before the pipe is closed) and tree reuse allowed.
"""
import argparse, queue, subprocess, sys, threading, time

MCTS_SHARE, NOMINATED = 0.60, 0.75


class Engine:
    def __init__(self, path, options=()):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self.read)
        self.reader.start()
        try:
            self.ask("uci", "uciok")
            for o in options:
                self.send("setoption name " + o)
            self.ask("isready", "readyok")
        except BaseException:
            self.close()
            raise

    def read(self):
        for line in self.p.stdout:
            self.lines.put(line.strip())
        self.lines.put(None)

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def until(self, word, deadline):
        out = []
        while True:
            try:
                line = self.lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                raise RuntimeError(f"{self.p.args[0]}: no {word} in time") from None
            if line is None:
                raise RuntimeError(f"{self.p.args[0]}: gone, waiting for {word}")
            out.append(line)
            if line.split(" ")[0] == word or line.startswith(word):
                return out

    def ask(self, s, word, wait=30.0):
        self.send(s)
        return self.until(word, time.monotonic() + wait)

    def search(self, end, moves=()):
        """Best move of a search ending at `end`, and whether an iteration finished."""
        ms = int((end - time.monotonic()) * 1000)
        if ms < 1:
            return None, False
        out = self.ask(f"go movetime {ms}" + (" searchmoves " + " ".join(moves) if moves else ""), "bestmove", ms / 1000 + 5)
        return out[-1].split()[1], any(l.startswith("info depth ") for l in out)

    def close(self):
        # quit, wait for the engine, let the reader see the end of its output, then close the pipes
        try:
            self.send("quit")
            self.p.wait(timeout=3)
        except Exception:
            self.p.kill()
            self.p.wait()
        self.reader.join()
        self.p.stdin.close()
        self.p.stdout.close()


def hybrid(ab, mcts, ms):
    start = time.monotonic()
    at = lambda share: start + share * ms / 1000
    legal = [l.split()[0].rstrip(":") for l in ab.ask("divide 1", "info string divide") if not l.startswith("info ")]
    if len(legal) < 2:
        return (legal or ["0000"])[0], "forced"
    incumbent, _ = mcts.search(at(MCTS_SHARE))
    if incumbent not in legal:
        raise RuntimeError(f"illegal incumbent {incumbent}")
    challenger, _ = ab.search(at(NOMINATED), [m for m in legal if m != incumbent])
    if challenger is None or challenger == incumbent or challenger not in legal:
        raise RuntimeError(f"bad challenger {challenger}")
    move, done = ab.search(at(1.0), [incumbent, challenger])
    if move not in (None, incumbent, challenger):
        raise RuntimeError(f"{move} is neither {incumbent} nor {challenger}")
    if not done or move is None:
        return incumbent, "unverified"
    return move, "incumbent" if move == incumbent else "challenger"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rustduck", required=True)
    ap.add_argument("--mcts", help="the hybrid; without it plain Rustduck plays")
    ap.add_argument("--share", type=float, default=1.0, help="plain Rustduck's share of the move time")
    a = ap.parse_args()
    engines = [Engine(a.rustduck, ("Threads value 1", "Hash value 256", "OwnBook value false"))]
    try:
        ab = engines[0]
        ab.send("position startpos")
        ab.ask("go depth 1", "bestmove")  # nets loaded before the first clock
        if a.mcts:
            engines.append(Engine(a.mcts))
        for line in sys.stdin:
            line = line.strip()
            word = line.split(" ")[0]
            if word == "quit":
                break
            if word == "uci":
                print("id name hybrid" if a.mcts else f"id name rustduck {a.share}", "uciok", sep="\n", flush=True)
            elif word == "isready":
                for e in engines:
                    e.ask("isready", "readyok")
                print("readyok", flush=True)
            elif word in ("position", "ucinewgame"):
                for e in engines:
                    e.send(line)
            elif word == "go":
                t = line.split()
                if t[1:2] != ["movetime"] or len(t) != 3:
                    raise ValueError(f"only `go movetime N`: {line}")
                if a.mcts:
                    move, how = hybrid(ab, engines[1], int(t[2]))
                else:
                    move, how = ab.search(time.monotonic() + a.share * int(t[2]) / 1000)[0], "plain"
                print(f"info string challenger {how}\nbestmove {move or '0000'}", flush=True)
    finally:
        for e in engines:
            e.close()


if __name__ == "__main__":
    main()
