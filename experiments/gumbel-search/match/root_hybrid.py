#!/usr/bin/env python3
"""Fixed-movetime UCI adapter for the Rustduck root-challenger experiment."""

import argparse
from contextlib import ExitStack
import queue
import subprocess
import sys
import threading
import time


MODEL_FIRST_MODES = ("policy-only", "policy-shortlist", "policy-shortlist-extra")
SHORTLIST_SIZE = 4


class Engine:
    def __init__(self, path, options=()):
        self.process = subprocess.Popen(
            [path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        self.lines = queue.Queue()
        threading.Thread(target=self.read, daemon=True).start()
        try:
            self.send("uci")
            list(self.until("uciok", time.monotonic() + 30))
            for option in options:
                self.send("setoption name " + option)
            self.send("isready")
            list(self.until("readyok", time.monotonic() + 30))
        except BaseException:
            self.close()
            raise

    def read(self):
        try:
            for line in self.process.stdout:
                self.lines.put(line.strip())
        finally:
            self.lines.put(None)

    def send(self, command):
        print(command, file=self.process.stdin, flush=True)

    def until(self, prefix, deadline):
        while True:
            try:
                line = self.lines.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                raise RuntimeError(f"{self.process.args[0]} timed out waiting for {prefix}") from None
            if line is None:
                raise RuntimeError(f"{self.process.args[0]} exited waiting for {prefix}")
            yield line
            if line == prefix or line.startswith(prefix + " "):
                return

    def search(self, stage_end, watchdog, moves=(), exclude=None, depth=None):
        ms = int((stage_end - time.monotonic()) * 1000)
        if ms < 1:
            return None, False
        command = f"go movetime {ms}"
        if depth is not None:
            command += f" depth {depth}"
        if moves:
            command += " searchmoves " + " ".join(moves)
        self.send(command)
        completed = False
        visited = []
        for line in self.until("bestmove", watchdog):
            completed |= line.startswith("info depth ")
            if line.startswith("info string rootvisited"):
                visited = line.split()[3:]
        move = line.split()[1]
        if exclude is not None and move == exclude:
            move = next((candidate for candidate in visited if candidate != exclude), None)
        return move, completed

    def close(self):
        if self.process.poll() is None:
            try:
                self.send("quit")
                self.process.wait(timeout=1)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                if self.process.poll() is None:
                    self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


def policy_ranking(mcts, legal, watchdog):
    mcts.send("rootpolicy")
    ranked = list(mcts.until("rootpolicy", watchdog))[-1].split()[1:]
    if len(ranked) != len(legal) or set(ranked) != set(legal):
        raise RuntimeError(f"Policy and Rustduck legal moves differ: {ranked!r}, {legal!r}")
    return ranked


def model_first(mode, ab, mcts, legal, start, end, watchdog):
    ranked = policy_ranking(mcts, legal, watchdog)
    policy_move = ranked[0]
    if mode == "policy-only":
        return policy_move, None

    shortlist = ranked[:SHORTLIST_SIZE]
    extra = None
    if mode == "policy-shortlist-extra" and len(ranked) > len(shortlist):
        probe_end = start + (end - start) * 0.25
        move, completed = ab.search(probe_end, watchdog, depth=4)
        if completed and move not in legal:
            raise RuntimeError(f"Illegal full-width proposal {move!r}")
        if completed and move not in shortlist:
            shortlist.append(move)
            extra = move

    move, completed = ab.search(end, watchdog, shortlist, depth=8)
    if move is not None and move not in shortlist:
        raise RuntimeError(f"Verifier searched outside the shortlist: {move!r}")
    return (move if completed else policy_move), extra


def choose(mode, ab, mcts, ms):
    start = time.monotonic()
    end = start + ms / 1000
    # The watchdog catches broken child deadlines. Every millisecond before
    # then, including IPC and move generation, counts against the move.
    watchdog = end + 0.015
    if mode in ("plain", "mcts-only"):
        engine = ab if mode == "plain" else mcts
        return engine.search(end, watchdog)[0], None

    ab.send("divide 1")
    legal = [line.split()[0] for line in ab.until("info string divide", watchdog)
             if not line.startswith("info ")]
    if len(legal) <= 1:
        return next(iter(legal), "0000"), None
    if mode in MODEL_FIRST_MODES:
        return model_first(mode, ab, mcts, legal, start, end, watchdog)

    first_end = start + ms * 0.60 / 1000
    nomination_end = start + ms * 0.75 / 1000
    incumbent_engine = mcts if mode == "mcts-verify" else ab
    incumbent, _ = incumbent_engine.search(first_end, watchdog)
    if incumbent is None:
        incumbent, _ = incumbent_engine.search(end, watchdog)
    if incumbent not in legal:
        raise RuntimeError(f"Missing or illegal incumbent {incumbent!r}")

    alternatives = [move for move in legal if move != incumbent]
    if mode in ("runner-up", "mcts-verify"):
        challenger, _ = ab.search(nomination_end, watchdog, alternatives)
    elif mode == "policy":
        ranked = policy_ranking(mcts, legal, watchdog)
        challenger = next(move for move in ranked if move != incumbent)
    else:
        challenger, _ = mcts.search(nomination_end, watchdog, exclude=incumbent)

    if challenger in (None, incumbent):
        # A very short MCTS search may not visit any eligible alternative.
        move, _ = incumbent_engine.search(end, watchdog)
        if move is not None and move not in legal:
            raise RuntimeError(f"Illegal continuation {move!r}")
        return move or incumbent, challenger
    if challenger not in alternatives:
        raise RuntimeError(f"Illegal challenger {challenger!r}")

    move, completed = ab.search(end, watchdog, [incumbent, challenger])
    if move is not None and move not in (incumbent, challenger):
        raise RuntimeError(f"Verifier searched outside the shortlist: {move!r}")
    return (move if completed else incumbent), challenger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rustduck", required=True)
    parser.add_argument("--mcts")
    parser.add_argument("--mode", required=True, choices=MODEL_FIRST_MODES + (
        "plain", "runner-up", "policy", "mcts", "mcts-only", "mcts-verify",
    ))
    args = parser.parse_args()
    needs_mcts = args.mode not in ("plain", "runner-up")
    if needs_mcts and not args.mcts:
        parser.error("--mcts is required for this mode")
    with ExitStack() as stack:
        ab = Engine(args.rustduck, ("Threads value 1", "Hash value 256", "OwnBook value false"))
        stack.callback(ab.close)
        ab.send("position startpos")
        ab.send("go depth 1")
        list(ab.until("bestmove", time.monotonic() + 30))
        ab.send("ucinewgame")
        mcts = Engine(args.mcts) if needs_mcts else None
        if mcts:
            stack.callback(mcts.close)
        for line in sys.stdin:
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0] == "quit":
                break
            if tokens[0] == "uci":
                print(f"id name Rustduck root experiment {args.mode}\nuciok", flush=True)
            elif tokens[0] == "isready":
                for engine in (ab, mcts):
                    if engine:
                        # Rustduck clears its hash synchronously on ucinewgame.
                        # Wait for that work before the caller starts its clock.
                        engine.send("isready")
                        list(engine.until("readyok", time.monotonic() + 30))
                print("readyok", flush=True)
            elif tokens[0] in ("position", "ucinewgame"):
                ab.send(line.strip())
                if mcts:
                    mcts.send(line.strip())
            elif tokens[0] == "go":
                if len(tokens) != 3 or tokens[1] != "movetime" or int(tokens[2]) < 20:
                    raise ValueError("Use go movetime with at least 20 milliseconds")
                start = time.monotonic()
                move, challenger = choose(args.mode, ab, mcts, int(tokens[2]))
                elapsed = (time.monotonic() - start) * 1000
                print(f"info string challenger {challenger or 'none'} elapsed_ms {elapsed:.3f}")
                print(f"bestmove {move or '0000'}", flush=True)


if __name__ == "__main__":
    main()
