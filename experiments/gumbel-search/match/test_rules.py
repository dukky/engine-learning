"""The end of a game in match.py and tc_match.py: draws on the board only, crashes, time odds; option names.
Run: python3 match/test_rules.py"""
import contextlib
import io
import os
import sys
import tempfile
import unittest

import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match import drawn, play_game
from tc_match import Uci, play

# An engine that plays its first legal move after DELAY seconds. MODE: "ok"; "idle": it dies after its
# second answer, while the other side thinks; "search": it dies in place of its second answer. It logs each `go`.
FAKE = """
import os, sys, time
import chess
mode, delay, log = sys.argv[1], float(sys.argv[2]), open(sys.argv[3], "a")
n = 0
for l in sys.stdin:
    w = l.split()
    if w[0] == "uci":
        print("option name Move Overhead type spin default 10 min 0 max 100", flush=True)
        print("uciok", flush=True)
    elif w[0] == "isready":
        print("readyok", flush=True)
    elif w[0] == "position":
        i = w.index("moves") if "moves" in w else len(w)
        b = chess.Board(" ".join(w[2:i]))
        for m in w[i + 1:]:
            b.push_uci(m)
    elif w[0] == "go":
        n += 1
        print(l.strip(), file=log, flush=True)
        time.sleep(delay)
        if mode == "search" and n == 2:
            os._exit(3)
        print("bestmove", min(m.uci() for m in b.legal_moves), flush=True)
        if mode == "idle" and n == 2:
            os._exit(3)
    elif w[0] == "quit":
        break
"""


class Script:
    """An engine that plays the moves it was given."""
    def __init__(self, moves):
        self.moves = list(moves)

    def bestmove(self, start, moves, nodes):
        return self.moves.pop(0)


class Rules(unittest.TestCase):
    def test_an_available_repetition_is_not_a_draw(self):
        b = chess.Board("6k1/8/8/8/8/8/5Q2/6K1 w - - 0 1")
        for m in "f2f3 g8g7 f3f2 g7g8 f2f3 g8g7 f3f2".split():
            b.push_uci(m)
            self.assertFalse(drawn(b), m)
        self.assertTrue(b.can_claim_draw(), "Kg8 would be the third time: the old rule stopped here")
        b.push_uci("g7g8")
        self.assertTrue(drawn(b))

    def test_fifty_moves_on_the_board(self):
        b = chess.Board("6k1/8/8/8/8/8/5R2/6K1 w - - 99 80")
        self.assertTrue(b.can_claim_draw())
        self.assertFalse(drawn(b))
        b.push_uci("f2f3")
        self.assertTrue(drawn(b))

    def test_stalemate_and_bare_kings(self):
        self.assertTrue(drawn(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")))
        self.assertTrue(drawn(chess.Board("7k/8/6K1/8/8/8/8/8 b - - 0 1")))

    def test_a_side_may_leave_the_repetition_and_win(self):
        start = "6k1/5ppp/8/8/8/8/5Q2/1R4K1 b - - 0 1"
        black = "g8h8 h8g8 g8h8 h8g8".split()
        before = chess.Board(start)
        for m in "g8h8 f2f3 h8g8 f3f2 g8h8 f2f3 h8g8".split():
            before.push_uci(m)
        self.assertTrue(before.can_claim_draw(), "Qf2 would be the third time: the old rule stopped here")
        for last, want in (("f3f2", (0.5, "draw")), ("b1b8", (1.0, "checkmate"))):
            res, reason, _ = play_game(Script(["f2f3", "f3f2", "f2f3", last]), Script(black), 1, 1, ("fen " + start, []), 100)
            self.assertEqual((res, reason), want)


class Match(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        with open(self.dir.name + "/fake.py", "w") as f:
            f.write(FAKE)

    def cmd(self, mode="ok", delay=0.0, log="log"):
        return f"{sys.executable} {self.dir.name}/fake.py {mode} {delay} {self.dir.name}/{log}"

    def game(self, a, b, a_white, odds=1.0, plies=12):
        op = ("fen r1bq1rk1/pppp1pp1/7p/2bPp3/2Bn4/P2P1N2/1PP2PPP/R1BQK2R w KQ - 0 1", [])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            r = play((a, b, op, a_white, 10.0, 0.1, plies, 0.2, 0, 0, [], [], odds))
        return r, out.getvalue()

    def test_an_engine_that_crashes_loses(self):
        # "idle": it is gone when its next position is sent (the other side takes its time, so that it is)
        for mode in ("idle", "search"):
            for a_white in (True, False):
                r, out = self.game(self.cmd(mode), self.cmd(delay=0.3), a_white)
                self.assertEqual((r["reason"], r["res_a"]), ("crashed", 0.0), (mode, a_white))
                self.assertIn("CRASHED: A", out)
                self.assertIn("exit 3", out)
                r, out = self.game(self.cmd(delay=0.3), self.cmd(mode), a_white)
                self.assertEqual((r["reason"], r["res_a"]), ("crashed", 1.0), (mode, a_white))
                self.assertIn("CRASHED: B", out)

    def test_the_odds_are_a_s(self):
        for a_white in (True, False):
            r, _ = self.game(self.cmd(log="a"), self.cmd(log="b"), a_white, odds=2.0, plies=2)
            self.assertEqual(r["reason"], "ply cap")
            for log in "ab":
                go = open(f"{self.dir.name}/{log}").read().split()
                t = {k: int(go[go.index(k) + 1]) for k in ("wtime", "btime", "winc", "binc")}
                a, b = "wb" if a_white else "bw"
                self.assertGreater(t[a + "time"], 18000)
                self.assertLess(t[b + "time"], 10200)
                self.assertEqual((t[a + "inc"], t[b + "inc"]), (200, 100))
                os.remove(f"{self.dir.name}/{log}")

    def test_an_unknown_option_stops_the_match(self):
        Uci(self.cmd(), ["move overhead=30"]).close()  # (names have no case in UCI)
        with self.assertRaisesRegex(RuntimeError, "no option 'MoveOverhead'"):
            Uci(self.cmd(), ["MoveOverhead=30"])


if __name__ == "__main__":
    unittest.main()
