"""The end of a game in match.py and tc_match.py: draws on the board only. Run: python3 match/test_rules.py"""
import os
import sys
import unittest

import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match import drawn, play_game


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


if __name__ == "__main__":
    unittest.main()
