# t80-bootstrap: a policy + value net trained for search, from Lc0 test80 games

Started 21 Dec 2026 (side bet for the owner; branch `mcts-bootstrap-t80`).

## Why

The Gumbel search (`../gumbel-search`) was parked on 17 Dec: its policy was trained
on single alpha-beta best moves (17% top-1 held out, 6-8% in the middlegame), its
value is Rustduck's alpha-beta NNUE, and our own 800-sim self-play gave draw-heavy,
low-quality targets. Lc0 test80 training games carry exactly the targets a search
net needs: the root visit distribution of a strong MCTS (policy), and game result
plus root Q/D (value). So: bootstrap from those, not from alpha-beta labels.

## Kill criterion (fixed before any result; from `../gumbel-search/ROADMAP.md`)

After one data/net round, all three must hold, else park and publish the negative:
1. beats v0 (~1820) by >= 55% in a 200-game 10+0.1 match;
2. Elo rises with sims: >= +100 from 800 to 16k nodes (>= 100 games);
3. middlegame (plies 20-80) policy top-1 >= 30% on held-out positions.

Pre-match gates (no match unless both pass, held-out T80 games from a different day):
- policy: top-1 agreement with the T80 most-visited move, overall and by phase,
  and mean rank; reference = the old `p579k-e6` policy on the same positions.
- value: log loss and AUC vs game result on held-out positions, against the
  NNUE value (`tanh`/sigmoid of cp, best scale) on the same positions.

## Data and licence

- Raw Lc0 test80 training tars (`storage.lczero.org/files/training_data/test80/`),
  July 2024 hours (never March 2024, the Rustduck held-out month). Open Database
  License 1.0, contents under the Database Contents License 1.0; notice in
  `CREDITS.md` here, as in stockfish-challenge.
- Our own reader (`v6format.py`, `convert`), written from the public field-layout
  description and verified on data (`check_format.py`: legal-move sets and
  promotion pieces). No Lc0 code read or ported; no network definition copied.
- Our own record format `T80P` (see `src/main.rs`): nibble board in the
  side-to-move frame, castling, rule50, result W/D/L, root Q/D, plies left,
  up to 64 legal moves with visit probabilities (our move code).

## Net (our design)

Shared trunk on 768 piece-square inputs (side-to-move relative, plus 4 castling
bits): 768 -> H1 (ReLU) -> H2 (ReLU); policy head = one logit per (from, to) pair
(64x64, queen promotion) plus 3x22 under-promotion outputs, computed only for
legal moves at inference; value head H2 -> 32 -> 3 (W/D/L). Loss: soft cross-
entropy to the visit distribution (legal-masked) + W/D/L cross-entropy to a
mix of game result and root Q/D. Sizes chosen by measured sims/s in Rust.

## Steps

1. Reader + converter, verified (done when every legal set matches or the
   record is dropped and counted).
2. Convert ~10M positions (train) + held-out hour (val).
3. Train on the laptop GPU (MPS; owner OK 21 Dec) or the desktop CPU.
4. Gates above; then Rust inference in gumbel-search, sims/s, sanity
   (random mover, mate-in-N), then node- and time-matched matches vs v0.
