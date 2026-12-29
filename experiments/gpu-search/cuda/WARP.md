# A warp a game: how it is judged

(29 December: the engine's net with relations, its kernel and its speeds are in `THREATS.md`. New for all programs: `--parts N:M` may end in .5, half of one processor's warps; RfpDeepStep and ProbcutMargin can be tuned; `hold.NAME=1` in `--tune` keeps a constant.)

Written 26 December, 09:40 UTC, before the program was first compiled for the card or timed there.

**What.** `-DRG_WARPGAME`: one kernel (`cuda/warp.h`, `port/rd_warp.h`) in which the 32 threads of a warp search one game, the net included. The open node stands
in shared memory. A warp keeps its game from launch to launch and takes the next one from a ring when a search ends. Against it: today's program, 32 games a warp, a
step kernel and a net kernel (`-DNF_CHEAP=5`).

**Exact first.** Same move, score, depth and nodes as the engine or as today's program with equal tables: the reference sets g5k, g2k (444 KB player), h5k (small), e1k,
e5k, e25k (the engine's own, full tables), k5k with its four sets of constants for the tuning build, and 512 whole games. A program that fails is not timed.

**Speed**, M nodes/s with searches under way counted, both programs in turn on the same card at 150 W, the net of 24 December (A), each with its best number of games and
evaluation cache:

| job | today's best | a win is |
|---|---|---|
| training games, small player, whole games, 5,000 nodes a move | 15.05 | 10% more |
| 444 KB player, 25,000 nodes, one player a game | 10.7 | 10% more |
| tuning program (two players, constants a game), 25,000 / 50,000 nodes | 9.93 / 9.61 | 10% more |
| any of these | | or the same speed (within 3%) with tables at least four times as large |
| few games: 512, 1,024, 2,112, 4,096, with full tables (2 MB a player) | 5.9 at 2,112; 6.4 with `--one` | 10% more at the same number of games |

Also reported: the time one move takes. Three rounds in turn for a figure that decides; the screens before it are single runs and are called so.

**Expected, before measuring.** 12 M nodes/s at 5,000 nodes (anything from 7 to 20): one game a warp took about 20,000 cycles a node in the step kernel of 23 December, when 31
threads idled; sharing the work and loading together should halve that, the net adds about 0.4 evaluations of some 20,000 to 50,000 cycles, and 8 to 16 warps fit a
processor. So probably no win for training games, about even at 25,000 and 50,000 nodes, and a clear win with few games, where today's program leaves the card half empty.

At least two rounds of profile and change are made before the verdict; every number of games and register limit tried is listed, not only the best.

## Corrections, 26 December, 13:00 UTC: do not quote these

- **"21% ahead"** (13.8 against 11.4 M nodes/s, 444 KB player, 25,000 nodes, one player a game). The older program was timed with 5,504 games, taken for its best. With 12,288 games and 256 KB of evaluation cache instead of 512 it
  does 12.68, so the lead is **9%** (13.85), below the 10% asked for above. One run each over whole moves; three rounds in turn are still to be made.
- **"30% ahead in a tune"** (14.0 against 10.7 at 25,000 nodes, 12.8 against 9.9 at 50,000). Both programs had 5,504 games, which is only the new one's best. An upper bound until the older program's best is found.
- **The 10.7 in the table above** as today's best at 25,000 nodes: the same fault. 12.7 is the figure to beat.

**Why it happened.** The older program had been searched for its best number of games in training games of the small player, not for this job. **Rule from here on:** each program at its own best number of games and cache, looked for in the same
job; a window at least as long as a move of every game (games x nodes / speed), because the start of a search is cheaper: 13.1 instead of 12.7 in a window of half a move.

## Tables of 2 MB a game: which job needs them?

The new engine's clearest lead is there: 11.6 against 7.1 M nodes/s with 2,112 games, 25,000 nodes (single runs). But no job of ours is known to need them:

- Up to 50,000 nodes a move the 444 KB player lost nothing measurable against full tables with 16 MB of hash: -3.1 (-10.7 to +4.4) at 25,000, -1.6 (-8.7 to +5.4) at 50,000, equal nodes.
- At equal time large tables then lose: the same engine does 13.85 with 444 KB and 11.6 with 2 MB, 16% fewer nodes. What a per cent of nodes is worth at 25,000 nodes has not been measured (2.2 Elo at 5,000).
- Smaller tables cost more the longer the search: 316 KB lost 10.3 (3.5 to 17.2) at 50,000 and an unclear 6.4 at 25,000. So 444 KB may cost something from about 100,000 nodes on. That is a guess; it takes a match at 100,000 or 200,000 nodes to know.

Candidates are therefore matches and tunes at 100,000 nodes a move or more, and games that must equal the engine with its real hash table. Until such a match shows a loss with 444 KB, the lead with full tables is worth nothing in practice.

## Release 1.1's search, and the only program we need, 27 December

**Port.** Both programs now equal rustduck v1.1 (engine commit ddd1b1a1) instead of ca0e1d1e. Changed: 13 tuned constants, one of which switches on margins by how full the board is (`MarginFullPct` -8); the root window's rule (`root_edge`: a decided
score, or 40 failures, opens the side at once); three constants of the node clock. All constants of the search stay values that a tune can move. The net is the same file. Tablebases and the real clock do not exist on the card.

**Exact** (move, score, depth, nodes; `cuda/v11.sh`, `cuda/v11stand.sh`, `cuda/v11run.sh`, `cuda/v11final.sh`): small player against rustduck branch `small-tables-v11`, 2,000 searches at 5,000 and 2,000 at 25,000 nodes; 444 KB player against 1.1 with
changeable tables (`gamemem/build_lab.sh`), the same numbers, 1,000 with 8 sets of constants and 300 on a node clock; all on the CPU stand-in with threads apart and on the card. Full tables, 1,000 and 300, on the stand-in only. Whole games repeated by the engine:
500 at 500 nodes from the stand-in, 512 at 5,000 nodes from the card, the latter again with the final program.

**Speed, GTX 1080 Ti, 150 W, M nodes/s, two rounds in turn (17:30 UTC).** Before: the programs of 26 December.

| job | before | now | |
|---|---|---|---|
| tune, 25,000 nodes, 6,144 games | 13.25, 13.15 | 13.94, 13.90 | +5.5% |
| (program 1, 8,256 games) | 10.62, 10.61 | | |
| one player, 25,000 nodes | 13.80, 13.74 (6,144 games) | 14.94, 14.85 (7,168) | +8.2% |
| small player, 5,000 nodes | 16.22, 16.17 (8,192, 13:5:10) | 17.46, 17.43 (10,240, 12:6:10, 256 KB of evaluations) | +7.8% |
| net match, two nets | not measured yet: `r10.sh` waits for the card | | |

What did it, each alone and exact:

| change | 25,000 nodes | 5,000 nodes |
|---|---|---|
| net: bias added to two neurons in one addition (the biases are checked when a net is loaded) and products counted four at a time (`NW_CLIP`) | +3.5% | not alone |
| a game's state copied 16 bytes at a time, not 4 (`W_QUADS`) | +1.5% | +0.9% |
| the futility bound worked out once a node, not at every move (`W_ONCE`) | +0.6% | +0.5% |
| launches of 25 instead of 15 million cycles (single runs) | +1% | +1% |
| split 12:6:10 instead of 13:5:10 | -4% | +5% |
| more games; 256 KB of evaluations for the small player (single runs) | +1% | +2.5% |

What did not: accumulators kept by king block too (10% fewer rows, 1.3% slower), 4 or 16 plies of accumulators instead of 8 (-0.7%, -4.5%), 19 warps a processor (-45%, spills), a ring of 8,192 instead of 65,536 places (nothing). The last but one and the 16 plies had been
tried the day before; look at README's table first. Even splits are not better as such: with the small player 14:4, 14:6, 10:6 and 12:4 are 13 to 24% worse than 12:6. Not tried: two evaluations a warp. Its threads would each hold twice the neurons, and 128 registers are the limit now.

**The small player's 3% at 5,000 nodes** (16.20 to 15.73, three rounds, one change at a time): the repairs for cards from Volta on 1.4%, the new constants 0.2%, the margins by fullness 1.4%, the rest of 1.1 nothing. Not registers (128 throughout) and not
values read at run time. The margin is now worked out once a node. What in the repairs costs 1.4% is not known; the longer ring is not it.

**Training data.** 12,000 games at 5,000 nodes (`cuda/datarun.sh`), twice; the second with the final program: 561 s, 1,133,297 usable positions, 7.27 M an hour over the whole run, whose last 5 minutes have games missing; 9.4 M an hour worked out for a full card from 17.45 M nodes/s. The
engine repeated 500 games of each run, every opening, move, score and result (`port/dgreplay.cpp`), and all records were equal on a second board (`port/dgverify.cpp`).

**Nets of other shapes** (`-DNW_ANY=1`, program `wa`): first small layer up to 32 wide, a linear output, rows of 8, 10 or 16 bits; a king and material layout by name or from a text file (`--net NET:@FILE`, `port/layoutfile.cpp` writes the known ones). Six nets and layouts, 48 whole games each,
are the same on the stand-in, on the card and in program 1's general code (`cuda/shapes.sh`). Still fixed when compiling: 1,536 neurons, 8 output buckets, 32 in the second small layer.

**What the coming inputs would need** (rustduck docs/net-inputs-1226.md; reasoning, nothing measured):
- `wide`, 32 values a row into the first small layer: fits well. A position has at most 32 pieces, so a thread a piece finds its attack set, one exchange by OR gives both sides' maps, and each thread then fetches its own piece's rows and adds them to the sums it
  already holds. Nothing has to be kept from ply to ply. About one more wait, and an attack pass whose code (`w_reach`, `w_threats`) the move side has already. It needs the 32-wide form, so `evaluate_any`, whose own speed has not been measured.
- `rel512`, a row for each pair of pieces that attack or defend: about 12 changed rows an evaluation against 9 to 10 now, each a third as wide, 38 MB of weights, and both positions' attack sets to find the changes. The accumulators can stay as they are. That is a new step of
  its own on the net's processors and could cost as much as today's rows; a guess.

### Ending won games early

`--end WIN:PLIES:DRAW:PLIES:FROM` (values at run time; 1200:8:20:16:80 is the rule in force). `port/endstudy.cpp` plays finished matches again under other rules. The games as they were played, to the end by the rule in force, are the truth.

| matches | rule | nodes left | results changed | Elo played on | shift by the rule (95%) |
|---|---|---|---|---|---|
| 25,000 nodes, node limits, 6,000 games | 600:8:20:16:80 | 83.5% | 8 | +44.4 | +0.35 (+-0.33) |
| | 500:8:20:16:80 | 80.2% | 13 | | 0.00 (+-0.46) |
| | 400:8:20:16:80 | 76.1% | 34 | | -0.29 (+-0.70) |
| the same clock for both, 46,000 games | 600:8:20:16:80 | 92.2% | 185 | -4.1 | -0.02 (+-0.20) |
| 5,000 nodes, a clock against node limits, 4,000 games | 600:8:20:16:80 | 83.0% | 138 | -28.3 | **+11.5 (+-2.1)** |
| 25,000 nodes, the same pairing, 3,000 games | 600:8:20:16:80 | 87.9% | 14 | -15.1 | +1.4 (+-0.9) |
| 5,000 nodes, finish the depth against a hard limit, 4,000 games | 600:8:20:16:80 | 78.9% | 51 | +58.0 | -2.6 (+-1.2) |

- **Use 600 for tunes and matches from 25,000 nodes a move, when both players are limited in the same way:** 20% more games an hour with node limits, 8% more on a node clock, where late moves are cheap. Any shift is below 1 Elo.
- **Not at 5,000 nodes and not when only one player has a clock.** A player who runs short of nodes gives won games away later, and an early end hides that.
- An earlier end for draws (12 plies from ply 60) saves 2 to 5% more, but took 1.4 (+-0.6) Elo off a difference of 28 in one match. Left as it is.
- Games an hour are worked out from nodes a game and nodes a second; no match was played twice with a clock beside it.
- **Training data keep their own rule.** Another end changes which positions are kept (fewer won endings) and some results. Whether that hurts a net is a separate question, for a net trained both ways.

**Is program 1 still needed?** For work, no: program 2 is ahead or alone in every job above, with today's player sizes on this card. As a check it is worth keeping: it is the second opinion on every change. `RG_DUEL`, `RG_HOST`, `RG_FAR`, `lazy` and `qcap` live only there.

## On an RTX 5090, 26 December

Three short runs on rented cards, 500 W limit, 444 KB player, 25,000 nodes a move; run by the coordinating session. Today's program was timed in the first run, the engine
with parts in the third: other machines of the same type and other windows (9 s in the tune and 15 s with one player, against 11 s), so not in turn. Each figure is one window; both rounds are given.

| job | with parts, M nodes/s | today's | | thousand nodes a joule, parts / today's |
|---|---|---|---|---|
| tune (two sets of constants) | 123.0, 122.4 (25,664 games) | 69.3, 69.2 (18,368 games) | +77% | 245 / 209 |
| one player | 121.6, 121.5 (40,000 games) | 106.7, one round (40,704 games) | +14% | 243 / 275 |

- Both with an evaluation cache of 256 KB. With 128 KB and 28,608 games a tune did 116.9.
- The engine with parts runs into the 500 W (2,460 to 2,720 MHz); today's used 330 to 390 W at 2,850 MHz. With one player it is faster but does 12% fewer nodes a joule.
- Exact there: 1,000 and 2,000 searches, 2,000 with the tune's program, 512 whole games. The small player has not run there.
- The split it found by itself: 86 processors for the net, 22 for the moves, 62 walkers in a tune; 72 : 21 : 77 with one player.

**Why it crashed there at first.** Groups of threads wait for games in a ring, each at the place of the number it has drawn. The ring had 2 x games + 8,192 places. A
5090 has 2,720 warps and up to 16 groups a warp, so more groups than places: two stood at one place and took the same game. A GTX 1080 Ti has too few groups for that. Shown by
a control: with the old ring half the warps were exact and all of them crashed. Now 65,536 places (`W_PLACES`), and the program refuses to start if they do not suffice.

**The same fault on a GTX 1080 Ti** (28 December): a build with `-DW_PLACES=64` and 500 games has fewer places than the 2,560 groups of its walkers. Forced to start, the hand-written program and the one made from the
shared rules both stop with an illegal memory access; without the force both refuse to start; with today's ring both are exact with 500 games. In the first run on a 5090 (26 December, 14:56 UTC, before any repair) the programs gave no answer within 25 s instead of
crashing. That they lost games by the same fault is likely, not shown. **A program that hangs now says where:** `RG_STUCK=SECONDS` ends it and tells whether a launch does not come back or launches go on without news, and where the games stand;
a build with `-DRG_WHERE` also tells the step each group of threads is in.

**Two more repairs that cards from Volta on need,** though this crash had another cause (NVIDIA's PTX manual, `ld` and `bar.warp.sync`):
- A processor's own cache does not hear of the others' stores during a launch, so a group clears it (`__threadfence`) after taking a game, not only before giving one away.
- Threads of a warp may run apart, so a step reads the shared state, waits (`w_apart`), and only then changes it. The CPU stand-in tests this with `-DW_APART`: one
  state a game and threads in random order. The old code crashed in it; the new one is exact in 1,000 of 1,000 searches.

**On the GTX 1080 Ti the repairs cost nothing that can be seen** (26 December, 22:05 UTC; one player, 25,000 nodes, 6,144 games, 149 to 150 W, three rounds in turn): before
13.91, 13.77, 13.70 M nodes/s, after 13.83, 13.74, 13.69, which is 0.3% less. The repaired program always ran second while the speed was falling, so even that may be drift.
Exact in 1,000 and 2,000 searches.

**In the same turn, with programs built before the repairs:**
- Matches between two different nets: 600 of 600 games the same as today's program plays. Two matches of 2,000 pairs in a row, 2,500 nodes, 6,144 games at once: 244 s against
  330 s, the same results. One run each; today's program was not tried at its own best number of games for this job.
- The split found by itself (`--parts auto`), one run each: 13.43 against 13.62 with 13:5 at 25,000 nodes; 15.95 against 15.89 with the small player at 5,000, where it had lost 7%.

The packs' script is `cuda/pack-parts2/run.sh`.

## Where it stands, 26 December, 13:05 UTC, and what is next

| job, GTX 1080 Ti at 150 W, M nodes/s, three rounds in turn, whole moves | new engine | older program at its best | |
|---|---|---|---|
| a tune's games, 25,000 nodes, two players of 444 KB | 13.73, 13.83, 13.77 (6,144 games) | 10.99, 11.02, 11.00 (8,256 games) | **+25%** |
| the same, 50,000 nodes | 12.70, 12.69, 12.69 | 10.26, 10.26, 10.26 | **+24%** |
| one player a game, 25,000 nodes, 444 KB | 13.85, 13.74, 13.75 (6,144) | 12.68, 12.83, 12.83 (12,288) | +8% |
| training games, 5,000 nodes, small player | 16.4 to 16.5 (8,192), not in turn with the other | 16.09 to 16.10 (27,520) | about level |

(Updated 14:55 UTC. In the pack's rehearsal the split found by itself gave +23% at 25,000 nodes. It is one processor off the best with the small player, which costs 7% there on 28 processors.)

Exact in the build of the pack (a6fc5db): 4,300 reference searches and the 256 whole games of a tune, 29,957 moves.

Ideas not yet tried, by expected gain (guesses):

1. Two evaluations a warp on the net's processors, 16 threads each: the common parts (nearest accumulator, lists, sums, last layers) are about a third of the net's time, and the net has 13 of 28 processors. 5 to 10%.
2. Net and walkers as kernels of their own side by side, each with the registers it needs: the net alone needs 98 and not 128, so 20 warps instead of 16. 0 to 10%, but the card then decides where they run.
3. Generation and scoring of quiets as separate rings: only half of the move side's threads work in generation, a quarter in scoring. 3 to 5%.
4. The small player at 5,000 nodes has never been looked at by itself (split, launch length, games). 0 to 5%.
5. Killing the hand-over's fence by letting several games of a warp share one. 1 to 3%.
