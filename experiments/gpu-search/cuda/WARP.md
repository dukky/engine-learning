# A warp a game: how it is judged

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
