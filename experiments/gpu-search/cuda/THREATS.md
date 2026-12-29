# Relation inputs on the card

**Since the afternoon of 29 December the kernel comes from the net's description: [`NETCARD.md`](NETCARD.md).** It is this one, made general (`net_card.h`); `net_rel.h` as described below is on branch `gpu-threat-1229`, 192ffe3.

29 December 2026. **The engine's net with relations (main 2bfc4f3d: 1,024 columns, 512 of them with 75,040 rows for attacks and defences) plays on the card exactly as in the engine.** Kernel: `cuda/net_rel.h`, built with `-DNW_REL=1 -DRN_H=1024`; checks and speeds: `cuda/threat.sh`.
The test of 28 December and the estimate before it stand below, as they were written.

**Speed**, GTX 1080 Ti at 150 W, 25,000 nodes a move, M nodes/s. A tune: 6,144 games, two rounds in turn, seconds 30 to 60.

| program | split net : moves : walkers | a tune | one player a game (7,168 games, games under way, one run each) |
|---|---|---|---|
| net of release 1.1 | 13:5:10 | 14.04, 14.03 | 15.16 |
| **net with relations** | 15:4.5:8.5 | **12.40, 12.40** (88%) | 13.27 (88%) |
| the same, other splits | 14:5 / 15:5 / 16:4 | 12.33 / 11.92, 11.92 / 11.86 | |
| test step of 28 December, 1,536 columns and relations on 512 | 17:4:7 | 8.96, 8.96 | |

A tune of 24,000 games takes about 1 h 45 min, worked out: 127 plies a game (512 games at 5,000 nodes), 76 billion nodes, 1 h 43 min at 12.4 M nodes/s and some minutes for the last games. With the net of 1.1 it would be 1 h 31 min plus the same.

**Exact:**

- 11,728 scores: 5,727 positions by the engine's plain reference (`scripts/netref.py points`), 6,001 from walks through games by the engine (`net_points`). The same positions three times over on the CPU stand-in with three ways of finding relations.
- 2,000 searches at 5,000 nodes, 2,000 at 25,000 and 1,000 with 8 sets of constants, made by main itself with the card's small tables: move, score, depth, nodes. On the card.
- 512 whole games of a tune at 5,000 nodes from the card, 65,177 searches, repeated by the engine. Whole games at 25,000 nodes were not replayed.
- **Main's search rules are those the card has.** Since release 1.1's port (ddd1b1a1) `search.rs` changed in one rule: tablebase scores in the hash table no longer count above a fifty-move clock of 50. The card has no tablebases. In theory a mate score lowered by a margin into the range of tablebase scores could
  meet that rule too; in these searches and games it did not.

**What made it faster than the test step** (tune, seconds 15 to 30, where all are faster than later on; single runs; the same program repeated differs by up to 1.5%, the first of a turn is the fastest because the card is cool):

| step | M nodes/s |
|---|---|
| whole kernel for 1,024 columns; relations found from the changed squares outwards, eight directions and eight knight's jumps, a thread each, instead of two attack sets a piece | 11.26 (17:4) |
| many loads at once: four rows of pieces, eight of relations a wait | nothing (11.17): the net's processors are short of instructions, not waiting |
| the threads work out one row number each instead of all 32 working out all; two boards of a byte a square in shared memory; one copy of the finding code | 12.15 to 12.37 (16:4) |
| rows of nothing fill up the last group, so nothing is masked; the list holds the byte where a row starts (one player, 16:4) | 12.68 and 12.55 against 12.23 |
| 4.5 processors for the moves: the upper half of one processor's warps have another part (`--parts 15:4.5`) | 12.50 against 12.19 and 12.28 at 15:4; one player 13.25 against 12.56 |

**Did not pay:** accumulators kept by king block (`NW_FAR` 2, 4, 8: -1 to -2%, though 6.5% of the sides start from nothing, with 22 rows of pieces and 26 of relations); the earlier position's sums asked for earlier; four inputs of the first layer a wait; other limits for looking piece by piece (8, 17); six relations a wait.
All within 1.5%. Half a processor for the net and half for the walkers: -3 to -4%. Two of the three big pieces of code on one processor cost more than the finer split brings; moves and walkers get on.

**Rows, counted** (100 searches of 25,000 nodes): an accumulator that starts from a kept one needs 3.3 rows of pieces and 9.5 of relations a side; in 77% of the evaluations both sides start from the same position.

**Where the net's time goes now** (profile build, thousand cycles of a warp a node): changed relations found 4.5, their rows added 4.7, their rows named 1.4, piece rows added 3.4 and named 0.8, products 3.0, nearest kept position 2.5, list of inputs 2.0, first layer 1.9, last layers 1.5, the rest 1.5.

**Too many games:** 7,168 games of a tune need more memory than the card has. Windows then moves some to the host's memory without a word, and the speed falls to a seventh, which looks like a program that hangs. (That this was the reason is concluded from the sizes: 10.4 GB wanted, 10.1 free; the run was not looked into further.) `RG_KEEP_FREE_MB=0` refuses that; `threat.sh` sets it.

**Which choices in the kernel follow from the shape of the net, and which are taste:**

- *From the shape:* rounds of 256 pairs (columns / 512), relations in the first round only (their columns are the first and the third quarter), numbers of rows, 16 outputs of the first layer and the last one straight to the result, 8 output buckets, king map from `--net`. Sums in whole units, as relation rows are not divided by 4.
  At most 512 inputs a side, so both sides fit into the list and the emergency exit of the 1,536-column kernel is gone.
- *Taste, changeable without changing a result:* accumulators with the bias and 0x8000 in them (they are then unsigned, and all additions are plain ones on whole words; needs the engine's proof that 16 bits are enough); rows stored with 128 added; rows a wait (2 and 4); 8 plies kept; from 12 changed squares on piece by piece.
- *Between the two:* that 512 relation columns fill one round exactly makes a relation row look like a piece row of one round. 256 columns would leave half of every load unused.

# The test of 28 December, and the estimate before it

The scripts named here (`relcost*.sh`), the raw lines and the test step itself are on branch `net-description-1228`.

28 December 2026. **The test has been made; its results come first. Everything below "The estimate before the test" was written before it and was too hopeful.** Relations: a row for each pair of pieces where one attacks or defends the other (75,040 rows, engine `docs/net-inputs-1226.md`, branch net-inputs-1226), added to 256 or 512 of 1,536 columns.

## Measured, 28 December, 10:56 to 11:09 UTC

A tune, 25,000 nodes a move, 6,144 games, GTX 1080 Ti at 150 W; two rounds in turn, seconds 30 to 60 of each run (`cuda/relcost.sh`, raw lines in `results/card-2026-12-28/relcost.txt`).

| program | processors net : moves : walkers | M nodes/s, both rounds | against today | time a node |
|---|---|---|---|---|
| today's | 13:5:10 | 14.00, 14.00 | | |
| finds the changed relations and their row numbers | 17:4:7 | 10.64, 10.64 | -24% | +32% |
| and adds 256 columns | 18:4:6 | 9.36, 9.36 | -33% | +50% |
| and adds 512 columns | 17:4:7 | 8.96, 8.96 | -36% | +56% |

- **The rounds agree to 0.03%, but that is not the error.** All games begin together, so a window always sees the same part of the searches. In seconds 20 to 40 the same programs and splits did 10.73, 9.55 and 9.62: up to 7% more, and there 512 columns were not slower than 256. Which width is faster is therefore not settled; they are within some 5% of each other.
- **The work is done, and rightly.** With the mask off, all programs give today's 2,009 scores and 1,000 searches. With the rows let through, 2,009 of 2,009 scores are those of the plain reference for the net with these rows, and searches change: 10 to 15 of 1,000 stay the same, the same number and the same nodes in all as on the CPU stand-in.
- **The replaced guess:** finding costs about 2,100 clock cycles of a processor an evaluation, two thirds of a whole evaluation today, not 10 to 40% of one. Adding the rows costs about 1,100 (256 columns) and 1,500 (512), near the upper end of what was guessed.
- Not taken apart: the compiler moved 326 to 330 bytes a thread to memory instead of 142, in the one kernel that all parts share, so some of the 24% may be the other parts getting slower.

**A real kernel:** the step is one already, except that sums have to be kept in whole units. As it stands: 512 columns 8.5 to 9.6 M nodes/s, 256 columns 8.9 to 9.6. If finding could be made to cost half (a guess, nothing tried): about 10.1 and 10.6. If it cost nothing: 11.6 and 12.2, the most that work on it can bring.
By the rule below (more than 20%), cheaper ways of finding come before the choice of a width.

# The estimate before the test

## Answer

| GTX 1080 Ti, 150 W, M nodes/s | today, measured | 512 columns, guessed | 256 columns, guessed |
|---|---|---|---|
| a tune, 25,000 nodes a move | 13.9 | 10.7 (9.7 to 12.2) | 11.4 (10.3 to 12.5) |
| one player, 25,000 nodes | 14.9 | 11.5 (10.4 to 13.1) | 12.2 (11.0 to 13.4) |

So about 23% (12 to 30%) less with 512 columns and 18% (10 to 26%) less with 256. The gap between the widths is small because finding the rows costs the same for both.

## What an evaluation needs more

| | today | 512 columns | 256 columns | from |
|---|---|---|---|---|
| rows, both sides together | 7.8 of 1,536 bytes | + about 23 (18 to 28) of 512 | + the same of 256 | today: `port/netcount.cpp`; new: engine counts below, plus about 3 for changes of king block |
| bytes of rows | 11.9 KB | + 11.8 KB | + 5.9 KB | the line above |
| finding them | none | 700 to 1,200 instructions a warp | the same | a guess, below |
| table on the card, a net | 75.5 MB | + 38.4 MB | + 19.2 MB | rows x columns |
| kept a game | 49 KB of accumulators | nothing | nothing | below |

**Rows, counted** (not timed) in the engine eb1f54ab with the real net rel512c, the first 400,000 sums of a search of each position. Rows a side: 11.4 and 13.0 in two middlegames, 11.0 from the starting position, 5.1 in a rook ending. An evaluation needs both sides, and each side has row numbers of its own,
so 10 to 26 an evaluation. **`WARP.md` says "about 12 changed rows an evaluation"; that is a side, not an evaluation, so its guess was half of what is needed.** The engine starts from other earlier positions than the card does, so the card's own count may differ by some rows.
In one search the same rows come again and again: 90% of the loads fall on 860 to 2,012 rows, 0.4 to 1.0 MB with 512 columns, against 2.75 MB of level 2 cache. Thousands of different games share less; how much is not known.

**Where.** On the processors that run the net, in `evaluate_warp`, after the nearest kept position is chosen and before the sums are written. It has both positions there; the move side has code for attack sets (`w_reach`). As steps:

1. A thread a piece: its attack set in the kept position and in the new one, cut to pieces that are no kings. A pair whose attacker or victim changed counts as gone and come.
2. Counts by thread, a running sum, and both sides' row numbers into the list in shared memory (`share`, 1,024 words, free until the first small layer; the most seen in extreme positions is 88 a side, twice that if all change).
3. Each row is one 16-byte load a thread at 512 columns, so four rows can be asked for a wait; at 256 columns 8 bytes a thread, half of every load instruction unused.

**Why nothing more is kept.** The sums can go into the accumulators already kept, because these are looked up by king block and mirroring, and relations depend on mirroring only. The price: a new king block rebuilds the relations too, about 40 rows a side, in about 8% of evaluations (1.6 of today's 7.8 rows are such rebuilds).
Apart they would take 16 KB a game more at 512 columns. Two things have to change: relation values are single units and piece rows are stored divided by 4, so the sums can no longer be kept in quarters; and the check that nothing carries from one half of a word into the other must include the relations' bound.

## How the speed was worked out

- **Measured:** 13 of 28 processors do nothing but the net. The net alone, replayed, did 19 M evaluations/s with row additions and 36 M without: rows were 47% of its time at about 7 rows (older kernel; the present one does less besides, so perhaps 50 to 55%).
- **Worked out:** 0.44 evaluations a node, 13.9 M nodes/s and about 1,635 MHz give some 3,500 clock cycles of a processor an evaluation today.
- **Rows:** by bytes, 512 columns add about as much as today's rows cost, so 35 to 55% of the net's time (less if many come from the caches); 256 columns 20 to 35%, more than half because half of each load is unused.
- **Finding, a guess:** two attack sets a thread, 150 to 200 instructions each with four lines of a queen; differences and row numbers 200 to 400, as the slowest thread decides; running sums and hand-over 100 to 200. Population counts run at a quarter of the speed of additions (NVIDIA, CUDA C Programming Guide 9.0,
  "Throughput of Native Arithmetic Instructions", compute capability 6.1: additions and logic 128 results a clock and processor, shifts 64, population count and leading zeros 32; a 32-bit multiplication takes several instructions). Taken together 10 to 40% of the net's time.
- **All:** the net's part grows by 30 to 95% (512) or 25 to 75% (256), and it is 46% of the card, with the split of processors chosen again.
- **By energy instead,** as the card is held back by its 150 W: with the measured 0.14 nJ a byte and 0.4 nJ an instruction of a warp, 512 columns add about 1.0 µJ to the 10.8 µJ of a node, so only about 9%. That is why the range reaches up to 12%. It leaves out waiting.

NVIDIA's Pascal Tuning Guide gives 32 bytes as the unit of a memory access and says that loads are kept in level 1 only through the read-only path (`__ldg`) unless asked otherwise. A 512-column row is 16 units, a 256-column row 8, so neither wastes memory traffic.

**Not in the estimate:** more registers than 128 (then fewer than 16 warps fit a processor; at 96 registers with spills an earlier program lost two thirds), a net whose evaluations lead to other trees, and 1,024 columns in all. Width alone was measured once in an older program: 1,024 did 10.0 where 1,536 did 8.2 M nodes/s.

## The one test to make first (12 to 15 minutes on the card)

**The biggest guess is what finding the rows costs.** So build the step into today's program with the shipped net and let it change nothing: work out the changed relations as above, load their rows from a table of the real size filled with random bytes, and add them after an AND with a mask that is read at run time and
is zero. The search, its scores and its nodes stay exactly today's, so the reference searches still check the program and nodes a second is directly the answer. Random bytes and a mask from run time, so that neither the card nor the compiler can leave anything out.

Four programs, the same but for the step: without it; finding only; with 256 columns; with 512. For each the 1,000 reference searches (g5k) and a run of 40 s of the tune's job (25,000 nodes, 6,144 games, `--parts auto`), two rounds in turn: 8 runs, about 6 minutes, and as much for loading, checks and finding the split. 150 W.

- Finding costs less than 8% of the whole: relations are cheap on the card, choose the width by strength.
- 8 to 20%: as estimated.
- More than 20%: look at cheaper ways first (attack sets kept with the positions, or the finding done by the move side, which has them).

To write for it: about 120 lines in `net_warp.h`. Its row numbers can be checked before on a CPU: `port/netpoints.cpp` runs the kernel there, and the engine's `scripts/netref.py points` gives the rows.
