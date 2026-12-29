# The card's net code from the net's description

29 December 2026. **A net that is described in the engine's `net/desc/NAME.net` needs no card code written for it any more.** One command checks the description against the file and writes the shape down for the kernel, another builds the program.
The two nets that had kernels written by hand run as fast as before on our card (99.0 to 100.7%), with the same scores and searches; three shapes nobody had written code for were exact at the first try.

## From a new net to a running program: four commands

    cuda/netcard.sh make  NAME ENGINE/net/desc/NAME.net NET[,ROWS]    # 1 s: does the file fit the description? shape and king map into gen/NAME
    cuda/netcard.sh exact NAME FENS                                   # 6 s for 1,200 positions: the kernel on a CPU against the engine's plain reference
    cuda/netcard.sh card  NAME                                        # about half a minute a program: bin/NAME-k (one player), bin/NAME-t (tunes)
    cuda/netcard.sh check NAME                                        # on the card: the same scores again

- The program is told the net with `--net "$(cat gen/NAME/net)"`. `netcard.sh speed` times a tune, `netcard.sh refs` repeats searches of the engine (`port/enginerefs.cpp`), which is the last check before the program is used.
- FENS: best are positions of games in order, so that accumulators are updated and not only built. Every position is evaluated in three games in turn; on the card each after the six before it.
- The search made from the shared rules (`../gpu-compiler`) takes the same folder: `DEFS="-DNW_GEN -I.../gen/NAME"`. Then neither the search nor the net is written by hand for the card.
- Another net of the same shape needs only `make` and `--net`, no new program. The program refuses a file of another shape.

## What a shape must keep to

| | takes | why not more |
|---|---|---|
| columns | 512, 1,024, 1,536 | rounds of 256 pairs, a thread 8 of them; the list in shared memory holds 768 inputs a side |
| relations | none, 256, or a multiple of 512, on whole pairs from the first on; weights within a byte | 256 are half a load a thread |
| piece rows | bytes with a shift, or words of 16 bits | |
| king map | up to 8 bands by faced material and queen, 256 blocks; files folded or not | the table in constant memory |
| first small layer | 2 to 32 wide, last neuron straight to the result or not | one thread a neuron |
| second | 1, 2, 4, 8, 16 or 32 wide | the same; the reference adds in halves |
| outputs | 1, 2, 4 or 8 sets | |
| linear output | with or without | |
| clamp, products, rounding, scale | clamp 0 to 255, products within 127; the rest as described | the card's own conversion to a byte |

**A sum must fit 16 bits.** The engine's sums wrap round, the kernel's do not; so the program works out, when it loads a net, how far any sum can go in a position a game can reach, and refuses the net if that is beyond 32,767.

Refused with the reason: another checksum, size, king map or linear output than described (`netref.py check`), and every shape outside the table. `cuda/nettry.sh` tries seven odd shapes with random weights and eight descriptions that must be refused.

**The description's format needed nothing new.** Choices that are the card's (rows a wait, plies kept, thresholds) stand in `card.tune` with their defaults; `--tune FILE` or `--set NAME=VALUE` change them for one net, never a result.

## One kernel with parts left out, not code printed by a script

`net_card.h` is the hand-written kernel of the net with relations, its numbers replaced by the constants of `net_shape.h`; what a shape does not have, the compiler leaves out. `netcard.py` (120 lines) writes only constants. Why:

- What differs between our nets is widths, counts and parts that are there or not. C++ templates and constants do that, and the kernel stays one text that can be read, changed and run on a CPU.
- Of the differences between the two hand-written kernels only one was needed: relations, there or not. Sums kept in quarters of a unit without the bias (release 1.1) or whole (relations) made no difference on our card, so all are whole now; so did rows numbered by one thread each and handed on.
- A new kind of input or layer still needs a new part here, as it needs a new function in `netref.py`.

## Speeds

M nodes/s, a tune of 6,144 games at 25,000 nodes a move, seconds 30 to 60. Raw lines: `results/card-2026-12-29/`.

**GTX 1080 Ti, 150 W.** Hand-written and described programs in turn, two rounds a turn, three turns:

| net | split | by hand | from the description | |
|---|---|---|---|---|
| release 1.1 | 13:5 | 14.30, 14.01 / 14.17, 14.02 / 14.32, 14.09 | 14.16, 14.06 / 14.17, 14.12 / 14.23, 14.11 | 99.0 to 100.7% |
| with relations | 15:4.5 | 12.42, 12.40 / 12.43, 12.41 / 12.45, 12.41 | 12.40, 12.40 / 12.42, 12.42 / 12.45, 12.43 | 99.9 to 100.2% |

The kernel changed a little between the turns; the last pair is the final one. With the search made from the rules as well, third turn: 13.70, 13.64 (96 to 97% of all by hand) and 12.16, 12.14 at 14:5 (98%).

**What other shapes do**, each at the best split tried:

| shape | net | split | M nodes/s |
|---|---|---|---|
| 1,536 columns, first layer 16 | release 1.1 | 13:5 | 14.2 |
| 1,536, first layer 32, linear output, map kb16m | release 1.0 | 14:5 | 13.1 |
| 1,024, relations 512, first layer 16 | main | 15:4.5 | 12.4 |
| 1,024, relations 256, first layer 32, linear output | 1/10-scale test net, rows rounded to bytes | 16:4 | 11.5 |
| 1,536, relations 512, first layer 32, linear output | the same | 17:4 | 9.5 |

- These are different nets, which prune differently and ask for different numbers of evaluations; a row is what that net does, not the price of one part of its shape.
- **256 columns of relations are not faster than 512 here,** but that net also has the wider first layer and the linear output, which main's has not. Which of them costs what has not been taken apart.
- Rows as words, as the trainer writes them: 10.7 at 17:4 against 10.9 as bytes (256 columns), 9.0 at 18:4 against 9.1 (1,536 with 512). For exactness take the net as it is; for use pack it.
- `card.tune`: 1, 2 or 4 rows a wait are the same; a first layer 32 wide wants one input a wait and not two (+2 to 3%), so the setting counts loads now.

**A second generation of cards: RTX 3060**, at 1,980 MHz and below its power limit, two rounds in turn (seconds 25 to 50, the last column's comparison 30 to 60). All programs exact there too: 11,728 and 11,454 scores, 5,000 searches a net, the seven odd shapes.

| | by hand | net from the description | search from the rules, net's kernel by hand |
|---|---|---|---|
| release 1.1, 16:4 (the search from the rules at 14:5) | 17.88, 17.93 | 17.33, 17.33 (97%) | 16.18, 16.17 against 17.57, 17.54 (92%) |
| with relations, 16:4 | 15.53, 15.43 | 15.55, 15.46 (100%) | 15.08, 15.09 against 15.22, 15.31 (99%) |

- **For release 1.1 the described kernel is 3% behind there, and why is not known.** The kernel for it by hand is still in `net_warp.h` (programs built without `NW_GEN`).
- The ratios are the card's own, then: the search from the rules loses 4% with 1.1 on our card and 8% there, but 2 to 3% and 1% with relations. The best split moves too, to more processors for the net. The other settings gained nothing on either card.
- The programs there had the kernel of midday; the final one differs in how many inputs a wait it asks for with a wide first layer, and in nothing for these two nets.

**A trap:** a few lines that did nothing (a second way of numbering rows, switched off) made the program for the net with relations 7% longer and 10% slower on both cards. Results were the same. After any change to `net_card.h`: `netcard.sh speed` beside the old program.

## Another engine's net

Nothing of this has been tried with one. In general terms, it would need:

1. **A description**, from that net's own published format: widths, king map, order of rows, clamps, shifts, scale. If it is of our kind (piece and square rows by king block, one accumulator a side, products of its halves, two small layers), these are the lines that `netref.py` reads.
2. **A way to our file order.** The rows' numbering, the order of the weights and the header are fixed here; a small converter is easier than another kernel. A net with rows in another order is refused, not guessed at.
3. **A new part, here and in `netref.py`,** for what we have not: other ways of squaring or multiplying, more than one king map at once, relations numbered or chosen otherwise, a second accumulator, weights packed or permuted for a processor.
4. **Its own scores for some thousand positions.** Without them the description is only a claim.
5. Its licence has to allow it, and it stays a benchmark: no such net or code goes into ours.
