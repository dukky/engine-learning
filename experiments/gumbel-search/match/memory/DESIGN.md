# `Hash` for the two fast trees: design, 2 January 2027 (written before the code)

**Now.** No limit but 8 million simulations a search (4 million with one thread); any `Hash` but the default goes to the older trees. A node takes some 255 to 290 bytes in use, yet
120+1 with 4 threads reached 10.9 GB. Waste, not tree: a second tree to copy the kept part to, whose memory stays; in the one-thread tree buffers that double, full of zeroes at once.

**Nothing moves.** Every node, board and block stays where it is. After a move the new root's contents go to place 0 and what hangs elsewhere is put on a list, by its topmost nodes. Whoever
needs a node takes one from that list, puts its children there instead, hands its blocks to lists by size, and has its place: the cost is a cache line that the new node needs anyway. New
memory is taken only when the lists are empty and the limit allows it. So there is no copy, no second tree, no pause after a move, and the process never holds more than the largest tree.

**Blocks of moves** belong to all nodes with the position, so they count their users; the last one gives the block back. Sizes are rounded up to 32 bytes and a block keeps its start for ever: the table of
positions may point at one that has changed hands, and sees by key and count whether it may still use it.

**When it is full** the branches with the fewest visits go: one thread walks over the nodes with at least T visits and empties each child with fewer (T from 3 up, as far as
needed to free a tenth). An emptied node keeps its visits and its value, where its parent counts them; only what was found below it goes, and it gets its moves again if the search comes back.
The others search on meanwhile: a node is emptied only if no simulation is under way through it, which its count of flights says in one atomic step.

**What counts.** `Hash` is the sum of nodes, boards, blocks and the table of positions, which shrinks to an eighth of a small `Hash`. The nets (some 170 MB) and the threads' own sums come on top and are printed.
**Not changed** while there is room: every choice; numbers of nodes never enter one. Tests: one thread against the tree of today over whole games; with a limit, sound numbers and the limit kept.
**Later, if worth it:** boards only for nodes with children (-40 bytes a node), leaves as records of 24 bytes (-50): together about 255 to 165.

## As built (2 January, afternoon), where it differs from the above

* `Seen` still forgets its blocks at each move: `walk` goes through the kept tree and enters its blocks again, as copying did. Without it a position that
  only fell would still have its moves, and the search would not be today's. The plain tree numbers its blocks instead of clearing the table.
* A block that a node changed for one of its own (`settle`) is given back only at the next move or when memory runs out: others may still want it in this search.
* Sizes run out before memory does: an early version ended searches with 17,000 free nodes and no block for a position with many moves. So free
  blocks that lie side by side are joined (`weld`), and the last 1 MB is kept from nodes.
* Who waits for memory holds no lock. Who looks at something that may have been let go (a plan after the flight has ended, a block found in `Seen`) says so by an odd
  number, and it is used again only after he is done (`wait_for_plans`).
* An emptied node keeps its visits and its value. Its children start from nothing, so until they have caught up it explores a little more than a node that was never emptied.
* At least 8 MB, and with threads 256 KB for each on top. Memory given to nodes never goes to blocks or back, except in a new tree.
* The search still ends early if nothing at all can be freed. No test meets that.

Checked on the Mac: the library's tests (83), the trees' also with assertions; one thread without a limit gives the same moves and nodes as 605c841 in
6 games of 15 searches with 8,000 simulations and 2 with 60,000, times 1.002 to 1.013 and 0.986 to 1.009. Open: the race detector, and 4 and 8 threads.

## After the review (2 January)

* Found by the reviewer: an emptied node stayed proven without the move that proved it. When it became the root, the search stopped at once and played almost any
  move. Now an emptied node is not proven any more (its parent's mark stays), and a test for each tree plays the reviewer's position; both failed before. Clearing it only
  for a root without children would not do: such a node can have got new children since.
* `weld` without a limit (buffers full) first takes all blocks out of `Seen`, and from then on each that is let go (`tidy`); test `full_buffers_are_as_a_limit`.
* The report of an emptied root that has not got its moves again shows none, instead of reading block 0.
* Known and left: `Hash` 5500, the default, means no limit also when a user sets it, until a limit becomes the default. The lists of free places are not
  counted in `Hash` (1 to 2% by the reviewer's estimate). With `MCTS_TWIN` (off) a node can take the proof of an equal position without having the move; that is older than this work.
* A second flaw, found by running the tests with all threads at once: with a limit and several threads a search now and then ended early (2 of 9 runs at first, then none
  in 42). What one thread had just let fall could be taken by the others before it came back for it, and it gave up. With a pause of 2 ms at that point the old code failed
  2 of 2 runs, the new one 0 of 2. Now it comes back as long as anything falls, and tries 1,000 times if nothing does; the tests keep a pause of 0.3 ms there. The same
  event also left a threshold that would have emptied almost the whole tree next time. One thread is not affected, so neither is question 113's first match.
* `weld` with full buffers, no limit and several threads: the second one waits until the table is cleared (found in review by reading). No test shows this one: the damage would
  be a block found under a key that no longer fits, which `join` refuses.

## Used memory was not used (2 January, found while counting sweeps for the reviewer, before any game)

With 32 MB a threaded tree of 300,000 simulations ended with 23,000 to 55,000 nodes where 92,000 fit. Blocks of `more` (nodes with more than four visited moves) had
only what nodes and priors had left, 1 MB whatever the limit; a tree that has been full for a while needs more of them, and when they ran out the least visited
branches fell although node places were empty: 48 of 60 sweeps in a replayed game at 128 MB with one thread, and a third of its searches ended with 67,000 to 147,000 nodes
where 374,000 fit. So question 113's first run was cancelled while it waited (no game played). Now 7% of the limit is kept for blocks. They took 4 to 8.5% in replays with 16 and 32 MB, with
1.4 and 15 times more simulations than fit, and no sweep was for want of them.
At 32 MB, nodes left over four positions, before and after (thousands): 1 thread (MCTS_CREW) 33-105 and 81-91, 2 threads 25-84 and 57-88, 4 threads 23-65 and 62-87, 8 threads 32-81 and 66-85.
Test `a_limited_tree_stays_full`: the threaded tree fails it without the change; the one-thread tree passes either way, so there it is only a guard.

Sweeps do not rise with threads (`sweeps.py`, 32 MB, four positions): 57 with 1, 69 with 2, 75 with 4, 72 with 8; at 8 MB, before this change, 1,220, 953, 843 and 633. No search ended early.
`tc_match.py` now records searches that our threaded tree gave up for want of memory (`early`), and `sides.py` sums them.
