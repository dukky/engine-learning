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
