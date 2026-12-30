# The small search at nodes with many visits (`MCTS_SUB`), rules written on 30 December before any search of it

When a node reaches `MCTS_SUBAT` visits, a small alpha-beta of our own (`src/probe.rs`, about `MCTS_SUB` nodes) scores it
and the node's mean moves `MCTS_SUBW` of the way to that score, the means above with it. Off by default.

**Offline screen** (`match/sub_screen.py`): the 116 repeated misses and 163 controls of `misses-RULES.md`, 60,000
simulations each, judge Rustduck at 400,000 nodes. Settings, no others: nodes 100, 300, 1000 with weight 1 and 0.5 (at 32
visits); 300 nodes, weight 1, at 16 and at 128 visits; and the engine without it. *Gain* of a setting = positions repaired
minus controls newly wrong against the engine without it. Time per search is reported. To games goes the setting with the
largest gain among those whose search takes at most 1.35 times as long as without it, if that gain is 10 positions or
more; else no games. The positions flatter the idea (they are where the engine failed), so the screen only chooses.

**Games** (question 58): 10+0.1, one thread, the chosen setting against the same build without it, 1,600 games on new
openings, on the clock so the small searches pay for their time. **Adopted only if the lower end of the 95% interval is
above 0.500**; else it stays off. No second setting is tried in games on the same block.
