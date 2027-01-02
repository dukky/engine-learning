# A free, better value where we judge too kindly: the ceiling (question 112, a design; nothing built or started)

**Why.** Right after a losing mistake our score stands 26 points in 100 above Rustduck's, after sound moves 3; the replies that punish us have a median prior
of 9%, but our values turn the search away (question 96; 47 mistakes, judged by Rustduck). **What is known.** Rustduck's 1,000-node score in place of the value at every
leaf: +156 [±38] at 800 simulations; 100 nodes: +57 at equal simulations. But a net taught on such scores lost 37, and a small search of our own at nodes with
32 visits lost too (question 58). So a better value is worth much, and two cheap ways to it failed. Not known: whether *few* nodes, those we misjudge, carry most of the gain.

**Who gives the value, and when.** Rustduck, 5,000 nodes, its time not counted, once for a node that reaches 32 visits; its score replaces the node's own value and takes
half of its mean. Four arms, 16,000 simulations on both sides, each against the engine without help:
- **all**: every such node (the ceiling of this way of helping);
- **kind**: only where our mean is at least 10 points above Rustduck's (the ceiling of *finding* them: the answer itself chooses);
- **as many, at random**: the same number of nodes drawn from all such nodes, same help (control: is it the place or the amount?);
- **harsh**: only where our mean is 10 points or more below (control: is it kindness, or any error?).
A null pair, and one check that a score of our own value changes nothing.

**First by positions** (an hour on 4 cores): fresh mistakes and two controls each from the games of question 98, played with today's policy net, found with `why.py`. The
mistakes of question 96 are the old net's and serve only to try the code. Stop if **all** repairs fewer than a third of the mistakes, or spoils as many controls.
**Then games**: 200 pairs an arm on new openings, about 6 hours an arm on 8 cores (some 400 helped nodes a move, 4 ms each, more in long games; to be timed first).

**Bar.** *all* below +40 (upper end of its 95% interval): the value in the tree is not where our gap lies, closed. *kind* at two thirds of *all* or more, and above *random* with the
interval of the difference clear of 0: a target for a net or a rule, "where are we too kind", and the next question is whether anything cheap can tell. *all* high and *kind* no better than
*random*: only a better value everywhere helps, a matter for the value net. Expected: all +90, kind +60, random +25, harsh +15; odds that *kind* passes 2 in 5.
**Limits.** Rustduck's help also plays against engines like Rustduck: games are against ourselves, then the best arm 100 pairs against another engine. By the hybrid rule nothing here is ever
played; it only prices the work.
