# More than 8 threads: a package for one rented machine (2 January 2027)

`build.sh` made the two static engines (x86-64-v3, profile of their own searches): `ours` = 605c841, the merged tip, `ours-mem` = e614388, with the memory work.
The package is those, the two nets, `../speed/positions.txt`, the played settings, `tc_match.py`, `match.py`, python-chess, and `scale.py` with `run.sh`. Rustduck 1.1 and Monty come from
their own releases on the machine itself, checked by sum. `manycore.py` rents, runs, copies the results home every 20 s and destroys the machine; not tried, for trying is renting.
`judge.py` judges step 3 at home. Tried whole on a busy machine with 4 CPUs (`QUICK=1`), so nothing is known yet of more than one socket or of more than 4 CPUs.

What may break past 64 threads in 605c841 (read, not measured):
* A search ends after 8 million new simulations; the rate stays right, but the tree is smaller than 3 s would make it. `ours-mem` has no such end (64 million nodes).
* The root's counts: every batch of 16 simulations writes them several times, and a cache line passes from core to core, slower between sockets. `batch 64` in the extras asks whether that is it.
* The number of simulations given out, the sign to stop and the free places of the pools lie beside each other: everybody reads a line that somebody often writes.
* The table of positions has 524,288 entries (8 MB) and 1,024 locks whatever the threads: at some 10 million evaluations a second it forgets within a fraction of a second ("known" falls, more policies are computed).
* The kept tree is copied at each move; the threads start through one lock ("ms before").
* The nets lie in the memory of the first socket. `spread pages` and `2 sockets` in the extras ask for that.
128 and 256 threads on a Mac with 8 cores gave sound answers, waiting 6 to 9% of the time; that says nothing about speed.
