"""Reads `mcts_uci price` outputs, one file a process: each net against the first. prices.py FILE.. -- NAME.."""
import sys
import numpy as np
i = sys.argv.index("--"); files, names = sys.argv[1:i], sys.argv[i + 1:]
D = [np.loadtxt(f, ndmin=2) for f in files]; R = int(__import__("os").environ["ROUNDS"]); rng = np.random.default_rng(1)
def trim(x): x = np.sort(x); k = len(x) // 10; return x[k:len(x) - k].mean()
# a position in a process is the unit: its rounds share the tree and the moment
U = [d[:len(d) // R * R].reshape(-1, R, d.shape[1]) for d in D]
print(f"{len(files)} processes, {sum(len(u) for u in U)} positions x {R} rounds; first net {np.mean([trim(u[:, :, 0].ravel()) for u in U]):.2f} us a simulation")
NULL = [int(x) for x in __import__('os').environ.get('NULLS', '0').split(',')]  # copies of today's net: the others are measured against their mean
X = [(np.log(u) - np.log(u[:, :, NULL]).mean(2, keepdims=True)).mean(1) for u in U]
for k, n in enumerate(names):
    v = np.concatenate([x[:, k] for x in X]); b = [trim(rng.choice(v, len(v))) for _ in range(2000)]
    print(f"  {n:28} {100 * (np.exp(trim(v)) - 1):+6.1f}% [{100 * (np.exp(np.quantile(b, .025)) - 1):+.1f}, {100 * (np.exp(np.quantile(b, .975)) - 1):+.1f}]   by process " + " ".join(f"{100 * (np.exp(trim(x[:, k])) - 1):+.1f}" for x in X))
