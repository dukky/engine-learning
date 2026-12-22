"""Write an MCNET2 threat-input net with random weights, to time inference of a shape before training it.
The int8 kernels do not skip zeros, so the time does not depend on the weights. Stdlib only.
  random_net.py OUT.mcn HEADS H1 H2      (heads: 1 policy, 2 value)"""
import array, random, struct, sys
out, heads, h1, h2 = sys.argv[1], *map(int, sys.argv[2:5])
random.seed(1)
block = array.array("f", (random.uniform(-0.03, 0.03) for _ in range(1 << 16)))
def w(f, n):
    while n > 0:
        f.write(block[:n].tobytes()); n -= len(block)
with open(out, "wb") as f:
    f.write(b"MCNET2\0\0" + struct.pack("<IIII", 1, heads, h1, h2))
    for n in [4612 * h1, h1, h1 * h2, h2] + [h2 * 4162, 4162] * (heads & 1) + [h2 * 32, 32, 96, 3] * (heads >> 1):
        w(f, n)
