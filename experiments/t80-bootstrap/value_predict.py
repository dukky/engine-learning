"""Append a net's value (expected score, side to move) to each line of a leaf dump: for vmeasure."""
import sys, torch
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import train as T, value_train as V

pt, h1, h2, inp, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
net = T.Net(h1, h2); net.load_state_dict(torch.load(pt, map_location="cpu")); net.eval()
lines = [l.rstrip("\n") for l in open(inp)]
x = torch.zeros(len(lines), 772)
for i, l in enumerate(lines):
    x[i, V.features(l.split("\t")[0])] = 1.0
with torch.no_grad():
    s = V.score(net, x)
with open(out, "w") as o:
    for l, v in zip(lines, s.tolist()):
        o.write(f"{l}\t{v:.5f}\n")
