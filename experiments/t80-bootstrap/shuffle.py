# External shuffle of .t80p files (320 B records) into one file: scatter to buckets
# with sequential reads, then shuffle each bucket in RAM and append. Deletes inputs
# only when asked (--delete) after the output is complete.
import sys, os, numpy as np
REC = 320
out, nb, ins = sys.argv[1], 48, [a for a in sys.argv[2:] if a != "--delete"]
rng = np.random.default_rng(12345)
bdir = out + ".buckets"; os.makedirs(bdir, exist_ok=True)
bf = [open(f"{bdir}/{i}.bin", "wb") for i in range(nb)]
for p in ins:
    a = np.memmap(p, dtype=np.uint8, mode="r").reshape(-1, REC)
    for s in range(0, len(a), 1 << 20):
        c = np.array(a[s:s + (1 << 20)])
        k = rng.integers(0, nb, len(c))
        for i in range(nb):
            bf[i].write(c[k == i].tobytes())
    print("scattered", p, flush=True)
for f in bf: f.close()
with open(out, "wb") as o:
    for i in range(nb):
        b = np.fromfile(f"{bdir}/{i}.bin", dtype=np.uint8).reshape(-1, REC)
        rng.shuffle(b)
        o.write(b.tobytes()); os.remove(f"{bdir}/{i}.bin")
os.rmdir(bdir)
print("done", os.path.getsize(out) // REC, flush=True)
if "--delete" in sys.argv:
    for p in ins: os.remove(p)
