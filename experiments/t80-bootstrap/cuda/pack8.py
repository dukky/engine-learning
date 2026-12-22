"""An i16 net trained with --ft-step 4 as the 8-bit file the engine reads ("RDN8", shift 2: weight = byte * 4), half the size.
usage: pack8.py NET.bin OUT.bin WIDTH      (64 x 768 rows; exact, refuses weights off the grid)"""
import array, os, sys

src, out, h = sys.argv[1], sys.argv[2], int(sys.argv[3])
raw = open(src, "rb").read()
n = 64 * 768 * h
w = array.array("h", raw[:2 * n])
assert len(w) == n and sys.byteorder == "little"
assert all(-512 <= v <= 508 and v % 4 == 0 for v in w), "a weight is off the grid of 4"
with open(out + ".part", "wb") as f:
    f.write(b"RDN8\x02\0\0\0" + array.array("b", (v // 4 for v in w)).tobytes() + raw[2 * n:])
os.replace(out + ".part", out)
print(out, os.path.getsize(out), "bytes")
