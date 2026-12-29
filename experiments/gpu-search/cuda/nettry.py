#!/usr/bin/env python3
"""Nets to try netcard.py on. Python's standard library.
  nettry.py random DESC OUT_DESC OUT_NET        random weights of a trained net's size in the shape of DESC; OUT_DESC is DESC with the new checksum
  nettry.py bytes DESC NET OUT_DESC OUT_NET     a net with rows of words rounded to bytes times 4: not the same net, but plays like it, for speeds"""
import array, hashlib, random, sys
from pathlib import Path
from netcard import netref

what, desc, *rest = sys.argv[1:]
ref = netref(desc); d = ref.Desc(desc)
words = lambda n, high: array.array("h", [random.randint(-high, high) for _ in range(n)])
h, rows = d.columns, d.map.blocks * 768 * d.columns
text = Path(desc).read_text()
if what == "random":
    random.seed(29)
    # mostly small, a few large, as trained ones are
    table = bytes((v % 9 - 4 if v < 250 else random.choice([-1, 1]) * random.randint(5, 60)) & 255 for v in range(256))
    def cells(n, form):
        b = random.randbytes(n).translate(table)
        return b if form == "bytes" else array.array("h", [4 * x for x in array.array("b", b)]).tobytes()
    layer = lambda: words(d.n1 * h, 900) + words(d.n1, 4000) + words(d.n2 * d.n1, 6000) + words(d.n2, 4000) + words(d.n2 + 1, 6000)
    body = words(h, 300) + (words(2 * h * d.outputs, 60) if d.linear else array.array("h", bytes(4 * h * d.outputs))) + words(d.outputs, 2000)
    for _ in range(d.outputs): body += layer()
    out = (b"RDN8\2\0\0\0" if d.form == "bytes" else b"") + cells(rows, d.form) + body.tobytes()
    if d.rel_row:
        c = len(d.rel_columns); r = random.randbytes(75040 * c).translate(table)
        out += b"RDRL\1\0" + c.to_bytes(2, "little") + (75040).to_bytes(4, "little") + bytes(4) + r if d.rel_form == "bytes" else array.array("h", array.array("b", r)).tobytes()
    out_desc, out_net = rest
else:
    net, out_desc, out_net = rest
    data = Path(net).read_bytes()
    size = len(data) - (75040 * len(d.rel_columns) * 2 if d.rel_row else 0)
    v = array.array("h", data[:rows * 2])
    out = b"RDN8\2\0\0\0" + array.array("b", [max(-128, min(127, (x + 2) >> 2)) for x in v]).tobytes() + data[rows * 2:]
    print("rounded; cut to a byte:", sum(not -514 <= x <= 509 for x in v))
    text = text.replace("form       words", "form       bytes")
Path(out_net).write_bytes(out)
Path(out_desc).write_text("\n".join(f"sha256     {hashlib.sha256(out).hexdigest()}" if x.startswith("sha256") else x for x in text.splitlines()) + "\n")
