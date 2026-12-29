#!/usr/bin/env python3
"""The card's code for a net from its description.

  netcard.py DESC NET[,ROWS] OUT [--tune FILE] [--set NAME=VALUE]... [--made]

DESC is a net/desc/NAME.net of the engine; the engine's scripts/netref.py beside it reads and checks it. Written to the folder OUT:
  net_shape.h   the shape as constants for net_card.h, and the card's choices (card.tune)
  king.map      the king map as the programs read it
  net           one line, the program's --net
Refused, with the reason: a file that is not the net described (checksum, size, king map, linear output), and shapes the kernel has no code for.
--made: a net of random weights, where the king map cannot be seen in the weights."""
import argparse, importlib.util, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHOICES = {"plies_kept": "NW_SLOTS", "rows_a_wait": "NW_ROWS_AT", "relations_a_wait": "NW_REL_AT", "inputs_a_wait": "NW_INPUTS_AT", "by_piece_from": "NW_BY_PIECE",
           "own_names": "NW_OWN_NAMES", "old_first": "NW_OLD_FIRST"}


def netref(desc):
    path = Path(desc).resolve().parents[2] / "scripts/netref.py"
    if not path.exists():
        sys.exit(f"no {path}: the description must lie in the engine's net/desc")
    spec = importlib.util.spec_from_file_location("netref", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unsupported(d):
    """What the kernel has no code for, in words."""
    n, r, half = d.d, d.d["relations"], d.columns // 2
    order = lambda w, end: " ".join(w[w.index("order") + 1:w.index(end)])
    yes = [
        (d.columns in (512, 1024, 1536), f"columns {d.columns}: 512, 1024 or 1536 (rounds of 256 pairs, the list holds 768 inputs a side)"),
        (order(n["pieces"], "columns") == "side kind square", "pieces: the order must be side kind square"),
        (d.map.worth == {"N": 3, "B": 3, "R": 5, "Q": 9}, "king map: worth must be N 3 B 3 R 5 Q 9"),
        (len(d.map.bands) <= 8 and d.map.blocks <= 256, "king map: at most 8 bands and 256 blocks"),
        (d.form in ("bytes", "words"), f"form {d.form}: bytes or words"),
        (d.clamp == (0, 255), "clamp: must be 0 255 (the card's own conversion to a byte)"),
        (255 * 255 + int(d.product["add"]) >> int(d.product["shift"]) <= 127, "product: must stay within 127"),
        (d.outputs in (1, 2, 4, 8), "outputs: 1, 2, 4 or 8"),
        (1 < d.n1 <= 32 and int(d.first["limit"]) <= 127, "first: 2 to 32 wide, weights within 127"),
        (d.n2 in (1, 2, 4, 8, 16, 32), "second: a power of two up to 32"),
        (int(d.first["fixed"]) % int(d.first["weights"]) == 0, "first: fixed must be a multiple of weights"),
    ]
    if d.rel_row:
        c = len(d.rel_columns)
        yes += [
            (order(r, "victims") == "side kind from to victim_side victim" and r[r.index("victims") + 1] == "PNBRQ", "relations: the order must be side kind from to victim_side victim, victims PNBRQ"),
            (c == 256 or c % 512 == 0, f"relations in {c} columns: 256, or a multiple of 512"),
            (d.rel_columns == [*range(c // 2), *range(half, half + c // 2)], f"relations: the columns must be 0-{c // 2 - 1} {half}-{half + c // 2 - 1}, so that whole pairs have them"),
            (d.rel_form in ("bytes", "words"), f"relations form {d.rel_form}: bytes or words"),
        ]
    known = {"sha256", "form", "columns", "pieces", "relations", "clamp", "product", "outputs", "first", "second", "straight", "linear", "score"}
    return [text for ok, text in yes if not ok] + [f"{k}: a line this generator does not know" for k in n if k not in known]


def choices(files, settings):
    value = {}
    for f in files:
        for line in Path(f).read_text().splitlines():
            w = line.split("#")[0].split()
            if w:
                value[w[0]] = int(w[1])
    value.update((k, int(v)) for k, v in (s.split("=") for s in settings))
    if set(value) != set(CHOICES):
        sys.exit(f"card's choices: unknown {sorted(set(value) - set(CHOICES))}")
    if value["plies_kept"] not in (1, 2, 4, 8, 16) or not all(1 <= value[k] <= 8 for k in CHOICES if k.endswith("a_wait")):
        sys.exit("card's choices: plies_kept 1, 2, 4, 8 or 16; a wait 1 to 8")
    return value


def shape(d, ref, name, chosen):
    f, s = d.first, {k: int(v) for k, v in d.score.items()}
    inverse = ref.f32(1 / ref.f32(255 * 255 / (1 << int(d.product["shift"])) * int(f["weights"])))
    c = lambda t, k, v: f"constexpr {t} {k} = {v};"
    lines = ["// Written by cuda/netcard.py from " + name + ".net: the net's shape, then the card's choices. Not to be changed by hand.", "#pragma once",
             f"#define RN_H {d.columns}", f"#define RN_OUT {d.outputs}", f"#define NW_FOLD {int(d.map.fold)}", "namespace shape {", f'constexpr const char* NAME = "{name}";']
    lines += [c("int", k, v) for k, v in {
        "COLUMNS": d.columns, "BLOCKS": d.map.blocks, "PIECE_BYTES": 1 if d.form == "bytes" else 2, "REL_COLUMNS": len(d.rel_columns),
        "REL_BYTES": 1 if d.rel_row and d.rel_form == "bytes" else 2, "PRODUCT_ADD": d.product["add"], "PRODUCT_SHIFT": d.product["shift"], "FIRST": d.n1,
        "W1_STEP": int(f["fixed"]) // int(f["weights"]), "W1_LIMIT": f["limit"], "SECOND": d.n2, "ONE": s["one"], "LIMIT": s["limit"], "HALVED": s["halved"]}.items()]
    lines += [c("bool", "STRAIGHT", str(d.straight).lower()), c("bool", "LINEAR", str(d.linear).lower()), c("float", "FIXED1", f"{f['fixed']}.0f"), c("float", "FIXED2", f"{d.fixed2}.0f"),
              c("float", "INVERSE", inverse.hex() + "f"), c("double", "SCALE", f"{s['scale']}.0"), c("double", "ONE_WEIGHTS", f"{s['one'] * s['weights']}.0"), "}"]
    for k, v in chosen.items():
        lines += [f"#ifndef {CHOICES[k]}", f"#define {CHOICES[k]} {v}  // {k}", "#endif"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("desc"); ap.add_argument("net"); ap.add_argument("out")
    ap.add_argument("--tune", action="append", default=[]); ap.add_argument("--set", action="append", default=[]); ap.add_argument("--made", action="store_true")
    a = ap.parse_args()
    ref, name = netref(a.desc), Path(a.desc).stem
    try:
        d = ref.Desc(a.desc)
    except (AssertionError, KeyError, ValueError, IndexError) as e:
        sys.exit(f"{a.desc}: cannot be read: {type(e).__name__} {e}")
    no = unsupported(d)
    if no:
        sys.exit(f"{a.desc}: the card's kernel has no code for\n  " + "\n  ".join(no))
    chosen = choices([HERE / "card.tune", *a.tune], a.set)
    try:
        net = ref.Net(d, a.net)
    except AssertionError as e:
        sys.exit(f"{a.net} does not fit {a.desc}: {e}")
    if not a.made and not ref.check(net):
        sys.exit(f"{a.net} does not fit {a.desc}")
    if a.made and any(net.out) and not d.linear:
        sys.exit("the net has a linear output, the description none")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text = shape(d, ref, name, chosen)
    if not (out / "net_shape.h").exists() or (out / "net_shape.h").read_text() != text:  # so that a program is not built again for nothing
        (out / "net_shape.h").write_text(text)
    (out / "king.map").write_text(subprocess.run([sys.executable, ref.__file__, "cardmap", a.desc], capture_output=True, text=True, check=True).stdout)
    (out / "net").write_text(",".join(str(Path(p).resolve()) for p in a.net.split(",")) + f":@{(out / "king.map").resolve()}\n")
    print(f"{out}/net_shape.h: {d.columns} columns, relations in {len(d.rel_columns)}, first layer {d.n1}, linear output {'yes' if d.linear else 'no'}, {d.map.blocks} blocks")


if __name__ == "__main__":
    main()
