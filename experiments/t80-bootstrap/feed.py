"""Stream a test80 tar (stdin) to stdout as framed games: u32 record count + raw v6 records.

Usage: curl -s URL | python3 -I feed.py | ./target/release/convert out.t80p
A truncated tar (e.g. `head -c N`) is fine: the partial last game is dropped.
"""
import gzip, struct, sys, tarfile

out = sys.stdout.buffer
n = 0
try:
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".gz"):
                continue
            try:
                data = gzip.decompress(tf.extractfile(m).read())
            except Exception:
                continue
            if not data or len(data) % 8356:
                continue
            out.write(struct.pack("<I", len(data) // 8356))
            out.write(data)
            n += 1
except (tarfile.ReadError, EOFError, OSError) as e:
    sys.stderr.write(f"feed: stopped early ({e})\n")
sys.stderr.write(f"feed: {n} games\n")
