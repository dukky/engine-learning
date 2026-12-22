"""Stream a test80 tar (stdin) to stdout as framed games: u32 record count + raw v6 records.

Usage: curl -s URL | python3 -I feed.py | ./target/release/convert out.t80p
   or: python3 -I feed.py URL | ...   (resumes with a Range request when the server drops the stream)
A truncated tar (e.g. `head -c N`) is fine: the partial last game is dropped.
"""
import gzip, struct, subprocess, sys, tarfile, time


class Url:
    """Sequential reader of a URL through curl that reconnects where it stopped."""

    def __init__(self, url):
        self.url, self.pos, self.p, self.fails = url, 0, None, 0
        head = subprocess.run(["curl", "-sfI", url], capture_output=True, text=True, check=True).stdout
        self.size = next(int(l.split(":")[1]) for l in head.splitlines() if l.lower().startswith("content-length:"))

    def read(self, n=-1):
        while self.pos < self.size:
            if self.p is None:
                cmd = ["curl", "-sf", "--speed-limit", "1000", "--speed-time", "60", "-r", f"{self.pos}-", self.url]
                self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
            b = self.p.stdout.read(n if n > 0 else 1 << 20)
            if b:
                self.pos += len(b)
                self.fails = 0
                return b
            sys.stderr.write(f"feed: curl exit {self.p.wait()} at {self.pos}/{self.size}\n")
            self.p = None
            self.fails += 1
            if self.fails > 20:
                raise OSError("too many failed reconnects")
            time.sleep(min(60, 2 * self.fails))
        return b""


out = sys.stdout.buffer
src = Url(sys.argv[1]) if len(sys.argv) > 1 else sys.stdin.buffer
n = 0
try:
    with tarfile.open(fileobj=src, mode="r|") as tf:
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
