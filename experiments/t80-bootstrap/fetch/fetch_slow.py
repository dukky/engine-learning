"""fetch7.py: the remaining T80 hours, slowly (owner's terms, 23 December): one connection, one file at a time, 60 s and more between files.

Every failure is logged with its HTTP status and headers. 429, 403, 503 or any other refusal: wait as told (Retry-After) or 30 minutes, try once more; refused
again: stop altogether (file REFUSED). Never another machine or address. A broken connection is resumed after a pause. Files are downloaded whole, then
converted (niced, on one CPU) and deleted. Files STOP: end after the current file. Groups of 8 files: pack3/N/1, `ready-N` when complete.
"""
import datetime, os, random, re, shutil, subprocess, sys, time

BASE = "https://storage.lczero.org/files/training_data/test80/training-run1-test80-%s.tar"
AGENT = "t80-training-data-download/1.0 (one connection; curl)"
os.chdir(os.path.expanduser("~/agents/mcts-data"))
os.makedirs("log", exist_ok=True)


def say(*a):
    print(datetime.datetime.now(datetime.timezone.utc).strftime("%m-%d %H:%M:%S"), *a, flush=True)


def nap(s):
    for _ in range(int(s) // 5 + 1):
        if os.path.exists("STOP"):
            sys.exit(say("STOP file") or 0)
        time.sleep(5)


def get(h):
    """Download hour h to h.tar; True when whole, None if there is no such file."""
    tar, refused, broken = h + ".tar", 0, 0
    while True:
        have = os.path.getsize(tar) if os.path.exists(tar) else 0
        r = subprocess.run(["curl", "-sS", "-A", AGENT, "-D", "head.txt", "--fail", "--speed-limit", "1000", "--speed-time", "120", "-C", "-", "-o", tar, BASE % h], capture_output=True, text=True)
        head = open("head.txt", errors="replace").read() if os.path.exists("head.txt") else ""
        codes = re.findall(r"^HTTP/\S+ (\d+)", head, re.M)
        code = int(codes[-1]) if codes else 0
        if code in (200, 206):
            m = re.search(r"^content-range: bytes \d+-\d+/(\d+)", head, re.M | re.I) or re.search(r"^content-length: (\d+)", head, re.M | re.I)
            size = os.path.getsize(tar)
            if r.returncode == 0 and m and size == int(m.group(1)):
                return True
        say(f"FAILURE {h}: curl exit {r.returncode}, HTTP {code or 'none'}, {have} bytes before, {r.stderr.strip()[:160]}")
        with open("log/failures.txt", "a") as f:
            f.write(f"== {datetime.datetime.now(datetime.timezone.utc)} {h} curl {r.returncode}\n{head}\n")
        if code == 416 and have:  # whole already
            return True
        if code == 404:
            return None
        if code >= 400:
            refused += 1
            if refused > 1:
                open("REFUSED", "w").write(f"{h} HTTP {code}\n")
                sys.exit(say(f"REFUSED twice (HTTP {code}): stopped altogether") or 1)
            m = re.search(r"^retry-after: *(\d+)", head, re.M | re.I)
            wait = int(m.group(1)) if m else 1800
            say(f"waiting {wait} s, then one more try")
            nap(wait)
        else:
            broken += 1
            if broken > 10:
                sys.exit(say(f"{h}: connection broken more than ten times: stopped") or 1)
            nap(60 * broken)


done = set(open("done7.txt").read().split()) if os.path.exists("done7.txt") else set()
old = {l.split()[0] for l in open("done.txt") if "FAILED" not in l}
todo = [h for h in open("hours3.txt").read().split() if h not in done | old]
assert not [h for h in todo if h[:6] in ("202403", "202407")]
say(f"{len(old)} files from before, {len(done)} from this script, {len(todo)} to go")
for h in todo:
    n = len(done)
    g = 3 + n // 8
    if os.path.exists("STOP"):
        sys.exit(say("STOP file") or 0)
    if shutil.disk_usage("/").free < 13e9:
        sys.exit(say("less than 13 GB free: stopped") or 1)
    if get(h):
        t = time.time()
        os.makedirs(f"pack3/{g}/1", exist_ok=True)
        r = subprocess.run(f"python3 -I feed.py < {h}.tar 2> log/feed-{h} | ./convert --pack pack3/{g}/1 {h.replace('-', '')} 2> log/conv-{h}; echo ${{PIPESTATUS[*]}}", shell=True, executable="/bin/bash", capture_output=True, text=True)
        last = open(f"log/conv-{h}").read().strip().splitlines()[-1][:200]
        if r.stdout.split() != ["0", "0"]:
            sys.exit(say(f"{h}: conversion failed ({r.stdout.strip()}): {last}") or 1)
        written = re.search(r'"written", (\d+)', last)
        say(f"{h} group {g}: {os.path.getsize(h + '.tar') / 1e9:.2f} GB, {written.group(1) if written else '?'} positions, converted in {time.time() - t:.0f} s")
        os.remove(h + ".tar")
        done.add(h)
        with open("done7.txt", "a") as f:
            f.write(h + "\n")
        if len(done) % 8 == 0:
            subprocess.run(f"cd pack3/{g} && sha256sum */*.pk > SHA256 && touch ../../ready-{g}", shell=True, check=True)
    else:
        say(f"{h}: not on the server")
        done.add(h)
    nap(60 + random.random() * 30)
g = 3 + (len(done) - 1) // 8
if not os.path.exists(f"ready-{g}"):
    subprocess.run(f"cd pack3/{g} && sha256sum */*.pk > SHA256 && touch ../../ready-{g}", shell=True, check=True)
say("ALLFETCHED")
