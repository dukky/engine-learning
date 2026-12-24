#!/usr/bin/env python3
"""Speed of the search over whole games by games in parallel, nodes a move and table memory.
bench.py OUT.txt REPEATS SECONDS LINE...   LINE = program|player|nodes|lanes[|label]; lanes 0: the most that fits.
Every run goes on from random plies of finished games (--resume), so that openings do not flatter it. Lines are run in
turn, REPEATS times, under the card's lock, and appended to OUT.txt with the program's own output."""
import fcntl, os, re, subprocess, sys, time
home = os.path.expanduser('~/agent-runs')
base = home + '/gpu-search-speed'
out, repeats, secs, lines = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
smi = lambda q: subprocess.run(['/usr/lib/wsl/lib/nvidia-smi', '--query-gpu=' + q, '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip()
def busy():
    f = open(home + '/nets-gpu.lock')
    try: fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB); return False
    except OSError: return True
log = open(out, 'a')
def say(x): print(x, flush=True); log.write(x + '\n'); log.flush()
for r in range(repeats):
    for l in lines:
        prog, player, nodes, lanes, *label = l.split('|')
        while busy(): time.sleep(20)
        with open(home + '/gpu-search/card.lock') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            free, used0 = int(smi('memory.free')), int(smi('memory.used'))
            cmd = ['nice', '-n', '10', 'taskset', '-c', '4-7', prog, '--net', base + '/bin/rustduck.nnue', '--starts', base + '/bin/desk/starts.bin', '--nodes', nodes,
                   '--budget', '1', '--seconds', str(secs), '--a', player, '--resume', base + ('/q-small1000.games' if int(nodes) < 3000 else '/q-small5000.games')]
            if lanes == '0':
                probe = subprocess.run(cmd + ['--lanes', '32', '--seconds', '1'], capture_output=True, text=True).stdout
                each = int(re.search(r'bytes a lane: (\d+)', probe)[1])
                lanes = str(int((free - 420) * 1048576 / each) // 64 * 64)
            w = subprocess.Popen(['/usr/lib/wsl/lib/nvidia-smi', '--query-gpu=power.draw,clocks.sm,memory.used', '--format=csv,noheader,nounits', '-lms', '500'], stdout=subprocess.PIPE, text=True)
            p = subprocess.run(cmd + ['--lanes', lanes], capture_output=True, text=True)
            w.terminate()
        rows = [[float(y) for y in x.split(',')] for x in w.communicate()[0].splitlines()]
        hot = [x for x in rows if x[0] > 100][2:] or [[0, 0, 0]]
        m = re.search(r'RESULT (.*)', p.stdout)
        if not m: say(f'FAILED {l} lanes {lanes}: {(p.stdout + p.stderr)[-200:]!r}'); continue
        v = dict(x.split('=') for x in m[1].split())
        per_s = float(v['mnps']) * 1e6 / int(nodes)
        say(f"{(label or [''])[0]} nodes {nodes} games {lanes}: {v['mnps']} M nodes/s, {per_s:.0f} moves/s, {int(lanes) / per_s:.2f} s a move, card memory {max(x[2] for x in rows) - used0:.0f} MB, "
            f"{sum(x[0] for x in hot) / len(hot):.0f} W, {sum(x[1] for x in hot) / len(hot):.0f} MHz, host {v['host']}, evaluations a node {v['evals_node']}, player {player}, "
            f"{re.search(r'bytes a lane: .*', p.stdout)[0]}, overflows {v['overflows']}, run {r + 1}, {time.strftime('%H:%M:%SZ', time.gmtime())}")
