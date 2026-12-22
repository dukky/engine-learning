"""Cycles per simulation of value-net shapes in the real search (Linux, x86-64). Rules: t80-bootstrap/vnet-RULES.md.

usage: shape_time.py avx512|avx2 M1024 M512 NETS SHAPES ROUNDS [SIMS [RAW.json]]
M1024, M512: mcts_uci built with own-net at 1024 / 512 (native build for avx512, x86-64-v3 for avx2);
SHAPES: folder of shape_nets.py. Every run is a new process; user cycles are read around the searches only, in random
order within a round. A shape's cost is the extra cost of evaluating it at every leaf of an unchanged tree
(MCTS_VSHADOW), minus the same for a second copy of v1.
"""
import ctypes, json, os, random, statistics, struct, subprocess, sys

path, m1024, m512, nets, shapes, rounds = sys.argv[1:6] + [int(sys.argv[6])]
sims = int(sys.argv[7]) if len(sys.argv) > 7 else 12000
OFF = {"MCTS_SIMD": "avx2", "RUSTDUCK_NO_AVX512": "1", "RUSTDUCK_NO_VNNI": "1", "RUSTDUCK_NO_NNZ_COMPRESS": "1",
       "GLIBC_TUNABLES": "glibc.cpu.hwcaps=-AVX512F,-AVX512VL,-AVX512BW,-AVX512DQ,-AVX512CD"}
FENS = [
    "r1bq1rk1/pppn1ppp/3bpn2/3p4/2PP4/2N1PN2/PPQ2PPP/R1B1KB1R w KQ - 2 8",
    "r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1 b - - 2 15",
    "2r2rk1/1bqnbppp/pp1ppn2/8/2PNP3/1PN1BP2/P2Q2PP/2RR1BK1 w - - 0 15",
    "8/2p5/3p4/KP5r/1R3pk1/4P1p1/5P2/8 w - - 0 1",
    "8/5pk1/6p1/3P4/1p3P2/1P4P1/5K2/8 w - - 0 40",
]
WARM = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
v1 = f"{nets}/v1.mcn"
MIX = {"MCTS_NET": f"{nets}/p1b.mcn", "MCTS_VNET": v1, "MCTS_QMODE": "1", "MCTS_ROOTPUCT": "1", "MCTS_NRESOLVE": "1",
       "MCTS_NNUE_SCALE": "309", "MCTS_CONVERT": "0"}
ALONE = {**MIX, "MCTS_NRESOLVE": "0", "MCTS_VRESOLVE": "1", "MCTS_VALUE": "0"}
FILES = {"v1": (m1024, v1), "A": (m1024, f"{shapes}/A.bin"), "B": (m512, f"{shapes}/B.bin"),
         "C512": (m1024, f"{shapes}/C512.mcn"), "C768": (m1024, f"{shapes}/C768.mcn")}
CONF = {"today": (m1024, MIX), "today again": (m1024, MIX), "alone": (m1024, ALONE)}
for n, (exe, f) in FILES.items():
    CONF["mix+" + n] = (exe, {**MIX, "MCTS_VSHADOW": f})
    CONF["alone+" + n] = (exe, {**ALONE, "MCTS_VSHADOW": f})


def counter(pid, kind, config):
    """perf_event_open, user mode, from exec on; None if this machine has no such event."""
    attr = struct.pack("IIQQQQQ", kind, 112, config, 0, 0, 3, 1 | 1 << 1 | 1 << 5 | 1 << 6 | 1 << 12).ljust(112, b"\0")
    fd = libc.syscall(298, ctypes.create_string_buffer(attr, 112), pid, -1, -1, 0)
    return fd if fd >= 0 else None


def value(fd):
    v, on, ran = struct.unpack("QQQ", os.read(fd, 24))
    assert on == ran, "counters were multiplexed"
    return v


def run(name):
    exe, env = CONF[name]
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(("MCTS_", "RUSTDUCK_"))}, **env, **(OFF if path == "avx2" else {})}
    p = subprocess.Popen(["/bin/sh", "-c", 'read x; exec "$0"', exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
    fds = [counter(p.pid, 0, 0), counter(p.pid, 0, 1), counter(p.pid, 4, 0x2008)]  # cycles, instructions, 512-bit operations (AMD PMCx008)
    p.stdin.write("go\n")
    out = []
    def go(fen, n):
        p.stdin.write(f"position fen {fen}\ngo nodes {n}\n")
        while True:
            l = p.stdout.readline()
            assert l, f"{name}: engine ended"
            if l.startswith("bestmove"):
                return out.append(l.strip())
    go(WARM, 3000)
    a = [value(f) if f is not None else 0 for f in fds]
    for f in FENS:
        go(f, sims)
    b = [value(f) if f is not None else 0 for f in fds]
    p.stdin.write("quit\n"); p.wait()
    for f in fds:
        if f is not None: os.close(f)
    return [(y - x) / (len(FENS) * sims) for x, y in zip(a, b)] + [out]


libc = ctypes.CDLL(None, use_errno=True)
data, moves = {c: [] for c in CONF}, {}
for r in range(rounds):
    for c in random.sample(list(CONF), len(CONF)):
        *x, out = run(c)
        assert moves.setdefault(c.split("+")[0].replace(" again", ""), out) == out, f"{c}: another tree"
        data[c].append(x)


def est(f):
    """All rounds and a 95% bootstrap interval; f(index of rounds) -> number."""
    all_r = list(range(rounds))
    b = sorted(f([random.choice(all_r) for _ in all_r]) for _ in range(2000))
    return f"{f(all_r):.3f} [{b[50]:.3f}, {b[1949]:.3f}]"


def cyc(c, idx):
    """Mean of the faster half of the runs: other load only ever adds cycles. "today" pools its two copies."""
    x = sorted(data[k][i][0] for k in (["today", "today again"] if c == "today*" else [c]) for i in idx)
    return statistics.mean(x[:(len(x) + 1) // 2])


if len(sys.argv) > 8:
    json.dump(data, open(sys.argv[8], "w"))
print(f"{path}: {rounds} rounds, {len(FENS)} positions x {sims} simulations")
for c in CONF:
    print(f"  {c:12s} {cyc(c, range(rounds)):8.0f} cycles, {statistics.median(x[1] for x in data[c]):8.0f} instructions, {statistics.median(x[2] for x in data[c]):8.1f} 512-bit ops per simulation")
print("simulations/s against today:")
print("  control (today again)", est(lambda i: cyc("today", i) / cyc("today again", i)))
print("  v1 alone             ", est(lambda i: cyc("today*", i) / cyc("alone", i)))
for n in list(FILES)[1:]:
    print(f"  {n:5s} in the mix {est(lambda i: cyc('today*', i) / (cyc('today*', i) + cyc('mix+' + n, i) - cyc('mix+v1', i)))}"
          f"   alone {est(lambda i: cyc('today*', i) / (cyc('alone', i) + cyc('alone+' + n, i) - cyc('alone+v1', i)))}")
