#!/usr/bin/env python3
"""The staged program of ../gpu-search (rings of games, parts, the net, jobs, tunes, data runs) with the generated steps in the place of the hand-written ones:
patch_staged.py OUT_DIR writes rd_warp_gen.h, warp_gen.h and staged.cu. Each change must be found exactly once, so that a change there does not pass unseen."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); out = sys.argv[1]; src = os.path.join(here, '../gpu-search')
class Text:
    def __init__(s, name): s.name = name; s.t = open(os.path.join(src, name)).read()
    def rep(s, a, b, times=1):
        if s.t.count(a) != times: sys.exit(f'{s.t.count(a)} instead of {times} times in {s.name}: {a}')
        s.t = s.t.replace(a, b)
    def between(s, a, b, new):
        """From a up to b, which stays."""
        if s.t.count(a) != 1: sys.exit(f'{s.t.count(a)} instead of 1 times in {s.name}: {a}')
        i = s.t.index(a); s.t = s.t[:i] + new + s.t[s.t.index(b, i):]
    def write(s, name): open(os.path.join(out, name), 'w').write(s.t)
w = Text('port/rd_warp.h')
w.between('struct Room {\n', '#ifndef W_MGROUPS', '''}
#include "rt.h"
#include "rules_staged.h"
#define PH_COUNT GEN_STATES
#undef W_STEP_NAMES
#define W_STEP_NAMES GEN_NAMES
namespace rg {
''')
w.between('W_CONST u8 w_part[PH_COUNT] = {', '// Games waiting for a part, by number + 1.', 'W_CONST u8 w_part[GEN_STATES] = GEN_PARTS;\n')
w.rep('template <int N, class G>\n__device__ inline u64 w_probe(', '#define GEN_TABLES 1\ntemplate <int N, class G>\n__device__ inline u64 w_probe(')
w.rep('W_RARE int w_see(const BPos& p, u32 m) { return see(p, m); }\n', '''W_RARE int w_see(const BPos& p, u32 m) { return see(p, m); }
}
#include "rt_warp.h"
namespace rg {
''')
w.between('// ---- calls ----\n', 'W_RARE int w_see(', '')
w.between('__host__ __device__ constexpr int w_part_of(int phase) {', '#ifdef RG_MATCH\n__device__ inline size_t w_cache_of',
          '__host__ __device__ constexpr int w_part_of(int phase) { return GEN_IS_NET(phase) ? W_NET : GEN_IS_MOVES(phase) ? W_MOVES : W_WALK; }\n')
w.rep('template <int PART, int N>\n__device__ inline void warp_play(', '#define W_AT(p) (phase == (p) && !finished && !stop)\n#define GEN_RARE\n#include "rules_staged.h"\ntemplate <int PART, int N>\n__device__ inline void warp_play(')
w.rep('    Frame& f = room.f;\n', '    Regs& V = room.v;\n')
w.rep('sizeof(Frame) % 16 == 0', 'sizeof(GenFrame) % 16 == 0 && sizeof(GenFrame) <= sizeof(Frame)')
w.rep('                room.fp = L->fp; room.phase = L->phase; room.ret = L->ret; room.nodes = L->nodes;\n',
      '                room.fp = 0; room.phase = GEN_FIRST; room.ret = 0; room.nodes = L->nodes; room.put = 0;\n                V.base = V.tbase = 0; V.ply = V.up = 0; GEN_BEGIN(V, L)\n')
w.rep('                w_pop<N>(L, room.fp, L->F[room.fp].ply, f, cur, lane);\n', '                cur = L->P[0];\n')
w.rep('        bool finished = false, stop = false;\n', '        bool finished = false, stop = false;\n        Wt<N, StepCfg> X = {L, g, w, par, room, fp, nodes, finished, moves, lane};\n#define W_AT(p) (phase == (p) && !finished && !stop)\n')
w.between('        // The steps stand in the order a search usually takes them', '        if (!finished && !stop && (PART < 0', '#define GEN_STEPS\n#include "rules_staged.h"\n')
w.rep('#undef W_ON\n#undef W_WANT\n', '#undef W_AT\n')
w.rep('ply = R->f.ply', 'ply = R->v.ply')
w.rep('R->value = v; R->phase = after;', 'R->value = R->ret = v; R->phase = after;')
w.rep('W_VISIT(PH_EVALWAIT)', 'W_VISIT(S_WAIT)')
w.write('rd_warp_gen.h')
k = Text('cuda/warp.h'); k.rep('#include "../port/rd_warp.h"', '#include "rd_warp_gen.h"')
k.rep('    if (part == PART_ALL) { warp_play<-1, 32>', '    if (false) { warp_play<-1, 32>')
k.write('warp_gen.h')
p = Text('cuda/rdsearch.cu'); p.rep('#include "warp.h"', '#include "warp_gen.h"')
p.rep('PH_ENTER', 'S_op_enter')
if 'k < 23 ? name[k] : "store"' in p.t: p.rep('k < 23 ? name[k] : "store"', 'gen_name[k]'); p.rep('        for (int k = 0; k < PH_COUNT; k++) if (c[2 * k + 1]) printf(', '        static const char* gen_name[] = GEN_NAMES;\n        for (int k = 0; k < PH_COUNT; k++) if (c[2 * k + 1]) printf(')
p.write('staged.cu')
