#!/usr/bin/env python3
"""The games' program of ../gpu-search (cuda/rdsearch.cu: jobs, launches, the net's kernel, games) with the generated search in the place of the
hand-written step. usage: patch_program.py OUT.cu      Each change must be found exactly once, so that a change there does not pass unseen."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
t = open(os.path.join(here, '../gpu-search/cuda/rdsearch.cu')).read()
def rep(a, b, times=1):
    global t
    if t.count(a) != times: sys.exit(f'{t.count(a)} instead of {times} times in rdsearch.cu: {a}')
    t = t.replace(a, b)
rep('#define RG_PROF 27\n', '#include "rules_names.h"\n#define RG_PROF (GEN_MARKS + 1)\n')
rep('#include "../port/rd_lane.h"\n', '''#include "../port/rd_lane.h"
#include "rt.h"
#include "rules_sm.h"
#define GEN_RULES "rules_sm.h"
#include "step.h"
#define HOT GEN_HOT
''')
rep('#include "../port/rd_net.h"\n', '''#include "../port/rd_net.h"
#ifdef GPU_EMU
#include "plainnet.h"
static ng::HostNet* gen_host;
#endif
''')
rep('hot_store(hot_of(hot_all, thread_of(jobs[j].lane)), L->F[0], L->P[0], L->fp, L->phase, L->ret, L->nodes);', 'gen_begin(hot_of(hot_all, thread_of(jobs[j].lane)), L);')
rep('hot_store(hot_of(hot_all, thread_of(id)), lanes[id].F[0], lanes[id].P[0], 0, PH_COUNT, 0, 0);', 'gen_idle(hot_of(hot_all, thread_of(id)), lanes + id);')
rep('lane_step(L, g, RG_TABLE_OF(g, w), w, budget, allow, hot_of', 'gen_step(L, g, RG_TABLE_OF(g, w), w, budget, allow, hot_of')
rep('    if (L->state != 1) return;\n    const int end = lane_step(L, g, RG_TABLE_OF(g, w), w, budget, allow);\n', '    const int end = 0;\n')
rep('            LAUNCH(update_k, count * 32, lanes, ctr, net, acc, list);\n            LAUNCH(eval_k, count * 32, lanes, ctr, net, acc, list, (EvalPair*)(tables + EVALS_AT), EVALS_STRIDE, g.eval_mask);\n',
    '''            for (u32 i = 0; i < ctr[C_SERVE]; i++) {  // the stand-in's net, on the host
                Lane* L = lanes + list[i]; const BPos& q = L->P[L->rq_ply];
                eval_store((EvalPair*)(tables + EVALS_AT) + (size_t)list[i] * EVALS_STRIDE, g.eval_mask, q.key, plain_net(*gen_host, q)); L->rq = 0;
            }
''')
rep('    rn::HostNet host(net_path.c_str());\n', '    static struct { rn::Net net; } host; gen_host = new ng::HostNet(net_path, "a+skip");\n')
a = t.index('        static const char* name[RG_PROF] = {'); b = t.index('\n', a)
t = t[:a] + '        static const char* name[RG_PROF] = {"load", GEN_ORDER};' + t[b:]
open(sys.argv[1], 'w').write(t)
