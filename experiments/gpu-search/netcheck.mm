// Mean |evaluation| of a net over training records, computed as the search computes it, to compare with the
// trainer's own `eval` of the same file.  usage: netcheck player.dylib net records
#import <Foundation/Foundation.h>
#include <dlfcn.h>
#include "chess.h"

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    void* handle = dlopen(argv[1], RTLD_NOW);
    if (!handle) { puts(dlerror()); return 1; }
    auto count = (int (*)())dlsym(handle, "player_weights");
    auto eval = (int (*)(const Pos*, const short*))dlsym(handle, "player_eval");
    std::vector<short> w(count());
    FILE* f = fopen(argv[2], "rb");
    if (!f || fread(w.data(), 2, w.size(), f) != w.size()) return 1;
    fclose(f);
    FILE* records = fopen(argv[3], "rb");
    unsigned char r[32];
    double sum = 0;
    long n = 0;
    while (records && fread(r, 1, 32, records) == 32) {
        Pos p = {};
        p.ep = 64;
        u64 occ;
        memcpy(&occ, r, 8);
        for (int i = 0; occ; ++i, occ &= occ - 1) {
            int sq = CTZ(occ), nib = (r[8 + i / 2] >> (4 * (i & 1))) & 15;
            p.bb[nib & 7] |= BIT(sq);
            p.col[nib >> 3] |= BIT(sq);
        }
        p.stm = r[27] == 1;
        sum += abs(eval(&p, w.data()));
        ++n;
    }
    printf("%ld positions, mean |eval| %.2f cp\n", n, sum / n);
    return 0;
}
