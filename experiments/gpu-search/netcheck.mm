// Mean |evaluation| and loss of a net over training records, computed as the search computes it, to compare
// with the trainer's own `eval` of the same file.  usage: netcheck player.dylib net records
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
    double sum = 0, loss = 0;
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
        int value = eval(&p, w.data());
        sum += abs(value);
        // the trainer's target, from the side to move's view (records store White's)
        short score;
        memcpy(&score, r + 24, 2);
        double wdl = r[26] / 2.0, sc = score;
        if (p.stm) wdl = 1 - wdl, sc = -sc;
        double target = 0.5 * wdl + 0.5 / (1 + exp(-sc / 400)), out = 1 / (1 + exp(-value / 400.0));
        loss += (out - target) * (out - target);
        ++n;
    }
    printf("%ld positions, mean |eval| %.2f cp, loss %.6f\n", n, sum / n, loss / n);
    return 0;
}
