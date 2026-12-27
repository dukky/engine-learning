// Writes a king layout that cuda/netgen.h knows by name as a file for --net NET:@FILE; change the numbers there for a new one.  layoutfile NAME > FILE
#include "../cuda/../port/rd_net.h"
#include "../cuda/netgen.h"
int main(int argc, char** argv) {
    ng::Layout l;
    if (argc < 2 || !ng::make_layout(argv[1], l)) return 1;
    int most = 0;
    printf("# %s\n%d  # blocks of 768 rows\n# selector by the material a side faces (N, B 3, R 5, Q 9), 0-103: first without a queen among it, then with one\n", argv[1], l.blocks);
    for (int q = 0; q < 2; q++) { for (int i = 0; i < 104; i++) { printf("%d ", l.side[q][i]); most = std::max(most, (int)l.side[q][i]); } printf("\n"); }
    int more = 0;
    printf("# added to the selector, by the number of all pieces, 0-39\n");
    for (int i = 0; i < 40; i++) { printf("%d ", l.count[i]); more = std::max(more, (int)l.count[i]); }
    for (int s = 0; s <= most + more; s++) { printf("\n# selector %d: block by king square, a1 to h8 from its side's view (files e to h are mirrored)\n", s); for (int i = 0; i < 64; i++) printf("%d%s", l.block[s][i], i % 8 == 7 ? "\n" : " "); }
}
