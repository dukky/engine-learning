// The constants a tune moves: option names, start values, ranges and SPSA steps as in the engine's own list for the CPU tune
// (branch spsa-1225-main, tune/ob-joint-1225.txt), without the three of time management; start values of release 1.1. Order: rg::P_*.
#pragma once
// LmrFull1024 is held at 0, as in 1.1 (its place stays, for older files of 16 numbers a line).
struct TuneParam { const char* name; int start, low, high; double c_end, r_end; };
static const TuneParam TUNE[] = {
    {"AspirationWindow", 20, 10, 50, 4, 0.002}, {"LmrCutNode1024", 2240, 512, 4096, 350, 0.002}, {"LmrPriority1024", 1016, 0, 2048, 250, 0.002},
    {"NmpBase1024", 4704, 2048, 7000, 700, 0.002}, {"ReverseFutilityMarginD2", 94, 20, 200, 22, 0.002}, {"ReverseFutilityMarginD3", 235, 100, 450, 45, 0.002},
    {"FutilityMarginD1", 74, 20, 160, 15, 0.002}, {"SeeQuietMargin", 16, 6, 45, 4, 0.002}, {"SeMarginPerDepth16", 29, 10, 80, 7, 0.002},
    {"TtPvLmr1024", 1104, 0, 2048, 250, 0.002}, {"LmrFull1024", 0, 0, 0, 0, 0}, {"MarginFullPct", -8, -60, 60, 15, 0.002},
    {"LmrChildEval1024", 1168, 0, 2048, 220, 0.002}, {"LmrExtra1024", 1112, 0, 2048, 230, 0.002}, {"LmrTableDiv", 1920, 1400, 2800, 200, 0.002},
    {"LmrTableBase", -250, -900, 400, 80, 0.002}, {"SeDoubleMargin", 44, 0, 250, 24, 0.002}};  // the last is not in that list: added with main ca0e1d1e
constexpr int TUNED = sizeof TUNE / sizeof *TUNE;
