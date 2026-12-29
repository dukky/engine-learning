// Nets of the same shape as the shipped one (1,536 wide, 32-32-1 head) with other king layouts and 16-bit
// feature rows, for net-against-net matches (rdsearch.cu built with -DNF_GENERAL).
// A layout is a table: which selector a side's king table comes from (by the non-pawn material it faces, split by
// a faced queen, or by the number of pieces), then the block of each king square.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ng {
struct Layout {
    uint8_t side[2][104];    // [faces a queen][faced material, N = B = 3, R = 5, Q = 9]: selector
    uint8_t count[40];       // by all pieces: added to the selector
    uint8_t block[8][64];    // [selector][king square from its side's view]
    int blocks;
};
inline void fill_half(uint8_t* t, const int (&half)[32], int first = 0) {
    for (int i = 0; i < 32; i++) t[i / 4 * 8 + i % 4] = t[i / 4 * 8 + 7 - i % 4] = (uint8_t)(first + half[i]);
}
inline bool make_layout(const std::string& name, Layout& l) {
    memset(&l, 0, sizeof l);
    if (!name.empty() && name[0] == '@') {  // @FILE: numbers apart by blanks, # to the end of a line is a remark: blocks; 208 of `side`; 40 of `count`; 64 of `block` a selector
        FILE* f = fopen(name.c_str() + 1, "r");
        std::vector<int> v;
        for (int c = 0; f && (c = fgetc(f)) != EOF;) {
            if (c == '#') { while (c != '\n' && c != EOF) c = fgetc(f); continue; }
            if (c < '0' || c > '9') continue;
            int x = 0;
            for (; c >= '0' && c <= '9'; c = fgetc(f)) x = x * 10 + c - '0';
            v.push_back(x);
        }
        if (f) fclose(f);
        if (v.size() < 1 + 208 + 40 + 64 || (v.size() - 249) % 64 || v.size() > 249 + 512) return false;
        l.blocks = v[0];
        for (size_t i = 1; i < v.size(); i++) (i < 209 ? &l.side[0][0] : i < 249 ? l.count - 208 : &l.block[0][0] - 248)[i - 1] = (uint8_t)v[i];
        const int selectors = (int)(v.size() - 249) / 64;
        for (int a = 0; a < 208; a++) for (int c = 0; c < 40; c++) if ((&l.side[0][0])[a] + l.count[c] >= selectors) return false;
        for (int i = 0; i < selectors * 64; i++) if ((&l.block[0][0])[i] >= l.blocks) return false;
        return l.blocks > 0;
    }
    static const int kb16[32] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15};
    int kb32[32];
    for (int i = 0; i < 32; i++) kb32[i] = i;
    auto side = [&](int queen, int from, int sel) { for (int n = from; n < 104; n++) l.side[queen][n] = (uint8_t)sel; };
    if (name == "kb16") { fill_half(l.block[0], kb16); l.blocks = 16; return true; }
    if (name == "kb32") { fill_half(l.block[0], kb32); l.blocks = 32; return true; }
    if (name == "e2" || name == "e4") {
        const int bands = name == "e2" ? 2 : 4;
        for (int b = 0; b < bands; b++) fill_half(l.block[b], kb16, 16 * b);
        for (int c = 0; c < 40; c++) { int b = (c < 2 ? 0 : c - 2) * bands / 32; l.count[c] = (uint8_t)(b < bands ? b : bands - 1); }
        l.blocks = 16 * bands;
        return true;
    }
    if (name == "s4") {
        for (int b = 0; b < 4; b++) fill_half(l.block[b], kb16, 16 * b);
        for (int q = 0; q < 2; q++) { side(q, 0, 0); side(q, 7, 1); side(q, 16, 2); side(q, 28, 3); }
        l.blocks = 64;
        return true;
    }
    if (name == "q4") {
        for (int b = 0; b < 4; b++) fill_half(l.block[b], kb16, 16 * b);
        side(0, 0, 0); side(0, 8, 1); side(1, 0, 2); side(1, 28, 3);
        l.blocks = 64;
        return true;
    }
    if (name == "l5") {
        static const int b1[32] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14};
        static const int b2[32] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12};
        static const int b3[32] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10};
        static const int b4[32] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8};
        fill_half(l.block[0], kb16); fill_half(l.block[1], b1, 16); fill_half(l.block[2], b2, 31); fill_half(l.block[3], b3, 44); fill_half(l.block[4], b4, 55);
        for (int q = 0; q < 2; q++) { side(q, 0, 0); side(q, 5, 1); side(q, 7, 2); side(q, 10, 3); side(q, 16, 4); }
        l.blocks = 64;
        return true;
    }
    if (name == "a") {
        static const int n0[32] = {0, 1, 2, 2, 0, 3, 4, 5, 6, 7, 8, 9, 6, 10, 11, 12, 6, 10, 13, 13, 6, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15};
        static const int n1[32] = {0, 1, 2, 2, 0, 3, 4, 5, 6, 7, 8, 9, 6, 10, 10, 11, 6, 12, 12, 11, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14};
        static const int n2[32] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14};
        static const int q0[32] = {0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8};
        static const int q1[32] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8};
        fill_half(l.block[0], n0); fill_half(l.block[1], n1, 16); fill_half(l.block[2], n2, 31); fill_half(l.block[3], q0, 46); fill_half(l.block[4], q1, 55);
        side(0, 0, 0); side(0, 5, 1); side(0, 8, 2); side(1, 0, 3); side(1, 28, 4);
        l.blocks = 64;
        return true;
    }
    return false;
}

// A net file with 16-bit feature weights (the trainer's), or the shipped 8-bit form. The first small layer may be 16 wide
// instead of 32: it is then filled up with neurons that never fire. "+skip" after the layout: a net without a linear
// output, whose last neuron of that layer goes straight to the result (nnue_head.rs, SKIP).
struct HostNet {
    Layout lay;
    bool skip = false;
    int skip_from = -1;  // the neuron that goes straight to the result
    bool wide;
    int shift = 0;
    std::vector<int16_t> rows16, ft_b, out_w;
    std::vector<int8_t> rows8, w1;
    std::vector<float> tail;
    int16_t out_b[rn::OUT];
    double out_scale[rn::OUT];  // the 8-bit form can hold output weights at a scale of their own
    std::vector<uint8_t> rel;   // the relations' rows, header and all: a second file after a comma, NET,ROWS (cuda/net_card.h)
#ifdef NW_GEN
    // A net of the shape in net_shape.h. The rows of relations stand in a file of their own (NET,ROWS) or behind the net; bytes with a header or words.
    HostNet(const std::string& paths, const std::string& layout) {
        const auto fail = [&](const std::string& why) { fprintf(stderr, "%s is not a net like %s: %s\n", paths.c_str(), shape::NAME, why.c_str()); exit(1); };
        const auto read = [&](const std::string& path) {
            std::vector<uint8_t> v;
            FILE* f = fopen(path.c_str(), "rb");
            uint8_t buffer[65536];
            for (size_t n; f && (n = fread(buffer, 1, sizeof buffer, f)) > 0;) v.insert(v.end(), buffer, buffer + n);
            if (f) fclose(f);
            if (v.empty()) fail("cannot read " + path);
            return v;
        };
        skip = layout.size() > 5 && layout.compare(layout.size() - 5, 5, "+skip") == 0;  // not needed here: the shape says it
        if (!make_layout(skip ? layout.substr(0, layout.size() - 5) : layout, lay)) fail("unknown king map " + layout);
        if (lay.blocks != shape::BLOCKS) fail("another number of king blocks");
        const size_t comma = paths.find(',');
        std::vector<uint8_t> file = read(paths.substr(0, comma));
        constexpr int F = shape::FIRST, S = shape::SECOND;
        const size_t n = (size_t)lay.blocks * 768 * rn::H, words = rn::H + rn::OUT * (size_t)(2 * rn::H + 1 + F * rn::H + F + F * S + S + S + 1);
        wide = shape::PIECE_BYTES == 2;
        const size_t start = wide ? 0 : 8, end = start + n * shape::PIECE_BYTES + words * 2;
        if (file.size() < end) fail("too short");
        if (comma != std::string::npos) rel = read(paths.substr(comma + 1)); else rel.assign(file.begin() + end, file.end());
        if (comma != std::string::npos && file.size() != end) fail("another size");
        const size_t cells = 75040 * (size_t)shape::REL_COLUMNS;
        if (rel.size() != (cells ? cells * shape::REL_BYTES + (shape::REL_BYTES == 1 ? 16 : 0) : 0)) fail("rows of relations of another size");
        if (cells && shape::REL_BYTES == 1) {
            if (memcmp(rel.data(), "RDRL", 4) || rel[6] + 256u * rel[7] != shape::REL_COLUMNS) fail("no header of relations");
            rel.erase(rel.begin(), rel.begin() + 16);
        } else if (cells) {
            const int16_t* const v = (const int16_t*)rel.data();
            for (size_t i = 0; i < cells; i++) if (v[i] < -128 || v[i] > 127) fail("a relation's weight does not fit a byte, and the card has no other form for them");
            for (size_t i = 0; i < cells; i++) rel[i] = (uint8_t)v[i];
            rel.resize(cells);
        }
        for (double& x : out_scale) x = 1.0;
        if (wide) rows16.assign((const int16_t*)file.data(), (const int16_t*)file.data() + n);
        else {
            if (memcmp(file.data(), "RDN8", 4) || file[7] || file[4] > 7) fail("no header of byte rows");
            shift = file[4];
            if (shift != shape::SHIFT) fail("its rows are shifted otherwise");
            for (int b = 0; b < rn::OUT; b++) out_scale[b] = 1.0 / (1u << (((file[5] | file[6] << 8) >> (2 * b)) & 3));
            rows8.assign((const int8_t*)file.data() + 8, (const int8_t*)file.data() + 8 + n);
        }
        const std::vector<int16_t> rest((const int16_t*)(file.data() + end) - words, (const int16_t*)(file.data() + end));
        const int16_t* p = rest.data();
        ft_b.assign(p, p + rn::H); p += rn::H;
        out_w.assign(p, p + rn::OUT * 2 * rn::H); p += rn::OUT * 2 * rn::H;
        for (int b = 0; b < rn::OUT; b++) out_b[b] = *p++;
        if (!shape::LINEAR) std::fill(out_w.begin(), out_w.end(), (int16_t)0);
        for (int b = 0; b < rn::OUT; b++) {  // both small layers are filled up to 32 with neurons that never fire
            for (int i = 0; i < F * rn::H; i++) {
                const int v = *p++, w = (v + (v >= 0 ? 1 : -1) * (shape::W1_STEP / 2)) / shape::W1_STEP;
                w1.push_back((int8_t)(w < -shape::W1_LIMIT ? -shape::W1_LIMIT : w > shape::W1_LIMIT ? shape::W1_LIMIT : w));
            }
            w1.insert(w1.end(), (size_t)(rn::H1 - F) * rn::H, 0);
            const size_t at = tail.size();
            tail.resize(at + rn::TAIL, 0.0f);
            float* const t = &tail[at];
            for (int k = 0; k < F; k++) t[k] = (float)*p++ / shape::FIXED1;
            for (int m = 0; m < S; m++) for (int k = 0; k < F; k++) { const float v = (float)*p++ / shape::FIXED2; if (!shape::STRAIGHT || k != F - 1) t[rn::H1 + k * rn::H2 + m] = v; }
            for (int part = 0; part < 2; part++) for (int m = 0; m < S; m++) t[rn::H1 + rn::H1 * rn::H2 + part * rn::H2 + m] = (float)*p++ / shape::FIXED2;
            t[rn::TAIL - 1] = (float)*p++ / shape::FIXED2;
        }
        skip_from = shape::STRAIGHT ? F - 1 : -1;
    }
#else
    HostNet(const std::string& paths, const std::string& layout) {
        const size_t comma = paths.find(',');
        const std::string path = paths.substr(0, comma);
        if (comma != std::string::npos) {
            FILE* f = fopen(paths.c_str() + comma + 1, "rb");
            uint8_t buffer[65536];
            for (size_t n; f && (n = fread(buffer, 1, sizeof buffer, f)) > 0;) rel.insert(rel.end(), buffer, buffer + n);
            if (f) fclose(f);
            if (rel.empty()) { fprintf(stderr, "cannot read the rows in %s\n", paths.c_str()); exit(1); }
        }
        for (double& x : out_scale) x = 1.0;
        skip = layout.size() > 5 && layout.compare(layout.size() - 5, 5, "+skip") == 0;
        if (!make_layout(skip ? layout.substr(0, layout.size() - 5) : layout, lay)) { fprintf(stderr, "unknown layout %s\n", layout.c_str()); exit(1); }
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
        fseek(f, 0, SEEK_END);
        const long size = ftell(f);
        rewind(f);
        const size_t n = (size_t)lay.blocks * 768 * rn::H;
        const size_t fixed = rn::H + rn::OUT * (2 * rn::H + 1);
        auto head_words = [](int h1) { return (size_t)(h1 * rn::H + h1 + h1 * rn::H2 + rn::H2 + rn::H2 + 1) * rn::OUT; };
        int h1 = rn::H1;
        for (int half : {rn::H1, rn::H1 / 2}) {
            const size_t w = fixed + head_words(half);
            if (size == (long)((n + w) * 2) || size == (long)(8 + n + w * 2)) h1 = half;
        }
        const size_t words = fixed + head_words(h1);
        bool ok = false;
        wide = size == (long)((n + words) * 2);
        if (wide) { rows16.resize(n); ok = fread(rows16.data(), 2, n, f) == n; }
        else if (size == (long)(8 + n + words * 2)) {
            uint8_t head[8];
            rows8.resize(n);
            ok = fread(head, 1, 8, f) == 8 && !head[7] && head[4] <= 7 && fread(rows8.data(), 1, n, f) == n;
            shift = head[4];
            for (int b = 0; b < rn::OUT; b++) out_scale[b] = 1.0 / (1u << (((head[5] | head[6] << 8) >> (2 * b)) & 3));
        }
        std::vector<int16_t> rest(words);
        ok = ok && fread(rest.data(), 2, words, f) == words;
        fclose(f);
        if (!ok) { fprintf(stderr, "%s is not a net of layout %s\n", path.c_str(), layout.c_str()); exit(1); }
        const int16_t* p = rest.data();
        ft_b.assign(p, p + rn::H); p += rn::H;
        out_w.assign(p, p + rn::OUT * 2 * rn::H); p += rn::OUT * 2 * rn::H;
        for (int b = 0; b < rn::OUT; b++) out_b[b] = *p++;
        if (skip) std::fill(out_w.begin(), out_w.end(), (int16_t)0);  // the engine does not look at them
        for (int b = 0; b < rn::OUT; b++) {  // as rn::HostNet reads the head
            for (int i = 0; i < h1 * rn::H; i++) {
                int v = *p++, w = (v + (v >= 0 ? 64 : -64)) / 128;
                w1.push_back((int8_t)(w < -127 ? -127 : w > 127 ? 127 : w));
            }
            w1.insert(w1.end(), (size_t)(rn::H1 - h1) * rn::H, 0);
            for (int k = 0; k < h1; k++) tail.push_back((float)*p++ / 8192.0f);
            tail.insert(tail.end(), rn::H1 - h1, 0.0f);
            std::vector<float> w2(rn::H1 * rn::H2, 0.0f);
            for (int m = 0; m < rn::H2; m++) for (int k = 0; k < h1; k++) { const float v = (float)*p++ / 8192.0f; if (!skip || k != h1 - 1) w2[k * rn::H2 + m] = v; }
            tail.insert(tail.end(), w2.begin(), w2.end());
            for (int i = 0; i < rn::H2 + rn::H2 + 1; i++) tail.push_back((float)*p++ / 8192.0f);
        }
        if (skip) skip_from = h1 - 1;
    }
#endif
};
}  // namespace ng
