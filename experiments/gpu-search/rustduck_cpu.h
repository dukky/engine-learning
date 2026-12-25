// Runtime adapter for the pinned Rustduck library. No Metal code depends on it.
#pragma once
#include <dlfcn.h>
#include <stdexcept>

static std::string fen_of(const Pos& pos) {
    std::string fen;
    for (int rank = 7; rank >= 0; --rank) {
        int empty = 0;
        for (int file = 0; file < 8; ++file) {
            int sq = rank * 8 + file;
            int piece = piece_at(pos, sq);
            if (piece == NOPIECE) { ++empty; continue; }
            if (empty) { fen += char('0' + empty); empty = 0; }
            fen += "PNBRQKpnbrqk"[piece + ((pos.col[1] & BIT(sq)) ? 6 : 0)];
        }
        if (empty) fen += char('0' + empty);
        if (rank) fen += '/';
    }
    fen += pos.stm ? " b " : " w ";
    if (!pos.castle) fen += '-';
    for (int i = 0; i < 4; ++i) if (pos.castle & (1 << i)) fen += "KQkq"[i];
    fen += ' ';
    if (pos.ep == 64) fen += '-';
    else {
        fen += char('a' + (pos.ep & 7));
        fen += char('1' + (pos.ep >> 3));
    }
    return fen + " " + std::to_string(pos.hm) + " 1";
}

struct SearchResult { u32 move; int score; u32 nodes; int depth; };

class RustduckApi {
    void* handle;

    template <class Fn>
    Fn symbol(const char* name) const {
        void* addr = dlsym(handle, name);
        if (!addr) throw std::runtime_error(std::string("Rustduck bridge: missing ") + name);
        return reinterpret_cast<Fn>(addr);
    }

public:
    void* (*eval_new)();
    void (*eval_free)(void*);
    void (*eval_reset)(void*, const char*);
    void (*eval_push)(void*, u16);
    void (*eval_pop)(void*);
    void (*eval_push_null)(void*);
    void (*eval_pop_null)(void*);
    int (*eval_score)(const void*);
    int (*eval_check)(const void*, const char*);
    void* (*full_new)(u32);
    void (*full_free)(void*);
    void (*full_reset)(void*, const char*);
    void (*full_play)(void*, u16);
    SearchResult (*full_go)(void*, u32, int);
    SearchResult (*full_clock)(void*, long long, long long, long long, long long, int) = nullptr;  // only in the library of gamemem/
    void (*clock_limits)(unsigned long long, unsigned long long, unsigned long long, unsigned long long, unsigned long long, int, unsigned long long*) = nullptr;
    void (*full_option)(void*, const char*, int) = nullptr;  // missing in older libraries

    explicit RustduckApi(const char* path) : handle(dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
        if (!handle) throw std::runtime_error(std::string("Rustduck bridge: ") + dlerror());
        try {
            eval_new = symbol<decltype(eval_new)>("rd_eval_new");
            eval_free = symbol<decltype(eval_free)>("rd_eval_free");
            eval_reset = symbol<decltype(eval_reset)>("rd_eval_reset");
            eval_push = symbol<decltype(eval_push)>("rd_eval_push");
            eval_pop = symbol<decltype(eval_pop)>("rd_eval_pop");
            eval_push_null = symbol<decltype(eval_push_null)>("rd_eval_push_null");
            eval_pop_null = symbol<decltype(eval_pop_null)>("rd_eval_pop_null");
            eval_score = symbol<decltype(eval_score)>("rd_eval_score");
            eval_check = symbol<decltype(eval_check)>("rd_eval_check");
            full_new = symbol<decltype(full_new)>("rd_full_new");
            full_free = symbol<decltype(full_free)>("rd_full_free");
            full_reset = symbol<decltype(full_reset)>("rd_full_reset");
            full_play = symbol<decltype(full_play)>("rd_full_play");
            full_go = symbol<decltype(full_go)>("rd_full_go");
            full_option = reinterpret_cast<decltype(full_option)>(dlsym(handle, "rd_full_option"));
            full_clock = reinterpret_cast<decltype(full_clock)>(dlsym(handle, "rd_full_clock"));
            clock_limits = reinterpret_cast<decltype(clock_limits)>(dlsym(handle, "rd_clock_limits"));
        } catch (...) {
            dlclose(handle);
            throw;
        }
    }
    ~RustduckApi() { dlclose(handle); }
    RustduckApi(const RustduckApi&) = delete;
    RustduckApi& operator=(const RustduckApi&) = delete;
};

class CpuEval {
    const RustduckApi& api;
    void* ctx;
    bool verify;
public:
    explicit CpuEval(const RustduckApi& api, bool verify = false) : api(api), ctx(api.eval_new()), verify(verify) {}
    ~CpuEval() { api.eval_free(ctx); }
    CpuEval(const CpuEval&) = delete;
    CpuEval& operator=(const CpuEval&) = delete;
    void reset(const Pos& p) { api.eval_reset(ctx, fen_of(p).c_str()); }
    void check(const Pos& p) const {
        if (verify && !api.eval_check(ctx, fen_of(p).c_str()))
            throw std::runtime_error("Rustduck incremental evaluator differs from fresh FEN: " + fen_of(p));
    }
    void push(u16 move, const Pos& child) { api.eval_push(ctx, move); check(child); }
    void pop(const Pos& parent) { api.eval_pop(ctx); check(parent); }
    void push_null() { api.eval_push_null(ctx); }
    void pop_null() { api.eval_pop_null(ctx); }
    int score() const { return api.eval_score(ctx); }
};

class FullRustduck {
    const RustduckApi& api;
    void* ctx;
public:
    FullRustduck(const RustduckApi& api, u32 hash_mb) : api(api), ctx(api.full_new(hash_mb)) {}
    ~FullRustduck() { api.full_free(ctx); }
    FullRustduck(const FullRustduck&) = delete;
    FullRustduck& operator=(const FullRustduck&) = delete;
    void reset(const Pos& p) { api.full_reset(ctx, fen_of(p).c_str()); }
    void reset(const std::string& fen) { api.full_reset(ctx, fen.c_str()); }
    void play(u16 move) { api.full_play(ctx, move); }
    void option(const char* name, int value) { api.full_option(ctx, name, value); }
    SearchResult go(u32 nodes, int depth) { return api.full_go(ctx, nodes, depth); }
    SearchResult clock(long long own, long long inc, long long other, long long other_inc, int depth) { return api.full_clock(ctx, own, inc, other, other_inc, depth); }
};
