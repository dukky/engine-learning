// What the programs that run many lanes share on the host, whatever the card: a clock, threads for a loop, a player's options.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <time.h>
#include <vector>
using namespace rg;

// steady_clock can run fast under WSL (2% on 24 December); the raw clock was right.
struct RawClock {
    typedef std::chrono::nanoseconds duration;
    typedef duration::rep rep;
    typedef duration::period period;
    typedef std::chrono::time_point<RawClock> time_point;
    static time_point now() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return time_point(duration(t.tv_sec * 1000000000ll + t.tv_nsec)); }
};
static double seconds_since(RawClock::time_point t) {
    return std::chrono::duration<double>(RawClock::now() - t).count();
}

// Threads that share a loop over the results of a chunk. What an item does may depend on the item alone.
struct Crew {
    std::vector<std::thread> hands;
    std::mutex m;
    std::condition_variable wake, ended;
    std::function<void(int)> body;
    std::atomic<int> next{0};
    int total = 0, left = 0;
    unsigned job = 0;
    bool stop = false;
    explicit Crew(int threads) {
        for (int t = 1; t < threads; t++)
            hands.emplace_back([this] {
                for (unsigned seen = 0;;) {
                    std::unique_lock<std::mutex> l(m);
                    wake.wait(l, [&] { return stop || job != seen; });
                    if (stop) return;
                    seen = job;
                    l.unlock();
                    work();
                    l.lock();
                    if (!--left) ended.notify_one();
                }
            });
    }
    ~Crew() {
        { std::lock_guard<std::mutex> l(m); stop = true; }
        wake.notify_all();
        for (auto& h : hands) h.join();
    }
    void work() { for (int i; (i = next.fetch_add(32)) < total;) for (int k = i; k < i + 32 && k < total; k++) body(k); }
    template <class F>
    void each(int n, F&& f) {
        if (hands.empty() || n < 64) { for (int i = 0; i < n; i++) f(i); return; }
        { std::lock_guard<std::mutex> l(m); body = std::ref(f); total = n; next = 0; left = (int)hands.size(); job++; }
        wake.notify_all();
        work();
        std::unique_lock<std::mutex> l(m);
        ended.wait(l, [&] { return !left; });
    }
};

// A player: the search's tables and features, its nodes a move and what it keeps between moves.
struct Player {
    Cfg g = {};
    int keep = 0;
    u32 nodes = 0;
    std::string text;
    Player() { g.far_depth = 3; g.eval_bits = 11; g.tt_bits = 9; g.cont_bits = 0; g.corr_bits = 10; g.counter = g.capture = g.threat = g.singular = g.probcut = 1; }
    bool set(const std::string& spec) {
        text += (text.empty() ? "" : " ") + spec;
        size_t at = 0;
        while (at < spec.size()) {
            size_t end = std::min(spec.find(' ', at), spec.size()), eq = spec.find('=', at);
            std::string k = spec.substr(at, end - at);
            at = end + 1;
            if (k == "full") { g.tt_bits = 18; g.cont_bits = -1; g.corr_bits = 14; continue; }
            if (eq == std::string::npos || eq > end) return false;
            int v = std::stoi(k.substr(k.find('=') + 1));
            k = k.substr(0, k.find('='));
            if (k == "tt") g.tt_bits = v; else if (k == "tt8") g.tt8 = v; else if (k == "eval") g.eval_bits = v; else if (k == "cont") g.cont_bits = v; else if (k == "corr") g.corr_bits = v;
            else if (k == "counter") g.counter = v; else if (k == "capture") g.capture = v; else if (k == "threat") g.threat = v;
            else if (k == "singular") g.singular = v; else if (k == "probcut") g.probcut = v; else if (k == "keep") keep = v;
            else if (k == "nodes") nodes = v; else if (k == "soft") g.soft_limit = v; else if (k == "rule") g.soft_rule = v; else if (k == "far") g.far_sets = v; else if (k == "fardepth") g.far_depth = v;
            else if (k == "lazy") g.lazy = v; else if (k == "qcap") g.qcap = v; else if (k == "see") g.see = v; else return false;
        }
        return true;
    }
};

