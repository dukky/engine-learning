// Part of cuda/rdsearch.cu when built with -DLABEL_SERVER: scores positions for another program. It reads a count and
// that many boards from the pipe LABEL_IN and answers each with a score and a move in LABEL_OUT; a count of 0 ends it.
// Every position gets a search of its own from empty tables, `--nodes` long.
static bool all_read(FILE* f, void* p, size_t n) { return fread(p, 1, n, f) == n; }
static int label_server(Device& dev, int lanes) {
    FILE *in = fopen(getenv("LABEL_IN"), "rb"), *out = fopen(getenv("LABEL_OUT"), "wb");
    if (!in || !out) return 1;
    std::vector<BPos> todo;
    std::vector<int> answer, owner(lanes, -1);
    std::vector<Done> done;
    std::vector<Job> jobs;
    u32 n;
    unsigned long long labels = 0, nodes = 0, over = 0;
    double busy = 0;
    while (all_read(in, &n, 4) && n) {
        todo.resize(n); answer.assign(2 * (size_t)n, 0);
        if (!all_read(in, todo.data(), n * sizeof(BPos))) return 1;
        const auto began = RawClock::now();
        u32 next = 0, finished = 0;
        auto give = [&](int lane) {
            if (next >= n) return;
            Job j = {};
            j.root = todo[next]; j.count = 1; j.lane = lane;
            owner[lane] = (int)next++;
            jobs.push_back(j);
        };
        jobs.clear();
        for (int l = 0; l < lanes; l++) give(l);
        while (finished < n) {
            dev.run(jobs, done);
            jobs.clear();
            for (const Done& d : done) {
                answer[2 * (size_t)owner[d.lane]] = d.r.depth ? d.r.score : 32000;
                answer[2 * (size_t)owner[d.lane] + 1] = (int)d.r.move;
                over += d.overflow == 1 || d.overflow == 2;
                nodes += d.r.nodes;
                finished++;
                give(d.lane);
            }
        }
        busy += seconds_since(began);
        labels += n;
        if (fwrite(answer.data(), 4, answer.size(), out) != answer.size() || fflush(out)) return 1;
        printf("batch %u; so far %llu labels, %llu nodes in %.2f s: %.2f M nodes/s, %llu ran out of room\n", n, labels, nodes, busy, nodes / busy / 1e6, over);
        fflush(stdout);
    }
    return 0;
}
