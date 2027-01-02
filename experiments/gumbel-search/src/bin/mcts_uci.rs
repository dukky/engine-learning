//! UCI engine: Gumbel MCTS with the T80-trained policy + value net (`.mcn`).
//!
//! Net: `EvalFile` option or the MCTS_NET environment variable.
//! `go nodes N` = N simulations; `go movetime T` / `go wtime .. btime ..` set a
//! simulation budget from the measured simulation rate (the Gumbel schedule
//! needs its budget up front). Repetitions of game positions count as draws
//! inside the tree. Options: Sims (default budget without a clock),
//! ValueScale, MaxConsidered, GumbelScale.
//! `mcts_uci bench [sims]` prints simulations per second on fixed positions.

use std::io::{self, BufRead, Write};
use std::time::Instant;

use chesscore_nnue::Position;
use gumbel_search::mcnet::{McNet, McNetEvaluator, ValueNet};
use gumbel_search::mcts::{par, Config};

/// Positions carry no NNUE state: the net does all evaluation, so moves stay cheap.
const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

const BENCH_FENS: [&str; 6] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10",
    "2r2rk1/1bqnbppp/pp1ppn2/8/2PNP3/1PN1BP2/P2Q2PP/2RR1BK1 w - - 0 15",
    "8/5pk1/6p1/3P4/1p3P2/1P4P1/5K2/8 w - - 0 40",
    "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
];

/// UCI `Hash` in MB. This value means the limits that hold without the option
/// (4 million nodes and the cache of one thread are about as much); every other
/// value is a limit, 4096 too.
const HASH_DEFAULT: usize = 5500;
const HASH_MAX: usize = 65536;

struct Engine {
    net: Option<McNet>,
    /// MCTS_VNET: a value net for every leaf; `net` then only gives policies.
    vnet: Option<ValueNet>,
    /// MCTS_VSHADOW: evaluated beside `vnet` and thrown away (timing only).
    shadow: Option<ValueNet>,
    sims: u32,
    vscale: f32,
    considered: usize,
    gscale: f32,
    rate: f64, // simulations per ms, running estimate
    /// MCTS_GPU: library that evaluates the nets (with MCTS_BATCH and MCTS_VNET).
    gpu: Option<gumbel_search::gpu::Gpu>,
    value_mode: u32,
    qdepth: u32,
    cache: std::cell::RefCell<gumbel_search::mcnet::EvalCache>,
    /// The compact tree (`mcts::fast`), used where it follows all settings.
    fast: Option<Box<gumbel_search::mcts::fast::FastTree>>,
    /// The tree of several threads.
    team: Option<Box<gumbel_search::mcts::fast::TeamTree>>,
    /// The longer search of `MCTS_ORACLE`.
    ahead: Option<Box<gumbel_search::mcts::fast::FastTree>>,
    last: Option<gumbel_search::mcts::Tree>,
    /// Threads > 1 (or MCTS_INFLIGHT > 1, MCTS_PAR=1): the shared tree of `mcts::par`.
    threads: usize,
    /// When the move is due, if there is a clock: no pruning past that.
    due: Option<Instant>,
    /// `Config::halt` of the next search.
    halt: Option<Instant>,
    /// UCI `Hash`, if it was set (see `limits`).
    hash_mb: Option<usize>,
    /// The nets have been used since they were loaded (see `isready`).
    warm: bool,
    shared: Option<(par::ParTree, par::SharedCache)>,
}

impl Engine {
    fn new(net: Option<McNet>, vnet: Option<ValueNet>) -> Engine {
        Engine {
            net,
            vnet,
            shadow: std::env::var("MCTS_VSHADOW").ok().map(|p| ValueNet::load(&p).expect("MCTS_VSHADOW")),
            sims: 800,
            vscale: envf("MCTS_VSCALE", 0.1),
            considered: envf("MCTS_CONSIDERED", 64.0) as usize,
            gscale: envf("MCTS_GUMBEL", 1.0),
            rate: 0.0,
            gpu: None,
            value_mode: envf("MCTS_VALUE", 2.0) as u32,
            qdepth: envf("MCTS_QDEPTH", 8.0) as u32,
            cache: Default::default(),
            fast: None,
            team: None,
            ahead: None,
            last: None,
            threads: envf("MCTS_THREADS", 1.0).max(1.0) as usize,
            due: None,
            halt: None,
            hash_mb: None,
            warm: false,
            shared: None,
        }
    }

    /// Can these nets play? A net without a policy head cannot guide the
    /// search, and one without a value head needs a value net or the NNUE alone.
    fn check(net: &McNet, vnet: Option<&ValueNet>, value_mode: u32) -> Result<(), String> {
        if !net.has_policy {
            return Err("the net has no policy head (a value net belongs in MCTS_VNET)".into());
        }
        if value_mode != 1 && vnet.is_none() && !net.has_value {
            return Err("no value head: give a value net in MCTS_VNET, or MCTS_VALUE=1 for the NNUE alone".into());
        }
        Ok(())
    }

    /// Use another net from now on. Evaluations, tree and speed estimate
    /// belong to the old one.
    fn set_net(&mut self, net: Option<McNet>) {
        self.net = net;
        self.cache.borrow_mut().clear();
        self.last = None;
        self.fast = None;
        self.team = None;
        self.shared = None;
        self.warm = false;
        self.rate = 0.0;
    }

    /// Memory for tree and evaluations, in MB. The nets (about 200 MB) come on top.
    fn set_hash(&mut self, mb: usize) {
        self.hash_mb = (mb != HASH_DEFAULT).then_some(mb.clamp(1, HASH_MAX));
        self.cache = Default::default();
        self.last = None;
        self.fast = None;
        self.team = None;
        self.shared = None;
        self.warm = false;
    }

    /// Most nodes in the tree (`None`: no limit beside the simulations) and
    /// evaluations in the cache. Measured: 0.9 to 1.1 KB a node, on the shared
    /// tree up to 1.4 KB, and 0.2 to 0.3 KB an evaluation. The shared tree needs at least a block of nodes for each
    /// thread, about 13 MB, whatever `Hash` says. A full tree is pruned and the
    /// search goes on.
    fn limits(&self, shared: bool) -> (Option<usize>, usize) {
        let threads = if shared { self.threads } else { 1 };
        let cache = envf("MCTS_CACHE", 400000.0) as usize * threads;
        let Some(mb) = self.hash_mb else {
            return (shared.then(|| envf("MCTS_MAXNODES", 4_000_000.0) as usize), cache);
        };
        let bytes = mb << 20;
        let cache = cache.min(bytes / 8 / 300);
        let nodes = (bytes - cache * 300) / if shared { 1400 } else { 1100 };
        (Some(if shared { nodes.max((threads + 1) * par::CHUNK) } else { nodes }), cache)
    }

    /// `limit`: a deadline (then `sims` is only a node cap) and whether the
    /// search may stop early once the move is decided.
    fn search(&mut self, pos: &Position, hist: &[u64], sims: u32, limit: (Option<Instant>, bool)) -> (Option<chesscore::Move>, String) {
        let Some(net) = &self.net else {
            return (pos.legal_moves().first().copied(), String::new());
        };
        let mut proven_mean = envf("MCTS_PROVENMEAN", 0.0) != 0.0;
        if proven_mean && (envf("MCTS_GRAPH", 0.0) != 0.0 || envf("MCTS_BEST", 0.0) != 0.0) {
            static TOLD: std::sync::Once = std::sync::Once::new();
            TOLD.call_once(|| eprintln!("MCTS_PROVENMEAN does not go with MCTS_GRAPH or MCTS_BEST: switched off"));
            proven_mean = false;
        }
        let mut clock_from = envf("MCTS_CLOCKFROM", 100.0);
        if clock_from < 100.0 && envf("MCTS_GRAPH", 0.0) != 0.0 {
            // the graph shares a node between paths with different clocks
            static TOLD: std::sync::Once = std::sync::Once::new();
            TOLD.call_once(|| eprintln!("MCTS_CLOCKFROM does not go with MCTS_GRAPH: switched off"));
            clock_from = 100.0;
        }
        let cfg = Config {
            simulations: sims.max(1),
            max_considered: self.considered,
            value_scale: self.vscale,
            gumbel_scale: if envf("MCTS_ROOTPUCT", 0.0) != 0.0 { 0.0 } else { self.gscale },
            seed: hist.len() as u64 + 1,
            full_gumbel_interior: envf("MCTS_PUCT", 1.0) == 0.0,
            cpuct: envf("MCTS_CPUCT", 1.8),
            root_puct: envf("MCTS_ROOTPUCT", 0.0) != 0.0,
            twin: envf("MCTS_TWIN", 0.0) as u32,
            quick: envf("MCTS_QUICK", 0.0) as i32,
            sub: envf("MCTS_SUB", 0.0) as u64,
            sub_at: envf("MCTS_SUBAT", 32.0) as u32,
            sub_w: envf("MCTS_SUBW", 1.0),
            sub_scale: envf("MCTS_NNUE_SCALE", 300.0),
            batch: envf("MCTS_TBATCH", 16.0) as u32,
            batch_at: envf("MCTS_TBATCHAT", 128.0) as u32,
            ptemp: envf("MCTS_PTEMP", 1.0),
            root_ptemp: envf("MCTS_RPTEMP", 0.0),
            fpu: envf("MCTS_FPU", 0.3),
            fpu_mean: envf("MCTS_FPUMEAN", 0.0) != 0.0,
            cgrow: envf("MCTS_CGROW", 0.0),
            cbase: envf("MCTS_CBASE", 4000.0),
            vspread: envf("MCTS_VSPREAD", 0.0),
            vref: envf("MCTS_VREF", 0.15),
            best_mix: envf("MCTS_BEST", 0.0),
            best_k: envf("MCTS_BESTK", 50.0),
            mate1: envf("MCTS_MATE1", 0.0) != 0.0,
            graph: envf("MCTS_GRAPH", 0.0) != 0.0,
            graph_eps: envf("MCTS_GRAPHEPS", 0.02),
            lcb: envf("MCTS_LCB", 0.0),
            solver: envf("MCTS_SOLVER", 1.0) != 0.0,
            rep_count: envf("MCTS_REPCOUNT", 0.0) != 0.0,
            clock_from,
            proven_mean,
            deadline: limit.0,
            prune_by: self.due,
            halt: self.halt,
            early_stop: limit.1,
            stop_share: envf("MCTS_STOPSHARE", 1.0),
            ..Config::default()
        };
        let (vnet, shadow, value_mode, qdepth) = (self.vnet.as_ref(), self.shadow.as_ref(), self.value_mode, self.qdepth);
        // the one place where an evaluator is made, for the one-thread search and for every thread
        let mk = || evaluator(net, vnet, shadow, value_mode, qdepth);
        let t = Instant::now();
        let setup = self.setup();
        let shared = setup.threads > 1 || setup.inflight > 1 || envf("MCTS_PAR", 0.0) != 0.0;
        // what the shared tree cannot do falls back to one thread, and says so
        // (the compact tree's threads know MCTS_QUICK, the shared tree does not)
        let crew = (setup.threads > 1 || envf("MCTS_CREW", 0.0) != 0.0) && envf("MCTS_FAST", 1.0) != 0.0 && self.hash_mb.is_none() && vnet.is_some() && setup.inflight <= 1 && setup.vloss == 0.0 && gumbel_search::mcts::fast::unsupported(&cfg).or(gumbel_search::mcts::fast::refuses(&cfg)).is_none();
        let refused = par::unsupported(&Config { quick: if crew { 0 } else { cfg.quick }, ..cfg.clone() })
            .or((envf("MCTS_TMEXT", 0.0) > 0.0).then_some("MCTS_TMEXT"))
            .or((envf("MCTS_LATE", 0.0) > 0.0).then_some("MCTS_LATE"))
            .or(std::env::var("MCTS_DUMP").is_ok().then_some("MCTS_DUMP"))
            .or(pos.has_net().then_some("MCTS_NNUE_TREE"));
        if let (true, Some(x)) = (shared, refused) {
            println!("info string {x} works with one thread only: searching with one thread");
        }
        // several threads on the compact tree, if it knows all that is asked for
        if crew && refused.is_none() {
            let cfg = Config { early_stop: cfg.early_stop && envf("MCTS_EARLYSTOP", 1.0) != 0.0, ..cfg };
            let cfg = Config { quick: envf("MCTS_QUICK", 100.0) as i32, ..cfg };
            let (seen, reuse) = (1 << (envf("MCTS_SEEN", 19.0) as u32).clamp(10, 30), envf("MCTS_REUSE", 1.0) != 0.0);
            let tree = self.team.get_or_insert_with(|| Box::new(gumbel_search::mcts::fast::TeamTree::with_seen(seen)));
            let (rep, st) = tree.search(cfg, pos, hist, &mk, setup.threads, reuse);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            if rep.leaf_evals >= 64 && ms > 1.0 {
                let r = rep.leaf_evals as f64 / ms;
                self.rate = if self.rate <= 0.0 { r } else { 0.7 * self.rate + 0.3 * r };
            }
            if std::env::var("MCTS_PROF").is_ok() || std::env::var("MCTS_PARSTAT").is_ok() {
                eprintln!("crew: {st:?} ms {ms:.1}, {:.2} of them before the threads, waiting {:.2}% of thread time, mean depth {:.1}, nodes {}; ms to copy, forget, make room, start {:.2?}", ms - rep.elapsed_ms, st.wait_ns as f64 / 1e4 / ms / setup.threads as f64, st.depth as f64 / st.sims.max(1) as f64, tree.len(), tree.stages);
            }
            return (rep.best_move, info_line(&rep, ms));
        }
        // the memory cap of the one-thread search (`go` leaves it to the shared tree)
        let cfg = Config { simulations: if shared && refused.is_some() && self.hash_mb.is_none() { cfg.simulations.min(4_000_000) } else { cfg.simulations }, ..cfg };
        if shared && refused.is_none() {
            let cfg = Config { early_stop: cfg.early_stop && envf("MCTS_EARLYSTOP", 1.0) != 0.0, ..cfg };
            // the same number of nodes however many threads
            let (nodes, cap) = self.limits(true);
            let nodes = nodes.expect("the shared tree has a limit");
            // without `Hash` a full tree ends the search
            let cfg = Config { max_nodes: if self.hash_mb.is_some() { nodes } else { 0 }, ..cfg };
            let (tree, cache) = self.shared.get_or_insert_with(|| (par::ParTree::new(pos, nodes), par::SharedCache::new(cap)));
            if envf("MCTS_REUSE", 1.0) != 0.0 { tree.advance_to(pos); } else { tree.reset(pos); }
            let reuse_ms = t.elapsed().as_secs_f64() * 1000.0;
            let rep = par::search(tree, &cfg, setup, hist, &|| par::Cached { inner: mk(), cache });
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            let st = tree.stats;
            if st.evals >= 64 && ms > 1.0 {
                let r = st.evals as f64 / ms;
                self.rate = if self.rate <= 0.0 { r } else { 0.7 * self.rate + 0.3 * r };
            }
            if std::env::var("MCTS_PROF").is_ok() || std::env::var("MCTS_PARSTAT").is_ok() {
                eprintln!("par: {st:?} ms {ms:.1} reuse {reuse_ms:.2} waiting {:.2}% of thread time, mean depth {:.1}, nodes {}", st.wait_ns as f64 / 1e4 / ms / setup.threads as f64, st.depth as f64 / st.sims.max(1) as f64, tree.capacity());
            }
            let info = info_line(&rep, ms);
            return (rep.best_move, info);
        }
        let plain = envf("MCTS_FAST", 1.0) != 0.0 && self.hash_mb.is_none() && envf("MCTS_BATCH", 0.0) == 0.0 && matches!(refused, None | Some("twin" | "quick" | "sub" | "root_ptemp" | "MCTS_LATE")) && vnet.is_some() && !pos.has_net();
        let cfg = Config { early_stop: cfg.early_stop && envf("MCTS_EARLYSTOP", 1.0) != 0.0, ..cfg };
        let plain = plain && gumbel_search::mcts::fast::unsupported(&cfg).is_none();
        // `MCTS_BIGNET`, the pair of policy nets (question 107): in the one-thread compact tree only, every other search plays with the one net.
        let big = if plain && envf("MCTS_LATE", 0.0) == 0.0 && big_at() > 0 { big_net() } else { None };
        let eval = big.map_or_else(mk, |b| McNetEvaluator { late: Some(net), ..evaluator(b, vnet, shadow, value_mode, qdepth) });
        if plain {
            // On by default here only (question 55, +6 [+2, +9]): the other trees do not know it.
            let cfg = Config { quick: envf("MCTS_QUICK", 100.0) as i32, ..cfg };
            let tree = self.fast.get_or_insert_with(Default::default);
            tree.set_pair(if big.is_some() { big_at() } else { std::env::var("MCTS_LATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0) });
            let before = tree.computed;
            let ahead = envf("MCTS_ORACLE", 0.0) as u32;
            let rep = if ahead > 0 {
                let long = self.ahead.get_or_insert_with(Default::default);
                long.search(Config { simulations: ahead, deadline: None, early_stop: false, ..cfg.clone() }, pos, hist, &eval, false);
                let o = gumbel_search::mcnet::Oracle { inner: &eval, shares: long.shares(envf("MCTS_ORACLEMIN", 256.0) as u32), mix: envf("MCTS_ORACLEMIX", 0.25), sums: Default::default() };
                let rep = tree.search(cfg, pos, hist, &o, envf("MCTS_REUSE", 1.0) != 0.0);
                if std::env::var("MCTS_PROF").is_ok() {
                    eprintln!("oracle: with shares, calls, entropy, net, mixed {:?}", o.sums.get());
                }
                rep
            } else {
                tree.search(cfg, pos, hist, &eval, envf("MCTS_REUSE", 1.0) != 0.0)
            };
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            if rep.leaf_evals >= 64 && ms > 1.0 {
                let r = rep.leaf_evals as f64 / ms;
                self.rate = if self.rate <= 0.0 { r } else { 0.7 * self.rate + 0.3 * r };
            }
            if std::env::var("MCTS_PARSTAT").is_ok() {
                // (as `crew` prints it, for the same scripts)
                let st = gumbel_search::mcts::fast::Counts { sims: tree.sims_done() as u64, evals: rep.leaf_evals as u64, values: tree.computed.0 - before.0, policies: tree.computed.1 - before.1, ..Default::default() };
                eprintln!("crew: {st:?} ms {ms:.1}, 0.00 of them before the threads, one thread's own search, nodes {}", tree.len());
            }
            if std::env::var("MCTS_PROF").is_ok() {
                use std::sync::atomic::Ordering::Relaxed;
                let [n, p, q] = [&gumbel_search::mcnet::PROF_NET_NS, &gumbel_search::mcnet::PROF_P_NS, &gumbel_search::mcnet::PROF_Q_NS].map(|x| x.swap(0, Relaxed) as f64 / 1e6);
                eprintln!("prof: small searches so far (number, nodes, ns) {:?}", tree.subs);
                eprintln!("prof: {} nodes, values and policies computed so far {:?}, total {ms:.0} ms, net {n:.0}, policy {p:.0}, nnue {q:.0}", tree.len(), tree.computed);
            }
            return (rep.best_move, info_line(&rep, ms));
        }
        assert!(cfg.quick == 0, "MCTS_QUICK needs the compact tree, which does not follow another setting here");
        assert!(cfg.sub == 0, "MCTS_SUB needs the compact tree with one thread");
        assert!(cfg.root_ptemp == 0.0, "MCTS_RPTEMP needs the compact tree with one thread");
        assert!(cfg.twin == 0, "MCTS_TWIN needs the compact tree, which does not follow another setting here");
        let (nodes, cap) = self.limits(false);
        let reuse = cfg.root_puct && envf("MCTS_REUSE", 1.0) != 0.0;
        let cfg = Config { max_nodes: nodes.unwrap_or(0), ..cfg };
        let prior = if reuse { self.last.take().and_then(|t| gumbel_search::mcts::Tree::reuse(t, cfg.clone(), pos)) } else { None };
        let reuse_ms = t.elapsed().as_secs_f64() * 1000.0;
        let reused = prior.as_ref().map_or(0, |t| t.root_visits());
        let batch = envf("MCTS_BATCH", 0.0) as usize;
        let (rep, tree) = if batch > 0 {
            use gumbel_search::mcts::batch::{search_batched, BatchConfig, CpuBackend};
            let bc = BatchConfig {
                batch,
                depth: envf("MCTS_BDEPTH", 1.0) as usize,
                vloss: envf("MCTS_VLOSS", 0.0),
                collisions: envf("MCTS_COLL", batch as f32) as usize,
                ramp: envf("MCTS_BRAMP", 0.0) as u32,
            };
            let (rep, tree, st) = if let Some(g) = &self.gpu {
                let mut cache = self.cache.borrow_mut();
                let mut be = gumbel_search::gpu::GpuBackend::new(g, &eval, &mut cache, cap.max(1));
                let r = search_batched(cfg, bc, pos, hist.to_vec(), &mut be, prior);
                if std::env::var("MCTS_DEBUG").is_ok() {
                    eprintln!("  {:?}", be.stats);
                }
                r
            } else {
                let cached = gumbel_search::mcnet::CachedEval { inner: &eval, cache: &self.cache, cap: cap.max(1) };
                let mut be = CpuBackend { eval: &cached, done: Default::default() };
                search_batched(cfg, bc, pos, hist.to_vec(), &mut be, prior)
            };
            if std::env::var("MCTS_DEBUG").is_ok() {
                eprintln!("  {st:?} mean batch {:.1}", st.leaves as f64 / st.batches.max(1) as f64);
            }
            (rep, tree)
        } else if cap > 0 {
            let cached = gumbel_search::mcnet::CachedEval { inner: &eval, cache: &self.cache, cap };
            gumbel_search::mcts::search_reuse(cfg, pos, hist.to_vec(), &cached, prior)
        } else {
            gumbel_search::mcts::search_reuse(cfg, pos, hist.to_vec(), &eval, prior)
        };
        if std::env::var("MCTS_PROF").is_ok() {
            eprintln!("tree: {} ({} ms so far, reuse {reuse_ms:.1} ms)", tree.shape(), t.elapsed().as_millis());
            let (ev, ex) = tree.expansion_stats();
            eprintln!("prof: evaluated {ev}, expanded again {ex} ({:.3})", ex as f64 / ev.max(1) as f64);
        }
        let sims_run = tree.sims_done();
        if reuse {
            self.last = Some(tree);
        }
        if std::env::var("MCTS_DEBUG").is_ok() {
            eprintln!("  reused {reused} root visits");
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        // rate from simulations actually run (early stops run fewer)
        // (graph mode: all simulations, many of them end without an evaluation)
        let done = if envf("MCTS_GRAPH", 0.0) != 0.0 { sims_run } else { rep.leaf_evals as usize };
        if done >= 64 && ms > 1.0 {
            let r = done as f64 / ms;
            self.rate = if self.rate <= 0.0 { r } else { 0.7 * self.rate + 0.3 * r };
        }
        if std::env::var("MCTS_DEBUG").is_ok() {
            let mut e: Vec<_> = rep.edges.iter().collect();
            e.sort_by(|a, b| b.visits.cmp(&a.visits));
            for x in e.iter().take(envf("MCTS_DEBUG", 8.0).max(8.0) as usize) {
                eprintln!("  {} prior {:.3} visits {} q {:.3} improved {:.3}", Position::uci(x.mv), x.prior, x.visits, x.q_value, x.improved);
            }
            eprintln!("  root value {:.3}", rep.root_value);
        }
        if std::env::var("MCTS_PROF").is_ok() {
            use std::sync::atomic::Ordering::Relaxed;
            let n = gumbel_search::mcnet::PROF_NET_NS.swap(0, Relaxed) as f64 / 1e6;
            let q = gumbel_search::mcnet::PROF_Q_NS.swap(0, Relaxed) as f64 / 1e6;
            let qn = gumbel_search::policy::Q_NODES.swap(0, Relaxed);
            let p = gumbel_search::mcnet::PROF_P_NS.swap(0, Relaxed) as f64 / 1e6;
            eprintln!("prof: total {ms:.0} ms, net {n:.0} ms, lazy policy {p:.0} ms, nnue+q {q:.0} ms, other {:.0} ms, q nodes {qn} ({:.1}/leaf)", ms - n - p - q, qn as f64 / sims as f64);
        }
        let info = info_line(&rep, ms);
        (rep.best_move, info)
    }

    /// The answer when only one move is legal: one simulation, so that the tree
    /// follows the game and the score stays current. (Too short to touch the
    /// speed estimate.)
    fn only_move(&mut self, pos: &Position, hist: &[u64]) -> Option<(Option<chesscore::Move>, String)> {
        (pos.legal_moves().len() == 1).then(|| self.search(pos, hist, 1, (None, true)))
    }

    /// `go`, read at `t_go`: the lines to answer.
    fn go(&mut self, tokens: &[&str], pos: &Position, hist: &[u64], t_go: Instant) -> String {
        self.due = Some(t_go); // a forced move prunes nothing
        self.halt = None;
        if let Some((Some(mv), info)) = self.only_move(pos, hist) {
            return format!("{info}\nbestmove {}", Position::uci(mv));
        }
        let num = |k: &str| tokens.iter().position(|&t| t == k).and_then(|i| tokens.get(i + 1)).and_then(|v| v.parse::<f64>().ok());
        let white = pos.side_to_move() == chesscore::Color::White;
        let fixed = num("movetime").is_some();
        let budget_ms = if let Some(mt) = num("movetime") {
            Some((mt - envf("MCTS_OVERHEAD", 3.0) as f64).max(1.0))
        } else if let Some(t) = num(if white { "wtime" } else { "btime" }) {
            let inc = num(if white { "winc" } else { "binc" }).unwrap_or(0.0);
            Some((t / envf("MCTS_TMDIV", 8.0) as f64 + 0.8 * inc).min(t / envf("MCTS_TMCAP", 5.0) as f64).max(1.0) - 10.0)
        } else {
            None
        };
        if envf("MCTS_CONVERT", 1.0) != 0.0 {
            if gumbel_search::endgame::should_convert(pos) {
                let mut cp = Position::from_core_plain(pos.core().clone()); // it uses no net
                let ms = budget_ms.unwrap_or(100.0).max(5.0);
                let t0 = std::time::Instant::now();
                let dl = t0 + std::time::Duration::from_micros((ms * 1000.0) as u64);
                if let Some((mv, sc, d)) = gumbel_search::endgame::convert(&mut cp, dl, hist) {
                    return format!("info depth {d} score cp {sc} time {} string convert\nbestmove {}", t0.elapsed().as_millis(), Position::uci(mv));
                }
            }
        }
        self.due = budget_ms.map(|ms| t_go + std::time::Duration::from_micros((ms.max(0.0) * 1000.0) as u64));
        // On a clock the budget is a number of simulations at the speed of the moves before. However slow they turn out (a stall, another kind of position),
        // the search ends at four times the move's time or at half of what is left, whichever comes first (MCTS_HALT=0: never).
        self.halt = match (budget_ms, num(if white { "wtime" } else { "btime" })) {
            (Some(ms), Some(left)) if !fixed && envf("MCTS_HALT", 1.0) != 0.0 => Some(t_go + std::time::Duration::from_micros(((4.0 * ms.max(1.0)).min(left / 2.0).max(1.0) * 1000.0) as u64)),
            _ => None,
        };
        // A fixed time per move runs to its deadline; on a clock that is
        // an option (MCTS_TIMED), else the budget is a simulation count.
        let timed = envf("MCTS_ROOTPUCT", 0.0) != 0.0 && num("nodes").is_none() && (fixed || envf("MCTS_TIMED", 0.0) != 0.0);
        let limit = match budget_ms {
            Some(ms) if timed => (Some(t_go + std::time::Duration::from_micros((ms * 1000.0) as u64)), !fixed),
            _ => (None, true),
        };
        let sims = if limit.0.is_some() {
            if self.threads > 1 || self.hash_mb.is_some() { u32::MAX / 2 } else { 4_000_000 } // memory cap (the shared tree and `Hash` have their own)
        } else if let Some(n) = num("nodes") {
            n as u32
        } else if let Some(ms) = budget_ms {
            if self.rate <= 0.0 {
                // calibrate on a small search of this position
                let n = if self.threads > 1 { 512 * self.threads as u32 } else { 256 };
                let _ = self.search(pos, hist, n, (None, true));
            }
            ((ms.max(1.0) * self.rate) as u32).max(16)
        } else {
            self.sims
        };
        let (best, info) = self.search(pos, hist, sims, limit);
        let best = best.or_else(|| pos.legal_moves().first().copied());
        format!("{info}\nbestmove {}", best.map_or("0000".into(), Position::uci))
    }

    fn setup(&self) -> par::Setup {
        par::Setup { threads: self.threads, inflight: envf("MCTS_INFLIGHT", 1.0) as usize, vloss: envf("MCTS_VLOSS", 0.0) }
    }

    /// Forget the game: tree and evaluations.
    /// The speed estimate goes too: an endgame's would give the next game's first move far too much time.
    fn forget(&mut self) {
        self.rate = 0.0;
        self.cache.borrow_mut().clear();
        self.last = None;
        if let Some(t) = &mut self.fast {
            t.clear();
        }
        if let Some(t) = &mut self.team {
            t.clear();
        }
        if let Some((tree, cache)) = &mut self.shared {
            tree.reset(&mkpos(START).unwrap());
            cache.clear();
        }
    }
}

/// The leaf evaluator with the options from the environment. No `..` here: a new
/// setting that is not filled in does not compile.
/// `MCTS_LATENET`, loaded once; `MCTS_LATE_XCLIP` is its `MCTS_XCLIP` (the clip of the main net does not suit it).
fn late_net() -> Option<&'static McNet> {
    static NET: std::sync::OnceLock<Option<McNet>> = std::sync::OnceLock::new();
    NET.get_or_init(|| {
        let path = std::env::var("MCTS_LATENET").ok()?;
        let old = std::env::var("MCTS_XCLIP").ok();
        match std::env::var("MCTS_LATE_XCLIP") {
            Ok(x) => std::env::set_var("MCTS_XCLIP", x),
            Err(_) => std::env::remove_var("MCTS_XCLIP"),
        }
        let net = McNet::load(path).expect("MCTS_LATENET");
        if let Some(x) = old {
            std::env::set_var("MCTS_XCLIP", x);
        }
        Some(net)
    })
    .as_ref()
}

/// `MCTS_BIGAT`: the visits at which a node asks the big net; 0: never, the pair is off.
fn big_at() -> u32 {
    envf("MCTS_BIGAT", 64.0) as u32
}

/// `MCTS_BIGNET`, loaded once, without the weights that only a float net reads: the bigger policy net of the pair, asked at nodes with `MCTS_BIGAT`
/// visits (64). The first search with one thread loads it, as a rule that of `isready`; a game with several threads never does.
fn big_net() -> Option<&'static McNet> {
    static NET: std::sync::OnceLock<Option<McNet>> = std::sync::OnceLock::new();
    NET.get_or_init(|| {
        let mut n = McNet::load(std::env::var("MCTS_BIGNET").ok()?).unwrap_or_else(|e| {
            eprintln!("MCTS_BIGNET: {e}");
            std::process::exit(2)
        });
        if n.is_quantised() {
            n.lighten();
        }
        Some(n)
    })
    .as_ref()
}

/// `MCTS_PSHADOW`, loaded once.
fn shadow_policy() -> Option<&'static McNet> {
    static NET: std::sync::OnceLock<Option<McNet>> = std::sync::OnceLock::new();
    NET.get_or_init(|| std::env::var("MCTS_PSHADOW").ok().map(|p| McNet::load(p).expect("MCTS_PSHADOW"))).as_ref()
}

/// `MCTS_NET2`, loaded once, with the `MCTS_XCLIP` of the main net.
fn second_net() -> Option<&'static McNet> {
    static NET: std::sync::OnceLock<Option<McNet>> = std::sync::OnceLock::new();
    NET.get_or_init(|| std::env::var("MCTS_NET2").ok().map(|p| McNet::load(p).expect("MCTS_NET2"))).as_ref()
}

fn evaluator<'a>(net: &'a McNet, vnet: Option<&'a ValueNet>, shadow: Option<&'a ValueNet>, value_mode: u32, qdepth: u32) -> McNetEvaluator<'a> {
    let nresolve = envf("MCTS_NRESOLVE", 0.0) != 0.0;
    let mut qmode = envf("MCTS_QMODE", 0.0) as u32;
    if nresolve && qmode != 1 {
        // resolving the NNUE is defined for the one-evaluation leaf only
        static TOLD: std::sync::Once = std::sync::Once::new();
        TOLD.call_once(|| eprintln!("MCTS_NRESOLVE needs MCTS_QMODE=1: switched on with it"));
        qmode = 1;
    }
    McNetEvaluator {
        late: late_net(),
        second: second_net(),
        shadow_policy: shadow_policy(),
        net,
        vnet,
        shadow,
        value_mode,
        qdepth,
        nnue_scale: envf("MCTS_NNUE_SCALE", 300.0),
        qprune: envf("MCTS_QPRUNE", 1.0) != 0.0,
        qmode,
        vresolve: envf("MCTS_VRESOLVE", 0.0) != 0.0,
        nresolve,
        kept: Default::default(),
        capture: Default::default(),
    }
}

fn relabel(args: &[String], eng: &Engine) {
    use gumbel_search::mcts::Evaluator;
    use std::io::{Read, Seek};
    let num = |i: usize| args[i].parse::<u64>().expect("a number");
    let (first, mut left, threads) = (num(1), num(2) as usize, num(3) as usize);
    let mut f = std::fs::File::open(&args[0]).expect("IN");
    f.seek(io::SeekFrom::Start(first * 32)).unwrap();
    let mut outs: Vec<(f64, io::BufWriter<std::fs::File>, u64)> = args[4..].iter().map(|a| {
        let (k, path) = a.split_once('=').expect("K=OUT");
        (k.parse().expect("K"), io::BufWriter::with_capacity(1 << 22, std::fs::File::create(path).expect("OUT")), 0)
    }).collect();
    let (policy, vnet) = (eng.net.as_ref().expect("MCTS_NET"), eng.vnet.as_ref());
    let sigmoid = |score: f64| 1.0 / (1.0 + (-score / 400.0).exp());
    let (mut n, mut err) = (0u64, 0f64);
    while left > 0 {
        let mut buf = vec![0u8; 32 * left.min(1 << 20)];
        let mut have = 0;
        while have < buf.len() {
            match f.read(&mut buf[have..]).unwrap() { 0 => break, k => have += k }
        }
        buf.truncate(have / 32 * 32);
        if buf.is_empty() { break; }
        left -= buf.len() / 32;
        let vals: Vec<f64> = std::thread::scope(|s| {
            let work: Vec<_> = buf.chunks(buf.len().div_ceil(threads).next_multiple_of(32)).map(|part| s.spawn(move || {
                let ev = evaluator(policy, vnet, None, 1, 8);
                part.chunks_exact(32).map(|r| {
                    let occ = u64::from_le_bytes(r[..8].try_into().unwrap());
                    let (mut sq, mut k) = ([None; 64], 0);
                    for (i, x) in sq.iter_mut().enumerate() {
                        if occ >> i & 1 != 0 {
                            *x = Some(b"PNBRQK??pnbrqk??"[(r[8 + k / 2] >> (4 * (k % 2)) & 15) as usize] as char);
                            k += 1;
                        }
                    }
                    let mut fen = String::with_capacity(80);
                    for rank in (0..8).rev() {
                        for file in 0..8 {
                            match sq[rank * 8 + file] { Some(c) => fen.push(c), None => fen.push('1') }
                        }
                        if rank > 0 { fen.push('/'); }
                    }
                    fen.push_str(" w - - 0 1");
                    let p = Position::from_fen_plain(&fen).expect("record");
                    (ev.evaluate(&p, &[]).value as f64 + 1.0) / 2.0
                }).collect::<Vec<_>>()
            })).collect();
            work.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        for (r, nnue) in buf.chunks_exact_mut(32).zip(vals) {
            let q = sigmoid(i16::from_le_bytes([r[24], r[25]]) as f64);
            n += 1;
            err += (q - nnue) * (q - nnue);
            for (k, w, cut) in &mut outs {
                let t = q + *k * (q - nnue);
                *cut += !(0.002..=0.998).contains(&t) as u64;
                let t = t.clamp(0.002, 0.998);
                r[24..26].copy_from_slice(&((400.0 * (t / (1.0 - t)).ln()).round() as i16).to_le_bytes());
                w.write_all(r).unwrap();
            }
        }
    }
    println!("{n} records, NNUE against their score: {:.5} mean squared error", err / n as f64);
    for (k, mut w, cut) in outs {
        w.flush().unwrap();
        println!("K {k}: {:.3}% of the labels cut at 0.002 or 0.998", 100.0 * cut as f64 / n as f64);
    }
}

fn info_line(rep: &gumbel_search::mcts::SearchReport, ms: f64) -> String {
    let q = rep.edges.iter().max_by_key(|e| e.visits).map(|e| e.q_value).unwrap_or(rep.root_value);
    let cp = (q.clamp(-0.999, 0.999) as f64).atanh() * 250.0;
    if envf("MCTS_EDGES", 0.0) != 0.0 {
        // (2: the unvisited moves too, and the priors)
        let all = envf("MCTS_EDGES", 0.0) == 2.0;
        let l: Vec<String> = rep.edges.iter().filter(|e| all || e.visits > 0).map(|e| format!("{}:{}:{:.4}", Position::uci(e.mv), e.visits, e.q_value) + &if all { format!(":{:.5}", e.prior) } else { String::new() }).collect();
        println!("info string edges {}", l.join(" "));
    }
    format!("info depth 1 nodes {} time {} score cp {} nps {}", rep.leaf_evals, ms as u64, cp as i32, (rep.leaf_evals as f64 / ms.max(1.0) * 1000.0) as u64)
}

/// Tree positions carry NNUE state when the value uses it (incremental per child;
/// MCTS_NNUE_TREE=0: plain positions and a full refresh per leaf).
fn mkpos(fen: &str) -> Result<Position, String> {
    if envf("MCTS_NNUE_TREE", 0.0) != 0.0 && envf("MCTS_VALUE", 2.0) != 0.0 { Position::from_fen(fen) } else { Position::from_fen_plain(fen) }
}

/// Option defaults from the environment (match runners pass no setoption).
fn envf(k: &str, d: f32) -> f32 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut eng = Engine::new(
        // (without a net it would play the first legal move)
        std::env::var("MCTS_NET").ok().map(|p| {
            McNet::load(p).unwrap_or_else(|e| {
                eprintln!("MCTS_NET: {e}");
                std::process::exit(2)
            })
        }),
        std::env::var("MCTS_VNET").ok().map(|p| ValueNet::load(&p).expect("MCTS_VNET")),
    );
    // parity, netbench and the like take any net; playing does not
    let plays = args.len() < 2 || args[1] == "bench";
    if let Some(Err(e)) = eng.net.as_ref().filter(|_| plays).map(|n| Engine::check(n, eng.vnet.as_ref(), eng.value_mode)) {
        eprintln!("MCTS_NET: {e}");
        std::process::exit(2);
    }
    // (the played settings name the visits: without the net the engine would play weaker than it should, and not say so)
    if plays && std::env::var("MCTS_BIGAT").is_ok() && big_at() > 0 && !std::env::var("MCTS_BIGNET").is_ok_and(|p| std::path::Path::new(&p).is_file()) {
        eprintln!("MCTS_BIGAT needs MCTS_BIGNET, the file of the bigger policy net");
        std::process::exit(2);
    }
    if let Ok(path) = std::env::var("MCTS_GPU") {
        let p = eng.net.as_ref().expect("MCTS_NET");
        eng.gpu = Some(gumbel_search::gpu::Gpu::open(&path, p, (envf("MCTS_BATCH", 32.0) as usize).max(16)).unwrap_or_else(|e| panic!("MCTS_GPU: {e}")));
    }
    if args.get(1).map(|s| s.as_str()) == Some("gpuparity") {
        // logits and values of the GPU against the float nets on the CPU, over random-walk positions
        use gumbel_search::mcts::{batch::BatchBackend, Evaluator};
        let mut p = McNet::load(std::env::var("MCTS_NET").unwrap()).unwrap();
        p.set_quant(false);
        let ev = evaluator(&p, eng.vnet.as_ref(), None, eng.value_mode, eng.qdepth);
        let ps = gumbel_search::mcnet::sample_positions(2000);
        let mv: Vec<Vec<chesscore::Move>> = ps.iter().map(|p| p.legal_moves()).collect();
        let mut cache = Default::default();
        let mut be = gumbel_search::gpu::GpuBackend::new(eng.gpu.as_ref().expect("MCTS_GPU"), &ev, &mut cache, 1 << 20);
        let (mut dl, mut dv, mut n) = (0f32, 0f32, 0);
        for chunk in (0..ps.len()).collect::<Vec<_>>().chunks(envf("MCTS_BATCH", 32.0) as usize) {
            be.submit(&chunk.iter().map(|&i| (&ps[i], &mv[i][..])).collect::<Vec<_>>());
            for (&i, o) in chunk.iter().zip(be.collect()) {
                let mut want = p.policy(&ps[i], &mv[i]);
                let mut b = Vec::new();
                ev.check_bonuses(&ps[i], &mv[i], &mut b);
                want.iter_mut().zip(b).for_each(|(w, b)| *w += b);
                assert_eq!(want.len(), o.logits.len());
                dl = want.iter().zip(&o.logits).map(|(a, b)| (a - b).abs()).fold(dl, f32::max);
                dv = dv.max((ev.evaluate(&ps[i], &mv[i]).value - o.value).abs());
                n += 1;
            }
        }
        println!("positions {n}, largest difference: logit {dl:.4}, value {dv:.5}");
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("parity") {
        // float vs quantised net over FENs from stdin: top-1 policy agreement,
        // mean |delta logit| (centred), mean and max |delta value|
        let path = std::env::var("MCTS_NET").expect("MCTS_NET");
        let mut f = gumbel_search::mcnet::McNet::load(&path).unwrap();
        let mut q = gumbel_search::mcnet::McNet::load(&path).unwrap();
        f.set_quant(false);
        q.set_quant(true);
        let (mut n, mut agree, mut dl, mut dv, mut dvmax) = (0usize, 0usize, 0f64, 0f64, 0f64);
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            let Ok(p) = Position::from_fen_plain(line.trim()) else { continue };
            let mv = p.legal_moves();
            if mv.is_empty() {
                continue;
            }
            let (a, b) = (f.eval(&p, &mv), q.eval(&p, &mv));
            let am = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).unwrap().0;
            agree += (am(&a.logits) == am(&b.logits)) as usize;
            let ma = a.logits.iter().sum::<f32>() / mv.len() as f32;
            let mb = b.logits.iter().sum::<f32>() / mv.len() as f32;
            dl += a.logits.iter().zip(&b.logits).map(|(x, y)| ((x - ma) - (y - mb)).abs() as f64).sum::<f64>() / mv.len() as f64;
            let va = (a.wdl[0] - a.wdl[2]) as f64;
            let vb = (b.wdl[0] - b.wdl[2]) as f64;
            dv += (va - vb).abs();
            dvmax = dvmax.max((va - vb).abs());
            n += 1;
        }
        println!("positions {n} top1 agree {:.4} mean |dlogit| {:.4} mean |dvalue| {:.4} max {:.4}", agree as f64 / n as f64, dl / n as f64, dv / n as f64, dvmax);
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("inputs") {
        // for the trainer's check_inputs.py: FENs on stdin -> `fen \t sorted input rows \t policy output:logit of every legal move`
        let net = eng.net.as_ref().expect("net");
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            let p = Position::from_fen_plain(line.trim()).expect("fen");
            let mut rows = net.inputs(&p);
            rows.sort_unstable();
            let mv = p.legal_moves();
            let black = p.side_to_move() == chesscore::Color::Black;
            let rows: Vec<String> = rows.iter().map(|r| r.to_string()).collect();
            let out: Vec<String> = mv.iter().zip(net.policy(&p, &mv)).map(|(&m, l)| format!("{}:{l}", gumbel_search::mcnet::move_index(m, black))).collect();
            println!("{}\t{}\t{}", line.trim(), rows.join(" "), out.join(" "));
        }
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("evalfens") {
        // value (W - L) and best log-prior of each FEN on stdin (checks against Python)
        let net = eng.net.as_ref().expect("net");
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            let p = Position::from_fen_plain(line.trim()).expect("fen");
            let mv = p.legal_moves();
            let o = net.eval(&p, &mv);
            let m = o.logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let s: f32 = o.logits.iter().map(|l| (l - m).exp()).sum();
            println!("{:.4} {:.4}", o.wdl[0] - o.wdl[2], -s.ln());
        }
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("actstats") {
        // layer-1 activation percentiles over positions read from stdin (one FEN per line)
        let net = eng.net.as_ref().expect("net");
        let mut v: Vec<f32> = Vec::new();
        let mut wmax = 0f32;
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            if let Ok(p) = Position::from_fen_plain(line.trim()) {
                v.extend(net.layer1(&gumbel_search::mcnet::features(&p)).into_iter().filter(|&x| x > 0.0));
            }
        }
        let _ = &mut wmax;
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let q = |p: f64| v[((v.len() as f64 - 1.0) * p) as usize];
        println!("n {} p50 {:.3} p90 {:.3} p99 {:.3} p99.9 {:.3} max {:.3}", v.len(), q(0.5), q(0.9), q(0.99), q(0.999), q(1.0));
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("relabel") {
        // relabel IN FIRST COUNT THREADS K=OUT..: 32-byte training records whose score becomes q + K (q - n): q the expected
        // score of the record's own score, n that of the NNUE as the search uses it. A value net trained on them learns to
        // make up for the NNUE's errors in the mix; K = 0.65 / 0.35 is the least squares target of the mix itself.
        return relabel(&args[2..], &eng);
    }
    if args.get(1).map(|s| s.as_str()) == Some("treescore") {
        // treescore SIMS NET...: searches each FEN of stdin with the NNUE alone, then scores the root moves that got
        // 5% of the visits by the mean of each evaluation over the same tree: `fen | move visits nnue net1 net2 ..`,
        // for the side to move at the root. A mix is the weighted sum of two columns.
        let sims: u32 = args[2].parse().expect("simulations");
        let nets: Vec<ValueNet> = args[3..].iter().map(|p| ValueNet::load(p).expect("net")).collect();
        let policy = eng.net.as_ref().expect("MCTS_NET");
        let alone = evaluator(policy, nets.first(), None, 1, eng.qdepth);
        let evals: Vec<_> = nets.iter().map(|n| evaluator(policy, Some(n), None, 0, eng.qdepth)).collect();
        let mut tree = gumbel_search::mcts::fast::FastTree::new();
        for line in io::stdin().lock().lines().map_while(Result::ok) {
            let pos = Position::from_fen_plain(line.trim()).expect("FEN");
            let cfg = Config {
                simulations: sims, gumbel_scale: 0.0, full_gumbel_interior: false, root_puct: true, solver: true, early_stop: false,
                cpuct: 1.8, fpu: 0.3, ptemp: envf("MCTS_PTEMP", 1.0), vspread: envf("MCTS_VSPREAD", 0.0), vref: envf("MCTS_VREF", 0.15), ..Config::default()
            };
            tree.clear();
            tree.search(cfg, &pos, &[], &alone, false);
            for (mv, visits, done, open) in tree.ends(0.05) {
                use gumbel_search::mcts::Evaluator;
                let mean = |e: &McNetEvaluator| {
                    let sum: f64 = open.iter().map(|(p, ours)| {
                        let v = e.evaluate(&Position::from_core_plain(*p), &[]).value as f64;
                        if *ours { v } else { -v }
                    }).sum();
                    (sum + done as f64) / visits as f64
                };
                let cols: Vec<String> = std::iter::once(&alone).chain(&evals).map(|e| format!("{:.5}", mean(e))).collect();
                println!("{}|{} {visits} {}", line.trim(), Position::uci(mv), cols.join(" "));
            }
        }
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("values") {
        // win - loss of MCTS_VNET for each FEN on stdin (check against the trainer)
        let v = eng.vnet.as_ref().expect("MCTS_VNET");
        for line in io::stdin().lock().lines().map_while(Result::ok) {
            let w = v.wdl(&Position::from_fen_plain(line.trim()).expect("FEN"));
            println!("{}|{:.5}", line.trim(), w[0] - w[2]);
        }
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("heldout") {
        // heldout FILE SIZE [N]: policy loss and best-move rate of MCTS_NET on held-out records of SIZE bytes (t80-bootstrap/src/pack.rs), worked
        // out by the engine: with MCTS_QUANT=0 it must be the trainer's figure, without it says what the 8-bit form costs
        let net = eng.net.as_ref().expect("MCTS_NET");
        let data = std::fs::read(&args[2]).expect("records");
        let size: usize = args[3].parse().expect("record size");
        let most = args.get(4).map_or(usize::MAX, |n| n.parse().expect("N"));
        let (mut n, mut loss, mut top) = (0usize, 0f64, 0usize);
        for r in data.chunks_exact(size).take(most) {
            let man = |s: usize| (r[s / 2] >> (4 * (s % 2)) & 15) as usize;
            // the side to move is always White here
            let ranks: Vec<String> = (0..8).rev().map(|y| (0..8).map(|x| b"1PNBRQKpnbrqk"[man(y * 8 + x)] as char).collect()).collect();
            let rights: String = "KQkq".chars().enumerate().filter(|(i, _)| r[32] >> i & 1 != 0).map(|(_, c)| c).collect();
            let fen = format!("{} w {} - {} 1", ranks.join("/"), if rights.is_empty() { "-" } else { &rights }, r[33]);
            let p = Position::from_fen_plain(&fen).unwrap_or_else(|e| panic!("{fen}: {e:?}"));
            let moves = p.legal_moves();
            let logits = net.policy(&p, &moves);
            let word = |at: usize| u16::from_le_bytes([r[at], r[at + 1]]);
            let slots: Vec<(u16, f64)> = (0..64).map(|k| (word(64 + 2 * k), word(192 + 2 * k) as f64)).take_while(|x| x.0 != 0xFFFF).collect();
            assert_eq!(slots.len(), moves.len().min(64), "{fen}"); // (a record holds 64 moves; the trainer knows no others)
            let code = |m: &chesscore::Move| {
                use chesscore::PieceType::*;
                m.from() as u16 | (m.to() as u16) << 6 | match m.promotion() { Some(Knight) => 1, Some(Rook) => 2, Some(Bishop) => 3, _ => 0 } << 12
            };
            let (moves, logits): (Vec<_>, Vec<_>) = moves.iter().zip(logits).filter(|(m, _)| slots.iter().any(|x| x.0 == code(m))).unzip();
            assert_eq!(slots.len(), moves.len(), "{fen}");
            let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let all: f64 = logits.iter().map(|l| ((l - max) as f64).exp()).sum();
            let sum: f64 = slots.iter().map(|x| x.1).sum();
            let mut this = 0.0;
            for (m, l) in moves.iter().zip(&logits) {
                let (_, t) = slots.iter().find(|x| x.0 == code(m)).expect("the move is in the record");
                this -= t / sum * ((l - max) as f64 - all.ln());
                top += (*l == max && slots[0].0 == code(m)) as usize;
            }
            (n, loss) = (n + 1, loss + this);
        }
        println!("{n} positions: loss {:.4}, best move {:.4}", loss / n as f64, top as f64 / n as f64);
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("priors") {
        // priors FILE SIZE EVERY NET..: for every EVERY-th held-out record its position, and for each move the visit share in the record and the prior that
        // each net gives it as played (with MCTS_XCLIP, MCTS_CHECKBONUS and MCTS_PTEMP): `fen;move share prior ..;..`
        use gumbel_search::mcts::Evaluator;
        let nets: Vec<McNet> = args[5..].iter().map(|f| McNet::load(f).expect("net")).collect();
        let evals: Vec<_> = nets.iter().map(|n| evaluator(n, eng.vnet.as_ref(), None, 2, 0)).collect();
        let data = std::fs::read(&args[2]).expect("records");
        let (size, every): (usize, usize) = (args[3].parse().expect("record size"), args[4].parse().expect("EVERY"));
        let temp = envf("MCTS_PTEMP", 1.0);
        let mut out = io::BufWriter::new(io::stdout().lock());
        for r in data.chunks_exact(size).step_by(every) {
            let man = |s: usize| (r[s / 2] >> (4 * (s % 2)) & 15) as usize;
            let ranks: Vec<String> = (0..8).rev().map(|y| (0..8).map(|x| b"1PNBRQKpnbrqk"[man(y * 8 + x)] as char).collect()).collect();
            let rights: String = "KQkq".chars().enumerate().filter(|(i, _)| r[32] >> i & 1 != 0).map(|(_, c)| c).collect();
            let fen = format!("{} w {} - {} 1", ranks.join("/"), if rights.is_empty() { "-" } else { &rights }, r[33]);
            let p = Position::from_fen_plain(&fen).unwrap_or_else(|e| panic!("{fen}: {e:?}"));
            let moves = p.legal_moves();
            if moves.len() < 2 || moves.len() > 64 {
                continue;
            }
            let word = |at: usize| u16::from_le_bytes([r[at], r[at + 1]]);
            let code = |m: &chesscore::Move| {
                use chesscore::PieceType::*;
                m.from() as u16 | (m.to() as u16) << 6 | match m.promotion() { Some(Knight) => 1, Some(Rook) => 2, Some(Bishop) => 3, _ => 0 } << 12
            };
            let share = |m: &chesscore::Move| (0..64).find(|k| word(64 + 2 * k) == code(m)).map_or(0.0, |k| word(192 + 2 * k) as f32);
            let all: f32 = moves.iter().map(share).sum();
            let priors: Vec<Vec<f32>> = evals.iter().map(|e| {
                let l = e.policy(&p, &moves);
                let max = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let x: Vec<f32> = l.iter().map(|l| ((l - max) / temp).exp()).collect();
                let sum: f32 = x.iter().sum();
                x.iter().map(|x| x / sum).collect()
            }).collect();
            write!(out, "{fen}").unwrap();
            for (i, m) in moves.iter().enumerate() {
                write!(out, ";{} {:.5}", chesscore::movegen::move_to_uci(*m), share(m) / all).unwrap();
                priors.iter().for_each(|p| write!(out, " {:.5}", p[i]).unwrap());
            }
            writeln!(out).unwrap();
        }
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("along") {
        // along: for each `position fen .. moves ..` of stdin every position of its line: `line ply|fen|fen after its best captures|is the other side to move there|
        // value of both, of the NNUE, of MCTS_VNET`, each at that end and for the side to move at the position; with the played settings
        use gumbel_search::mcts::Evaluator;
        let net = eng.net.as_ref().expect("MCTS_NET");
        let evals: Vec<_> = [2, 1, 0].iter().map(|&m| evaluator(net, eng.vnet.as_ref(), None, m, eng.qdepth)).collect();
        for (k, line) in io::stdin().lock().lines().map_while(Result::ok).enumerate() {
            let t: Vec<&str> = line.split_whitespace().skip(1).collect();
            let first = t.iter().position(|x| *x == "moves").map_or(t.len(), |i| i + 1);
            for n in first..=t.len() {
                let p = *parse_position(&t[..n]).0.core();
                let (end, odd, exact) = gumbel_search::mcnet::resolved(&p, eng.qdepth);
                let v: Vec<String> = evals.iter().map(|e| exact.map_or_else(|| format!("{:.4}", e.evaluate(&Position::from_core_plain(p), &[]).value), |x| format!("{:.4}", if odd { -x } else { x }))).collect();
                println!("{k} {}|{}|{}|{}|{}", n - first, p.to_fen(), end.to_fen(), odd as u8, v.join(" "));
            }
        }
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("backed") {
        // backed NODES.. < positions: `FastTree::backed` after a search of NODES from an empty tree: `line nodes|move:visits:values,..|..` (`-`: the root)
        for (k, line) in io::stdin().lock().lines().map_while(Result::ok).enumerate() {
            let (p, h) = parse_position(&line.split_whitespace().skip(1).collect::<Vec<_>>());
            for n in &args[2..] {
                eng.forget();
                eng.search(&p, &h, n.parse().expect("nodes"), (None, false));
                let t = eng.fast.as_mut().expect("the compact tree");
                let l: Vec<String> = t.backed().iter().map(|(m, v, x)| format!("{}:{v}:{}", m.map_or("-".into(), chesscore::movegen::move_to_uci), x.map(|x| format!("{x:.4}")).join(","))).collect();
                println!("{k} {n}|{}", l.join("|"));
            }
        }
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("busy") {
        // busy NODES.. < positions: how many nodes of a search from an empty tree get a policy, and how many reach 16, 64 and 256 visits, by size of the search
        println!("simulations positions policies >=4 >=16 >=64 >=256 (a search, mean)");
        let lines: Vec<String> = io::stdin().lock().lines().map_while(Result::ok).filter(|l| l.starts_with("position")).collect();
        for n in &args[2..] {
            let n: u32 = n.parse().expect("nodes");
            let mut sum = [0f64; 5];
            for l in &lines {
                let (p, h) = parse_position(&l.split_whitespace().skip(1).collect::<Vec<_>>());
                eng.forget();
                eng.search(&p, &h, n, (None, false));
                let t = eng.fast.as_mut().expect("the compact tree");
                for (s, least) in sum.iter_mut().zip([1, 4, 16, 64, 256]) {
                    *s += t.busy(least) as f64;
                }
            }
            println!("{n} {} {}", lines.len(), sum.map(|s| format!("{:.0}", s / lines.len() as f64)).join(" "));
        }
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("units") {
        // units NODES EVERY OUT.bits < positions: the active units of MCTS_NET at every EVERY-th policy call of searches of these positions, for t80-bootstrap/regroup
        use gumbel_search::mcnet::{Price, PRICE, PRICING};
        let (nodes, every): (u32, u32) = (args[2].parse().expect("nodes"), args[3].parse().expect("every"));
        PRICING.set(true);
        PRICE.set(Some(Price { net: eng.net.as_ref().expect("MCTS_NET") as *const McNet, fill: true, units: Some((0, every, Vec::new())), played: Default::default() }));
        for line in io::stdin().lock().lines().map_while(Result::ok).filter(|l| l.starts_with("position")) {
            let (p, h) = parse_position(&line.split_whitespace().skip(1).collect::<Vec<_>>());
            eng.forget();
            PRICE.with_borrow_mut(|x| x.as_mut().unwrap().played.clear());
            eng.search(&p, &h, nodes, (None, false));
        }
        let bits = PRICE.take().unwrap().units.unwrap().2;
        std::fs::write(&args[4], bits).expect("the bits");
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("price") {
        // price NODES ROUNDS NET[@BITS[@XCLIP[@halt]]].. < positions: microseconds a simulation of the whole search with each net on the tree of MCTS_NET, one line a
        // position and round; the nets take turns in a new order each time. BITS: MCTS_HEAD.
        use gumbel_search::mcnet::{Price, PRICE, PRICING};
        let (nodes, rounds): (u32, usize) = (args[2].parse().expect("nodes"), args[3].parse().expect("rounds"));
        let nets: Vec<McNet> = args[4..].iter().map(|a| {
            let w: Vec<&str> = a.split('@').collect();
            match w.get(1).filter(|b| !b.is_empty()) { Some(b) => std::env::set_var("MCTS_HEAD", b), None => std::env::remove_var("MCTS_HEAD") }
            if let Some(x) = w.get(2) { std::env::set_var("MCTS_XCLIP", x) }
            let mut n = McNet::load(w[0]).unwrap_or_else(|e| panic!("{e}"));
            n.lighten();
            n
        }).collect();
        let far: Vec<bool> = args[4..].iter().map(|a| a.split('@').nth(3) == Some("halt")).collect(); // a fourth part `halt`: with a halt set that never comes
        let played = eng.net.as_ref().expect("MCTS_NET") as *const McNet;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ std::process::id() as u64;
        PRICING.set(true);
        PRICE.set(Some(Price { net: played, fill: true, units: None, played: Default::default() }));
        for line in io::stdin().lock().lines().map_while(Result::ok).filter(|l| l.starts_with("position")) {
            let (p, h) = parse_position(&line.split_whitespace().skip(1).collect::<Vec<_>>());
            PRICE.with_borrow_mut(|x| { let x = x.as_mut().unwrap(); (x.net, x.fill) = (played, true); x.played.clear(); });
            eng.forget();
            let first = eng.search(&p, &h, nodes, (None, false)).0;
            for _ in 0..rounds {
                let (mut order, mut t): (Vec<usize>, Vec<f64>) = ((0..nets.len()).collect(), vec![0.0; nets.len()]);
                for i in (1..order.len()).rev() {
                    (seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17);
                    order.swap(i, (seed % (i as u64 + 1)) as usize);
                }
                for k in order {
                    PRICE.with_borrow_mut(|x| { let x = x.as_mut().unwrap(); (x.net, x.fill) = (&nets[k], false); });
                    eng.forget();
                    eng.halt = far[k].then(|| Instant::now() + std::time::Duration::from_secs(60));
                    let at = Instant::now();
                    let mv = eng.search(&p, &h, nodes, (None, false)).0;
                    t[k] = at.elapsed().as_secs_f64() * 1e6 / nodes as f64;
                    assert!(mv == first, "another tree");
                }
                println!("{}", t.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(" "));
            }
        }
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("policybench") {
        // policybench < positions (`position ..` lines): microseconds of a policy call of MCTS_NET over the positions of the lines' games, in
        // order as a search meets them (each position and its children), and of the rows of its moves and relations alone
        let net = eng.net.as_ref().expect("net");
        let mut ps: Vec<Position> = Vec::new();
        for line in io::stdin().lock().lines().map_while(Result::ok).filter(|l| l.starts_with("position")) {
            let (p, _) = parse_position(&line.split_whitespace().skip(1).collect::<Vec<_>>());
            ps.extend(p.legal_moves().into_iter().take(12).map(|m| Position::from_core_plain(p.core().play(m))));
            ps.push(p);
        }
        ps.retain(|p| p.legal_moves().len() > 1);
        let mv: Vec<Vec<chesscore::Move>> = ps.iter().map(|p| p.legal_moves()).collect();
        let time = |f: &mut dyn FnMut(usize)| {
            (0..envf("BENCH_ROUNDS", 7.0) as usize).map(|_| {
                let t = Instant::now();
                (0..ps.len()).for_each(&mut *f);
                t.elapsed().as_secs_f64() * 1e6 / ps.len() as f64
            }).fold(f64::INFINITY, f64::min)
        };
        let mut sink = 0f32;
        let all = time(&mut |i| sink += net.policy(&ps[i], &mv[i])[0]);
        let trunk = time(&mut |i| sink += net.trunk_first(&ps[i]));
        let mut rows = [[0u16; 4]; 256];
        let what = time(&mut |i| {
            chesscore::moverow::move_rows(ps[i].core().board(), &mv[i], &mut rows[..mv[i].len()]);
            sink += rows[0][0] as f32;
        });
        let mut r = [0u32; chesscore::relation::MOST];
        let rel = time(&mut |i| sink += chesscore::relation::relations(ps[i].core().board(), false, &mut r).0 as f32);
        println!("{} positions, {:.1} moves: policy {all:.2} us, trunk alone {trunk:.2}, move rows alone {what:.2}, relations alone {rel:.2} (sink {sink:.0})", ps.len(), mv.iter().map(|m| m.len()).sum::<usize>() as f64 / ps.len() as f64);
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("netbench") {
        let net = eng.net.as_ref().expect("net");
        // random walks: the trunk keeps recent positions, so a few repeated ones would cost nothing
        let ps: Vec<Position> = gumbel_search::mcnet::sample_positions(4000);
        let n = 20000;
        let t = Instant::now();
        let mut sink = 0f32;
        for i in 0..n {
            let p = &ps[i % ps.len()];
            sink += net.trunk_first(p);
        }
        let tt = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!("trunk {tt:.2} us");
        if std::env::var("MCTS_L1ONLY").is_ok() { return; }
        let mv: Vec<Vec<chesscore::Move>> = ps.iter().map(|p| p.legal_moves()).collect();
        let t = Instant::now();
        for i in 0..n {
            let k = i % ps.len();
            sink += net.eval(&ps[k], &mv[k]).wdl[0];
        }
        let te = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!("trunk {tt:.2} us, full eval {te:.2} us (sink {sink})");
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("bench") {
        let sims: u32 = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(4000);
        let t = Instant::now();
        let mut total = 0u64;
        for f in BENCH_FENS {
            let p = mkpos(f).unwrap();
            let (mv, info) = eng.search(&p, &[], sims, (None, envf("MCTS_EARLYSTOP", 1.0) != 0.0));
            println!("{f}: {} {info}", mv.map(Position::uci).unwrap_or_default());
            total += sims as u64;
        }
        println!("bench: {total} sims in {:.0} ms = {:.0} sims/s", t.elapsed().as_secs_f64() * 1000.0, total as f64 / t.elapsed().as_secs_f64());
        return;
    }
    let stdin = io::stdin();
    let mut out = io::stdout();
    let mut pos = mkpos(START).unwrap();
    let mut hist: Vec<u64> = Vec::new();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = tokens.first() else { continue };
        match cmd {
            "uci" => {
                writeln!(out, "id name mcts-t80").ok();
                writeln!(out, "id author engine-learning").ok();
                writeln!(out, "option name EvalFile type string default").ok();
                writeln!(out, "option name Sims type spin default 800 min 1 max 10000000").ok();
                writeln!(out, "option name ValueScale type string default 0.1").ok();
                writeln!(out, "option name MaxConsidered type spin default 16 min 1 max 256").ok();
                writeln!(out, "option name GumbelScale type string default 1.0").ok();
                writeln!(out, "option name Hash type spin default {HASH_DEFAULT} min 1 max {HASH_MAX}").ok();
                writeln!(out, "option name Threads type spin default 1 min 1 max 256").ok();
                writeln!(out, "uciok").ok();
            }
            "isready" => {
                // load the nets into memory before the first clock starts
                // (once: some runners ask before every move, and the game's tree must survive that)
                if !eng.warm {
                    let _ = eng.search(&mkpos(START).unwrap(), &[], 64, (None, true));
                    eng.forget();
                    eng.warm = true;
                }
                writeln!(out, "readyok").ok();
            }
            "ucinewgame" => {
                eng.forget();
                pos = mkpos(START).unwrap();
                hist.clear();
            }
            "setoption" => {
                let name = line.split(" name ").nth(1).and_then(|r| r.split(" value ").next()).unwrap_or("").trim().to_string();
                let v = line.split(" value ").nth(1).unwrap_or("").trim().to_string();
                match name.as_str() {
                    "EvalFile" => match McNet::load(&v).and_then(|n| Engine::check(&n, eng.vnet.as_ref(), eng.value_mode).map(|_| n)) {
                        Ok(n) => eng.set_net(Some(n)),
                        Err(e) => {
                            writeln!(out, "info string EvalFile refused, net unchanged: {e}").ok();
                        }
                    },
                    "Sims" => eng.sims = v.parse().unwrap_or(eng.sims),
                    "ValueScale" => eng.vscale = v.parse().unwrap_or(eng.vscale),
                    "MaxConsidered" => eng.considered = v.parse().unwrap_or(eng.considered),
                    "Threads" => {
                        eng.threads = v.parse().unwrap_or(eng.threads).max(1);
                        eng.shared = None; // its cache is sized by the threads
                        eng.warm = false;
                    }
                    "Hash" => {
                        if let Ok(mb) = v.parse() {
                            eng.set_hash(mb);
                        }
                    }
                    "GumbelScale" => eng.gscale = v.parse().unwrap_or(eng.gscale),
                    _ => {}
                }
            }
            "position" => {
                let (p, h) = parse_position(&tokens[1..]);
                pos = p;
                hist = h;
            }
            "go" => {
                writeln!(out, "{}", eng.go(&tokens, &pos, &hist, Instant::now())).ok();
            }
            "quit" => break,
            _ => {}
        }
        out.flush().ok();
    }
}

/// Position and the keys of earlier positions since the last irreversible move.
fn parse_position(tokens: &[&str]) -> (Position, Vec<u64>) {
    let mut pos;
    let mut i;
    if tokens.first() == Some(&"startpos") {
        pos = mkpos(START).unwrap();
        i = 1;
    } else if tokens.first() == Some(&"fen") {
        let fen: Vec<&str> = tokens[1..].iter().take_while(|t| **t != "moves").copied().collect();
        pos = mkpos(&fen.join(" ")).unwrap_or_else(|_| mkpos(START).unwrap());
        i = 1 + fen.len();
    } else {
        return (mkpos(START).unwrap(), Vec::new());
    }
    let mut hist = Vec::new();
    if tokens.get(i) == Some(&"moves") {
        i += 1;
        for text in &tokens[i..] {
            match pos.parse_uci(text) {
                Some(mv) => {
                    hist.push(pos.hash());
                    pos = pos.play(mv);
                    if pos.halfmove_clock() == 0 {
                        hist.clear();
                    }
                }
                None => break,
            }
        }
    }
    (pos, hist)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Held by tests that depend on the environment.
    static ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// After EvalFile the engine answers as one that never had the old net:
    /// no evaluation and no tree of it survives.
    #[test]
    fn a_new_net_starts_clean() {
        let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let nets = concat!(env!("CARGO_MANIFEST_DIR"), "/../t80-bootstrap/nets/");
        let load = |n: &str| Some(McNet::load(format!("{nets}{n}")).unwrap());
        let pos = Position::from_fen_plain(BENCH_FENS[2]).unwrap();
        // PUCT root as in play, so that the tree would be reused
        std::env::set_var("MCTS_ROOTPUCT", "1");
        let ask = |e: &mut Engine| {
            let (mv, info) = e.search(&pos, &[], 400, (None, true));
            (mv.map(Position::uci), info.split(" time").next().unwrap().to_string(), info.split("score ").nth(1).unwrap().split(" nps").next().unwrap().to_string())
        };
        let fresh = ask(&mut Engine::new(load("r3.mcn"), None));
        let mut e = Engine::new(load("r1.mcn"), None);
        let old = ask(&mut e);
        assert!(!e.cache.borrow().is_empty() && e.last.is_some());
        e.set_net(load("r3.mcn"));
        assert_eq!(ask(&mut e), fresh);
        assert_ne!(old, fresh);
        // nor on the shared tree of several threads
        e.threads = 2;
        ask(&mut e);
        assert!(e.shared.is_some());
        e.set_net(load("r1.mcn"));
        assert!(e.shared.is_none());
    }
    /// The evaluator's settings reach every thread: what four threads
    /// evaluated is what one thread computes for the same positions.
    /// (`tests/options.rs` checks every option, with one thread on the shared tree.)
    #[test]
    fn all_threads_evaluate_with_the_options() {
        let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let nets = concat!(env!("CARGO_MANIFEST_DIR"), "/../t80-bootstrap/nets/");
        let load = |n: &str| Some(McNet::load(format!("{nets}{n}")).unwrap());
        let pos = Position::from_fen_plain(BENCH_FENS[2]).unwrap();
        std::env::set_var("MCTS_ROOTPUCT", "1");
        std::env::set_var("MCTS_FAST", "0"); // the compact tree does not fill the engine's cache
        let mut before = gumbel_search::mcnet::EvalCache::default();
        for (k, v) in [("MCTS_QMODE", "1"), ("MCTS_NNUE_SCALE", "200"), ("MCTS_VRESOLVE", "1"), ("MCTS_NRESOLVE", "1")] {
            std::env::set_var(k, v); // on top of the ones before
            let mut e = Engine::new(load("p1b.mcn"), load("v1.mcn").map(ValueNet::Mc));
            e.search(&pos, &[], 5000, (None, false));
            e.threads = 4;
            e.search(&pos, &[], 5000, (None, false));
            let shared = &e.shared.as_ref().expect("the shared tree was used").1;
            let one = e.cache.borrow();
            let both: Vec<(f32, f32)> = one.iter().filter_map(|(k, x)| Some((x.value, shared.value(*k)?))).collect();
            assert!(both.len() > 2000, "{k}: {}", both.len());
            assert!(both.iter().all(|(a, b)| a == b), "{k}");
            assert!(before.is_empty() || one.iter().any(|(k, x)| before.get(k).is_some_and(|y| x.value != y.value)), "{k} changes nothing");
            before = one.clone();
        }
        for k in ["MCTS_FAST", "MCTS_QMODE", "MCTS_NNUE_SCALE", "MCTS_VRESOLVE", "MCTS_NRESOLVE"] {
            std::env::remove_var(k);
        }
    }
    /// A new game measures its speed again.
    #[test]
    fn a_new_game_forgets_the_speed() {
        let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let nets = concat!(env!("CARGO_MANIFEST_DIR"), "/../t80-bootstrap/nets/");
        let mut e = Engine::new(Some(McNet::load(format!("{nets}r3.mcn")).unwrap()), None);
        e.search(&Position::from_fen_plain(BENCH_FENS[2]).unwrap(), &[], 2000, (None, false));
        assert!(e.rate > 0.0);
        e.forget();
        assert_eq!(e.rate, 0.0);
    }
    /// A forced move costs no search, and the tree is there for the move after it.
    #[test]
    fn a_forced_move_keeps_tree_and_speed() {
        let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
        std::env::set_var("MCTS_ROOTPUCT", "1");
        let nets = concat!(env!("CARGO_MANIFEST_DIR"), "/../t80-bootstrap/nets/");
        for threads in [1, 2] {
            let mut e = Engine::new(Some(McNet::load(format!("{nets}r3.mcn")).unwrap()), None);
            e.threads = threads;
            let visits = |e: &Engine| if threads == 1 { e.last.as_ref().unwrap().root_visits() } else { e.shared.as_ref().unwrap().0.root_visits() };
            let start = "fen 3r2k1/5ppp/8/8/8/6P1/P6P/7K w - - 0 1 moves a2a3";
            let at = |moves: &str| parse_position(&format!("{start}{moves}").split(' ').collect::<Vec<_>>());
            let (p, h) = at("");
            assert!(e.only_move(&p, &h).is_none());
            e.search(&p, &h, 6000, (None, false));
            let rate = e.rate;
            // 1...Rd1+ and the king has one square
            let (p, h) = at(" d8d1");
            let (mv, info) = e.only_move(&p, &h).expect("one legal move");
            assert_eq!(mv.map(Position::uci).unwrap(), "h1g2");
            assert!(info.contains(" nodes 1 ") || info.contains(" nodes 0 "), "{info}");
            assert_eq!(e.rate, rate);
            let kept = visits(&e);
            assert!(kept > 50, "{threads} threads: {kept} visits kept");
            // two plies on, the tree is still the one of the first search
            let (p, h) = at(" d8d1 h1g2 d1d2");
            e.search(&p, &h, 100, (None, false));
            assert!(visits(&e) > 101, "{threads} threads: {}", visits(&e));
        }
    }
    /// `go` says when the move is due: by the clock, never without one, and at
    /// once for a forced move (which must not wait for a pruning).
    #[test]
    fn go_sets_when_the_move_is_due() {
        let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
        std::env::set_var("MCTS_ROOTPUCT", "1");
        let nets = concat!(env!("CARGO_MANIFEST_DIR"), "/../t80-bootstrap/nets/");
        let mut e = Engine::new(Some(McNet::load(format!("{nets}r3.mcn")).unwrap()), None);
        let free = Position::from_fen_plain(BENCH_FENS[2]).unwrap();
        let forced = Position::from_fen_plain("k7/8/8/8/8/8/4q3/6K1 w - - 0 1").unwrap();
        for (pos, go, due_ms, halt_ms) in [
            (&free, "go wtime 800 btime 9000", Some(90), Some(360)), // an eighth, less 10; four times that
            (&free, "go wtime 100 btime 9000 winc 1000", Some(10), Some(40)), // a fifth, less 10
            (&free, "go wtime 40 btime 9000 winc 1000", Some(0), Some(4)),
            (&free, "go movetime 103", Some(100), None),
            (&free, "go nodes 200", None, None),
            (&forced, "go wtime 800 btime 800", Some(0), None),
            (&forced, "go nodes 200", Some(0), None),
        ] {
            let t = Instant::now();
            e.due = None;
            let answer = e.go(&go.split(' ').collect::<Vec<_>>(), pos, &[], t);
            assert!(answer.contains("\nbestmove "), "{answer}");
            assert_eq!(e.due, due_ms.map(|ms| t + std::time::Duration::from_millis(ms)), "{go}");
            assert_eq!(e.halt, halt_ms.map(|ms| t + std::time::Duration::from_millis(ms)), "{go}");
        }
    }
    /// A budget far too large for the clock (the speed was wrong, or the machine stalls) ends at the halt, on every tree; without a halt it does not.
    #[test]
    fn a_wrong_speed_loses_no_time() {
        let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
        std::env::set_var("MCTS_ROOTPUCT", "1");
        let nets = concat!(env!("CARGO_MANIFEST_DIR"), "/../t80-bootstrap/nets/");
        let pos = Position::from_fen_plain(BENCH_FENS[2]).unwrap();
        for (threads, fast) in [(1, "1"), (1, "0"), (2, "1"), (2, "0")] {
            std::env::set_var("MCTS_FAST", fast);
            let mut e = Engine::new(Some(McNet::load(format!("{nets}p1b.mcn")).unwrap()), Some(ValueNet::load(&format!("{nets}v1.mcn")).unwrap()));
            e.threads = threads;
            e.rate = 1e6; // a thousand times too fast
            let t = Instant::now();
            let answer = e.go(&"go wtime 1000 btime 1000 winc 0".split(' ').collect::<Vec<_>>(), &pos, &[], t);
            let ms = t.elapsed().as_millis();
            assert!(answer.contains("\nbestmove ") && (400..900).contains(&ms), "{threads} threads, MCTS_FAST={fast}: {ms} ms");
        }
        std::env::remove_var("MCTS_FAST");
    }
    /// `Hash` bounds the tree over a game, with one thread and on the shared
    /// tree; its default is the limits from before the option was read.
    #[test]
    fn hash_limits_the_tree() {
        let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
        std::env::set_var("MCTS_ROOTPUCT", "1");
        let nets = concat!(env!("CARGO_MANIFEST_DIR"), "/../t80-bootstrap/nets/");
        for threads in [1, 2] {
            let mut e = Engine::new(Some(McNet::load(format!("{nets}r3.mcn")).unwrap()), None);
            e.threads = threads;
            let shared = threads > 1;
            let free = (shared.then_some(4_000_000), 400_000 * threads);
            assert_eq!(e.limits(shared), free);
            e.set_hash(16);
            let (Some(most), cap) = e.limits(shared) else { panic!() };
            assert!(most * 1024 <= (16 << 20) || shared && most == 3 * par::CHUNK, "{most}");
            assert!(cap * 300 <= 2 << 20, "the evaluations get an eighth: {cap}");
            // (64 parts, each rounded up)
            let cap = if shared { cap + 64 } else { cap };
            let (mut pos, mut hist) = (Position::from_fen_plain(BENCH_FENS[2]).unwrap(), vec![]);
            for _ in 0..4 {
                let visits = |e: &Engine| if shared { e.shared.as_ref().unwrap().0.root_visits() } else { e.last.as_ref().unwrap().root_visits() };
                let (mv, _) = e.search(&pos, &hist, 40_000, (None, false));
                assert!(visits(&e) >= 40_000, "a full tree does not end the search: {}", visits(&e));
                let (nodes, evals) = if shared { let (t, c) = e.shared.as_ref().unwrap(); (t.capacity(), c.len()) } else { (e.last.as_ref().unwrap().len(), e.cache.borrow().len()) };
                assert!(nodes > most / 3 && nodes <= most && evals > 0 && evals <= cap, "{threads} threads: {nodes} nodes, {evals} evaluations");
                hist.push(pos.hash());
                pos = pos.play(mv.unwrap());
            }
            // when the move is due there is no time to prune
            e.due = Some(Instant::now());
            e.search(&Position::from_fen_plain(BENCH_FENS[3]).unwrap(), &[], 40_000, (None, false));
            let done = if shared { e.shared.as_ref().unwrap().0.root_visits() } else { e.last.as_ref().unwrap().root_visits() };
            assert!(done > 5_000 && done < 40_000, "{threads} threads: {done}");
            e.due = None;
            // with room for it, the memory asked for is what is counted (1400
            // bytes a node were measured on the shared tree, 1100 on the other)
            e.set_hash(1024);
            let (Some(n), c) = e.limits(shared) else { panic!() };
            let mb = (n * if shared { 1400 } else { 1100 } + c * 300) >> 20;
            assert!((1000..=1024).contains(&mb), "{threads} threads: {mb} MB");
            // another value starts with another tree
            e.set_hash(17592186044416);
            assert!(e.shared.is_none() && e.last.is_none() && e.cache.borrow().is_empty());
            assert_eq!(e.limits(shared), { e.set_hash(HASH_MAX); e.limits(shared) });
            assert!(e.limits(shared).0.unwrap() > 48_000_000);
            e.set_hash(HASH_DEFAULT);
            assert_eq!(e.limits(shared), free);
        }
    }
    /// Net combinations that cannot play are refused with a reason.
    #[test]
    fn unplayable_nets_are_refused() {
        let nets = concat!(env!("CARGO_MANIFEST_DIR"), "/../t80-bootstrap/nets/");
        let load = |n: &str| McNet::load(format!("{nets}{n}")).unwrap();
        let (both, policy, value) = (load("r3.mcn"), load("p1.mcn"), load("v1.mcn"));
        let as_value = ValueNet::Mc(load("v1.mcn"));
        assert!(Engine::check(&both, None, 2).is_ok());
        assert!(Engine::check(&policy, Some(&as_value), 2).is_ok());
        assert!(Engine::check(&policy, Some(&as_value), 0).is_ok());
        assert!(Engine::check(&policy, None, 1).is_ok());
        assert!(Engine::check(&policy, None, 2).is_err());
        assert!(Engine::check(&policy, None, 0).is_err());
        assert!(Engine::check(&value, Some(&as_value), 2).is_err());
        // A net without a value head is refused when it is loaded as one.
        assert!(ValueNet::load(&format!("{nets}p1.mcn")).is_err());
    }
}
