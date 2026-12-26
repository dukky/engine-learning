//! Reduced tables for a game: which bytes buy strength. Matches at equal nodes and a replay of fixed games.
use super::*;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

#[derive(Clone, Copy)]
pub(crate) struct Mem {
    pub memlab: i32,
    pub cont: i32,  // -1 full, 0 none, else entries (any number)
    pub cont8: i32, // unit of a signed byte, 0: 16 bits
    pub hist8: i32,
    pub cap8: i32,
    pub counter: i32, // 1 from-to, 2 piece-to, 0 none
    pub threat: i32,
    pub corr: i32, // bits, 0 none
    pub corr8: i32,
    pub tt_bits: i32, // the engine's own table: 2^bits buckets of 64 bytes
    pub tt8: i32,     // else entries of 8 bytes
    pub ways: i32,
    pub age: i32,
    pub qs: i32, // 1: quiescence entries only replace such entries or old ones; 2: never stored
    pub decay: i32,
    pub nodes: i32,
    pub off: i32, // 1 null move, 2 reverse futility, 4 reductions
    pub helpers: i32, // lanes beside the main one
    pub hshare: i32,  // they share the histories too
    pub tag: i32,    // bits of the key compared
    pub coarse: i32, // step of stored scores
    pub l2: i32,     // entries of a second level, asked and written from depth l2k on
    pub l2k: i32,
    pub bank: i32, // node clock: thousands of nodes for the game
    pub inc: i32,  // and nodes more after every move
    pub soft_abs: i32,
    pub soft: i32, // stop after an iteration beyond this many thousandths of the nodes
    pub tm: i32,   // 1 stability, 2 score drop, 4 share of the best move: the clock's rules on `soft`
}
impl Default for Mem {
    fn default() -> Self {
        Mem { memlab: 0, cont: -1, cont8: 0, hist8: 0, cap8: 0, counter: 1, threat: 1, corr: 14, corr8: 0, tt_bits: 18, tt8: 0, ways: 4, age: 10, qs: 0, decay: 1, nodes: 0, off: 0, helpers: 0, hshare: 1, tag: 21, coarse: 0, l2: 0, l2k: 3, bank: 0, inc: 0, soft_abs: 0, soft: 0, tm: 0 }
    }
}
impl Mem {
    #[inline(always)]
    pub fn cont_slot(&self, row: usize, kind: usize, to: usize) -> usize {
        let x = (row * 384 + kind * 64 + to) as u32;
        ((x.wrapping_mul(0x9E3779B1) as u64 * self.cont as u64) >> 32) as usize
    }
    fn parse(text: &str) -> Mem {
        let mut m = Mem { memlab: 1, ..Mem::default() };
        for w in text.split(',').filter(|w| !w.is_empty() && *w != "ref") {
            let (k, v) = w.split_once('=').expect("name=value");
            let v: i32 = v.parse().expect("number");
            match k {
                "cont" => m.cont = v, "cont8" => m.cont8 = v, "hist8" => m.hist8 = v, "cap8" => m.cap8 = v, "counter" => m.counter = v,
                "threat" => m.threat = v, "corr" => m.corr = v, "corr8" => m.corr8 = v, "tt" => m.tt_bits = v, "tt8" => m.tt8 = v,
                "ways" => m.ways = v, "age" => m.age = v, "qs" => m.qs = v, "nodes" => m.nodes = v, "off" => m.off = v, "tag" => m.tag = v, "coarse" => m.coarse = v, "l2" => m.l2 = v, "l2k" => m.l2k = v, "bank" => m.bank = v, "inc" => m.inc = v, "helpers" => m.helpers = v, "hshare" => m.hshare = v, "soft" => m.soft = v, "tm" => m.tm = v,
                _ => panic!("{k}?"),
            }
        }
        m
    }
    fn bytes(&self) -> usize {
        let b = |u: i32| if u > 0 { 1 } else { 2 };
        (if self.tt8 > 0 { self.tt8 as usize * 8 } else { 64 << self.tt_bits })
            + (if self.cont < 0 { 768 * 384 } else { self.cont as usize }) * b(self.cont8)
            + (if self.threat != 0 { 32768 } else { 8192 }) * b(self.hist8)
            + 4608 * b(self.cap8)
            + match self.counter { 1 => 16384, 2 => 1536, _ => 0 }
            + if self.corr > 0 { ((8usize << self.corr) + 1536) * b(self.corr8) } else { 0 }
    }
}

/// 8 bytes an entry: move 15, score 16, depth + 1 6, bound 2, age 3, pv 1, key 21. No evaluation: it is a function of the
/// position, and the evaluation cache has most of them.
/// Counts for the second level and for what old entries are worth: probes, hits by age 0-7, second level asked, found, written.
pub(crate) static COUNT: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
pub(crate) static COUNTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[inline(always)]
fn count(i: usize) { if COUNTING.load(Relaxed) { COUNT[i].fetch_add(1, Relaxed); } }

pub(crate) struct SmallTT { e: Vec<AtomicU64>, sets: u64, ways: usize, age: i32, qs: i32, tag: u64, coarse: i32, l2: Option<Box<SmallTT>>, l2k: i32, now: AtomicU64, second: bool }
const TAG: u64 = (1 << 21) - 1;
#[inline(always)]
fn depth_of(e: u64) -> i32 { (e >> 31 & 63) as i32 - 1 }
#[inline(always)]
fn age_of(e: u64) -> i32 { (e >> 39 & 7) as i32 }
impl SmallTT {
    fn new(m: &Mem) -> Self {
        SmallTT { e: (0..m.tt8).map(|_| AtomicU64::new(0)).collect(), sets: (m.tt8 / m.ways) as u64, ways: m.ways as usize, age: m.age, qs: m.qs,
            tag: (1 << m.tag) - 1, coarse: m.coarse, l2k: m.l2k, now: AtomicU64::new(0), second: m.l2 < 0,
            l2: (m.l2 > 0).then(|| Box::new(SmallTT::new(&Mem { tt8: m.l2, ways: 8, age: 10, qs: 0, l2: -1, tag: 21, coarse: 0, ..*m }))) }
    }
    pub fn clear(&self) { for e in &self.e { e.store(0, Relaxed); } if let Some(l) = &self.l2 { l.clear(); } }
    /// For a node of this depth: the second level is asked when the first has nothing.
    pub fn probe_deep(&self, key: u64, depth: i32) -> Option<tt::TTEntry> {
        let r = self.probe(key);
        if r.is_some() || depth < self.l2k { return r; }
        let l = self.l2.as_ref()?;
        count(9);
        let r = l.probe(key);
        if r.is_some() { count(10); }
        r
    }
    pub fn filled(&self) -> usize { self.e.iter().filter(|e| e.load(Relaxed) != 0).count() }
    #[inline(always)]
    fn set(&self, key: u64) -> &[AtomicU64] {
        let i = (((key >> 32) * self.sets) >> 32) as usize * self.ways;
        &self.e[i..i + self.ways]
    }
    #[inline(always)]
    pub fn probe(&self, key: u64) -> Option<tt::TTEntry> {
        if !self.second { count(0); }
        for e in self.set(key) {
            let e = e.load(Relaxed);
            if e >> 43 & self.tag == key & self.tag && depth_of(e) >= 0 {
                if !self.second { count(1 + ((self.now.load(Relaxed) as i32 - age_of(e)) & 7) as usize); }
                let mv = (e & 0x7fff) as u16;
                return Some(tt::TTEntry {
                    depth: depth_of(e) as i16, score: (e >> 15) as u16 as i16 as i32, static_eval: i16::MIN,
                    bound: match e >> 37 & 3 { 1 => tt::Bound::Lower, 2 => tt::Bound::Upper, _ => tt::Bound::Exact },
                    best: (mv != 0).then(|| Move::from_raw(mv | 0x8000)), pv: e >> 42 & 1 != 0,
                });
            }
        }
        None
    }
    #[allow(clippy::too_many_arguments)]
    pub fn store(&self, key: u64, depth: i32, score: i32, bound: tt::Bound, best: Option<Move>, pv: bool, age: u8) {
        if self.qs == 2 && depth <= 0 { return; }
        let now = (age & 7) as i32;
        self.now.store(now as u64, Relaxed);
        if let Some(l) = &self.l2 { if depth >= self.l2k { count(11); l.store(key, depth, score, bound, best, pv, age); } }
        let set = self.set(key);
        let mut room = set.len(); // 3: entries of depth 0 have only the first quarter of a set
        if self.qs == 3 && depth <= 0 { room /= 4; }
        let (mut victim, mut old, mut value, mut same) = (0, 0u64, i32::MAX, false);
        for (i, s) in set.iter().enumerate().take(room) {
            let e = s.load(Relaxed);
            let d = depth_of(e);
            if d < 0 { if value > i32::MIN { victim = i; old = 0; value = i32::MIN; } continue; }
            if e >> 43 & self.tag == key & self.tag { victim = i; old = e; same = true; break; }
            let v = d - self.age * ((now - age_of(e)) & 7);
            if v < value { victim = i; old = e; value = v; }
        }
        let cd = depth.clamp(0, 61);
        if !same && self.qs == 1 && cd == 0 && value > 0 { return; }
        if same && bound != tt::Bound::Exact && age_of(old) == now && cd + 4 <= depth_of(old) { return; }
        let mut mv = best.map_or(0, |m| m.raw() as u64 & 0x7fff);
        if same && mv == 0 { mv = old & 0x7fff; }
        let pv = pv || (same && old >> 42 & 1 != 0);
        let b = match bound { tt::Bound::Exact => 0u64, tt::Bound::Lower => 1, tt::Bound::Upper => 2 };
        // coarser scores, rounded so that a bound stays true
        let score = if self.coarse > 1 && score.abs() < 28_000 { let c = self.coarse; match b { 1 => score.div_euclid(c) * c, 2 => -((-score).div_euclid(c) * c), _ => (score + c / 2).div_euclid(c) * c } } else { score };
        let sc = score.clamp(-32767, 32767) as i16 as u16 as u64;
        set[victim].store(mv | sc << 15 | ((cd + 1) as u64) << 31 | b << 37 | (now as u64) << 39 | (pv as u64) << 42 | (key & TAG) << 43, Relaxed);
    }
}

/// What evaluation caches of the card's kind (two entries a set, the newer first, 8 bytes an entry) would have missed:
/// one a player, or one for both players of a game.
pub(crate) struct Sim { t: Vec<[u64; 2]>, pub who: usize, pub asked: u64, pub missed: [[u64; 2]; SIZES] }
const SIZES: usize = 7; // 2^10 to 2^16 entries
impl Sim {
    fn new() -> Self { Sim { t: vec![[0; 2]; 3 * SIZES << 15], who: 0, asked: 0, missed: [[0; 2]; SIZES] } }
    pub fn ask(&mut self, key: u64) {
        self.asked += 1;
        for b in 0..SIZES {
            for (k, table) in [self.who, 2].into_iter().enumerate() {
                let s = &mut self.t[((table * SIZES + b) << 15) + (key as usize & ((1 << (9 + b)) - 1))];
                if s[0] != key && s[1] != key { self.missed[b][k] += 1; s[1] = s[0]; s[0] = key; }
            }
        }
    }
}

pub(crate) fn apply(e: &mut EngineState, m: Mem) {
        e.mem = m;
        e.tt = if m.tt8 > 0 { tt::TransTable::sized(0, Some(SmallTT::new(&m))) } else { tt::TransTable::sized(m.tt_bits as u32, None) };
        e.hash_mb = 1;
        e.small_cont = vec![0; m.cont.max(1) as usize];
        e.search_params.threat_history = m.threat != 0;
        e.corr.shift = 14 - m.corr.max(1) as u32;
        e.corr.off = (m.corr == 0) as u32;
        e.corr.unit = m.corr8;
}
/// For the bridge: RD_MEM=tt8=16384,cont=...
pub(crate) fn from_env(e: &mut EngineState) { if let Ok(t) = std::env::var("RD_MEM") { let mut m = Mem::parse(&t); m.memlab = 0;
    /* here soft= is a number of nodes */ m.soft_abs = m.soft; apply(e, m); } }

struct Player { e: hugebox::HugeBox<EngineState>, set: Vec<(String, i32)>, now: Vec<(String, i32)>, low: Vec<(String, i32)> }
impl Player {
    fn new(m: Mem, net: &std::sync::Arc<nnue::Network>) -> Player {
        let mut e = EngineState::new();
        e.nnue_net = Some(net.clone());
        apply(&mut e, m);
        Player { e: hugebox::HugeBox::new(e), set: Vec::new(), now: Vec::new(), low: Vec::new() }
    }
    fn start(&mut self, b: &Board) {
        self.e.clear_for_new_game();
        self.played(b);
    }
    fn played(&mut self, b: &Board) {
        let k = tt::board_hash(b, &self.e.zobrist);
        self.e.position_history.push(k);
    }
    /// move, score, depth, nodes
    fn go(&mut self, b: &mut Board, cache: &mut evalcache::EvalCache, nodes: u64, clocks: [i64; 2]) -> (Option<Move>, i32, i32, u64) {
        std::mem::swap(&mut self.e.eval_cache, cache);
        self.e.last_search_nodes = 0;
        search::LAST_SEARCH_DEPTH.with(|d| d.set(0));
        search::QUIET_SEARCH.with(|q| q.set(true));
        let n = if self.e.mem.nodes > 0 { nodes * self.e.mem.nodes as u64 / 1000 } else { nodes };
        search::SOFT_NODE_LIMIT.with(|s| s.set(if self.e.mem.soft > 0 { nodes * self.e.mem.soft as u64 / 1000 } else { u64::MAX }));
        // the thread's constants are this player's now; its own reduction table and parameters change only with the set
        tunables::reset();
        for (k, v) in &self.low { tunables::set(k, *v); }
        if self.now != self.set {
            for (k, v) in &self.set { uci::handle_setoption(&format!("setoption name {k} value {v}"), &mut self.e); }
            self.now = self.set.clone();
            self.low = self.set.iter().map(|(k, v)| (k.to_ascii_lowercase(), *v)).collect();
        }
        self.e.node_clock = self.e.mem.bank > 0;
        let command = if self.e.node_clock {
            let (own, other) = (clocks[0].max(1), clocks[1].max(1));
            let (w, bl) = if b.side_to_move == Color::White { (own, other) } else { (other, own) };
            format!("go wtime {w} btime {bl} winc {0} binc {0} depth 40", self.e.mem.inc)
        } else { format!("go nodes {n} depth 40") };
        let best = search::handle_go(&command, b, &mut self.e);
        std::mem::swap(&mut self.e.eval_cache, cache);
        let depth = search::LAST_SEARCH_DEPTH.with(|d| d.get());
        let score = if depth > 0 { search::LAST_SEARCH_SCORE.with(|s| s.get()) } else { 0 };
        (best.map(|t| parse_uci_move(b, &t).expect("legal")), score, depth, self.e.last_search_nodes)
    }
}

/// 8 random plies the net calls level within 80; the same for a seed and number.
fn opening(seed: u64, i: usize) -> Board {
    let mut s = seed.wrapping_mul(0xD1342543DE82EF95).wrapping_add(i as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ 0x5851F42D4C957F2D;
    'again: loop {
        let mut b = Board::new();
        b.set_startpos();
        let mut moves = Vec::new();
        for _ in 0..8 {
            b.generate_legal_moves(false, &mut moves);
            if moves.is_empty() { continue 'again; }
            let mv = moves[(tt::splitmix64(&mut s) >> 20) as usize % moves.len()];
            b.make_move(mv);
        }
        b.generate_legal_moves(false, &mut moves);
        if !moves.is_empty() { return b; }
    }
}
fn level(b: &mut Board, p: &mut Player, cache: &mut evalcache::EvalCache) -> bool {
    p.start(b);
    let s = p.go(b, cache, 2000, [0, 0]).1.abs();
    s >= LOW.load(Relaxed) && s <= HIGH.load(Relaxed)
}
/// Openings are taken when the score's size is within these.
static LOW: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
static HIGH: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(80);

/// White's result 0, 1, 2 if the game has ended by the rules before a move.
fn ended(b: &mut Board, keys: &[u64]) -> Option<i32> {
    let mut moves = Vec::new();
    b.generate_legal_moves(false, &mut moves);
    if moves.is_empty() {
        return Some(if b.is_in_check(b.side_to_move) { if b.side_to_move == Color::White { 0 } else { 2 } } else { 1 });
    }
    let last = *keys.last().unwrap();
    if b.halfmove_clock >= 100 || keys.iter().filter(|k| **k == last).count() >= 3 { return Some(1); }
    let c = |k: usize| (b.bb.pieces[0][k] | b.bb.pieces[1][k]).count_ones();
    if c(0) + c(3) + c(4) == 0 && c(1) + c(2) <= 1 { return Some(1); }
    None
}

/// One game; w and b search on their own moves only. Returns White's half points and the moves.
fn game(start: &Board, p: &mut [Player; 2], white: usize, cache: &mut evalcache::EvalCache, nodes: u64, log: &mut dyn FnMut(usize, i32, i32, u64)) -> (i32, Vec<Move>) {
    let mut b = start.clone();
    for q in p.iter_mut() { q.start(&b); }
    let mut keys = vec![tt::board_hash(&b, &p[0].e.zobrist)];
    let (mut high, mut low, mut flat) = (0, 0, 0);
    let mut played = Vec::new();
    // a player without a clock counts as having the other's, for the rule that looks at both
    let of = |k: usize| if p[k].e.mem.bank > 0 { (p[k].e.mem.bank as i64 * 1000, p[k].e.mem.inc as i64) } else { (p[1 - k].e.mem.bank as i64 * 1000, p[1 - k].e.mem.inc as i64) };
    let (mut bank, inc) = ([of(0).0, of(1).0], [of(0).1, of(1).1]);
    loop {
        if let Some(r) = ended(&mut b, &keys) { return (r, played); }
        if played.len() >= 400 { return (1, played); }
        let stm = color_index(b.side_to_move);
        let who = stm ^ white;
        if let Some(s) = &mut cache.sim { s.who = who; }
        let (mv, score, depth, n) = p[who].go(&mut b, cache, nodes, [bank[who], bank[1 - who]]);
        bank[who] += inc[who] - n as i64;
        log(who, score, depth, n);
        let mv = mv.expect("a move");
        let s = if stm == 0 { score } else { -score };
        high = if s >= 1200 { high + 1 } else { 0 };
        low = if s <= -1200 { low + 1 } else { 0 };
        flat = if s.abs() <= 20 { flat + 1 } else { 0 };
        played.push(mv);
        if high >= 8 { return (2, played); }
        if low >= 8 { return (0, played); }
        if played.len() >= 80 && flat >= 16 { return (1, played); }
        b.make_move(mv);
        keys.push(tt::board_hash(&b, &p[0].e.zobrist));
        for q in p.iter_mut() { q.played(&b); }
    }
}

fn show(e: &EngineState, g: usize, ply: usize) {
                                                let nz = |s: &[i16]| s.iter().filter(|x| **x != 0).count();
                        println!("fill game {g} plies {} tt {} hist {} cont {} capture {} counter {} corr {}", ply, e.tt.filled(),
                            nz(e.history.as_flattened().as_flattened().as_flattened().as_flattened()), nz(e.continuation_history.as_flattened().as_flattened()),
                            nz(e.capture_history.as_flattened().as_flattened().as_flattened()), e.counter_moves.iter().flatten().flatten().filter(|m| m.is_some()).count(), e.corr.used());
}
/// "Name=value,..." or a file of "Name value" lines
fn constants(text: &str) -> Vec<(String, i32)> {
    let text = std::fs::read_to_string(text).unwrap_or(text.replace(',', "\n").replace('=', " "));
    text.lines().filter_map(|l| { let mut w = l.split_whitespace(); Some((w.next()?.to_string(), w.next()?.parse().ok()?)) }).collect()
}
fn elo(s: f64) -> f64 { let s = s.clamp(0.002, 0.998); -400.0 * (1.0 / s - 1.0).log10() }

pub(crate) fn run() {
    let a: Vec<String> = std::env::args().skip(2).collect();
    let get = |k: &str, d: &str| a.iter().position(|x| x == k).map_or(d.to_string(), |i| a[i + 1].clone());
    let threads: usize = get("--threads", "3").parse().unwrap();
    let nodes: u64 = get("--nodes", "25000").parse().unwrap();
    let seed: u64 = get("--seed", "1").parse().unwrap();
    let count: usize = get("--n", "20").parse().unwrap();
    let first: usize = get("--first", "0").parse().unwrap();
    LOW.store(get("--low", "0").parse().unwrap(), Relaxed);
    HIGH.store(get("--high", "80").parse().unwrap(), Relaxed);
    COUNTING.store(get("--count", "0") == "1", Relaxed);
    let scores = get("--scores", "");  // a file for every game's scores: "pair white result score score ..." (the mover's view)
    let score_file = Mutex::new((!scores.is_empty()).then(|| std::fs::File::create(&scores).unwrap()));
    let net = std::sync::Arc::new(nnue::Network::embedded());
    let next = AtomicUsize::new(first);
    let t0 = std::time::Instant::now();
    let total = AtomicU64::new(0);
    let spawn = |f: &(dyn Fn() + Sync)| std::thread::scope(|s| {
        for _ in 0..threads { std::thread::Builder::new().stack_size(64 << 20).spawn_scoped(s, f).unwrap(); }
    });
    match a[0].as_str() {
        // memlab match --a CFG --b CFG --n PAIRS --nodes N --seed S --out FILE: appends "pair halfpoints" lines, goes on from them
        "match" => {
            let cfg = [Mem::parse(&get("--a", "ref")), Mem::parse(&get("--b", "ref"))];
            let path = get("--out", "/dev/null");
            let done: std::collections::HashMap<usize, i32> = std::fs::read_to_string(&path).unwrap_or_default().lines()
                .filter_map(|l| { let mut w = l.split_whitespace(); Some((w.next()?.parse().ok()?, w.next()?.parse().ok()?)) }).collect();
            let (side, moves) = ([AtomicU64::new(0), AtomicU64::new(0)], [AtomicU64::new(0), AtomicU64::new(0)]);
            let sets = [constants(&get("--ca", "")), constants(&get("--cb", ""))];
            let results = Mutex::new(done.clone());
            let out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap());
            spawn(&|| {
                let mut p = [Player::new(cfg[0], &net), Player::new(cfg[1], &net)];
                for k in 0..2 { p[k].set = sets[k].clone(); }
                if get("--onetable", "0") == "1" { let t = p[0].e.tt.clone(); p[1].e.tt = t; }
                let mut judge = Player::new(Mem { memlab: 1, tt_bits: 10, ..Mem::default() }, &net);
                let mut cache = evalcache::EvalCache::new();
                if get("--sim", "0") == "1" { cache.sim = Some(Box::new(Sim::new())); }
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= first + count {
                        if let Some(s) = &cache.sim {
                            for b in 0..SIZES { println!("sim entries {} asked {} missed own {:.4} shared {:.4} of nodes, nodes {}", 1024 << b, s.asked, s.missed[b][0] as f64 / total.load(Relaxed) as f64, s.missed[b][1] as f64 / total.load(Relaxed) as f64, total.load(Relaxed)); }
                        }
                        break;
                    }
                    if done.contains_key(&i) { continue; }
                    let mut k = 0;
                    let b = loop { let mut b = opening(seed, i + k * 1_000_000); if level(&mut b, &mut judge, &mut cache) { break b; } k += 1; };
                    let mut sum = 0;
                    for white in 0..2 {
                        let mut line = Vec::new();
                        let (r, _) = game(&b, &mut p, white, &mut cache, nodes, &mut |who, sc, _, n| { line.push(sc.to_string()); total.fetch_add(n, Relaxed); side[who].fetch_add(n, Relaxed); moves[who].fetch_add(1, Relaxed); });
                        sum += if white == 0 { r } else { 2 - r };
                        if let Some(f) = score_file.lock().unwrap().as_mut() { use std::io::Write; writeln!(f, "{i} {white} {r} {}", line.join(" ")).unwrap(); }
                    }
                    results.lock().unwrap().insert(i, sum);
                    use std::io::Write;
                    writeln!(out.lock().unwrap(), "{i} {sum}").unwrap();
                }
            });
            let r = results.into_inner().unwrap();
            let v: Vec<f64> = r.iter().filter(|(k, _)| **k >= first && **k < first + count).map(|x| *x.1 as f64 / 4.0).collect();
            let n = v.len() as f64;
            let m = v.iter().sum::<f64>() / n;
            let sd = (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0) / n).sqrt() * 1.96;
            let mean = |k: usize| side[k].load(Relaxed) as f64 / moves[k].load(Relaxed).max(1) as f64;
            if cfg[0].helpers + cfg[1].helpers > 0 { println!("helpers' nodes: {:.0} for every main search of the helped side", coro::TOTAL.load(Relaxed) as f64 / moves[(cfg[0].helpers == 0) as usize].load(Relaxed) as f64); }
            println!("nodes a move: A {:.0}, B {:.0}; plies a game {:.1}", mean(0), mean(1), (moves[0].load(Relaxed) + moves[1].load(Relaxed)) as f64 / 2.0 / n);
            println!("A {} ({} KB) v B {} ({} KB), {nodes} nodes, {} pairs: Elo {:+.1} ({:+.1} to {:+.1}); {:.0} s, {:.2} M nodes/s", get("--a", "ref"), cfg[0].bytes() / 1024,
                get("--b", "ref"), cfg[1].bytes() / 1024, v.len(), elo(m), elo(m - sd), elo(m + sd), t0.elapsed().as_secs_f64(), total.load(Relaxed) as f64 / t0.elapsed().as_secs_f64() / 1e6);
        }
        // memlab games --n G --nodes N --out FILE: games of the full player, as lines of moves (raw numbers)
        "games" => {
            let lines = Mutex::new(vec![String::new(); count]);
            spawn(&|| {
                let mut p = [Player::new(Mem::parse("ref"), &net), Player::new(Mem::parse("ref"), &net)];
                let mut cache = evalcache::EvalCache::new();
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= first + count { break; }
                    let mut k = 0;
                    let b = loop { let mut b = opening(seed, i + k * 1_000_000); if level(&mut b, &mut p[0], &mut cache) { break b; } k += 1; };
                    let (_, m) = game(&b, &mut p, 0, &mut cache, nodes, &mut |_, _, _, _| {});
                    lines.lock().unwrap()[i - first] = format!("{} {}", i + k * 1_000_000, m.iter().map(|m| m.raw().to_string()).collect::<Vec<_>>().join(" "));
                }
            });
            std::fs::write(get("--out", "games.txt"), lines.into_inner().unwrap().join("\n") + "\n").unwrap();
        }
        // memlab replay --games FILE --seed S --nodes N --a CFG [--every K] --out FILE: "game ply move score depth nodes [touched...]"
        // --cold 1: a search from empty tables each (for the deep reference)
        "replay" => {
            let cfg = Mem::parse(&get("--a", "ref"));
            let every: usize = get("--every", "1").parse().unwrap();
            let fill: usize = get("--fill", "0").parse().unwrap(); // 1: at the end; P > 1: stop at ply P
            let cold = get("--cold", "0") == "1";
            let text = std::fs::read_to_string(get("--games", "games.txt")).unwrap();
            let games: Vec<Vec<usize>> = text.lines().map(|l| l.split_whitespace().map(|w| w.parse().unwrap()).collect()).collect();
            let rows = Mutex::new(Vec::new());
            let evals = AtomicU64::new(0);
            spawn(&|| {
                let mut p = [Player::new(cfg, &net), Player::new(cfg, &net)];
                let mut cache = evalcache::EvalCache::new();
                loop {
                    let g = next.fetch_add(1, Relaxed);
                    if g >= games.len() { break; }
                    let mut b = opening(seed, games[g][0]);
                    for q in p.iter_mut() { q.start(&b); }
                    for (ply, raw) in games[g][1..].iter().enumerate() {
                        if ply % every == 0 || !cold {
                            let q = &mut p[ply & 1];
                            if cold { let h = q.e.position_history.clone(); q.e.clear_for_new_game(); q.e.position_history = h; }
                            let (m, s, d, n) = q.go(&mut b, &mut cache, nodes, [0, 0]);
                            total.fetch_add(n, Relaxed);
                            rows.lock().unwrap().push((g, ply, m.map_or(0, |m| m.raw()), s, d, n));
                        }
                        if fill > 1 && ply == fill { show(&p[0].e, g, ply); break; }
                        b.make_move(Move::from_raw(*raw as u16));
                        for q in p.iter_mut() { q.played(&b); }
                    }
                    // what a player's tables hold at the end of the game
                    if fill == 1 {
                        show(&p[0].e, g, games[g].len() - 1);
                    }
                }
                evals.fetch_add(0, Relaxed);
            });
            let mut rows = rows.into_inner().unwrap();
            rows.sort();
            let text: Vec<String> = rows.iter().map(|r| format!("{} {} {} {} {} {}", r.0, r.1, r.2, r.3, r.4, r.5)).collect();
            std::fs::write(get("--out", "/dev/null"), text.join("\n") + "\n").unwrap();
            let d = rows.iter().map(|r| r.4 as f64).sum::<f64>() / rows.len() as f64;
            if COUNTING.load(Relaxed) { let c: Vec<f64> = COUNT.iter().map(|x| x.load(Relaxed) as f64 / total.load(Relaxed) as f64).collect(); println!("a node: probes {:.3}, hits by age {:.4?}, second level asked {:.4} found {:.4} written {:.4}", c[0], &c[1..9], c[9], c[10], c[11]); }
            println!("{} ({} KB): {} searches, mean depth {:.3}, {:.2} M nodes/s", get("--a", "ref"), cfg.bytes() / 1024, rows.len(), d, total.load(Relaxed) as f64 / t0.elapsed().as_secs_f64() / 1e6);
        }
        // memlab spsa --a CFG --params FILE ("name start low high c_end") --pairs-total N --n PAIRS --out LOG: one pair an iteration,
        // rates as OpenBench's (r_end 0.002, A 10%, alpha 0.602, gamma 0.101), times --rate
        "spsa" => {
            let cfg = Mem::parse(&get("--a", "ref"));
            let rate: f64 = get("--rate", "1").parse().unwrap();
            let spec: Vec<(String, [f64; 4])> = std::fs::read_to_string(get("--params", "")).unwrap().lines().map(|l| {
                let w: Vec<&str> = l.split_whitespace().collect();
                (w[0].to_string(), [w[1].parse().unwrap(), w[2].parse().unwrap(), w[3].parse().unwrap(), w[4].parse().unwrap()])
            }).collect();
            let state = Mutex::new((spec.iter().map(|s| s.1[0]).collect::<Vec<f64>>(), 0usize, 0i64));
            let path = get("--out", "spsa.log");
            // N: iterations of 2 games
            let big = count as f64;
            spawn(&|| {
                let mut p = [Player::new(cfg, &net), Player::new(cfg, &net)];
                let mut judge = Player::new(Mem { memlab: 1, tt_bits: 10, ..Mem::default() }, &net);
                judge.set = spec.iter().map(|s| (s.0.clone(), s.1[0] as i32)).collect();
                let mut cache = evalcache::EvalCache::new();
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= first + count { break; }
                    let mut s = (seed ^ 0xABCD).wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(i as u64);
                    let mut k = 0;
                    let b = loop { let mut b = opening(seed, i + k * 1_000_000); if level(&mut b, &mut judge, &mut cache) { break b; } k += 1; };
                    let it = (i - first + 1) as f64;
                    let c = (big / it).powf(0.101);
                    let theta = state.lock().unwrap().0.clone();
                    let mut sign = vec![0.0; spec.len()];
                    for q in p.iter_mut() { q.set.clear(); }
                    for (j, (name, r)) in spec.iter().enumerate() {
                        sign[j] = if tt::splitmix64(&mut s) >> 40 & 1 == 1 { 1.0 } else { -1.0 };
                        for (w, q) in p.iter_mut().enumerate() {
                            let x = theta[j] + if w == 0 { 1.0 } else { -1.0 } * sign[j] * c * r[3];
                            let u = (tt::splitmix64(&mut s) >> 11) as f64 / (1u64 << 53) as f64;
                            q.set.push((name.clone(), (x + u).floor().clamp(r[1], r[2]) as i32));
                        }
                    }
                    let mut net_wins = 0;
                    for white in 0..2 {
                        let (r, _) = game(&b, &mut p, white, &mut cache, nodes, &mut |_, _, _, n| { total.fetch_add(n, Relaxed); });
                        net_wins += if white == 0 { r - 1 } else { 1 - r };
                    }
                    let mut st = state.lock().unwrap();
                    for (j, (_, r)) in spec.iter().enumerate() {
                        let step = rate * 0.002 * r[3] * ((0.1 * big + big) / (0.1 * big + it)).powf(0.602) / c;
                        st.0[j] = (st.0[j] + sign[j] * step * net_wins as f64).clamp(r[1], r[2]);
                    }
                    st.1 += 1; st.2 += (net_wins as i64).abs();
                    if st.1 % 250 == 0 {
                        let text: Vec<String> = spec.iter().zip(&st.0).map(|(s, x)| format!("{} {:.2}", s.0, x)).collect();
                        std::fs::write(&path, format!("# {} pairs {:.0} s\n{}\n", st.1, t0.elapsed().as_secs_f64(), text.join("\n"))).unwrap();
                        use std::io::Write;
                        let line: Vec<String> = st.0.iter().map(|x| format!("{x:.2}")).collect();
                        writeln!(std::fs::OpenOptions::new().create(true).append(true).open(format!("{path}.trace")).unwrap(), "{} {}", st.1, line.join(" ")).unwrap();
                    }
                }
            });
        }
        // Training games by datagen.rs's rules, searches limited as --a says: "game first_ply result end move,score,depth,nodes ..." (the mover's view).
        // memlab selfplay --a CFG --n G --nodes N --seed S --out FILE
        "selfplay" => {
            let cfg = Mem::parse(&get("--a", "ref"));
            let lines = Mutex::new(std::collections::BTreeMap::new());
            spawn(&|| {
                let mut p = Player::new(cfg, &net);
                let mut probe = Player::new(Mem { memlab: 1, ..Mem::default() }, &net);
                let mut cache = evalcache::EvalCache::new();
                loop {
                    let g = next.fetch_add(1, Relaxed);
                    if g >= first + count { break; }
                    let mut b = Board::new();
                    let start = study_opening(seed, g, &mut b, &mut p, &mut probe);
                    let (mut run, mut sign, mut draws, mut result, mut end) = (0, 0, 0, 0, "cap");
                    let mut bank = [cfg.bank as i64 * 1000; 2];
                    let mut moves = Vec::new();
                    let mut line = Vec::new();
                    for ply in start..400 {
                        let white = b.side_to_move == Color::White;
                        b.generate_legal_moves(false, &mut moves);
                        if moves.is_empty() { end = "stalemate"; if b.is_in_check(b.side_to_move) { end = "mate"; result = if white { -1 } else { 1 }; } break; }
                        if b.halfmove_clock >= 100 { end = "fifty"; break; }
                        if datagen::threefold(&p.e, b.halfmove_clock) { end = "repetition"; break; }
                        if datagen::insufficient_material(&b) { end = "material"; break; }
                        let who = !white as usize;
                        let (mv, score, depth, n) = p.go(&mut b, &mut cache, nodes, [bank[who], bank[1 - who]]);
                        bank[who] += cfg.inc as i64 - n as i64;
                        total.fetch_add(n, Relaxed);
                        let mv = mv.expect("a move");
                        line.push(format!("{},{score},{depth},{n}", mv.raw()));
                        let s = if white { score } else { -score };
                        if s.abs() >= MATE_SCORE - 1000 { result = s.signum(); end = "adj_mate"; break; }
                        if s.abs() >= 1000 {
                            if s.signum() == sign { run += 1; } else { sign = s.signum(); run = 1; }
                            if run >= 4 { result = sign; end = "adj_win"; break; }
                        } else { run = 0; sign = 0; }
                        if ply >= 80 && s.abs() <= 10 { draws += 1; if draws >= 10 { end = "adj_draw"; break; } } else { draws = 0; }
                        b.make_move(mv);
                        p.played(&b);
                    }
                    lines.lock().unwrap().insert(g, format!("{g} {start} {result} {end} {}", line.join(" ")));
                }
            });
            let l = lines.into_inner().unwrap();
            let searches: usize = l.values().map(|x| x.split_whitespace().count() - 4).sum();
            println!("{}: {} games, {searches} searches, {:.0} nodes a search, {:.2} M nodes/s", get("--a", "ref"), l.len(), total.load(Relaxed) as f64 / searches as f64, total.load(Relaxed) as f64 / t0.elapsed().as_secs_f64() / 1e6);
            std::fs::write(get("--out", "/dev/null"), l.into_values().collect::<Vec<_>>().join("\n") + "\n").unwrap();
        }
        // Every position of such games searched as --a says, the games' own moves played: "game ply move score depth nodes check noisy"
        // memlab walk --games FILE --seed S --a CFG --nodes N [--every K] [--cold 1] --out FILE; with --cold only every K-th position, from empty tables
        "walk" => {
            let cfg = Mem::parse(&get("--a", "ref"));
            let every: usize = get("--every", "1").parse().unwrap();
            let cold = get("--cold", "0") == "1";
            let text = std::fs::read_to_string(get("--games", "")).unwrap();
            let games: Vec<(usize, Vec<u16>)> = text.lines().map(|l| {
                let w: Vec<&str> = l.split_whitespace().collect();
                (w[0].parse().unwrap(), w[4..].iter().map(|x| x.split(',').next().unwrap().parse().unwrap()).collect())
            }).collect();
            let out = Mutex::new(std::io::BufWriter::new(std::fs::File::create(get("--out", "/dev/null")).unwrap()));
            let searches = AtomicUsize::new(0);
            spawn(&|| {
                let mut p = Player::new(cfg, &net);
                let mut probe = Player::new(Mem { memlab: 1, ..Mem::default() }, &net);
                let mut cache = evalcache::EvalCache::new();
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= games.len() { break; }
                    let (g, list) = &games[i];
                    let mut b = Board::new();
                    study_opening(seed, *g, &mut b, &mut p, &mut probe);
                    let mut bank = [cfg.bank as i64 * 1000; 2];
                    let mut rows = String::new();
                    for (ply, raw) in list.iter().enumerate() {
                        if !cold || (ply + g) % every == 0 {
                            if cold { let h = p.e.position_history.clone(); p.e.clear_for_new_game(); p.e.position_history = h; }
                            let who = (b.side_to_move != Color::White) as usize;
                            let (m, s, d, n) = p.go(&mut b, &mut cache, nodes, [bank[who], bank[1 - who]]);
                            bank[who] += cfg.inc as i64 - n as i64;
                            total.fetch_add(n, Relaxed); searches.fetch_add(1, Relaxed);
                            let m = m.expect("a move");
                            let noisy = m.is_en_passant() || m.promotion().is_some() || b.squares[m.to() as usize].is_some();
                            rows += &format!("{g} {ply} {} {s} {d} {n} {} {}\n", m.raw(), b.is_in_check(b.side_to_move) as u8, noisy as u8);
                        }
                        b.make_move(Move::from_raw(*raw));
                        p.played(&b);
                    }
                    use std::io::Write;
                    let mut o = out.lock().unwrap(); o.write_all(rows.as_bytes()).unwrap(); o.flush().unwrap();
                }
            });
            println!("{}: {} searches, {:.0} nodes a search, {:.2} M nodes/s", get("--a", "ref"), searches.load(Relaxed), total.load(Relaxed) as f64 / searches.load(Relaxed) as f64, total.load(Relaxed) as f64 / t0.elapsed().as_secs_f64() / 1e6);
        }
        _ => panic!("match, games, replay, spsa, selfplay or walk"),
    }
}
/// datagen.rs's opening of game g of a seed; leaves the player with empty tables and the opening in its history.
fn study_opening(seed: u64, g: usize, b: &mut Board, p: &mut Player, probe: &mut Player) -> usize {
    search::SOFT_NODE_LIMIT.with(|s| s.set(u64::MAX));
    search::QUIET_SEARCH.with(|q| q.set(true));
    let mut rng = datagen::splitmix64(datagen::splitmix64(seed) ^ g as u64);
    datagen::random_opening(b, &mut p.e, &mut probe.e, "go nodes 1000", 8, &mut rng)
}
