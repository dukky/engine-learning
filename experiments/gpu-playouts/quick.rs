//! Quick games from the position after each candidate move (experiment gpu-playouts).
use super::*;
use memlab::{ended, Mem, Player};
use std::io::Write;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

/// Scores are kept after these many plies.
const MARKS: [usize; 13] = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128];

struct Root { id: usize, board: Board, keys: Vec<u64> }
/// "id material move move ...": the game from the start position
fn root(line: &str, z: &Zobrist) -> Root {
    let mut w = line.split_whitespace();
    let id = w.next().unwrap().parse().unwrap();
    w.next();
    let mut board = Board::new();
    board.set_startpos();
    let mut keys = vec![tt::board_hash(&board, z)];
    for m in w {
        let mv = parse_uci_move(&mut board, m).expect("legal");
        board.make_move(mv);
        keys.push(tt::board_hash(&board, z));
    }
    Root { id, board, keys }
}
fn fresh(p: &mut Player, keys: &[u64]) { p.e.clear_for_new_game(); p.e.position_history.extend_from_slice(keys); }

/// A search from empty tables with only `moves` at the root (none: all).
fn think(p: &mut Player, cache: &mut evalcache::EvalCache, r: &Root, nodes: u64, moves: &[String]) -> (Option<Move>, i32, i32, u64) {
    fresh(p, &r.keys);
    std::mem::swap(&mut p.e.eval_cache, cache);
    search::QUIET_SEARCH.with(|q| q.set(true));
    search::SOFT_NODE_LIMIT.with(|s| s.set(u64::MAX));
    search::LAST_SEARCH_DEPTH.with(|d| d.set(0));
    let mut b = r.board.clone();
    let only = if moves.is_empty() { String::new() } else { format!(" searchmoves {}", moves.join(" ")) };
    let best = search::handle_go(&format!("go nodes {nodes} depth 60{only}"), &mut b, &mut p.e);
    std::mem::swap(&mut p.e.eval_cache, cache);
    (best.and_then(|t| parse_uci_move(&mut b, &t)), search::LAST_SEARCH_SCORE.with(|s| s.get()), search::LAST_SEARCH_DEPTH.with(|d| d.get()), p.e.last_search_nodes)
}
fn unit(s: &mut u64) -> f64 { (tt::splitmix64(s) >> 11) as f64 / (1u64 << 53) as f64 }

/// One quick game from `start`, as arm "games" plays them (two random plies, node limits +-50%): result for side `us` or -1 and its score at the cut.
#[allow(clippy::too_many_arguments)]
fn one(p: &mut Player, probe: &mut Player, cache: &mut evalcache::EvalCache, start: &Board, keys0: &[u64], known: &mut std::collections::HashMap<u64, Vec<(Move, f64)>>,
       s: &mut u64, nodes: f64, cutat: usize, us: usize) -> (i32, i32, u64) {
    fresh(p, keys0);
    let (mut b, mut keys) = (start.clone(), keys0.to_vec());
    let (mut high, mut low, mut flat, mut used, mut n) = (0, 0, 0, 0u64, 0usize);
    let ours = |r: i32| if us == 0 { r } else { 2 - r };
    loop {
        if let Some(r) = ended(&mut b, &keys) { return (ours(r), 0, used); }
        if n >= 400 { return (1, 0, used); }
        let mv = if n < 2 {
            let list = known.entry(*keys.last().unwrap()).or_insert_with(|| {
                let mut moves = Vec::new();
                b.generate_legal_moves(false, &mut moves);
                moves.iter().map(|m| {
                    let mut d = b.clone();
                    d.make_move(*m);
                    let mut keys = keys.clone();
                    keys.push(tt::board_hash(&d, &probe.e.zobrist));
                    let v = match ended(&mut d, &keys) {
                        Some(1) => 0,
                        Some(_) => 30000,
                        None => { probe.e.position_history.clear(); probe.e.position_history.extend_from_slice(&keys); let x = probe.go(&mut d, cache, 100); used += x.3; -x.1 }
                    };
                    (*m, v as f64)
                }).collect()
            });
            let mut best = (list[0].0, f64::MIN);
            for (m, v) in list.iter() { let x = v - 10.0 * (-(unit(s).max(1e-300)).ln()).ln(); if x > best.1 { best = (*m, x); } }
            best.0
        } else {
            let (m, sc, _, x) = p.go(&mut b, cache, (nodes * (0.5 + unit(s))) as u64);
            used += x;
            let v = if color_index(b.side_to_move) == us { sc } else { -sc };
            if n - 1 >= cutat { return (-1, v, used); }
            high = if v >= 600 { high + 1 } else { 0 };
            low = if v <= -600 { low + 1 } else { 0 };
            flat = if v.abs() <= 10 { flat + 1 } else { 0 };
            if high >= 4 { return (2, v, used); }
            if low >= 4 { return (0, v, used); }
            if n >= 60 && flat >= 12 { return (1, v, used); }
            m.expect("a move")
        };
        b.make_move(mv);
        keys.push(tt::board_hash(&b, &p.e.zobrist));
        p.played(&b);
        n += 1;
    }
}

fn helper(get: &dyn Fn(&str, &str) -> String, num: &dyn Fn(&str, f64) -> f64, nodes: u64, net: &std::sync::Arc<nnue::Network>) -> Helper {
    Helper {
        aux: Player::new(Mem::parse(&format!("tt={}", get("--tt", "15"))), net), quick: Player::new(Mem::parse("tt=9,cont=0,corr=10"), net),
        probe: Player::new(Mem::parse("tt=8,cont=0,corr=0"), net), within: num("--within", 25.0) as i32, games: num("--games", 60.0) as usize,
        qn: num("--qnodes", 100.0), cutat: num("--cut", 16.0) as usize, slope: num("--slope", 0.0059), nodes,
    }
}
/// Everything `from` has learnt, for searches that must leave `from` as it is.
fn copy_state(to: &mut Player, from: &Player) {
    to.e.tt.copy_from(&from.e.tt);
    to.e.history = from.e.history;
    to.e.counter_moves = from.e.counter_moves;
    to.e.continuation_history = from.e.continuation_history;
    to.e.capture_history = from.e.capture_history;
    *to.e.corr = *from.e.corr;
    to.e.searches_since_decay = from.e.searches_since_decay;
    to.e.position_history.clear();
    to.e.position_history.extend_from_slice(&from.e.position_history);
}
struct Helper { aux: Player, quick: Player, probe: Player, within: i32, games: usize, qn: f64, cutat: usize, slope: f64, nodes: u64 }
impl Helper {
    /// The other good moves with their scores, from a copy of the main player's tables taken after its search; the own move first.
    fn rivals(&mut self, main: &Player, cache: &mut evalcache::EvalCache, b: &Board, own: Move, sc: i32) -> (Vec<(Move, i32)>, u64) {
        let mut found = vec![(own, sc)];
        let mut used = 0;
        let mut left = Vec::new();
        b.clone().generate_legal_moves(false, &mut left);
        copy_state(&mut self.aux, main);
        while found.len() < 3 {
            left.retain(|x| found.iter().all(|f| f.0 != *x));
            if left.is_empty() { break; }
            std::mem::swap(&mut self.aux.e.eval_cache, cache);
            search::QUIET_SEARCH.with(|q| q.set(true));
            search::SOFT_NODE_LIMIT.with(|s| s.set(u64::MAX));
            search::LAST_SEARCH_DEPTH.with(|d| d.set(0));
            let mut c = b.clone();
            let only: Vec<String> = left.iter().map(|m| move_to_uci(*m)).collect();
            let best = search::handle_go(&format!("go nodes {} depth 40 searchmoves {}", self.nodes, only.join(" ")), &mut c, &mut self.aux.e);
            std::mem::swap(&mut self.aux.e.eval_cache, cache);
            used += self.aux.e.last_search_nodes;
            let v = search::LAST_SEARCH_SCORE.with(|s| s.get());
            if v < sc - self.within || v.abs() > 20000 { break; }
            found.push((parse_uci_move(&mut c, &best.unwrap()).unwrap(), v.min(sc)));
        }
        (found, used)
    }
    fn value(&mut self, cache: &mut evalcache::EvalCache, b: &Board, keys: &[u64], m: Move, s: &mut u64) -> (f64, u64) {
        let us = color_index(b.side_to_move);
        let mut c = b.clone();
        c.make_move(m);
        let mut ks = keys.to_vec();
        ks.push(tt::board_hash(&c, &self.quick.e.zobrist));
        let (mut known, mut v, mut used) = (std::collections::HashMap::new(), 0.0, 0);
        for _ in 0..self.games {
            let (r, last, x) = one(&mut self.quick, &mut self.probe, cache, &c, &ks, &mut known, s, self.qn, self.cutat, us);
            used += x;
            v += if r >= 0 { r as f64 / 2.0 } else { 1.0 / (1.0 + (-self.slope * last as f64).exp()) };
        }
        (v / self.games as f64, used)
    }
}

pub(crate) fn run() {
    let a: Vec<String> = std::env::args().skip(2).collect();
    let get = |k: &str, d: &str| a.iter().position(|x| x == k).map_or(d.to_string(), |i| a[i + 1].clone());
    let num = |k: &str, d: f64| get(k, &d.to_string()).parse::<f64>().unwrap();
    let threads = num("--threads", 6.0) as usize;
    let nodes = num("--nodes", 2.75e6) as u64;
    let text = std::fs::read_to_string(get("--pos", "")).unwrap();
    let skip = num("--first", 0.0) as usize;
    let lines: Vec<&str> = text.lines().skip(skip).take(num("--n", 1e9) as usize).collect();
    let net = std::sync::Arc::new(nnue::Network::embedded());
    // finished work is not repeated: a line starts with "id" or "id move"
    let path = get("--out", "/dev/null");
    let old = std::fs::read_to_string(&path).unwrap_or_default();
    let done: std::collections::HashSet<String> = old.lines().filter_map(|l| l.strip_prefix("done ").map(String::from)).collect();
    let out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap());
    let (next, total, t0) = (AtomicUsize::new(0), AtomicU64::new(0), std::time::Instant::now());
    let spawn = |f: &(dyn Fn() + Sync)| std::thread::scope(|s| {
        for _ in 0..threads { std::thread::Builder::new().stack_size(64 << 20).spawn_scoped(s, f).unwrap(); }
    });
    // candidates of a position: "cand id move score depth"
    let mut cands: Vec<(usize, String)> = Vec::new();
    if !["cands", "rivals", "match"].contains(&a[0].as_str()) {
        for l in std::fs::read_to_string(get("--cands", "")).unwrap().lines() {
            let w: Vec<&str> = l.split_whitespace().collect();
            if w[0] == "cand" { cands.push((w[1].parse().unwrap(), w[2].to_string())); }
        }
    }
    match a[0].as_str() {
        // best move, then the best without it, ... while within --within of the first
        "cands" => {
            let (within, most, high) = (num("--within", 25.0) as i32, num("--most", 3.0) as usize, num("--high", 150.0) as i32);
            spawn(&|| {
                let mut p = Player::new(Mem::parse("tt=20"), &net);
                let mut cache = evalcache::EvalCache::new();
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= lines.len() { break; }
                    let r = root(lines[i], &p.e.zobrist);
                    if done.contains(&r.id.to_string()) { continue; }
                    let mut left = Vec::new();
                    r.board.clone().generate_legal_moves(false, &mut left);
                    let mut left: Vec<String> = left.iter().map(|m| move_to_uci(*m)).collect();
                    let mut text = String::new();
                    let mut first = 0;
                    let mut n = 0;
                    for k in 0..=most {
                        if left.is_empty() { break; }
                        let (m, s, d, used) = think(&mut p, &mut cache, &r, nodes, if k == 0 { &[] } else { &left });
                        total.fetch_add(used, Relaxed);
                        if k == 0 { first = s; }
                        let m = move_to_uci(m.unwrap());
                        let inside = k < most && s.abs() < 20000 && first.abs() <= high && s >= first - within;
                        text += &format!("{} {} {m} {s} {d}\n", if inside { "cand" } else { "out" }, r.id);
                        if !inside { break; }
                        n += 1;
                        left.retain(|x| *x != m);
                    }
                    if n < 2 { text = text.replace("cand", "alone"); }
                    write!(out.lock().unwrap(), "{text}done {}\n", r.id).unwrap();
                }
            });
        }
        // one search of the position with the candidates only at the root (--each 0), or one for each candidate alone (--each 1)
        "search" => {
            let each = num("--each", 0.0) == 1.0;
            let mut jobs: Vec<(usize, Vec<String>)> = Vec::new();
            for (id, m) in &cands {
                if !each { if let Some(j) = jobs.last_mut() { if j.0 == *id { j.1.push(m.clone()); continue; } } }
                jobs.push((*id, vec![m.clone()]));
            }
            let find: std::collections::HashMap<usize, &str> = lines.iter().map(|l| (l.split(' ').next().unwrap().parse().unwrap(), *l)).collect();
            spawn(&|| {
                let mut p = Player::new(Mem::parse(&format!("tt={}", get("--tt", "20"))), &net);
                let mut cache = evalcache::EvalCache::new();
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= jobs.len() { break; }
                    let Some(l) = find.get(&jobs[i].0) else { continue };
                    let name = format!("{} {}", jobs[i].0, jobs[i].1.join(","));
                    if done.contains(&name) { continue; }
                    let r = root(l, &p.e.zobrist);
                    let (m, s, d, used) = think(&mut p, &mut cache, &r, nodes, &jobs[i].1);
                    total.fetch_add(used, Relaxed);
                    write!(out.lock().unwrap(), "best {} {} {s} {d}\ndone {name}\n", r.id, move_to_uci(m.unwrap())).unwrap();
                }
            });
        }
        // --games G from every candidate, both sides the same player with one set of tables.
        // --jitter J: every search gets nodes * (1 - J .. 1 + J); --rand P: in the first P plies every legal move gets a search of
        // --child nodes, and the best after adding noise of --temp cp (Gumbel) is played; --leaf N: then one search of N nodes, no game
        // Output: "g id move game result plies nodes | scores at MARKS", seen from the side that chose the candidate;
        // result 0, 1, 2; -1 if cut at --plies.
        "games" => {
            let cfg = Mem::parse(&get("--a", "ref"));
            let games = num("--games", 100.0) as usize;
            let from = num("--from", 0.0) as usize;
            let (jitter, rand, child, temp) = (num("--jitter", 0.5), num("--rand", 0.0) as usize, num("--child", 50.0) as u64, num("--temp", 10.0));
            let (leaf, most) = (num("--leaf", 0.0) as u64, num("--plies", 400.0) as usize);
            let (win, win_run) = (num("--win", 600.0) as i32, num("--winrun", 4.0) as i32);
            let find: std::collections::HashMap<usize, &str> = lines.iter().map(|l| (l.split(' ').next().unwrap().parse().unwrap(), *l)).collect();
            let block = num("--block", games as f64) as usize;
            let jobs: Vec<(usize, usize)> = (0..games.div_ceil(block)).flat_map(|g| (0..cands.len()).map(move |c| (c, g * block))).collect();
            let plies = AtomicU64::new(0);
            // --vary FILE ("name value low high unit"): every game has constants of its own, up to --spread units away
            let vary: Vec<(String, [f64; 4])> = std::fs::read_to_string(get("--vary", "/dev/null")).unwrap().lines().map(|l| {
                let w: Vec<&str> = l.split_whitespace().collect();
                (w[0].to_string(), [1, 2, 3, 4].map(|i| w[i].parse().unwrap()))
            }).collect();
            let spread = num("--spread", 2.0);
            spawn(&|| {
                let mut p = Player::new(cfg, &net);
                let mut probe = Player::new(Mem::parse("tt=8,cont=0,corr=0"), &net);
                let mut cache = evalcache::EvalCache::new();
                loop {
                    let j = next.fetch_add(1, Relaxed);
                    if j >= jobs.len() { break; }
                    let (c, g0) = jobs[j];
                    let (id, m) = &cands[c];
                    let Some(l) = find.get(id) else { continue };
                    let name = format!("{id} {m} {}", g0 + from);
                    if done.contains(&name) { continue; }
                    let mut r = root(l, &p.e.zobrist);
                    let us = color_index(r.board.side_to_move);
                    let mv = parse_uci_move(&mut r.board, m).unwrap();
                    r.board.make_move(mv);
                    r.keys.push(tt::board_hash(&r.board, &p.e.zobrist));
                    let mut known: std::collections::HashMap<u64, Vec<(Move, f64)>> = Default::default();
                    let mut text = String::new();
                    for g in g0 + from..(g0 + block).min(games) + from {
                        let mut s = (*id as u64).wrapping_mul(0xD1342543DE82EF95) ^ (mv.raw() as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (g as u64).wrapping_mul(0x2545F4914F6CDD1D);
                        tt::splitmix64(&mut s);
                        fresh(&mut p, &r.keys);
                        if !vary.is_empty() {
                            p.set = vary.iter().map(|(n, v)| (n.clone(), (v[0] + (2.0 * unit(&mut s) - 1.0) * spread * v[3]).round().clamp(v[1], v[2]) as i32)).collect();
                        }
                        let mut b = r.board.clone();
                        let mut keys = r.keys.clone();
                        let mut marks = String::new();
                        let (mut high, mut low, mut flat, mut used, mut n) = (0, 0, 0, 0u64, 0usize);
                        let result = loop {
                            if let Some(r) = ended(&mut b, &keys) { break r; }
                            if n >= most { break -1; }
                            let stm = color_index(b.side_to_move);
                            let sign = if stm == us { 1 } else { -1 };
                            let mv = if n < rand {
                                let k = *keys.last().unwrap();
                                let list = known.entry(k).or_insert_with(|| {
                                    let mut moves = Vec::new();
                                    b.generate_legal_moves(false, &mut moves);
                                    moves.iter().map(|m| {
                                        let mut d = b.clone();
                                        d.make_move(*m);
                                        let mut keys = keys.clone();
                                        keys.push(tt::board_hash(&d, &probe.e.zobrist));
                                        let v = match ended(&mut d, &keys) {
                                            Some(1) => 0,
                                            Some(_) => 30000,
                                            None => { probe.e.position_history.clear(); probe.e.position_history.extend_from_slice(&keys); let x = probe.go(&mut d, &mut cache, child); used += x.3; -x.1 }
                                        };
                                        (*m, v as f64)
                                    }).collect()
                                });
                                let mut best = (list[0].0, f64::MIN);
                                for (m, v) in list.iter() {
                                    let x = v - temp * (-(unit(&mut s).max(1e-300)).ln()).ln();
                                    if x > best.1 { best = (*m, x); }
                                }
                                best.0
                            } else {
                                let k = if leaf > 0 { leaf } else { nodes } as f64 * (1.0 - jitter + 2.0 * jitter * unit(&mut s));
                                let (m, sc, _, x) = p.go(&mut b, &mut cache, k as u64);
                                used += x;
                                let v = sc * sign;
                                if leaf > 0 { marks = format!(" {v}"); break -1; }
                                if MARKS.contains(&(n + 1 - rand)) { marks += &format!(" {v}"); }
                                let w = if us == 0 { v } else { -v }; // White's
                                high = if w >= win { high + 1 } else { 0 };
                                low = if w <= -win { low + 1 } else { 0 };
                                flat = if w.abs() <= 10 { flat + 1 } else { 0 };
                                if high >= win_run { break 2; }
                                if low >= win_run { break 0; }
                                if n >= 60 && flat >= 12 { break 1; }
                                m.expect("a move")
                            };
                            b.make_move(mv);
                            keys.push(tt::board_hash(&b, &p.e.zobrist));
                            p.played(&b);
                            n += 1;
                        };
                        total.fetch_add(used, Relaxed);
                        plies.fetch_add(n as u64, Relaxed);
                        let ours = if result < 0 || us == 0 { result } else { 2 - result };
                        text += &format!("g {id} {m} {g} {ours} {n} {used} |{marks}\n");
                    }
                    write!(out.lock().unwrap(), "{text}done {name}\n").unwrap();
                }
            });
            eprintln!("{} plies", plies.load(Relaxed));
        }
        // Offline data for the weights: the last four own moves of the game are searched first, so that the tables are warm as in play.
        // "riv id k move score value" for the own move (k = 0) and its rivals
        "rivals" => {
            spawn(&|| {
                let full = format!("tt={}", get("--tt", "15"));
                let mut p = Player::new(Mem::parse(&full), &net);
                let mut h = helper(&get, &num, nodes, &net);
                let mut cache = evalcache::EvalCache::new();
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= lines.len() { break; }
                    let words: Vec<&str> = lines[i].split_whitespace().collect();
                    if done.contains(words[0]) { continue; }
                    let mut r = root(&words[..words.len().saturating_sub(8).max(2)].join(" "), &p.e.zobrist);
                    let rest = &words[words.len().saturating_sub(8).max(2)..];
                    fresh(&mut p, &r.keys);
                    for (j, w) in rest.iter().enumerate() {
                        if (rest.len() - j) % 2 == 0 { total.fetch_add(p.go(&mut r.board, &mut cache, nodes).3, Relaxed); }
                        let mv = parse_uci_move(&mut r.board, w).unwrap();
                        r.board.make_move(mv);
                        r.keys.push(tt::board_hash(&r.board, &p.e.zobrist));
                        p.played(&r.board);
                    }
                    let (m, sc, _, x) = p.go(&mut r.board, &mut cache, nodes);
                    total.fetch_add(x, Relaxed);
                    let mut text = String::new();
                    if sc.abs() <= 400 {
                        let (found, x) = h.rivals(&p, &mut cache, &r.board, m.unwrap(), sc);
                        total.fetch_add(x, Relaxed);
                        let mut s = (r.id as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15);
                        if found.len() > 1 { for (k, (m, v)) in found.iter().enumerate() {
                            let (q, x) = h.value(&mut cache, &r.board, &r.keys, *m, &mut s);
                            total.fetch_add(x, Relaxed);
                            text += &format!("cand {} {} {v} {k} {q:.5}\n", r.id, move_to_uci(*m));
                        } }
                    }
                    write!(out.lock().unwrap(), "{text}done {}\n", words[0]).unwrap();
                }
            });
        }
        // The repaired match. A is the same search as B, untouched; beside it, a rival is played only if
        //   wb * (its value - the own move's value) > wa * (own score - its score) + lead,   lead > 0,
        // so the own move wins every tie. Rivals that would need a difference of more than --most points are not tried.
        // --plain 1: no helper at all. --shuffle 1: the values are dealt at random.
        "match" => {
            let (pairs, from, book) = (num("--pairs", 100.0) as usize, num("--from", 0.0) as usize, num("--book", 16.0) as usize);
            let (wa, wb, lead, most) = (num("--wa", 0.0), num("--wb", 0.0), num("--lead", 0.0), num("--most", 1.0));
            let (shuffle, plain) = (num("--shuffle", 0.0) == 1.0, num("--plain", 0.0) == 1.0);
            let (asked, switched, moves, extra) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
            spawn(&|| {
                let full = format!("tt={}", get("--tt", "15"));
                let mut p = [Player::new(Mem::parse(&full), &net), Player::new(Mem::parse(&full), &net)];
                let mut h = helper(&get, &num, nodes, &net);
                let mut cache = evalcache::EvalCache::new();
                loop {
                    let g = from + next.fetch_add(1, Relaxed);
                    if g >= from + pairs { break; }
                    if done.contains(&g.to_string()) { continue; }
                    let words: Vec<&str> = lines[g % lines.len()].split_whitespace().collect();
                    let start = root(&words[..words.len().min(2 + book)].join(" "), &p[0].e.zobrist);
                    let mut text = format!("m {g}");
                    let (mut ch, mut mo) = (0, 0);
                    for a_side in 0..2usize {
                        let mut s = (g as u64 * 2 + a_side as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15);
                        let mut b = start.board.clone();
                        let mut keys = start.keys.clone();
                        for q in p.iter_mut() { fresh(q, &keys); }
                        let (mut high, mut low, mut flat, mut n, mut print) = (0, 0, 0, 0usize, 0u64);
                        let white = loop {
                            if let Some(r) = ended(&mut b, &keys) { break r; }
                            if n >= 400 { break 1; }
                            let stm = color_index(b.side_to_move);
                            let k = (stm != a_side) as usize;
                            let (m, sc, _, x) = p[k].go(&mut b, &mut cache, nodes);
                            total.fetch_add(x, Relaxed);
                            // every move, score and node count of the game
                            print = (print ^ (m.map_or(0, |m| m.raw() as u64) << 48 ^ (sc as u32 as u64) << 24 ^ x)).wrapping_mul(0xD1342543DE82EF95).rotate_left(29);
                            let w = if stm == 0 { sc } else { -sc };
                            high = if w >= 800 { high + 1 } else { 0 };
                            low = if w <= -800 { low + 1 } else { 0 };
                            flat = if w.abs() <= 10 { flat + 1 } else { 0 };
                            if high >= 4 { break 2; }
                            if low >= 4 { break 0; }
                            if n >= 70 && flat >= 12 { break 1; }
                            let mut mv = m.expect("a move");
                            if k == 0 { mo += 1; }
                            if k == 0 && !plain && sc.abs() <= 400 {
                                let (mut found, x) = h.rivals(&p[0], &mut cache, &b, mv, sc);
                                extra.fetch_add(x, Relaxed);
                                let mut first = true;
                                found.retain(|f| std::mem::take(&mut first) || wb == 0.0 || wa * (sc - f.1) as f64 + lead < wb * most);
                                if found.len() > 1 {
                                    asked.fetch_add(1, Relaxed);
                                    let mut value: Vec<f64> = found.iter().map(|f| { let (v, x) = h.value(&mut cache, &b, &keys, f.0, &mut s); extra.fetch_add(x, Relaxed); v }).collect();
                                    if shuffle { for i in (1..value.len()).rev() { value.swap(i, (unit(&mut s) * (i + 1) as f64) as usize); } }
                                    let mut best = (0, 0.0);
                                    for i in 1..found.len() { let x = wb * (value[i] - value[0]) - wa * (sc - found[i].1) as f64 - lead; if x > best.1 { best = (i, x); } }
                                    if best.0 != 0 { ch += 1; mv = found[best.0].0; }
                                }
                            }
                            b.make_move(mv);
                            keys.push(tt::board_hash(&b, &p[0].e.zobrist));
                            for q in p.iter_mut() { q.played(&b); }
                            n += 1;
                        };
                        text += &format!(" {} {print:016x}", if a_side == 0 { white } else { 2 - white });
                    }
                    switched.fetch_add(ch, Relaxed); moves.fetch_add(mo, Relaxed);
                    write!(out.lock().unwrap(), "{text} {ch} {mo}\ndone {g}\n").unwrap();
                }
            });
            let f = |x: &AtomicU64| x.load(Relaxed) as f64;
            eprintln!("A's moves {}, quick games asked at {:.3}, changed {:.4}, extra nodes a move {:.0}", f(&moves), f(&asked) / f(&moves).max(1.0), f(&switched) / f(&moves).max(1.0), f(&extra) / f(&moves).max(1.0));
        }
        _ => panic!("cands, search, games, rivals or match"),
    }
    let t = t0.elapsed().as_secs_f64();
    eprintln!("{:.0} s, {:.1} G nodes, {:.2} M nodes/s", t, total.load(Relaxed) as f64 / 1e9, total.load(Relaxed) as f64 / t / 1e6);
}
