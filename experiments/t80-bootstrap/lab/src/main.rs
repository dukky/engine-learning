//! What does a change of shape add to a trained policy net? A screen on the CPU, without a graphics card: several arms are trained
//! side by side on the same positions, from today's net on, and compared on the held-out file. No dependencies.
//!
//! policy-lab NET.mcn VAL.rel STEPS THREADS LR ARM... < `convert unpack .. finerel`
//!
//! An arm is a sum of parts, e.g. `l4+rel2`; `control` has none:
//!   l4     four second layers, by number of men; b4 also four heads        kind   head rows by kind of the piece that moves
//!   rel2   relation rows into the second layer                             rel1   ... into the first 512 units of the first layer
//!   ctrl   who controls each empty square (cheapest attacker of either side), into the second layer: 2,304 rows
//!   xray   attacks through one blocker, whoever's it is, into the second layer: 69,888 rows
//!   hv     a second row for each move, by moving piece, captured piece and target square (2,304 rows), added to its first
//!   hc     another one, by moving piece, state of the target square and target square (3,072 rows). State: the cheapest enemy attacker (none, pawn,
//!          minor, other) and whether another piece of ours covers it
//!   ha     another one, by moving piece, the dearest enemy piece it attacks from its new square (none, pawn .. queen, king = check) and target square (2,688)
//!   hf     another one, by moving piece, state of the square it leaves (as in hc) and that square (3,072)
//!   m64, m128  the rows hv, hc, ha, hf see only the first 64 or 128 of the 256 hidden units
//!   deep   a third layer 256 -> 256                                        wide   2,048 more units (LAB_WIDE=NET.mcn, frozen)
//!   first  the first layer is trained too (else frozen: then the result is a floor)
//! Optimiser: AdamW, cosine to 0; what is there already has peak rate LR, new parts LAB_NEW (1e-3). Rows without a gradient are left alone.
//! LAB_SCRATCH=H1: every arm starts from nothing at that width, with train2.py's start and its three levels of input rows (base, coarse state, fine
//! state), and learns everything; LR is then the rate of all. This ranks ideas better: from the finished net with a frozen first layer 2,048 more units found
//! 0.004 where they are known to be worth 0.020 (31 Dec). `first` is implied. Two arms at a time keep the memory down.
//! LAB_OUT=PREFIX writes each arm as an MCNET4 file (not `rel1`, `wide`, `ctrl`, `xray`).
use std::io::Read;

const REC: usize = 640;
const H2: usize = 256;
const NPOL: usize = 4162;
const RELS: usize = 75040;
const R1: usize = 512;
const BATCH: usize = 4096;
type V = [f32; H2];

fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    // (one flat loop: in blocks of 16 the compiler vectorised across the blocks, with gathers, 30 times slower)
    y.iter_mut().zip(x).for_each(|(y, x)| *y = a.mul_add(*x, *y));
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 16];
    for (a, b) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0) {
        for k in 0..16 {
            s[k] = a[k].mul_add(b[k], s[k]);
        }
    }
    s.iter().sum()
}

/// A table of rows with AdamW moments and a gradient per thread; only rows with a gradient are stepped.
struct Table {
    w: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    n: usize,
    new: bool,
}
struct Grad {
    g: Vec<f32>,
    on: Vec<bool>,
    rows: Vec<u32>,
}
impl Table {
    fn new(w: Vec<f32>, n: usize, new: bool) -> Table {
        let k = w.len();
        Table { w, m: vec![0.0; k], v: vec![0.0; k], n, new }
    }
    fn grad(&self) -> Grad {
        Grad { g: vec![0.0; self.w.len()], on: vec![false; self.w.len() / self.n.max(1)], rows: Vec::new() }
    }
    fn row(&self, r: usize) -> &[f32] {
        &self.w[r * self.n..(r + 1) * self.n]
    }
}
impl Grad {
    fn row(&mut self, r: usize, n: usize) -> &mut [f32] {
        if !self.on[r] {
            self.on[r] = true;
            self.rows.push(r as u32);
        }
        &mut self.g[r * n..(r + 1) * n]
    }
}

fn step(t: &mut Table, gs: &mut [&mut Grad], lr: f32, at: i32, threads: usize) {
    let n = t.n;
    let (a, rest) = gs.split_first_mut().unwrap();
    for b in rest.iter_mut() {
        for r in std::mem::take(&mut b.rows) {
            let r = r as usize;
            b.on[r] = false;
            axpy_all(a.row(r, n), &b.g[r * n..(r + 1) * n]);
            b.g[r * n..(r + 1) * n].fill(0.0);
        }
    }
    let mut rows = std::mem::take(&mut a.rows);
    rows.sort_unstable();
    let (c1, c2) = (1.0 / (1.0 - 0.9f32.powi(at)), 1.0 / (1.0 - 0.999f32.powi(at)));
    let (w, m, v, g) = (P(t.w.as_mut_ptr()), P(t.m.as_mut_ptr()), P(t.v.as_mut_ptr()), P(a.g.as_mut_ptr()));
    std::thread::scope(|s| {
        for part in rows.chunks(rows.len().div_ceil(threads).max(1)) {
            s.spawn(move || {
                no_denormals();
                let (w, m, v, g) = (w, m, v, g);
                for &r in part {
                    // SAFETY: each row belongs to one thread.
                    let x = |p: P| unsafe { std::slice::from_raw_parts_mut({ p }.0.add(r as usize * n), n) };
                    for (((w, m), v), g) in x(w).iter_mut().zip(x(m)).zip(x(v)).zip(x(g)) {
                        *m += 0.1 * (*g - *m);
                        *v += 0.001 * (*g * *g - *v);
                        *w = *w * (1.0 - lr * 1e-5) - lr * *m * c1 / ((*v * c2).sqrt() + 1e-8);
                        *g = 0.0;
                    }
                }
            });
        }
    });
    rows.iter().for_each(|&r| a.on[r as usize] = false);
}
#[derive(Clone, Copy)]
struct P(*mut f32);
unsafe impl Send for P {}
fn axpy_all(y: &mut [f32], x: &[f32]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += x);
}

struct Net {
    h1: usize,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    wp: Vec<f32>, // a row per move
    bp: Vec<f32>,
    levels: bool,
}
fn load(path: &str) -> Net {
    let d = std::fs::read(path).unwrap();
    assert_eq!(&d[..8], b"MCNET2\0\0");
    let word = |i: usize| u32::from_le_bytes(d[8 + 4 * i..12 + 4 * i].try_into().unwrap()) as usize;
    assert_eq!((word(0), word(1), word(3)), (2, 1, H2));
    let h1 = word(2);
    let mut o = 24;
    let mut take = |n: usize| {
        let v: Vec<f32> = d[o..o + 4 * n].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        o += 4 * n;
        v
    };
    let (w1, b1, w2, b2, p, bp) = (take(13828 * h1), take(h1), take(h1 * H2), take(H2), take(H2 * NPOL), take(NPOL));
    let wp = (0..NPOL * H2).map(|i| p[i % H2 * NPOL + i / H2]).collect();
    Net { h1, w1, b1, w2, b2, wp, bp, levels: false }
}

/// Rows of the three levels in one table: 772 of base, 4,608 of the coarse states, 13,824 of the fine ones.
const LEVELS: usize = 772 + 4608 + 13824;
fn three(r: usize) -> [usize; 3] {
    let (st, ps) = (r / 768, r % 768);
    let kind = ps / 64 % 6;
    let (att, dfd) = (st % 6, st / 6);
    let coarse = (att > 0) as usize + (att > 0 && att <= [0, 1, 1, 2, 3, 0][kind]) as usize + 3 * (dfd > 0) as usize;
    [ps, 772 + coarse * 768 + ps, 772 + 4608 + r]
}
/// train2.py's start, with our own random numbers.
fn scratch(h1: usize) -> Net {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut u = |n: usize, s: f64| -> Vec<f32> {
        (0..n).map(|_| {
            (x ^= x << 13, x ^= x >> 7, x ^= x << 17);
            (((x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * s) as f32
        }).collect()
    };
    let (a, b, c) = (772f64.powf(-0.5), (h1 as f64).powf(-0.5), (H2 as f64).powf(-0.5));
    let mut w1 = u(772 * h1, a);
    w1.resize(LEVELS * h1, 0.0);
    Net { h1, w1, b1: u(h1, a), w2: u(h1 * H2, b), b2: u(H2, b), wp: u(NPOL * H2, c), bp: u(NPOL, c), levels: true }
}

const CTRL: usize = 64 * 36;
const HV: usize = 6 * 6 * 64;
const HC: usize = 6 * 8 * 64;
const HA: usize = 6 * 7 * 64;
const EXTRA: usize = 4;
const XRAY: usize = 2 * 2912 * 12;
const RAYS: [(i32, i32); 8] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];

/// First of the reachable squares of each slider (bishop, rook, queen) and square.
fn first_pair() -> &'static [[usize; 64]; 3] {
    static T: std::sync::OnceLock<[[usize; 64]; 3]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [[0; 64]; 3];
        let mut n = 0;
        for k in 0..3 {
            for s in 0..64 {
                t[k][s] = n;
                n += (0..64).filter(|&v| reaches(k, s, v)).count();
            }
        }
        assert_eq!(n, 2912);
        t
    })
}
fn reaches(k: usize, a: usize, b: usize) -> bool {
    let (f, r) = ((a % 8).abs_diff(b % 8), (a / 8).abs_diff(b / 8));
    a != b && (k != 1 && f == r || k != 0 && (f == 0 || r == 0))
}

/// Rows of `ctrl` and `xray` for a board of the record (1 to 6 ours, 7 to 12 theirs, our pawns move up).
fn control(b: &[usize; 64], ctrl: &mut Vec<u32>, xray: &mut Vec<u32>) -> ([[u8; 64]; 2], [u8; 64]) {
    // cheapest attacker of each square: 0 none, 1 pawn, 2 minor, 3 rook, 4 queen, 5 king
    let mut c = [[0u8; 64]; 2];
    let mut ours = [0u8; 64];
    let class = [1u8, 2, 2, 3, 4, 5];
    for a in 0..64 {
        if b[a] == 0 {
            continue;
        }
        let (side, k) = ((b[a] - 1) / 6, (b[a] - 1) % 6);
        let (f, r) = ((a % 8) as i32, (a / 8) as i32);
        let on = |f: i32, r: i32| ((0..8).contains(&f) && (0..8).contains(&r)).then(|| (r * 8 + f) as usize);
        let mut hit = |s: usize| {
            ours[s] += (side == 0) as u8;
            let x = &mut c[side][s];
            *x = if *x == 0 { class[k] } else { (*x).min(class[k]) };
        };
        match k {
            0 => [-1, 1].iter().filter_map(|d| on(f + d, r + if side == 0 { 1 } else { -1 })).for_each(&mut hit),
            1 => [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)].iter().filter_map(|d| on(f + d.0, r + d.1)).for_each(&mut hit),
            5 => RAYS.iter().filter_map(|d| on(f + d.0, r + d.1)).for_each(&mut hit),
            _ => {
                for d in &RAYS[if k == 2 { 4 } else { 0 }..if k == 3 { 4 } else { 8 }] {
                    let mut through = false;
                    for i in 1..8 {
                        let Some(s) = on(f + d.0 * i, r + d.1 * i) else { break };
                        if !through {
                            hit(s);
                        }
                        if b[s] != 0 {
                            if through {
                                let q = k - 2;
                                let pair = first_pair()[q][a] + (0..s).filter(|&v| reaches(q, a, v)).count();
                                xray.push(((side * 2912 + pair) * 12 + b[s] - 1) as u32);
                                break;
                            }
                            through = true;
                        }
                    }
                }
            }
        }
    }
    ctrl.extend((0..64).filter(|&s| b[s] == 0 && c[0][s] + c[1][s] > 0).map(|s| (s * 36 + c[0][s] as usize * 6 + c[1][s] as usize) as u32));
    (c, ours)
}

/// The dearest enemy piece that a piece of ours on `t`, come from `f`, attacks: 0 none, 1 pawn .. 6 king.
fn attacks(b: &[usize; 64], kind: usize, f: usize, t: usize) -> usize {
    let at = |df: i32, dr: i32| {
        let (x, y) = ((t % 8) as i32 + df, (t / 8) as i32 + dr);
        ((0..8).contains(&x) && (0..8).contains(&y)).then(|| (y * 8 + x) as usize)
    };
    let enemy = |s: usize| b[s].saturating_sub(6);
    match kind {
        0 => [-1, 1].iter().filter_map(|&d| at(d, 1)).map(enemy).max().unwrap_or(0),
        1 => [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)].iter().filter_map(|d| at(d.0, d.1)).map(enemy).max().unwrap_or(0),
        5 => RAYS.iter().filter_map(|d| at(d.0, d.1)).map(enemy).max().unwrap_or(0),
        _ => RAYS[if kind == 2 { 4 } else { 0 }..if kind == 3 { 4 } else { 8 }].iter()
            .map(|d| (1..8).map_while(|i| at(d.0 * i, d.1 * i)).find(|&s| b[s] != 0 && s != f).map_or(0, enemy)).max().unwrap_or(0),
    }
}

#[derive(Default, Clone)]
struct Pos {
    more: Vec<[u16; EXTRA]>, // rows of `hv`, `hc`, `ha` and `hf` of each move
    ctrl: Vec<u32>,
    xray: Vec<u32>,
    all: Vec<u32>, // `three` of every row
    rows: Vec<u16>,
    rel: Vec<u32>,
    head: Vec<(u16, u8, f32)>, // move row, kind, target
    class: usize,
}
fn up_pair(ff: i32, tf: i32) -> usize {
    let mut k = 0;
    for f in 0..8 {
        for t in [f - 1, f, f + 1] {
            if (0..8).contains(&t) {
                if (f, t) == (ff, tf) {
                    return k;
                }
                k += 1;
            }
        }
    }
    0
}
fn decode(r: &[u8], more: bool) -> Pos {
    let u = |o: usize| u16::from_le_bytes([r[o], r[o + 1]]) as usize;
    let man = |s: usize| (r[s / 2] >> (4 * (s % 2)) & 15) as usize;
    let mut p = Pos::default();
    for s in 0..64 {
        if man(s) != 0 {
            p.rows.push(((r[320 + s] as usize % 18) * 768 + (man(s) - 1) * 64 + s) as u16);
        }
    }
    let men = p.rows.len();
    let b: Option<[usize; 64]> = more.then(|| std::array::from_fn(man));
    let maps = b.as_ref().map(|b| control(b, &mut p.ctrl, &mut p.xray));
    p.class = (men > 12) as usize + (men > 18) as usize + (men > 25) as usize;
    (0..4).filter(|i| r[32] >> i & 1 != 0).for_each(|i| p.rows.push(13824 + i as u16));
    p.all = p.rows.iter().flat_map(|&r| if r < 13824 { three(r as usize).map(|x| x as u32).to_vec() } else { vec![r as u32 - 13824 + 768] }).collect();
    let mut sum = 0.0;
    for k in 0..64 {
        let c = u(64 + 2 * k);
        if c == 0xFFFF {
            break;
        }
        let (f, t, q) = (c & 63, c >> 6 & 63, c >> 12 & 3);
        let row = if q > 0 { 4096 + up_pair((f % 8) as i32, (t % 8) as i32) * 3 + q - 1 } else { f * 64 + t };
        let x = u(192 + 2 * k) as f32;
        sum += x;
        p.head.push((row as u16, (man(f) - 1) as u8, x));
        if let Some((c, ours)) = &maps {
            let kind = man(f) - 1;
            let pawn_takes = kind == 0 && f % 8 != t % 8;
            let victim = if man(t) > 6 { man(t) - 6 } else { pawn_takes as usize }.min(5); // 0 none, 1 pawn (en passant too) .. 5 queen
            // the piece itself covers its target, but for a pawn that goes straight on, and castling
            let own = ours[t] as usize - (ours[t] > 0 && (kind != 0 || pawn_takes) && !(kind == 5 && f.abs_diff(t) == 2)) as usize;
            let state = [0, 1, 2, 3, 3, 3][c[1][t] as usize] * 2 + (own > 0) as usize;
            let becomes = [kind, 1, 3, 2][q]; // (code 2 is a rook; a queen's promotion counts as a pawn's move, as in the first row)
            let far = attacks(b.as_ref().unwrap(), becomes, f, t);
            let from = [0, 1, 2, 3, 3, 3][c[1][f] as usize] * 2 + (ours[f] > 0) as usize;
            p.more.push([((kind * 6 + victim) * 64 + t) as u16, ((kind * 8 + state) * 64 + t) as u16, ((kind * 7 + far) * 64 + t) as u16, ((kind * 8 + from) * 64 + f) as u16]);
        }
    }
    p.head.iter_mut().for_each(|h| h.2 /= sum.max(1e-9));
    let (n, own) = (u(384), u(386));
    p.rel.extend((0..n).map(|k| (u(388 + 2 * k) + if k < own { 0 } else { 37520 }) as u32));
    p
}

/// Tables: 0 second layers, 1 their bias, 2 heads, 3 their bias, 4 rel2, 5 rel1, 6 third layer, 7 its bias, 8 first layer, 9 its bias, 10 ctrl, 11 xray, 12 hv, 13 hc, 14 ha, 15 hf.
struct Arm {
    name: String,
    classes: usize,
    b4: bool,
    kind: bool,
    first: bool,
    mc: usize, // hidden units that the further rows of a move see
    t: Vec<Table>,
    g: Vec<Vec<Grad>>, // [thread][table]
}
struct Room {
    pre: Vec<f32>,
    a: Vec<f32>,
    on: Vec<u16>,
    da: Vec<f32>,
}

impl Arm {
    fn new(name: &str, net: &Net, wide: usize, threads: usize) -> Arm {
        let has = |x: &str| name.split('+').any(|y| y == x) || x == "first" && net.levels;
        let classes = if has("l4") || has("b4") { 4 } else { 1 };
        let mut w2 = net.w2.clone();
        if has("wide") {
            w2.resize((net.h1 + wide) * H2, 0.0);
        }
        let heads = if has("b4") { 4 } else if has("kind") { 6 } else { 1 };
        let old = |w: Vec<f32>, n| Table::new(w, n, false);
        let new = |on: bool, k: usize, n| Table::new(vec![0.0; if on { k } else { 0 }], n, true);
        let mut third = new(has("deep"), H2 * H2, H2);
        third.w.iter_mut().enumerate().filter(|(i, _)| i / H2 == i % H2).for_each(|(_, w)| *w = 1.0);
        let t = vec![
            old(w2.repeat(classes), H2), old(net.b2.repeat(classes), H2), old(net.wp.repeat(heads), H2), old(net.bp.repeat(heads), 1),
            new(has("rel2"), RELS * H2, H2), new(has("rel1"), RELS * R1, R1), third, new(has("deep"), H2, H2),
            old(if has("first") { net.w1.clone() } else { Vec::new() }, net.h1), old(if has("first") { net.b1.clone() } else { Vec::new() }, net.h1),
            new(has("ctrl"), CTRL * H2, H2), new(has("xray"), XRAY * H2, H2),
            new(has("hv"), HV * H2, H2), new(has("hc"), HC * H2, H2),
            new(has("ha"), HA * H2, H2), new(has("hf"), HC * H2, H2),
        ];
        let g = (0..threads).map(|_| t.iter().map(|t| t.grad()).collect()).collect();
        Arm { name: name.into(), classes, b4: has("b4"), kind: has("kind"), first: has("first"), mc: if has("m64") { 64 } else if has("m128") { 128 } else { H2 }, t, g }
    }

    /// Loss of a position; with `g`, its gradient is added there, times `scale`.
    #[allow(clippy::too_many_arguments)]
    fn run(&self, p: &Pos, net: &Net, pre: &[f32], act: &(Vec<u16>, Vec<f32>), room: &mut Room, wide: &(Vec<u16>, Vec<f32>), mut g: Option<&mut Vec<Grad>>, scale: f32) -> f32 {
        let h1 = net.h1;
        let t = &self.t;
        let c = if self.classes > 1 { p.class } else { 0 };
        // first layer
        let live = self.first || !t[5].w.is_empty();
        if live {
            if self.first {
                room.pre.copy_from_slice(&t[9].w);
                if net.levels {
                    p.all.iter().for_each(|&r| axpy(&mut room.pre, 1.0, t[8].row(r as usize)));
                } else {
                    p.rows.iter().for_each(|&r| axpy(&mut room.pre, 1.0, t[8].row(r as usize)));
                }
            } else {
                room.pre.copy_from_slice(pre);
            }
            if !t[5].w.is_empty() {
                p.rel.iter().for_each(|&r| axpy(&mut room.pre[..R1], 1.0, t[5].row(r as usize)));
            }
        }
        if live {
            compact(&room.pre, &mut room.on, &mut room.a);
        } else {
            (room.on.clear(), room.a.clear());
            room.on.extend_from_slice(&act.0);
            room.a.extend_from_slice(&act.1);
        }
        let n1 = t[0].w.len() / H2 / self.classes;
        if n1 > h1 {
            room.on.extend(wide.0.iter().map(|i| i + h1 as u16));
            room.a.extend_from_slice(&wide.1);
        }
        // second
        let base = c * n1;
        let mut z: V = t[1].row(c).try_into().unwrap();
        for (&i, &x) in room.on.iter().zip(&room.a) {
            axpy(&mut z, x, t[0].row(base + i as usize));
        }
        if !t[4].w.is_empty() {
            p.rel.iter().for_each(|&r| axpy(&mut z, 1.0, t[4].row(r as usize)));
        }
        for (i, rows) in [(10, &p.ctrl), (11, &p.xray)] {
            if !t[i].w.is_empty() {
                rows.iter().for_each(|&r| axpy(&mut z, 1.0, t[i].row(r as usize)));
            }
        }
        let h = z.map(|x| x.max(0.0));
        let deep = !t[6].w.is_empty();
        let mut y = h;
        let mut zy: V = h;
        if deep {
            zy = t[7].row(0).try_into().unwrap();
            for (i, &x) in h.iter().enumerate().filter(|x| *x.1 > 0.0) {
                axpy(&mut zy, x, t[6].row(i));
            }
            y = zy.map(|x| x.max(0.0));
        }
        // head
        let row = |m: &(u16, u8, f32)| m.0 as usize + NPOL * if self.b4 { p.class } else if self.kind { m.1 as usize } else { 0 };
        let mut l = [0f32; 64];
        let k = p.head.len();
        for (l, m) in l.iter_mut().zip(&p.head) {
            *l = dot(&y, t[2].row(row(m))) + t[3].w[row(m)];
        }
        for j in (0..EXTRA).filter(|j| !t[12 + j].w.is_empty()) {
            for (l, m) in l.iter_mut().zip(&p.more) {
                *l += dot(&y[..self.mc], &t[12 + j].row(m[j] as usize)[..self.mc]);
            }
        }
        let top = l[..k].iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let sum: f32 = l[..k].iter().map(|x| (x - top).exp()).sum();
        let ls = sum.ln();
        let loss: f32 = -p.head.iter().zip(&l).map(|(m, x)| m.2 * (x - top - ls)).sum::<f32>();
        let Some(g) = g.as_mut() else { return loss };
        let mut dy = [0f32; H2];
        for (at, (m, x)) in p.head.iter().zip(&l).enumerate() {
            let e = ((x - top).exp() / sum - m.2) * scale;
            let r = row(m);
            axpy(&mut dy, e, t[2].row(r));
            axpy(g[2].row(r, H2), e, &y);
            g[3].row(r, 1)[0] += e;
            for j in (0..EXTRA).filter(|j| !t[12 + j].w.is_empty()) {
                let r = p.more[at][j] as usize;
                axpy(&mut dy[..self.mc], e, &t[12 + j].row(r)[..self.mc]);
                axpy(&mut g[12 + j].row(r, H2)[..self.mc], e, &y[..self.mc]);
            }
        }
        let mut dz = dy;
        if deep {
            (0..H2).for_each(|i| if zy[i] <= 0.0 { dz[i] = 0.0 });
            axpy(g[7].row(0, H2), 1.0, &dz);
            let mut d = [0f32; H2];
            for (i, &x) in h.iter().enumerate().filter(|x| *x.1 > 0.0) {
                d[i] = dot(t[6].row(i), &dz);
                axpy(g[6].row(i, H2), x, &dz);
            }
            dz = d;
        }
        (0..H2).for_each(|i| if z[i] <= 0.0 { dz[i] = 0.0 });
        axpy(g[1].row(c, H2), 1.0, &dz);
        for (&i, &x) in room.on.iter().zip(&room.a) {
            axpy(g[0].row(base + i as usize, H2), x, &dz);
        }
        if !t[4].w.is_empty() {
            p.rel.iter().for_each(|&r| axpy(g[4].row(r as usize, H2), 1.0, &dz));
        }
        for (i, rows) in [(10, &p.ctrl), (11, &p.xray)] {
            if !t[i].w.is_empty() {
                rows.iter().for_each(|&r| axpy(g[i].row(r as usize, H2), 1.0, &dz));
            }
        }
        if live {
            room.da.fill(0.0);
            for &i in room.on.iter().filter(|i| (**i as usize) < if self.first { h1 } else { R1 }) {
                room.da[i as usize] = dot(t[0].row(base + i as usize), &dz);
            }
            if self.first {
                axpy(g[9].row(0, h1), 1.0, &room.da);
                if net.levels {
                    p.all.iter().for_each(|&r| axpy(g[8].row(r as usize, h1), 1.0, &room.da));
                } else {
                    p.rows.iter().for_each(|&r| axpy(g[8].row(r as usize, h1), 1.0, &room.da));
                }
            }
            if !t[5].w.is_empty() {
                p.rel.iter().for_each(|&r| axpy(g[5].row(r as usize, R1), 1.0, &room.da[..R1]));
            }
        }
        loss
    }

    fn write(&self, path: &str, net: &Net) {
        let has = |x: &str| self.name.split('+').any(|y| y == x);
        if ["rel1", "wide", "ctrl", "xray"].iter().any(|x| has(x)) {
            return;
        }
        let t = &self.t;
        let heads = t[3].w.len() / NPOL;
        let moves = ["hv", "hc", "ha", "hf"].iter().enumerate().map(|(i, x)| (has(x) as usize) << i).sum::<usize>();
        let mut o = b"MCNET4\0\0".to_vec();
        for x in [2, 1, net.h1, H2, self.classes, heads, has("rel2") as usize, has("deep") as usize, moves, if moves != 0 { self.mc } else { 0 }] {
            o.extend((x as u32).to_le_bytes());
        }
        let mut put = |v: &[f32]| v.iter().for_each(|x| o.extend(x.to_le_bytes()));
        if net.levels {
            let mut w = Vec::with_capacity(13828 * net.h1);
            for r in 0..13828 {
                let mut row = vec![0f32; net.h1];
                let of = if r < 13824 { three(r).to_vec() } else { vec![r - 13824 + 768] };
                of.iter().for_each(|&x| axpy(&mut row, 1.0, t[8].row(x)));
                w.extend(row);
            }
            put(&w);
        } else {
            put(if self.first { &t[8].w } else { &net.w1 });
        }
        put(if self.first { &t[9].w } else { &net.b1 });
        (0..2).for_each(|i| put(&t[i].w));
        put(&t[4].w);
        put(&t[6].w);
        put(&t[7].w);
        let n = heads * NPOL;
        put(&(0..n * H2).map(|i| t[2].w[i % n * H2 + i / n]).collect::<Vec<f32>>());
        put(&t[3].w);
        if moves != 0 {
            for (i, n) in [HV, HC, HA, HC].into_iter().enumerate() {
                put(&if t[12 + i].w.is_empty() { vec![0.0; n * self.mc] } else { t[12 + i].w.chunks(H2).flat_map(|r| r[..self.mc].to_vec()).collect() });
            }
        }
        std::fs::write(path, o).unwrap();
    }
}

/// Weights that decayed to almost nothing cost a hundred times as much as others: count them as 0 (in this thread).
fn no_denormals() {
    #[cfg(target_arch = "x86_64")]
    #[allow(deprecated)]
    // SAFETY: only the two flush bits change.
    unsafe {
        use std::arch::x86_64::*;
        _mm_setcsr(_mm_getcsr() | 0x8040);
    }
}

/// LAB_FAINT: units up to this value count as off, as in the engine's int8 trunk (0.04 is half a step at MCTS_XCLIP=10).
fn faint() -> f32 {
    static F: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("LAB_FAINT").map_or(0.04, |v| v.parse().unwrap()))
}

/// The active units and their values.
fn compact(pre: &[f32], on: &mut Vec<u16>, a: &mut Vec<f32>) {
    let n = pre.len();
    on.resize(n, 0);
    a.resize(n, 0.0);
    let faint = faint();
    let mut k = 0;
    for (i, &x) in pre.iter().enumerate() {
        (on[k], a[k]) = (i as u16, x);
        k += (x > faint) as usize;
    }
    on.truncate(k);
    a.truncate(k);
}

fn first(net: &Net, p: &Pos, out: &mut [f32]) {
    out.copy_from_slice(&net.b1);
    p.rows.iter().for_each(|&r| axpy(out, 1.0, &net.w1[r as usize * net.h1..][..net.h1]));
}

/// Losses of every arm on `ps` (one after the other), with gradients if `learn`.
fn pass(arms: &mut [Arm], net: &Net, wide: Option<&Net>, recs: &[u8], threads: usize, learn: bool) -> Vec<Vec<f32>> {
    let n = recs.len() / REC;
    let scale = 1.0 / n as f32;
    let part = n.div_ceil(threads);
    let mut grads: Vec<Vec<Option<Vec<Grad>>>> = (0..threads).map(|k| arms.iter_mut().map(|a| learn.then(|| std::mem::take(&mut a.g[k]))).collect()).collect();
    let shared: &[Arm] = arms;
    let out: Vec<Vec<Vec<f32>>> = std::thread::scope(|s| {
        let work: Vec<_> = recs.chunks(part * REC).zip(grads.iter_mut()).map(|(r, g)| {
            s.spawn(move || {
                no_denormals();
                let more = shared.iter().any(|a| a.t[10..].iter().any(|t| !t.w.is_empty()));
                let any_live = !net.levels && shared.iter().any(|a| !a.t[5].w.is_empty());
                let mut buf = vec![0f32; net.h1];
                let mut room = Room { pre: vec![0.0; net.h1], a: Vec::new(), on: Vec::new(), da: vec![0.0; net.h1] };
                let mut out = vec![Vec::with_capacity(part); shared.len()];
                // 1,024 positions at a time: the frozen layer for all of them, then one arm after the other, whose tables then stay in the cache
                for r in r.chunks(1024 * REC) {
                    let ps: Vec<Pos> = r.chunks_exact(REC).map(|r| decode(r, more)).collect();
                    let mut dense = Vec::new();
                    let mut units = |n: &Net, keep: bool| -> Vec<(Vec<u16>, Vec<f32>)> {
                        ps.iter().map(|p| {
                            first(n, p, &mut buf);
                            if keep {
                                dense.extend_from_slice(&buf);
                            }
                            let mut x = (Vec::new(), Vec::new());
                            compact(&buf, &mut x.0, &mut x.1);
                            (x.0.shrink_to_fit(), x.1.shrink_to_fit());
                            x
                        }).collect()
                    };
                    let act = if net.levels { vec![(Vec::new(), Vec::new()); ps.len()] } else { units(net, any_live) };
                    let none = vec![(Vec::new(), Vec::new()); ps.len()];
                    let aw = wide.map_or(none, |w| units(w, false));
                    for ((a, g), o) in shared.iter().zip(g.iter_mut()).zip(&mut out) {
                        for (i, p) in ps.iter().enumerate() {
                            let pre = if any_live { &dense[i * net.h1..][..net.h1] } else { &[] };
                            o.push(a.run(p, net, pre, &act[i], &mut room, &aw[i], g.as_mut(), scale));
                        }
                    }
                }
                out
            })
        }).collect();
        work.into_iter().map(|w| w.join().unwrap()).collect()
    });
    if learn {
        for (k, g) in grads.into_iter().enumerate() {
            for (a, g) in arms.iter_mut().zip(g) {
                a.g[k] = g.unwrap();
            }
        }
    }
    (0..arms.len()).map(|a| out.iter().flat_map(|t| t.get(a).into_iter().flatten().copied()).collect()).collect()
}

fn check(at: usize, arms: &mut [Arm], net: &Net, wide: Option<&Net>, val: &[u8], threads: usize) {
    let t = std::time::Instant::now();
    let l = pass(arms, net, wide, val, threads, false);
    print!("({:.1} us) ", t.elapsed().as_secs_f64() * 1e6 * threads as f64 / (val.len() / REC) as f64);
    let mean = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
    print!("eval {at}");
    for (a, v) in arms.iter().zip(&l) {
        // 200 blocks of the file, which holds whole games in order
        let d: Vec<f32> = v.iter().zip(&l[0]).map(|(a, b)| a - b).collect();
        let m: Vec<f64> = d.chunks(d.len().div_ceil(200)).map(mean).collect();
        let (mm, n) = (m.iter().sum::<f64>() / m.len() as f64, m.len() as f64);
        let e = 1.96 * (m.iter().map(|x| (x - mm).powi(2)).sum::<f64>() / n / n).sqrt();
        print!("  | {} {:.4} ({:+.4} ±{e:.4})", a.name, mean(v), mean(&d));
    }
    println!();
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let net = std::env::var("LAB_SCRATCH").map_or_else(|_| load(&a[0]), |h| scratch(h.parse().unwrap()));
    let val = std::fs::read(&a[1]).unwrap();
    let (steps, threads, lr): (usize, usize, f32) = (a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse().unwrap());
    let new_lr: f32 = std::env::var("LAB_NEW").map_or(1e-3, |v| v.parse().unwrap());
    let wide = std::env::var("LAB_WIDE").ok().map(|p| load(&p));
    let mut arms: Vec<Arm> = a[5..].iter().map(|n| Arm::new(n, &net, wide.as_ref().map_or(0, |w| w.h1), threads)).collect();
    check(0, &mut arms, &net, wide.as_ref(), &val, threads);
    let mut stdin = std::io::BufReader::with_capacity(1 << 22, std::io::stdin().lock());
    let mut buf = vec![0u8; BATCH * REC];
    let start = std::time::Instant::now();
    let mut tot = vec![0f64; arms.len()];
    for at in 1..=steps {
        stdin.read_exact(&mut buf).expect("the data ended");
        let l = pass(&mut arms, &net, wide.as_ref(), &buf, threads, true);
        tot.iter_mut().zip(&l).for_each(|(t, l)| *t += l.iter().map(|&x| x as f64).sum::<f64>() / l.len() as f64);
        let f = (at as f32 / if net.levels { 500.0 } else { 100.0 }).min(1.0) * 0.5 * (1.0 + (std::f32::consts::PI * (at - 1) as f32 / steps as f32).cos());
        for arm in &mut arms {
            for i in 0..arm.t.len() {
                let mut gs: Vec<&mut Grad> = arm.g.iter_mut().map(|g| &mut g[i]).collect();
                if gs.iter().any(|g| !g.rows.is_empty()) {
                    let rate = f * if arm.t[i].new && !net.levels { new_lr } else { lr };
                    step(&mut arm.t[i], &mut gs, rate, at as i32, threads);
                }
            }
        }
        if at % 500 == 0 || at == 20 {
            let n = if at == 20 { 20.0 } else { 500.0 };
            println!("step {at} {:.0} pos/s; train {}", (at * BATCH) as f64 / start.elapsed().as_secs_f64(), tot.iter().map(|t| format!("{:.4}", t / n)).collect::<Vec<_>>().join(" "));
            if at % 500 == 0 || at == 20 {
                tot.fill(0.0);
            }
        }
        if at % (steps / 4).max(1) == 0 || at == steps {
            check(at, &mut arms, &net, wide.as_ref(), &val, threads);
            if let Ok(p) = std::env::var("LAB_OUT") {
                arms.iter().for_each(|x| x.write(&format!("{p}-{}.mcn", x.name), &net));
            }
        }
    }
}
