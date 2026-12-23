//! Batched policy evaluation on a GPU, with the same results as `McNetEvaluator` with the float
//! policy net. The values (own net, NNUE, captures) stay on the CPU, where they cost about 1.3 us. The GPU code is a
//! separate library (`../gpu-eval`: Metal or CUDA) loaded at run time from MCTS_GPU, so
//! the engine itself has no new dependency. They are computed while the batch is on
//! the GPU.

use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, c_int, c_void, CString};
use std::time::Instant;

use chesscore::{Color, Move};
use chesscore_nnue::Position as Board;

use crate::mcnet::{move_index, EvalCache, McNet, McNetEvaluator};
use crate::mcts::batch::BatchBackend;
use crate::mcts::{EvalOut, Evaluator};

extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
}

const SLOTS: u32 = 4;
const MOVES: usize = 64; // room per position on average, as in the library

pub struct Gpu {
    handle: *mut c_void,
    submit: extern "C" fn(*mut c_void, u32, u32, u32),
    wait: extern "C" fn(*mut c_void, u32) -> i64,
    bufs: Vec<[*mut c_void; 5]>,
    max_batch: usize,
}

impl Gpu {
    pub fn open(path: &str, p: &McNet, max_batch: usize) -> Result<Gpu, String> {
        if !p.has_policy || p.has_value {
            return Err("a policy net is needed".into());
        }
        let sym = |lib, name: &str| {
            let s = CString::new(name).unwrap();
            let f = unsafe { dlsym(lib, s.as_ptr()) };
            if f.is_null() { Err(format!("{path}: no {name}")) } else { Ok(f) }
        };
        let c = CString::new(path).unwrap();
        let lib = unsafe { dlopen(c.as_ptr(), 2) };
        if lib.is_null() {
            return Err(format!("cannot load {path}"));
        }
        let ptrs: Vec<*const f32> = p.float_weights();
        let dims = [p.n_inputs() as u32, p.h1 as u32, p.h2 as u32, 0, 0, max_batch as u32, SLOTS];
        unsafe {
            let open: extern "C" fn(*const u32, *const *const f32) -> *mut c_void = std::mem::transmute(sym(lib, "geval_open")?);
            let buffer: extern "C" fn(*mut c_void, u32, u32) -> *mut c_void = std::mem::transmute(sym(lib, "geval_buffer")?);
            let handle = open(dims.as_ptr(), ptrs.as_ptr());
            if handle.is_null() {
                return Err("no GPU".into());
            }
            let bufs = (0..SLOTS).map(|s| std::array::from_fn(|w| buffer(handle, s, w as u32))).collect();
            Ok(Gpu { handle, submit: std::mem::transmute(sym(lib, "geval_submit")?), wait: std::mem::transmute(sym(lib, "geval_wait")?), bufs, max_batch })
        }
    }
}

enum Item {
    Known(EvalOut),
    /// Row in the GPU batch, first logit, logits, NNUE value, position key.
    Row { row: usize, at: usize, len: usize, nnue: f32, key: u64 },
    /// The same position as an earlier item of this batch.
    Same(usize),
}

struct Sent {
    slot: u32,
    rows: usize,
    items: Vec<Item>,
    /// Check bonus per logit of the batch.
    bonus: Vec<f32>,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct GpuStats {
    pub batches: usize,
    pub rows: usize,
    pub gpu_ns: i64,
    pub build_ns: u64,
    pub nnue_ns: u64,
    pub wait_ns: u64,
}

pub struct GpuBackend<'a> {
    pub gpu: &'a Gpu,
    pub eval: &'a McNetEvaluator<'a>,
    pub cache: &'a mut EvalCache,
    pub cap: usize,
    pub stats: GpuStats,
    next: u32,
    queue: VecDeque<Sent>,
}

impl<'a> GpuBackend<'a> {
    pub fn new(gpu: &'a Gpu, eval: &'a McNetEvaluator<'a>, cache: &'a mut EvalCache, cap: usize) -> Self {
        assert!(eval.vnet.is_some(), "the values come from a value net on the CPU");
        GpuBackend { gpu, eval, cache, cap, stats: Default::default(), next: 0, queue: VecDeque::new() }
    }
}

impl BatchBackend for GpuBackend<'_> {
    fn submit(&mut self, reqs: &[(&Board, &[Move])]) {
        assert!(self.queue.len() < SLOTS as usize && reqs.len() <= self.gpu.max_batch);
        let t0 = Instant::now();
        let slot = self.next;
        self.next = (self.next + 1) % SLOTS;
        let b = &self.gpu.bufs[slot as usize];
        let room = self.gpu.max_batch * MOVES;
        // Safety: the library's buffers for this slot, untouched by the GPU until `submit`.
        let (idx, mv, at) = unsafe {
            (
                std::slice::from_raw_parts_mut(b[0] as *mut u16, self.gpu.max_batch * 36),
                std::slice::from_raw_parts_mut(b[1] as *mut u16, room),
                std::slice::from_raw_parts_mut(b[2] as *mut u16, room),
            )
        };
        let mut s = Sent { slot, rows: 0, items: Vec::with_capacity(reqs.len()), bonus: Vec::new() };
        let mut seen: HashMap<u64, usize> = HashMap::with_capacity(reqs.len());
        for (i, (board, moves)) in reqs.iter().enumerate() {
            let key = board.hash();
            if let Some(e) = self.cache.get(&key).filter(|e| e.logits.len() == moves.len()) {
                s.items.push(Item::Known(e.clone()));
                continue;
            }
            if let Some(&j) = seen.get(&key) {
                s.items.push(Item::Same(j));
                continue;
            }
            seen.insert(key, i);
            let first = s.bonus.len();
            assert!(first + moves.len() <= room, "too many moves in one batch");
            let row = &mut idx[s.rows * 36..(s.rows + 1) * 36];
            let feats = self.eval.net.inputs(board);
            row.fill(0xffff);
            row.iter_mut().zip(&feats).for_each(|(r, &f)| *r = f as u16);
            let black = board.side_to_move() == Color::Black;
            for (k, &m) in moves.iter().enumerate() {
                mv[first + k] = move_index(m, black) as u16;
                at[first + k] = s.rows as u16;
            }
            self.eval.check_bonuses(board, moves, &mut s.bonus);
            s.items.push(Item::Row { row: s.rows, at: first, len: moves.len(), nnue: 0.0, key });
            s.rows += 1;
        }
        if s.rows > 0 {
            (self.gpu.submit)(self.gpu.handle, slot, s.rows as u32, s.bonus.len() as u32);
        }
        let t1 = Instant::now();
        for (item, (board, _)) in s.items.iter_mut().zip(reqs) {
            if let Item::Row { nnue, .. } = item {
                *nnue = self.eval.evaluate(board, &[]).value; // the policy is not asked for: a value net is there
            }
        }
        self.stats.build_ns += (t1 - t0).as_nanos() as u64;
        self.stats.nnue_ns += t1.elapsed().as_nanos() as u64;
        self.stats.batches += 1;
        self.stats.rows += s.rows;
        self.queue.push_back(s);
    }

    fn collect(&mut self) -> Vec<EvalOut> {
        let s = self.queue.pop_front().expect("a batch was submitted");
        if s.rows > 0 {
            let t = Instant::now();
            let ns = (self.gpu.wait)(self.gpu.handle, s.slot);
            assert!(ns >= 0, "GPU error {ns}");
            self.stats.gpu_ns += ns;
            self.stats.wait_ns += t.elapsed().as_nanos() as u64;
        }
        let b = &self.gpu.bufs[s.slot as usize];
        // Safety: the batch is finished, the slot is not reused before SLOTS - 1 more submissions.
        let logits = unsafe { std::slice::from_raw_parts(b[3] as *const f32, s.bonus.len()) };
        if self.cache.len() + s.rows > self.cap {
            self.cache.clear();
        }
        let mut out: Vec<EvalOut> = Vec::with_capacity(s.items.len());
        for item in s.items {
            let e = match item {
                Item::Known(e) => e,
                Item::Same(j) => out[j].clone(),
                Item::Row { at, len, nnue, key, .. } => {
                    let e = EvalOut {
                        logits: (at..at + len).map(|i| logits[i] + s.bonus[i]).collect(),
                        value: nnue,
                    };
                    self.cache.insert(key, e.clone());
                    e
                }
            };
            out.push(e);
        }
        out
    }
}
