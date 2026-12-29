//! Our own value net: 768 inputs x 16 mirrored king buckets x 4 material
//! experts per side, width 1024 (512 in the package own-net-512), pairwise
//! products, 32-32, 8 output buckets. The inference is chesscore-nnue's source
//! compiled at this width; the weights come from a file at run time, written by
//! Rustduck's trainer (`--king-buckets kb16m-s4 --head pairwise`).

#![allow(dead_code)]

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[path = "nnue.rs"]
mod nnue;

pub(crate) const H: usize = if cfg!(feature = "h512") { 512 } else { 1024 };
pub(crate) const PLAIN_KING_BUCKETS: bool = false;
/// Nothing is embedded: `Network::embedded` is never called here.
pub(crate) const EMBEDDED_NET_FILE: &[u8] = &[];

/// Same switches as the NNUE (RUSTDUCK_NO_AVX512 and so on).
pub(crate) fn env_var(name: &str) -> Result<String, std::env::VarError> {
    std::env::var(format!("RUSTDUCK_{name}")).or_else(|_| std::env::var(format!("RUSTFISH_{name}")))
}

/// Width per side of this build.
pub const WIDTH: usize = H;

/// The trainer fits sigmoid(output / 400) to the expected score, so
/// W - L = tanh(output / 800).
const SCALE: f32 = 800.0;

pub struct OwnNet {
    net: Arc<nnue::Network>,
    /// Key of this net's state in each thread.
    id: u64,
}

thread_local! {
    static STATE: RefCell<Vec<(u64, Box<nnue::NnueState>)>> = const { RefCell::new(Vec::new()) };
}

impl OwnNet {
    pub fn from_bytes(bytes: &[u8]) -> Result<OwnNet, String> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        Ok(OwnNet { net: Arc::new(nnue::Network::from_bytes(bytes)?), id: NEXT_ID.fetch_add(1, Ordering::Relaxed) })
    }

    /// Bytes of a plain i16 file of this shape.
    pub const FILE_BYTES: usize = nnue::NET_BYTES;

    /// The net's output for the side to move (400 = odds of e).
    pub fn output(&self, pos: &chesscore::Position) -> i32 {
        let b = pos.board();
        STATE.with_borrow_mut(|all| {
            let i = all.iter().position(|(id, _)| *id == self.id).unwrap_or_else(|| {
                all.push((self.id, Box::new(nnue::NnueState::new(self.net.clone(), b))));
                all.len() - 1
            });
            all[i].1.evaluate_board(b)
        })
    }

    /// `output` of this position follows soon: load what it needs. A hint.
    pub fn ahead(&self, pos: &chesscore::Position) {
        STATE.with_borrow(|all| {
            if let Some((_, s)) = all.iter().find(|(id, _)| *id == self.id) {
                s.ahead(pos.board());
            }
        })
    }

    /// Win minus loss probability for the side to move.
    pub fn value(&self, pos: &chesscore::Position) -> f32 {
        (self.output(pos) as f32 / SCALE).tanh()
    }
}
