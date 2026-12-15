//! Transposition table: a cache of search results.
//!
//! Different move orders can reach the same position ("transposition").
//! Hashing each position lets the search look up whether it already searched
//! it, and reuse the best move for move ordering even when the stored depth
//! is too shallow to cut off the search.
//!
//! Entries are stored in a fixed-size array indexed by the low bits of the
//! hash. We always verify the full 64-bit key, so hash collisions simply
//! behave like a cache miss.

use crate::types::Move;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy)]
pub struct TtEntry {
    pub key: u64,
    pub depth: i32,
    pub score: i32,
    pub bound: Bound,
    pub best_move: Option<Move>,
}

impl TtEntry {
    fn empty() -> TtEntry {
        TtEntry {
            key: 0,
            depth: -1,
            score: 0,
            bound: Bound::Exact,
            best_move: None,
        }
    }

    fn is_empty(&self) -> bool {
        self.depth < 0
    }
}

pub struct TranspositionTable {
    entries: Vec<TtEntry>,
    mask: usize,
}

impl TranspositionTable {
    /// Create a table of roughly `megabytes` size. The number of entries is
    /// rounded down to a power of two so indexing is a cheap bit mask.
    pub fn new(megabytes: usize) -> TranspositionTable {
        let bytes = megabytes.max(1) * 1024 * 1024;
        let entry_size = std::mem::size_of::<TtEntry>().max(1);
        let mut count = 1usize;
        while count * 2 * entry_size <= bytes {
            count *= 2;
        }
        TranspositionTable {
            entries: vec![TtEntry::empty(); count],
            mask: count - 1,
        }
    }

    pub fn clear(&mut self) {
        for entry in &mut self.entries {
            *entry = TtEntry::empty();
        }
    }

    pub fn probe(&self, key: u64) -> Option<TtEntry> {
        let entry = self.entries[(key as usize) & self.mask];
        if !entry.is_empty() && entry.key == key {
            Some(entry)
        } else {
            None
        }
    }

    pub fn store(
        &mut self,
        key: u64,
        depth: i32,
        score: i32,
        bound: Bound,
        best_move: Option<Move>,
    ) {
        let slot = &mut self.entries[(key as usize) & self.mask];
        let replace = slot.is_empty()
            || slot.key != key
            || depth >= slot.depth
            || bound == Bound::Exact && slot.bound != Bound::Exact;
        if replace {
            *slot = TtEntry {
                key,
                depth,
                score,
                bound,
                best_move,
            };
        } else if best_move.is_some() {
            // Even a shallow entry benefits from a better move hint.
            slot.best_move = best_move;
        }
    }
}
