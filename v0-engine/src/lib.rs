//! Library form of v0-engine.
//!
//! The UCI binary in `main.rs` is a thin shell over these modules; experiments
//! (see `experiments/`) can depend on this crate directly to reuse the board,
//! move generation, evaluation and alpha-beta search.

pub mod board;
pub mod eval;
pub mod movegen;
pub mod psqt;
pub mod search;
pub mod tt;
pub mod types;
pub mod zobrist;
