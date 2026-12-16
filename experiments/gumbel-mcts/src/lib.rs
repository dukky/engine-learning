//! Experiments built on top of `v0-engine`.
//!
//! * `mcts` — Gumbel AlphaZero / Full Gumbel MuZero tree search
//! * `policy` — tiny policy-network inference (`.rdpol` weight files)

pub mod mcts;
pub mod policy;
