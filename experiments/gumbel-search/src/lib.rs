//! Search experiments on the chess core: Gumbel MCTS (resumable tree +
//! lockstep batching), the tiny policy net and the T80-trained policy+value net.

pub mod buf;
pub mod endgame;
#[cfg(unix)]
pub mod gpu;
pub mod mcnet;
pub mod mcts;
pub mod policy;
pub mod probe;
pub mod simd;
pub mod rd;
