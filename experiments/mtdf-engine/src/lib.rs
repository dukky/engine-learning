//! MTD(f) search experiment.
//!
//! Reuses `v0-engine`'s board, move generation, evaluation and transposition
//! table, and replaces the root search with MTD(f): a sequence of null-window
//! alpha-beta probes driven by the transposition table's lower and upper
//! bounds (Plaat, Schaeffer, Pijls and de Bruin, 1995).

pub mod search;
