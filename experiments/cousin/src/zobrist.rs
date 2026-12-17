//! Zobrist hashing: a compact "fingerprint" of a chess position.
//!
//! Each piece on each square, the side to move, castling rights and the en
//! passant file get a fixed random 64-bit number. XORing the numbers for the
//! current position gives a key. XOR is its own inverse, so moving a piece
//! only needs a few XORs to update the key instead of recomputing it.
//!
//! The random numbers are generated deterministically at startup with
//! `splitmix64`, so the engine needs no external random-number library and
//! always gets the same keys.

use std::sync::OnceLock;

use crate::board::BoardCore;
use crate::types::{file_of, CastlingRights, Color, PieceKind};

pub struct Zobrist {
    pieces: [[[u64; 64]; 6]; 2],
    castling: [u64; 4],
    en_passant_file: [u64; 8],
    side_to_move: u64,
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Zobrist {
    fn new() -> Zobrist {
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || splitmix64(&mut state);

        let mut pieces = [[[0u64; 64]; 6]; 2];
        for color in 0..2 {
            for kind in 0..6 {
                for sq in 0..64 {
                    pieces[color][kind][sq] = next();
                }
            }
        }

        let mut castling = [0u64; 4];
        for key in &mut castling {
            *key = next();
        }

        let mut en_passant_file = [0u64; 8];
        for key in &mut en_passant_file {
            *key = next();
        }

        Zobrist {
            pieces,
            castling,
            en_passant_file,
            side_to_move: next(),
        }
    }

    pub fn get() -> &'static Zobrist {
        static KEYS: OnceLock<Zobrist> = OnceLock::new();
        KEYS.get_or_init(Zobrist::new)
    }

    pub fn piece(&self, color: Color, kind: PieceKind, sq: u8) -> u64 {
        self.pieces[color.index()][kind.index()][sq as usize]
    }

    pub fn castling(&self, right_index: usize) -> u64 {
        self.castling[right_index]
    }

    pub fn en_passant_file(&self, file: u8) -> u64 {
        self.en_passant_file[file as usize]
    }

    pub fn side_to_move(&self) -> u64 {
        self.side_to_move
    }
}

fn castling_hash(z: &Zobrist, rights: CastlingRights) -> u64 {
    let bits = rights.hash_bits();
    let mut hash = 0;
    for i in 0..4 {
        if bits & (1 << i) != 0 {
            hash ^= z.castling(i);
        }
    }
    hash
}

/// Compute the hash of an entire position from scratch. During search the
/// hash is updated incrementally in `Board::make_move`; this function is used
/// when loading a FEN and as a test oracle for the incremental updates.
pub fn compute_hash(board: &BoardCore) -> u64 {
    let z = Zobrist::get();
    let mut hash = 0;

    for sq in 0..64 {
        if let Some(piece) = board.squares[sq] {
            hash ^= z.piece(piece.color, piece.kind, sq as u8);
        }
    }

    hash ^= castling_hash(z, board.castling);

    if let Some(ep) = board.en_passant {
        hash ^= z.en_passant_file(file_of(ep));
    }

    if board.side_to_move == Color::Black {
        hash ^= z.side_to_move();
    }

    hash
}

pub fn castling_hash_for(rights: CastlingRights) -> u64 {
    castling_hash(Zobrist::get(), rights)
}
