//! Basic chess types shared by the whole engine.
//!
//! Board coordinates: squares are numbered 0..63 in "little-endian rank-file"
//! order. a1 = 0, b1 = 1, ..., h1 = 7, a2 = 8, ..., h8 = 63.
//! This makes square math easy: `sq / 8` is the rank (0 = rank 1) and
//! `sq % 8` is the file (0 = file a).

/// Which side a piece (or the side to move) belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Color {
    White,
    Black,
}

impl Color {
    pub fn opposite(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }

    /// Index into arrays indexed by colour (0 = White, 1 = Black).
    pub fn index(self) -> usize {
        match self {
            Color::White => 0,
            Color::Black => 1,
        }
    }
}

/// The six kinds of chess piece.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum PieceKind {
    Pawn,
    Knight,
    Bishop,
    Rook,
    Queen,
    King,
}

impl PieceKind {
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn from_char(c: char) -> Option<PieceKind> {
        match c.to_ascii_lowercase() {
            'p' => Some(PieceKind::Pawn),
            'n' => Some(PieceKind::Knight),
            'b' => Some(PieceKind::Bishop),
            'r' => Some(PieceKind::Rook),
            'q' => Some(PieceKind::Queen),
            'k' => Some(PieceKind::King),
            _ => None,
        }
    }

    pub fn to_char(self) -> char {
        match self {
            PieceKind::Pawn => 'p',
            PieceKind::Knight => 'n',
            PieceKind::Bishop => 'b',
            PieceKind::Rook => 'r',
            PieceKind::Queen => 'q',
            PieceKind::King => 'k',
        }
    }

    /// Rough piece values in centipawns (1/100 of a pawn). Used for move
    /// ordering and pruning, not as the complete evaluation (the evaluation
    /// uses tuned piece-square tables in `psqt.rs`).
    pub fn value(self) -> i32 {
        match self {
            PieceKind::Pawn => 100,
            PieceKind::Knight => 320,
            PieceKind::Bishop => 330,
            PieceKind::Rook => 500,
            PieceKind::Queen => 900,
            PieceKind::King => 20_000,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Piece {
    pub color: Color,
    pub kind: PieceKind,
}

impl Piece {
    pub fn new(color: Color, kind: PieceKind) -> Piece {
        Piece { color, kind }
    }
}

pub fn file_of(sq: u8) -> u8 {
    sq & 7
}

pub fn rank_of(sq: u8) -> u8 {
    sq >> 3
}

pub fn make_square(file: u8, rank: u8) -> u8 {
    rank * 8 + file
}

/// Parse "e4" style coordinates.
pub fn parse_square(s: &str) -> Option<u8> {
    let bytes = s.as_bytes();
    if bytes.len() != 2 {
        return None;
    }
    let file = bytes[0].wrapping_sub(b'a');
    let rank = bytes[1].wrapping_sub(b'1');
    if file < 8 && rank < 8 {
        Some(make_square(file, rank))
    } else {
        None
    }
}

/// Format a square as "e4" style coordinates.
pub fn square_name(sq: u8) -> String {
    let file = (b'a' + file_of(sq)) as char;
    let rank = (b'1' + rank_of(sq)) as char;
    format!("{file}{rank}")
}

/// What kind of move this is. Most moves are `Normal`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MoveKind {
    Normal,
    /// Pawn moves two squares; the square passed over becomes the en passant
    /// target.
    DoublePawnPush,
    /// Pawn captures diagonally onto an empty square, removing the pawn
    /// beside it.
    EnPassant,
    /// King moves two squares; the castling rook moves too.
    Castle,
    /// A pawn reaching the last rank turns into this piece.
    Promotion(PieceKind),
}

/// A chess move: where it starts, where it ends, and any special rule.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Move {
    pub from: u8,
    pub to: u8,
    pub kind: MoveKind,
}

impl Move {
    /// Placeholder used in fixed-size arrays. Never searched or played.
    pub const NULL: Move = Move {
        from: 0,
        to: 0,
        kind: MoveKind::Normal,
    };

    pub fn new(from: u8, to: u8, kind: MoveKind) -> Move {
        Move { from, to, kind }
    }

    pub fn promotion(self) -> Option<PieceKind> {
        match self.kind {
            MoveKind::Promotion(kind) => Some(kind),
            _ => None,
        }
    }

    /// Standard UCI notation, e.g. "e2e4" or "e7e8q".
    pub fn to_uci(self) -> String {
        let mut text = square_name(self.from) + &square_name(self.to);
        if let Some(kind) = self.promotion() {
            text.push(kind.to_char());
        }
        text
    }
}

/// Castling rights: whether each side may still castle on each wing.
///
/// When a king or a rook moves (or a rook on its home square is captured),
/// the matching right is permanently removed.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CastlingRights {
    pub white_kingside: bool,
    pub white_queenside: bool,
    pub black_kingside: bool,
    pub black_queenside: bool,
}

impl CastlingRights {
    pub fn from_fen(text: &str) -> CastlingRights {
        CastlingRights {
            white_kingside: text.contains('K'),
            white_queenside: text.contains('Q'),
            black_kingside: text.contains('k'),
            black_queenside: text.contains('q'),
        }
    }

    /// Four bits used for hashing: 1 = WK, 2 = WQ, 4 = BK, 8 = BQ.
    pub fn hash_bits(self) -> u8 {
        (self.white_kingside as u8)
            | ((self.white_queenside as u8) << 1)
            | ((self.black_kingside as u8) << 2)
            | ((self.black_queenside as u8) << 3)
    }

    pub fn clear_for_king(&mut self, color: Color) {
        match color {
            Color::White => {
                self.white_kingside = false;
                self.white_queenside = false;
            }
            Color::Black => {
                self.black_kingside = false;
                self.black_queenside = false;
            }
        }
    }

    /// Clear rights when a rook moves from, or is captured on, a corner
    /// square where a rook starts.
    pub fn clear_for_rook_square(&mut self, sq: u8) {
        match sq {
            0 => self.white_queenside = false,
            7 => self.white_kingside = false,
            56 => self.black_queenside = false,
            63 => self.black_kingside = false,
            _ => {}
        }
    }
}

/// A fixed-capacity list of moves. No heap allocation is needed: a legal
/// chess position has far fewer than 256 moves.
#[derive(Clone, Copy)]
pub struct MoveList {
    moves: [Move; 256],
    len: usize,
}

impl MoveList {
    pub fn new() -> MoveList {
        MoveList {
            moves: [Move::NULL; 256],
            len: 0,
        }
    }

    pub fn push(&mut self, mv: Move) {
        if self.len < 256 {
            self.moves[self.len] = mv;
            self.len += 1;
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    pub fn iter(&self) -> impl Iterator<Item = Move> + '_ {
        self.as_slice().iter().copied()
    }
}

impl Default for MoveList {
    fn default() -> MoveList {
        MoveList::new()
    }
}
