//! Convert Lc0 v6 training records (framed by feed.py) into T80P records.
//!
//! v6 layout from the public field description, verified on data by
//! check_format.py and here: every record's legal set (policy entries >= 0)
//! must equal our move generator's legal set, else the record is dropped and
//! counted. No Lc0 code is used.
//!
//! T80P record, 320 bytes, side-to-move frame (side to move = "white", a1=0):
//!   0  [u8;32] board nibbles, square s in byte s/2 (low nibble = even s):
//!              0 empty, 1..6 our P N B R Q K, 7..12 their P N B R Q K
//!  32  u8 castling (1 our O-O, 2 our O-O-O, 4 their O-O, 8 their O-O-O)
//!  33  u8 rule50   34 u8 legal count (<= 64)   35 u8 original side (0 w, 1 b)
//!  36  f32 result_q, result_d, root_q, root_d, best_q
//!  56  u16 plies_left (rounded)   58 u16 ply index in the game record
//!  60  u16 played move code   62 u16 best (most visited) move code
//!  64  u16 moves[64]  (code = from | to<<6 | promo<<12; promo 0 none/queen,
//!                      1 knight, 2 rook, 3 bishop; 0xFFFF = empty slot)
//! 192  u16 probs[64]  (visit probability * 65535), sorted by prob descending

use std::collections::HashMap;
use std::io::{self, BufWriter, Read, Write};

use chesscore::{PieceType, Position};

const REC: usize = 8356;
const OFF_PROBS: usize = 8;
const OFF_PLANES: usize = 8 + 1858 * 4;
const OFF_TAIL: usize = OFF_PLANES + 104 * 8; // castling bytes etc.

fn index_table() -> Vec<(u8, u8, u8)> {
    // (from, to, promo kind: 0 plain, 'q','r','b' as 1,2,3 meaning queen/rook/bishop)
    let mut v = Vec::with_capacity(1858);
    for f in 0..64i32 {
        let (fr, ff) = (f / 8, f % 8);
        for t in 0..64i32 {
            if t == f {
                continue;
            }
            let (dr, df) = (((t / 8) - fr).abs(), ((t % 8) - ff).abs());
            if dr == 0 || df == 0 || dr == df || (dr == 1 && df == 2) || (dr == 2 && df == 1) {
                v.push((f as u8, t as u8, 0));
            }
        }
    }
    for ff in 0..8i32 {
        for tf in [ff - 1, ff, ff + 1] {
            if (0..8).contains(&tf) {
                for p in 1..=3u8 {
                    v.push((48 + ff as u8, 56 + tf as u8, p));
                }
            }
        }
    }
    assert_eq!(v.len(), 1858);
    v
}

fn f32_at(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn mirror_files(x: u64) -> u64 {
    let mut a = x;
    a = ((a >> 1) & 0x5555555555555555) | ((a & 0x5555555555555555) << 1);
    a = ((a >> 2) & 0x3333333333333333) | ((a & 0x3333333333333333) << 2);
    ((a >> 4) & 0x0F0F0F0F0F0F0F0F) | ((a & 0x0F0F0F0F0F0F0F0F) << 4)
}

/// Our move code from a data index, given the board (piece on from-square).
fn code_from_index(e: (u8, u8, u8), board: &[u8; 64]) -> u16 {
    let (f, mut t, p) = e;
    let piece = board[f as usize];
    let mut promo: u16 = match p {
        1 => 0, // queen
        2 => 2, // rook
        3 => 3, // bishop
        _ => 0,
    };
    if p == 0 && piece == 1 && t >= 56 {
        promo = 1; // plain pawn move to the last rank = knight promotion
    }
    if piece == 6 && f / 8 == t / 8 && (t as i32 - f as i32).abs() > 1 {
        t = if t > f { f + 2 } else { f - 2 }; // king-takes-own-rook -> castling
    }
    f as u16 | (t as u16) << 6 | promo << 12
}

fn code_from_move(m: chesscore::Move) -> u16 {
    let promo = match m.promotion() {
        Some(PieceType::Knight) => 1,
        Some(PieceType::Rook) => 2,
        Some(PieceType::Bishop) => 3,
        _ => 0,
    };
    m.from() as u16 | (m.to() as u16) << 6 | promo << 12
}

mod pack;

/// Where converted records go: one T80P file, or packed buckets (`pack.rs`).
enum Sink {
    Flat(BufWriter<std::fs::File>),
    Packed(pack::Buckets),
}

impl Sink {
    fn put(&mut self, rec: &[u8; 320]) {
        match self {
            Sink::Flat(w) => w.write_all(rec).unwrap(),
            Sink::Packed(b) => b.put(rec),
        }
    }
}

/// convert OUT.t80p            raw v6 (framed, stdin) -> T80P file
/// convert --pack DIR SEED     raw v6 (framed, stdin) -> packed buckets (appended)
/// convert repack IN.t80p DIR SEED   T80P file -> packed buckets (appended)
/// convert unpack DIR SEED EPOCHS [wide|fine [quiet]]  packed buckets -> shuffled T80P stream on stdout
///                             (wide: 352 bytes, + threat-state nibbles)
///                             (quiet: only positions not in check and without a winning capture)
/// convert widen IN.t80p N [fine]   first N records with the threat nibbles, on stdout
/// convert fullfile < IN       384-byte records with relations and move facts added ("full", 768 bytes): the held-out file of nets with extra parts
/// convert unquiet SIZE < IN   one byte per record: 1 in check, 2 has a winning capture (SIZE 320 or 352)
/// convert classes SIZE < IN   192 bytes per record, for its 64 move slots: u8 class, then i16 exchange (see pack::classes)
/// convert resolve < IN.t80p   each position at the end of its best capture line (see pack::resolve)
/// convert packtest IN.t80p N  round-trip check on the first N records
fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("repack") => return pack::repack(&args[2], &args[3], args[4].parse().unwrap()),
        Some("unpack") => return pack::unpack(&args[2], args[3].parse().unwrap(), args[4].parse().unwrap(), pack::Extra::parse(args.get(5)), args.get(6).map(|s| s == "quiet").unwrap_or(false)),
        Some("widen") => return pack::widen(&args[2], args[3].parse().unwrap(), if args.len() > 4 { pack::Extra::parse(args.get(4)) } else { pack::Extra::Wide }),
        Some("mirror") => return pack::mirror_file(),
        Some("fullfile") => return pack::rel_file(),
        Some("unquiet") => return pack::unquiet(args[2].parse().unwrap()),
        Some("classes") => return pack::classes(args[2].parse().unwrap()),
        Some("resolve") => return pack::resolve(),
        Some("own32") => return pack::own32(&args[2], &args[3], args[4].parse().unwrap(), args[5].parse().unwrap(), args.get(6).map_or(1, |v| v.parse().unwrap())),
        Some("val32") => return pack::val32(&args[2], args[3].parse().unwrap(), &args[4]),
        Some("packtest") => return pack::packtest(&args[2], args[3].parse().unwrap()),
        _ => {}
    }
    let packed = args.get(1).map(|s| s == "--pack").unwrap_or(false);
    let out_path = args.get(1 + packed as usize).expect("usage: convert OUT.t80p").clone();
    let idx = index_table();
    let mut inp = io::stdin().lock();
    let mut out = if packed {
        Sink::Packed(pack::Buckets::open(&out_path, args[3].parse().unwrap()))
    } else {
        Sink::Flat(BufWriter::with_capacity(1 << 22, std::fs::File::create(&out_path).unwrap()))
    };
    let mut stats: HashMap<&str, u64> = HashMap::new();
    let mut hdr = [0u8; 4];
    let mut buf = vec![0u8; REC];
    let chars = ['P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k'];
    while inp.read_exact(&mut hdr).is_ok() {
        let n = u32::from_le_bytes(hdr) as usize;
        *stats.entry("games").or_default() += 1;
        for ply in 0..n {
            if inp.read_exact(&mut buf).is_err() {
                break; // truncated stream: keep what was read
            }
            *stats.entry("records").or_default() += 1;
            let ver = u32::from_le_bytes(buf[0..4].try_into().unwrap());
            let fmt = u32::from_le_bytes(buf[4..8].try_into().unwrap());
            if ver != 6 || fmt != 1 {
                *stats.entry("drop_format").or_default() += 1;
                continue;
            }
            let mut board = [0u8; 64];
            for i in 0..12 {
                let bb = mirror_files(u64::from_le_bytes(buf[OFF_PLANES + 8 * i..OFF_PLANES + 8 * i + 8].try_into().unwrap()));
                let mut b = bb;
                while b != 0 {
                    let s = b.trailing_zeros() as usize;
                    b &= b - 1;
                    board[s] = i as u8 + 1;
                }
            }
            let t = &buf[OFF_TAIL..];
            let (us_ooo, us_oo, th_ooo, th_oo, stm, r50) = (t[0], t[1], t[2], t[3], t[4], t[5]);
            let mut castle = 0u8;
            let mut cs = String::new();
            if us_oo != 0 { castle |= 1; cs.push('K'); }
            if us_ooo != 0 { castle |= 2; cs.push('Q'); }
            if th_oo != 0 { castle |= 4; cs.push('k'); }
            if th_ooo != 0 { castle |= 8; cs.push('q'); }
            // Only standard castling: king on e1/e8, rook in the corner.
            let ok_castle = (us_oo == 0 || (board[4] == 6 && board[7] == 4))
                && (us_ooo == 0 || (board[4] == 6 && board[0] == 4))
                && (th_oo == 0 || (board[60] == 12 && board[63] == 10))
                && (th_ooo == 0 || (board[60] == 12 && board[56] == 10));
            if !ok_castle {
                *stats.entry("drop_castling").or_default() += 1;
                continue;
            }
            if cs.is_empty() { cs.push('-'); }
            let mut fen = String::new();
            for r in (0..8).rev() {
                let mut empty = 0;
                for f in 0..8 {
                    let p = board[r * 8 + f];
                    if p == 0 { empty += 1; } else {
                        if empty > 0 { fen.push_str(&empty.to_string()); empty = 0; }
                        fen.push(chars[p as usize - 1]);
                    }
                }
                if empty > 0 { fen.push_str(&empty.to_string()); }
                if r > 0 { fen.push('/'); }
            }
            fen.push_str(&format!(" w {cs} - {r50} 1"));
            let pos = match Position::from_fen(&fen) {
                Ok(p) => p,
                Err(_) => { *stats.entry("drop_fen").or_default() += 1; continue; }
            };
            let mut ours: Vec<u16> = pos.legal_moves().into_iter().map(code_from_move).collect();
            ours.sort_unstable();
            let mut data: Vec<(u16, f32)> = Vec::with_capacity(64);
            for j in 0..1858 {
                let p = f32_at(&buf, OFF_PROBS + 4 * j);
                if p >= 0.0 {
                    data.push((code_from_index(idx[j], &board), p));
                }
            }
            let mut dcodes: Vec<u16> = data.iter().map(|x| x.0).collect();
            dcodes.sort_unstable();
            if dcodes != ours {
                // en passant is not encoded in input format 1; the record shows it as legal
                *stats.entry("drop_legal_mismatch").or_default() += 1;
                continue;
            }
            data.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            if data.len() > 64 {
                *stats.entry("truncated_legal").or_default() += 1;
                data.truncate(64);
            }
            let played = code_from_index(idx[u16::from_le_bytes(buf[OFF_TAIL + 72..OFF_TAIL + 74].try_into().unwrap()) as usize], &board);
            let best = code_from_index(idx[u16::from_le_bytes(buf[OFF_TAIL + 74..OFF_TAIL + 76].try_into().unwrap()) as usize], &board);
            // tail floats: root_q@8 best_q@12 root_d@16 best_d@20 root_m@24 best_m@28 plies_left@32 result_q@36 result_d@40
            let ft = |o: usize| f32_at(&buf, OFF_TAIL + o);
            let mut rec = [0u8; 320];
            for s in 0..64 {
                rec[s / 2] |= board[s] << (4 * (s % 2));
            }
            rec[32] = castle;
            rec[33] = r50;
            rec[34] = data.len() as u8;
            rec[35] = stm;
            for (k, v) in [ft(36), ft(40), ft(8), ft(16), ft(12)].iter().enumerate() {
                rec[36 + 4 * k..40 + 4 * k].copy_from_slice(&v.to_le_bytes());
            }
            rec[56..58].copy_from_slice(&(ft(32).round().clamp(0.0, 65535.0) as u16).to_le_bytes());
            rec[58..60].copy_from_slice(&(ply.min(65535) as u16).to_le_bytes());
            rec[60..62].copy_from_slice(&played.to_le_bytes());
            rec[62..64].copy_from_slice(&best.to_le_bytes());
            for k in 0..64 {
                let (c, p) = data.get(k).copied().unwrap_or((0xFFFF, 0.0));
                rec[64 + 2 * k..66 + 2 * k].copy_from_slice(&c.to_le_bytes());
                let q = (p * 65535.0).round().clamp(0.0, 65535.0) as u16;
                rec[192 + 2 * k..194 + 2 * k].copy_from_slice(&q.to_le_bytes());
            }
            out.put(&rec);
            *stats.entry("written").or_default() += 1;
        }
    }
    match out {
        Sink::Flat(mut w) => w.flush().unwrap(),
        Sink::Packed(b) => b.close(),
    }
    let mut keys: Vec<_> = stats.iter().collect();
    keys.sort();
    eprintln!("convert {out_path}: {keys:?}");
}
