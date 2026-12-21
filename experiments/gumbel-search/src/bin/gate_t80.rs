//! Pre-match gates on held-out T80P records (`experiments/t80-bootstrap`).
//!
//! usage: gate_t80 VAL.t80p MCNET [OLD.rdpol] [--every K] [--max N]
//! Policy: top-1 agreement with the most-visited T80 move and mean rank of that
//! move, for the new net and (optionally) the old .rdpol policy.
//! Value: W/D/L log loss vs the game result and AUC on decisive games, for the
//! new net and for the NNUE (logistic of cp at the best of several scales).
//! Buckets by ply index in the game record: 0-19, 20-79, 80+.

use chesscore::Move;
use chesscore_nnue::Position as Board;
use gumbel_search::mcnet::McNet;
use gumbel_search::policy::PolicyNet;

const REC: usize = 320;

fn auc(s: &[(f32, bool)]) -> f64 {
    let mut v = s.to_vec();
    v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let (mut rank_sum, mut n1, mut n0) = (0f64, 0f64, 0f64);
    let mut i = 0;
    while i < v.len() {
        let mut j = i;
        while j < v.len() && v[j].0 == v[i].0 {
            j += 1;
        }
        let avg = (i + j + 1) as f64 / 2.0;
        for k in i..j {
            if v[k].1 {
                rank_sum += avg;
                n1 += 1.0;
            } else {
                n0 += 1.0;
            }
        }
        i = j;
    }
    (rank_sum - n1 * (n1 + 1.0) / 2.0) / (n1 * n0).max(1.0)
}

#[derive(Default)]
struct Bucket {
    n: usize,
    new_top1: usize,
    new_rank: f64,
    old_top1: usize,
    old_rank: f64,
    new_vloss: f64,
    nnue_sc: Vec<(f32, f32)>, // (cp, result score 0/0.5/1)
    new_auc: Vec<(f32, bool)>,
}

fn rank_of(scores: &[f32], target: usize) -> usize {
    scores.iter().filter(|&&s| s > scores[target]).count() + 1
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let val = std::fs::read(&args[1]).expect("val file");
    let net = McNet::load(&args[2]).expect("net");
    let old = args.get(3).filter(|a| !a.starts_with("--")).map(|p| PolicyNet::load(p).expect("old policy"));
    let get = |flag: &str, d: usize| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d);
    let every = get("--every", 40);
    let max = get("--max", 50_000);
    let chars = ['P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k'];
    let mut buckets: Vec<Bucket> = (0..3).map(|_| Bucket::default()).collect();
    let mut done = 0;
    let n_rec = val.len() / REC;
    let mut r = 0;
    while r < n_rec && done < max {
        let rec = &val[r * REC..(r + 1) * REC];
        r += every;
        let black = rec[35] == 1;
        let flip = if black { 56 } else { 0 };
        let mut real = [0u8; 64];
        for s in 0..64 {
            let p = (rec[s / 2] >> (4 * (s % 2))) & 15;
            if p == 0 {
                continue;
            }
            // stm-frame code: 1..6 ours, 7..12 theirs -> real colour
            let ours = p <= 6;
            let kind = (p - 1) % 6;
            let white = ours != black;
            real[s ^ flip] = if white { kind + 1 } else { kind + 7 };
        }
        let mut fen = String::new();
        for rk in (0..8).rev() {
            let mut e = 0;
            for f in 0..8 {
                let p = real[rk * 8 + f];
                if p == 0 {
                    e += 1;
                } else {
                    if e > 0 {
                        fen += &e.to_string();
                        e = 0;
                    }
                    fen.push(chars[p as usize - 1]);
                }
            }
            if e > 0 {
                fen += &e.to_string();
            }
            if rk > 0 {
                fen.push('/');
            }
        }
        let c = rec[32];
        let mut cs = String::new();
        let (k, q, kk, qq) = if black { (4, 8, 1, 2) } else { (1, 2, 4, 8) }; // which stm-frame bit means K,Q,k,q
        if c & k != 0 { cs.push('K'); }
        if c & q != 0 { cs.push('Q'); }
        if c & kk != 0 { cs.push('k'); }
        if c & qq != 0 { cs.push('q'); }
        if cs.is_empty() { cs.push('-'); }
        fen += &format!(" {} {} - {} 1", if black { "b" } else { "w" }, cs, rec[33]);
        let board = Board::from_fen(&fen).expect("fen");
        let moves: Vec<Move> = board.legal_moves();
        let code = |m: &Move| -> u16 {
            let pr = match m.promotion() {
                Some(chesscore::PieceType::Knight) => 1,
                Some(chesscore::PieceType::Rook) => 2,
                Some(chesscore::PieceType::Bishop) => 3,
                _ => 0,
            };
            (m.from() as usize ^ flip) as u16 | ((m.to() as usize ^ flip) as u16) << 6 | pr << 12
        };
        let best_code = u16::from_le_bytes([rec[64], rec[65]]);
        let Some(target) = moves.iter().position(|m| code(m) == best_code) else {
            eprintln!("target not legal: {fen}");
            continue;
        };
        let ply = u16::from_le_bytes([rec[58], rec[59]]) as usize;
        let b = &mut buckets[if ply < 20 { 0 } else if ply < 80 { 1 } else { 2 }];
        let rq = f32::from_le_bytes(rec[36..40].try_into().unwrap());
        let rd = f32::from_le_bytes(rec[40..44].try_into().unwrap());
        let res_score = (1.0 + rq) / 2.0; // 1 win, 0.5 draw, 0 loss for the side to move
        let o = net.eval(&board, &moves);
        let nr = rank_of(&o.logits, target);
        b.n += 1;
        b.new_top1 += (nr == 1) as usize;
        b.new_rank += nr as f64;
        if let Some(old) = &old {
            let s = old.move_scores(&board, &moves);
            let orank = rank_of(&s, target);
            b.old_top1 += (orank == 1) as usize;
            b.old_rank += orank as f64;
        }
        let wdl_t = [(1.0 + rq - rd) / 2.0, rd, (1.0 - rq - rd) / 2.0];
        b.new_vloss -= (0..3).map(|i| wdl_t[i] as f64 * (o.wdl[i].max(1e-7) as f64).ln()).sum::<f64>();
        b.nnue_sc.push((board.evaluate() as f32, res_score));
        if rq != 0.0 {
            b.new_auc.push((o.wdl[0] - o.wdl[2], rq > 0.0));
        }
        done += 1;
    }
    println!("records {done} (every {every}th of {n_rec})");
    let names = ["ply 0-19", "ply 20-79", "ply 80+", "all"];
    let mut all = Bucket::default();
    for b in &buckets {
        all.n += b.n;
        all.new_top1 += b.new_top1;
        all.new_rank += b.new_rank;
        all.old_top1 += b.old_top1;
        all.old_rank += b.old_rank;
        all.new_vloss += b.new_vloss;
        all.nnue_sc.extend(&b.nnue_sc);
        all.new_auc.extend(&b.new_auc);
    }
    // NNUE: pick the logistic scale with the best log loss on all positions (its best case)
    let ll = |sc: &[(f32, f32)], s: f32| -> f64 {
        sc.iter().map(|&(cp, y)| {
            let p = (1.0 / (1.0 + (-cp / s).exp())).clamp(1e-6, 1.0 - 1e-6) as f64;
            -(y as f64 * p.ln() + (1.0 - y as f64) * (1.0 - p).ln())
        }).sum::<f64>() / sc.len().max(1) as f64
    };
    let scale = [50f32, 100., 150., 200., 300., 400., 600., 800.].into_iter().min_by(|&a, &b| ll(&all.nnue_sc, a).partial_cmp(&ll(&all.nnue_sc, b)).unwrap()).unwrap();
    println!("NNUE logistic scale (best on all): {scale} cp");
    println!("{:10} {:>7} {:>8} {:>8} {:>8} {:>8} {:>9} {:>9} {:>9} {:>9}", "bucket", "n", "new_top1", "new_rank", "old_top1", "old_rank", "newAUC", "nnueAUC", "newLLres", "nnueLLres");
    for (name, b) in names.iter().zip(buckets.iter().chain(std::iter::once(&all))) {
        let nn = b.n.max(1) as f64;
        let nnue_auc: Vec<(f32, bool)> = b.nnue_sc.iter().filter(|x| x.1 != 0.5).map(|x| (x.0, x.1 > 0.5)).collect();
        // log loss of expected score vs result score (binary cross-entropy with soft target), both models
        let new_ll_score = {
            // reuse the W/D/L loss as the new net's value loss; report BCE on score for comparability below
            b.new_vloss / nn
        };
        println!(
            "{:10} {:>7} {:>8.4} {:>8.2} {:>8.4} {:>8.2} {:>9.4} {:>9.4} {:>9.4} {:>9.4}",
            name, b.n, b.new_top1 as f64 / nn, b.new_rank / nn, b.old_top1 as f64 / nn, b.old_rank / nn,
            auc(&b.new_auc), auc(&nnue_auc), new_ll_score, ll(&b.nnue_sc, scale)
        );
    }
    println!("note: newLLres = W/D/L cross-entropy vs result; nnueLLres = binary cross-entropy of score vs result (not the same loss; compare AUCs)");
}
