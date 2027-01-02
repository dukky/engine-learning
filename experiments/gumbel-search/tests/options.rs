//! Every MCTS_* option must mean the same on the shared tree of several
//! threads as in the one-thread search, or be refused with a message. An
//! option read anywhere in `src` but missing from the table below fails here.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::process::{Command, Stdio};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Changes the search, and the shared tree with one thread searches the same.
    Same,
    /// As `Same`, on top of this other option (at its value in the table).
    With(&'static str),
    /// As `Same`, but without effect on a PUCT root (Gumbel) or on results at all.
    NoEffect,
    /// Not possible on the shared tree: a message, and the one-thread search.
    Refused,
    /// Not a setting of the search: the reason.
    Outside(&'static str),
}
use Kind::*;

/// A file per process: DUMP.<pid>, removed after the run.
const DUMP: &str = concat!(env!("CARGO_TARGET_TMPDIR"), "/dump");

const OPTIONS: &[(&str, &str, Kind)] = &[
    ("MCTS_BATCH", "8", Outside("another search (`batch`), one thread")),
    ("MCTS_BDEPTH", "2", Outside("detail of MCTS_BATCH")),
    ("MCTS_BRAMP", "8", Outside("detail of MCTS_BATCH")),
    ("MCTS_COLL", "8", Outside("detail of MCTS_BATCH")),
    ("MCTS_GPU", "", Outside("the library of a GPU, for MCTS_BATCH")),
    ("MCTS_BIGAT", "64", Outside("needs MCTS_BIGNET; one thread only")),
    ("MCTS_BIGNET", "", Outside("one thread only: a second net file")),
    ("MCTS_BEST", "0.5", Refused),
    ("MCTS_BESTK", "10", NoEffect), // needs MCTS_BEST
    ("MCTS_CACHE", "1000", NoEffect),
    ("MCTS_CBASE", "100", With("MCTS_CGROW")),
    ("MCTS_CGROW", "0.5", Same),
    ("MCTS_CHECKBONUS", "1.5", Same),
    ("MCTS_CLOCKFROM", "20", Same),
    ("MCTS_CONSIDERED", "8", NoEffect),
    ("MCTS_CONVERT", "0", Outside("endgame conversion, before the search")),
    ("MCTS_CPUCT", "2.5", Same),
    ("MCTS_CREW", "1", Outside("the threads' search of the compact tree with one thread too, for measurements")),
    ("MCTS_DEBUG", "1", Outside("output only")),
    ("MCTS_DUMP", DUMP, Refused),
    ("MCTS_DUMP_RATE", "0.1", Outside("detail of MCTS_DUMP")),
    ("MCTS_EARLYSTOP", "0", Same),
    ("MCTS_EDGES", "1", Outside("output only")),
    ("MCTS_FAST", "0", Outside("the old one-thread and shared trees in place of the compact one")),
    ("MCTS_FPU", "0.6", Same),
    ("MCTS_FPUMEAN", "1", Same),
    ("MCTS_GRAPH", "1", Refused),
    ("MCTS_GRAPHEPS", "0.1", NoEffect), // needs MCTS_GRAPH
    ("MCTS_GUMBEL", "0.5", NoEffect),
    ("MCTS_HALT", "0", Outside("clock, before the search")),
    ("MCTS_HEAD", "8", Same),
    ("MCTS_INFLIGHT", "2", Outside("shared tree only")),
    ("MCTS_L1ONLY", "1", Outside("netbench")),
    ("MCTS_L2PLAIN", "1", NoEffect),
    ("MCTS_LATE", "4", Refused),
    ("MCTS_LATENET", "", Outside("detail of MCTS_LATE: its net")),
    ("MCTS_LATE_XCLIP", "3", Outside("detail of MCTS_LATE")),
    ("MCTS_LCB", "1", Refused),
    ("MCTS_MATE1", "1", Same),
    ("MCTS_MAXNODES", "100000", Outside("shared tree only: its memory")),
    ("MCTS_NEEDORDER", "1", Outside("refuses a net when it is loaded")),
    ("MCTS_NET", "", Outside("in the base settings")),
    ("MCTS_NET2", "", Outside("measurement: a second policy net")),
    ("MCTS_NNUE_SCALE", "200", Same),
    ("MCTS_NNUE_TREE", "1", Refused),
    ("MCTS_NRESOLVE", "1", Same),
    ("MCTS_ORACLE", "1000", Outside("measurement: compact tree with one thread")),
    ("MCTS_ORACLEMIN", "64", Outside("detail of MCTS_ORACLE")),
    ("MCTS_ORACLEMIX", "0.5", Outside("detail of MCTS_ORACLE")),
    ("MCTS_OVERHEAD", "5", Outside("clock, before the search")),
    ("MCTS_PAR", "1", Outside("the shared tree itself")),
    ("MCTS_PARSTAT", "1", Outside("output only")),
    ("MCTS_PROF", "1", Outside("output only")),
    ("MCTS_PROVENMEAN", "1", Same),
    ("MCTS_PSHADOW", "", Outside("timing of another net, its policy unused")),
    ("MCTS_PTEMP", "1.5", Same),
    ("MCTS_PUCT", "0", Refused),
    ("MCTS_QDEPTH", "0", Same),
    ("MCTS_QMODE", "0", Same),
    ("MCTS_QPRUNE", "0", With("MCTS_QMODE")),
    ("MCTS_QUICK", "100", Outside("compact tree; stops the engine where another tree is asked for")),
    ("MCTS_QUANT", "0", Same),
    ("MCTS_REPCOUNT", "1", Same),
    ("MCTS_REUSE", "0", Same),
    ("MCTS_ROOTPUCT", "0", Refused),
    ("MCTS_RPTEMP", "1.8", Outside("as MCTS_QUICK")),
    ("MCTS_SEEPEN", "1.0", Same),
    ("MCTS_SIMD", "scalar", NoEffect),
    ("MCTS_SOLVER", "0", Same),
    ("MCTS_STOPSHARE", "0.3", Same),
    ("MCTS_SUB", "300", Outside("compact tree with one thread; stops the engine where another tree is asked for")),
    ("MCTS_SUBAT", "16", Outside("detail of MCTS_SUB")),
    ("MCTS_SUBW", "0.5", Outside("detail of MCTS_SUB")),
    ("MCTS_TBATCH", "8", Outside("compact tree with several threads only: a detail of how they share it")),
    ("MCTS_TBATCHAT", "64", Outside("detail of MCTS_TBATCH")),
    ("MCTS_TYIELD", "1", Outside("compact tree with several threads only, for experiments: gives way at every leaf")),
    ("MCTS_SEEN", "16", Outside("compact tree with several threads only: size of its table of positions, the results do not depend on it")),
    ("MCTS_THREADS", "4", Outside("the threads themselves")),
    ("MCTS_TIMED", "1", Outside("clock, before the search")),
    ("MCTS_TMCAP", "3", Outside("clock, before the search")),
    ("MCTS_TMDIV", "6", Outside("clock, before the search")),
    ("MCTS_TMEXT", "0.5", Refused),
    ("MCTS_SETTLE", "0", Outside("one thread: the match of question 109")),
    ("MCTS_TWIN", "1", Outside("as MCTS_QUICK")),
    ("MCTS_VALUE", "1", Same),
    ("MCTS_VLOSS", "0.2", Outside("shared tree only")),
    ("MCTS_VMIX", "0.6", Same),
    ("MCTS_VNET", "", Outside("in the base settings")),
    ("MCTS_VREF", "0.3", With("MCTS_VSPREAD")),
    ("MCTS_VRESOLVE", "1", Same),
    ("MCTS_VSCALE", "0.3", NoEffect),
    ("MCTS_VSHADOW", "", Outside("timing of another net, its value unused")),
    ("MCTS_VSPREAD", "0.5", Same),
    ("MCTS_XCLIP", "3", Same),
];

/// Two moves of a game (the second reuses the tree), an obvious move, a mating position and an
/// attack with mates near, a running fifty-move clock and a repetition two plies away; a position full of
/// captures (for MCTS_QPRUNE and MCTS_PROVENMEAN) and one with mates near (for MCTS_PROVENMEAN).
const GO: &str = "uci\nisready\nposition fen r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10\ngo nodes 3000\n\
position fen r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10 moves a2a3 a7a6\ngo nodes 3000\n\
position fen 6k1/5ppp/8/3q4/4P3/8/5PPP/6K1 w - - 0 1\ngo nodes 3000\n\
position fen 7k/8/8/8/8/8/R7/1R4K1 w - - 0 1\ngo nodes 400\n\
position fen r1b2rk1/pp3ppp/2n1p3/3pP3/1b1P2Q1/2NB4/PP3PPP/R1B1K2R w KQ - 43 40 moves g4g3 g8h8\ngo nodes 3000\n\
position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1\ngo nodes 3000\n\
position fen 6k1/5ppp/8/3Q4/8/8/q4PPP/6K1 w - - 0 1\ngo nodes 3000\nquit\n";

/// (results without times, was a setting refused)
fn play(extra: &[(&str, &str)]) -> (Vec<String>, bool) {
    play_lines(GO, extra)
}

fn play_lines(go: &str, extra: &[(&str, &str)]) -> (Vec<String>, bool) {
    let nets = concat!(env!("CARGO_MANIFEST_DIR"), "/../t80-bootstrap/nets/");
    let mut c = Command::new(env!("CARGO_BIN_EXE_mcts_uci"));
    for (k, _) in std::env::vars().filter(|(k, _)| k.starts_with("MCTS_")) {
        c.env_remove(k);
    }
    c.env("MCTS_NET", format!("{nets}p1b.mcn")).env("MCTS_VNET", format!("{nets}v1.mcn"));
    // (MCTS_QUICK is on by default on the compact tree and unknown to the others)
    c.env("MCTS_QMODE", "1").env("MCTS_ROOTPUCT", "1").env("MCTS_CONVERT", "0").env("MCTS_QUICK", "0").envs(extra.iter().copied());
    let mut p = c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
    p.stdin.take().unwrap().write_all(go.as_bytes()).unwrap();
    let file = format!("{DUMP}.{}", p.id());
    let out = p.wait_with_output().unwrap();
    let _ = std::fs::remove_file(file);
    assert!(out.status.success(), "{extra:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    let mut res = Vec::new();
    for l in text.lines().filter(|l| l.starts_with("info depth") || l.starts_with("bestmove")) {
        let mut w: Vec<&str> = l.split(' ').collect();
        for t in ["time", "nps"] {
            if let Some(i) = w.iter().position(|x| *x == t) {
                w.drain(i..i + 2);
            }
        }
        res.push(w.join(" "));
    }
    assert_eq!(res.iter().filter(|l| l.starts_with("bestmove")).count(), go.matches("\ngo ").count(), "{extra:?}");
    (res, text.contains("works with one thread only: searching with one thread"))
}

#[test]
fn the_table_names_every_option() {
    fn read(dir: &std::path::Path, found: &mut BTreeSet<String>) {
        for e in std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
            if e.is_dir() {
                read(&e, found);
            } else {
                let text = std::fs::read_to_string(&e).unwrap();
                found.extend(text.split('"').filter(|w| w.starts_with("MCTS_") && w.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')).map(String::from));
            }
        }
    }
    let mut found = BTreeSet::new();
    read(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut found);
    let table: BTreeSet<String> = OPTIONS.iter().map(|o| o.0.to_string()).collect();
    assert_eq!(found, table, "say in OPTIONS what a new option does with several threads");
}

#[test]
fn every_option_is_followed_or_refused() {
    let base = play(&[]).0;
    let mut bad = BTreeMap::new();
    for &(name, value, kind) in OPTIONS {
        if matches!(kind, Outside(_)) {
            continue;
        }
        let mut set = vec![(name, value)];
        let mut without = base.clone();
        if let With(x) = kind {
            set.push((x, OPTIONS.iter().find(|o| o.0 == x).unwrap().1));
            without = play(&set[1..]).0;
        }
        let one = play(&set).0;
        // (a refused setting is searched by one thread, so four must agree too)
        let (shared, refused) = {
            set.push(if kind == Refused { ("MCTS_THREADS", "4") } else { ("MCTS_PAR", "1") });
            play(&set)
        };
        let mut say = |x| {
            bad.insert(name, x);
        };
        if shared != one {
            say("not the same search as with one thread");
        }
        if refused != (kind == Refused) {
            say(if refused { "refused" } else { "not refused" });
        }
        if matches!(kind, Same | With(_)) && one == without {
            say("no effect at this value: the test shows nothing");
        }
        if kind == NoEffect && one != base {
            say("has an effect");
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// fastchess asks `isready` before and after every `position`: the tree of the
/// last move must still be there.
#[test]
fn isready_keeps_the_tree() {
    let asked = GO.replace("\nposition", "\nisready\nposition").replace("\ngo", "\nisready\ngo");
    for threads in ["0", "1"] {
        assert_eq!(play_lines(GO, &[("MCTS_PAR", threads)]).0, play_lines(&asked, &[("MCTS_PAR", threads)]).0);
    }
}

/// The switches that touch counts, sums or values, together with the
/// exploration by value spread as it is played.
#[test]
fn switches_go_with_the_value_spread() {
    let spread = [("MCTS_VSPREAD", "1.0"), ("MCTS_VREF", "0.25")];
    // (added: Kf2 brings back a position of the game, and two positions with mates near)
    let go = GO.replace("quit\n", "position fen 8/5pk1/6p1/3P4/1p3P2/1P4P1/5K2/8 w - - 0 40 moves f2e3 g7f8 e3f2 f8g7 f2f3 g7f8\ngo nodes 3000\n\
position fen 6k1/5ppp/8/3Q4/8/8/q4PPP/6K1 w - - 0 1\ngo nodes 6000\n\
position fen 2kr3r/ppp2ppp/2n5/8/2B1q1b1/5N2/PPP1QPPP/R1B2RK1 w - - 0 1\ngo nodes 6000\nquit\n");
    // (the own net alone, so that the test does not hang on which NNUE is built in)
    let play = |x: &[(&str, &str)]| play_lines(&go, &[x, &[("MCTS_VALUE", "0")]].concat());
    let base = play(&spread).0;
    for x in [("MCTS_PROVENMEAN", "1"), ("MCTS_CLOCKFROM", "20"), ("MCTS_REPCOUNT", "1")] {
        let one = play(&[spread[0], spread[1], x]);
        let shared = play(&[spread[0], spread[1], x, ("MCTS_PAR", "1")]);
        assert_eq!(one, shared, "{x:?}");
        assert_ne!(one.0, base, "{x:?} changes nothing");
    }
}

fn field(line: &str, name: &str) -> i64 {
    line.split_once(&format!(" {name} ")).unwrap_or_else(|| panic!("{line}")).1.split(' ').next().unwrap().parse().unwrap()
}

/// `go` with one legal move: no search, and the game's repetitions still count.
#[test]
fn a_forced_move_is_played_at_once() {
    // White has one move each time, and is a queen down; after 1.Kh1 Ka7 2.Kg1 Ka8
    // the next Kh1 repeats, which is scored as a draw
    let start = "position fen k7/8/8/8/8/8/4q3/6K1 w - - 0 1 moves";
    let ask = |moves: &str| format!("uci\nisready\n{start}{moves}\ngo nodes 3000\ngo wtime 10000 btime 10000\nquit\n").replace(" moves\n", "\n");
    for par in ["0", "1"] {
        let x = [("MCTS_PAR", par)];
        for (moves, mv, drawn) in [("", "g1h1", false), (" g1h1 a8a7", "h1g1", false), (" g1h1 a8a7 h1g1 a7a8", "g1h1", true)] {
            let r = play_lines(&ask(moves), &x).0;
            for two in r.chunks(2) {
                assert_eq!(two[1], format!("bestmove {mv}"));
                assert!(field(&two[0], "nodes") <= 2, "{}", two[0]);
                assert_eq!(field(&two[0], "score cp") == 0, drawn, "{moves}: {}", two[0]);
            }
        }
    }
}

/// The option reaches the search, also in the middle of a game: a small `Hash`
/// changes a search that outgrows it, its default does not, and all simulations are done.
#[test]
fn the_hash_option_is_followed() {
    let fen = "position fen r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10";
    let game = |first: &str, then: &str| format!("uci\n{first}isready\n{fen}\ngo nodes 30000\n{then}{fen} moves a2a3 a7a6\ngo nodes 30000\nquit\n");
    let hash = |mb: &str| format!("setoption name Hash value {mb}\n");
    for par in ["0", "1"] {
        let x = [("MCTS_PAR", par), ("MCTS_EARLYSTOP", "0")];
        let run = |a: &str, b: &str| play_lines(&game(a, b), &x).0;
        let base = run("", "");
        assert_eq!(run(&hash("5500"), ""), base);
        let small = run(&hash("4"), "");
        assert!(small[0] != base[0] && small[2] != base[2], "{small:?}");
        // set between two moves: the first search is as without it, the second starts anew
        let later = run("", &hash("4"));
        assert_eq!(later[..2], base[..2]);
        assert_ne!(later[2], base[2]);
        let fresh = play_lines(&format!("uci\n{}isready\n{fen} moves a2a3 a7a6\ngo nodes 30000\nquit\n", hash("4")), &x).0;
        assert_eq!(later[2..], fresh[..], "nothing of the old tree is left");
        for l in small.iter().chain(&later).filter(|l| l.starts_with("info")) {
            assert!(field(l, "nodes") > 25_000, "the search goes on: {l}");
        }
    }
}

/// `MCTS_BIGNET` with one thread: 0 visits is off (not the big net everywhere), a few visits are not, and other trees know nothing of it.
#[test]
fn the_pair_of_nets_can_be_off() {
    let big = concat!(env!("CARGO_MANIFEST_DIR"), "/../t80-bootstrap/nets/policy-18.mcn");
    let base = play(&[]);
    assert_eq!(play(&[("MCTS_BIGNET", big), ("MCTS_BIGAT", "0")]), base);
    assert_eq!(play(&[("MCTS_BIGAT", "0")]), base, "off needs no file");
    assert_ne!(play(&[("MCTS_BIGNET", big), ("MCTS_BIGAT", "16")]).0, base.0);
    assert_ne!(play(&[("MCTS_BIGNET", big)]).0, play(&[("MCTS_NET", big)]).0);
    assert_eq!(play(&[("MCTS_FAST", "0"), ("MCTS_BIGNET", big), ("MCTS_BIGAT", "16")]), play(&[("MCTS_FAST", "0")]));
}
