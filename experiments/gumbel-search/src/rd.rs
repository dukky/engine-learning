//! Rustduck (our own alpha-beta engine) as a child process, for the hybrid
//! switches `MCTS_VETO` and `MCTS_SUBRD`. It only ever scores positions the
//! tree asks about; the choice of a move stays with the tree.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub struct Rd {
    child: Child,
    to: ChildStdin,
    from: BufReader<ChildStdout>,
}

impl Rd {
    /// Start the engine at `path` with `hash` MB.
    pub fn new(path: &str, hash: u32) -> std::io::Result<Rd> {
        let mut child = Command::new(path).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
        let (to, from) = (child.stdin.take().expect("stdin"), BufReader::new(child.stdout.take().expect("stdout")));
        let mut rd = Rd { child, to, from };
        rd.send(&format!("uci\nsetoption name OwnBook value false\nsetoption name Hash value {hash}\nisready"))?;
        rd.until("readyok", |_| {})?;
        Ok(rd)
    }

    fn send(&mut self, s: &str) -> std::io::Result<()> {
        writeln!(self.to, "{s}")?;
        self.to.flush()
    }

    fn until(&mut self, end: &str, mut each: impl FnMut(&str)) -> std::io::Result<()> {
        let mut line = String::new();
        loop {
            line.clear();
            if self.from.read_line(&mut line)? == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            if line.starts_with(end) {
                return Ok(());
            }
            each(&line);
        }
    }

    pub fn new_game(&mut self) {
        let _ = self.send("ucinewgame\nisready").and_then(|_| self.until("readyok", |_| {}));
    }

    /// Score in centipawns for the side to move after about `nodes` nodes on
    /// `position` (a whole UCI `position` command). Mates are +-(10000 - moves).
    pub fn score(&mut self, position: &str, nodes: u64) -> Option<i32> {
        self.send(&format!("{position}\ngo nodes {nodes}")).ok()?;
        let mut out = None;
        self.until("bestmove", |l| {
            let mut t = l.split_whitespace();
            if t.any(|x| x == "score") {
                let kind = t.next();
                if let Some(x) = t.next().and_then(|v| v.parse::<i32>().ok()) {
                    out = Some(if kind == Some("mate") { (10_000 - x.abs()) * if x > 0 { 1 } else { -1 } } else { x });
                }
            }
        })
        .ok()?;
        out
    }
}

impl Drop for Rd {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}
