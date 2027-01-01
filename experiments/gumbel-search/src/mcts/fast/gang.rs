//! Threads that stay between searches. What a thread has at hand (the nets'
//! sums of recent positions, in thread-local storage) is still there at the next
//! move, and no thread is started on the clock.

use std::any::Any;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

type Job = &'static (dyn Fn(usize) + Sync);

#[derive(Default)]
struct State {
    /// The work at hand and a number that is new for each.
    job: Option<(Job, u64)>,
    /// How many of the threads are to do it, and how many have not finished.
    want: usize,
    left: usize,
    panic: Option<Box<dyn Any + Send>>,
    quit: bool,
}

#[derive(Default)]
struct Board {
    state: Mutex<State>,
    start: Condvar,
    done: Condvar,
}

#[derive(Default)]
pub struct Gang {
    board: Arc<Board>,
    threads: Vec<JoinHandle<()>>,
    jobs: u64,
}

fn serve(b: &Board, me: usize) {
    let mut last = 0;
    loop {
        let job = {
            let mut s = b.state.lock().unwrap();
            loop {
                if s.quit {
                    return;
                }
                match s.job {
                    Some((job, k)) if k != last && me <= s.want => {
                        last = k;
                        break job;
                    }
                    _ => s = b.start.wait(s).unwrap(),
                }
            }
        };
        let r = catch_unwind(AssertUnwindSafe(|| job(me)));
        let mut s = b.state.lock().unwrap();
        if let Err(p) = r {
            s.panic.get_or_insert(p);
        }
        s.left -= 1;
        if s.left == 0 {
            b.done.notify_one();
        }
    }
}

/// Waits for the threads, also when the caller's own part panics: the work borrows from its stack.
struct Wait<'a>(&'a Board);
impl Drop for Wait<'_> {
    fn drop(&mut self) {
        let mut s = self.0.state.lock().unwrap();
        while s.left > 0 {
            s = self.0.done.wait(s).unwrap();
        }
        s.job = None;
    }
}

impl Gang {
    /// `mine` here and `f(1)` to `f(n - 1)` on other threads, all at once; returns when all have
    /// ended. A panic in any of them is passed on. If the system gives fewer threads, fewer run:
    /// the result is how many.
    pub fn run(&mut self, n: usize, mine: impl FnOnce(), f: &(dyn Fn(usize) + Sync)) -> usize {
        while self.threads.len() + 1 < n {
            let (b, me) = (self.board.clone(), self.threads.len() + 1);
            match std::thread::Builder::new().spawn(move || serve(&b, me)) {
                Ok(t) => self.threads.push(t),
                Err(_) => break,
            }
        }
        let want = n.saturating_sub(1).min(self.threads.len());
        // SAFETY: the threads use `f` only between here and the end of `Wait::drop`, which
        // runs before this function returns or unwinds.
        let job: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(f) };
        self.jobs += 1;
        {
            let mut s = self.board.state.lock().unwrap();
            // (a panic of a run that the caller's own part ended is not this run's)
            (s.job, s.want, s.left, s.panic) = (Some((job, self.jobs)), want, want, None);
        }
        self.board.start.notify_all();
        let wait = Wait(&self.board);
        mine();
        drop(wait);
        let p = self.board.state.lock().unwrap().panic.take();
        if let Some(p) = p {
            resume_unwind(p);
        }
        want + 1
    }
}

impl Drop for Gang {
    fn drop(&mut self) {
        if let Ok(mut s) = self.board.state.lock() {
            s.quit = true;
        }
        self.board.start.notify_all();
        self.threads.drain(..).for_each(|t| drop(t.join()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::*};

    #[test]
    fn all_take_part_every_time() {
        let mut g = Gang::default();
        for n in [1, 4, 2, 8, 8, 3, 1, 8] {
            let (sum, count) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let f = |k| {
                sum.fetch_add(k, SeqCst);
                count.fetch_add(1, SeqCst);
            };
            g.run(n, || f(0), &f);
            assert_eq!((sum.into_inner(), count.into_inner()), (n * (n - 1) / 2, n));
        }
    }

    #[test]
    fn a_panic_is_passed_on_and_the_gang_lives() {
        let mut g = Gang::default();
        for who in [0, 2] {
            assert!(catch_unwind(AssertUnwindSafe(|| g.run(4, || assert!(who != 0), &|k| assert!(k != who)))).is_err());
            let n = AtomicUsize::new(0);
            let f = |_| {
                n.fetch_add(1, SeqCst);
            };
            g.run(4, || f(0), &f);
            assert_eq!(n.into_inner(), 4);
        }
    }
}
