//! Zeroed heap buffers for big randomly-accessed tables (the TT; the NNUE
//! feature transformer measured no gain at 12.6 MB, where the L2 TLB still
//! covers its hot rows). Buffers of 2 MB or more start on a 2 MB boundary
//! and, on Linux, are `madvise(MADV_HUGEPAGE)`'d *before* they are first
//! written, so transparent huge pages back them when the system allows it
//! (`/sys/kernel/mm/transparent_hugepage/enabled` = `[madvise]`, the common
//! default, or `[always]`). With 4 KB pages nearly every TT probe misses the
//! TLB. Pure performance: contents and lookups are unchanged, and a refused
//! hint (THP off, no free huge pages, other OS) just leaves 4 KB pages.

use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};
use std::ptr::NonNull;

const HUGE: usize = 2 << 20;

pub struct HugeBuf<T> {
    ptr: NonNull<T>,
    len: usize,
    layout: Layout,
    /// From `reserved`: given back with munmap.
    mapped: bool,
}

// SAFETY: HugeBuf owns its elements like a Box<[T]>.
unsafe impl<T: Send> Send for HugeBuf<T> {}
// SAFETY: as above; shared access only hands out &[T].
unsafe impl<T: Sync> Sync for HugeBuf<T> {}

impl<T> HugeBuf<T> {
    /// `len` zeroed elements.
    ///
    /// # Safety
    /// The all-zero bit pattern must be a valid `T`.
    pub unsafe fn zeroed(len: usize) -> Self {
        let bytes = (len * std::mem::size_of::<T>()).max(1);
        let align = if bytes >= HUGE { HUGE } else { std::mem::align_of::<T>().max(64) };
        let layout = Layout::from_size_align(bytes, align).expect("buffer too large");
        // SAFETY: `layout` has nonzero size.
        let p = unsafe { alloc(layout) };
        if p.is_null() {
            handle_alloc_error(layout);
        }
        // Not alloc_zeroed: for this alignment it zero-fills with memset,
        // which would fault the pages in (as 4 KB pages) before the advice.
        if bytes >= HUGE {
            advise_huge(p, bytes);
        }
        // SAFETY: `p` is valid for `bytes` writes.
        unsafe { std::ptr::write_bytes(p, 0, bytes) };
        Self { ptr: NonNull::new(p as *mut T).unwrap(), len, layout, mapped: false }
    }

    /// `len` zeroed elements that take memory only where they are used: room
    /// for a tree whose final size is not known. `None` where the system does not
    /// lend memory that way.
    ///
    /// # Safety
    /// As `zeroed`.
    pub unsafe fn reserved(len: usize) -> Option<Self> {
        #[cfg(unix)]
        {
            let bytes = (len * std::mem::size_of::<T>()).max(1).next_multiple_of(HUGE);
            let layout = Layout::from_size_align(bytes, HUGE).expect("buffer too large");
            // Read and write; private, anonymous, no swap kept for it.
            const FLAGS: i32 = if cfg!(target_os = "linux") { 0x2 | 0x20 | 0x4000 } else { 0x2 | 0x1000 | 0x40 };
            // SAFETY: a new mapping, a huge page longer than needed; what lies
            // before the first and behind the last whole one is given back.
            unsafe {
                let p = mmap(std::ptr::null_mut(), bytes + HUGE, 3, FLAGS, -1, 0) as *mut u8;
                if p as isize != -1 {
                    let skip = p.align_offset(HUGE);
                    if skip > 0 {
                        munmap(p as *mut _, skip);
                    }
                    if skip < HUGE {
                        munmap(p.add(skip + bytes) as *mut _, HUGE - skip);
                    }
                    let p = p.add(skip);
                    advise_huge(p, bytes);
                    return Some(Self { ptr: NonNull::new(p as *mut T).unwrap(), len, layout, mapped: true });
                }
            }
        }
        #[cfg(not(unix))]
        let _ = len;
        None
    }
}

#[cfg(unix)]
extern "C" {
    fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
}

impl<T: Copy> HugeBuf<T> {
    /// Gives the memory of a buffer from `reserved` back to the system; the buffer stays, and is taken where it is
    /// used again. What was in it is lost: zeroes or, where the system lends no memory that way, as it was.
    pub fn release(&mut self) {
        #[cfg(target_os = "linux")]
        if self.mapped {
            extern "C" {
                fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
            }
            const MADV_DONTNEED: i32 = 4;
            // SAFETY: the whole of a live private mapping of our own; it reads as zeroes afterwards, which `reserved`'s caller vouched for.
            unsafe { madvise(self.ptr.as_ptr() as *mut _, self.layout.size(), MADV_DONTNEED) };
        }
    }
}

impl<T: Copy> Clone for HugeBuf<T> {
    fn clone(&self) -> Self {
        // SAFETY: a HugeBuf<T> only exists through `zeroed`, whose caller
        // vouched that all-zero is a valid T.
        let mut b = unsafe { Self::zeroed(self.len) };
        b.copy_from_slice(self);
        b
    }
}

impl<T> Drop for HugeBuf<T> {
    fn drop(&mut self) {
        // SAFETY: allocated in `zeroed` with this layout; elements are dropped
        // first (no-op for the plain-data types used here).
        unsafe {
            std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), self.len));
            #[cfg(unix)]
            if self.mapped {
                munmap(self.ptr.as_ptr() as *mut _, self.layout.size());
                return;
            }
            dealloc(self.ptr.as_ptr() as *mut u8, self.layout);
        }
    }
}

impl<T> std::ops::Deref for HugeBuf<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: `len` initialised elements live at `ptr`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> std::ops::DerefMut for HugeBuf<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`, and `&mut self` is exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

#[cfg(target_os = "linux")]
fn advise_huge(ptr: *mut u8, bytes: usize) {
    extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    // SAFETY: [ptr, ptr + bytes) is a live allocation starting on a 2 MB
    // boundary (the advised range is rounded down into it); madvise only
    // changes paging policy and failure is harmless.
    unsafe {
        madvise(ptr as *mut std::ffi::c_void, bytes / HUGE * HUGE, MADV_HUGEPAGE);
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_huge(_ptr: *mut u8, _bytes: usize) {}
