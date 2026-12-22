//! Zeroed, 64-byte aligned buffers for net weights and accumulators. Buffers
//! of 2 MB or more start on a 2 MB boundary and ask Linux for huge pages
//! before they are first written (as Rustduck's `hugemem`); a refused hint
//! only leaves 4 KB pages.

use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};

const HUGE: usize = 2 << 20;

/// Plain integers and floats: all-zero bytes are a valid value.
pub trait Plain: Copy {}
impl Plain for i8 {}
impl Plain for u8 {}
impl Plain for i16 {}
impl Plain for f32 {}

pub struct Buf<T: Plain> {
    ptr: *mut T,
    len: usize,
    layout: Layout,
}

// SAFETY: a Buf owns its elements like a Box<[T]>, and T is plain data.
unsafe impl<T: Plain> Send for Buf<T> {}
unsafe impl<T: Plain> Sync for Buf<T> {}

impl<T: Plain> Buf<T> {
    pub fn zeroed(len: usize) -> Self {
        let bytes = (len * std::mem::size_of::<T>()).max(1);
        let layout = Layout::from_size_align(bytes, if bytes >= HUGE { HUGE } else { 64 }).expect("buffer too large");
        // SAFETY: the layout has nonzero size; the advice covers only this
        // allocation, and the write initialises all of it.
        unsafe {
            let p = alloc(layout);
            if p.is_null() {
                handle_alloc_error(layout);
            }
            #[cfg(target_os = "linux")]
            if bytes >= HUGE {
                extern "C" {
                    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
                }
                const MADV_HUGEPAGE: i32 = 14;
                madvise(p as *mut std::ffi::c_void, bytes / HUGE * HUGE, MADV_HUGEPAGE);
            }
            std::ptr::write_bytes(p, 0, bytes);
            Buf { ptr: p as *mut T, len, layout }
        }
    }
}

impl<T: Plain> Drop for Buf<T> {
    fn drop(&mut self) {
        // SAFETY: allocated in `zeroed` with this layout; T needs no drop.
        unsafe { dealloc(self.ptr as *mut u8, self.layout) }
    }
}

impl<T: Plain> std::ops::Deref for Buf<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: `len` initialised elements live at `ptr`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T: Plain> std::ops::DerefMut for Buf<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above, and `self` is borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}
