//! The CPU backend: aligned allocations, an in-order stream, and the kernel dispatcher.
//!
//! There is no device and no runtime: a buffer is host memory, a "launch" is a Rust function, and the only thing
//! that has to be enforced is that a pointer argument really points into a live allocation (issue #189: the #177
//! mismatch class must be an error here, not memory read at random).

use rayon::prelude::*;
use std::alloc::{Layout, alloc, dealloc};
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::{Arc, LazyLock, Mutex, OnceLock, Weak};

use crate::{Arg, DeviceError, Result};

mod q4;

/// One host allocation. Views hold the same `Arc`, so the memory lives until the last window is dropped.
pub struct Alloc {
    ptr: NonNull<u8>,
    size: usize,
    backing: Backing,
}

/// Where the bytes of an allocation come from.
enum Backing {
    /// The global allocator, with this layout.
    Heap(Layout),
    /// An anonymous mapping `[base, base + len)` that `ptr` points into, so that file pages can be mapped over its
    /// interior (`map_file`). A weight mapped this way is page cache: the kernel drops it under pressure and reads it
    /// back from the file, instead of keeping a private copy that can only go to swap.
    #[cfg(target_os = "linux")]
    Mmap { base: *mut u8, len: usize },
}

#[cfg(target_os = "linux")]
mod sys {
    use std::ffi::c_void;
    // The values are the same on x86_64 and aarch64 Linux.
    pub const PROT_READ: i32 = 1;
    pub const PROT_WRITE: i32 = 2;
    pub const MAP_PRIVATE: i32 = 2;
    pub const MAP_FIXED: i32 = 0x10;
    pub const MAP_ANONYMOUS: i32 = 0x20;
    pub const MAP_NORESERVE: i32 = 0x4000;
    pub const PAGE: usize = 4096;
    unsafe extern "C" {
        pub fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
        pub fn sysconf(name: i32) -> i64;
    }
    /// `_SC_PAGESIZE` is 30 on both architectures.
    pub fn page() -> usize {
        // SAFETY: sysconf has no preconditions.
        let p = unsafe { sysconf(30) };
        if p > 0 { p as usize } else { PAGE }
    }
}

// SAFETY: the allocation is plain host memory, owned by the Arc.
unsafe impl Send for Alloc {}
// SAFETY: the allocation is plain host memory, owned by the Arc.
unsafe impl Sync for Alloc {}

impl Alloc {
    fn new(bytes: usize) -> Result<Arc<Self>> {
        let size = bytes.max(4);
        // 64 bytes: one cache line, so a row of the weight matrix starts aligned whatever the tensor offset is.
        let layout =
            Layout::from_size_align(size, 64).map_err(|e| DeviceError::new(format!("cpu alloc({size}): {e}")))?;
        // SAFETY: the layout has a non-zero size.
        let ptr =
            NonNull::new(unsafe { alloc(layout) }).ok_or_else(|| DeviceError::new(format!("cpu alloc({size})")))?;
        Ok(Self::register(Alloc {
            ptr,
            size: layout.size(),
            backing: Backing::Heap(layout),
        }))
    }

    fn register(a: Alloc) -> Arc<Self> {
        crate::note_alloc(a.size);
        let a = Arc::new(a);
        registry()
            .lock()
            .unwrap()
            .insert(a.ptr.as_ptr() as u64, Arc::downgrade(&a));
        a
    }

    /// An allocation whose start sits at `phase` bytes past a page boundary, so that a file range whose offset has
    /// the same phase can later be mapped over it page for page (`map_file`). The format aligns tensors to 32 bytes,
    /// not to pages, which is why the buffer follows the file and not the other way round.
    #[cfg(target_os = "linux")]
    fn new_phased(bytes: usize, phase: usize) -> Result<Arc<Self>> {
        let page = sys::page();
        let phase = phase % page;
        let size = bytes.max(4);
        let len = (phase + size).div_ceil(page) * page;
        // SAFETY: an anonymous private mapping at an address the kernel chooses.
        let base = unsafe {
            sys::mmap(
                std::ptr::null_mut(),
                len,
                sys::PROT_READ | sys::PROT_WRITE,
                sys::MAP_PRIVATE | sys::MAP_ANONYMOUS | sys::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if base as isize == -1 {
            return Err(DeviceError::new(format!(
                "cpu mmap({len}): {}",
                std::io::Error::last_os_error()
            )));
        }
        let base = base.cast::<u8>();
        // SAFETY: `phase < page <= len`, inside the mapping.
        let ptr = NonNull::new(unsafe { base.add(phase) }).ok_or_else(|| DeviceError::new("cpu mmap returned null"))?;
        Ok(Self::register(Alloc {
            ptr,
            size,
            backing: Backing::Mmap { base, len },
        }))
    }

    #[cfg(not(target_os = "linux"))]
    fn new_phased(bytes: usize, _phase: usize) -> Result<Arc<Self>> {
        Self::new(bytes)
    }

    pub fn ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn len(&self) -> usize {
        self.size
    }

    pub fn is_empty(&self) -> bool {
        self.size == 0
    }
}

impl Drop for Alloc {
    fn drop(&mut self) {
        crate::note_free(self.size);
        registry().lock().unwrap().remove(&(self.ptr.as_ptr() as u64));
        match self.backing {
            // SAFETY: allocated with this exact layout in `Alloc::new`.
            Backing::Heap(layout) => unsafe { dealloc(self.ptr.as_ptr(), layout) },
            // SAFETY: the whole mapping made in `new_phased`, file pages mapped over it included.
            #[cfg(target_os = "linux")]
            Backing::Mmap { base, len } => unsafe {
                sys::munmap(base.cast(), len);
            },
        }
    }
}

fn registry() -> &'static Mutex<HashMap<u64, Weak<Alloc>>> {
    static REG: OnceLock<Mutex<HashMap<u64, Weak<Alloc>>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The workers a launch may use: `MALLEUS_CPU_THREADS`, else every core. The decode issues hundreds of small
/// launches per token, so the pool is built once instead of one thread per launch.
fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::env::var("MALLEUS_CPU_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |v| v.get()));
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("build the CPU worker pool")
    })
}

/// The worker count, for the banner and the gates' numbers.
pub fn threads() -> usize {
    pool().current_num_threads()
}

/// A window `[off, off + len)` into an allocation.
pub struct Buf {
    alloc: Arc<Alloc>,
    off: usize,
    len: usize,
}

impl Buf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        Ok(Buf {
            alloc: Alloc::new(bytes)?,
            off: 0,
            len: bytes,
        })
    }

    /// See [`Alloc::new_phased`].
    pub fn alloc_phased(bytes: usize, phase: usize) -> Result<Self> {
        Ok(Buf {
            alloc: Alloc::new_phased(bytes, phase)?,
            off: 0,
            len: bytes,
        })
    }

    /// Fills `[at, at + len)` of the window from `file` at `file_off`: the whole pages inside the range are the
    /// file's own pages (a private mapping: a write would copy the page, never reach the file), the partial pages
    /// at both ends are read. Returns false, having done nothing, when the window is not an mmap allocation or the
    /// page phases of the buffer and of the file range differ; the caller then copies.
    #[cfg(target_os = "linux")]
    pub fn map_file(&self, at: usize, file: &std::fs::File, file_off: u64, len: usize) -> Result<bool> {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::FileExt;
        if !matches!(self.alloc.backing, Backing::Mmap { .. }) || at + len > self.len {
            return Ok(false);
        }
        let page = sys::page();
        let addr = self.addr() as usize + at;
        if addr % page != (file_off as usize) % page {
            return Ok(false);
        }
        let p0 = addr.div_ceil(page) * page;
        let p1 = ((addr + len) / page) * page;
        let io = |e: std::io::Error| DeviceError::new(format!("cpu map_file: {e}"));
        if p0 >= p1 {
            // SAFETY: the range is inside this live window.
            let dst = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            file.read_exact_at(dst, file_off).map_err(io)?;
            return Ok(true);
        }
        let head = p0 - addr;
        let tail = addr + len - p1;
        // SAFETY: `[p0, p1)` is whole pages inside the anonymous mapping that backs this window; MAP_FIXED replaces
        // them with private file pages of the same length, at a file offset that is page aligned by the phase check.
        let r = unsafe {
            sys::mmap(
                p0 as *mut _,
                p1 - p0,
                sys::PROT_READ | sys::PROT_WRITE,
                sys::MAP_PRIVATE | sys::MAP_FIXED,
                file.as_raw_fd(),
                (file_off + head as u64) as i64,
            )
        };
        if r as isize == -1 || r as usize != p0 {
            return Err(DeviceError::new(format!(
                "cpu map_file: mmap of {} bytes at file offset {}: {}",
                p1 - p0,
                file_off + head as u64,
                std::io::Error::last_os_error()
            )));
        }
        if head > 0 {
            // SAFETY: inside this live window, before the mapped pages.
            let dst = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, head) };
            file.read_exact_at(dst, file_off).map_err(io)?;
        }
        if tail > 0 {
            // SAFETY: inside this live window, after the mapped pages.
            let dst = unsafe { std::slice::from_raw_parts_mut(p1 as *mut u8, tail) };
            file.read_exact_at(dst, file_off + (p1 - addr) as u64).map_err(io)?;
        }
        Ok(true)
    }

    #[cfg(not(target_os = "linux"))]
    pub fn map_file(&self, _at: usize, _file: &std::fs::File, _file_off: u64, _len: usize) -> Result<bool> {
        Ok(false)
    }

    pub fn view(alloc: Arc<Alloc>, off: usize, len: usize) -> Result<Self> {
        if off + len > alloc.len() {
            return Err(DeviceError::new(format!(
                "cpu view out of the allocation: {off}+{len} > {}",
                alloc.len()
            )));
        }
        Ok(Buf { alloc, off, len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn addr(&self) -> u64 {
        // SAFETY: `off` is inside the allocation by construction.
        unsafe { self.alloc.ptr().add(self.off) as u64 }
    }

    pub fn alloc_arc(&self) -> Arc<Alloc> {
        Arc::clone(&self.alloc)
    }

    /// The bytes of the window, for a kernel that reads them.
    ///
    /// # Safety
    ///
    /// The caller must not hold the slice across a mutation of the same window.
    pub unsafe fn as_slice(&self) -> &[u8] {
        // SAFETY: the window is inside a live allocation.
        unsafe { std::slice::from_raw_parts(self.alloc.ptr().add(self.off), self.len) }
    }

    /// # Safety
    ///
    /// As `as_slice`, and no other reference to the window may be alive.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn as_mut_slice(&self) -> &mut [u8] {
        // SAFETY: the window is inside a live allocation.
        unsafe { std::slice::from_raw_parts_mut(self.alloc.ptr().add(self.off), self.len) }
    }
}

/// Resolves a `Ptr` argument to the window it names, failing when it is not a live allocation we know.
pub fn window(addr: u64, bytes: usize, what: &str) -> Result<Buf> {
    let reg = registry().lock().unwrap();
    for (&base, weak) in reg.iter() {
        let Some(a) = weak.upgrade() else { continue };
        let end = base + a.len() as u64;
        if addr >= base && addr + bytes as u64 <= end {
            return Buf::view(a, (addr - base) as usize, bytes);
        }
    }
    Err(DeviceError::new(format!(
        "{what}: pointer 0x{addr:x} (+{bytes} B) is not inside a live CPU allocation ({} known)",
        reg.len()
    )))
}

/// The window as typed slices: the buffers are 64-byte aligned, so a kernel reads floats and u16 scales without
/// reconstructing every value from four bytes (that decoding was 5x the cost of the arithmetic it fed).
pub fn window_f32(addr: u64, len: usize, what: &str) -> Result<Buf> {
    let b = window(addr, len * 4, what)?;
    if b.addr() % 4 != 0 {
        return Err(DeviceError::new(format!(
            "{what}: pointer 0x{addr:x} is not 4-byte aligned"
        )));
    }
    Ok(b)
}

pub fn window_u16(addr: u64, len: usize, what: &str) -> Result<Buf> {
    let b = window(addr, len * 2, what)?;
    if b.addr() % 2 != 0 {
        return Err(DeviceError::new(format!(
            "{what}: pointer 0x{addr:x} is not 2-byte aligned"
        )));
    }
    Ok(b)
}

pub fn touches(addr: u64, bytes: usize) -> bool {
    window(addr, bytes, "probe").is_ok()
}

/// Arguments of one launch, checked as they are consumed: every mismatch names the kernel and the position.
pub struct Args<'a> {
    kernel: &'a str,
    args: &'a [Arg],
    grid: (u32, u32, u32),
    at: usize,
}

impl<'a> Args<'a> {
    pub fn new(kernel: &'a str, grid: (u32, u32, u32), args: &'a [Arg]) -> Self {
        Args {
            kernel,
            args,
            grid,
            at: 0,
        }
    }

    /// `blockIdx.x` on the GPU: a kernel whose row count is the grid takes it from here, so the argument list stays
    /// the one the HIP signature declares.
    pub fn rows(&self) -> usize {
        self.grid.0 as usize
    }

    /// The whole launch grid, for a kernel that takes a count from `blockIdx.y` (the expert pairs of `moe_gate_up`).
    pub fn grid(&self) -> (u32, u32, u32) {
        self.grid
    }

    fn next(&mut self, what: &str) -> Result<Arg> {
        let a = *self.args.get(self.at).ok_or_else(|| {
            DeviceError::new(format!(
                "kernel `{}`: missing argument {} ({what}), got {} in total",
                self.kernel,
                self.at,
                self.args.len()
            ))
        })?;
        self.at += 1;
        Ok(a)
    }

    pub fn done(&self) -> Result<()> {
        if self.at == self.args.len() {
            Ok(())
        } else {
            Err(DeviceError::new(format!(
                "kernel `{}`: {} arguments were passed, the CPU implementation takes {}",
                self.kernel,
                self.args.len(),
                self.at
            )))
        }
    }

    pub fn u64(&mut self, what: &str) -> Result<u64> {
        match self.next(what)? {
            Arg::U64(v) => Ok(v),
            Arg::U32(v) => Ok(v as u64),
            Arg::I32(v) => Ok(v as u32 as u64),
            Arg::Ptr(v) => Ok(v),
            other => Err(DeviceError::new(format!(
                "kernel `{}`: argument {} ({what}) should be u64, got {other:?}",
                self.kernel,
                self.at - 1
            ))),
        }
    }

    pub fn u32(&mut self, what: &str) -> Result<u32> {
        Ok(self.u64(what)? as u32)
    }

    pub fn i32(&mut self, what: &str) -> Result<i32> {
        Ok(self.u64(what)? as i32)
    }

    pub fn f32(&mut self, what: &str) -> Result<f32> {
        match self.next(what)? {
            Arg::F32(v) => Ok(v),
            other => Err(DeviceError::new(format!(
                "kernel `{}`: argument {} ({what}) should be f32, got {other:?}",
                self.kernel,
                self.at - 1
            ))),
        }
    }

    /// A read-only window of `bytes` bytes.
    pub fn input(&mut self, bytes: usize, what: &str) -> Result<Buf> {
        let p = self.u64(what)?;
        window(
            p,
            bytes,
            &format!("kernel `{}`, argument {} ({what})", self.kernel, self.at - 1),
        )
    }

    /// A writable window of `bytes` bytes (same resolution: the checks are about liveness, not direction).
    pub fn output(&mut self, bytes: usize, what: &str) -> Result<Buf> {
        let p = self.u64(what)?;
        window(
            p,
            bytes,
            &format!("kernel `{}`, argument {} ({what})", self.kernel, self.at - 1),
        )
    }
}

/// One CPU kernel: pops its typed arguments from `Args` (in the order of the HIP signature) and runs.
pub type Impl = fn(&mut Args) -> Result<()>;

/// `void bw_read(const uint4* p, uint64_t n, uint32_t* out)` — the bandwidth probe of `bench.hip`.
fn bw_read(a: &mut Args) -> Result<()> {
    let p = a.u64("p")?;
    let n = a.u64("n")?;
    let out = a.u64("out")?;
    a.done()?;
    let src = window(p, (n as usize) * 16, "kernel `bw_read`, argument 0 (p)")?;
    let dst = window(out, 4, "kernel `bw_read`, argument 2 (out)")?;
    // SAFETY: both windows are live and sized; the loop reads exactly the bytes the launch declared.
    let (src, dst) = unsafe { (src.as_slice(), dst.as_mut_slice()) };
    let mut acc: u32 = 0;
    for i in 0..n as usize {
        let v = &src[i * 16..i * 16 + 16];
        acc ^= u32::from_le_bytes([v[0], v[1], v[2], v[3]])
            ^ u32::from_le_bytes([v[4], v[5], v[6], v[7]])
            ^ u32::from_le_bytes([v[8], v[9], v[10], v[11]])
            ^ u32::from_le_bytes([v[12], v[13], v[14], v[15]]);
    }
    if acc == 0x9e37_79b9 {
        dst[..4].copy_from_slice(&acc.to_le_bytes());
    }
    Ok(())
}

/// `void bw_copy(uint4* dst, const uint4* src, uint64_t n)`.
fn bw_copy(a: &mut Args) -> Result<()> {
    let dst = a.u64("dst")?;
    let src = a.u64("src")?;
    let n = a.u64("n")?;
    a.done()?;
    let bytes = (n as usize) * 16;
    let from = window(src, bytes, "kernel `bw_copy`, argument 1 (src)")?;
    let to = window(dst, bytes, "kernel `bw_copy`, argument 0 (dst)")?;
    // SAFETY: both windows are live and the same size; a byte copy has no overlap requirement here.
    unsafe { std::ptr::copy_nonoverlapping(from.as_slice().as_ptr(), to.as_mut_slice().as_mut_ptr(), bytes) };
    Ok(())
}

/// `void gemv_mls4(float* out, const float* xr, const uint8_t* q, const __half* sc, int T, int N, int K, int accumulate)`
///
/// `out[t, n] = sum_k level(n,k) * sc[n][k/128] * xr[t, k]` over `K`, for `T` tokens (`gemm_mls4` is the same
/// arithmetic, so it shares this function), with 4-bit two's-complement codes LSB-first (two per
/// byte, `code k` at bit `4k`), one fp16 scale per 128 weights, and `xr` already Hadamard-rotated by the caller.
/// `accumulate` adds to `out` instead of overwriting it.
fn gemv_mls4(a: &mut Args) -> Result<()> {
    let out = a.u64("out")?;
    let xr = a.u64("xr")?;
    let q = a.u64("q")?;
    let sc = a.u64("sc")?;
    let t = a.i32("T")?;
    let n = a.i32("N")?;
    let k = a.i32("K")?;
    let accumulate = a.i32("accumulate")?;
    a.done()?;
    let (n, k) = (n.max(0) as usize, k.max(0) as usize);
    let groups = k / 128;
    let t = t.max(0) as usize;
    let x = window_f32(xr, t * k, "kernel `gemv_mls4`, argument 1 (xr)")?;
    let w = window(q, n * (k / 2), "kernel `gemv_mls4`, argument 2 (q)")?;
    let s = window_u16(sc, n * groups, "kernel `gemv_mls4`, argument 3 (sc)")?;
    let y = window_f32(out, t * n, "kernel `gemv_mls4`, argument 0 (out)")?;
    // SAFETY: windows are live, sized for the loop below and 4/2-byte aligned (checked); the kernel does not outlive
    // them.
    let (x, w, s) = unsafe {
        (
            std::slice::from_raw_parts(x.addr() as *const f32, t * k),
            w.as_slice(),
            std::slice::from_raw_parts(s.addr() as *const u16, n * groups),
        )
    };
    // SAFETY: the output window is live, aligned and sized `t * n` floats.
    let y = unsafe { std::slice::from_raw_parts_mut(y.addr() as *mut f32, t * n) };
    let acts: Vec<Act> = (0..t).map(|tok| Act::new(&x[tok * k..(tok + 1) * k])).collect();
    pool().install(|| {
        y.par_iter_mut().enumerate().for_each(|(i, out)| {
            let (tok, row) = (i / n, i % n);
            let acc = dot_mls4(
                &w[row * (k / 2)..row * (k / 2) + k / 2],
                &s[row * groups..(row + 1) * groups],
                &acts[tok],
                k,
                groups,
            );
            *out = if accumulate != 0 { *out + acc } else { acc };
        });
    });
    Ok(())
}

/// `void gemv_mls8(float* out, const float* xr, const int8_t* q, const float* sc, int T, int N, int K,
/// int accumulate)`
///
/// `out[t, n] = sc[n] * sum_k code(n, k) * xr[t, k]` over `K`: int8 codes with no offset, **one f32 scale per output
/// row**, and `xr` already rotated by `hadamard128` (this GEMV has no fused rotation). It is the `lm_head` GEMV of a
/// decoded token and the PLE projections of a verify, so it takes `T` activations; the caller reads `T = 1` today.
fn gemv_mls8(a: &mut Args) -> Result<()> {
    let out = a.u64("out")?;
    let xr = a.u64("xr")?;
    let q = a.u64("q")?;
    let sc = a.u64("sc")?;
    let t = a.i32("T")?.max(0) as usize;
    let n = a.i32("N")?.max(0) as usize;
    let k = a.i32("K")?.max(0) as usize;
    let accumulate = a.i32("accumulate")?;
    a.done()?;
    if t == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let xw = window_f32(xr, t * k, "kernel `gemv_mls8`, argument 1 (xr)")?;
    let qw = window(q, n * k, "kernel `gemv_mls8`, argument 2 (q)")?;
    let sw = window_f32(sc, n, "kernel `gemv_mls8`, argument 3 (sc)")?;
    let yw = window_f32(out, t * n, "kernel `gemv_mls8`, argument 0 (out)")?;
    // SAFETY: every window is live and sized for the loop below, and 4/2-byte aligned as checked by `window_f32`.
    let (xs, qs, ss) = unsafe {
        (
            std::slice::from_raw_parts(xw.addr() as *const f32, t * k),
            qw.as_slice(),
            std::slice::from_raw_parts(sw.addr() as *const f32, n),
        )
    };
    // SAFETY: the output window is live, aligned and sized `t * n` floats, and no other reference to it is alive.
    let ys = unsafe { std::slice::from_raw_parts_mut(yw.addr() as *mut f32, t * n) };
    pool().install(|| {
        ys.par_iter_mut().enumerate().for_each(|(i, o)| {
            let (row, col) = (i / n, i % n);
            let x = &xs[row * k..row * k + k];
            let code = &qs[col * k..col * k + k];
            let mut acc = 0f32;
            for j in 0..k {
                acc += f32::from(code[j] as i8) * x[j];
            }
            let v = acc * ss[col];
            *o = if accumulate != 0 { *o + v } else { v };
        });
    });
    Ok(())
}

/// The level of one MLS4 weight: nibble `half` (0 = low, even `k`) of `byte`, a two's-complement int4 in -8..=7.
/// This is `quant.rs`'s MLS4 packing, not the `RowI4` one (which stores `level + 8`): reading it as `code - 8` moves
/// every weight by 8 and leaves the GEMV uncorrelated with the model.
#[inline(always)]
fn mls4_level(byte: u8, half: usize) -> i8 {
    (((byte >> (4 * half)) << 4) as i8) >> 4
}

/// One row of the decode GEMV: `sum_k level(k) * scale(k/128) * x[k]`.
///
/// The scale is hoisted out of the inner loop (it changes once every 128 weights). On aarch64 the inner loop is
/// NEON: 16 bytes of codes are split into their low and high nibbles, the 32 activations are deinterleaved with
/// `vld2q_f32`, and the products accumulate as f32. That is what the scalar shift was preventing the compiler from
/// doing. Everywhere else the four-lane scalar loop below is the definition.
fn row_mls4(rowq: &[u8], rowsc: &[u16], x: &[f32], k: usize, groups: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the pointers stay inside the slices for the whole loop; the loads are 16-byte and 4-byte aligned
        // by the format (rows of `k/2` bytes, `x` of `k` f32) and are unaligned loads anyway.
        unsafe { row_mls4_neon(rowq, rowsc, x, k, groups) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        row_mls4_scalar(rowq, rowsc, x, k, groups)
    }
}

/// W4A8 on the CPU (#310): `MALLEUS_CPU_A8=0` keeps the f32 activations of the GPU decode, for an A/B.
fn a8() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("MALLEUS_CPU_A8").map_or(true, |v| v != "0"));
    *ON
}

/// One activation row as the MLS4 dot reads it: int8 per 128-group with one f32 scale (W4A8), each 32-wide chunk
/// stored as its 16 even then 16 odd elements so they line up with the low and high nibbles of 16 code bytes.
/// Built once per row and call, outside the parallel loop. `K` not a multiple of 128 keeps the f32 row.
pub(crate) struct Act {
    x: Vec<f32>,
    q: Vec<i8>,
    s: Vec<f32>,
}

impl Act {
    pub(crate) fn new(x: &[f32]) -> Self {
        if !a8() || x.is_empty() || !x.len().is_multiple_of(128) {
            return Act {
                x: x.to_vec(),
                q: Vec::new(),
                s: Vec::new(),
            };
        }
        let groups = x.len() / 128;
        let mut q = vec![0i8; x.len()];
        let mut s = vec![0f32; groups];
        for g in 0..groups {
            let xs = &x[g * 128..(g + 1) * 128];
            let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            s[g] = amax / 127.0;
            for c in 0..4 {
                for j in 0..16 {
                    let qv = |v: f32| (v * inv).round().clamp(-127.0, 127.0) as i8;
                    q[g * 128 + c * 32 + j] = qv(xs[c * 32 + 2 * j]);
                    q[g * 128 + c * 32 + 16 + j] = qv(xs[c * 32 + 2 * j + 1]);
                }
            }
        }
        Act { x: Vec::new(), q, s }
    }
}

/// `sum_k level(k) * scale(k/128) * x[k]` over one MLS4 row, in W4A8 when the row was quantized.
pub(crate) fn dot_mls4(rowq: &[u8], rowsc: &[u16], act: &Act, k: usize, groups: usize) -> f32 {
    if act.q.is_empty() {
        return row_mls4(rowq, rowsc, &act.x, k, groups);
    }
    #[cfg(target_arch = "aarch64")]
    if *DOTPROD {
        // SAFETY: the CPU has the dot-product extension (checked at run time); the row holds `groups` full groups
        // of 64 code bytes and the activation `groups * 128` codes.
        return unsafe { row_mls4_q8_sdot(rowq, rowsc, &act.q, &act.s, groups) };
    }
    #[cfg(target_arch = "x86_64")]
    if *AVX2 {
        // SAFETY: the CPU has AVX2 (checked at run time); same sizes as above.
        return unsafe { row_mls4_q8_avx2(rowq, rowsc, &act.q, &act.s, groups) };
    }
    row_mls4_q8_scalar(rowq, rowsc, &act.q, &act.s, groups)
}

/// [`dot_mls4`] of one row against several activation rows: `out[j] = dot_mls4(row, acts[j])`, bit for bit. On AVX2
/// the nibbles are widened once per four tokens instead of once per token, which is what a prompt reuses (#310).
pub(crate) fn dot_mls4_n(rowq: &[u8], rowsc: &[u16], acts: &[&Act], k: usize, groups: usize, out: &mut [f32]) {
    // AVX2 and `sdot` have a four-token kernel; elsewhere every token takes the single dot.
    #[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(unused_mut))]
    let mut j = 0;
    #[cfg(target_arch = "aarch64")]
    if *DOTPROD {
        while j + 4 <= acts.len() {
            let a = [acts[j], acts[j + 1], acts[j + 2], acts[j + 3]];
            if a.iter().any(|x| x.q.is_empty()) {
                break;
            }
            // SAFETY: the CPU has the dot-product extension; same sizes as the AVX2 call below.
            let v = unsafe { rows4_mls4_q8_sdot(rowq, rowsc, a.map(|x| (&x.q[..], &x.s[..])), groups) };
            out[j..j + 4].copy_from_slice(&v);
            j += 4;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if *AVX2 {
        while j + 4 <= acts.len() {
            let a = [acts[j], acts[j + 1], acts[j + 2], acts[j + 3]];
            if a.iter().any(|x| x.q.is_empty()) {
                break;
            }
            // SAFETY: the CPU has AVX2; the row holds `groups` groups of 64 code bytes, every activation
            // `groups * 128` codes and `groups` scales.
            let v = unsafe { rows4_mls4_q8_avx2(rowq, rowsc, a.map(|x| (&x.q[..], &x.s[..])), groups) };
            out[j..j + 4].copy_from_slice(&v);
            j += 4;
        }
    }
    for (o, a) in out[j..acts.len()].iter_mut().zip(&acts[j..]) {
        *o = dot_mls4(rowq, rowsc, a, k, groups);
    }
}

/// [`row_mls4_q8_avx2`] for four activation rows at once: the same integer sums and the same per-group f32
/// multiply-add, so each lane is that kernel's result.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rows4_mls4_q8_avx2(rowq: &[u8], rowsc: &[u16], xs: [(&[i8], &[f32]); 4], groups: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut total = [0f32; 4];
    let low = _mm_set1_epi8(0x0f);
    let bias = _mm_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    for (g, &sw) in rowsc.iter().enumerate().take(groups) {
        // SAFETY: group `g` holds 64 code bytes and 128 activations in each row (checked by the caller's sizes).
        unsafe {
            let qp = rowq.as_ptr().add(g * 64);
            let mut acc = [_mm256_setzero_si256(); 4];
            for c in 0..4 {
                let b = _mm_loadu_si128(qp.add(c * 16).cast());
                let lo = _mm_sub_epi8(_mm_xor_si128(_mm_and_si128(b, low), bias), bias);
                let hi = _mm_sub_epi8(_mm_xor_si128(_mm_and_si128(_mm_srli_epi16::<4>(b), low), bias), bias);
                let w = _mm256_set_m128i(hi, lo);
                let aw = _mm256_sign_epi8(w, w);
                for (acc, (q, _)) in acc.iter_mut().zip(&xs) {
                    let x = _mm256_loadu_si256(q.as_ptr().add(g * 128 + c * 32).cast());
                    let pairs = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x, w));
                    *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(pairs, ones));
                }
            }
            let sw = f16_bits(sw);
            for ((t, acc), (_, s)) in total.iter_mut().zip(acc).zip(&xs) {
                let h = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
                let h = _mm_add_epi32(h, _mm_shuffle_epi32::<0b01_00_11_10>(h));
                let h = _mm_add_epi32(h, _mm_shuffle_epi32::<0b10_11_00_01>(h));
                *t += _mm_cvtsi128_si32(h) as f32 * (s[g] * sw);
            }
        }
    }
    total
}

#[cfg(target_arch = "x86_64")]
/// `MALLEUS_CPU_AVX2=0` keeps the scalar definition, for an A/B.
static AVX2: LazyLock<bool> = LazyLock::new(|| {
    std::arch::is_x86_feature_detected!("avx2") && std::env::var("MALLEUS_CPU_AVX2").map_or(true, |v| v != "0")
});

/// [`row_mls4_q8_scalar`] on AVX2 (#320): `maddubs` multiplies unsigned by signed bytes, so it gets |w| and
/// sign(w)·x. |w| <= 8 and |x| <= 127 keep each pair sum inside i16, so the int32 sums are exact: same bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn row_mls4_q8_avx2(rowq: &[u8], rowsc: &[u16], q: &[i8], s: &[f32], groups: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut total = 0f32;
    let low = _mm_set1_epi8(0x0f);
    let bias = _mm_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    for (g, (&sx, &sw)) in s.iter().zip(rowsc).enumerate().take(groups) {
        // SAFETY: group `g` holds 64 code bytes and 128 activations (checked by the caller's sizes).
        unsafe {
            let qp = rowq.as_ptr().add(g * 64);
            let xp = q.as_ptr().add(g * 128);
            let mut acc = _mm256_setzero_si256();
            for c in 0..4 {
                let b = _mm_loadu_si128(qp.add(c * 16).cast());
                // Two's-complement nibbles: `(n ^ 8) - 8`. Low nibbles meet the 16 even activations, high the odd.
                let lo = _mm_sub_epi8(_mm_xor_si128(_mm_and_si128(b, low), bias), bias);
                let hi = _mm_sub_epi8(_mm_xor_si128(_mm_and_si128(_mm_srli_epi16::<4>(b), low), bias), bias);
                let w = _mm256_set_m128i(hi, lo);
                let x = _mm256_loadu_si256(xp.add(c * 32).cast());
                let pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones));
            }
            let h = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
            let h = _mm_add_epi32(h, _mm_shuffle_epi32::<0b01_00_11_10>(h));
            let h = _mm_add_epi32(h, _mm_shuffle_epi32::<0b10_11_00_01>(h));
            total += _mm_cvtsi128_si32(h) as f32 * (sx * f16_bits(sw));
        }
    }
    total
}

#[cfg(target_arch = "aarch64")]
static DOTPROD: LazyLock<bool> = LazyLock::new(|| std::arch::is_aarch64_feature_detected!("dotprod"));

/// The integer definition of the W4A8 dot: exact int32 sums per group, then one f32 multiply-add per group in
/// group order, so the `sdot` form gives the same bits.
fn row_mls4_q8_scalar(rowq: &[u8], rowsc: &[u16], q: &[i8], s: &[f32], groups: usize) -> f32 {
    let mut total = 0f32;
    for g in 0..groups {
        let mut isum = 0i32;
        for c in 0..4 {
            for j in 0..16 {
                let b = rowq[g * 64 + c * 16 + j];
                let lo = i32::from(mls4_level(b, 0));
                let hi = i32::from(mls4_level(b, 1));
                isum += lo * i32::from(q[g * 128 + c * 32 + j]) + hi * i32::from(q[g * 128 + c * 32 + 16 + j]);
            }
        }
        total += isum as f32 * (s[g] * f16_bits(rowsc[g]));
    }
    total
}

/// [`row_mls4_q8_scalar`] on `sdot`: per 16 code bytes, the low nibbles against the 16 even activations and the
/// high nibbles against the 16 odd ones, two instructions for 32 weights.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn row_mls4_q8_sdot(rowq: &[u8], rowsc: &[u16], q: &[i8], s: &[f32], groups: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut total = 0f32;
    for (g, (&sx, &sw)) in s.iter().zip(rowsc).enumerate().take(groups) {
        // SAFETY: group `g` holds 64 code bytes and 128 activations (checked by the caller's sizes).
        unsafe {
            let qp = rowq.as_ptr().add(g * 64);
            let xp = q.as_ptr().add(g * 128);
            let mut acc = vdupq_n_s32(0);
            for c in 0..4 {
                let b = vld1q_u8(qp.add(c * 16));
                // Two's-complement nibbles: shift the low one to the top and back arithmetically.
                let lo = vshrq_n_s8::<4>(vreinterpretq_s8_u8(vshlq_n_u8::<4>(b)));
                let hi = vshrq_n_s8::<4>(vreinterpretq_s8_u8(b));
                acc = vdotq_s32(acc, lo, vld1q_s8(xp.add(c * 32)));
                acc = vdotq_s32(acc, hi, vld1q_s8(xp.add(c * 32 + 16)));
            }
            total += vaddvq_s32(acc) as f32 * (sx * f16_bits(sw));
        }
    }
    total
}

/// [`row_mls4_q8_sdot`] for four activation rows at once: the nibbles are split once for the four, each lane keeps
/// that kernel's integer sums and per-group multiply-add, so the same bits.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn rows4_mls4_q8_sdot(rowq: &[u8], rowsc: &[u16], xs: [(&[i8], &[f32]); 4], groups: usize) -> [f32; 4] {
    use std::arch::aarch64::*;
    let mut total = [0f32; 4];
    for (g, &sw) in rowsc.iter().enumerate().take(groups) {
        // SAFETY: group `g` holds 64 code bytes and 128 activations in each row (checked by the caller's sizes).
        unsafe {
            let qp = rowq.as_ptr().add(g * 64);
            let mut acc = [vdupq_n_s32(0); 4];
            for c in 0..4 {
                let b = vld1q_u8(qp.add(c * 16));
                let lo = vshrq_n_s8::<4>(vreinterpretq_s8_u8(vshlq_n_u8::<4>(b)));
                let hi = vshrq_n_s8::<4>(vreinterpretq_s8_u8(b));
                for (acc, (q, _)) in acc.iter_mut().zip(&xs) {
                    let xp = q.as_ptr().add(g * 128 + c * 32);
                    *acc = vdotq_s32(*acc, lo, vld1q_s8(xp));
                    *acc = vdotq_s32(*acc, hi, vld1q_s8(xp.add(16)));
                }
            }
            let sw = f16_bits(sw);
            for ((t, acc), (_, s)) in total.iter_mut().zip(acc).zip(&xs) {
                *t += vaddvq_s32(acc) as f32 * (s[g] * sw);
            }
        }
    }
    total
}

/// The scalar four-lane form: the definition the NEON path has to reproduce.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn row_mls4_scalar(rowq: &[u8], rowsc: &[u16], x: &[f32], k: usize, groups: usize) -> f32 {
    let mut total = 0f32;
    for (g, &sc) in rowsc.iter().enumerate().take(groups) {
        let scale = f16_bits(sc);
        let base = g * 128;
        let mut acc = [0f32; 4];
        let mut i = 0;
        while i + 4 <= 128 {
            for (lane, slot) in acc.iter_mut().enumerate() {
                let kk = base + i + lane;
                *slot += f32::from(mls4_level(rowq[kk / 2], kk % 2)) * x[kk];
            }
            i += 4;
        }
        total += (acc[0] + acc[1] + acc[2] + acc[3]) * scale;
    }
    // A row whose length is not a multiple of 128 (never in this format) still has to add its tail.
    let done = groups * 128;
    if done < k {
        let mut tail = 0f32;
        for kk in done..k {
            tail += f32::from(mls4_level(rowq[kk / 2], kk % 2)) * x[kk];
        }
        total += tail * f16_bits(rowsc[groups]);
    }
    total
}

/// The NEON form of [`row_mls4_scalar`]. 128 codes (64 bytes) and 128 activations per scale group.
#[cfg(target_arch = "aarch64")]
unsafe fn row_mls4_neon(rowq: &[u8], rowsc: &[u16], x: &[f32], k: usize, groups: usize) -> f32 {
    // Edition 2024: an `unsafe fn` body is a safe context, and every intrinsic is `unsafe`.
    unsafe {
        use std::arch::aarch64::*;
        let mut total = 0f32;
        for (g, &sc) in rowsc.iter().enumerate().take(groups) {
            let scale = f16_bits(sc);
            let q = rowq.as_ptr().add(g * 64);
            let xp = x.as_ptr().add(g * 128);
            let mut acc = vdupq_n_f32(0.0);
            for chunk in 0..4 {
                // SAFETY: this group holds 128 codes and 128 activations; `chunk` stays inside both.
                // Two's-complement nibbles: flipping the sign bit makes `nibble - 8` the level, so the unsigned
                // widening below stays as it is.
                let bytes = veorq_u8(vld1q_u8(q.add(chunk * 16)), vdupq_n_u8(0x88));
                let lo = vandq_u8(bytes, vdupq_n_u8(0x0f));
                let hi = vshrq_n_u8(bytes, 4);
                macro_rules! step {
                    ($c:literal) => {{
                        // Four low-nibble codes and four high-nibble codes per 8 activations.
                        let clo = vextq_u8(lo, lo, 4 * $c);
                        let chi = vextq_u8(hi, hi, 4 * $c);
                        let u8x4_to_f32 = |v: uint8x8_t| -> float32x4_t {
                            let f = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(v))));
                            vsubq_f32(f, vdupq_n_f32(8.0))
                        };
                        let cf_lo = u8x4_to_f32(vget_low_u8(clo));
                        let cf_hi = u8x4_to_f32(vget_low_u8(chi));
                        let pair = vld2q_f32(xp.add(chunk * 32 + $c * 8));
                        acc = vfmaq_f32(acc, cf_lo, pair.0);
                        acc = vfmaq_f32(acc, cf_hi, pair.1);
                    }};
                }
                step!(0);
                step!(1);
                step!(2);
                step!(3);
            }
            total += vaddvq_f32(acc) * scale;
        }
        let done = groups * 128;
        if done < k {
            let mut tail = 0f32;
            for kk in done..k {
                tail += f32::from(mls4_level(rowq[kk / 2], kk % 2)) * x[kk];
            }
            total += tail * f16_bits(rowsc[groups]);
        }
        total
    }
}

/// fp16 -> fp32 without a crate: the scales are the only half values in the format.
fn f16_bits(b: u16) -> f32 {
    let sign = u32::from(b & 0x8000) << 16;
    let exp = i32::from((b >> 10) & 0x1f);
    let man = u32::from(b & 0x03ff);
    let f = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let e = 127 - 15 + 1;
            sign | (((man as f32 / 1024.0) * 2f32.powi(-(e - 127))) as u32 & 0x7f80_0000) | ((man << 13) & 0x007f_ffff)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (man << 13)
    };
    f32::from_bits(f)
}

// ---- small helpers shared by the kernels below ----

fn le_f32(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]])
}

fn le_u16(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i * 2], b[i * 2 + 1]])
}

fn le_i32(b: &[u8], i: usize) -> i32 {
    i32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]])
}

fn put_f32(b: &mut [u8], i: usize, v: f32) {
    b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_i32(b: &mut [u8], i: usize, v: i32) {
    b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

/// bf16 is the top half of an f32, exactly.
fn bf16_val(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// RNE to fp16 and back: the decode GEMV stages its rotated activations as `__half` before the packed dot.
fn f16_round(v: f32) -> f32 {
    half::f16::from_f32(v).to_f32()
}

/// Randomized Hadamard of 128-wide blocks, `out = H (signs * x) / sqrt(128)`: the rotation the fused-rotation GEMV
/// applies to its input before staging it as fp16 (`hadamard128` and `gemv4_hl` in `quant.hip`).
fn hadamard(x: &[u8], signs: &[u8], k: usize) -> Result<Vec<f32>> {
    const S: f32 = 0.088_388_346;
    let mut out = vec![0f32; k];
    let mut cur = [0f32; 128];
    let mut next = [0f32; 128];
    for base in (0..k).step_by(128) {
        for i in 0..128 {
            cur[i] = le_f32(x, base + i) * f32::from(signs[i] as i8);
        }
        let mut h = 1;
        while h < 128 {
            for i in 0..128 {
                let j = i ^ h;
                next[i] = if i & h != 0 { cur[j] - cur[i] } else { cur[i] + cur[j] };
            }
            std::mem::swap(&mut cur, &mut next);
            h <<= 1;
        }
        for i in 0..128 {
            out[base + i] = cur[i] * S;
        }
    }
    Ok(out)
}

/// The rotated input of a fused-rotation GEMV, rounded to fp16 as the staging buffer does. `signs == 0` means the
/// caller already rotated it, which is how the Hy4 path calls `gemv_mls4_r1`.
fn rotated_x(a: &Args, xr: u64, signs: u64, k: usize) -> Result<Vec<f32>> {
    if !k.is_multiple_of(128) {
        return Err(DeviceError::new(format!(
            "kernel `{}`: K={k} is not a multiple of 128",
            a.kernel
        )));
    }
    let x = window_f32(xr, k, "kernel, argument xr")?;
    // SAFETY: the window is live and sized `k`.
    let xs = unsafe { x.as_slice() };
    if signs == 0 {
        return Ok((0..k).map(|i| f16_round(le_f32(xs, i))).collect());
    }
    let s = window(signs, 128, "kernel, argument signs")?;
    // SAFETY: both windows are live and sized for `hadamard`; the signs are 128 bytes.
    let ss = unsafe { s.as_slice() };
    Ok(hadamard(xs, ss, k)?.into_iter().map(f16_round).collect())
}

/// `void hadamard128(float* out, const float* x, const int8_t* signs, int K)`: the randomized Hadamard on
/// 128-wide blocks, `out = H (signs * x) / sqrt(128)`, one block of the flattened `T x K` input per launch block.
///
/// This is the rotation of every GEMV that does not fold it into its own staging: the MLS4 decode GEMVs rotate
/// internally, the MLS8 one cannot, and `lm_head` is always MLS8 (`convert::classify`), so this kernel sits on the
/// path of every decoded token's last GEMV.
fn hadamard128(a: &mut Args) -> Result<()> {
    let out = a.u64("out")?;
    let x = a.u64("x")?;
    let signs = a.u64("signs")?;
    let k = a.i32("K")?;
    let blocks = a.rows();
    a.done()?;
    let k = k.max(0) as usize;
    if !k.is_multiple_of(128) {
        return Err(DeviceError::new(format!(
            "kernel `hadamard128`: K={k} is not a multiple of 128, and the rotation is defined on 128-wide blocks"
        )));
    }
    // The GPU indexes the signs by `(base % K + i) % 128`, where `base` is a multiple of 128: the launch covers
    // `T * K` values with `K` a multiple of 128, so the sign index is `i` on every block of every row.
    let len = blocks * 128;
    let xv = window(x, len * 4, "kernel `hadamard128`, argument 1 (x)")?;
    let sv = window(signs, 128, "kernel `hadamard128`, argument 2 (signs)")?;
    let ov = window(out, len * 4, "kernel `hadamard128`, argument 0 (out)")?;
    // SAFETY: every window is live and sized for the call below; `hadamard` reads them as bytes.
    let (xs, ss) = unsafe { (xv.as_slice(), sv.as_slice()) };
    // SAFETY: the output window is live and sized `len` floats; nothing else refers to it here (an in-place call
    // reads each block before it writes it, inside one worker).
    let ov = unsafe { ov.as_mut_slice() };
    // Blocks are independent: a prompt's rows go to the pool in runs of 32 blocks.
    const RUN: usize = 32 * 128 * 4;
    pool().install(|| {
        ov.par_chunks_mut(RUN).enumerate().try_for_each(|(c, o)| {
            let rot = hadamard(&xs[c * RUN..c * RUN + o.len()], ss, o.len() / 4)?;
            for (i, v) in rot.iter().enumerate() {
                put_f32(o, i, *v);
            }
            Ok(())
        })
    })
}

/// `void embed_bf16(float* out, const bf16_t* table, const int* ids, int H)`: one row per block.
fn embed_bf16(a: &mut Args) -> Result<()> {
    let out = a.u64("out")?;
    let table = a.u64("table")?;
    let ids = a.u64("ids")?;
    let h = a.i32("H")?.max(0) as usize;
    let rows = a.rows();
    a.done()?;
    let idv = window(ids, rows * 4, "kernel `embed_bf16`, argument 2 (ids)")?;
    // SAFETY: the window is live and sized `rows` i32.
    let idv = unsafe { idv.as_slice() };
    let max_id = (0..rows).map(|r| le_i32(idv, r)).max().unwrap_or(0).max(0) as usize;
    let tv = window(table, (max_id + 1) * h * 2, "kernel `embed_bf16`, argument 1 (table)")?;
    let ov = window(out, rows * h * 4, "kernel `embed_bf16`, argument 0 (out)")?;
    // SAFETY: both windows are live and sized for the loop below.
    let (tv, ov) = unsafe { (tv.as_slice(), ov.as_mut_slice()) };
    for r in 0..rows {
        let id = le_i32(idv, r).max(0) as usize;
        for i in 0..h {
            put_f32(ov, r * h + i, bf16_val(le_u16(tv, id * h + i)));
        }
    }
    Ok(())
}

/// `void rmsnorm(float* out, const float* x, const bf16_t* w, int n, float eps, int add_one)`: one row per block.
fn rmsnorm(a: &mut Args) -> Result<()> {
    let out = a.u64("out")?;
    let x = a.u64("x")?;
    let w = a.u64("w")?;
    let n = a.i32("n")?.max(0) as usize;
    let eps = a.f32("eps")?;
    let add_one = a.i32("add_one")?;
    let rows = a.rows();
    a.done()?;
    let xv = window(x, rows * n * 4, "kernel `rmsnorm`, argument 1 (x)")?;
    let wv = window(w, n * 2, "kernel `rmsnorm`, argument 2 (w)")?;
    let ov = window(out, rows * n * 4, "kernel `rmsnorm`, argument 0 (out)")?;
    // SAFETY: every window is live and sized for the loops below.
    let (xv, wv, ov) = unsafe { (xv.as_slice(), wv.as_slice(), ov.as_mut_slice()) };
    for r in 0..rows {
        let mut ss = 0f64;
        for d in 0..n {
            let v = le_f32(xv, r * n + d);
            ss += f64::from(v) * f64::from(v);
        }
        let inv = (1.0 / (ss / n.max(1) as f64 + f64::from(eps)).sqrt()) as f32;
        for d in 0..n {
            let one = if add_one != 0 { 1.0 } else { 0.0 };
            let y = le_f32(xv, r * n + d) * inv * (bf16_val(le_u16(wv, d)) + one);
            put_f32(ov, r * n + d, y);
        }
    }
    Ok(())
}

/// `void mtp_cat(float* out, const float* e, const float* h, const bf16_t* we, const bf16_t* wh, int n, float eps)`
///
/// The MTP head's input, one row per block: `out[r] = [RMSNorm(e[r]) * (1 + we), RMSNorm(h[r]) * (1 + wh)]`, each
/// norm over `n` values, with the two bf16 weight vectors holding `w - 1`.
fn mtp_cat(a: &mut Args) -> Result<()> {
    let out = a.u64("out")?;
    let e = a.u64("e")?;
    let h = a.u64("h")?;
    let we = a.u64("we")?;
    let wh = a.u64("wh")?;
    let n = a.i32("n")?.max(0) as usize;
    let eps = a.f32("eps")?;
    let rows = a.rows();
    a.done()?;
    if rows == 0 || n == 0 {
        return Ok(());
    }
    let ew = window(e, rows * n * 4, "kernel `mtp_cat`, argument 1 (e)")?;
    let hw = window(h, rows * n * 4, "kernel `mtp_cat`, argument 2 (h)")?;
    let wew = window(we, n * 2, "kernel `mtp_cat`, argument 3 (we)")?;
    let whw = window(wh, n * 2, "kernel `mtp_cat`, argument 4 (wh)")?;
    let ov = window(out, rows * 2 * n * 4, "kernel `mtp_cat`, argument 0 (out)")?;
    // SAFETY: every window is live and sized for the loops below; the buffers are 64-byte aligned.
    let (es, hs, wes, whs) = unsafe {
        (
            std::slice::from_raw_parts(ew.addr() as *const f32, rows * n),
            std::slice::from_raw_parts(hw.addr() as *const f32, rows * n),
            wew.as_slice(),
            whw.as_slice(),
        )
    };
    // SAFETY: the output window is live, aligned and sized `rows * 2 * n` floats; no other reference is alive.
    let os = unsafe { std::slice::from_raw_parts_mut(ov.addr() as *mut f32, rows * 2 * n) };
    // One half of the row: the RMSNorm the `rmsnorm` kernel computes, then scaled by `1 + w` (bf16, stored as w - 1).
    let half = |src: &[f32], w: &[u8], dst: &mut [f32]| {
        let mut ss = 0f64;
        for v in src {
            ss += f64::from(*v) * f64::from(*v);
        }
        let inv = (1.0 / (ss / n as f64 + f64::from(eps)).sqrt()) as f32;
        for i in 0..n {
            dst[i] = src[i] * inv * (bf16_val(le_u16(w, i)) + 1.0);
        }
    };
    for r in 0..rows {
        let (head, tail) = os[r * 2 * n..(r + 1) * 2 * n].split_at_mut(n);
        half(&es[r * n..(r + 1) * n], wes, head);
        half(&hs[r * n..(r + 1) * n], whs, tail);
    }
    Ok(())
}

/// `void gemv_mls4_l1(float* out, const float* xr, const uint8_t* q, const __half* sc, int T, int N, int K,
/// int acc, const int8_t* rs)`: the decode GEMV that rotates its input while staging it.
fn gemv_mls4_l1(a: &mut Args) -> Result<()> {
    let out = a.u64("out")?;
    let xr = a.u64("xr")?;
    let q = a.u64("q")?;
    let sc = a.u64("sc")?;
    let t = a.i32("T")?;
    let n = a.i32("N")?.max(0) as usize;
    let k = a.i32("K")?.max(0) as usize;
    let acc = a.i32("acc")?;
    let signs = a.u64("rs")?;
    a.done()?;
    if t != 1 {
        return Err(DeviceError::new(format!(
            "kernel `gemv_mls4_l1`: T={t}, the CPU implementation carries the one-token decode path only"
        )));
    }
    let x = rotated_x(a, xr, signs, k)?;
    let w = window(q, n * (k / 2), "kernel `gemv_mls4_l1`, argument 2 (q)")?;
    let s = window_u16(sc, n * (k / 128), "kernel `gemv_mls4_l1`, argument 3 (sc)")?;
    let y = window_f32(out, n, "kernel `gemv_mls4_l1`, argument 0 (out)")?;
    // SAFETY: every window is live and sized for the loop below.
    let (w, s, y) = unsafe {
        (
            w.as_slice(),
            std::slice::from_raw_parts(s.addr() as *const u16, n * (k / 128)),
            std::slice::from_raw_parts_mut(y.addr() as *mut f32, n),
        )
    };
    let x = Act::new(&x);
    pool().install(|| {
        y.par_iter_mut().enumerate().for_each(|(row, out)| {
            let v = dot_mls4(
                &w[row * (k / 2)..(row + 1) * (k / 2)],
                &s[row * (k / 128)..(row + 1) * (k / 128)],
                &x,
                k,
                k / 128,
            );
            *out = if acc != 0 { *out + v } else { v };
        });
    });
    Ok(())
}

/// `void gemv_mls4_r1(...)`: the same rotation and arithmetic, one output row per warp (a layout choice on the GPU).
fn gemv_mls4_r1(a: &mut Args) -> Result<()> {
    gemv_mls4_l1(a)
}

/// `void gemv_mls4_m1(float* out, float* o1, float* o2, float* o3, int b1, int b2, int b3, const float* xr,
/// const uint8_t* q, const __half* sc, int T, int N, int K, const int8_t* rs)`: merged projections, one rotation.
fn gemv_mls4_m1(a: &mut Args) -> Result<()> {
    let out = a.u64("out")?;
    let o1 = a.u64("o1")?;
    let o2 = a.u64("o2")?;
    let o3 = a.u64("o3")?;
    let b1 = a.i32("b1")?.max(0) as usize;
    let b2 = a.i32("b2")?.max(0) as usize;
    let b3 = a.i32("b3")?.max(0) as usize;
    let xr = a.u64("xr")?;
    let q = a.u64("q")?;
    let sc = a.u64("sc")?;
    let t = a.i32("T")?;
    let n = a.i32("N")?.max(0) as usize;
    let k = a.i32("K")?.max(0) as usize;
    let signs = a.u64("rs")?;
    a.done()?;
    if t != 1 {
        return Err(DeviceError::new(format!(
            "kernel `gemv_mls4_m1`: T={t}, the CPU implementation carries the one-token decode path only"
        )));
    }
    let x = rotated_x(a, xr, signs, k)?;
    let w = window(q, n * (k / 2), "kernel `gemv_mls4_m1`, argument 8 (q)")?;
    let s = window_u16(sc, n * (k / 128), "kernel `gemv_mls4_m1`, argument 9 (sc)")?;
    // The segments are cumulative rows: [0,b1) to out, [b1,b2) to o1, [b2,b3) to o2, [b3,n) to o3.
    let seg = |p: u64, len: usize, what: &str| -> Result<Option<Buf>> {
        if p == 0 || len == 0 {
            Ok(None)
        } else {
            Ok(Some(window_f32(p, len, what)?))
        }
    };
    let y0 = window_f32(
        out,
        if o1 == 0 { n } else { b1 },
        "kernel `gemv_mls4_m1`, argument 0 (out)",
    )?;
    let y1 = seg(o1, b2.saturating_sub(b1), "kernel `gemv_mls4_m1`, argument 1 (o1)")?;
    let y2 = seg(o2, b3.saturating_sub(b2), "kernel `gemv_mls4_m1`, argument 2 (o2)")?;
    let y3 = seg(o3, n.saturating_sub(b3), "kernel `gemv_mls4_m1`, argument 3 (o3)")?;
    // SAFETY: every window is live and sized for the loop below.
    let (w, s) = unsafe {
        (
            w.as_slice(),
            std::slice::from_raw_parts(s.addr() as *const u16, n * (k / 128)),
        )
    };
    // SAFETY: the segment windows are live and disjoint by construction.
    let mut ys: [Option<&mut [f32]>; 4] = [
        Some(unsafe { std::slice::from_raw_parts_mut(y0.addr() as *mut f32, y0.len() / 4) }),
        y1.as_ref()
            .map(|b| unsafe { std::slice::from_raw_parts_mut(b.addr() as *mut f32, b.len() / 4) }),
        y2.as_ref()
            .map(|b| unsafe { std::slice::from_raw_parts_mut(b.addr() as *mut f32, b.len() / 4) }),
        y3.as_ref()
            .map(|b| unsafe { std::slice::from_raw_parts_mut(b.addr() as *mut f32, b.len() / 4) }),
    ];
    let x = Act::new(&x);
    let vals: Vec<f32> = pool().install(|| {
        (0..n)
            .into_par_iter()
            .map(|row| {
                dot_mls4(
                    &w[row * (k / 2)..(row + 1) * (k / 2)],
                    &s[row * (k / 128)..(row + 1) * (k / 128)],
                    &x,
                    k,
                    k / 128,
                )
            })
            .collect()
    });
    for (row, &v) in vals.iter().enumerate() {
        let (seg, at) = if o1 == 0 || row < b1 {
            (0, row)
        } else if row < b2 {
            (1, row - b1)
        } else if row < b3 {
            (2, row - b2)
        } else {
            (3, row - b3)
        };
        if let Some(dst) = ys[seg].as_mut()
            && at < dst.len()
        {
            dst[at] = v;
        }
    }
    Ok(())
}

/// `void gemm_bf16(float* out, const float* x, const bf16_t* W, int T, int N, int K, int accumulate)`.
fn gemm_bf16(a: &mut Args) -> Result<()> {
    let out = a.u64("out")?;
    let x = a.u64("x")?;
    let w = a.u64("W")?;
    let t = a.i32("T")?.max(0) as usize;
    let n = a.i32("N")?.max(0) as usize;
    let k = a.i32("K")?.max(0) as usize;
    let acc = a.i32("accumulate")?;
    a.done()?;
    let xv = window(x, t * k * 4, "kernel `gemm_bf16`, argument 1 (x)")?;
    let wv = window(w, n * k * 2, "kernel `gemm_bf16`, argument 2 (W)")?;
    let ov = window(out, t * n * 4, "kernel `gemm_bf16`, argument 0 (out)")?;
    // SAFETY: every window is live and sized for the loops below.
    let (xv, wv, ov) = unsafe { (xv.as_slice(), wv.as_slice(), ov.as_mut_slice()) };
    // The input rows as f32 once, the weights widened from bf16 per row; eight partial sums so the loop
    // vectorizes (the order of the sum is not the serial one, a float rounding difference).
    let xs: Vec<f32> = (0..t * k).map(|i| le_f32(xv, i)).collect();
    // A row is widened once for all the tokens of a prompt; per (token, row) the sum is the same eight lanes in the
    // same order, so the result does not depend on T.
    let dot = |x: &[f32], w: &[f32]| {
        let mut acc = [0f32; 8];
        let full = k / 8 * 8;
        for c in (0..full).step_by(8) {
            for l in 0..8 {
                acc[l] += x[c + l] * w[c + l];
            }
        }
        let mut s: f32 = acc.iter().sum();
        for kk in full..k {
            s += x[kk] * w[kk];
        }
        s
    };
    // rows[nn * t + tt]; one widened row a worker, reused.
    let mut rows = vec![0f32; n * t];
    if t > 0 {
        pool().install(|| {
            rows.par_chunks_mut(t)
                .enumerate()
                .with_min_len(8usize.div_ceil(t))
                .for_each_init(Vec::new, |wf: &mut Vec<f32>, (nn, out)| {
                    let w = &wv[nn * k * 2..(nn + 1) * k * 2];
                    wf.clear();
                    wf.extend((0..k).map(|i| bf16_val(u16::from_le_bytes([w[i * 2], w[i * 2 + 1]]))));
                    for (tt, o) in out.iter_mut().enumerate() {
                        *o = dot(&xs[tt * k..(tt + 1) * k], wf);
                    }
                })
        });
    }
    let vals = (0..t * n).map(|idx| rows[(idx % n) * t + idx / n]);
    for (idx, v) in vals.enumerate() {
        let slot = &mut ov[idx * 4..idx * 4 + 4];
        let v = if acc != 0 {
            f32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]) + v
        } else {
            v
        };
        slot.copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

/// `void silu_mul(float* out, const float* gate, const float* up, int n)`.
fn silu_mul(a: &mut Args) -> Result<()> {
    let out = a.u64("out")?;
    let gate = a.u64("gate")?;
    let up = a.u64("up")?;
    let n = a.i32("n")?.max(0) as usize;
    a.done()?;
    let g = window_f32(gate, n, "kernel `silu_mul`, argument 1 (gate)")?;
    let u = window_f32(up, n, "kernel `silu_mul`, argument 2 (up)")?;
    let o = window_f32(out, n, "kernel `silu_mul`, argument 0 (out)")?;
    // SAFETY: the two input windows are live and sized `n`.
    let (g, u) = unsafe { (g.as_slice(), u.as_slice()) };
    // The kernel is in-place on `gate`, and an output slice aliasing an input one is not a thing in Rust: build
    // the result first, then write it.
    let y: Vec<f32> = (0..n)
        .map(|i| {
            let gv = le_f32(g, i);
            gv / (1.0 + (-gv).exp()) * le_f32(u, i)
        })
        .collect();
    // SAFETY: the output window is live and sized `n` floats.
    let o = unsafe { std::slice::from_raw_parts_mut(o.addr() as *mut f32, n) };
    o.copy_from_slice(&y);
    Ok(())
}

/// `void attn_gate(float* attn, const float* qproj, int T, int nh)`.
fn attn_gate(a: &mut Args) -> Result<()> {
    let attn = a.u64("attn")?;
    let qproj = a.u64("qproj")?;
    let t = a.i32("T")?.max(0) as usize;
    let nh = a.i32("nh")?.max(0) as usize;
    a.done()?;
    let n = t * nh * 256;
    let av = window_f32(attn, n, "kernel `attn_gate`, argument 0 (attn)")?;
    let qv = window_f32(qproj, t * nh * 512, "kernel `attn_gate`, argument 1 (qproj)")?;
    // SAFETY: the windows are live and sized for the loop below.
    let av = unsafe { std::slice::from_raw_parts_mut(av.addr() as *mut f32, n) };
    let qv = unsafe { std::slice::from_raw_parts(qv.addr() as *const f32, t * nh * 512) };
    for (i, slot) in av.iter_mut().enumerate() {
        let h = (i / 256) % nh;
        let d = i % 256;
        let tt = i / (nh * 256);
        let g = qv[tt * nh * 512 + h * 512 + 256 + d];
        *slot *= 1.0 / (1.0 + (-g).exp());
    }
    Ok(())
}

/// `void logits_argmax(int* out, const float* x, int n)` and `..._rows`: first index of the maximum, ties by index.
fn logits_argmax_rows(a: &mut Args) -> Result<()> {
    let out = a.u64("out")?;
    let x = a.u64("x")?;
    let n = a.i32("n")?.max(0) as usize;
    let rows = a.rows();
    a.done()?;
    let xv = window(x, rows * n * 4, "kernel `logits_argmax_rows`, argument 1 (x)")?;
    let ov = window(out, rows * 4, "kernel `logits_argmax_rows`, argument 0 (out)")?;
    // SAFETY: every window is live and sized for the loop below.
    let (xv, ov) = unsafe { (xv.as_slice(), ov.as_mut_slice()) };
    for row in 0..rows {
        let mut best = f32::NEG_INFINITY;
        let mut idx = 0usize;
        for i in 0..n {
            let v = le_f32(xv, row * n + i);
            if v > best || (v == best && i < idx) {
                best = v;
                idx = i;
            }
        }
        put_i32(ov, row, idx as i32);
    }
    Ok(())
}

fn logits_argmax(a: &mut Args) -> Result<()> {
    logits_argmax_rows(a)
}

/// `void conv_qk_norm(float* out, const float* in, const bf16_t* w, const float* state, int T, int C, int nk)`:
/// depthwise causal conv (kernel 4) + SiLU per channel group of 128. The first `2 * nk` groups are the q and k
/// heads and are L2-normalized here (q also by `1/sqrt(128)`).
fn conv_qk_norm(a: &mut Args) -> Result<()> {
    let out = a.u64("out")?;
    let inp = a.u64("in")?;
    let w = a.u64("w")?;
    let state = a.u64("state")?;
    let t = a.i32("T")?.max(0) as usize;
    let c = a.i32("C")?.max(0) as usize;
    let nk = a.i32("nk")?.max(0) as usize;
    a.done()?;
    if !c.is_multiple_of(128) {
        return Err(DeviceError::new(format!(
            "kernel `conv_qk_norm`: C={c} is not a multiple of 128"
        )));
    }
    let groups = c / 128;
    let iv = window(inp, t * c * 4, "kernel `conv_qk_norm`, argument 1 (in)")?;
    let wv = window(w, c * 4 * 2, "kernel `conv_qk_norm`, argument 2 (w)")?;
    let sv = window(state, c * 3 * 4, "kernel `conv_qk_norm`, argument 3 (state)")?;
    let ov = window(out, t * c * 4, "kernel `conv_qk_norm`, argument 0 (out)")?;
    // SAFETY: every window is live and sized for the loops below.
    let (iv, wv, sv, ov) = unsafe { (iv.as_slice(), wv.as_slice(), sv.as_slice(), ov.as_mut_slice()) };
    // One token a worker: the inputs and the state are only read, each token writes its own row.
    let row = |(ti, orow): (usize, &mut [u8])| {
        for grp in 0..groups {
            let mut y = [0f32; 128];
            for (i, slot) in y.iter_mut().enumerate() {
                let ch = grp * 128 + i;
                let mut acc = 0f32;
                for j in 0..4 {
                    let p = ti as i64 - 3 + j as i64;
                    let x = if p >= 0 {
                        le_f32(iv, p as usize * c + ch)
                    } else {
                        le_f32(sv, ch * 3 + (p + 3) as usize)
                    };
                    acc += bf16_val(le_u16(wv, ch * 4 + j)) * x;
                }
                *slot = acc / (1.0 + (-acc).exp());
            }
            if grp < 2 * nk {
                let mut ss = 0f32;
                for v in &y {
                    ss += v * v;
                }
                let inv = (ss + 1e-6).sqrt().recip();
                let scale = if grp < nk { inv * (128f32).sqrt().recip() } else { inv };
                for v in &mut y {
                    *v *= scale;
                }
            }
            for (i, v) in y.iter().enumerate() {
                put_f32(orow, grp * 128 + i, *v);
            }
        }
    };
    if c > 0 {
        pool().install(|| ov[..t * c * 4].par_chunks_mut(c * 4).enumerate().for_each(row));
    }
    Ok(())
}

/// `void conv_state_save(const float* in, float* state, int T, int C, float* snaps)`: keeps the last 3 inputs.
fn conv_state_save(a: &mut Args) -> Result<()> {
    let inp = a.u64("in")?;
    let state = a.u64("state")?;
    let t = a.i32("T")?.max(0) as usize;
    let c = a.i32("C")?.max(0) as usize;
    let snaps = a.u64("snaps")?;
    a.done()?;
    let iv = window(inp, t * c * 4, "kernel `conv_state_save`, argument 0 (in)")?;
    let sv = window(state, c * 3 * 4, "kernel `conv_state_save`, argument 1 (state)")?;
    // SAFETY: both windows are live and sized for the loops below.
    let (iv, sv) = unsafe { (iv.as_slice(), sv.as_mut_slice()) };
    // The old state is the source of the negative positions, and the state is overwritten at the end.
    let old: Vec<f32> = (0..c * 3).map(|i| le_f32(sv, i)).collect();
    let conv_at = |p: i64, ch: usize| -> f32 {
        if p >= 0 {
            le_f32(iv, p as usize * c + ch)
        } else {
            old[ch * 3 + (p + 3) as usize]
        }
    };
    if snaps != 0 {
        let n = if t == 0 { 0 } else { (t - 1) * c * 3 };
        let sv_snap = window(snaps, n * 4, "kernel `conv_state_save`, argument 4 (snaps)")?;
        // SAFETY: the window is live and sized `(T-1)*C*3` floats.
        let snap = unsafe { sv_snap.as_mut_slice() };
        for s in 0..t.saturating_sub(1) {
            for j in 0..3 {
                for ch in 0..c {
                    put_f32(snap, s * c * 3 + ch * 3 + j, conv_at(s as i64 - 2 + j as i64, ch));
                }
            }
        }
    }
    for ch in 0..c {
        for j in 0..3 {
            put_f32(sv, ch * 3 + j, conv_at(t as i64 - 3 + j as i64, ch));
        }
    }
    Ok(())
}

/// `void deltanet_gates(float* beta, float* g, const float* a, const float* b, const bf16_t* a_log,
/// const bf16_t* dt_bias, int T, int H, int ld, int boff)`.
fn deltanet_gates(a: &mut Args) -> Result<()> {
    let beta = a.u64("beta")?;
    let g = a.u64("g")?;
    let av = a.u64("a")?;
    let bv = a.u64("b")?;
    let a_log = a.u64("a_log")?;
    let dt_bias = a.u64("dt_bias")?;
    let t = a.i32("T")?.max(0) as usize;
    let h = a.i32("H")?.max(0) as usize;
    let ld = a.i32("ld")?.max(0) as usize;
    let boff = a.i32("boff")?.max(0) as usize;
    a.done()?;
    let n = t * h;
    let av = window(av, t * ld * 4, "kernel `deltanet_gates`, argument 2 (a)")?;
    let bv = window(bv, t * ld * 4, "kernel `deltanet_gates`, argument 3 (b)")?;
    let al = window(a_log, h * 2, "kernel `deltanet_gates`, argument 4 (a_log)")?;
    let db = window(dt_bias, h * 2, "kernel `deltanet_gates`, argument 5 (dt_bias)")?;
    let bv_out = window(beta, n * 4, "kernel `deltanet_gates`, argument 0 (beta)")?;
    let gv_out = window(g, n * 4, "kernel `deltanet_gates`, argument 1 (g)")?;
    // SAFETY: every window is live and sized for the loop below.
    let (av, bv, al, db, bo, go) = unsafe {
        (
            av.as_slice(),
            bv.as_slice(),
            al.as_slice(),
            db.as_slice(),
            bv_out.as_mut_slice(),
            gv_out.as_mut_slice(),
        )
    };
    for i in 0..n {
        let hh = i % h;
        let tt = i / h;
        let b = le_f32(bv, tt * ld + boff + hh);
        put_f32(bo, i, 1.0 / (1.0 + (-b).exp()));
        let x = le_f32(av, tt * ld + hh) + bf16_val(le_u16(db, hh));
        let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
        put_f32(go, i, -bf16_val(le_u16(al, hh)).exp() * sp);
    }
    Ok(())
}

/// `void deltanet_scan(float* out, const float* qkv, const float* beta, const float* g, float* state, int T,
/// int nv, int nk, const float* pin, int np, float* pout)`: the gated delta rule over normalized q/k.
///
/// The state is `[nv][128 keys][128 values]`. A speculative record (`np > 0` or `pout`) is the verify path, which
/// the CPU does not carry yet: `spec-exact` on the CPU is deferred (`#189`), so this fails naming it instead of
/// writing a state that a later serial token would disagree with.
fn deltanet_scan(a: &mut Args) -> Result<()> {
    let out = a.u64("out")?;
    let qkv = a.u64("qkv")?;
    let beta = a.u64("beta")?;
    let g = a.u64("g")?;
    let state = a.u64("state")?;
    let t = a.i32("T")?.max(0) as usize;
    let nv = a.i32("nv")?.max(0) as usize;
    let nk = a.i32("nk")?.max(0) as usize;
    let pin = a.u64("pin")?;
    let np = a.i32("np")?.max(0) as usize;
    let pout = a.u64("pout")?;
    a.done()?;
    if np > 0 || pout != 0 {
        return Err(DeviceError::new(
            "kernel `deltanet_scan`: the speculative record path is not implemented on the CPU yet \
             (the serial decode is)",
        ));
    }
    if nk == 0 || !nv.is_multiple_of(nk) {
        return Err(DeviceError::new(format!(
            "kernel `deltanet_scan`: nv={nv} is not a multiple of nk={nk}"
        )));
    }
    let _ = pin;
    let dim = nk * 256 + nv * 128;
    let qv = window(qkv, t * dim * 4, "kernel `deltanet_scan`, argument 1 (qkv)")?;
    let bv = window(beta, t * nv * 4, "kernel `deltanet_scan`, argument 2 (beta)")?;
    let gv = window(g, t * nv * 4, "kernel `deltanet_scan`, argument 3 (g)")?;
    let ov = window(out, t * nv * 128 * 4, "kernel `deltanet_scan`, argument 0 (out)")?;
    // SAFETY: every window is live and sized for the loops below. The state is only read here; the final write
    // opens its own window after this slice is gone.
    let (qv, bv, gv, ov) = unsafe { (qv.as_slice(), bv.as_slice(), gv.as_slice(), ov.as_mut_slice()) };
    let sv = window_f32(state, nv * 128 * 128, "kernel `deltanet_scan`, argument 4 (state)")?;
    // SAFETY: the state window is live, 4-byte aligned and sized `nv * 128 * 128` floats; the inputs above are
    // other buffers, read only.
    let st = unsafe { std::slice::from_raw_parts_mut(sv.addr() as *mut f32, nv * 128 * 128) };
    // The heads are independent: one task each, the tokens in order inside it. Per element the operations are
    // those of the serial loop, in the same order, so the result keeps its bits (#310).
    let outs: Vec<Vec<f32>> = pool().install(|| {
        st.par_chunks_mut(128 * 128)
            .enumerate()
            .map(|(h, sh)| {
                let kh = h / (nv / nk);
                let mut o_h = vec![0f32; t * 128];
                let (mut kv, mut delta, mut o) = ([0f32; 128], [0f32; 128], [0f32; 128]);
                for tt in 0..t {
                    let row = tt * dim;
                    let q: [f32; 128] = std::array::from_fn(|i| le_f32(qv, row + kh * 128 + i));
                    let k: [f32; 128] = std::array::from_fn(|i| le_f32(qv, row + nk * 128 + kh * 128 + i));
                    let v: [f32; 128] = std::array::from_fn(|i| le_f32(qv, row + nk * 256 + h * 128 + i));
                    let e = le_f32(gv, tt * nv + h).exp();
                    let b = le_f32(bv, tt * nv + h);
                    kv.fill(0.0);
                    for key in 0..128 {
                        let r = &mut sh[key * 128..(key + 1) * 128];
                        for val in 0..128 {
                            r[val] *= e;
                            kv[val] += r[val] * k[key];
                        }
                    }
                    for val in 0..128 {
                        delta[val] = b * (v[val] - kv[val]);
                    }
                    o.fill(0.0);
                    for key in 0..128 {
                        let r = &mut sh[key * 128..(key + 1) * 128];
                        for val in 0..128 {
                            r[val] = k[key].mul_add(delta[val], r[val]);
                            o[val] += r[val] * q[key];
                        }
                    }
                    o_h[tt * 128..(tt + 1) * 128].copy_from_slice(&o);
                }
                o_h
            })
            .collect()
    });
    for (h, o_h) in outs.iter().enumerate() {
        for tt in 0..t {
            for val in 0..128 {
                put_f32(ov, tt * nv * 128 + h * 128 + val, o_h[tt * 128 + val]);
            }
        }
    }
    Ok(())
}

fn put_u16(b: &mut [u8], i: usize, v: u16) {
    b[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
}

fn h16(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

fn f16(v: f32) -> u16 {
    half::f16::from_f32(v).to_bits()
}

/// `void attn_prep(float* q_out, _Float16* kc, _Float16* vt, const float* qproj, const float* kproj,
/// const float* vproj, const bf16_t* qn_w, const bf16_t* kn_w, const int* pos, const int* cache_pos0p, int nh,
/// int nkv, float eps, float theta, int rot, int sec_h, int sec_w, int ctx, _Float16* vr, const float* invf)`:
/// per (token, head) RMSNorm of q/k, partial NeoX M-RoPE, and the fp16 KV cache writes in the blocked layouts.
fn attn_prep(a: &mut Args) -> Result<()> {
    let q_out = a.u64("q_out")?;
    let kc = a.u64("kc")?;
    let vt = a.u64("vt")?;
    let qproj = a.u64("qproj")?;
    let kproj = a.u64("kproj")?;
    let vproj = a.u64("vproj")?;
    let qn_w = a.u64("qn_w")?;
    let kn_w = a.u64("kn_w")?;
    let pos = a.u64("pos")?;
    let cache_pos0p = a.u64("cache_pos0p")?;
    let nh = a.i32("nh")?.max(0) as usize;
    let nkv = a.i32("nkv")?.max(0) as usize;
    let eps = a.f32("eps")?;
    let theta = a.f32("theta")?;
    let rot = a.i32("rot")?.max(0) as usize;
    let sec_h = a.i32("sec_h")?.max(0) as usize;
    let sec_w = a.i32("sec_w")?.max(0) as usize;
    let ctx = a.i32("ctx")?.max(0) as usize;
    let vr = a.u64("vr")?;
    let invf = a.u64("invf")?;
    let t = a.rows();
    a.done()?;
    let cp = window(cache_pos0p, 4, "kernel `attn_prep`, argument 9 (cache_pos0p)")?;
    // SAFETY: the window is live and sized one i32.
    let cache_pos0 = le_i32(unsafe { cp.as_slice() }, 0).max(0) as usize;
    let qov = window(q_out, t * nh * 256 * 4, "kernel `attn_prep`, argument 0 (q_out)")?;
    let kcv = window(kc, nkv * ctx * 256 * 2, "kernel `attn_prep`, argument 1 (kc)")?;
    let vtv = window(vt, nkv * ctx * 256 * 2, "kernel `attn_prep`, argument 2 (vt)")?;
    let qpv = window(qproj, t * nh * 512 * 4, "kernel `attn_prep`, argument 3 (qproj)")?;
    let kpv = window(kproj, t * nkv * 256 * 4, "kernel `attn_prep`, argument 4 (kproj)")?;
    let vpv = window(vproj, t * nkv * 256 * 4, "kernel `attn_prep`, argument 5 (vproj)")?;
    let qnv = window(qn_w, 256 * 2, "kernel `attn_prep`, argument 6 (qn_w)")?;
    let knv = window(kn_w, 256 * 2, "kernel `attn_prep`, argument 7 (kn_w)")?;
    let posv = window(pos, t * 3 * 4, "kernel `attn_prep`, argument 8 (pos)")?;
    let vrv = if vr == 0 {
        None
    } else {
        Some(window(
            vr,
            (cache_pos0 + t) * nkv * 256 * 2,
            "kernel `attn_prep`, argument 18 (vr)",
        )?)
    };
    let invfv = if invf == 0 {
        None
    } else {
        Some(window(invf, (rot / 2) * 4, "kernel `attn_prep`, argument 19 (invf)")?)
    };
    // SAFETY: every window is live and sized for the loops below.
    let (qov, kcv, vtv, qpv, kpv, vpv, qnv, knv, posv, mut vrv, invfv) = unsafe {
        (
            qov.as_mut_slice(),
            kcv.as_mut_slice(),
            vtv.as_mut_slice(),
            qpv.as_slice(),
            kpv.as_slice(),
            vpv.as_slice(),
            qnv.as_slice(),
            knv.as_slice(),
            posv.as_slice(),
            vrv.as_ref().map(|b| b.as_mut_slice()),
            invfv.as_ref().map(|b| b.as_slice()),
        )
    };
    let half = rot / 2;
    for ti in 0..t {
        for hh in 0..nh + nkv {
            let is_q = hh < nh;
            let kh = hh.saturating_sub(nh);
            let mut xs = [0f32; 256];
            let mut ss = 0f64;
            for (d, slot) in xs.iter_mut().enumerate() {
                let x = if is_q {
                    le_f32(qpv, (ti * nh + hh) * 512 + d)
                } else {
                    le_f32(kpv, (ti * nkv + kh) * 256 + d)
                };
                *slot = x;
                ss += f64::from(x) * f64::from(x);
            }
            let inv = (1.0 / (ss / 256.0 + f64::from(eps)).sqrt()) as f32;
            for (d, slot) in xs.iter_mut().enumerate() {
                let w = if is_q { le_u16(qnv, d) } else { le_u16(knv, d) };
                *slot = *slot * inv * (1.0 + bf16_val(w));
            }
            // Partial NeoX rope with the three M-RoPE axes, as `attn_prep` computes it. The rotated values go to a
            // second array: the second half of a pair reads the first half of the *unrotated* row.
            let mut ys = xs;
            for (d, slot) in ys.iter_mut().enumerate().take(rot) {
                let j = d % half;
                let mut axis = 0usize;
                if j % 3 == 1 && j < sec_h * 3 {
                    axis = 1;
                } else if j % 3 == 2 && j < sec_w * 3 {
                    axis = 2;
                }
                let p = le_i32(posv, ti * 3 + axis) as f32;
                let inv_freq = match invfv {
                    Some(v) => le_f32(v, j),
                    None => 1.0 / theta.powf(2.0 * j as f32 / rot as f32),
                };
                let (s, c) = (p * inv_freq).sin_cos();
                *slot = if d < half {
                    xs[d] * c - xs[d + half] * s
                } else {
                    xs[d] * c + xs[d - half] * s
                };
            }
            xs = ys;
            if is_q {
                for (d, &v) in xs.iter().enumerate() {
                    put_f32(qov, (ti * nh + hh) * 256 + d, v);
                }
            } else {
                let p = cache_pos0 + ti;
                for (d, &v) in xs.iter().enumerate() {
                    let at = kh * ctx * 256 + (p / 32) * 256 * 32 + (d / 8) * 256 + (p % 32) * 8 + (d % 8);
                    put_u16(kcv, at, f16(v));
                    let av = kh * ctx * 256 + (p / 32) * 256 * 32 + ((p % 32) / 8) * 256 * 8 + d * 8 + (p % 8);
                    let vbits = f16(le_f32(vpv, (ti * nkv + kh) * 256 + d));
                    put_u16(vtv, av, vbits);
                    if let Some(r) = vrv.as_deref_mut() {
                        put_u16(r, (p * nkv + kh) * 256 + d, vbits);
                    }
                }
            }
        }
    }
    Ok(())
}

/// `void attention_split(float* part, const float* q, const _Float16* kc, const _Float16* vtc,
/// const int* cache_pos0p, int nh, int nkv, float scale, int ctx, int nsplit, const uint32_t* sel, int W, int R)`.
fn attention_split(a: &mut Args) -> Result<()> {
    let part = a.u64("part")?;
    let q = a.u64("q")?;
    let kc = a.u64("kc")?;
    let vtc = a.u64("vtc")?;
    let cache_pos0p = a.u64("cache_pos0p")?;
    let nh = a.i32("nh")?.max(0) as usize;
    let nkv = a.i32("nkv")?.max(0) as usize;
    let scale = a.f32("scale")?;
    let ctx = a.i32("ctx")?.max(0) as usize;
    let nsplit = a.i32("nsplit")?.max(0) as usize;
    let sel = a.u64("sel")?;
    let _w = a.i32("W")?;
    let _r = a.i32("R")?;
    let rows = a.rows();
    a.done()?;
    if sel != 0 {
        return Err(DeviceError::new(
            "kernel `attention_split`: the sparse selection path is not implemented on the CPU yet",
        ));
    }
    if nh == 0 || nkv == 0 || !nh.is_multiple_of(nkv) {
        return Err(DeviceError::new(format!(
            "kernel `attention_split`: nh={nh} is not a multiple of nkv={nkv}"
        )));
    }
    let cp = window(cache_pos0p, 4, "kernel `attention_split`, argument 4 (cache_pos0p)")?;
    // SAFETY: the window is live and sized one i32.
    let cache_pos0 = le_i32(unsafe { cp.as_slice() }, 0).max(0) as usize;
    let pv = window(
        part,
        rows * nsplit * 258 * 4,
        "kernel `attention_split`, argument 0 (part)",
    )?;
    let qv = window(q, rows * 256 * 4, "kernel `attention_split`, argument 1 (q)")?;
    let kv = window(kc, nkv * ctx * 256 * 2, "kernel `attention_split`, argument 2 (kc)")?;
    let vv = window(vtc, nkv * ctx * 256 * 2, "kernel `attention_split`, argument 3 (vtc)")?;
    // SAFETY: every window is live and sized for the loops below.
    let (pv, qv, kv, vv) = unsafe { (pv.as_mut_slice(), qv.as_slice(), kv.as_slice(), vv.as_slice()) };
    const HD: usize = 256;
    // Every (row, split) owns one `part` record: they run on the pool, a prompt's rows and a decode step's splits.
    let work = |(i, rec): (usize, &mut [u8])| {
        let (th, split) = (i / nsplit, i % nsplit);
        let ti = th / nh;
        let hh = th % nh;
        let kh = hh / (nh / nkv);
        let nkeys = cache_pos0 + ti + 1;
        let qrow: Vec<f32> = (0..HD).map(|d| le_f32(qv, th * HD + d) * scale).collect();
        {
            let k_end = nkeys.min((split + 1) * 256);
            let mut wm = [f32::NEG_INFINITY; 8];
            let mut wl = [0f32; 8];
            let mut wacc = [[0f32; HD]; 8];
            for wave in 0..8 {
                let mut ps = [0f32; 32];
                for (lane, slot) in ps.iter_mut().enumerate() {
                    let key = split * 256 + wave * 32 + lane;
                    if key >= k_end {
                        continue;
                    }
                    let mut s = 0f32;
                    for (d, &qd) in qrow.iter().enumerate() {
                        let at = kh * ctx * HD + (key / 32) * HD * 32 + (d / 8) * 256 + (key % 32) * 8 + (d % 8);
                        s += qd * h16(le_u16(kv, at));
                    }
                    *slot = s;
                    if s > wm[wave] {
                        wm[wave] = s;
                    }
                }
                if wm[wave] == f32::NEG_INFINITY {
                    continue;
                }
                for (lane, &s) in ps.iter().enumerate() {
                    let key = split * 256 + wave * 32 + lane;
                    if key >= k_end {
                        continue;
                    }
                    let p = (s - wm[wave]).exp();
                    wl[wave] += p;
                    for (d, acc) in wacc[wave].iter_mut().enumerate() {
                        let at = kh * ctx * HD + (key / 32) * HD * 32 + ((key % 32) / 8) * HD * 8 + d * 8 + (key % 8);
                        *acc += p * h16(le_u16(vv, at));
                    }
                }
            }
            let mut m = f32::NEG_INFINITY;
            for &v in wm.iter() {
                m = m.max(v);
            }
            let mut l = 0f32;
            let mut out = [0f32; HD];
            if m != f32::NEG_INFINITY {
                for w in 0..8 {
                    if wm[w] == f32::NEG_INFINITY {
                        continue;
                    }
                    let f = (wm[w] - m).exp();
                    l += wl[w] * f;
                    for (d, o) in out.iter_mut().enumerate() {
                        *o += wacc[w][d] * f;
                    }
                }
            }
            put_f32(rec, 0, m);
            put_f32(rec, 1, l);
            for (d, &v) in out.iter().enumerate() {
                put_f32(rec, 2 + d, v);
            }
        }
    };
    if nsplit > 0 {
        pool().install(|| {
            pv.par_chunks_mut((HD + 2) * 4)
                .enumerate()
                .take(rows * nsplit)
                .for_each(work)
        });
    }
    Ok(())
}

/// `void attention_combine(float* out, const float* part, int nsplit)`.
fn attention_combine(a: &mut Args) -> Result<()> {
    let out = a.u64("out")?;
    let part = a.u64("part")?;
    let nsplit = a.i32("nsplit")?.max(0) as usize;
    let rows = a.rows();
    a.done()?;
    const HD: usize = 256;
    let pv = window(
        part,
        rows * nsplit * (HD + 2) * 4,
        "kernel `attention_combine`, argument 1 (part)",
    )?;
    let ov = window(out, rows * HD * 4, "kernel `attention_combine`, argument 0 (out)")?;
    // SAFETY: both windows are live and sized for the loops below.
    let (pv, ov) = unsafe { (pv.as_slice(), ov.as_mut_slice()) };
    for th in 0..rows {
        let base = th * nsplit * (HD + 2);
        let mut m = f32::NEG_INFINITY;
        for i in 0..nsplit {
            m = m.max(le_f32(pv, base + i * (HD + 2)));
        }
        let (mut l, mut o) = (0f32, [0f32; HD]);
        for i in 0..nsplit {
            let mi = le_f32(pv, base + i * (HD + 2));
            if mi == f32::NEG_INFINITY {
                continue;
            }
            let f = (mi - m).exp();
            l += le_f32(pv, base + i * (HD + 2) + 1) * f;
            for (d, o) in o.iter_mut().enumerate() {
                *o += le_f32(pv, base + i * (HD + 2) + 2 + d) * f;
            }
        }
        for (d, &v) in o.iter().enumerate() {
            put_f32(ov, th * HD + d, v / l);
        }
    }
    Ok(())
}

/// The CPU kernel table: name, the argument count of the HIP signature, the implementation. The count is not
/// documentation: a test parses `src/kernels/*.hip` and fails when it disagrees, which is the #201 class (three
/// launches with argument lists from before a kernel changed) made impossible to repeat here.
const TABLE: &[(&str, usize, Impl)] = &[
    ("gemm_mls4", 8, q4::gemm_mls4),
    ("gemm_simd_mls4", 8, q4::gemm_mls4),
    ("gemm_mls8", 8, q4::gemm_mls8),
    ("gemm_simd_mls8", 8, q4::gemm_mls8),
    ("moe_sort", 11, q4::moe_sort),
    ("moe_gather_f32", 6, q4::moe_gather_f32),
    ("moe_gemm_expert", 9, q4::moe_gemm_expert),
    ("moe_combine", 7, q4::moe_combine),
    ("gemv_mls8_t2", 8, gemv_mls8),
    ("gemv_mls8_t3", 8, gemv_mls8),
    ("gemv_mls8_t4", 8, gemv_mls8),
    ("gemv_mls8_t5", 8, gemv_mls8),
    ("gemv_mls8_t6", 8, gemv_mls8),
    ("hc_expand_bf", 5, q4::hc_expand_bf),
    ("hc_bcast_add", 6, q4::hc_bcast_add),
    ("hc_to_f32", 3, q4::hc_to_f32),
    ("copy_f32", 3, q4::copy_f32),
    ("hc_inject", 6, q4::hc_inject),
    ("hc_norm", 6, q4::hc_norm),
    ("hc_inject_norm", 8, q4::hc_inject_norm),
    ("hc_gate", 8, q4::hc_gate),
    ("hc_gate_w", 8, q4::hc_gate_w),
    ("hc_mix", 7, q4::hc_mix),
    ("hc_gate_dec", 9, q4::hc_gate_dec),
    ("hc_down4_2", 15, q4::hc_down4),
    ("hc_down4_3", 15, q4::hc_down4),
    ("hc_down4_4", 15, q4::hc_down4),
    ("hc_down_fused", 14, q4::hc_down_fused),
    ("hc_up4", 14, q4::hc_up4),
    ("hc_up_fused", 17, q4::hc_up_fused),
    ("ple_gate_norm", 11, q4::ple_gate_norm),
    ("ple_conv", 9, q4::ple_conv),
    ("ple_state_save", 5, q4::ple_state_save),
    ("idx_prep", 12, q4::idx_prep),
    ("idx_pool", 14, q4::idx_pool),
    ("idx_tail", 7, q4::idx_tail),
    ("moe_route_w", 5, q4::moe_route_w),
    ("moe_gate_up", 9, q4::moe_gate_up),
    ("moe_act", 5, q4::moe_act),
    ("moe_down", 10, q4::moe_down),
    ("gemv_mls4_l2", 9, q4::gemv_mls4_t),
    ("gemv_mls4_r2", 9, q4::gemv_mls4_t),
    ("gemv_mls4_m2", 14, q4::gemv_mls4_mt),
    ("gemv_mls4_l3", 9, q4::gemv_mls4_t),
    ("gemv_mls4_r3", 9, q4::gemv_mls4_t),
    ("gemv_mls4_m3", 14, q4::gemv_mls4_mt),
    ("gemv_mls4_l4", 9, q4::gemv_mls4_t),
    ("gemv_mls4_r4", 9, q4::gemv_mls4_t),
    ("gemv_mls4_m4", 14, q4::gemv_mls4_mt),
    ("gemv_mls4_l5", 9, q4::gemv_mls4_t),
    ("gemv_mls4_r5", 9, q4::gemv_mls4_t),
    ("gemv_mls4_m5", 14, q4::gemv_mls4_mt),
    ("gemv_mls4_l6", 9, q4::gemv_mls4_t),
    ("gemv_mls4_r6", 9, q4::gemv_mls4_t),
    ("gemv_mls4_m6", 14, q4::gemv_mls4_mt),
    ("bw_read", 3, bw_read),
    ("bw_copy", 3, bw_copy),
    ("embed_bf16", 4, embed_bf16),
    ("rmsnorm", 6, rmsnorm),
    ("mtp_cat", 7, mtp_cat),
    ("hadamard128", 4, hadamard128),
    ("gemv_mls4", 8, gemv_mls4),
    ("gemv_mls8", 8, gemv_mls8),
    ("gemv_mls4_l1", 9, gemv_mls4_l1),
    ("gemv_mls4_r1", 9, gemv_mls4_r1),
    ("gemv_mls4_m1", 14, gemv_mls4_m1),
    ("gemm_bf16", 7, gemm_bf16),
    ("silu_mul", 4, silu_mul),
    ("rmsnorm_gated", 6, rmsnorm_gated),
    ("attn_gate", 4, attn_gate),
    ("logits_argmax", 3, logits_argmax),
    ("logits_argmax_rows", 3, logits_argmax_rows),
    ("conv_qk_norm", 7, conv_qk_norm),
    ("conv_state_save", 5, conv_state_save),
    ("deltanet_gates", 10, deltanet_gates),
    ("deltanet_scan", 11, deltanet_scan),
    ("attn_prep", 20, attn_prep),
    ("attention_split", 13, attention_split),
    ("attention_combine", 3, attention_combine),
];

/// The kernels this backend implements, with the argument count they are declared with on the GPU.
pub fn arities() -> Vec<(&'static str, usize)> {
    TABLE.iter().map(|(n, arity, _)| (*n, *arity)).collect()
}

pub fn lookup(name: &str) -> Result<Impl> {
    TABLE
        .iter()
        .find(|(n, _, _)| *n == name)
        .map(|(_, _, f)| *f)
        .ok_or_else(|| DeviceError::new(format!("kernel `{name}` has no CPU implementation yet")))
}

pub fn launch(name: &str, grid: (u32, u32, u32), args: &[Arg]) -> Result<()> {
    let f = lookup(name)?;
    let mut a = Args::new(name, grid, args);
    if !ktime::enabled() {
        return f(&mut a);
    }
    let t0 = std::time::Instant::now();
    let r = f(&mut a);
    ktime::record(name, t0, std::time::Instant::now());
    r
}

/// `MALLEUS_KTIME=1` on the CPU: the wall time of every launch, and the host time between launches, per section,
/// in the HIP timer's report format (#310). A launch runs to completion before it returns, so no events are needed.
pub(crate) mod ktime {
    use std::collections::BTreeMap;
    use std::sync::{LazyLock, Mutex};
    use std::time::Instant;

    #[derive(Default, Clone, Copy)]
    struct Stat {
        n: u64,
        busy_ms: f64,
        gap_ms: f64,
    }

    struct Section {
        name: String,
        steps: usize,
        kernels: BTreeMap<&'static str, Stat>,
    }

    struct Timer {
        prev_end: Option<Instant>,
        sections: Vec<Section>,
    }

    static TIMER: LazyLock<Option<Mutex<Timer>>> = LazyLock::new(|| {
        std::env::var("MALLEUS_KTIME").is_ok_and(|v| v != "0").then(|| {
            Mutex::new(Timer {
                prev_end: None,
                sections: vec![Section {
                    name: "start".into(),
                    steps: 1,
                    kernels: BTreeMap::new(),
                }],
            })
        })
    });

    fn lock() -> Option<std::sync::MutexGuard<'static, Timer>> {
        TIMER.as_ref().map(|t| t.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn enabled() -> bool {
        TIMER.is_some()
    }

    pub(crate) fn record(name: &str, a: Instant, b: Instant) {
        let Some(mut t) = lock() else { return };
        let gap = t
            .prev_end
            .map_or(0.0, |p| a.saturating_duration_since(p).as_secs_f64() * 1e3);
        t.prev_end = Some(b);
        // The table's names are 'static; a name outside it never launches.
        let name = super::TABLE
            .iter()
            .find(|(n, _, _)| *n == name)
            .map_or("?", |(n, _, _)| *n);
        let k = t
            .sections
            .last_mut()
            .expect("a section")
            .kernels
            .entry(name)
            .or_default();
        k.n += 1;
        k.busy_ms += (b - a).as_secs_f64() * 1e3;
        k.gap_ms += gap;
    }

    pub fn section(name: &str, steps: usize) {
        let Some(mut t) = lock() else { return };
        // The time before the first kernel of a section is host work between sections, not a launch gap.
        t.prev_end = None;
        t.sections.push(Section {
            name: name.to_string(),
            steps: steps.max(1),
            kernels: BTreeMap::new(),
        });
    }

    pub fn report(top: usize) {
        let Some(t) = lock() else { return };
        for sec in &t.sections {
            if sec.kernels.is_empty() {
                continue;
            }
            let per = sec.steps as f64;
            let (n, busy, gap) = sec.kernels.values().fold((0u64, 0f64, 0f64), |(n, b, g), k| {
                (n + k.n, b + k.busy_ms, g + k.gap_ms)
            });
            println!(
                "ktime {}: per step {:.1} launches, busy {:.3} ms, gaps {:.3} ms ({:.1} %)",
                sec.name,
                n as f64 / per,
                busy / per,
                gap / per,
                100.0 * gap / (busy + gap).max(1e-9)
            );
            println!(
                "  {:<34} {:>8} {:>10} {:>6} {:>9} {:>9}",
                "kernel", "n/step", "ms/step", "%", "avg us", "gap us"
            );
            let mut ks: Vec<_> = sec.kernels.iter().collect();
            ks.sort_by(|a, b| b.1.busy_ms.total_cmp(&a.1.busy_ms));
            let mut rest = Stat::default();
            for (i, (name, k)) in ks.iter().enumerate() {
                if i >= top {
                    rest.n += k.n;
                    rest.busy_ms += k.busy_ms;
                    continue;
                }
                println!(
                    "  {:<34} {:>8.1} {:>10.3} {:>6.1} {:>9.2} {:>9.2}",
                    name,
                    k.n as f64 / per,
                    k.busy_ms / per,
                    100.0 * k.busy_ms / busy.max(1e-9),
                    1e3 * k.busy_ms / k.n as f64,
                    1e3 * k.gap_ms / k.n as f64
                );
            }
            if rest.n > 0 {
                println!(
                    "  {:<34} {:>8.1} {:>10.3} {:>6.1}",
                    "(other kernels)",
                    rest.n as f64 / per,
                    rest.busy_ms / per,
                    100.0 * rest.busy_ms / busy.max(1e-9)
                );
            }
        }
    }
}

/// `void rmsnorm_gated(float* out, const float* x, const float* z, const bf16_t* w, float eps, int sig)`
///
/// One row of 128 per block: `out = x * rsqrt(mean(x^2) + eps) * w * (sig ? sigmoid(z) : silu(z))`, with the weights
/// in bf16. The row count is the grid, not an argument.
fn rmsnorm_gated(a: &mut Args) -> Result<()> {
    let rows = a.rows();
    let out = a.u64("out")?;
    let x = a.u64("x")?;
    let z = a.u64("z")?;
    let w = a.u64("w")?;
    let eps = a.f32("eps")?;
    let sig = a.i32("sig")?;
    a.done()?;
    const D: usize = 128;
    let wv = window(w, D * 2, "kernel `rmsnorm_gated`, argument 3 (w)")?;
    let xv = window(x, rows * D * 4, "kernel `rmsnorm_gated`, argument 1 (x)")?;
    let zv = window(z, rows * D * 4, "kernel `rmsnorm_gated`, argument 2 (z)")?;
    let ov = window(out, rows * D * 4, "kernel `rmsnorm_gated`, argument 0 (out)")?;
    // SAFETY: every window above is live and sized for the loops below.
    let (wv, xv, zv) = unsafe { (wv.as_slice(), xv.as_slice(), zv.as_slice()) };
    let f = |b: &[u8], i: usize| f32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
    // bf16 -> f32 is the top half of an f32: the gated norm's weights are bf16, not fp16.
    let bf = |i: usize| f32::from_bits((u16::from_le_bytes([wv[i * 2], wv[i * 2 + 1]]) as u32) << 16);
    // SAFETY: the output window is live and sized `rows * 128` floats.
    let ov = unsafe { ov.as_mut_slice() };
    for r in 0..rows {
        let mut ss = 0f64;
        for d in 0..D {
            let v = f(xv, r * D + d);
            ss += f64::from(v) * f64::from(v);
        }
        let inv = (1.0 / (ss / D as f64 + f64::from(eps)).sqrt()) as f32;
        for d in 0..D {
            let v = f(xv, r * D + d);
            let zz = f(zv, r * D + d);
            let gate = if sig != 0 {
                1.0 / (1.0 + (-zz).exp())
            } else {
                zz / (1.0 + (-zz).exp())
            };
            let y = v * inv * bf(d) * gate;
            ov[(r * D + d) * 4..(r * D + d) * 4 + 4].copy_from_slice(&y.to_le_bytes());
        }
    }
    Ok(())
}

#[cfg(test)]
mod a8_tests {
    use super::*;

    fn data(groups: usize, seed: u64) -> (Vec<u8>, Vec<u16>, Vec<f32>) {
        let mut st = seed;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 33) as u32
        };
        let q: Vec<u8> = (0..groups * 64).map(|_| rnd() as u8).collect();
        let sc: Vec<u16> = (0..groups)
            .map(|g| half::f16::from_f32(0.01 + g as f32 * 0.003).to_bits())
            .collect();
        let x: Vec<f32> = (0..groups * 128)
            .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        (q, sc, x)
    }

    /// The W4A8 dot is its integer definition: the quantized activation times the levels, summed exactly.
    #[test]
    fn q8_dot_is_the_integer_definition() {
        let groups = 5;
        let (q, sc, x) = data(groups, 7);
        let act = Act::new(&x);
        assert_eq!(act.q.len(), groups * 128, "W4A8 is the default");
        let mut want = 0f64;
        for g in 0..groups {
            let mut isum = 0i64;
            for kk in 0..128 {
                let (c, j) = (kk / 32, kk % 32);
                // Element `kk` of the group sits in slot (j even: j/2, odd: 16 + j/2) of its 32-wide chunk.
                let slot = c * 32 + if j % 2 == 0 { j / 2 } else { 16 + j / 2 };
                let lv = i64::from(mls4_level(q[g * 64 + kk / 2], kk % 2));
                isum += lv * i64::from(act.q[g * 128 + slot]);
            }
            want += isum as f64 * f64::from(act.s[g]) * f64::from(f16_bits(sc[g]));
        }
        let got = f64::from(row_mls4_q8_scalar(&q, &sc, &act.q, &act.s, groups));
        assert!((got - want).abs() < 1e-4 * want.abs().max(1.0), "got {got} want {want}");
    }

    /// `sdot` and the scalar definition give the same bits.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn sdot_matches_the_scalar_definition_bit_for_bit() {
        if !*DOTPROD {
            return;
        }
        for seed in 1..20 {
            let groups = 1 + (seed as usize % 16);
            let (q, sc, x) = data(groups, seed);
            let act = Act::new(&x);
            let a = row_mls4_q8_scalar(&q, &sc, &act.q, &act.s, groups);
            // SAFETY: dotprod checked above; the slices hold `groups` full groups.
            let b = unsafe { row_mls4_q8_sdot(&q, &sc, &act.q, &act.s, groups) };
            assert_eq!(a.to_bits(), b.to_bits(), "seed {seed}");
        }
    }

    /// AVX2 and the scalar definition give the same bits, extreme levels and activations included.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_the_scalar_definition_bit_for_bit() {
        if !*AVX2 {
            return;
        }
        for seed in 1..40 {
            let groups = 1 + (seed as usize % 16);
            let (mut q, sc, mut x) = data(groups, seed);
            if seed % 3 == 0 {
                // Every nibble at -8 and activations at full scale: the widest pair sums `maddubs` sees.
                q.iter_mut().for_each(|b| *b = 0x88);
                x.iter_mut()
                    .enumerate()
                    .for_each(|(i, v)| *v = if i % 2 == 0 { 1.0 } else { -1.0 });
            }
            let act = Act::new(&x);
            let a = row_mls4_q8_scalar(&q, &sc, &act.q, &act.s, groups);
            // SAFETY: AVX2 checked above; the slices hold `groups` full groups.
            let b = unsafe { row_mls4_q8_avx2(&q, &sc, &act.q, &act.s, groups) };
            assert_eq!(a.to_bits(), b.to_bits(), "seed {seed}");
        }
    }

    /// One row against several tokens gives, token by token, the bits of the single-token dot, tails included.
    #[test]
    fn the_multi_token_dot_is_the_single_one_bit_for_bit() {
        for seed in 1..20 {
            let groups = 1 + (seed as usize % 8);
            let (q, sc, _) = data(groups, seed);
            let tokens = 1 + (seed as usize % 11);
            let xs: Vec<Vec<f32>> = (0..tokens).map(|j| data(groups, seed * 100 + j as u64).2).collect();
            let acts: Vec<Act> = xs.iter().map(|x| Act::new(x)).collect();
            let refs: Vec<&Act> = acts.iter().collect();
            let mut out = vec![0f32; tokens];
            dot_mls4_n(&q, &sc, &refs, groups * 128, groups, &mut out);
            for (j, a) in acts.iter().enumerate() {
                let one = dot_mls4(&q, &sc, a, groups * 128, groups);
                assert_eq!(one.to_bits(), out[j].to_bits(), "seed {seed}, token {j}");
            }
        }
    }
}
