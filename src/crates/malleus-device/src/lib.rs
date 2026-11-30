//! The device boundary: one set of types, one backend per process.
//!
//! `malleus-model` does not call a graphics runtime for its maths: it asks a registry for a kernel *by name* and
//! launches it with a dynamic argument list. That is the seam this crate sits on, so the model code does not have
//! to know which backend runs it:
//!
//! - `malleus-hip` (feature `hip`, on by default) — the ROCm runtime, unchanged;
//! - the CPU backend (always built) — host memory, an in-order stream, and a `name -> Rust function` dispatcher.
//!
//! The backend is selected once per process: `MALLEUS_DEVICE=cpu|hip`, or [`init`]. With the `hip` feature off the
//! crate builds and runs with no ROCm at all (issue #189).
//!
//! Differences by design, not by accident: on the CPU a launch is synchronous, `Stream::synchronize` is a no-op and
//! graph capture is unsupported (nothing outside this crate captures today).

use std::fmt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub mod cpu;

#[derive(Debug)]
pub struct DeviceError {
    msg: String,
}

impl DeviceError {
    pub fn new(msg: impl Into<String>) -> Self {
        DeviceError { msg: msg.into() }
    }
}

impl fmt::Display for DeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for DeviceError {}

pub type Result<T> = std::result::Result<T, DeviceError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Cpu,
    Hip,
}

static ACTIVE: OnceLock<Kind> = OnceLock::new();

fn default_kind() -> Kind {
    if cfg!(feature = "hip") { Kind::Hip } else { Kind::Cpu }
}

/// Selects the backend for the process. `MALLEUS_DEVICE` wins over the compiled-in default.
pub fn init(kind: Kind) -> Result<()> {
    let _ = ACTIVE.set(kind);
    Ok(())
}

pub fn init_from_env() -> Result<()> {
    let kind = match std::env::var("MALLEUS_DEVICE") {
        Ok(v) if v.eq_ignore_ascii_case("cpu") => Kind::Cpu,
        Ok(v) if v.eq_ignore_ascii_case("hip") || v.eq_ignore_ascii_case("gpu") => Kind::Hip,
        Ok(v) if v.is_empty() => default_kind(),
        Ok(v) => return Err(DeviceError::new(format!("MALLEUS_DEVICE={v}: expected `cpu` or `hip`"))),
        Err(_) => default_kind(),
    };
    init(kind)
}

pub fn active() -> Kind {
    *ACTIVE.get().unwrap_or(&default_kind())
}

pub struct DeviceInfo {
    pub index: i32,
    pub name: String,
    pub arch: String,
}

pub fn devices() -> Result<Vec<DeviceInfo>> {
    match active() {
        Kind::Cpu => Ok(vec![DeviceInfo {
            index: 0,
            name: format!(
                "CPU ({} threads)",
                std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
            ),
            arch: "cpu".to_string(),
        }]),
        #[cfg(feature = "hip")]
        Kind::Hip => malleus_hip::devices()
            .map(|v| {
                v.into_iter()
                    .map(|d| DeviceInfo {
                        index: d.index,
                        name: d.name,
                        arch: d.arch,
                    })
                    .collect()
            })
            .map_err(|e| DeviceError::new(e.to_string())),
        #[cfg(not(feature = "hip"))]
        Kind::Hip => Err(DeviceError::new("this build has no HIP backend (feature `hip` is off)")),
    }
}

pub fn set_device(d: i32) -> Result<()> {
    match active() {
        Kind::Cpu => {
            if d == 0 {
                Ok(())
            } else {
                Err(DeviceError::new(format!("cpu: device index {d} does not exist")))
            }
        }
        #[cfg(feature = "hip")]
        Kind::Hip => malleus_hip::set_device(d).map_err(|e| DeviceError::new(e.to_string())),
        #[cfg(not(feature = "hip"))]
        Kind::Hip => Err(DeviceError::new("this build has no HIP backend (feature `hip` is off)")),
    }
}

pub fn synchronize() -> Result<()> {
    match active() {
        Kind::Cpu => Ok(()),
        #[cfg(feature = "hip")]
        Kind::Hip => malleus_hip::synchronize().map_err(|e| DeviceError::new(e.to_string())),
        #[cfg(not(feature = "hip"))]
        Kind::Hip => Err(DeviceError::new("this build has no HIP backend (feature `hip` is off)")),
    }
}

/// Free and total bytes the backend can hand out.
pub fn mem_info() -> Result<(usize, usize)> {
    match active() {
        Kind::Cpu => cpu_mem(),
        #[cfg(feature = "hip")]
        Kind::Hip => malleus_hip::mem_info().map_err(|e| DeviceError::new(e.to_string())),
        #[cfg(not(feature = "hip"))]
        Kind::Hip => Err(DeviceError::new("this build has no HIP backend (feature `hip` is off)")),
    }
}

/// Free and total bytes, the name the model uses.
pub fn mem_get_info() -> Result<(usize, usize)> {
    match active() {
        Kind::Cpu => cpu_mem(),
        #[cfg(feature = "hip")]
        Kind::Hip => malleus_hip::mem_get_info().map_err(|e| DeviceError::new(e.to_string())),
        #[cfg(not(feature = "hip"))]
        Kind::Hip => Err(DeviceError::new("this build has no HIP backend (feature `hip` is off)")),
    }
}

fn cpu_mem() -> Result<(usize, usize)> {
    let text = std::fs::read_to_string("/proc/meminfo")
        .map_err(|e| DeviceError::new(format!("cpu: reading /proc/meminfo: {e}")))?;
    let mut free = None;
    let mut total = None;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let Some(key) = it.next() else { continue };
        let Some(kb) = it.next().and_then(|v| v.parse::<usize>().ok()) else {
            continue;
        };
        match key {
            "MemAvailable:" => free = Some(kb * 1024),
            "MemTotal:" => total = Some(kb * 1024),
            _ => {}
        }
    }
    match (free, total) {
        (Some(f), Some(t)) => Ok((f, t)),
        _ => Err(DeviceError::new("cpu: /proc/meminfo has no MemAvailable/MemTotal")),
    }
}

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn note_alloc(bytes: usize) {
    let live = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(live, Ordering::Relaxed);
}

fn note_free(bytes: usize) {
    LIVE.fetch_sub(bytes, Ordering::Relaxed);
}

/// Bytes the active backend holds live. On the CPU it is this crate's ledger (one entry per allocation, released
/// when the last view of it dies); on the GPU it is `malleus-hip`'s, because that is where the allocations are —
/// keeping a second, empty counter here made the engine print `0.0 GB live` after loading a 15 GB model.
pub fn device_bytes_live() -> usize {
    match active() {
        #[cfg(feature = "hip")]
        Kind::Hip => malleus_hip::device_bytes_live(),
        _ => LIVE.load(Ordering::Relaxed),
    }
}

pub fn device_bytes_peak() -> usize {
    match active() {
        #[cfg(feature = "hip")]
        Kind::Hip => malleus_hip::device_bytes_peak(),
        _ => PEAK.load(Ordering::Relaxed),
    }
}

pub fn alloc_ledger() -> Vec<(String, u64, u64)> {
    vec![(
        "total".to_string(),
        device_bytes_live() as u64,
        device_bytes_peak() as u64,
    )]
}

pub fn alloc_ledger_bytes() -> u64 {
    device_bytes_live() as u64
}

pub fn print_alloc_ledger(label: &str) {
    eprintln!(
        "alloc ledger ({}): {label}: live {:.2} GB, peak {:.2} GB",
        match active() {
            Kind::Cpu => "cpu",
            Kind::Hip => "hip",
        },
        device_bytes_live() as f64 / 1e9,
        device_bytes_peak() as f64 / 1e9
    );
}

/// Reads the file ahead of the kernels that will use it, when the OS supports it.
pub mod file_hint {
    #[cfg(feature = "hip")]
    pub fn random(f: &std::fs::File) {
        malleus_hip::file_hint::random(f)
    }

    #[cfg(not(feature = "hip"))]
    pub fn random(_f: &std::fs::File) {}

    #[cfg(feature = "hip")]
    pub fn will_need(f: &std::fs::File, offset: u64, len: u64) {
        malleus_hip::file_hint::will_need(f, offset, len)
    }

    #[cfg(not(feature = "hip"))]
    pub fn will_need(_f: &std::fs::File, _offset: u64, _len: u64) {}
}

#[derive(Clone, Copy, Debug)]
pub enum Arg {
    Ptr(u64),
    I32(i32),
    U32(u32),
    F32(f32),
    U64(u64),
}

impl From<&DeviceBuffer> for Arg {
    fn from(b: &DeviceBuffer) -> Self {
        Arg::Ptr(b.addr())
    }
}
impl From<&mut DeviceBuffer> for Arg {
    fn from(b: &mut DeviceBuffer) -> Self {
        Arg::Ptr(b.addr())
    }
}
impl From<i32> for Arg {
    fn from(v: i32) -> Self {
        Arg::I32(v)
    }
}
impl From<u32> for Arg {
    fn from(v: u32) -> Self {
        Arg::U32(v)
    }
}
impl From<f32> for Arg {
    fn from(v: f32) -> Self {
        Arg::F32(v)
    }
}
impl From<usize> for Arg {
    fn from(v: usize) -> Self {
        Arg::I32(i32::try_from(v).expect("kernel int arg overflow"))
    }
}

enum Buf {
    Cpu(cpu::Buf),
    #[cfg(feature = "hip")]
    Hip(malleus_hip::DeviceBuffer),
}

/// Untyped buffer of the active backend. `addr()` is what a kernel argument carries.
pub struct DeviceBuffer {
    inner: Buf,
    bytes: usize,
}

// SAFETY: both backends own their allocation; the CPU one is plain host memory.
unsafe impl Send for DeviceBuffer {}
// SAFETY: see above.
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        match active() {
            Kind::Cpu => Ok(DeviceBuffer {
                inner: Buf::Cpu(cpu::Buf::alloc(bytes)?),
                bytes,
            }),
            #[cfg(feature = "hip")]
            Kind::Hip => Ok(DeviceBuffer {
                inner: Buf::Hip(malleus_hip::DeviceBuffer::alloc(bytes).map_err(|e| DeviceError::new(e.to_string()))?),
                bytes,
            }),
            #[cfg(not(feature = "hip"))]
            Kind::Hip => Err(DeviceError::new("this build has no HIP backend (feature `hip` is off)")),
        }
    }

    pub fn zeroed(bytes: usize) -> Result<Self> {
        let b = Self::alloc(bytes)?;
        b.memset(0, &Stream::null())?;
        Stream::null().synchronize()?;
        Ok(b)
    }

    pub fn from_slice<T: Copy>(data: &[T]) -> Result<Self> {
        let mut b = Self::alloc(std::mem::size_of_val(data))?;
        b.upload(data)?;
        Ok(b)
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn addr(&self) -> u64 {
        match &self.inner {
            Buf::Cpu(b) => b.addr(),
            #[cfg(feature = "hip")]
            Buf::Hip(b) => b.addr(),
        }
    }

    pub fn upload<T: Copy>(&mut self, data: &[T]) -> Result<()> {
        self.upload_at(0, data)
    }

    pub fn upload_at<T: Copy>(&mut self, offset: usize, data: &[T]) -> Result<()> {
        let n = std::mem::size_of_val(data);
        assert!(offset + n <= self.bytes, "upload out of bounds");
        match &mut self.inner {
            Buf::Cpu(b) => {
                // SAFETY: the window is live and the bounds are checked above.
                unsafe {
                    b.as_mut_slice()
                        .as_mut_ptr()
                        .add(offset)
                        .copy_from(data.as_ptr().cast(), n)
                };
                Ok(())
            }
            #[cfg(feature = "hip")]
            Buf::Hip(b) => b.upload_at(offset, data).map_err(|e| DeviceError::new(e.to_string())),
        }
    }

    pub fn download<T: Copy + Default>(&self, n: usize) -> Result<Vec<T>> {
        self.download_at(0, n)
    }

    pub fn download_at<T: Copy + Default>(&self, offset: usize, n: usize) -> Result<Vec<T>> {
        let bytes = n * std::mem::size_of::<T>();
        assert!(offset + bytes <= self.bytes, "download out of bounds");
        let mut v = vec![T::default(); n];
        match &self.inner {
            Buf::Cpu(b) => {
                // SAFETY: the window is live and the bounds are checked above.
                unsafe {
                    std::ptr::copy_nonoverlapping(b.as_slice().as_ptr().add(offset), v.as_mut_ptr().cast(), bytes)
                };
                Ok(v)
            }
            #[cfg(feature = "hip")]
            Buf::Hip(b) => b.download_at(offset, n).map_err(|e| DeviceError::new(e.to_string())),
        }
    }

    pub fn copy_from(
        &mut self,
        dst_off: usize,
        src: &DeviceBuffer,
        src_off: usize,
        bytes: usize,
        s: &Stream,
    ) -> Result<()> {
        self.copy_from_shared(dst_off, src, src_off, bytes, s)
    }

    pub fn copy_from_shared(
        &self,
        dst_off: usize,
        src: &DeviceBuffer,
        src_off: usize,
        bytes: usize,
        _st: &Stream,
    ) -> Result<()> {
        assert!(
            dst_off + bytes <= self.bytes && src_off + bytes <= src.bytes,
            "d2d out of bounds"
        );
        match (&self.inner, &src.inner) {
            (Buf::Cpu(d), Buf::Cpu(s)) => {
                // SAFETY: both windows are live and the bounds are checked above.
                unsafe {
                    std::ptr::copy(
                        s.as_slice().as_ptr().add(src_off),
                        d.as_mut_slice().as_mut_ptr().add(dst_off),
                        bytes,
                    )
                };
                Ok(())
            }
            #[cfg(feature = "hip")]
            (Buf::Hip(d), Buf::Hip(src_hip)) => d
                .copy_from_shared(dst_off, src_hip, src_off, bytes, _st.hip()?)
                .map_err(|e| DeviceError::new(e.to_string())),
            #[cfg(feature = "hip")]
            _ => Err(DeviceError::new("copy between buffers of two backends")),
        }
    }

    pub fn memset(&self, v: u8, s: &Stream) -> Result<()> {
        self.memset_prefix(v, self.bytes, s)
    }

    pub fn memset_prefix(&self, v: u8, bytes: usize, _st: &Stream) -> Result<()> {
        assert!(bytes <= self.bytes, "memset out of bounds");
        match &self.inner {
            Buf::Cpu(b) => {
                // SAFETY: the window is live and the bounds are checked above.
                unsafe { std::ptr::write_bytes(b.as_mut_slice().as_mut_ptr(), v, bytes) };
                Ok(())
            }
            #[cfg(feature = "hip")]
            Buf::Hip(b) => b
                .memset_prefix(v, bytes, _st.hip()?)
                .map_err(|e| DeviceError::new(e.to_string())),
        }
    }

    /// Windows `(offset, len)` that share this allocation: it lives until the last one is dropped.
    pub fn into_views(self, parts: &[(usize, usize)]) -> Vec<DeviceBuffer> {
        let this = std::mem::ManuallyDrop::new(self);
        // SAFETY: `this` is forgotten below, so the moved field is neither dropped twice nor read again.
        let inner = unsafe { std::ptr::read(&this.inner) };
        match inner {
            Buf::Cpu(b) => {
                let alloc = b.alloc_arc();
                parts
                    .iter()
                    .map(|&(off, len)| {
                        assert!(off + len <= b.len(), "view out of the buffer");
                        DeviceBuffer {
                            inner: Buf::Cpu(cpu::Buf::view(alloc.clone(), off, len).expect("view checked")),
                            bytes: len,
                        }
                    })
                    .collect()
            }
            #[cfg(feature = "hip")]
            Buf::Hip(b) => b
                .into_views(parts)
                .into_iter()
                .map(|v| {
                    let bytes = v.len();
                    DeviceBuffer {
                        inner: Buf::Hip(v),
                        bytes,
                    }
                })
                .collect(),
        }
    }
}

// The ledger is kept per allocation (`cpu::Alloc`), so a buffer and its views are one entry, not many.

/// Host memory mapped for a copy, when the backend has it.
pub struct PinnedBuffer {
    inner: Pinned,
}

enum Pinned {
    Cpu(Vec<u8>),
    #[cfg(feature = "hip")]
    Hip(malleus_hip::PinnedBuffer),
}

impl PinnedBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        match active() {
            Kind::Cpu => Ok(PinnedBuffer {
                inner: Pinned::Cpu(vec![0u8; bytes]),
            }),
            #[cfg(feature = "hip")]
            Kind::Hip => Ok(PinnedBuffer {
                inner: Pinned::Hip(
                    malleus_hip::PinnedBuffer::alloc(bytes).map_err(|e| DeviceError::new(e.to_string()))?,
                ),
            }),
            #[cfg(not(feature = "hip"))]
            Kind::Hip => Err(DeviceError::new("this build has no HIP backend (feature `hip` is off)")),
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match &mut self.inner {
            Pinned::Cpu(v) => v,
            #[cfg(feature = "hip")]
            Pinned::Hip(p) => p.as_mut_slice(),
        }
    }

    /// Copies `len` bytes of this host buffer into `dst` at `dst_off`. The destination is a device buffer, which
    /// is why it is a mutable reference: a host-to-device copy writes it (the #177 class of mismatch — a call that
    /// does not line up with the backend's signature — has to be a compile error here, not a copy in the wrong
    /// direction).
    pub fn copy_to(&self, len: usize, dst: &mut DeviceBuffer, dst_off: usize) -> Result<()> {
        match (&self.inner, &mut dst.inner) {
            (Pinned::Cpu(v), Buf::Cpu(b)) => {
                assert!(dst_off + len <= b.len() && len <= v.len(), "pinned copy out of bounds");
                // SAFETY: both windows are live and the bounds are checked above.
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), b.as_mut_slice().as_mut_ptr().add(dst_off), len) };
                Ok(())
            }
            #[cfg(feature = "hip")]
            (Pinned::Hip(p), Buf::Hip(b)) => p.copy_to(len, b, dst_off).map_err(|e| DeviceError::new(e.to_string())),
            #[cfg(feature = "hip")]
            _ => Err(DeviceError::new("pinned copy between two backends")),
        }
    }
}

enum St {
    Cpu,
    #[cfg(feature = "hip")]
    Hip(malleus_hip::Stream),
}

pub struct Stream {
    inner: St,
}

impl Stream {
    pub fn new() -> Result<Self> {
        match active() {
            Kind::Cpu => Ok(Stream { inner: St::Cpu }),
            #[cfg(feature = "hip")]
            Kind::Hip => Ok(Stream {
                inner: St::Hip(malleus_hip::Stream::new().map_err(|e| DeviceError::new(e.to_string()))?),
            }),
            #[cfg(not(feature = "hip"))]
            Kind::Hip => Err(DeviceError::new("this build has no HIP backend (feature `hip` is off)")),
        }
    }

    /// The backend's default stream. On the CPU it is the same as `new`: everything is in order.
    pub fn null() -> Self {
        match active() {
            Kind::Cpu => Stream { inner: St::Cpu },
            #[cfg(feature = "hip")]
            Kind::Hip => Stream {
                inner: St::Hip(malleus_hip::Stream::null()),
            },
            #[cfg(not(feature = "hip"))]
            Kind::Hip => Stream { inner: St::Cpu },
        }
    }

    pub fn synchronize(&self) -> Result<()> {
        match &self.inner {
            St::Cpu => Ok(()),
            #[cfg(feature = "hip")]
            St::Hip(s) => s.synchronize().map_err(|e| DeviceError::new(e.to_string())),
        }
    }

    pub fn begin_capture(&self) -> Result<()> {
        match &self.inner {
            St::Cpu => Err(DeviceError::new(
                "cpu: graph capture is not supported (launches are already in order)",
            )),
            #[cfg(feature = "hip")]
            St::Hip(s) => s.begin_capture().map_err(|e| DeviceError::new(e.to_string())),
        }
    }

    pub fn end_capture(&self) -> Result<Graph> {
        match &self.inner {
            St::Cpu => Err(DeviceError::new("cpu: graph capture is not supported")),
            #[cfg(feature = "hip")]
            St::Hip(s) => Ok(Graph {
                hip: s.end_capture().map_err(|e| DeviceError::new(e.to_string()))?,
            }),
        }
    }

    pub fn is_capturing(&self) -> Result<bool> {
        match &self.inner {
            St::Cpu => Ok(false),
            #[cfg(feature = "hip")]
            St::Hip(s) => s.is_capturing().map_err(|e| DeviceError::new(e.to_string())),
        }
    }

    #[cfg(feature = "hip")]
    fn hip(&self) -> Result<&malleus_hip::Stream> {
        match &self.inner {
            St::Hip(s) => Ok(s),
            St::Cpu => Err(DeviceError::new("a CPU stream reached the HIP backend")),
        }
    }
}

pub struct Graph {
    #[cfg(feature = "hip")]
    hip: malleus_hip::Graph,
}

impl Graph {
    pub fn instantiate(&self) -> Result<GraphExec> {
        #[cfg(feature = "hip")]
        let out = Ok(GraphExec {
            hip: self.hip.instantiate().map_err(|e| DeviceError::new(e.to_string()))?,
        });
        #[cfg(not(feature = "hip"))]
        let out = Err(DeviceError::new("this build has no HIP backend (feature `hip` is off)"));
        out
    }
}

pub struct GraphExec {
    #[cfg(feature = "hip")]
    hip: malleus_hip::GraphExec,
}

impl GraphExec {
    pub fn launch(&self, _s: &Stream) -> Result<()> {
        #[cfg(feature = "hip")]
        let out = self
            .hip
            .launch(&malleus_hip::Stream::null())
            .map_err(|e| DeviceError::new(e.to_string()));
        #[cfg(not(feature = "hip"))]
        let out = Err(DeviceError::new("this build has no HIP backend (feature `hip` is off)"));
        out
    }

    pub fn update(&self, _g: &Graph) -> Result<bool> {
        #[cfg(feature = "hip")]
        let out = Ok(false);
        #[cfg(not(feature = "hip"))]
        let out = Err(DeviceError::new("this build has no HIP backend (feature `hip` is off)"));
        out
    }
}

enum Ev {
    Cpu(std::sync::Mutex<Option<Instant>>),
    #[cfg(feature = "hip")]
    Hip(malleus_hip::Event),
}

pub struct Event {
    inner: Ev,
}

impl Event {
    pub fn new() -> Result<Self> {
        match active() {
            Kind::Cpu => Ok(Event {
                inner: Ev::Cpu(std::sync::Mutex::new(None)),
            }),
            #[cfg(feature = "hip")]
            Kind::Hip => Ok(Event {
                inner: Ev::Hip(malleus_hip::Event::new().map_err(|e| DeviceError::new(e.to_string()))?),
            }),
            #[cfg(not(feature = "hip"))]
            Kind::Hip => Err(DeviceError::new("this build has no HIP backend (feature `hip` is off)")),
        }
    }

    pub fn record(&self, _s: &Stream) -> Result<()> {
        match &self.inner {
            Ev::Cpu(t) => {
                *t.lock().unwrap() = Some(Instant::now());
                Ok(())
            }
            #[cfg(feature = "hip")]
            Ev::Hip(e) => e
                .record(&malleus_hip::Stream::null())
                .map_err(|e| DeviceError::new(e.to_string())),
        }
    }

    pub fn elapsed_ms(&self, start: &Event) -> Result<f32> {
        match (&self.inner, &start.inner) {
            (Ev::Cpu(end), Ev::Cpu(start)) => {
                let (a, b) = (start.lock().unwrap(), end.lock().unwrap());
                match (*a, *b) {
                    (Some(a), Some(b)) => Ok((b - a).as_secs_f64() as f32 * 1e3),
                    _ => Err(DeviceError::new("cpu: event used before record")),
                }
            }
            #[cfg(feature = "hip")]
            (Ev::Hip(e), Ev::Hip(s)) => e.elapsed_ms(s).map_err(|e| DeviceError::new(e.to_string())),
            #[cfg(feature = "hip")]
            _ => Err(DeviceError::new("events of two backends")),
        }
    }
}

/// The CPU backend's kernels and the argument count of their HIP declarations.
pub fn cpu_kernel_arities() -> Vec<(&'static str, usize)> {
    cpu::arities()
}

/// Whether the active backend can run this kernel at all: the registry asks before it inserts a name.
pub fn has_kernel(name: &str) -> bool {
    match active() {
        Kind::Cpu => cpu::lookup(name).is_ok(),
        #[cfg(feature = "hip")]
        Kind::Hip => true,
        #[cfg(not(feature = "hip"))]
        Kind::Hip => false,
    }
}

/// A loaded module: the code object on HIP, the kernel table on the CPU. One process, one backend.
pub struct Module {
    #[allow(dead_code)]
    name: String,
    #[cfg(feature = "hip")]
    hip: Option<std::sync::Arc<malleus_hip::Module>>,
}

pub struct Kernel {
    name: String,
    #[cfg(feature = "hip")]
    hip: Option<malleus_hip::Kernel>,
}

impl fmt::Debug for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Kernel({})", self.name)
    }
}

/// The two `Arg` enums carry the same values; a kernel argument crosses the boundary here and nowhere else.
#[cfg(feature = "hip")]
fn to_hip(a: Arg) -> malleus_hip::Arg {
    match a {
        Arg::Ptr(p) => malleus_hip::Arg::Ptr(p),
        Arg::I32(v) => malleus_hip::Arg::I32(v),
        Arg::U32(v) => malleus_hip::Arg::U32(v),
        Arg::F32(v) => malleus_hip::Arg::F32(v),
        Arg::U64(v) => malleus_hip::Arg::U64(v),
    }
}

impl Module {
    pub fn load(image: &[u8]) -> Result<Module> {
        #[cfg(feature = "hip")]
        if active() == Kind::Hip {
            let m = malleus_hip::Module::load(image).map_err(|e| DeviceError::new(e.to_string()))?;
            return Ok(Module {
                name: "hip".to_string(),
                hip: Some(m),
            });
        }
        let _ = image;
        Ok(Module {
            name: "cpu".to_string(),
            #[cfg(feature = "hip")]
            hip: None,
        })
    }

    pub fn function(&self, name: &str) -> Result<Kernel> {
        #[cfg(feature = "hip")]
        if let Some(m) = &self.hip {
            let k = m.function(name).map_err(|e| DeviceError::new(e.to_string()))?;
            return Ok(Kernel {
                name: name.to_string(),
                hip: Some(k),
            });
        }
        // On the CPU the lookup fails early: an unknown name is a build mistake, not a runtime condition.
        cpu::lookup(name)?;
        Ok(Kernel {
            name: name.to_string(),
            #[cfg(feature = "hip")]
            hip: None,
        })
    }
}

impl Kernel {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Launches the kernel. On the CPU this is a synchronous call into the dispatcher, and every argument is
    /// checked against the signature before anything runs.
    pub fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        s: &Stream,
        args: &[Arg],
    ) -> Result<()> {
        #[cfg(feature = "hip")]
        if let Some(k) = &self.hip {
            let hips: Vec<malleus_hip::Arg> = args.iter().copied().map(to_hip).collect();
            return k
                .launch(grid, block, shared, s.hip()?, &hips)
                .map_err(|e| DeviceError::new(e.to_string()));
        }
        let _ = (grid, block, shared, s);
        cpu::launch(&self.name, grid, args)
    }
}
