//! The kernels of the hyper-connection family (Qwen4-35B-A3B, Qwen3.8-Flash-Next) that its decode launches, and the
//! routed-expert path it shares with the other MoE families: hyper-connection mix and injection, PLE, the QSA
//! indexer's per-step bookkeeping, the router and the per-pair expert GEMVs, and the MLS4 decode GEMV for more than
//! one row (the streams of a hyper-connection go through it as T = C rows).
//!
//! Each function states the HIP declaration it stands for (`qwen4.hip`, `quant.hip`) and computes the same thing in
//! the same precision steps where they change the result: the bf16 stream state is rounded where the GPU stores it,
//! activations staged as fp16 by a GPU kernel are rounded to fp16 here too. The order of the sums is not the GPU's,
//! so the results agree to rounding, not bit for bit.
//!
//! Buffers are read and written through [`P`], a bounds-checked raw pointer: several of these kernels receive the
//! same buffer twice (`ple_gate_norm` reads `key` and writes `n` into one), and a pointer has no aliasing contract to
//! break where a `&`/`&mut` slice pair would.

// The loops index by position on purpose: they spell out the HIP definitions they stand for.
#![allow(clippy::needless_range_loop)]

use rayon::prelude::*;

use super::{Act, Args, dot_mls4, dot_mls4_n, f16_round, pool, window};
use crate::{DeviceError, Result};

/// A typed window of a live allocation, read and written by index.
#[derive(Clone, Copy)]
pub(super) struct P<T> {
    p: *mut T,
    n: usize,
}

// SAFETY: the windows are host memory kept alive by the `Buf` the caller holds for the duration of the kernel, and
// the kernels below partition their writes so that no two workers write the same element.
unsafe impl<T> Send for P<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for P<T> {}

impl<T: Copy> P<T> {
    #[inline(always)]
    fn at(&self, i: usize) -> T {
        assert!(i < self.n, "index {i} past a window of {}", self.n);
        // SAFETY: inside the window, which is live and aligned for T (checked in `view`).
        unsafe { self.p.add(i).read() }
    }

    #[inline(always)]
    fn put(&self, i: usize, v: T) {
        assert!(i < self.n, "index {i} past a window of {}", self.n);
        // SAFETY: as `at`.
        unsafe { self.p.add(i).write(v) }
    }

    /// A shared slice of `[from, from + len)`, for the read-only operands of the hot loops (weights, inputs that are
    /// never an output of the same launch).
    #[inline(always)]
    fn slice(&self, from: usize, len: usize) -> &[T] {
        assert!(from + len <= self.n, "range {from}+{len} past a window of {}", self.n);
        // SAFETY: inside the live window; the callers only take slices of operands this launch does not write.
        unsafe { std::slice::from_raw_parts(self.p.add(from), len) }
    }
}

/// Resolves pointer argument `addr` to a window of `n` elements of T, keeping the allocation alive in `keep`.
fn view<T>(keep: &mut Vec<super::Buf>, addr: u64, n: usize, what: &str) -> Result<P<T>> {
    let bytes = n * std::mem::size_of::<T>();
    let b = window(addr, bytes.max(1), what)?;
    if !(b.addr() as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return Err(DeviceError::new(format!(
            "{what}: pointer 0x{addr:x} is not aligned for its type"
        )));
    }
    let p = P {
        p: b.addr() as *mut T,
        n,
    };
    keep.push(b);
    Ok(p)
}

/// The same, or None for a null pointer (an optional argument).
fn view_opt<T>(keep: &mut Vec<super::Buf>, addr: u64, n: usize, what: &str) -> Result<Option<P<T>>> {
    if addr == 0 {
        Ok(None)
    } else {
        view(keep, addr, n, what).map(Some)
    }
}

#[inline(always)]
fn bf(v: u16) -> f32 {
    f32::from_bits(u32::from(v) << 16)
}

/// fp32 -> bf16, round to nearest even (`f2bf` in qwen4.hip).
#[inline(always)]
fn to_bf(f: f32) -> u16 {
    let u = f.to_bits();
    (u.wrapping_add(0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

/// The stream state is bf16: a sum written to it is rounded once and the rounded value is what goes on.
#[inline(always)]
fn rnd_bf(v: f32) -> f32 {
    bf(to_bf(v))
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// In-place 128-point Walsh-Hadamard transform, natural order, times 1/sqrt(128) (`fwht128`, `wave_fwht`).
fn fwht128(v: &mut [f32]) {
    debug_assert_eq!(v.len(), 128);
    let mut h = 1;
    while h < 128 {
        for i in 0..128 {
            if i & h == 0 {
                let (a, b) = (v[i], v[i + h]);
                v[i] = a + b;
                v[i + h] = a - b;
            }
        }
        h <<= 1;
    }
    for x in v.iter_mut() {
        *x *= 0.088_388_35;
    }
}

fn i(a: &mut Args, what: &str) -> Result<usize> {
    Ok(a.i32(what)?.max(0) as usize)
}

// ----------------------------------------------------------------------------------------------------------------
// Element-wise stream kernels.

/// `void hc_expand_bf(bf16_t* x, const float* e, int T, int C, int H)`: the embedding copied to every stream.
pub(super) fn hc_expand_bf(a: &mut Args) -> Result<()> {
    let (x, e) = (a.u64("x")?, a.u64("e")?);
    let (t, c, h) = (i(a, "T")?, i(a, "C")?, i(a, "H")?);
    a.done()?;
    let mut k = Vec::new();
    let x = view::<u16>(&mut k, x, t * c * h, "kernel `hc_expand_bf`, argument 0 (x)")?;
    let e = view::<f32>(&mut k, e, t * h, "kernel `hc_expand_bf`, argument 1 (e)")?;
    for idx in 0..t * c * h {
        x.put(idx, to_bf(e.at((idx / (c * h)) * h + idx % h)));
    }
    Ok(())
}

/// `void hc_bcast_add(bf16_t* x, const float* b, const float* e, int T, int C, int H)`: x = b + e on every stream.
pub(super) fn hc_bcast_add(a: &mut Args) -> Result<()> {
    let (x, b, e) = (a.u64("x")?, a.u64("b")?, a.u64("e")?);
    let (t, c, h) = (i(a, "T")?, i(a, "C")?, i(a, "H")?);
    a.done()?;
    let mut k = Vec::new();
    let x = view::<u16>(&mut k, x, t * c * h, "kernel `hc_bcast_add`, argument 0 (x)")?;
    let b = view::<f32>(&mut k, b, t * c * h, "kernel `hc_bcast_add`, argument 1 (b)")?;
    let e = view::<f32>(&mut k, e, t * h, "kernel `hc_bcast_add`, argument 2 (e)")?;
    for idx in 0..t * c * h {
        x.put(idx, to_bf(b.at(idx) + e.at((idx / (c * h)) * h + idx % h)));
    }
    Ok(())
}

/// `void hc_to_f32(float* dst, const bf16_t* x, int n)`.
pub(super) fn hc_to_f32(a: &mut Args) -> Result<()> {
    let (d, x) = (a.u64("dst")?, a.u64("x")?);
    let n = i(a, "n")?;
    a.done()?;
    let mut k = Vec::new();
    let d = view::<f32>(&mut k, d, n, "kernel `hc_to_f32`, argument 0 (dst)")?;
    let x = view::<u16>(&mut k, x, n, "kernel `hc_to_f32`, argument 1 (x)")?;
    for idx in 0..n {
        d.put(idx, bf(x.at(idx)));
    }
    Ok(())
}

/// `void copy_f32(float* dst, const float* src, int n)`.
pub(super) fn copy_f32(a: &mut Args) -> Result<()> {
    let (d, s) = (a.u64("dst")?, a.u64("src")?);
    let n = i(a, "n")?;
    a.done()?;
    let mut k = Vec::new();
    let d = view::<f32>(&mut k, d, n, "kernel `copy_f32`, argument 0 (dst)")?;
    let s = view::<f32>(&mut k, s, n, "kernel `copy_f32`, argument 1 (src)")?;
    for idx in 0..n {
        d.put(idx, s.at(idx));
    }
    Ok(())
}

/// `void hc_inject(bf16_t* x, const float* o, const float* inj, int T, int C, int H)`: x[t, s, j] += o[t, j] inj[t, s].
pub(super) fn hc_inject(a: &mut Args) -> Result<()> {
    let (x, o, inj) = (a.u64("x")?, a.u64("o")?, a.u64("inj")?);
    let (t, c, h) = (i(a, "T")?, i(a, "C")?, i(a, "H")?);
    a.done()?;
    let mut k = Vec::new();
    let x = view::<u16>(&mut k, x, t * c * h, "kernel `hc_inject`, argument 0 (x)")?;
    let o = view::<f32>(&mut k, o, t * h, "kernel `hc_inject`, argument 1 (o)")?;
    let inj = view::<f32>(&mut k, inj, t * c, "kernel `hc_inject`, argument 2 (inj)")?;
    for idx in 0..t * c * h {
        let (j, ts) = (idx % h, idx / h);
        x.put(idx, to_bf(bf(x.at(idx)) + o.at((ts / c) * h + j) * inj.at(ts)));
    }
    Ok(())
}

/// `void hc_norm(float* out, const bf16_t* x, const bf16_t* w, int C, int H, float eps)`: per-stream RMSNorm times
/// (1 + w), one row r = t C + s per grid block.
pub(super) fn hc_norm(a: &mut Args) -> Result<()> {
    let rows = a.rows();
    let (out, x, w) = (a.u64("out")?, a.u64("x")?, a.u64("w")?);
    let (c, h) = (i(a, "C")?, i(a, "H")?);
    let eps = a.f32("eps")?;
    a.done()?;
    let mut k = Vec::new();
    let out = view::<f32>(&mut k, out, rows * h, "kernel `hc_norm`, argument 0 (out)")?;
    let x = view::<u16>(&mut k, x, rows * h, "kernel `hc_norm`, argument 1 (x)")?;
    let w = view::<u16>(&mut k, w, c * h, "kernel `hc_norm`, argument 2 (w)")?;
    for r in 0..rows {
        let ss: f32 = (0..h).map(|j| bf(x.at(r * h + j)).powi(2)).sum();
        let inv = 1.0 / (ss / h as f32 + eps).sqrt();
        for j in 0..h {
            out.put(r * h + j, bf(x.at(r * h + j)) * inv * (bf(w.at((r % c) * h + j)) + 1.0));
        }
    }
    Ok(())
}

/// `void hc_inject_norm(float* out, bf16_t* x, const float* o, const float* inj, const bf16_t* w, int C, int H,
/// float eps)`: x += o inj (stored), then out = norm(x) (1 + w). One row per grid block.
pub(super) fn hc_inject_norm(a: &mut Args) -> Result<()> {
    let rows = a.rows();
    let (out, x, o, inj, w) = (a.u64("out")?, a.u64("x")?, a.u64("o")?, a.u64("inj")?, a.u64("w")?);
    let (c, h) = (i(a, "C")?, i(a, "H")?);
    let eps = a.f32("eps")?;
    a.done()?;
    let mut k = Vec::new();
    let out = view::<f32>(&mut k, out, rows * h, "kernel `hc_inject_norm`, argument 0 (out)")?;
    let x = view::<u16>(&mut k, x, rows * h, "kernel `hc_inject_norm`, argument 1 (x)")?;
    let o = view::<f32>(
        &mut k,
        o,
        rows.div_ceil(c.max(1)) * h,
        "kernel `hc_inject_norm`, argument 2 (o)",
    )?;
    let inj = view::<f32>(&mut k, inj, rows, "kernel `hc_inject_norm`, argument 3 (inj)")?;
    let w = view::<u16>(&mut k, w, c * h, "kernel `hc_inject_norm`, argument 4 (w)")?;
    let row = |r: usize| {
        let (s, t) = (r % c, r / c);
        let f = inj.at(r);
        let mut ss = 0f32;
        for j in 0..h {
            let v = rnd_bf(bf(x.at(r * h + j)) + o.at(t * h + j) * f);
            x.put(r * h + j, to_bf(v));
            ss += v * v;
        }
        let inv = 1.0 / (ss / h as f32 + eps).sqrt();
        for j in 0..h {
            out.put(r * h + j, bf(x.at(r * h + j)) * inv * (bf(w.at(s * h + j)) + 1.0));
        }
    };
    // Rows are independent (each reads and writes its own row of x and out).
    pool().install(|| (0..rows).into_par_iter().for_each(row));
    Ok(())
}

/// `void hc_gate(float* a, float* inj, const float* d, int T, int R, int RP, int C, int S)`: d = the sum of S split
/// partials; a = silu(d / C) for j < R (0 up to RP), inj[t, s] = 2 sigmoid(d[t, R + s] / C) when inj is given.
pub(super) fn hc_gate(a: &mut Args) -> Result<()> {
    let (ga, inj, d) = (a.u64("a")?, a.u64("inj")?, a.u64("d")?);
    let (t, r, rp, c, s) = (i(a, "T")?, i(a, "R")?, i(a, "RP")?, i(a, "C")?, i(a, "S")?);
    a.done()?;
    let mut k = Vec::new();
    let ga = view::<f32>(&mut k, ga, t * rp, "kernel `hc_gate`, argument 0 (a)")?;
    let inj = view_opt::<f32>(&mut k, inj, t * c, "kernel `hc_gate`, argument 1 (inj)")?;
    let d = view::<f32>(&mut k, d, s * t * rp, "kernel `hc_gate`, argument 2 (d)")?;
    for idx in 0..t * rp {
        let (tt, j) = (idx / rp, idx % rp);
        let dv: f32 = (0..s).map(|p| d.at(p * t * rp + idx)).sum();
        let v = dv / c as f32;
        ga.put(idx, if j < r { silu(v) } else { 0.0 });
        if let Some(inj) = inj
            && j >= r
            && j < r + c
        {
            inj.put(tt * c + j - r, 2.0 * sigmoid(v));
        }
    }
    Ok(())
}

/// `void hc_gate_w(float* a, float* inj, const float* d, int T, int R, int RP, int C, int DP)`: hc_gate on an unsplit
/// down output of DP <= RP columns.
pub(super) fn hc_gate_w(a: &mut Args) -> Result<()> {
    let (ga, inj, d) = (a.u64("a")?, a.u64("inj")?, a.u64("d")?);
    let (t, r, rp, c, dp) = (i(a, "T")?, i(a, "R")?, i(a, "RP")?, i(a, "C")?, i(a, "DP")?);
    a.done()?;
    let mut k = Vec::new();
    let ga = view::<f32>(&mut k, ga, t * rp, "kernel `hc_gate_w`, argument 0 (a)")?;
    let inj = view_opt::<f32>(&mut k, inj, t * c, "kernel `hc_gate_w`, argument 1 (inj)")?;
    let d = view::<f32>(&mut k, d, t * dp, "kernel `hc_gate_w`, argument 2 (d)")?;
    for idx in 0..t * rp {
        let (tt, j) = (idx / rp, idx % rp);
        let v = if j < dp { d.at(tt * dp + j) / c as f32 } else { 0.0 };
        ga.put(idx, if j < r { silu(v) } else { 0.0 });
        if let Some(inj) = inj
            && j >= r
            && j < r + c
        {
            inj.put(tt * c + j - r, 2.0 * sigmoid(v));
        }
    }
    Ok(())
}

/// `void hc_mix(float* mixed, const float* u, const float* xn, int T, int C, int H, int inter)`:
/// mixed[t, j] = mean_s sigmoid(u[t, s, j]) xn[t, s, j]; u's columns are j C + s when `inter`.
pub(super) fn hc_mix(a: &mut Args) -> Result<()> {
    let (m, u, xn) = (a.u64("mixed")?, a.u64("u")?, a.u64("xn")?);
    let (t, c, h) = (i(a, "T")?, i(a, "C")?, i(a, "H")?);
    let inter = a.i32("inter")? != 0;
    a.done()?;
    let mut k = Vec::new();
    let m = view::<f32>(&mut k, m, t * h, "kernel `hc_mix`, argument 0 (mixed)")?;
    let u = view::<f32>(&mut k, u, t * c * h, "kernel `hc_mix`, argument 1 (u)")?;
    let xn = view::<f32>(&mut k, xn, t * c * h, "kernel `hc_mix`, argument 2 (xn)")?;
    pool().install(|| {
        (0..t * h).into_par_iter().with_min_len(256).for_each(|idx| {
            let (tt, j) = (idx / h, idx % h);
            let b = tt * c * h + j;
            let mut acc = 0f32;
            for s in 0..c {
                let uv = if inter {
                    u.at(tt * c * h + j * c + s)
                } else {
                    u.at(b + s * h)
                };
                acc += sigmoid(uv) * xn.at(b + s * h);
            }
            m.put(idx, acc / c as f32);
        })
    });
    Ok(())
}

/// `void hc_gate_dec(float* ar, float* inj, const float* part, int T, int R, int RP, int C, int S,
/// const int8_t* signs)`: d = sum of S partials; ar = the rotation of a (silu(d / C) for j < R, else 0) per 128-chunk;
/// inj[t, s] = 2 sigmoid(d[R + s] / C) when given.
pub(super) fn hc_gate_dec(a: &mut Args) -> Result<()> {
    let (ar, inj, part) = (a.u64("ar")?, a.u64("inj")?, a.u64("part")?);
    let (t, r, rp, c, s) = (i(a, "T")?, i(a, "R")?, i(a, "RP")?, i(a, "C")?, i(a, "S")?);
    let signs = a.u64("signs")?;
    a.done()?;
    let mut k = Vec::new();
    let ar = view::<f32>(&mut k, ar, t * rp, "kernel `hc_gate_dec`, argument 0 (ar)")?;
    let inj = view_opt::<f32>(&mut k, inj, t * c, "kernel `hc_gate_dec`, argument 1 (inj)")?;
    let part = view::<f32>(&mut k, part, s * t * rp, "kernel `hc_gate_dec`, argument 2 (part)")?;
    let sg = view::<i8>(&mut k, signs, 128, "kernel `hc_gate_dec`, argument 8 (signs)")?;
    let mut buf = [0f32; 128];
    for tt in 0..t {
        for ch in 0..rp / 128 {
            for (ii, slot) in buf.iter_mut().enumerate() {
                let j = ch * 128 + ii;
                let d: f32 = (0..s).map(|p| part.at((p * t + tt) * rp + j)).sum();
                let v = d / c as f32;
                if let Some(inj) = inj
                    && j >= r
                    && j < r + c
                {
                    inj.put(tt * c + j - r, 2.0 * sigmoid(v));
                }
                *slot = if j < r { silu(v) } else { 0.0 } * f32::from(sg.at(ii));
            }
            fwht128(&mut buf);
            for (ii, v) in buf.iter().enumerate() {
                ar.put(tt * rp + ch * 128 + ii, *v);
            }
        }
    }
    Ok(())
}

/// The input of a hyper-connection down: stream s of token a (plus o inj when given, not stored), RMSNorm (1 + w),
/// rotated per 128-chunk and staged in fp16. Returns the staged row and 1 / rms.
#[allow(clippy::too_many_arguments)]
fn hc_stage(
    x: P<u16>,
    o: Option<(P<f32>, P<f32>)>,
    w: P<u16>,
    sg: P<i8>,
    ta: usize,
    s: usize,
    c: usize,
    h: usize,
    eps: f32,
) -> (Vec<f32>, f32) {
    let base = ta * c * h + s * h;
    let v: Vec<f32> = (0..h)
        .map(|kk| {
            let xv = bf(x.at(base + kk));
            match o {
                Some((o, inj)) => rnd_bf(xv + o.at(ta * h + kk) * inj.at(ta * c + s)),
                None => xv,
            }
        })
        .collect();
    let ss: f32 = v.iter().map(|q| q * q).sum();
    let iv = 1.0 / (ss / h as f32 + eps).sqrt();
    let mut out = vec![0f32; h];
    for ch in 0..h / 128 {
        let blk = &mut out[ch * 128..(ch + 1) * 128];
        for (ii, slot) in blk.iter_mut().enumerate() {
            let kk = ch * 128 + ii;
            *slot = v[kk] * iv * (bf(w.at(s * h + kk)) + 1.0) * f32::from(sg.at(ii));
        }
        fwht128(blk);
    }
    for q in out.iter_mut() {
        *q = f16_round(*q);
    }
    (out, iv)
}

/// `void hc_down4_{2,3,4}(float* part, float* inv, const bf16_t* x, const float* o, const float* inj,
/// const bf16_t* w, const uint8_t* q, const _Float16* sc, const int8_t* signs, int T, int R, int RP, int C, int H,
/// float eps)`: split-K by stream of the MLS4 mix_down [RP, C H]: part[s, t, r] for the rows r < R + C that feed the
/// gate (the rest pad RP and are not written); inv[t, s] = 1 / rms of the stream.
pub(super) fn hc_down4(a: &mut Args) -> Result<()> {
    let (part, inv, x, o, inj, w, q, sc, signs) = (
        a.u64("part")?,
        a.u64("inv")?,
        a.u64("x")?,
        a.u64("o")?,
        a.u64("inj")?,
        a.u64("w")?,
        a.u64("q")?,
        a.u64("sc")?,
        a.u64("signs")?,
    );
    let (t, r, rp, c, h) = (i(a, "T")?, i(a, "R")?, i(a, "RP")?, i(a, "C")?, i(a, "H")?);
    let eps = a.f32("eps")?;
    a.done()?;
    let kk = c * h;
    let g = kk / 128;
    let mut k = Vec::new();
    let part = view::<f32>(&mut k, part, c * t * rp, "kernel `hc_down4`, argument 0 (part)")?;
    let inv = view::<f32>(&mut k, inv, t * c, "kernel `hc_down4`, argument 1 (inv)")?;
    let x = view::<u16>(&mut k, x, t * kk, "kernel `hc_down4`, argument 2 (x)")?;
    let o = match view_opt::<f32>(&mut k, o, t * h, "kernel `hc_down4`, argument 3 (o)")? {
        Some(o) => Some((
            o,
            view::<f32>(&mut k, inj, t * c, "kernel `hc_down4`, argument 4 (inj)")?,
        )),
        None => None,
    };
    let w = view::<u16>(&mut k, w, kk, "kernel `hc_down4`, argument 5 (w)")?;
    let q = view::<u8>(&mut k, q, rp * kk / 2, "kernel `hc_down4`, argument 6 (q)")?;
    let sc = view::<u16>(&mut k, sc, rp * g, "kernel `hc_down4`, argument 7 (sc)")?;
    let sg = view::<i8>(&mut k, signs, 128, "kernel `hc_down4`, argument 8 (signs)")?;
    let ru = (r + c).min(rp);
    // Every (stream, token) input first, then one parallel pass over the rows: each row reads its four stream
    // slices once, instead of one parallel region per stream.
    let staged: Vec<(Act, f32)> = pool().install(|| {
        (0..c * t)
            .into_par_iter()
            .map(|i| {
                let (s, ta) = (i / t, i % t);
                let (xs, iv) = hc_stage(x, o, w, sg, ta, s, c, h, eps);
                (Act::new(&xs), iv)
            })
            .collect()
    });
    let mut acts = Vec::with_capacity(c * t);
    for (i, (act, iv)) in staged.into_iter().enumerate() {
        inv.put((i % t) * c + i / t, iv);
        acts.push(act);
    }
    pool().install(|| {
        (0..ru).into_par_iter().for_each(|row| {
            for s in 0..c {
                let rq = q.slice(row * kk / 2 + s * h / 2, h / 2);
                let rs = sc.slice(row * g + s * h / 128, h / 128);
                for ta in 0..t {
                    part.put((s * t + ta) * rp + row, dot_mls4(rq, rs, &acts[s * t + ta], h, h / 128));
                }
            }
        });
    });
    Ok(())
}

/// `void hc_down_fused(float* part, float* inv, const bf16_t* x, const float* o, const float* inj, const bf16_t* w,
/// const int8_t* q, const float* sc, const int8_t* signs, int T, int RP, int C, int H, float eps)`: the same with
/// MLS8 mixers (int8 rows, one f32 scale per row), every row of RP.
pub(super) fn hc_down_fused(a: &mut Args) -> Result<()> {
    let (part, inv, x, o, inj, w, q, sc, signs) = (
        a.u64("part")?,
        a.u64("inv")?,
        a.u64("x")?,
        a.u64("o")?,
        a.u64("inj")?,
        a.u64("w")?,
        a.u64("q")?,
        a.u64("sc")?,
        a.u64("signs")?,
    );
    let (t, rp, c, h) = (i(a, "T")?, i(a, "RP")?, i(a, "C")?, i(a, "H")?);
    let eps = a.f32("eps")?;
    a.done()?;
    let kk = c * h;
    let mut k = Vec::new();
    let part = view::<f32>(&mut k, part, c * t * rp, "kernel `hc_down_fused`, argument 0 (part)")?;
    let inv = view::<f32>(&mut k, inv, t * c, "kernel `hc_down_fused`, argument 1 (inv)")?;
    let x = view::<u16>(&mut k, x, t * kk, "kernel `hc_down_fused`, argument 2 (x)")?;
    let o = match view_opt::<f32>(&mut k, o, t * h, "kernel `hc_down_fused`, argument 3 (o)")? {
        Some(o) => Some((
            o,
            view::<f32>(&mut k, inj, t * c, "kernel `hc_down_fused`, argument 4 (inj)")?,
        )),
        None => None,
    };
    let w = view::<u16>(&mut k, w, kk, "kernel `hc_down_fused`, argument 5 (w)")?;
    let q = view::<i8>(&mut k, q, rp * kk, "kernel `hc_down_fused`, argument 6 (q)")?;
    let sc = view::<f32>(&mut k, sc, rp, "kernel `hc_down_fused`, argument 7 (sc)")?;
    let sg = view::<i8>(&mut k, signs, 128, "kernel `hc_down_fused`, argument 8 (signs)")?;
    for s in 0..c {
        for ta in 0..t {
            let (xs, iv) = hc_stage(x, o, w, sg, ta, s, c, h, eps);
            inv.put(ta * c + s, iv);
            let rows: Vec<f32> = pool().install(|| {
                (0..rp)
                    .into_par_iter()
                    .map(|row| {
                        let qr = q.slice(row * kk + s * h, h);
                        qr.iter().zip(&xs).map(|(&qv, &xv)| f32::from(qv) * xv).sum::<f32>() * sc.at(row)
                    })
                    .collect()
            });
            for (row, v) in rows.into_iter().enumerate() {
                part.put((s * t + ta) * rp + row, v);
            }
        }
    }
    Ok(())
}

/// The epilogue of the hyper-connection up: mixed[t, j] = mean_s sigmoid(u_s) xs inv[t, s] (1 + w[s, j]), with
/// xs = x + o inj_old written back to the streams when o is given.
#[allow(clippy::too_many_arguments)]
fn hc_up_epilogue(
    u: &[f32],
    ta: usize,
    j: usize,
    mixed: P<f32>,
    x: P<u16>,
    o: Option<(P<f32>, P<f32>)>,
    w: P<u16>,
    inv: P<f32>,
    c: usize,
    h: usize,
) {
    let mut m = 0f32;
    for s in 0..c {
        let xi = ta * c * h + s * h + j;
        let xv = match o {
            Some((o, inj)) => rnd_bf(bf(x.at(xi)) + o.at(ta * h + j) * inj.at(ta * c + s)),
            None => bf(x.at(xi)),
        };
        m += sigmoid(u[s]) * xv * inv.at(ta * c + s) * (bf(w.at(s * h + j)) + 1.0);
        if o.is_some() {
            x.put(xi, to_bf(xv));
        }
    }
    mixed.put(ta * h + j, m / c as f32);
}

/// `void hc_up4(float* mixed, bf16_t* x, const float* o, const float* inj_old, const uint8_t* q, const _Float16* sc,
/// const bf16_t* w, const float* inv, const float* ar_in, int T, int R, int RP, int C, int H)`: MLS4 mix_up rows
/// j C + s (reordered by the loader), over the first R rounded up to 128 columns of the rotated gate ar_in [T, RP].
pub(super) fn hc_up4(a: &mut Args) -> Result<()> {
    let (mixed, x, o, inj, q, sc, w, inv, ar) = (
        a.u64("mixed")?,
        a.u64("x")?,
        a.u64("o")?,
        a.u64("inj_old")?,
        a.u64("q")?,
        a.u64("sc")?,
        a.u64("w")?,
        a.u64("inv")?,
        a.u64("ar_in")?,
    );
    let (t, r, rp, c, h) = (i(a, "T")?, i(a, "R")?, i(a, "RP")?, i(a, "C")?, i(a, "H")?);
    a.done()?;
    let g = rp / 128;
    let ku = r.div_ceil(128) * 128;
    let mut k = Vec::new();
    let mixed = view::<f32>(&mut k, mixed, t * h, "kernel `hc_up4`, argument 0 (mixed)")?;
    let x = view::<u16>(&mut k, x, t * c * h, "kernel `hc_up4`, argument 1 (x)")?;
    let o = match view_opt::<f32>(&mut k, o, t * h, "kernel `hc_up4`, argument 2 (o)")? {
        Some(o) => Some((
            o,
            view::<f32>(&mut k, inj, t * c, "kernel `hc_up4`, argument 3 (inj_old)")?,
        )),
        None => None,
    };
    let q = view::<u8>(&mut k, q, h * c * rp / 2, "kernel `hc_up4`, argument 4 (q)")?;
    let sc = view::<u16>(&mut k, sc, h * c * g, "kernel `hc_up4`, argument 5 (sc)")?;
    let w = view::<u16>(&mut k, w, c * h, "kernel `hc_up4`, argument 6 (w)")?;
    let inv = view::<f32>(&mut k, inv, t * c, "kernel `hc_up4`, argument 7 (inv)")?;
    let ar = view::<f32>(&mut k, ar, t * rp, "kernel `hc_up4`, argument 8 (ar_in)")?;
    let acts: Vec<Act> = (0..t).map(|ta| Act::new(ar.slice(ta * rp, ku))).collect();
    pool().install(|| {
        (0..h).into_par_iter().for_each(|j| {
            for (ta, act) in acts.iter().enumerate() {
                let mut u = [0f32; 8];
                for (s, us) in u.iter_mut().enumerate().take(c) {
                    let row = j * c + s;
                    *us = dot_mls4(
                        q.slice(row * rp / 2, ku / 2),
                        sc.slice(row * g, ku / 128),
                        act,
                        ku,
                        ku / 128,
                    );
                }
                hc_up_epilogue(&u, ta, j, mixed, x, o, w, inv, c, h);
            }
        });
    });
    Ok(())
}

/// `void hc_up_fused(float* mixed, bf16_t* x, const float* o, const float* inj_old, float* inj_new, const float* part,
/// const int8_t* q, const float* sc, const bf16_t* w, const float* inv, const int8_t* signs, int T, int R, int RP,
/// int C, int H, const float* ar_in)`: the MLS8 up. The rotated gate is ar_in when given, else it is computed from the
/// C split partials as hc_gate_dec does.
pub(super) fn hc_up_fused(a: &mut Args) -> Result<()> {
    let (mixed, x, o, inj, inj_new, part, q, sc, w, inv, signs) = (
        a.u64("mixed")?,
        a.u64("x")?,
        a.u64("o")?,
        a.u64("inj_old")?,
        a.u64("inj_new")?,
        a.u64("part")?,
        a.u64("q")?,
        a.u64("sc")?,
        a.u64("w")?,
        a.u64("inv")?,
        a.u64("signs")?,
    );
    let (t, r, rp, c, h) = (i(a, "T")?, i(a, "R")?, i(a, "RP")?, i(a, "C")?, i(a, "H")?);
    let ar_in = a.u64("ar_in")?;
    a.done()?;
    let mut k = Vec::new();
    let mixed = view::<f32>(&mut k, mixed, t * h, "kernel `hc_up_fused`, argument 0 (mixed)")?;
    let x = view::<u16>(&mut k, x, t * c * h, "kernel `hc_up_fused`, argument 1 (x)")?;
    let o = match view_opt::<f32>(&mut k, o, t * h, "kernel `hc_up_fused`, argument 2 (o)")? {
        Some(o) => Some((
            o,
            view::<f32>(&mut k, inj, t * c, "kernel `hc_up_fused`, argument 3 (inj_old)")?,
        )),
        None => None,
    };
    let q = view::<i8>(&mut k, q, h * c * rp, "kernel `hc_up_fused`, argument 6 (q)")?;
    let sc = view::<f32>(&mut k, sc, h * c, "kernel `hc_up_fused`, argument 7 (sc)")?;
    let w = view::<u16>(&mut k, w, c * h, "kernel `hc_up_fused`, argument 8 (w)")?;
    let inv = view::<f32>(&mut k, inv, t * c, "kernel `hc_up_fused`, argument 9 (inv)")?;
    let ar: Vec<f32> = match view_opt::<f32>(&mut k, ar_in, t * rp, "kernel `hc_up_fused`, argument 16 (ar_in)")? {
        Some(v) => v.slice(0, t * rp).to_vec(),
        None => {
            let part = view::<f32>(&mut k, part, c * t * rp, "kernel `hc_up_fused`, argument 5 (part)")?;
            let inj_new = view_opt::<f32>(&mut k, inj_new, t * c, "kernel `hc_up_fused`, argument 4 (inj_new)")?;
            let sg = view::<i8>(&mut k, signs, 128, "kernel `hc_up_fused`, argument 10 (signs)")?;
            let mut ar = vec![0f32; t * rp];
            for ta in 0..t {
                for ch in 0..rp / 128 {
                    let blk = &mut ar[ta * rp + ch * 128..ta * rp + (ch + 1) * 128];
                    for (ii, slot) in blk.iter_mut().enumerate() {
                        let j = ch * 128 + ii;
                        let d: f32 = (0..c).map(|p| part.at((p * t + ta) * rp + j)).sum();
                        let dv = d / c as f32;
                        if let Some(inj_new) = inj_new
                            && j >= r
                            && j < r + c
                        {
                            inj_new.put(ta * c + j - r, 2.0 * sigmoid(dv));
                        }
                        *slot = if j < r { silu(dv) } else { 0.0 } * f32::from(sg.at(ii));
                    }
                    fwht128(blk);
                }
            }
            ar
        }
    };
    pool().install(|| {
        (0..h).into_par_iter().for_each(|j| {
            for ta in 0..t {
                let mut u = [0f32; 8];
                for (s, us) in u.iter_mut().enumerate().take(c) {
                    let row = j * c + s;
                    let qr = q.slice(row * rp, rp);
                    *us = qr
                        .iter()
                        .zip(&ar[ta * rp..(ta + 1) * rp])
                        .map(|(&qv, &av)| f32::from(qv) * av)
                        .sum::<f32>()
                        * sc.at(row);
                }
                hc_up_epilogue(&u, ta, j, mixed, x, o, w, inv, c, h);
            }
        });
    });
    Ok(())
}

// ----------------------------------------------------------------------------------------------------------------
// PLE.

/// `void ple_gate_norm(float* gv, float* n, const float* key, const bf16_t* x, const float* value, const bf16_t* wk,
/// const bf16_t* wq, const bf16_t* wn, int C, int H, float eps)`: per row r = t C + s, the gate
/// g = <norm(key) (1 + wk), norm(x) (1 + wq)> / sqrt(H) under a signed square root, gv = sigmoid(g) value[t],
/// n = norm(gv) (1 + wn). The engine passes the same buffer as `key` and `n`: a row's key is read in full before its
/// `n` is written.
pub(super) fn ple_gate_norm(a: &mut Args) -> Result<()> {
    let rows = a.rows();
    let (gv, n, key, x, value, wk, wq, wn) = (
        a.u64("gv")?,
        a.u64("n")?,
        a.u64("key")?,
        a.u64("x")?,
        a.u64("value")?,
        a.u64("wk")?,
        a.u64("wq")?,
        a.u64("wn")?,
    );
    let (c, h) = (i(a, "C")?, i(a, "H")?);
    let eps = a.f32("eps")?;
    a.done()?;
    let mut k = Vec::new();
    let gv = view::<f32>(&mut k, gv, rows * h, "kernel `ple_gate_norm`, argument 0 (gv)")?;
    let n = view::<f32>(&mut k, n, rows * h, "kernel `ple_gate_norm`, argument 1 (n)")?;
    let key = view::<f32>(&mut k, key, rows * h, "kernel `ple_gate_norm`, argument 2 (key)")?;
    let x = view::<u16>(&mut k, x, rows * h, "kernel `ple_gate_norm`, argument 3 (x)")?;
    let value = view::<f32>(
        &mut k,
        value,
        rows.div_ceil(c.max(1)) * h,
        "kernel `ple_gate_norm`, argument 4 (value)",
    )?;
    let wk = view::<u16>(&mut k, wk, c * h, "kernel `ple_gate_norm`, argument 5 (wk)")?;
    let wq = view::<u16>(&mut k, wq, c * h, "kernel `ple_gate_norm`, argument 6 (wq)")?;
    let wn = view::<u16>(&mut k, wn, c * h, "kernel `ple_gate_norm`, argument 7 (wn)")?;
    for r in 0..rows {
        let (s, t) = (r % c, r / c);
        let kr: Vec<f32> = (0..h).map(|j| key.at(r * h + j)).collect();
        let xr: Vec<f32> = (0..h).map(|j| bf(x.at(r * h + j))).collect();
        let ik = 1.0 / (kr.iter().map(|v| v * v).sum::<f32>() / h as f32 + eps).sqrt();
        let ix = 1.0 / (xr.iter().map(|v| v * v).sum::<f32>() / h as f32 + eps).sqrt();
        let dot: f32 = (0..h)
            .map(|j| kr[j] * ik * (bf(wk.at(s * h + j)) + 1.0) * xr[j] * ix * (bf(wq.at(s * h + j)) + 1.0))
            .sum();
        let mut g = dot / (h as f32).sqrt();
        g = if g == 0.0 {
            0.0
        } else {
            g.abs().max(1e-6).sqrt().copysign(g)
        };
        let sg = sigmoid(g);
        let v: Vec<f32> = (0..h).map(|j| sg * value.at(t * h + j)).collect();
        let inv = 1.0 / (v.iter().map(|q| q * q).sum::<f32>() / h as f32 + eps).sqrt();
        for j in 0..h {
            gv.put(r * h + j, v[j]);
            n.put(r * h + j, v[j] * inv * (bf(wn.at(s * h + j)) + 1.0));
        }
    }
    Ok(())
}

/// `void ple_conv(bf16_t* x, const float* gv, const float* n, const float* state, const bf16_t* w, int T, int CH,
/// int KS, int DIL)`: x[t, c] += gv[t, c] + silu(sum_j w[c, j] n[t - (KS - 1 - j) DIL, c]); positions before the
/// input read the state (the last (KS - 1) DIL normed rows of the previous call, oldest first).
pub(super) fn ple_conv(a: &mut Args) -> Result<()> {
    let (x, gv, n, state, w) = (a.u64("x")?, a.u64("gv")?, a.u64("n")?, a.u64("state")?, a.u64("w")?);
    let (t, ch, ks, dil) = (i(a, "T")?, i(a, "CH")?, i(a, "KS")?, i(a, "DIL")?);
    a.done()?;
    let sl = (ks.max(1) - 1) * dil;
    let mut k = Vec::new();
    let x = view::<u16>(&mut k, x, t * ch, "kernel `ple_conv`, argument 0 (x)")?;
    let gv = view::<f32>(&mut k, gv, t * ch, "kernel `ple_conv`, argument 1 (gv)")?;
    let n = view::<f32>(&mut k, n, t * ch, "kernel `ple_conv`, argument 2 (n)")?;
    let state = view::<f32>(&mut k, state, sl * ch, "kernel `ple_conv`, argument 3 (state)")?;
    let w = view::<u16>(&mut k, w, ch * ks, "kernel `ple_conv`, argument 4 (w)")?;
    for idx in 0..t * ch {
        let (cc, tt) = (idx % ch, idx / ch);
        let mut y = 0f32;
        for j in 0..ks {
            let tau = tt as isize - ((ks - 1 - j) * dil) as isize;
            let v = if tau >= 0 {
                n.at(tau as usize * ch + cc)
            } else {
                state.at((sl as isize + tau) as usize * ch + cc)
            };
            y += bf(w.at(cc * ks + j)) * v;
        }
        x.put(idx, to_bf(bf(x.at(idx)) + (gv.at(idx) + silu(y))));
    }
    Ok(())
}

/// `void ple_state_save(float* state, const float* n, int T, int CH, int SL)`: state <- the last SL rows of
/// [state; n], ascending (the shift reads ahead of what it writes).
pub(super) fn ple_state_save(a: &mut Args) -> Result<()> {
    let (state, n) = (a.u64("state")?, a.u64("n")?);
    let (t, ch, sl) = (i(a, "T")?, i(a, "CH")?, i(a, "SL")?);
    a.done()?;
    let mut k = Vec::new();
    let state = view::<f32>(&mut k, state, sl * ch, "kernel `ple_state_save`, argument 0 (state)")?;
    let n = view::<f32>(&mut k, n, t * ch, "kernel `ple_state_save`, argument 1 (n)")?;
    for c in 0..ch {
        for i in 0..sl {
            let tau = t as isize - sl as isize + i as isize;
            let v = if tau >= 0 {
                n.at(tau as usize * ch + c)
            } else {
                state.at((i + t) * ch + c)
            };
            state.put(i * ch + c, v);
        }
    }
    Ok(())
}

// ----------------------------------------------------------------------------------------------------------------
// QSA indexer bookkeeping (keys pooled over blocks of R tokens).

/// Partial M-RoPE of element d (< rot) of a 128-wide head at position p = (t, h, w) (`rope_elem`).
#[allow(clippy::too_many_arguments)]
fn rope_elem(xs: &[f32], d: usize, p: [i32; 3], theta: f32, rot: usize, sec_h: usize, sec_w: usize) -> f32 {
    let half = rot / 2;
    let j = d % half;
    let axis = if j % 3 == 1 && j < sec_h * 3 {
        1
    } else if j % 3 == 2 && j < sec_w * 3 {
        2
    } else {
        0
    };
    let ang = p[axis] as f32 / theta.powf((2 * j) as f32 / rot as f32);
    let (s, c) = ang.sin_cos();
    if d < half {
        xs[d] * c - xs[d + half] * s
    } else {
        xs[d] * c + xs[d - half] * s
    }
}

/// `void idx_prep(float* qi, float* kr, const float* proj, const bf16_t* wq, const int* pos, int NH, float eps,
/// float theta, int rot, int sec_h, int sec_w, const float* invf)`: from proj [T, (NH + 1) 128], query heads
/// RMSNorm (1 + wq) and RoPE -> qi [T, NH, 128]; the raw key (last head) -> kr [T, 128]. Grid (T, NH + 1).
pub(super) fn idx_prep(a: &mut Args) -> Result<()> {
    let t = a.rows();
    let (qi, kr, proj, wq, pos) = (a.u64("qi")?, a.u64("kr")?, a.u64("proj")?, a.u64("wq")?, a.u64("pos")?);
    let nh = i(a, "NH")?;
    let eps = a.f32("eps")?;
    let theta = a.f32("theta")?;
    let (rot, sec_h, sec_w) = (i(a, "rot")?, i(a, "sec_h")?, i(a, "sec_w")?);
    let _invf = a.u64("invf")?;
    a.done()?;
    const D: usize = 128;
    let mut k = Vec::new();
    let qi = view::<f32>(&mut k, qi, t * nh * D, "kernel `idx_prep`, argument 0 (qi)")?;
    let kr = view::<f32>(&mut k, kr, t * D, "kernel `idx_prep`, argument 1 (kr)")?;
    let proj = view::<f32>(&mut k, proj, t * (nh + 1) * D, "kernel `idx_prep`, argument 2 (proj)")?;
    let wq = view::<u16>(&mut k, wq, D, "kernel `idx_prep`, argument 3 (wq)")?;
    let pos = view::<i32>(&mut k, pos, t * 3, "kernel `idx_prep`, argument 4 (pos)")?;
    for tt in 0..t {
        for hh in 0..=nh {
            let x: Vec<f32> = (0..D).map(|d| proj.at((tt * (nh + 1) + hh) * D + d)).collect();
            if hh == nh {
                for (d, v) in x.iter().enumerate() {
                    kr.put(tt * D + d, *v);
                }
                continue;
            }
            let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / D as f32 + eps).sqrt();
            let xs: Vec<f32> = (0..D).map(|d| x[d] * inv * (bf(wq.at(d)) + 1.0)).collect();
            let p = [pos.at(tt * 3), pos.at(tt * 3 + 1), pos.at(tt * 3 + 2)];
            for d in 0..D {
                let v = if d < rot {
                    rope_elem(&xs, d, p, theta, rot, sec_h, sec_w)
                } else {
                    xs[d]
                };
                qi.put((tt * nh + hh) * D + d, v);
            }
        }
    }
    Ok(())
}

/// `void idx_pool(_Float16* kb, const float* kr, const float* tk, const int* tp, const int* pos, const bf16_t* wk,
/// const int* lenp, int R, float eps, float theta, int rot, int sec_h, int sec_w, const float* invf)`: the pooled
/// keys of the blocks this step completes, b in [len / R, (len + T) / R) (the grid is their count): RMSNorm (1 + wk)
/// of the mean of the block's raw keys, roped at its first token, stored fp16.
pub(super) fn idx_pool(a: &mut Args) -> Result<()> {
    let nb = a.rows();
    let (kb, kr, tk, tp, pos, wk, lenp) = (
        a.u64("kb")?,
        a.u64("kr")?,
        a.u64("tk")?,
        a.u64("tp")?,
        a.u64("pos")?,
        a.u64("wk")?,
        a.u64("lenp")?,
    );
    let r = i(a, "R")?;
    let eps = a.f32("eps")?;
    let theta = a.f32("theta")?;
    let (rot, sec_h, sec_w) = (i(a, "rot")?, i(a, "sec_h")?, i(a, "sec_w")?);
    let _invf = a.u64("invf")?;
    a.done()?;
    const D: usize = 128;
    let mut k = Vec::new();
    let len = view::<i32>(&mut k, lenp, 1, "kernel `idx_pool`, argument 6 (lenp)")?
        .at(0)
        .max(0) as usize;
    let last = (len / r + nb) * r;
    let new = last.saturating_sub(len);
    let kb = view::<u16>(&mut k, kb, (len / r + nb) * D, "kernel `idx_pool`, argument 0 (kb)")?;
    let kr = view::<f32>(&mut k, kr, new.max(1) * D, "kernel `idx_pool`, argument 1 (kr)")?;
    let tk = view::<f32>(&mut k, tk, r * D, "kernel `idx_pool`, argument 2 (tk)")?;
    let tp = view::<i32>(&mut k, tp, r * 3, "kernel `idx_pool`, argument 3 (tp)")?;
    let pos = view::<i32>(&mut k, pos, new.max(1) * 3, "kernel `idx_pool`, argument 4 (pos)")?;
    let wk = view::<u16>(&mut k, wk, D, "kernel `idx_pool`, argument 5 (wk)")?;
    for bi in 0..nb {
        let b = len / r + bi;
        let m: Vec<f32> = (0..D)
            .map(|d| {
                let s: f32 = (0..r)
                    .map(|rr| {
                        let p = b * r + rr;
                        if p >= len {
                            kr.at((p - len) * D + d)
                        } else {
                            tk.at((p % r) * D + d)
                        }
                    })
                    .sum();
                s / r as f32
            })
            .collect();
        let p = b * r;
        let p0 = [0, 1, 2].map(|d| {
            if p >= len {
                pos.at((p - len) * 3 + d)
            } else {
                tp.at((p % r) * 3 + d)
            }
        });
        let inv = 1.0 / (m.iter().map(|v| v * v).sum::<f32>() / D as f32 + eps).sqrt();
        let xs: Vec<f32> = (0..D).map(|d| m[d] * inv * (bf(wk.at(d)) + 1.0)).collect();
        for d in 0..D {
            let v = if d < rot {
                rope_elem(&xs, d, p0, theta, rot, sec_h, sec_w)
            } else {
                xs[d]
            };
            kb.put(b * D + d, half::f16::from_f32(v).to_bits());
        }
    }
    Ok(())
}

/// `void idx_tail(float* tk, int* tp, const float* kr, const int* pos, const int* lenp, int T, int R)`: keeps the raw
/// keys and positions of the step's tokens that fall in the last, incomplete block.
pub(super) fn idx_tail(a: &mut Args) -> Result<()> {
    let (tk, tp, kr, pos, lenp) = (a.u64("tk")?, a.u64("tp")?, a.u64("kr")?, a.u64("pos")?, a.u64("lenp")?);
    let (t, r) = (i(a, "T")?, i(a, "R")?);
    a.done()?;
    const D: usize = 128;
    let mut k = Vec::new();
    let len = view::<i32>(&mut k, lenp, 1, "kernel `idx_tail`, argument 4 (lenp)")?
        .at(0)
        .max(0) as usize;
    let tk = view::<f32>(&mut k, tk, r * D, "kernel `idx_tail`, argument 0 (tk)")?;
    let tp = view::<i32>(&mut k, tp, r * 3, "kernel `idx_tail`, argument 1 (tp)")?;
    let kr = view::<f32>(&mut k, kr, t * D, "kernel `idx_tail`, argument 2 (kr)")?;
    let pos = view::<i32>(&mut k, pos, t * 3, "kernel `idx_tail`, argument 3 (pos)")?;
    for p in len.max((len + t) / r * r)..len + t {
        for d in 0..D {
            tk.put((p % r) * D + d, kr.at((p - len) * D + d));
        }
        for d in 0..3 {
            tp.put((p % r) * 3 + d, pos.at((p - len) * 3 + d));
        }
    }
    Ok(())
}

// ----------------------------------------------------------------------------------------------------------------
// Routed experts.

/// `void moe_route_w(int* ids, float* w, const float* logits, int E, int topk)`: per token (the grid), the top-k of
/// the E logits (the lowest index on ties), softmax over the chosen; slot topk is the shared expert, id E, weight
/// sigmoid(logits[E]).
pub(super) fn moe_route_w(a: &mut Args) -> Result<()> {
    let t = a.rows();
    let (ids, w, logits) = (a.u64("ids")?, a.u64("w")?, a.u64("logits")?);
    let (e, topk) = (i(a, "E")?, i(a, "topk")?);
    a.done()?;
    let mut k = Vec::new();
    let ids = view::<i32>(&mut k, ids, t * (topk + 1), "kernel `moe_route_w`, argument 0 (ids)")?;
    let w = view::<f32>(&mut k, w, t * (topk + 1), "kernel `moe_route_w`, argument 1 (w)")?;
    let l = view::<f32>(&mut k, logits, t * (e + 1), "kernel `moe_route_w`, argument 2 (logits)")?;
    for tt in 0..t {
        let mut v: Vec<f32> = (0..e).map(|x| l.at(tt * (e + 1) + x)).collect();
        let mut chosen = Vec::with_capacity(topk);
        for _ in 0..topk {
            let (mut bi, mut bv) = (usize::MAX, f32::NEG_INFINITY);
            for (x, &val) in v.iter().enumerate() {
                if val > bv {
                    bv = val;
                    bi = x;
                }
            }
            if bi == usize::MAX {
                // Every logit left is -inf or NaN: the GPU reports index 0x7fffffff; keep it in range instead.
                bi = (0..e).find(|x| !chosen.iter().any(|(c, _)| c == x)).unwrap_or(0);
            }
            v[bi] = f32::NEG_INFINITY;
            chosen.push((bi, bv));
        }
        let m0 = chosen.first().map_or(0.0, |c| c.1);
        let sum: f32 = chosen.iter().map(|c| (c.1 - m0).exp()).sum();
        for (j, (id, val)) in chosen.iter().enumerate() {
            ids.put(tt * (topk + 1) + j, *id as i32);
            w.put(tt * (topk + 1) + j, (val - m0).exp() / sum);
        }
        ids.put(tt * (topk + 1) + topk, e as i32);
        w.put(tt * (topk + 1) + topk, sigmoid(l.at(tt * (e + 1) + e)));
    }
    Ok(())
}

/// `void moe_gate_up(float* out, const float* xr, const uint8_t* q, const __half* sc, const int* ids, int slots,
/// int N, int K, const int8_t* rs)`: for every (token, slot) pair p (grid.y), the MLS4 GEMV of expert ids[p] on token
/// p / slots, rotating and staging the input as the decode GEMV does: out [P, N].
pub(super) fn moe_gate_up(a: &mut Args) -> Result<()> {
    let pairs = a.grid().1 as usize;
    let (out, xr, q, sc, ids) = (a.u64("out")?, a.u64("xr")?, a.u64("q")?, a.u64("sc")?, a.u64("ids")?);
    let (slots, n, kk) = (i(a, "slots")?, i(a, "N")?, i(a, "K")?);
    let rs = a.u64("rs")?;
    a.done()?;
    let g = kk / 128;
    let mut k = Vec::new();
    let out = view::<f32>(&mut k, out, pairs * n, "kernel `moe_gate_up`, argument 0 (out)")?;
    let ids = view::<i32>(&mut k, ids, pairs, "kernel `moe_gate_up`, argument 4 (ids)")?;
    let tokens = pairs.div_ceil(slots.max(1));
    let emax = (0..pairs).map(|p| ids.at(p).max(0) as usize).max().unwrap_or(0);
    let q = view::<u8>(
        &mut k,
        q,
        (emax + 1) * n * kk / 2,
        "kernel `moe_gate_up`, argument 2 (q)",
    )?;
    let sc = view::<u16>(&mut k, sc, (emax + 1) * n * g, "kernel `moe_gate_up`, argument 3 (sc)")?;
    let mut xs = Vec::with_capacity(tokens);
    for tt in 0..tokens {
        let addr = xr + (tt * kk * 4) as u64;
        xs.push(Act::new(&super::rotated_x(a, addr, rs, kk)?));
    }
    pool().install(|| {
        (0..pairs * n).into_par_iter().with_min_len(64).for_each(|idx| {
            let (p, row) = (idx / n, idx % n);
            let e = ids.at(p).max(0) as usize;
            let r = e * n + row;
            let v = dot_mls4(q.slice(r * kk / 2, kk / 2), sc.slice(r * g, g), &xs[p / slots], kk, g);
            out.put(idx, v);
        });
    });
    Ok(())
}

/// `void moe_act(float* out, const float* gu, const int8_t* signs, int I, float lim)`: silu(gate) up of every pair
/// (gu rows [gate I | up I], with the SwiGLU clamp when lim > 0), rotated per 128-block for the down projection.
/// The pair count is grid.x / (I / 128).
pub(super) fn moe_act(a: &mut Args) -> Result<()> {
    let blocks = a.rows();
    let (out, gu, signs) = (a.u64("out")?, a.u64("gu")?, a.u64("signs")?);
    let ii = i(a, "I")?;
    let lim = a.f32("lim")?;
    a.done()?;
    let nb = ii / 128;
    let pairs = blocks / nb.max(1);
    let mut k = Vec::new();
    let out = view::<f32>(&mut k, out, pairs * ii, "kernel `moe_act`, argument 0 (out)")?;
    let gu = view::<f32>(&mut k, gu, pairs * 2 * ii, "kernel `moe_act`, argument 1 (gu)")?;
    let sg = view::<i8>(&mut k, signs, 128, "kernel `moe_act`, argument 2 (signs)")?;
    pool().install(|| {
        (0..pairs).into_par_iter().for_each(|p| {
            let mut buf = [0f32; 128];
            for b in 0..nb {
                for (x, slot) in buf.iter_mut().enumerate() {
                    let g = gu.at(p * 2 * ii + b * 128 + x);
                    let u0 = gu.at(p * 2 * ii + ii + b * 128 + x);
                    let gs = if lim > 0.0 { g.min(lim) } else { g };
                    let u = if lim > 0.0 { u0.clamp(-lim, lim) } else { u0 };
                    *slot = gs / (1.0 + (-gs).exp()) * u * f32::from(sg.at(x));
                }
                fwht128(&mut buf);
                for (x, v) in buf.iter().enumerate() {
                    out.put(p * ii + b * 128 + x, *v);
                }
            }
        })
    });
    Ok(())
}

/// `void moe_down(float* out, const float* a, const uint8_t* q, const __half* sc, const int* ids, const float* w,
/// int slots, int N, int K, int accumulate)`: out[t, n] (+)= sum_s w[t, s] down_{ids[t, s]}[n] . a[t, s], the
/// activations already rotated (moe_act). The token count is grid.y.
pub(super) fn moe_down(a: &mut Args) -> Result<()> {
    let t = a.grid().1 as usize;
    let (out, act, q, sc, ids, w) = (
        a.u64("out")?,
        a.u64("a")?,
        a.u64("q")?,
        a.u64("sc")?,
        a.u64("ids")?,
        a.u64("w")?,
    );
    let (slots, n, kk) = (i(a, "slots")?, i(a, "N")?, i(a, "K")?);
    let accumulate = a.i32("accumulate")? != 0;
    a.done()?;
    let g = kk / 128;
    let mut k = Vec::new();
    let out = view::<f32>(&mut k, out, t * n, "kernel `moe_down`, argument 0 (out)")?;
    let act = view::<f32>(&mut k, act, t * slots * kk, "kernel `moe_down`, argument 1 (a)")?;
    let ids = view::<i32>(&mut k, ids, t * slots, "kernel `moe_down`, argument 4 (ids)")?;
    let w = view::<f32>(&mut k, w, t * slots, "kernel `moe_down`, argument 5 (w)")?;
    let emax = (0..t * slots).map(|p| ids.at(p).max(0) as usize).max().unwrap_or(0);
    let q = view::<u8>(&mut k, q, (emax + 1) * n * kk / 2, "kernel `moe_down`, argument 2 (q)")?;
    let sc = view::<u16>(&mut k, sc, (emax + 1) * n * g, "kernel `moe_down`, argument 3 (sc)")?;
    let acts: Vec<Act> = (0..t * slots).map(|p| Act::new(act.slice(p * kk, kk))).collect();
    pool().install(|| {
        (0..t * n).into_par_iter().with_min_len(64).for_each(|idx| {
            let (tt, row) = (idx / n, idx % n);
            let mut acc = 0f32;
            for s in 0..slots {
                let p = tt * slots + s;
                let r = ids.at(p).max(0) as usize * n + row;
                acc += w.at(p) * dot_mls4(q.slice(r * kk / 2, kk / 2), sc.slice(r * g, g), &acts[p], kk, g);
            }
            out.put(idx, if accumulate { out.at(idx) + acc } else { acc });
        });
    });
    Ok(())
}

// ----------------------------------------------------------------------------------------------------------------
// The MLS4 decode GEMV for T rows.

/// `void gemv_mls4_l{T}` / `gemv_mls4_r{T}(float* out, const float* xr, const uint8_t* q, const __half* sc, int T,
/// int N, int K, int acc, const int8_t* rs)`: T tokens through the fused-rotation GEMV, out [T, N].
pub(super) fn gemv_mls4_t(a: &mut Args) -> Result<()> {
    let (out, xr, q, sc) = (a.u64("out")?, a.u64("xr")?, a.u64("q")?, a.u64("sc")?);
    let (t, n, kk) = (i(a, "T")?, i(a, "N")?, i(a, "K")?);
    let acc = a.i32("acc")? != 0;
    let rs = a.u64("rs")?;
    a.done()?;
    gemv_rows(a, out, None, xr, q, sc, t, n, kk, acc, rs)
}

/// `void gemv_mls4_m{T}(float* out, float* o1, float* o2, float* o3, int b1, int b2, int b3, const float* xr,
/// const uint8_t* q, const __half* sc, int T, int N, int K, const int8_t* rs)`: merged projections for T tokens;
/// rows [0, b1) go to out [T, b1], [b1, b2) to o1 [T, b2 - b1], and so on.
pub(super) fn gemv_mls4_mt(a: &mut Args) -> Result<()> {
    let (out, o1, o2, o3) = (a.u64("out")?, a.u64("o1")?, a.u64("o2")?, a.u64("o3")?);
    let (b1, b2, b3) = (i(a, "b1")?, i(a, "b2")?, i(a, "b3")?);
    let (xr, q, sc) = (a.u64("xr")?, a.u64("q")?, a.u64("sc")?);
    let (t, n, kk) = (i(a, "T")?, i(a, "N")?, i(a, "K")?);
    let rs = a.u64("rs")?;
    a.done()?;
    gemv_rows(
        a,
        out,
        Some(([o1, o2, o3], [b1, b2, b3])),
        xr,
        q,
        sc,
        t,
        n,
        kk,
        false,
        rs,
    )
}

#[allow(clippy::too_many_arguments)]
fn gemv_rows(
    a: &Args,
    out: u64,
    seg: Option<([u64; 3], [usize; 3])>,
    xr: u64,
    q: u64,
    sc: u64,
    t: usize,
    n: usize,
    kk: usize,
    acc: bool,
    rs: u64,
) -> Result<()> {
    let g = kk / 128;
    let mut k = Vec::new();
    let q = view::<u8>(&mut k, q, n * kk / 2, "GEMV q")?;
    let sc = view::<u16>(&mut k, sc, n * g, "GEMV sc")?;
    // Where row `n` of token `a` goes: (window, index).
    let (bounds, outs) = match seg {
        None => (
            [n; 3],
            [Some(view::<f32>(&mut k, out, t * n, "GEMV out")?), None, None, None],
        ),
        Some((o, b)) => {
            let single = o[0] == 0;
            let (b1, b2, b3) = if single { (n, n, n) } else { (b[0], b[1], b[2]) };
            let seg = |k: &mut Vec<super::Buf>, p: u64, len: usize| -> Result<Option<P<f32>>> {
                if p == 0 || len == 0 {
                    Ok(None)
                } else {
                    view::<f32>(k, p, t * len, "GEMV segment").map(Some)
                }
            };
            (
                [b1, b2, b3],
                [
                    Some(view::<f32>(&mut k, out, t * b1, "GEMV out")?),
                    seg(&mut k, o[0], b2.saturating_sub(b1))?,
                    seg(&mut k, o[1], b3.saturating_sub(b2))?,
                    seg(&mut k, o[2], n.saturating_sub(b3))?,
                ],
            )
        }
    };
    let [b1, b2, b3] = bounds;
    let place = |ta: usize, row: usize| -> Option<(P<f32>, usize)> {
        if row < b1 {
            outs[0].map(|p| (p, ta * b1 + row))
        } else if row < b2 {
            outs[1].map(|p| (p, ta * (b2 - b1) + row - b1))
        } else if row < b3 {
            outs[2].map(|p| (p, ta * (b3 - b2) + row - b2))
        } else {
            outs[3].map(|p| (p, ta * (n - b3) + row - b3))
        }
    };
    let mut xs = Vec::with_capacity(t);
    for ta in 0..t {
        xs.push(Act::new(&super::rotated_x(a, xr + (ta * kk * 4) as u64, rs, kk)?));
    }
    pool().install(|| {
        (0..n).into_par_iter().with_min_len(16).for_each(|row| {
            for (ta, x) in xs.iter().enumerate() {
                let v = dot_mls4(q.slice(row * kk / 2, kk / 2), sc.slice(row * g, g), x, kk, g);
                if let Some((p, idx)) = place(ta, row) {
                    p.put(idx, if acc { p.at(idx) + v } else { v });
                }
            }
        });
    });
    Ok(())
}

// ----------------------------------------------------------------------------------------------------------------
// The prompt path: the dense MLS4 GEMM and the MoE grouped by expert (#310). A weight row is widened once for every
// token that reads it, instead of once per token in pieces of the decode width.

/// Output rows a worker owns in [`gemm_mls4`]: their codes stay in L1/L2 while the token tiles go past.
const GEMM_ROWS: usize = 16;
/// Tokens a pass over a block of rows reads: their activations stay in L1/L2 while the rows go past.
const GEMM_TOKENS: usize = 32;

/// `void gemm_mls4` / `gemm_simd_mls4(float* out, const float* xr, const uint8_t* q, const __half* sc, int T, int N,
/// int K, int accumulate)`: out [T, N] (+)= xr [T, K] (rotated) by the MLS4 rows, as [`super::gemv_mls4`] but with
/// every row read once for all T tokens.
pub(super) fn gemm_mls4(a: &mut Args) -> Result<()> {
    let (out, xr, q, sc) = (a.u64("out")?, a.u64("xr")?, a.u64("q")?, a.u64("sc")?);
    let (t, n, kk) = (i(a, "T")?, i(a, "N")?, i(a, "K")?);
    let accumulate = a.i32("accumulate")? != 0;
    a.done()?;
    if t == 0 || n == 0 || kk == 0 {
        return Ok(());
    }
    let g = kk / 128;
    let mut k = Vec::new();
    let out = view::<f32>(&mut k, out, t * n, "kernel `gemm_mls4`, argument 0 (out)")?;
    let xr = view::<f32>(&mut k, xr, t * kk, "kernel `gemm_mls4`, argument 1 (xr)")?;
    let q = view::<u8>(&mut k, q, n * kk / 2, "kernel `gemm_mls4`, argument 2 (q)")?;
    let sc = view::<u16>(&mut k, sc, n * g, "kernel `gemm_mls4`, argument 3 (sc)")?;
    let acts: Vec<Act> = pool().install(|| {
        (0..t)
            .into_par_iter()
            .map(|tt| Act::new(xr.slice(tt * kk, kk)))
            .collect()
    });
    let acts: Vec<&Act> = acts.iter().collect();
    pool().install(|| {
        (0..n.div_ceil(GEMM_ROWS)).into_par_iter().for_each(|b| {
            let mut v = [0f32; GEMM_TOKENS];
            for t0 in (0..t).step_by(GEMM_TOKENS) {
                let tile = &acts[t0..(t0 + GEMM_TOKENS).min(t)];
                for row in b * GEMM_ROWS..((b + 1) * GEMM_ROWS).min(n) {
                    let v = &mut v[..tile.len()];
                    dot_mls4_n(q.slice(row * kk / 2, kk / 2), sc.slice(row * g, g), tile, kk, g, v);
                    for (j, &y) in v.iter().enumerate() {
                        let o = (t0 + j) * n + row;
                        out.put(o, if accumulate { out.at(o) + y } else { y });
                    }
                }
            }
        });
    });
    Ok(())
}

/// `void moe_sort(int* offs, int* perm, int* pos, int* tiles, int* ntiles, const int* ids, int P, int E1, int BM,
/// int BM2, int OFF2)`: the P (token, slot) pairs grouped by expert, in pair order within an expert.
pub(super) fn moe_sort(a: &mut Args) -> Result<()> {
    let (offs, perm, pos, tiles, ntiles, ids) = (
        a.u64("offs")?,
        a.u64("perm")?,
        a.u64("pos")?,
        a.u64("tiles")?,
        a.u64("ntiles")?,
        a.u64("ids")?,
    );
    let (p, e1, bm, bm2, off2) = (i(a, "P")?, i(a, "E1")?, i(a, "BM")?, i(a, "BM2")?, i(a, "OFF2")?);
    a.done()?;
    let mut k = Vec::new();
    let ids = view::<i32>(&mut k, ids, p, "kernel `moe_sort`, argument 5 (ids)")?;
    let mut cnt = vec![0usize; e1];
    for pp in 0..p {
        let e = ids.at(pp);
        if e < 0 || e as usize >= e1 {
            return Err(DeviceError::new(format!(
                "kernel `moe_sort`: expert {e} of pair {pp} past E1 = {e1}"
            )));
        }
        cnt[e as usize] += 1;
    }
    let (mut t1, mut t2) = (Vec::new(), Vec::new());
    let mut start = vec![0usize; e1 + 1];
    for e in 0..e1 {
        start[e + 1] = start[e] + cnt[e];
        let mut r = 0;
        if bm2 > 0 {
            while r + bm <= cnt[e] {
                t1.push([e as i32, r as i32]);
                r += bm;
            }
            while r < cnt[e] {
                t2.push([e as i32, r as i32]);
                r += bm2;
            }
        } else {
            while r < cnt[e] {
                t1.push([e as i32, r as i32]);
                r += bm.max(1);
            }
        }
    }
    let offs = view::<i32>(&mut k, offs, e1 + 1, "kernel `moe_sort`, argument 0 (offs)")?;
    let perm = view::<i32>(&mut k, perm, p, "kernel `moe_sort`, argument 1 (perm)")?;
    let pos = view::<i32>(&mut k, pos, p, "kernel `moe_sort`, argument 2 (pos)")?;
    let need = if t2.is_empty() {
        2 * t1.len()
    } else {
        (2 * off2 + 2 * t2.len()).max(2 * t1.len())
    };
    let tiles = view::<i32>(&mut k, tiles, need.max(1), "kernel `moe_sort`, argument 3 (tiles)")?;
    let ntiles = view::<i32>(&mut k, ntiles, 2, "kernel `moe_sort`, argument 4 (ntiles)")?;
    for (e, &o) in start.iter().enumerate() {
        offs.put(e, o as i32);
    }
    for (x, [e, r]) in t1.iter().enumerate() {
        tiles.put(2 * x, *e);
        tiles.put(2 * x + 1, *r);
    }
    for (x, [e, r]) in t2.iter().enumerate() {
        tiles.put(2 * off2 + 2 * x, *e);
        tiles.put(2 * off2 + 2 * x + 1, *r);
    }
    ntiles.put(0, t1.len() as i32);
    ntiles.put(1, t2.len() as i32);
    let mut fill = start;
    for pp in 0..p {
        let e = ids.at(pp) as usize;
        let r = fill[e];
        fill[e] += 1;
        perm.put(r, pp as i32);
        pos.put(pp, r as i32);
    }
    Ok(())
}

/// `void moe_gather_f32(float* xg, const float* xr, const int* perm, int slots, int P, int K)`:
/// xg[r] = xr[perm[r] / slots].
pub(super) fn moe_gather_f32(a: &mut Args) -> Result<()> {
    let (xg, xr, perm) = (a.u64("xg")?, a.u64("xr")?, a.u64("perm")?);
    let (slots, p, kk) = (i(a, "slots")?, i(a, "P")?, i(a, "K")?);
    a.done()?;
    let mut k = Vec::new();
    let perm = view::<i32>(&mut k, perm, p, "kernel `moe_gather_f32`, argument 2 (perm)")?;
    let tokens = (0..p)
        .map(|r| perm.at(r).max(0) as usize / slots.max(1))
        .max()
        .map_or(0, |m| m + 1);
    let xr = view::<f32>(&mut k, xr, tokens * kk, "kernel `moe_gather_f32`, argument 1 (xr)")?;
    let xg = view::<f32>(&mut k, xg, p * kk, "kernel `moe_gather_f32`, argument 0 (xg)")?;
    pool().install(|| {
        (0..p).into_par_iter().for_each(|r| {
            let src = xr.slice(perm.at(r).max(0) as usize / slots.max(1) * kk, kk);
            for (j, &v) in src.iter().enumerate() {
                xg.put(r * kk + j, v);
            }
        });
    });
    Ok(())
}

/// `void moe_gemm_expert(float* out, const float* xg, const uint8_t* q, const __half* sc, const int* offs,
/// const int2* tiles, const int* ntiles, int N, int K)`: out[r] = W_e xg[r] for the rows r of every expert e the
/// tiles name, each expert row read once for all the pairs routed to it.
pub(super) fn moe_gemm_expert(a: &mut Args) -> Result<()> {
    let (out, xg, q, sc, offs, tiles, ntiles) = (
        a.u64("out")?,
        a.u64("xg")?,
        a.u64("q")?,
        a.u64("sc")?,
        a.u64("offs")?,
        a.u64("tiles")?,
        a.u64("ntiles")?,
    );
    let (n, kk) = (i(a, "N")?, i(a, "K")?);
    a.done()?;
    let g = kk / 128;
    let mut k = Vec::new();
    let nt = view::<i32>(&mut k, ntiles, 1, "kernel `moe_gemm_expert`, argument 6 (ntiles)")?
        .at(0)
        .max(0) as usize;
    let tiles = view::<i32>(
        &mut k,
        tiles,
        (2 * nt).max(1),
        "kernel `moe_gemm_expert`, argument 5 (tiles)",
    )?;
    let mut experts: Vec<usize> = (0..nt).map(|x| tiles.at(2 * x).max(0) as usize).collect();
    experts.dedup();
    let Some(&emax) = experts.iter().max() else {
        return Ok(());
    };
    let offs = view::<i32>(&mut k, offs, emax + 2, "kernel `moe_gemm_expert`, argument 4 (offs)")?;
    let rows = offs.at(emax + 1).max(0) as usize;
    let xg = view::<f32>(&mut k, xg, rows * kk, "kernel `moe_gemm_expert`, argument 1 (xg)")?;
    let out = view::<f32>(&mut k, out, rows * n, "kernel `moe_gemm_expert`, argument 0 (out)")?;
    let q = view::<u8>(
        &mut k,
        q,
        (emax + 1) * n * kk / 2,
        "kernel `moe_gemm_expert`, argument 2 (q)",
    )?;
    let sc = view::<u16>(
        &mut k,
        sc,
        (emax + 1) * n * g,
        "kernel `moe_gemm_expert`, argument 3 (sc)",
    )?;
    let acts: Vec<Act> = pool().install(|| {
        (0..rows)
            .into_par_iter()
            .map(|r| Act::new(xg.slice(r * kk, kk)))
            .collect()
    });
    let acts: Vec<&Act> = acts.iter().collect();
    let blocks = n.div_ceil(GEMM_ROWS);
    pool().install(|| {
        (0..experts.len() * blocks).into_par_iter().for_each(|w| {
            let (e, b) = (experts[w / blocks], w % blocks);
            let (r0, r1) = (offs.at(e).max(0) as usize, offs.at(e + 1).max(0) as usize);
            let mut v = [0f32; GEMM_TOKENS];
            for t0 in (r0..r1).step_by(GEMM_TOKENS) {
                let tile = &acts[t0..(t0 + GEMM_TOKENS).min(r1)];
                for row in b * GEMM_ROWS..((b + 1) * GEMM_ROWS).min(n) {
                    let r = e * n + row;
                    let v = &mut v[..tile.len()];
                    dot_mls4_n(q.slice(r * kk / 2, kk / 2), sc.slice(r * g, g), tile, kk, g, v);
                    for (j, &y) in v.iter().enumerate() {
                        out.put((t0 + j) * n + row, y);
                    }
                }
            }
        });
    });
    Ok(())
}

/// `void moe_combine(float* x, const float* y, const float* w, const int* pos, int slots, int N, int accumulate)`:
/// x[t] (+)= sum_s w[t, s] * y[pos[t, s]], one token per `blockIdx.x`.
pub(super) fn moe_combine(a: &mut Args) -> Result<()> {
    let t = a.rows();
    let (x, y, w, pos) = (a.u64("x")?, a.u64("y")?, a.u64("w")?, a.u64("pos")?);
    let (slots, n) = (i(a, "slots")?, i(a, "N")?);
    let accumulate = a.i32("accumulate")? != 0;
    a.done()?;
    let mut k = Vec::new();
    let pos = view::<i32>(&mut k, pos, t * slots, "kernel `moe_combine`, argument 3 (pos)")?;
    let w = view::<f32>(&mut k, w, t * slots, "kernel `moe_combine`, argument 2 (w)")?;
    let rows = (0..t * slots)
        .map(|p| pos.at(p).max(0) as usize)
        .max()
        .map_or(0, |m| m + 1);
    let y = view::<f32>(&mut k, y, rows * n, "kernel `moe_combine`, argument 1 (y)")?;
    let x = view::<f32>(&mut k, x, t * n, "kernel `moe_combine`, argument 0 (x)")?;
    pool().install(|| {
        (0..t).into_par_iter().for_each(|tt| {
            for c in 0..n {
                let mut acc = 0f32;
                for s in 0..slots {
                    acc += w.at(tt * slots + s) * y.at(pos.at(tt * slots + s).max(0) as usize * n + c);
                }
                let o = tt * n + c;
                x.put(o, if accumulate { x.at(o) + acc } else { acc });
            }
        });
    });
    Ok(())
}

/// `void gemm_mls8` / `gemm_simd_mls8(float* out, const float* xr, const int8_t* q, const float* sc, int T, int N,
/// int K, int accumulate)`: out [T, N] (+)= sc[n] * sum_k q[n, k] * xr[t, k], in f32 as the GPU's SIMD GEMM (the MLS8
/// prefill copy is there for prompt quality). Each token keeps the sum of `gemv_mls8`, in ascending k with the
/// product and the sum rounded apart, so the result is that kernel's bit for bit: the lanes run over eight tokens and
/// four rows, never over k (an eight-lane sum over k moved the golden by more than its noise).
pub(super) fn gemm_mls8(a: &mut Args) -> Result<()> {
    let (out, xr, q, sc) = (a.u64("out")?, a.u64("xr")?, a.u64("q")?, a.u64("sc")?);
    let (t, n, kk) = (i(a, "T")?, i(a, "N")?, i(a, "K")?);
    let accumulate = a.i32("accumulate")? != 0;
    a.done()?;
    if t == 0 || n == 0 || kk == 0 {
        return Ok(());
    }
    let mut k = Vec::new();
    let out = view::<f32>(&mut k, out, t * n, "kernel `gemm_mls8`, argument 0 (out)")?;
    let xr = view::<f32>(&mut k, xr, t * kk, "kernel `gemm_mls8`, argument 1 (xr)")?;
    let q = view::<i8>(&mut k, q, n * kk, "kernel `gemm_mls8`, argument 2 (q)")?;
    let sc = view::<f32>(&mut k, sc, n, "kernel `gemm_mls8`, argument 3 (sc)")?;
    // The tokens in tiles of eight, transposed once for every row: xt[tile][k][token], zero past T.
    let tiles = t.div_ceil(8);
    let mut xt = vec![0f32; tiles * kk * 8];
    pool().install(|| {
        xt.par_chunks_mut(kk * 8).enumerate().for_each(|(tile, dst)| {
            for j in 0..8.min(t - tile * 8) {
                for (c, &v) in xr.slice((tile * 8 + j) * kk, kk).iter().enumerate() {
                    dst[c * 8 + j] = v;
                }
            }
        })
    });
    pool().install(|| {
        (0..n.div_ceil(GEMM_ROWS)).into_par_iter().for_each(|b| {
            let rows = b * GEMM_ROWS..((b + 1) * GEMM_ROWS).min(n);
            let mut wf = vec![0f32; kk * 4];
            for r0 in rows.clone().step_by(4) {
                let nr = (r0 + 4).min(rows.end) - r0;
                for r in 0..4 {
                    let code = q.slice((r0 + r.min(nr - 1)) * kk, kk);
                    for (w, &c) in wf[r * kk..(r + 1) * kk].iter_mut().zip(code) {
                        *w = f32::from(c);
                    }
                }
                for tile in 0..tiles {
                    let (t0, nt) = (tile * 8, 8.min(t - tile * 8));
                    let v = dot_i8_4x8(&wf, &xt[tile * kk * 8..(tile + 1) * kk * 8], kk);
                    for r in 0..nr {
                        for j in 0..nt {
                            let (o, y) = ((t0 + j) * n + r0 + r, v[r][j] * sc.at(r0 + r));
                            out.put(o, if accumulate { out.at(o) + y } else { y });
                        }
                    }
                }
            }
        });
    });
    Ok(())
}

/// `v[r][j] = sum_k w[r * K + k] * xt[k * 8 + j]`, in ascending k with the product and the sum rounded apart.
fn dot_i8_4x8(w: &[f32], xt: &[f32], kk: usize) -> [[f32; 8]; 4] {
    #[cfg(target_arch = "x86_64")]
    if *AVX {
        // SAFETY: AVX checked at run time; `w` holds 4 * kk floats and `xt` 8 * kk.
        return unsafe { dot_i8_4x8_avx(w, xt, kk) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is in the aarch64 baseline; `w` holds 4 * kk floats and `xt` 8 * kk.
        unsafe { dot_i8_4x8_neon(w, xt, kk) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    dot_i8_4x8_scalar(w, xt, kk)
}

/// The definition the SIMD forms reproduce.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn dot_i8_4x8_scalar(w: &[f32], xt: &[f32], kk: usize) -> [[f32; 8]; 4] {
    let mut v = [[0f32; 8]; 4];
    for (r, row) in v.iter_mut().enumerate() {
        for (j, acc) in row.iter_mut().enumerate() {
            for c in 0..kk {
                *acc += w[r * kk + c] * xt[c * 8 + j];
            }
        }
    }
    v
}

/// [`dot_i8_4x8_avx`] on NEON: two four-lane halves per row, `vmulq` then `vaddq` (never the fused form).
#[cfg(target_arch = "aarch64")]
unsafe fn dot_i8_4x8_neon(w: &[f32], xt: &[f32], kk: usize) -> [[f32; 8]; 4] {
    use std::arch::aarch64::*;
    let mut v = [[0f32; 8]; 4];
    // SAFETY: c < kk, so every read is inside `w` (4 * kk) and `xt` (8 * kk); `o` is eight floats.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); 2]; 4];
        for c in 0..kk {
            let x0 = vld1q_f32(xt.as_ptr().add(c * 8));
            let x1 = vld1q_f32(xt.as_ptr().add(c * 8 + 4));
            for (r, acc) in acc.iter_mut().enumerate() {
                let wv = vdupq_n_f32(*w.get_unchecked(r * kk + c));
                acc[0] = vaddq_f32(acc[0], vmulq_f32(wv, x0));
                acc[1] = vaddq_f32(acc[1], vmulq_f32(wv, x1));
            }
        }
        for (o, a) in v.iter_mut().zip(acc) {
            vst1q_f32(o.as_mut_ptr(), a[0]);
            vst1q_f32(o.as_mut_ptr().add(4), a[1]);
        }
    }
    v
}

#[cfg(target_arch = "x86_64")]
static AVX: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    std::arch::is_x86_feature_detected!("avx") && std::env::var("MALLEUS_CPU_AVX2").map_or(true, |v| v != "0")
});

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn dot_i8_4x8_avx(w: &[f32], xt: &[f32], kk: usize) -> [[f32; 8]; 4] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 4];
    for c in 0..kk {
        // SAFETY: c < kk, so every read is inside `w` (4 * kk) and `xt` (8 * kk).
        unsafe {
            let x = _mm256_loadu_ps(xt.as_ptr().add(c * 8));
            for (r, acc) in acc.iter_mut().enumerate() {
                let wv = _mm256_broadcast_ss(&*w.as_ptr().add(r * kk + c));
                *acc = _mm256_add_ps(*acc, _mm256_mul_ps(wv, x));
            }
        }
    }
    let mut v = [[0f32; 8]; 4];
    for (o, a) in v.iter_mut().zip(acc) {
        // SAFETY: `o` is eight floats.
        unsafe { _mm256_storeu_ps(o.as_mut_ptr(), a) };
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The MLS8 prompt dot is `gemv_mls8`'s sum, bit for bit: ascending k, product and sum rounded apart.
    #[test]
    fn the_int8_prompt_dot_is_the_gemv_sum_bit_for_bit() {
        let mut st = 7u64;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 33) as u32
        };
        for &kk in &[64usize, 2048] {
            let code: Vec<i8> = (0..4 * kk).map(|_| (rnd() % 255) as i32 as i8).collect();
            let x: Vec<f32> = (0..8 * kk).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
            let w: Vec<f32> = code.iter().map(|&c| f32::from(c)).collect();
            let mut xt = vec![0f32; 8 * kk];
            for j in 0..8 {
                for c in 0..kk {
                    xt[c * 8 + j] = x[j * kk + c];
                }
            }
            let v = dot_i8_4x8(&w, &xt, kk);
            assert_eq!(v, dot_i8_4x8_scalar(&w, &xt, kk), "K {kk}: SIMD and scalar");
            for r in 0..4 {
                for j in 0..8 {
                    let mut acc = 0f32;
                    for c in 0..kk {
                        acc += f32::from(code[r * kk + c]) * x[j * kk + c];
                    }
                    assert_eq!(acc.to_bits(), v[r][j].to_bits(), "K {kk} row {r} token {j}");
                }
            }
        }
    }
}
