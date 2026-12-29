//! `x [n, k] · wᵀ [k, m]` on the host: the weights are packed in panels of output columns, so the inner loop is a
//! run of multiply-adds the compiler turns into vector code for the instruction set found at start-up.
//!
//! A row's result does not depend on the rows computed beside it: the vector of a text is the same whatever the
//! batch it came in.

use half::bf16;
use malleus_gguf::quant::BLOCK;
use rayon::prelude::*;

/// A stored weight, widened to f32 when it is used.
pub trait Elem: Copy + Default + Send + Sync {
    fn get(self) -> f32;
}

impl Elem for f32 {
    #[inline(always)]
    fn get(self) -> f32 {
        self
    }
}

impl Elem for bf16 {
    #[inline(always)]
    fn get(self) -> f32 {
        f32::from_bits((self.to_bits() as u32) << 16)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Avx512,
    Avx2,
    Neon,
    Scalar,
}

impl Isa {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") {
                return Isa::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                return Isa::Avx2;
            }
        }
        if cfg!(target_arch = "aarch64") {
            return Isa::Neon;
        }
        Isa::Scalar
    }

    /// Output columns of a panel: two vectors.
    fn nr(self) -> usize {
        match self {
            Isa::Avx512 => 32,
            Isa::Avx2 => 16,
            Isa::Neon | Isa::Scalar => 8,
        }
    }

    /// Input rows of a tile: with `nr`, as many accumulators as the register file holds.
    fn mr(self) -> usize {
        match self {
            Isa::Avx512 => 12,
            Isa::Avx2 => 6,
            Isa::Neon => 8,
            Isa::Scalar => 4,
        }
    }
}

/// A weight matrix `[m, k]` packed for one instruction set.
pub struct Packed<T> {
    pub m: usize,
    pub k: usize,
    isa: Isa,
    /// Panels of `nr` output columns, each `[k, nr]`; the last one is padded with zeros.
    data: Vec<T>,
}

impl<T: Elem> Packed<T> {
    /// Packs `at(output, input)`.
    pub fn new(isa: Isa, m: usize, k: usize, at: impl Fn(usize, usize) -> T + Sync) -> Self {
        let nr = isa.nr();
        let mut data = vec![T::default(); m.div_ceil(nr) * nr * k];
        data.par_chunks_mut((nr * k).max(1)).enumerate().for_each(|(b, panel)| {
            for j in 0..nr.min(m - b * nr) {
                for p in 0..k {
                    panel[p * nr + j] = at(b * nr + j, p);
                }
            }
        });
        Packed { m, k, isa, data }
    }

    /// `x [n, k]` times the matrix, into `[n, m]`.
    pub fn mul(&self, x: &[f32], n: usize) -> Vec<f32> {
        assert_eq!(x.len(), n * self.k);
        let mut out = vec![0f32; n * self.m];
        if n == 0 || self.m == 0 {
            return out;
        }
        // One task owns a run of input rows and walks every panel: the panel is read once per tile of rows.
        let rows = (self.isa.mr() * 4).max(1);
        out.par_chunks_mut(rows * self.m)
            .zip(x.par_chunks(rows * self.k))
            .for_each(|(o, x)| self.block(x, o));
        out
    }

    fn block(&self, x: &[f32], out: &mut [f32]) {
        match self.isa {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the instruction set was detected on this CPU.
            Isa::Avx512 => unsafe { block_avx512(self, x, out) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as above.
            Isa::Avx2 => unsafe { block_avx2(self, x, out) },
            Isa::Neon => tiles::<T, 8, 8, true>(self, x, out),
            _ => tiles::<T, 4, 8, false>(self, x, out),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma")]
fn block_avx512<T: Elem>(w: &Packed<T>, x: &[f32], out: &mut [f32]) {
    tiles::<T, 12, 32, true>(w, x, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn block_avx2<T: Elem>(w: &Packed<T>, x: &[f32], out: &mut [f32]) {
    tiles::<T, 6, 16, true>(w, x, out)
}

#[inline(always)]
fn tiles<T: Elem, const MR: usize, const NR: usize, const FMA: bool>(w: &Packed<T>, x: &[f32], out: &mut [f32]) {
    let (k, m) = (w.k, w.m);
    let n = out.len() / m;
    for (b, panel) in w.data.chunks_exact(NR * k).enumerate() {
        let (j0, cols) = (b * NR, NR.min(m - b * NR));
        let mut i = 0;
        while i + MR <= n {
            tile::<T, MR, NR, FMA>(&x[i * k..], k, panel, &mut out[i * m + j0..], m, cols);
            i += MR;
        }
        while i < n {
            tile::<T, 1, NR, FMA>(&x[i * k..], k, panel, &mut out[i * m + j0..], m, cols);
            i += 1;
        }
    }
}

#[inline(always)]
fn tile<T: Elem, const MR: usize, const NR: usize, const FMA: bool>(
    x: &[f32],
    k: usize,
    panel: &[T],
    out: &mut [f32],
    m: usize,
    cols: usize,
) {
    let rows: [&[f32]; MR] = std::array::from_fn(|r| &x[r * k..][..k]);
    let mut acc = [[0f32; NR]; MR];
    for (p, w) in panel.as_chunks::<NR>().0.iter().enumerate().take(k) {
        let wide: [f32; NR] = std::array::from_fn(|c| w[c].get());
        for r in 0..MR {
            let xv = rows[r][p];
            for c in 0..NR {
                // Without the instruction `mul_add` is a library call, so the scalar path does without it.
                acc[r][c] = if FMA {
                    xv.mul_add(wide[c], acc[r][c])
                } else {
                    acc[r][c] + xv * wide[c]
                };
            }
        }
    }
    for (r, a) in acc.iter().enumerate() {
        out[r * m..][..cols].copy_from_slice(&a[..cols]);
    }
}

/// An MLS4 matrix `[m, k]`, multiplied from its 4-bit codes: a panel holds `nr` rows of the file side by side, two
/// codes a byte, and one scale per row and group of 128. The input must be rotated like the weights are.
pub struct Packed4 {
    pub m: usize,
    pub k: usize,
    isa: Isa,
    codes: Vec<u8>,
    scales: Vec<f32>,
}

impl Packed4 {
    /// `codes` and `scales` as the file stores them: `[m, k / 2]` and `[m, k / 128]`.
    pub fn new(isa: Isa, m: usize, k: usize, codes: &[u8], scales: &[f32]) -> Self {
        let (nr, groups) = (isa.nr(), k / BLOCK);
        assert!(k.is_multiple_of(BLOCK) && codes.len() == m * k / 2 && scales.len() == m * groups);
        let panels = m.div_ceil(nr);
        let mut packed = vec![0u8; panels * nr / 2 * k];
        let mut sc = vec![0f32; panels * nr * groups];
        packed
            .par_chunks_mut((nr / 2 * k).max(1))
            .zip(sc.par_chunks_mut((nr * groups).max(1)))
            .enumerate()
            .for_each(|(b, (panel, sc))| {
                for j in 0..nr.min(m - b * nr) {
                    let row = &codes[(b * nr + j) * k / 2..][..k / 2];
                    for p in 0..k {
                        let code = (row[p / 2] >> (4 * (p % 2))) & 0xF;
                        // The first half of the columns takes the low nibbles, the second the high ones.
                        panel[p * nr / 2 + j % (nr / 2)] |= code << (4 * (j / (nr / 2)));
                    }
                    for g in 0..groups {
                        sc[g * nr + j] = scales[(b * nr + j) * groups + g];
                    }
                }
            });
        Packed4 {
            m,
            k,
            isa,
            codes: packed,
            scales: sc,
        }
    }

    /// `x [n, k]`, already rotated, times the matrix, into `[n, m]`.
    pub fn mul(&self, x: &[f32], n: usize) -> Vec<f32> {
        assert_eq!(x.len(), n * self.k);
        let mut out = vec![0f32; n * self.m];
        if n == 0 || self.m == 0 {
            return out;
        }
        let rows = self.isa.mr() * 4;
        out.par_chunks_mut(rows * self.m)
            .zip(x.par_chunks(rows * self.k))
            .for_each(|(o, x)| match self.isa {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: the instruction set was detected on this CPU.
                Isa::Avx512 => unsafe { block4_avx512(self, x, o) },
                #[cfg(target_arch = "x86_64")]
                // SAFETY: as above.
                Isa::Avx2 => unsafe { block4_avx2(self, x, o) },
                Isa::Neon => tiles4::<8, 8, 4, true>(self, x, o),
                _ => tiles4::<4, 8, 4, false>(self, x, o),
            });
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma")]
fn block4_avx512(w: &Packed4, x: &[f32], out: &mut [f32]) {
    tiles4::<12, 32, 16, true>(w, x, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn block4_avx2(w: &Packed4, x: &[f32], out: &mut [f32]) {
    tiles4::<6, 16, 8, true>(w, x, out)
}

/// `HALF` is `NR / 2`, the bytes of one input position in a panel.
#[inline(always)]
fn tiles4<const MR: usize, const NR: usize, const HALF: usize, const FMA: bool>(
    w: &Packed4,
    x: &[f32],
    out: &mut [f32],
) {
    let (k, m) = (w.k, w.m);
    let n = out.len() / m;
    let panels = w
        .codes
        .chunks_exact(HALF * k)
        .zip(w.scales.chunks_exact(NR * (k / BLOCK)));
    for (b, (codes, scales)) in panels.enumerate() {
        let (j0, cols) = (b * NR, NR.min(m - b * NR));
        let mut i = 0;
        while i + MR <= n {
            tile4::<MR, NR, HALF, FMA>(&x[i * k..], k, codes, scales, &mut out[i * m + j0..], m, cols);
            i += MR;
        }
        while i < n {
            tile4::<1, NR, HALF, FMA>(&x[i * k..], k, codes, scales, &mut out[i * m + j0..], m, cols);
            i += 1;
        }
    }
}

#[inline(always)]
fn tile4<const MR: usize, const NR: usize, const HALF: usize, const FMA: bool>(
    x: &[f32],
    k: usize,
    codes: &[u8],
    scales: &[f32],
    out: &mut [f32],
    m: usize,
    cols: usize,
) {
    let mut sum = [[0f32; NR]; MR];
    let groups = codes.as_chunks::<HALF>().0.as_chunks::<BLOCK>().0.iter();
    for (g, (codes, scale)) in groups.zip(scales.as_chunks::<NR>().0).enumerate() {
        let rows: [&[f32]; MR] = std::array::from_fn(|r| &x[r * k + g * BLOCK..][..BLOCK]);
        let mut acc = [[0f32; NR]; MR];
        for (p, w) in codes.iter().enumerate() {
            let mut wide = [0f32; NR];
            for c in 0..HALF {
                wide[c] = (((w[c] << 4) as i8) >> 4) as f32;
            }
            for c in 0..HALF {
                wide[HALF + c] = ((w[c] as i8) >> 4) as f32;
            }
            for r in 0..MR {
                let xv = rows[r][p];
                for c in 0..NR {
                    acc[r][c] = if FMA {
                        xv.mul_add(wide[c], acc[r][c])
                    } else {
                        acc[r][c] + xv * wide[c]
                    };
                }
            }
        }
        for r in 0..MR {
            for c in 0..NR {
                sum[r][c] += acc[r][c] * scale[c];
            }
        }
    }
    for (r, a) in sum.iter().enumerate() {
        out[r * m..][..cols].copy_from_slice(&a[..cols]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1 << 24) as f32 - 0.5
            })
            .collect()
    }

    #[test]
    fn every_path_matches_the_plain_product() {
        let mut isas = vec![Isa::Scalar, Isa::detect()];
        if Isa::detect() == Isa::Avx512 {
            isas.push(Isa::Avx2);
        }
        for isa in isas {
            for (n, k, m) in [(1, 5, 3), (13, 64, 33), (50, 96, 70)] {
                let x = data(n * k, 1);
                let w: Vec<bf16> = data(m * k, 2).into_iter().map(bf16::from_f32).collect();
                let got = Packed::new(isa, m, k, |j, p| w[j * k + p]).mul(&x, n);
                for i in 0..n {
                    for j in 0..m {
                        let want: f32 = (0..k).map(|p| x[i * k + p] * w[j * k + p].to_f32()).sum();
                        assert!((got[i * m + j] - want).abs() < 1e-4, "{isa:?} {n}x{k}x{m} at {i},{j}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_4_bit_product_is_the_one_of_the_dequantized_weights() {
        let (n, k, m) = (15, 256, 45);
        let x = data(n * k, 5);
        let codes: Vec<u8> = data(m * k / 2, 6).iter().map(|v| ((v + 0.5) * 255.0) as u8).collect();
        let scales: Vec<f32> = data(m * k / BLOCK, 7).iter().map(|v| v + 1.0).collect();
        let mut w = vec![0f32; m * k];
        for (g, out) in w.chunks_exact_mut(BLOCK).enumerate() {
            malleus_gguf::quant::dequant_int4(&codes[g * BLOCK / 2..][..BLOCK / 2], scales[g], out);
        }
        for isa in [Isa::Scalar, Isa::detect()] {
            let got = Packed4::new(isa, m, k, &codes, &scales).mul(&x, n);
            for i in 0..n {
                for j in 0..m {
                    let want: f32 = (0..k).map(|p| x[i * k + p] * w[j * k + p]).sum();
                    assert!((got[i * m + j] - want).abs() < 2e-3, "{isa:?} at {i},{j}");
                }
            }
        }
    }

    #[test]
    fn a_row_does_not_depend_on_its_neighbours() {
        let (n, k, m) = (31, 48, 40);
        let x = data(n * k, 3);
        let w = data(m * k, 4);
        let p = Packed::new(Isa::detect(), m, k, |j, q| w[j * k + q]);
        let all = p.mul(&x, n);
        for i in 0..n {
            assert_eq!(p.mul(&x[i * k..(i + 1) * k], 1), all[i * m..(i + 1) * m]);
        }
    }
}
