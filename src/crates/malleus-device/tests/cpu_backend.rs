//! The CPU backend through the seam the model uses: buffers, views, a kernel resolved by name, and the argument
//! checks that turn a signature mismatch into an error naming the kernel instead of a read at a random address.

use malleus_device::{Arg, DeviceBuffer, Kind, Module, Stream, init};

fn cpu() {
    init(Kind::Cpu).expect("init");
}

/// The ledger is process-wide, so the tests that read it must not run next to another test allocating.
/// `--test-threads=1` is not enough of a contract: this makes the order-independence hold in both modes.
static LEDGER: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn only() -> std::sync::MutexGuard<'static, ()> {
    LEDGER.lock().unwrap_or_else(|e| e.into_inner())
}

/// The tolerance of an MLS4 row against its f32 definition when the CPU runs it in W4A8 (#310): every activation
/// moves by at most half its group's int8 step, so the dot moves by at most `sum_g step_g / 2 * sum |w|` over the
/// group. With `MALLEUS_CPU_A8=0` the bound still holds.
fn a8_tol(ws: &[f64], xs: &[f64]) -> f64 {
    let mut tol = 1e-3;
    for (wg, xg) in ws.chunks(128).zip(xs.chunks(128)) {
        let amax = xg.iter().fold(0f64, |m, v| m.max(v.abs()));
        tol += 0.5 * amax / 127.0 * wg.iter().map(|w| w.abs()).sum::<f64>();
    }
    tol
}

#[test]
fn buffer_round_trip_and_views_share_the_allocation() {
    cpu();
    let _g = only();
    let mut b = DeviceBuffer::alloc(64).expect("alloc");
    b.upload(&[7u32; 16]).expect("upload");
    assert_eq!(b.download::<u32>(16).expect("download"), vec![7u32; 16]);

    let base = b.addr();
    let views = b.into_views(&[(0, 32), (32, 32)]);
    assert_eq!(views.len(), 2);
    assert_eq!(views[0].addr(), base);
    assert_eq!(views[1].addr(), base + 32);
    assert_eq!(views[1].download::<u32>(8).expect("download"), vec![7u32; 8]);
}

#[test]
fn memset_and_copy_between_buffers() {
    cpu();
    let _g = only();
    let mut dst = DeviceBuffer::zeroed(64).expect("zeroed");
    let mut src = DeviceBuffer::alloc(64).expect("alloc");
    src.upload(&[9u32; 16]).expect("upload");
    dst.copy_from(0, &src, 0, 64, &Stream::null()).expect("copy");
    assert_eq!(dst.download::<u32>(16).expect("download"), vec![9u32; 16]);
    dst.memset(0, &Stream::null()).expect("memset");
    assert_eq!(dst.download::<u32>(16).expect("download"), vec![0u32; 16]);
}

#[test]
fn a_kernel_runs_through_the_name() {
    cpu();
    let _g = only();
    let m = Module::load(&[]).expect("module");
    let k = m.function("bw_copy").expect("bw_copy exists on the CPU");
    let src = DeviceBuffer::from_slice(&[5u32; 16]).expect("src");
    let dst = DeviceBuffer::zeroed(64).expect("dst");
    // void bw_copy(uint4* dst, const uint4* src, uint64_t n)
    k.launch(
        (1, 1, 1),
        (256, 1, 1),
        0,
        &Stream::null(),
        &[(&dst).into(), (&src).into(), Arg::U64(4)],
    )
    .expect("launch");
    assert_eq!(dst.download::<u32>(16).expect("download"), vec![5u32; 16]);
}

#[test]
fn a_wrong_argument_count_names_the_kernel() {
    cpu();
    let _g = only();
    let m = Module::load(&[]).expect("module");
    let k = m.function("bw_copy").expect("bw_copy");
    let src = DeviceBuffer::from_slice(&[5u32; 16]).expect("src");
    let dst = DeviceBuffer::zeroed(64).expect("dst");
    let err = k
        .launch(
            (1, 1, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[(&dst).into(), (&src).into()],
        )
        .expect_err("two arguments are not the signature of bw_copy");
    let msg = err.to_string();
    assert!(msg.contains("bw_copy"), "{msg}");
    assert!(msg.contains("missing argument 2"), "{msg}");
}

#[test]
fn a_wrong_argument_type_is_an_error_not_memory() {
    cpu();
    let _g = only();
    let m = Module::load(&[]).expect("module");
    let k = m.function("bw_copy").expect("bw_copy");
    let src = DeviceBuffer::from_slice(&[5u32; 16]).expect("src");
    let dst = DeviceBuffer::zeroed(64).expect("dst");
    // n as f32: the signature wants u64
    let err = k
        .launch(
            (1, 1, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[(&dst).into(), (&src).into(), Arg::F32(4.0)],
        )
        .expect_err("f32 is not u64");
    assert!(err.to_string().contains("bw_copy"), "{err}");
}

#[test]
fn a_pointer_outside_any_allocation_is_rejected() {
    cpu();
    let _g = only();
    let m = Module::load(&[]).expect("module");
    let k = m.function("bw_copy").expect("bw_copy");
    let dst = DeviceBuffer::zeroed(64).expect("dst");
    let err = k
        .launch(
            (1, 1, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[(&dst).into(), Arg::Ptr(0xdead_0000), Arg::U64(4)],
        )
        .expect_err("a pointer we never handed out is not a buffer");
    assert!(err.to_string().contains("not inside a live CPU allocation"), "{err}");
}

#[test]
fn an_unknown_kernel_fails_at_lookup() {
    cpu();
    let _g = only();
    let m = Module::load(&[]).expect("module");
    let err = m.function("gemm_wmma").expect_err("wmma has no CPU implementation");
    assert!(err.to_string().contains("no CPU implementation"), "{err}");
}

#[test]
fn views_release_the_ledger_once_with_the_allocation() {
    cpu();
    let _g = only();
    let base = malleus_device::device_bytes_live();
    let b = DeviceBuffer::alloc(4096).expect("alloc");
    let after_alloc = malleus_device::device_bytes_live();
    assert!(after_alloc > base, "the allocation is on the ledger");
    let mut views = b.into_views(&[(0, 1024), (1024, 1024), (2048, 2048)]);
    // Views share one allocation: the ledger must not move while the memory is still there.
    assert_eq!(
        malleus_device::device_bytes_live(),
        after_alloc,
        "views do not move the ledger"
    );
    let middle = views.remove(1);
    drop(middle);
    assert_eq!(
        malleus_device::device_bytes_live(),
        after_alloc,
        "a dropped view does not free anything"
    );
    drop(views);
    assert_eq!(
        malleus_device::device_bytes_live(),
        base,
        "the last reference releases it once"
    );
    // ...and allocating again after that must not underflow the counter.
    let again = DeviceBuffer::alloc(4096).expect("alloc");
    assert_eq!(malleus_device::device_bytes_live(), base + 4096);
    drop(again);
    assert_eq!(malleus_device::device_bytes_live(), base);
}

/// The decode GEMV of the MLS4 format: 4-bit two's-complement codes LSB-first (level -8..=7), one fp16 scale per 128 weights,
/// activations already rotated. The reference below is the definition, computed in f64.
#[test]
fn gemv_mls4_matches_the_definition() {
    cpu();
    let _g = only();
    let (n, k) = (6usize, 256usize);
    let groups = k / 128;

    let mut codes = vec![0u8; n * (k / 2)];
    for (i, b) in codes.iter_mut().enumerate() {
        *b = (((i * 37 + 11) % 16) as u8) | ((((i * 53 + 7) % 16) as u8) << 4);
    }
    // Scales that fp16 holds exactly: 1.0 (0x3c00) and 0.5 (0x3800).
    let mut sc = vec![0u8; n * groups * 2];
    for row in 0..n {
        for g in 0..groups {
            let bits: u16 = if (row + g) % 2 == 0 { 0x3c00 } else { 0x3800 };
            sc[(row * groups + g) * 2..(row * groups + g) * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    let xr: Vec<f32> = (0..k).map(|i| ((i * 29 % 17) as f32 - 8.0) / 8.0).collect();

    let bq = DeviceBuffer::from_slice(&codes).expect("q");
    let bsc = DeviceBuffer::from_slice(&sc).expect("sc");
    let bx = DeviceBuffer::from_slice(&xr).expect("xr");
    let bout = DeviceBuffer::zeroed(n * 4).expect("out");

    let m = Module::load(&[]).expect("module");
    let kk = m.function("gemv_mls4").expect("gemv_mls4");
    // void gemv_mls4(float* out, const float* xr, const uint8_t* q, const __half* sc, int T, int N, int K, int accumulate)
    kk.launch(
        (1, 1, 1),
        (1, 1, 1),
        0,
        &Stream::null(),
        &[
            (&bout).into(),
            (&bx).into(),
            (&bq).into(),
            (&bsc).into(),
            Arg::I32(1),
            Arg::I32(n as i32),
            Arg::I32(k as i32),
            Arg::I32(0),
        ],
    )
    .expect("launch");
    let got: Vec<f32> = bout.download(n).expect("download");

    for row in 0..n {
        let mut want = 0f64;
        let (mut ws, mut xs) = (vec![0f64; k], vec![0f64; k]);
        for i in 0..k {
            let code = (codes[row * (k / 2) + i / 2] >> (4 * (i % 2))) & 0x0f;
            let scale = if (row + i / 128) % 2 == 0 { 1.0f64 } else { 0.5f64 };
            ws[i] = f64::from((((code << 4) as i8) >> 4) as i32) * scale;
            xs[i] = f64::from(xr[i]);
            want += ws[i] * xs[i];
        }
        let err = (f64::from(got[row]) - want).abs();
        assert!(
            err < a8_tol(&ws, &xs),
            "row {row}: got {} want {want} (err {err})",
            got[row]
        );
    }
}

/// T tokens through `gemv_mls4` (and `gemm_mls4`, the same CPU function) give, row for row, the single-token
/// result: the prompt pieces and the MTP head's stream rows go through this path.
#[test]
fn gemv_mls4_over_t_tokens_is_t_single_token_launches() {
    cpu();
    let _g = only();
    let (t, n, k) = (5usize, 6usize, 256usize);
    let codes: Vec<u8> = (0..n * k / 2).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let sc: Vec<u16> = (0..n * k / 128)
        .map(|i| if i % 2 == 0 { 0x3c00 } else { 0x3800 })
        .collect();
    let x: Vec<f32> = (0..t * k).map(|i| ((i * 29 % 17) as f32 - 8.0) / 8.0).collect();
    let (bq, bsc) = (
        DeviceBuffer::from_slice(&codes).expect("q"),
        DeviceBuffer::from_slice(&sc).expect("sc"),
    );
    let m = Module::load(&[]).expect("module");
    let run = |name: &str, xs: &[f32], rows: usize| -> Vec<f32> {
        let bx = DeviceBuffer::from_slice(xs).expect("x");
        let out = DeviceBuffer::zeroed(rows * n * 4).expect("out");
        m.function(name)
            .expect("kernel")
            .launch(
                (1, 1, 1),
                (1, 1, 1),
                0,
                &Stream::null(),
                &[
                    (&out).into(),
                    (&bx).into(),
                    (&bq).into(),
                    (&bsc).into(),
                    Arg::I32(rows as i32),
                    Arg::I32(n as i32),
                    Arg::I32(k as i32),
                    Arg::I32(0),
                ],
            )
            .expect("launch");
        out.download(rows * n).expect("download")
    };
    for name in ["gemv_mls4", "gemm_mls4"] {
        let all = run(name, &x, t);
        for tok in 0..t {
            let one = run("gemv_mls4", &x[tok * k..(tok + 1) * k], 1);
            assert_eq!(&all[tok * n..(tok + 1) * n], &one[..], "{name}, token {tok}");
        }
    }
}

/// Gated RMSNorm: one row of 128 per block, bf16 weights, `sig` choosing sigmoid over silu. Reference below.
#[test]
fn rmsnorm_gated_matches_the_definition() {
    cpu();
    let _g = only();
    const D: usize = 128;
    let rows = 3usize;
    let x: Vec<f32> = (0..rows * D).map(|i| ((i * 37 % 23) as f32 - 11.0) / 7.0).collect();
    let z: Vec<f32> = (0..rows * D).map(|i| ((i * 53 % 19) as f32 - 9.0) / 5.0).collect();
    // bf16 1.0 = 0x3f80, 0.5 = 0x3f00: exactly representable in bf16.
    let w: Vec<u16> = (0..D).map(|i| if i % 2 == 0 { 0x3f80 } else { 0x3f00 }).collect();
    let eps = 1e-6f32;

    let bx = DeviceBuffer::from_slice(&x).expect("x");
    let bz = DeviceBuffer::from_slice(&z).expect("z");
    let bw = DeviceBuffer::from_slice(&w).expect("w");
    let bout = DeviceBuffer::zeroed(rows * D * 4).expect("out");

    let m = Module::load(&[]).expect("module");
    let k = m.function("rmsnorm_gated").expect("rmsnorm_gated");
    k.launch(
        (rows as u32, 1, 1),
        (128, 1, 1),
        0,
        &Stream::null(),
        &[
            (&bout).into(),
            (&bx).into(),
            (&bz).into(),
            (&bw).into(),
            Arg::F32(eps),
            Arg::I32(0),
        ],
    )
    .expect("launch");
    let got: Vec<f32> = bout.download(rows * D).expect("download");

    for r in 0..rows {
        let ss: f64 = (0..D).map(|d| f64::from(x[r * D + d]).powi(2)).sum();
        let inv = 1.0 / (ss / D as f64 + f64::from(eps)).sqrt();
        for d in 0..D {
            let wd = if d % 2 == 0 { 1.0f64 } else { 0.5 };
            let zz = f64::from(z[r * D + d]);
            let silu = zz / (1.0 + (-zz).exp());
            let want = f64::from(x[r * D + d]) * inv * wd * silu;
            let err = (f64::from(got[r * D + d]) - want).abs();
            assert!(err < 1e-5, "row {r} d {d}: got {} want {want}", got[r * D + d]);
        }
    }
}

/// The embedding is a bf16 table lookup, one row per block.
#[test]
fn embed_bf16_matches_the_definition() {
    cpu();
    let _g = only();
    let (rows, h) = (2usize, 4usize);
    // bf16 1.0, 2.0, -1.0, 0.5: exactly representable.
    let table: Vec<u16> = vec![0x3f80, 0x4000, 0xbf80, 0x3f00, 0x4040, 0x4080, 0xc040, 0x3e80];
    let ids: Vec<i32> = vec![1, 0];
    let bt = DeviceBuffer::from_slice(&table).expect("table");
    let bi = DeviceBuffer::from_slice(&ids).expect("ids");
    let bout = DeviceBuffer::zeroed(rows * h * 4).expect("out");
    let m = Module::load(&[]).expect("module");
    m.function("embed_bf16")
        .expect("embed_bf16")
        .launch(
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[(&bout).into(), (&bt).into(), (&bi).into(), Arg::I32(h as i32)],
        )
        .expect("launch");
    let got: Vec<f32> = bout.download(rows * h).expect("download");
    let want = [3.0f32, 4.0, -3.0, 0.25, 1.0, 2.0, -1.0, 0.5];
    for (i, w) in want.iter().enumerate() {
        assert!((got[i] - w).abs() < 1e-6, "i {i}: got {} want {w}", got[i]);
    }
}

/// `out = x / rms(x) * (w + add_one)`, with `w` in bf16 and one row per block.
#[test]
fn rmsnorm_matches_the_definition() {
    cpu();
    let _g = only();
    let (rows, n) = (2usize, 256usize);
    let x: Vec<f32> = (0..rows * n).map(|i| ((i * 37 % 23) as f32 - 11.0) / 7.0).collect();
    let w: Vec<u16> = (0..n).map(|i| if i % 2 == 0 { 0x3f80 } else { 0x3f00 }).collect();
    let eps = 1e-6f32;
    let bx = DeviceBuffer::from_slice(&x).expect("x");
    let bw = DeviceBuffer::from_slice(&w).expect("w");
    let bout = DeviceBuffer::zeroed(rows * n * 4).expect("out");
    let m = Module::load(&[]).expect("module");
    m.function("rmsnorm")
        .expect("rmsnorm")
        .launch(
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[
                (&bout).into(),
                (&bx).into(),
                (&bw).into(),
                Arg::I32(n as i32),
                Arg::F32(eps),
                Arg::I32(1),
            ],
        )
        .expect("launch");
    let got: Vec<f32> = bout.download(rows * n).expect("download");
    for r in 0..rows {
        let ss: f64 = (0..n).map(|d| f64::from(x[r * n + d]).powi(2)).sum();
        let inv = 1.0 / (ss / n as f64 + f64::from(eps)).sqrt();
        for d in 0..n {
            let wd = if d % 2 == 0 { 1.0f64 } else { 0.5 };
            let want = f64::from(x[r * n + d]) * inv * (wd + 1.0);
            let err = (f64::from(got[r * n + d]) - want).abs();
            assert!(err < 1e-5, "row {r} d {d}: got {} want {want}", got[r * n + d]);
        }
    }
}

/// The fused-rotation GEMV: signs, 128-point Hadamard, stage as fp16, then the MLS4 row dot. Reference in f64.
fn mls4_fixture(n: usize, k: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>, Vec<i8>) {
    let groups = k / 128;
    let mut codes = vec![0u8; n * (k / 2)];
    for (i, b) in codes.iter_mut().enumerate() {
        *b = (((i * 37 + 11) % 16) as u8) | ((((i * 53 + 7) % 16) as u8) << 4);
    }
    let mut sc = vec![0u8; n * groups * 2];
    for row in 0..n {
        for g in 0..groups {
            let bits: u16 = if (row + g) % 2 == 0 { 0x3c00 } else { 0x3800 };
            sc[(row * groups + g) * 2..(row * groups + g) * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    let x: Vec<f32> = (0..k).map(|i| ((i * 29 % 17) as f32 - 8.0) / 8.0).collect();
    let signs: Vec<i8> = (0..128).map(|i| if (i * 7 + 3) % 5 == 0 { -1 } else { 1 }).collect();
    (codes, sc, x, signs)
}

fn rotated_f64(x: &[f32], signs: &[i8], k: usize) -> Vec<f64> {
    const S: f64 = 0.08838834764831845;
    let mut out = vec![0f64; k];
    for base in (0..k).step_by(128) {
        let mut cur: Vec<f64> = (0..128).map(|i| f64::from(x[base + i]) * f64::from(signs[i])).collect();
        let mut h = 1;
        while h < 128 {
            let mut next = vec![0f64; 128];
            for i in 0..128 {
                let j = i ^ h;
                next[i] = if i & h != 0 { cur[j] - cur[i] } else { cur[i] + cur[j] };
            }
            cur = next;
            h <<= 1;
        }
        for i in 0..128 {
            out[base + i] = cur[i] * S;
        }
    }
    out
}

#[test]
fn gemv_mls4_fused_rotation_matches_the_definition() {
    cpu();
    let _g = only();
    let (n, k) = (6usize, 256usize);
    let (codes, sc, x, signs) = mls4_fixture(n, k);
    let bq = DeviceBuffer::from_slice(&codes).expect("q");
    let bsc = DeviceBuffer::from_slice(&sc).expect("sc");
    let bx = DeviceBuffer::from_slice(&x).expect("x");
    let bs = DeviceBuffer::from_slice(&signs).expect("signs");
    let bout = DeviceBuffer::zeroed(n * 4).expect("out");
    let m = Module::load(&[]).expect("module");
    for name in ["gemv_mls4_l1", "gemv_mls4_r1"] {
        m.function(name)
            .expect(name)
            .launch(
                (1, 1, 1),
                (1, 1, 1),
                0,
                &Stream::null(),
                &[
                    (&bout).into(),
                    (&bx).into(),
                    (&bq).into(),
                    (&bsc).into(),
                    Arg::I32(1),
                    Arg::I32(n as i32),
                    Arg::I32(k as i32),
                    Arg::I32(0),
                    (&bs).into(),
                ],
            )
            .expect("launch");
        let got: Vec<f32> = bout.download(n).expect("download");
        let rot = rotated_f64(&x, &signs, k);
        for row in 0..n {
            let mut want = 0f64;
            let (mut ws, mut xs) = (vec![0f64; k], vec![0f64; k]);
            for i in 0..k {
                let code = (codes[row * (k / 2) + i / 2] >> (4 * (i % 2))) & 0x0f;
                let scale = if (row + i / 128) % 2 == 0 { 1.0f64 } else { 0.5 };
                // The staging buffer rounds the rotated activation to fp16.
                xs[i] = f64::from(half::f16::from_f32(rot[i] as f32).to_f32());
                ws[i] = f64::from((((code << 4) as i8) >> 4) as i32) * scale;
                want += ws[i] * xs[i];
            }
            let err = (f64::from(got[row]) - want).abs();
            assert!(
                err < a8_tol(&ws, &xs),
                "{name} row {row}: got {} want {want} (err {err})",
                got[row]
            );
        }
    }
}

#[test]
fn gemv_mls4_merged_maps_the_segments() {
    cpu();
    let _g = only();
    let (n, k) = (6usize, 128usize);
    let groups = 1usize;
    let (codes, sc, x, signs) = mls4_fixture(n, k);
    let bounds = [2usize, 4, 5];
    let bq = DeviceBuffer::from_slice(&codes).expect("q");
    let bsc = DeviceBuffer::from_slice(&sc).expect("sc");
    let bx = DeviceBuffer::from_slice(&x).expect("x");
    let bs = DeviceBuffer::from_slice(&signs).expect("signs");
    // out [0,2), o1 [2,4), o2 [4,5), o3 [5,6)
    let b0 = DeviceBuffer::zeroed(bounds[0] * 4).expect("out");
    let b1 = DeviceBuffer::zeroed((bounds[1] - bounds[0]) * 4).expect("o1");
    let b2 = DeviceBuffer::zeroed((bounds[2] - bounds[1]) * 4).expect("o2");
    let b3 = DeviceBuffer::zeroed((n - bounds[2]) * 4).expect("o3");
    let m = Module::load(&[]).expect("module");
    m.function("gemv_mls4_m1")
        .expect("gemv_mls4_m1")
        .launch(
            (1, 1, 1),
            (1, 1, 1),
            0,
            &Stream::null(),
            &[
                (&b0).into(),
                (&b1).into(),
                (&b2).into(),
                (&b3).into(),
                Arg::I32(bounds[0] as i32),
                Arg::I32(bounds[1] as i32),
                Arg::I32(bounds[2] as i32),
                (&bx).into(),
                (&bq).into(),
                (&bsc).into(),
                Arg::I32(1),
                Arg::I32(n as i32),
                Arg::I32(k as i32),
                (&bs).into(),
            ],
        )
        .expect("launch");
    let got = [
        b0.download::<f32>(bounds[0]).expect("out"),
        b1.download::<f32>(bounds[1] - bounds[0]).expect("o1"),
        b2.download::<f32>(bounds[2] - bounds[1]).expect("o2"),
        b3.download::<f32>(n - bounds[2]).expect("o3"),
    ];
    let rot = rotated_f64(&x, &signs, k);
    for row in 0..n {
        let mut want = 0f64;
        let (mut ws, mut xs) = (vec![0f64; k], vec![0f64; k]);
        for i in 0..k {
            let code = (codes[row * (k / 2) + i / 2] >> (4 * (i % 2))) & 0x0f;
            xs[i] = f64::from(half::f16::from_f32(rot[i] as f32).to_f32());
            ws[i] = f64::from((((code << 4) as i8) >> 4) as i32) * if row % 2 == 0 { 1.0 } else { 0.5 };
            want += ws[i] * xs[i];
        }
        let (seg, at) = if row < bounds[0] {
            (0, row)
        } else if row < bounds[1] {
            (1, row - bounds[0])
        } else if row < bounds[2] {
            (2, row - bounds[1])
        } else {
            (3, row - bounds[2])
        };
        let err = (f64::from(got[seg][at]) - want).abs();
        assert!(err < a8_tol(&ws, &xs), "row {row}: got {} want {want}", got[seg][at]);
    }
    let _ = groups;
}

#[test]
fn simple_kernels_match_their_definitions() {
    cpu();
    let _g = only();
    let m = Module::load(&[]).expect("module");
    // gemm_bf16: out[t,n] = sum_k x[t,k] * W[n,k]
    let (t, n, k) = (2usize, 3usize, 4usize);
    let x: Vec<f32> = (0..t * k).map(|i| (i as f32 - 3.0) / 4.0).collect();
    let w: Vec<u16> = (0..n * k).map(|i| if i % 2 == 0 { 0x3f80 } else { 0x3f00 }).collect();
    let bx = DeviceBuffer::from_slice(&x).expect("x");
    let bw = DeviceBuffer::from_slice(&w).expect("w");
    let bo = DeviceBuffer::zeroed(t * n * 4).expect("out");
    m.function("gemm_bf16")
        .expect("gemm_bf16")
        .launch(
            (1, 1, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[
                (&bo).into(),
                (&bx).into(),
                (&bw).into(),
                Arg::I32(t as i32),
                Arg::I32(n as i32),
                Arg::I32(k as i32),
                Arg::I32(0),
            ],
        )
        .expect("launch");
    let got: Vec<f32> = bo.download(t * n).expect("download");
    for tt in 0..t {
        for nn in 0..n {
            let mut want = 0f64;
            for kk in 0..k {
                let wv = if kk % 2 == 0 { 1.0 } else { 0.5 };
                want += f64::from(x[tt * k + kk]) * wv;
            }
            let err = (f64::from(got[tt * n + nn]) - want).abs();
            assert!(err < 1e-6, "gemm_bf16 {tt},{nn}: got {} want {want}", got[tt * n + nn]);
        }
    }

    // silu_mul, in place on `gate`
    let g: Vec<f32> = vec![0.5, -1.0, 2.0];
    let u: Vec<f32> = vec![1.0, 2.0, -1.0];
    let bg = DeviceBuffer::from_slice(&g).expect("gate");
    let bu = DeviceBuffer::from_slice(&u).expect("up");
    m.function("silu_mul")
        .expect("silu_mul")
        .launch(
            (1, 1, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[(&bg).into(), (&bg).into(), (&bu).into(), Arg::I32(3)],
        )
        .expect("launch");
    let got: Vec<f32> = bg.download(3).expect("download");
    for i in 0..3 {
        let want = g[i] / (1.0 + (-g[i]).exp()) * u[i];
        assert!((got[i] - want).abs() < 1e-6, "silu_mul {i}: got {} want {want}", got[i]);
    }

    // attn_gate: attn[t,h,d] *= sigmoid(qproj[t,h,256+d])
    let (tt, nh) = (1usize, 2usize);
    let mut attn = vec![2.0f32; tt * nh * 256];
    let mut qp = vec![0f32; tt * nh * 512];
    for (i, v) in qp.iter_mut().enumerate() {
        *v = if i % 512 >= 256 { (i % 7) as f32 - 3.0 } else { 1.0 };
    }
    let ba = DeviceBuffer::from_slice(&attn).expect("attn");
    let bq = DeviceBuffer::from_slice(&qp).expect("qproj");
    m.function("attn_gate")
        .expect("attn_gate")
        .launch(
            (1, 1, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[(&ba).into(), (&bq).into(), Arg::I32(tt as i32), Arg::I32(nh as i32)],
        )
        .expect("launch");
    got_attn(&ba, &mut attn, &qp, tt, nh);
    let _ = &mut attn;

    // logits_argmax and _rows: first maximum, ties by index
    let rows = 2usize;
    let cols = 5usize;
    let logits: Vec<f32> = vec![0.1, 3.0, 3.0, 2.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0];
    let bl = DeviceBuffer::from_slice(&logits).expect("logits");
    let bids = DeviceBuffer::zeroed(rows * 4).expect("ids");
    m.function("logits_argmax_rows")
        .expect("logits_argmax_rows")
        .launch(
            (rows as u32, 1, 1),
            (1024, 1, 1),
            0,
            &Stream::null(),
            &[(&bids).into(), (&bl).into(), Arg::I32(cols as i32)],
        )
        .expect("launch");
    let ids: Vec<i32> = bids.download(rows).expect("download");
    assert_eq!(ids, vec![1, 0]);
}

fn got_attn(b: &DeviceBuffer, orig: &mut [f32], qp: &[f32], t: usize, nh: usize) {
    let got: Vec<f32> = b.download(t * nh * 256).expect("download");
    for i in 0..t * nh * 256 {
        let h = (i / 256) % nh;
        let d = i % 256;
        let tt = i / (nh * 256);
        let want = orig[i] / (1.0 + (-qp[tt * nh * 512 + h * 512 + 256 + d]).exp());
        assert!(
            (got[i] - want).abs() < 1e-6,
            "attn_gate {i}: got {} want {want}",
            got[i]
        );
        orig[i] = got[i];
    }
}

/// `conv_qk_norm` (depthwise conv + SiLU + q/k L2 norm) and `conv_state_save` (the last 3 inputs).
#[test]
fn conv_qk_norm_and_state_save_match_the_definition() {
    cpu();
    let _g = only();
    let (t, nk) = (2usize, 1usize);
    let c = nk * 256 + 128; // q, k, v: three groups of 128
    let w: Vec<u16> = (0..c * 4)
        .map(|i| match i % 4 {
            0 => 0x3f80, // 1.0
            1 => 0x3f00, // 0.5
            2 => 0xbf80, // -1.0
            _ => 0x3e80, // 0.25
        })
        .collect();
    let state: Vec<f32> = (0..c * 3).map(|i| ((i * 13 % 11) as f32 - 5.0) / 7.0).collect();
    let x: Vec<f32> = (0..t * c).map(|i| ((i * 29 % 17) as f32 - 8.0) / 8.0).collect();
    let bw = DeviceBuffer::from_slice(&w).expect("w");
    let bs = DeviceBuffer::from_slice(&state).expect("state");
    let bx = DeviceBuffer::from_slice(&x).expect("in");
    let bo = DeviceBuffer::zeroed(t * c * 4).expect("out");
    let m = Module::load(&[]).expect("module");
    m.function("conv_qk_norm")
        .expect("conv_qk_norm")
        .launch(
            ((t * (c / 128)) as u32, 1, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[
                (&bo).into(),
                (&bx).into(),
                (&bw).into(),
                (&bs).into(),
                Arg::I32(t as i32),
                Arg::I32(c as i32),
                Arg::I32(nk as i32),
            ],
        )
        .expect("launch");
    let got: Vec<f32> = bo.download(t * c).expect("download");
    let wf = |i: usize| half::bf16::from_bits(w[i]).to_f32();
    let mut want = vec![0f32; t * c];
    for tt in 0..t {
        for grp in 0..c / 128 {
            let mut y = [0f32; 128];
            for (i, slot) in y.iter_mut().enumerate() {
                let ch = grp * 128 + i;
                let mut acc = 0f32;
                for j in 0..4 {
                    let p = tt as i64 - 3 + j as i64;
                    let xv = if p >= 0 {
                        x[p as usize * c + ch]
                    } else {
                        state[ch * 3 + (p + 3) as usize]
                    };
                    acc += wf(ch * 4 + j) * xv;
                }
                *slot = acc / (1.0 + (-acc).exp());
            }
            if grp < 2 * nk {
                let ss: f32 = y.iter().map(|v| v * v).sum();
                let inv = (ss + 1e-6).sqrt().recip();
                let scale = if grp < nk { inv * (128f32).sqrt().recip() } else { inv };
                for v in &mut y {
                    *v *= scale;
                }
            }
            for (i, v) in y.iter().enumerate() {
                want[tt * c + grp * 128 + i] = *v;
            }
        }
    }
    for i in 0..t * c {
        assert!(
            (got[i] - want[i]).abs() < 1e-5,
            "conv_qk_norm {i}: got {} want {}",
            got[i],
            want[i]
        );
    }

    // State: T=2 keeps [old2, in0, in1] per channel.
    m.function("conv_state_save")
        .expect("conv_state_save")
        .launch(
            (c.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[
                (&bx).into(),
                (&bs).into(),
                Arg::I32(t as i32),
                Arg::I32(c as i32),
                Arg::U64(0),
            ],
        )
        .expect("launch");
    let st: Vec<f32> = bs.download(c * 3).expect("download");
    for ch in 0..c {
        assert!((st[ch * 3] - state[ch * 3 + 2]).abs() < 1e-6, "state {ch},0");
        assert!((st[ch * 3 + 1] - x[ch]).abs() < 1e-6, "state {ch},1");
        assert!((st[ch * 3 + 2] - x[c + ch]).abs() < 1e-6, "state {ch},2");
    }
}

#[test]
fn deltanet_gates_match_the_definition() {
    cpu();
    let _g = only();
    let (t, h, ld, boff) = (2usize, 2usize, 2usize, 0usize);
    let a: Vec<f32> = (0..t * ld).map(|i| (i as f32 - 2.5) / 3.0).collect();
    let b: Vec<f32> = (0..t * ld).map(|i| (i as f32 * 1.5 - 1.0) / 2.0).collect();
    let a_log: Vec<u16> = vec![0x3f80, 0x3f00]; // 1.0, 0.5
    let dt: Vec<u16> = vec![0x3f00, 0x3e80]; // 0.5, 0.25
    let ba = DeviceBuffer::from_slice(&a).expect("a");
    let bb = DeviceBuffer::from_slice(&b).expect("b");
    let bal = DeviceBuffer::from_slice(&a_log).expect("a_log");
    let bdt = DeviceBuffer::from_slice(&dt).expect("dt");
    let bbeta = DeviceBuffer::zeroed(t * h * 4).expect("beta");
    let bg = DeviceBuffer::zeroed(t * h * 4).expect("g");
    let m = Module::load(&[]).expect("module");
    m.function("deltanet_gates")
        .expect("deltanet_gates")
        .launch(
            ((t * h).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[
                (&bbeta).into(),
                (&bg).into(),
                (&ba).into(),
                (&bb).into(),
                (&bal).into(),
                (&bdt).into(),
                Arg::I32(t as i32),
                Arg::I32(h as i32),
                Arg::I32(ld as i32),
                Arg::I32(boff as i32),
            ],
        )
        .expect("launch");
    let beta: Vec<f32> = bbeta.download(t * h).expect("download");
    let g: Vec<f32> = bg.download(t * h).expect("download");
    for i in 0..t * h {
        let hh = i % h;
        let tt = i / h;
        let want_beta = 1.0 / (1.0 + (-b[tt * ld + boff + hh]).exp());
        assert!((beta[i] - want_beta).abs() < 1e-6, "beta {i}");
        let x = a[tt * ld + hh] + half::bf16::from_bits(dt[hh]).to_f32();
        let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
        let want_g = -half::bf16::from_bits(a_log[hh]).to_f32().exp() * sp;
        assert!((g[i] - want_g).abs() < 1e-6, "g {i}: got {} want {want_g}", g[i]);
    }
}

#[test]
fn deltanet_scan_matches_the_definition() {
    cpu();
    let _g = only();
    let (t, nk, nv) = (2usize, 1usize, 1usize);
    let dim = nk * 256 + nv * 128;
    let qkv: Vec<f32> = (0..t * dim).map(|i| ((i * 31 % 19) as f32 - 9.0) / 9.0).collect();
    let beta = vec![0.25f32, 0.75];
    let g = vec![-0.5f32, -1.5];
    let state: Vec<f32> = (0..nv * 128 * 128)
        .map(|i| ((i * 17 % 13) as f32 - 6.0) / 6.0)
        .collect();
    let bq = DeviceBuffer::from_slice(&qkv).expect("qkv");
    let bb = DeviceBuffer::from_slice(&beta).expect("beta");
    let bg = DeviceBuffer::from_slice(&g).expect("g");
    let bs = DeviceBuffer::from_slice(&state).expect("state");
    let bo = DeviceBuffer::zeroed(t * nv * 128 * 4).expect("out");
    let m = Module::load(&[]).expect("module");
    m.function("deltanet_scan")
        .expect("deltanet_scan")
        .launch(
            ((nv * 8) as u32, 1, 1),
            (32, 1, 1),
            0,
            &Stream::null(),
            &[
                (&bo).into(),
                (&bq).into(),
                (&bb).into(),
                (&bg).into(),
                (&bs).into(),
                Arg::I32(t as i32),
                Arg::I32(nv as i32),
                Arg::I32(nk as i32),
                Arg::U64(0),
                Arg::I32(0),
                Arg::U64(0),
            ],
        )
        .expect("launch");

    let mut st: Vec<f64> = state.iter().map(|&v| f64::from(v)).collect();
    let mut out = vec![0f32; t * nv * 128];
    for tt in 0..t {
        let row = tt * dim;
        let q: Vec<f64> = (0..128).map(|i| f64::from(qkv[row + i])).collect();
        let k: Vec<f64> = (0..128).map(|i| f64::from(qkv[row + nk * 128 + i])).collect();
        let v: Vec<f64> = (0..128).map(|i| f64::from(qkv[row + nk * 256 + i])).collect();
        let e = f64::from(g[tt]).exp();
        let b = f64::from(beta[tt]);
        for s in &mut st {
            *s *= e;
        }
        for val in 0..128 {
            let mut kv = 0f64;
            for key in 0..128 {
                kv += st[key * 128 + val] * k[key];
            }
            let delta = b * (v[val] - kv);
            let mut o = 0f64;
            for key in 0..128 {
                st[key * 128 + val] += k[key] * delta;
                o += st[key * 128 + val] * q[key];
            }
            out[tt * 128 + val] = o as f32;
        }
    }
    let got_out: Vec<f32> = bo.download(t * nv * 128).expect("download");
    let got_state: Vec<f32> = bs.download(nv * 128 * 128).expect("download");
    for i in 0..t * 128 {
        assert!(
            (got_out[i] - out[i]).abs() < 2e-3,
            "out {i}: got {} want {}",
            got_out[i],
            out[i]
        );
    }
    for i in 0..st.len() {
        assert!(
            (f64::from(got_state[i]) - st[i]).abs() < 2e-2,
            "state {i}: got {} want {}",
            got_state[i],
            st[i]
        );
    }

    // The speculative record path is not carried on the CPU yet: it has to say so, not write a state.
    let err = m
        .function("deltanet_scan")
        .expect("deltanet_scan")
        .launch(
            ((nv * 8) as u32, 1, 1),
            (32, 1, 1),
            0,
            &Stream::null(),
            &[
                (&bo).into(),
                (&bq).into(),
                (&bb).into(),
                (&bg).into(),
                (&bs).into(),
                Arg::I32(t as i32),
                Arg::I32(nv as i32),
                Arg::I32(nk as i32),
                Arg::U64(0),
                Arg::I32(1),
                Arg::U64(0),
            ],
        )
        .expect_err("the speculative record path is not implemented");
    assert!(err.to_string().contains("deltanet_scan"), "{err}");
}

fn put_half(buf: &mut [u16], idx: usize, bits: u16) {
    buf[idx] = bits;
}

fn kc_index(kh: usize, ctx: usize, key: usize, d: usize) -> usize {
    kh * ctx * 256 + (key / 32) * 256 * 32 + (d / 8) * 256 + (key % 32) * 8 + (d % 8)
}

fn vt_index(kh: usize, ctx: usize, key: usize, d: usize) -> usize {
    kh * ctx * 256 + (key / 32) * 256 * 32 + ((key % 32) / 8) * 256 * 8 + d * 8 + (key % 8)
}

/// `attn_prep`: RMSNorm of q/k, three-axis partial NeoX rope and the blocked fp16 K/V cache. The reference is
/// independent and in f64; the cache is compared within one fp16 ulp.
#[test]
fn attn_prep_matches_the_definition() {
    cpu();
    let _g = only();
    let (t, nh, nkv, ctx, rot, sec_h, sec_w) = (2usize, 2usize, 2usize, 64usize, 64usize, 8usize, 8usize);
    let cache_pos0 = 3usize;
    let qp: Vec<f32> = (0..t * nh * 512)
        .map(|i| ((i * 37 % 23) as f32 - 11.0) / 11.0)
        .collect();
    let kp: Vec<f32> = (0..t * nkv * 256).map(|i| ((i * 29 % 19) as f32 - 9.0) / 9.0).collect();
    let vp: Vec<f32> = (0..t * nkv * 256).map(|i| ((i * 17 % 13) as f32 - 6.0) / 6.0).collect();
    let qn: Vec<u16> = (0..256)
        .map(|i| {
            if i % 3 == 0 {
                0x3f80
            } else if i % 3 == 1 {
                0x3f00
            } else {
                0xbf80
            }
        })
        .collect();
    let kn: Vec<u16> = (0..256)
        .map(|i| {
            if i % 3 == 0 {
                0x3f00
            } else if i % 3 == 1 {
                0xbf80
            } else {
                0x3f80
            }
        })
        .collect();
    // Different positions on the three axes: a section mix-up changes the angles.
    let pos: Vec<i32> = vec![5, 7, 11, 13, 17, 19];
    let half = rot / 2;
    let invf: Vec<f32> = (0..half).map(|j| 0.1 / (j as f32 + 1.0)).collect();
    let eps = 1e-6f32;
    let theta = 1e6f32;
    let bq = DeviceBuffer::from_slice(&qp).expect("qproj");
    let bk = DeviceBuffer::from_slice(&kp).expect("kproj");
    let bv = DeviceBuffer::from_slice(&vp).expect("vproj");
    let bqn = DeviceBuffer::from_slice(&qn).expect("qn");
    let bkn = DeviceBuffer::from_slice(&kn).expect("kn");
    let bpos = DeviceBuffer::from_slice(&pos).expect("pos");
    let bcp = DeviceBuffer::from_slice(&[cache_pos0 as i32]).expect("cache_pos0");
    let binf = DeviceBuffer::from_slice(&invf).expect("invf");
    let bo = DeviceBuffer::zeroed(t * nh * 256 * 4).expect("q_out");
    let kc = vec![0u16; nkv * ctx * 256];
    let vt = vec![0u16; nkv * ctx * 256];
    let vr = vec![0u16; (cache_pos0 + t) * nkv * 256];
    let bkc = DeviceBuffer::from_slice(&kc).expect("kc");
    let bvt = DeviceBuffer::from_slice(&vt).expect("vt");
    let bvr = DeviceBuffer::from_slice(&vr).expect("vr");
    let m = Module::load(&[]).expect("module");
    m.function("attn_prep")
        .expect("attn_prep")
        .launch(
            (t as u32, (nh + nkv) as u32, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[
                (&bo).into(),
                (&bkc).into(),
                (&bvt).into(),
                (&bq).into(),
                (&bk).into(),
                (&bv).into(),
                (&bqn).into(),
                (&bkn).into(),
                (&bpos).into(),
                (&bcp).into(),
                Arg::I32(nh as i32),
                Arg::I32(nkv as i32),
                Arg::F32(eps),
                Arg::F32(theta),
                Arg::I32(rot as i32),
                Arg::I32(sec_h as i32),
                Arg::I32(sec_w as i32),
                Arg::I32(ctx as i32),
                (&bvr).into(),
                (&binf).into(),
            ],
        )
        .expect("launch");
    let got_q: Vec<f32> = bo.download(t * nh * 256).expect("download");
    let got_kc: Vec<u16> = bkc.download(nkv * ctx * 256).expect("download");
    let got_vt: Vec<u16> = bvt.download(nkv * ctx * 256).expect("download");
    let got_vr: Vec<u16> = bvr.download((cache_pos0 + t) * nkv * 256).expect("download");

    let bf = |bits: u16| half::bf16::from_bits(bits).to_f32();
    let rope = |x: &[f32], ti: usize, w: &[u16]| -> Vec<f32> {
        let mut y = vec![0f32; 256];
        let ss: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv = (1.0 / (ss / 256.0 + f64::from(eps)).sqrt()) as f32;
        for d in 0..256 {
            y[d] = x[d] * inv * (1.0 + bf(w[d]));
        }
        let mut ys = y.clone();
        for d in 0..rot {
            let j = d % half;
            let axis = if j % 3 == 1 && j < sec_h * 3 {
                1
            } else if j % 3 == 2 && j < sec_w * 3 {
                2
            } else {
                0
            };
            let p = f64::from(pos[ti * 3 + axis]);
            let ang = p * f64::from(invf[j]);
            let (s, c) = ang.sin_cos();
            let (s, c) = (s as f32, c as f32);
            ys[d] = if d < half {
                y[d] * c - y[d + half] * s
            } else {
                y[d] * c + y[d - half] * s
            };
        }
        ys
    };
    let close_q = |got: f32, want: f32, what: &str| {
        let tol = 1e-4 * want.abs().max(1.0);
        assert!((got - want).abs() <= tol, "{what}: got {got} want {want}");
    };
    let close_f16 = |got: u16, want: f32, what: &str| {
        let want_bits = half::f16::from_f32(want);
        let next = half::f16::from_bits(want_bits.to_bits().wrapping_add(1)).to_f32();
        let ulp = (next - want_bits.to_f32()).abs().max(1e-7);
        let g = half::f16::from_bits(got).to_f32();
        assert!(
            (g - want_bits.to_f32()).abs() <= ulp * 1.5,
            "{what}: got {g} (0x{got:04x}) want {want_bits} (0x{:04x})",
            want_bits.to_bits()
        );
    };

    for ti in 0..t {
        for hh in 0..nh {
            let row = &qp[(ti * nh + hh) * 512..(ti * nh + hh) * 512 + 256];
            let want = rope(row, ti, &qn);
            for d in 0..256 {
                close_q(got_q[(ti * nh + hh) * 256 + d], want[d], &format!("q {ti},{hh},{d}"));
            }
        }
        for kh in 0..nkv {
            let row = &kp[(ti * nkv + kh) * 256..(ti * nkv + kh) * 256 + 256];
            let want = rope(row, ti, &kn);
            let p = cache_pos0 + ti;
            for d in 0..256 {
                close_f16(got_kc[kc_index(kh, ctx, p, d)], want[d], &format!("kc {ti},{kh},{d}"));
                let vbits = half::f16::from_f32(vp[(ti * nkv + kh) * 256 + d]);
                close_f16(
                    got_vt[vt_index(kh, ctx, p, d)],
                    vbits.to_f32(),
                    &format!("vt {ti},{kh},{d}"),
                );
                let vr_at = (p * nkv + kh) * 256 + d;
                close_f16(got_vr[vr_at], vbits.to_f32(), &format!("vr {ti},{kh},{d}"));
            }
        }
    }
}

/// Split-key attention and its combine: flash-decoding over 256-key splits, GQA head mapping, fp16 K/V layouts.
#[test]
fn attention_split_and_combine_match_the_definition() {
    cpu();
    let _g = only();
    let (nh, nkv, ctx, cache_pos0, t) = (4usize, 2usize, 512usize, 300usize, 1usize);
    let nsplit = (cache_pos0 + t).div_ceil(256);
    assert_eq!(nsplit, 2);
    let nkeys = cache_pos0 + t;
    let mut kc = vec![0u16; nkv * ctx * 256];
    let mut vt = vec![0u16; nkv * ctx * 256];
    for kh in 0..nkv {
        for key in 0..nkeys {
            for d in 0..256 {
                let k = ((kh * 131 + key * 17 + d * 7) % 29) as f32 / 29.0 - 0.5;
                put_half(&mut kc, kc_index(kh, ctx, key, d), half::f16::from_f32(k).to_bits());
                let v = ((kh * 71 + key * 13 + d * 5) % 31) as f32 / 31.0 - 0.5;
                put_half(&mut vt, vt_index(kh, ctx, key, d), half::f16::from_f32(v).to_bits());
            }
        }
    }
    let q: Vec<f32> = (0..nh * 256).map(|i| ((i * 23 % 17) as f32 - 8.0) / 8.0).collect();
    let scale = 0.1f32;
    let bq = DeviceBuffer::from_slice(&q).expect("q");
    let bkc = DeviceBuffer::from_slice(&kc).expect("kc");
    let bvt = DeviceBuffer::from_slice(&vt).expect("vt");
    let bcp = DeviceBuffer::from_slice(&[cache_pos0 as i32]).expect("cache_pos0");
    let part = DeviceBuffer::zeroed(nh * nsplit * 258 * 4).expect("part");
    let out = DeviceBuffer::zeroed(nh * 256 * 4).expect("out");
    let m = Module::load(&[]).expect("module");
    m.function("attention_split")
        .expect("attention_split")
        .launch(
            (nh as u32, nsplit as u32, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[
                (&part).into(),
                (&bq).into(),
                (&bkc).into(),
                (&bvt).into(),
                (&bcp).into(),
                Arg::I32(nh as i32),
                Arg::I32(nkv as i32),
                Arg::F32(scale),
                Arg::I32(ctx as i32),
                Arg::I32(nsplit as i32),
                Arg::U64(0),
                Arg::I32(1),
                Arg::I32(1),
            ],
        )
        .expect("launch");
    m.function("attention_combine")
        .expect("attention_combine")
        .launch(
            (nh as u32, 1, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[(&out).into(), (&part).into(), Arg::I32(nsplit as i32)],
        )
        .expect("launch");
    let got: Vec<f32> = out.download(nh * 256).expect("download");
    for h in 0..nh {
        let kh = h / (nh / nkv);
        let mut sc = vec![0f64; nkeys];
        let mut m = f64::NEG_INFINITY;
        for key in 0..nkeys {
            let mut s = 0f64;
            for d in 0..256 {
                let kv = half::f16::from_bits(kc[kc_index(kh, ctx, key, d)]).to_f32();
                s += f64::from(q[h * 256 + d]) * f64::from(scale) * f64::from(kv);
            }
            sc[key] = s;
            m = m.max(s);
        }
        let mut l = 0f64;
        let mut o = vec![0f64; 256];
        for key in 0..nkeys {
            let p = (sc[key] - m).exp();
            l += p;
            for d in 0..256 {
                let vv = half::f16::from_bits(vt[vt_index(kh, ctx, key, d)]).to_f32();
                o[d] += p * f64::from(vv);
            }
        }
        for d in 0..256 {
            let want = o[d] / l;
            assert!(
                (f64::from(got[h * 256 + d]) - want).abs() < 2e-3,
                "h {h} d {d}: got {} want {want}",
                got[h * 256 + d]
            );
        }
    }
}

/// The #201 class, mechanically: three launches in `kernel-test` passed the argument lists their kernels had
/// *before* a change, and `hipModuleLaunchKernel` walked them through the signature, so a stale list ran a wrong
/// kernel instead of failing. Here every kernel the CPU implements is looked up in `src/kernels/*.hip` and the
/// argument counts must agree.
#[test]
fn every_cpu_kernel_has_the_argument_count_of_its_hip_signature() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels");
    let mut all = String::new();
    for entry in std::fs::read_dir(&dir).expect("kernels/").flatten() {
        if entry.path().extension().and_then(|e| e.to_str()) == Some("hip") {
            // A doc comment can mention a kernel by name (`out = rmsnorm(x) * w`): only code declares one.
            let text = std::fs::read_to_string(entry.path()).unwrap_or_default();
            for line in text.lines() {
                all.push_str(line.split("//").next().unwrap_or(""));
                all.push('\n');
            }
        }
    }

    for (name, ours) in malleus_device::cpu_kernel_arities() {
        // A declaration may carry `__launch_bounds__(…)` between `void` and the name, so match ` name(`: the
        // `.hip` files declare kernels and do not call them.
        let needle = format!(" {name}(");
        // `gemv_mls4_l1` and `_m1` come from `GEMV4_HL(1)`, `hc_down4_2` from `HC_DOWN4(2)`: the declaration spells
        // the number as a token paste (`##TT`, `##CH`). Match the macro body, since the argument list is the one
        // every instantiation is declared with.
        let generated = name.trim_end_matches(|c: char| c.is_ascii_digit());
        let macro_needle = format!(" {generated}##");
        let found = if all.contains(&needle) {
            all.find(&needle).map(|at| (at, needle.len()))
        } else if generated.len() < name.len() {
            all.find(&macro_needle)
                .and_then(|at| all[at..].find('(').map(|open| (at, open + 1)))
        } else {
            None
        };
        let Some((at, matched)) = found else {
            panic!("`{name}` is implemented on the CPU and is not declared in any .hip file");
        };
        // Balance the parameter list from the opening parenthesis (signatures wrap over lines).
        let open = at + matched - 1;
        let mut depth = 0i32;
        let mut end = None;
        for (i, c) in all[open..].char_indices() {
            match c {
                '(' | '<' | '[' => depth += 1,
                ')' | '>' | ']' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(open + i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let params = &all[open + 1..end.expect("closed parameter list")];
        let (mut n, mut d, mut in_template) = (1usize, 0i32, false);
        for c in params.chars() {
            match c {
                '<' => in_template = true,
                '>' => in_template = false,
                ',' if !in_template && d == 0 => n += 1,
                '(' | '[' => d += 1,
                ')' | ']' => d -= 1,
                _ => {}
            }
        }
        assert_eq!(
            ours, n,
            "`{name}`: the CPU implementation expects {ours} arguments, the HIP signature declares {n}"
        );
    }
}

/// Not a gate: the GEMV the decode actually launches (fused rotation, merged form is the same row loop) at a size
/// worth timing. Run with
/// `cargo test -p malleus-device --no-default-features --features cpu --release -- --ignored --nocapture gemv_mls4_decode_throughput`.
#[test]
#[ignore]
fn gemv_mls4_decode_throughput() {
    cpu();
    let _g = only();
    let (n, k) = (4096usize, 8192usize);
    let (q, sc, x, signs) = mls4_fixture(n, k);
    let bq = DeviceBuffer::from_slice(&q).expect("q");
    let bsc = DeviceBuffer::from_slice(&sc).expect("sc");
    let bx = DeviceBuffer::from_slice(&x).expect("x");
    let bs = DeviceBuffer::from_slice(&signs).expect("signs");
    let bout = DeviceBuffer::zeroed(n * 4).expect("out");
    let m = Module::load(&[]).expect("module");
    let kk = m.function("gemv_mls4_l1").expect("gemv_mls4_l1");
    let args = [
        (&bout).into(),
        (&bx).into(),
        (&bq).into(),
        (&bsc).into(),
        Arg::I32(1),
        Arg::I32(n as i32),
        Arg::I32(k as i32),
        Arg::I32(0),
        (&bs).into(),
    ];
    let bytes = (n * (k / 2)) as f64 / 1e9;
    let mut best = f64::MAX;
    for _ in 0..7 {
        let t = std::time::Instant::now();
        kk.launch((1, 1, 1), (1, 1, 1), 0, &Stream::null(), &args)
            .expect("launch");
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!(
        "gemv_mls4_l1 CPU: N={n} K={k}, {:.0} MB of 4-bit weights, {:.2} GB/s (best of 7), rotation + fp16 staging included",
        bytes * 1e3,
        bytes / best
    );
}

/// Not a gate: the decode GEMV at a size worth timing, to have a number instead of an opinion. Run with
/// `cargo test -p malleus-device --no-default-features --features cpu --release -- --ignored --nocapture gemv_throughput`.
#[test]
#[ignore]
fn gemv_throughput() {
    cpu();
    let _g = only();
    let (n, k) = (4096usize, 8192usize);
    let groups = k / 128;
    let mut q = vec![0u8; n * (k / 2)];
    for (i, b) in q.iter_mut().enumerate() {
        *b = ((i * 37) % 16) as u8 | ((((i * 53) % 16) as u8) << 4);
    }
    let mut sc = vec![0u8; n * groups * 2];
    for row in 0..n {
        for g in 0..groups {
            let bits: u16 = 0x3800; // 0.5, exact in fp16
            sc[(row * groups + g) * 2..(row * groups + g) * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    let xr: Vec<f32> = (0..k).map(|i| ((i * 29 % 17) as f32 - 8.0) / 8.0).collect();
    let bq = DeviceBuffer::from_slice(&q).expect("q");
    let bsc = DeviceBuffer::from_slice(&sc).expect("sc");
    let bx = DeviceBuffer::from_slice(&xr).expect("xr");
    let bout = DeviceBuffer::zeroed(n * 4).expect("out");
    let m = Module::load(&[]).expect("module");
    let kk = m.function("gemv_mls4").expect("gemv_mls4");
    let args = [
        (&bout).into(),
        (&bx).into(),
        (&bq).into(),
        (&bsc).into(),
        Arg::I32(1),
        Arg::I32(n as i32),
        Arg::I32(k as i32),
        Arg::I32(0),
    ];
    let bytes = (n * (k / 2)) as f64 / 1e9;
    let mut best = f64::MAX;
    for _ in 0..7 {
        let t = std::time::Instant::now();
        kk.launch((1, 1, 1), (1, 1, 1), 0, &Stream::null(), &args)
            .expect("launch");
        let dt = t.elapsed().as_secs_f64();
        best = best.min(dt);
    }
    println!(
        "gemv_mls4 CPU: N={n} K={k}, {:.0} MB of 4-bit weights, {:.2} GB/s (best of 7), a pass is a token",
        bytes * 1e3,
        bytes / best
    );
}

/// `out = H (signs * x) / sqrt(128)` on 128-wide blocks: the rotation an MLS8 GEMV needs in a separate pass, and
/// the first kernel of the decoded token's `lm_head` GEMV. Reference in f64, two rows so a per-row sign mix-up
/// cannot hide.
#[test]
fn hadamard128_matches_the_definition() {
    cpu();
    let _g = only();
    let (rows, k) = (2usize, 256usize);
    let len = rows * k;
    let x: Vec<f32> = (0..len).map(|i| ((i * 31 % 19) as f32 - 9.0) / 6.0).collect();
    let signs: Vec<i8> = (0..128).map(|i| if (i * 7 + 3) % 5 == 0 { -1 } else { 1 }).collect();
    let bx = DeviceBuffer::from_slice(&x).expect("x");
    let bs = DeviceBuffer::from_slice(&signs).expect("signs");
    let bout = DeviceBuffer::zeroed(len * 4).expect("out");
    let m = Module::load(&[]).expect("module");
    // void hadamard128(float* out, const float* x, const int8_t* signs, int K), one 128-wide block per launch block.
    m.function("hadamard128")
        .expect("hadamard128")
        .launch(
            ((len / 128) as u32, 1, 1),
            (128, 1, 1),
            0,
            &Stream::null(),
            &[(&bout).into(), (&bx).into(), (&bs).into(), Arg::I32(k as i32)],
        )
        .expect("launch");
    let got: Vec<f32> = bout.download(len).expect("download");
    let want = rotated_f64(&x, &signs, len);
    for i in 0..len {
        let err = (f64::from(got[i]) - want[i]).abs();
        assert!(
            err < 1e-5,
            "i {i} (row {}): got {} want {} (err {err})",
            i / k,
            got[i],
            want[i]
        );
    }
}

/// The MLS8 GEMV: int8 codes with no offset, **one f32 scale per output row**, rotated activations, `T` rows of
/// output. Reference in f64, including the accumulate form.
#[test]
fn gemv_mls8_matches_the_definition() {
    cpu();
    let _g = only();
    let (t, n, k) = (2usize, 6usize, 256usize);
    let mut codes = vec![0i8; n * k];
    for (i, c) in codes.iter_mut().enumerate() {
        *c = (((i * 37 + 11) % 251) as i32 - 125) as i8;
    }
    // Both signs, and values f32 holds exactly.
    let sc: Vec<f32> = (0..n).map(|r| if r % 2 == 0 { 0.5 } else { -0.25 }).collect();
    let x: Vec<f32> = (0..t * k).map(|i| ((i * 29 % 17) as f32 - 8.0) / 8.0).collect();
    let bq = DeviceBuffer::from_slice(&codes).expect("q");
    let bsc = DeviceBuffer::from_slice(&sc).expect("sc");
    let bx = DeviceBuffer::from_slice(&x).expect("x");
    let bout = DeviceBuffer::zeroed(t * n * 4).expect("out");
    let m = Module::load(&[]).expect("module");
    let kk = m.function("gemv_mls8").expect("gemv_mls8");
    // void gemv_mls8(float* out, const float* xr, const int8_t* q, const float* sc, int T, int N, int K, int accumulate)
    let args = [
        (&bout).into(),
        (&bx).into(),
        (&bq).into(),
        (&bsc).into(),
        Arg::I32(t as i32),
        Arg::I32(n as i32),
        Arg::I32(k as i32),
        Arg::I32(0),
    ];
    kk.launch(
        (n.div_ceil(32) as u32, t as u32, 1),
        (256, 1, 1),
        0,
        &Stream::null(),
        &args,
    )
    .expect("launch");
    let want = |row: usize, col: usize| -> f64 {
        let mut acc = 0f64;
        for i in 0..k {
            acc += f64::from(codes[col * k + i]) * f64::from(x[row * k + i]);
        }
        acc * f64::from(sc[col])
    };
    let got: Vec<f32> = bout.download(t * n).expect("download");
    for row in 0..t {
        for col in 0..n {
            let w = want(row, col);
            let err = (f64::from(got[row * n + col]) - w).abs();
            assert!(
                err < 1e-3,
                "t {row} n {col}: got {} want {w} (err {err})",
                got[row * n + col]
            );
        }
    }
    // accumulate adds to what is already there, scale applied to the sum as the GPU does.
    let args = [
        (&bout).into(),
        (&bx).into(),
        (&bq).into(),
        (&bsc).into(),
        Arg::I32(t as i32),
        Arg::I32(n as i32),
        Arg::I32(k as i32),
        Arg::I32(1),
    ];
    kk.launch(
        (n.div_ceil(32) as u32, t as u32, 1),
        (256, 1, 1),
        0,
        &Stream::null(),
        &args,
    )
    .expect("launch");
    let twice: Vec<f32> = bout.download(t * n).expect("download");
    for i in 0..t * n {
        let err = (f64::from(twice[i]) - 2.0 * f64::from(got[i])).abs();
        assert!(
            err < 1e-3,
            "accumulate at {i}: got {} want {}",
            twice[i],
            2.0 * f64::from(got[i])
        );
    }
}

/// The MTP head's input: `[RMSNorm(e) * (1 + we), RMSNorm(h) * (1 + wh)]` per row, we/wh in bf16 holding `w - 1`.
#[test]
fn mtp_cat_matches_the_definition() {
    cpu();
    let _g = only();
    let (rows, n) = (3usize, 256usize);
    let e: Vec<f32> = (0..rows * n).map(|i| ((i * 13 % 23) as f32 - 11.0) / 5.0).collect();
    let h: Vec<f32> = (0..rows * n).map(|i| ((i * 7 % 29) as f32 - 14.0) / 9.0).collect();
    // bf16 bit patterns: 0.5, 0.0, -0.25 for we; 0.0, 1.0, 0.5 for wh.
    let we: Vec<u16> = (0..n).map(|i| [0x3f00u16, 0x0000, 0xbe80][i % 3]).collect();
    let wh: Vec<u16> = (0..n).map(|i| [0x0000u16, 0x3f80, 0x3f00][i % 3]).collect();
    let eps = 1e-6f32;
    let be = DeviceBuffer::from_slice(&e).expect("e");
    let bh = DeviceBuffer::from_slice(&h).expect("h");
    let bwe = DeviceBuffer::from_slice(&we).expect("we");
    let bwh = DeviceBuffer::from_slice(&wh).expect("wh");
    let bout = DeviceBuffer::zeroed(rows * 2 * n * 4).expect("out");
    let m = Module::load(&[]).expect("module");
    // void mtp_cat(float* out, const float* e, const float* h, const bf16_t* we, const bf16_t* wh, int n, float eps)
    m.function("mtp_cat")
        .expect("mtp_cat")
        .launch(
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            &Stream::null(),
            &[
                (&bout).into(),
                (&be).into(),
                (&bh).into(),
                (&bwe).into(),
                (&bwh).into(),
                Arg::I32(n as i32),
                Arg::F32(eps),
            ],
        )
        .expect("launch");
    let got: Vec<f32> = bout.download(rows * 2 * n).expect("download");
    let bf = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    let check = |src: &[f32], w: &[u16], base: usize, off: usize, what: &str| {
        for r in 0..rows {
            let ss: f64 = (0..n).map(|d| f64::from(src[r * n + d]).powi(2)).sum();
            let inv = 1.0 / (ss / n as f64 + f64::from(eps)).sqrt();
            for d in 0..n {
                let want = f64::from(src[r * n + d]) * inv * (f64::from(bf(w[d])) + 1.0);
                let i = r * 2 * n + off + d;
                let err = (f64::from(got[i]) - want).abs();
                assert!(
                    err < 1e-5,
                    "{what} row {r} d {d}: got {} want {want} (err {err})",
                    got[i]
                );
            }
        }
        assert_eq!(base, 0, "the first half is the embedding half");
    };
    check(&e, &we, 0, 0, "e");
    check(&h, &wh, 0, n, "h");
}

/// The launches the reference family's decode really makes alias their own buffers: `silu_mul` writes over its
/// `gate` (`Engine::gemm` with `Act::SiluMul`), and the merged GEMV is called with the same scratch buffer for
/// `o1`, `o2` and `o3` (`qwen35.rs:760`, where the bounds leave those three segments empty). Element-wise, the two
/// are well defined on the CPU; a kernel that wrote a whole row before reading it would not be, and the GPU's
/// semantics (read the inputs of the block, then write) are what these pin.
#[test]
fn kernels_accept_the_same_buffer_as_input_and_output() {
    cpu();
    let _g = only();
    let n = 256usize;

    // silu_mul(out, gate, up, n) with out == gate.
    let gate: Vec<f32> = (0..n).map(|i| ((i * 17 % 23) as f32 - 11.0) / 4.0).collect();
    let up: Vec<f32> = (0..n).map(|i| ((i * 5 % 19) as f32 - 9.0) / 6.0).collect();
    let b = DeviceBuffer::from_slice(&gate).expect("gate/out");
    let bu = DeviceBuffer::from_slice(&up).expect("up");
    let m = Module::load(&[]).expect("module");
    m.function("silu_mul")
        .expect("silu_mul")
        .launch(
            (1, 1, 1),
            (1, 1, 1),
            0,
            &Stream::null(),
            &[(&b).into(), (&b).into(), (&bu).into(), Arg::I32(n as i32)],
        )
        .expect("launch");
    let got: Vec<f32> = b.download(n).expect("download");
    for i in 0..n {
        let g = f64::from(gate[i]);
        let want = (g / (1.0 + (-g).exp())) * f64::from(up[i]);
        let err = (f64::from(got[i]) - want).abs();
        assert!(err < 1e-5, "i {i}: got {} want {want}", got[i]);
    }

    // gemv_mls4_m1 with the same buffer for o1, o2 and o3 and all three segments empty: the rows all land in `out`.
    let (rows, k) = (6usize, 128usize);
    let (codes, sc, x, signs) = mls4_fixture(rows, k);
    let bq = DeviceBuffer::from_slice(&codes).expect("q");
    let bsc = DeviceBuffer::from_slice(&sc).expect("sc");
    let bx = DeviceBuffer::from_slice(&x).expect("x");
    let bs = DeviceBuffer::from_slice(&signs).expect("signs");
    let bout = DeviceBuffer::zeroed(rows * 4).expect("out");
    let bshared = DeviceBuffer::zeroed(4).expect("o1/o2/o3");
    m.function("gemv_mls4_m1")
        .expect("gemv_mls4_m1")
        .launch(
            (1, 1, 1),
            (1, 1, 1),
            0,
            &Stream::null(),
            &[
                (&bout).into(),
                (&bshared).into(),
                (&bshared).into(),
                (&bshared).into(),
                Arg::I32(rows as i32),
                Arg::I32(rows as i32),
                Arg::I32(rows as i32),
                (&bx).into(),
                (&bq).into(),
                (&bsc).into(),
                Arg::I32(1),
                Arg::I32(rows as i32),
                Arg::I32(k as i32),
                (&bs).into(),
            ],
        )
        .expect("launch");
    let got: Vec<f32> = bout.download(rows).expect("download");
    let rot = rotated_f64(&x, &signs, k);
    for row in 0..rows {
        let mut want = 0f64;
        let (mut ws, mut xs) = (vec![0f64; k], vec![0f64; k]);
        for i in 0..k {
            let code = (codes[row * (k / 2) + i / 2] >> (4 * (i % 2))) & 0x0f;
            xs[i] = f64::from(half::f16::from_f32(rot[i] as f32).to_f32());
            ws[i] = f64::from((((code << 4) as i8) >> 4) as i32) * if row % 2 == 0 { 1.0 } else { 0.5 };
            want += ws[i] * xs[i];
        }
        let err = (f64::from(got[row]) - want).abs();
        assert!(err < a8_tol(&ws, &xs), "row {row}: got {} want {want}", got[row]);
    }
    assert_eq!(
        bshared.download::<f32>(1).expect("download"),
        vec![0.0],
        "an empty segment writes nothing into the shared buffer"
    );
}

/// The MLS4 GEMV against rows packed by the converter's own quantizer (`malleus_gguf::quant::quantize_group_int4`),
/// not by a layout this file writes: the definition tests above and the kernel once shared a wrong reading of the
/// nibbles (`code - 8` instead of two's complement), and both passed while every weight of a real file was off by 8.
/// The reference recomputes each level from the float row, independently of the packing.
#[test]
fn gemv_mls4_reads_what_the_converter_writes() {
    cpu();
    let _g = only();
    let (n, k) = (8usize, 512usize);
    let groups = k / 128;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    let w: Vec<f32> = (0..n * k).map(|_| rnd()).collect();
    let xr: Vec<f32> = (0..k).map(|_| rnd()).collect();
    let mut codes = vec![0u8; n * (k / 2)];
    let mut sc = vec![0u8; n * groups * 2];
    let mut deq = vec![0f64; n * k];
    for row in 0..n {
        for g in 0..groups {
            let src = &w[row * k + g * 128..row * k + (g + 1) * 128];
            let (nib, s) = malleus_gguf::quant::quantize_group_int4(src);
            let off = row * (k / 2) + g * 64;
            codes[off..off + 64].copy_from_slice(&nib);
            let bits = half::f16::from_f32(s).to_bits();
            sc[(row * groups + g) * 2..(row * groups + g) * 2 + 2].copy_from_slice(&bits.to_le_bytes());
            // The level the quantizer chose, recomputed from the float row: independent of the packing.
            for i in 0..128 {
                let q = if s > 0.0 {
                    (src[i] / s).round().clamp(-8.0, 7.0)
                } else {
                    0.0
                };
                deq[row * k + g * 128 + i] = f64::from(q) * f64::from(s);
            }
        }
    }
    let bq = DeviceBuffer::from_slice(&codes).expect("q");
    let bsc = DeviceBuffer::from_slice(&sc).expect("sc");
    let bx = DeviceBuffer::from_slice(&xr).expect("xr");
    let bout = DeviceBuffer::zeroed(n * 4).expect("out");
    let m = Module::load(&[]).expect("module");
    m.function("gemv_mls4")
        .expect("gemv_mls4")
        .launch(
            (1, 1, 1),
            (1, 1, 1),
            0,
            &Stream::null(),
            &[
                (&bout).into(),
                (&bx).into(),
                (&bq).into(),
                (&bsc).into(),
                Arg::I32(1),
                Arg::I32(n as i32),
                Arg::I32(k as i32),
                Arg::I32(0),
            ],
        )
        .expect("launch");
    let got: Vec<f32> = bout.download(n).expect("download");
    let xs: Vec<f64> = xr.iter().map(|&v| f64::from(v)).collect();
    for row in 0..n {
        let ws = &deq[row * k..(row + 1) * k];
        let want: f64 = (0..k).map(|i| ws[i] * xs[i]).sum();
        let err = (f64::from(got[row]) - want).abs();
        assert!(
            err < a8_tol(ws, &xs),
            "row {row}: got {} want {want} (err {err})",
            got[row]
        );
    }
}

/// A buffer placed with `alloc_phased` takes a file range by mapping its pages: the bytes read back are the file's,
/// whatever the 32-byte-aligned offset, the partial pages at both ends included. A buffer whose phase does not
/// match is left alone (false), so the caller's copy is the fallback. Linux only: elsewhere `map_file` always
/// declines and the weights are copied (#247).
#[cfg(target_os = "linux")]
#[test]
fn map_file_fills_a_phased_buffer_with_the_file_bytes() {
    cpu();
    let _g = only();
    let dir = std::env::temp_dir().join(format!("malleus-map-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let path = dir.join("weights.bin");
    let data: Vec<u8> = (0..300_000u32)
        .map(|i| (i.wrapping_mul(2654435761) >> 24) as u8)
        .collect();
    std::fs::write(&path, &data).expect("write");
    let f = std::fs::File::open(&path).expect("open");
    for (file_off, len, at) in [(32u64, 200_000usize, 0usize), (4096 + 96, 70_000, 640), (8160, 100, 0)] {
        let mut b = DeviceBuffer::alloc_phased(at + len + 64, at, file_off).expect("alloc");
        b.memset(0, &Stream::null()).expect("memset");
        assert!(b.map_file(at, &f, file_off, len).expect("map"), "phase {file_off}/{at}");
        let got: Vec<u8> = b.download(at + len + 64).expect("download");
        assert!(got[..at].iter().all(|&v| v == 0), "bytes before `at` untouched");
        assert_eq!(&got[at..at + len], &data[file_off as usize..file_off as usize + len]);
        assert!(
            got[at + len..].iter().all(|&v| v == 0),
            "bytes after the range untouched"
        );
    }
    let mut b = DeviceBuffer::alloc_phased(8192, 0, 32).expect("alloc");
    assert!(
        !b.map_file(0, &f, 64, 4096).expect("map"),
        "a different phase is refused"
    );
    let mut plain = DeviceBuffer::alloc(8192).expect("alloc");
    assert!(
        !plain.map_file(0, &f, 0, 4096).expect("map"),
        "a heap buffer is refused"
    );
    drop(f);
    let _ = std::fs::remove_dir_all(&dir);
}
