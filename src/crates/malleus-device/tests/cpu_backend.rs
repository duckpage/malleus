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

/// The decode GEMV of the MLS4 format: 4-bit codes LSB-first, level = code - 8, one fp16 scale per 128 weights,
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
        for i in 0..k {
            let code = (codes[row * (k / 2) + i / 2] >> (4 * (i % 2))) & 0x0f;
            let scale = if (row + i / 128) % 2 == 0 { 1.0f64 } else { 0.5f64 };
            want += f64::from(code as i32 - 8) * scale * f64::from(xr[i]);
        }
        let err = (f64::from(got[row]) - want).abs();
        assert!(err < 1e-3, "row {row}: got {} want {want} (err {err})", got[row]);
    }
}

#[test]
fn gemv_mls4_refuses_a_multi_token_launch() {
    cpu();
    let _g = only();
    let m = Module::load(&[]).expect("module");
    let kk = m.function("gemv_mls4").expect("gemv_mls4");
    let x = DeviceBuffer::zeroed(512).expect("x");
    let q = DeviceBuffer::zeroed(128).expect("q");
    let sc = DeviceBuffer::zeroed(8).expect("sc");
    let out = DeviceBuffer::zeroed(8).expect("out");
    let err = kk
        .launch(
            (1, 1, 1),
            (1, 1, 1),
            0,
            &Stream::null(),
            &[
                (&out).into(),
                (&x).into(),
                (&q).into(),
                (&sc).into(),
                Arg::I32(8),
                Arg::I32(2),
                Arg::I32(128),
                Arg::I32(0),
            ],
        )
        .expect_err("the CPU carries the one-token path only");
    assert!(err.to_string().contains("gemv_mls4"), "{err}");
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
            all.push_str(&std::fs::read_to_string(entry.path()).unwrap_or_default());
            all.push('\n');
        }
    }

    for (name, ours) in malleus_device::cpu_kernel_arities() {
        let needle = format!("void {name}(");
        let Some(at) = all.find(&needle) else {
            panic!("`{name}` is implemented on the CPU and is not declared in any .hip file");
        };
        // Balance the parameter list from the opening parenthesis (signatures wrap over lines).
        let open = at + needle.len() - 1;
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
