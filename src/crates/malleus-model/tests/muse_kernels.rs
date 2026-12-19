use malleus_device::{DeviceBuffer, Stream};
use malleus_model::kernels::{Kernels, select_device};

fn max_error(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

fn norm(x: &[f32], hd: usize, scale: f32) -> Vec<f32> {
    x.chunks(hd)
        .flat_map(|h| {
            let inv = 1.0 / (h.iter().map(|v| v * v).sum::<f32>() / hd as f32 + 1e-5).sqrt();
            h.iter().map(|v| v * inv * scale).collect::<Vec<_>>()
        })
        .collect()
}

fn rotate(x: &[f32], rows: usize, nh: usize, hd: usize, base: usize, enabled: bool) -> Vec<f32> {
    if !enabled {
        return x.to_vec();
    }
    let mut y = x.to_vec();
    for row in 0..rows {
        for h in 0..nh {
            for d in 0..hd / 2 {
                let a = (base + row) as f32 / 500000.0f32.powf(2.0 * d as f32 / hd as f32);
                let (c, s) = (a.cos(), a.sin());
                let at = (row * nh + h) * hd;
                y[at + d] = x[at + d] * c - x[at + d + hd / 2] * s;
                y[at + d + hd / 2] = x[at + d + hd / 2] * c + x[at + d] * s;
            }
        }
    }
    y
}

fn reference(
    qp: &[f32],
    kp: &[f32],
    vp: &[f32],
    t: usize,
    base: usize,
    rope: bool,
    window: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (nh, nkv, hd) = (32, 2, 128);
    let qs = rotate(&norm(qp, hd, 3.87), t, nh, hd, base, rope);
    let ks = rotate(&norm(kp, hd, 1.0), t, nkv, hd, base, rope);
    let mut expected = vec![0.0; t * nh * hd];
    for row in 0..t {
        for h in 0..nh {
            let pos = base + row;
            let first = if window > 0 {
                pos.saturating_sub(window - 1).max(base)
            } else {
                base
            };
            let scores: Vec<f32> = (first..=pos)
                .map(|p| {
                    let (j, kh) = (p - base, h / (nh / nkv));
                    (0..hd)
                        .map(|d| qs[(row * nh + h) * hd + d] * ks[(j * nkv + kh) * hd + d])
                        .sum::<f32>()
                        / (hd as f32).sqrt()
                })
                .collect();
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|v| (v - mx).exp()).collect();
            let sum: f32 = weights.iter().sum();
            for d in 0..hd {
                let kh = h / (nh / nkv);
                expected[(row * nh + h) * hd + d] = weights
                    .iter()
                    .enumerate()
                    .map(|(j, w)| *w * vp[((first + j - base) * nkv + kh) * hd + d])
                    .sum::<f32>()
                    / sum;
            }
        }
    }
    (qs, ks, expected)
}

#[test]
#[ignore = "requires the HIP GPU"]
fn muse_attention_matches_independent_cpu_reference() {
    malleus_device::init_from(Some("hip")).unwrap();
    let k = Kernels::load(&select_device().unwrap()).unwrap();
    let st = Stream::new().unwrap();
    let (t, nh, nkv, hd, ctx, base) = (
        std::env::var("MUSE_TEST_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(9),
        32usize,
        2usize,
        128usize,
        64usize,
        0usize,
    );
    let pseudo = |i: usize| (((i * 73 + 19) % 257) as f32 - 128.0) / 91.0;
    for (use_rope, window) in [(0i32, 0usize), (1, 0), (1, 6), (0, 6)] {
        let qp: Vec<f32> = (0..t * nh * hd).map(pseudo).collect();
        let kp: Vec<f32> = (0..t * nkv * hd).map(|i| pseudo(i + 7000)).collect();
        let vp: Vec<f32> = (0..t * nkv * hd).map(|i| pseudo(i + 9000)).collect();
        let q = DeviceBuffer::from_slice(&qp).unwrap();
        let kk = DeviceBuffer::from_slice(&kp).unwrap();
        let v = DeviceBuffer::from_slice(&vp).unwrap();
        let kc = DeviceBuffer::zeroed(ctx * nkv * hd * 2).unwrap();
        let vc = DeviceBuffer::zeroed(ctx * nkv * hd * 2).unwrap();
        let qo = DeviceBuffer::alloc(t * nh * hd * 4).unwrap();
        let out = DeviceBuffer::alloc(t * nh * hd * 4).unwrap();
        let pos = DeviceBuffer::from_slice(&(0..t * 3).map(|i| (base + i / 3) as i32).collect::<Vec<_>>()).unwrap();
        let pos0 = DeviceBuffer::from_slice(&[base as i32]).unwrap();
        k.get("muse_attn_prep")
            .launch(
                ((t * (nh + nkv)) as u32, 1, 1),
                (128, 1, 1),
                0,
                &st,
                &[
                    (&qo).into(),
                    (&kc).into(),
                    (&vc).into(),
                    (&q).into(),
                    (&kk).into(),
                    (&v).into(),
                    (&pos).into(),
                    (&pos0).into(),
                    nh.into(),
                    nkv.into(),
                    hd.into(),
                    ctx.into(),
                    use_rope.into(),
                    1e-5f32.into(),
                    500000.0f32.into(),
                    3.87f32.into(),
                ],
            )
            .unwrap();
        st.synchronize().unwrap();
        if std::env::var("MUSE_PREP_ONLY").as_deref() == Ok("1") {
            let early: Vec<u16> = kc.download(ctx * nkv * hd).unwrap();
            let qdbg: Vec<f32> = qo.download(4).unwrap();
            println!("GRID {:?}", qdbg);
            for p in 0..t {
                for h in 0..nkv {
                    let at = h * ctx * hd + (p / 32) * hd * 32 + (p % 32) * 8;
                    println!("K p{p} h{h}: {:?}", &early[at..at + 8]);
                }
            }
            continue;
        }
        k.get("muse_attn")
            .launch(
                ((t * nh) as u32, 1, 1),
                (128, 1, 1),
                0,
                &st,
                &[
                    (&out).into(),
                    (&qo).into(),
                    (&kc).into(),
                    (&vc).into(),
                    (&pos0).into(),
                    t.into(),
                    nh.into(),
                    nkv.into(),
                    hd.into(),
                    ctx.into(),
                    window.into(),
                    (1.0f32 / (hd as f32).sqrt()).into(),
                ],
            )
            .unwrap();
        st.synchronize().unwrap();
        let (qs, ks, expected) = reference(&qp, &kp, &vp, t, base, use_rope != 0, window);
        let qgot: Vec<f32> = qo.download(t * nh * hd).unwrap();
        assert!(max_error(&qgot, &qs) < 1e-4, "Q mismatch, rope {use_rope}");
        let raw: Vec<u16> = kc.download(ctx * nkv * hd).unwrap();
        let mut kgot = vec![0.0f32; t * nkv * hd];
        for p in 0..t {
            for h in 0..nkv {
                for d in 0..hd {
                    let at = h * ctx * hd + (p / 32) * hd * 32 + (d / 8) * 256 + (p % 32) * 8 + d % 8;
                    kgot[(p * nkv + h) * hd + d] = half::f16::from_bits(raw[at]).to_f32();
                }
            }
        }
        assert!(
            max_error(&kgot, &ks) < 0.002,
            "K mismatch, rope {use_rope}, max {}",
            max_error(&kgot, &ks)
        );
        st.synchronize().unwrap();
        let got: Vec<f32> = out.download(t * nh * hd).unwrap();
        if max_error(&kgot, &ks) >= 0.002 {
            for p in 0..t {
                for h in 0..nkv {
                    for d in 0..hd {
                        let at = (p * nkv + h) * hd + d;
                        if (kgot[at] - ks[at]).abs() > 0.002 {
                            println!("K p{p} h{h} d{d}: got {} want {}", kgot[at], ks[at]);
                            break;
                        }
                    }
                }
            }
        }
        let err = max_error(&got, &expected);
        if err >= 0.002 {
            let row = 1;
            let h = 0;
            let scores: Vec<f32> = (0..=row)
                .map(|j| {
                    (0..hd)
                        .map(|d| qs[(row * nh + h) * hd + d] * ks[(j * nkv) * hd + d])
                        .sum::<f32>()
                        / (hd as f32).sqrt()
                })
                .collect();
            println!("EXPECTED scores {:?}", scores);
            println!("GPU score debug {:?}", &got[..4]);
            for i in 0..t * nh * hd {
                if (got[i] - expected[i]).abs() > 0.002 {
                    println!("ATTN i{i} got {} expected {}", got[i], expected[i]);
                    break;
                }
            }
        }
        assert!(
            err < 0.002,
            "attention max error {err}, rope {use_rope}, window {window}"
        );
    }
}
