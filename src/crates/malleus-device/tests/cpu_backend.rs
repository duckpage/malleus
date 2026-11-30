//! The CPU backend through the seam the model uses: buffers, views, a kernel resolved by name, and the argument
//! checks that turn a signature mismatch into an error naming the kernel instead of a read at a random address.

use malleus_device::{Arg, DeviceBuffer, Kind, Module, Stream, init};

fn cpu() {
    init(Kind::Cpu).expect("init");
}

#[test]
fn buffer_round_trip_and_views_share_the_allocation() {
    cpu();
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
    let m = Module::load(&[]).expect("module");
    let err = m.function("gemm_wmma").expect_err("wmma has no CPU implementation");
    assert!(err.to_string().contains("no CPU implementation"), "{err}");
}

#[test]
fn views_release_the_ledger_once_with_the_allocation() {
    cpu();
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
