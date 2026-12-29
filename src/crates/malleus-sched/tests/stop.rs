//! In a process of its own: the stop flag is global and never comes down.

use malleus_sched::Engine;

#[test]
fn an_idle_gpu_thread_ends_when_asked() {
    let (engine, gpu) = Engine::start(None, |_| anyhow::bail!("nothing to load")).unwrap();
    // The API still holds the engine: ending must not wait for it to go away.
    gpu.stop();
    assert!(engine.unload("x".into()).is_err(), "the thread is gone");
    assert!(
        malleus_device::DeviceBuffer::alloc(4).is_err(),
        "no device work after a stop"
    );
}
