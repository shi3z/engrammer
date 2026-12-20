use engrammer_backend_cuda::runtime::{Arg, Event, Gpu};

#[test]
fn launch_async_copy_and_timing() {
    let gpu = Gpu::open(0).expect("open gpu");
    let s = gpu.stream().unwrap();
    let dev = gpu.alloc(4 * 4).unwrap();
    let mut host = gpu.pinned(16).unwrap();
    let t0 = Event::new().unwrap();
    let t1 = Event::new().unwrap();
    t0.record(&s).unwrap();
    gpu.launch("util", "util_probe", [1, 1, 1], [32, 1, 1], 0, &s, &[Arg::Ptr(dev.ptr)]).unwrap();
    gpu.d2h_async(host.as_mut_slice().as_mut_ptr(), dev.ptr, 16, &s).unwrap();
    t1.record(&s).unwrap();
    s.sync().unwrap();
    let ms = t1.elapsed_ms(&t0).unwrap();
    let v = f32::from_le_bytes(host.as_slice()[0..4].try_into().unwrap());
    assert_eq!(v, 1.0);
    assert!(ms >= 0.0);
    println!("launch+d2h GPU time {ms:.4} ms, free/total {:?}", gpu.mem_info());
    gpu.free(dev).unwrap();
}
