use engrammer_backend_cuda::runtime::{Arg, Event, Gpu};

// util.cubin exports (cuobjdump -symbols): util_ple_conv, util_ple_gate_mul, util_rms_grouped.
// util_probe does not exist, so this smoke test drives util_rms_grouped with a known input.
// Kernel uses block_sum_256, so the block must be 256 threads.
#[test]
fn launch_async_copy_and_timing() {
    let gpu = Gpu::open(0).expect("open gpu");
    let s = gpu.stream().unwrap();
    let n = 4usize;
    let x: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
    let w: [f32; 4] = [1.0; 4];
    let dx = gpu.alloc(16).unwrap();
    let dw = gpu.alloc(16).unwrap();
    let dy = gpu.alloc(16).unwrap();
    let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let wb: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut host = gpu.pinned(16).unwrap();
    let mut host_w = gpu.pinned(16).unwrap();
    host.as_mut_slice().copy_from_slice(&xb);
    host_w.as_mut_slice().copy_from_slice(&wb);
    gpu.h2d_async(dx.ptr, host.as_slice().as_ptr(), 16, &s).unwrap();
    gpu.h2d_async(dw.ptr, host_w.as_slice().as_ptr(), 16, &s).unwrap();
    s.sync().unwrap();

    let t0 = Event::new().unwrap();
    let t1 = Event::new().unwrap();
    t0.record(&s).unwrap();
    // y[d] = x[d] / sqrt(mean(x^2) + eps) * w[d], eps = 0
    gpu.launch(
        "util",
        "util_rms_grouped",
        [1, 1, 1],
        [256, 1, 1],
        0,
        &s,
        &[Arg::Ptr(dx.ptr), Arg::Ptr(dw.ptr), Arg::Ptr(dy.ptr), Arg::I32(n as i32), Arg::I32(1), Arg::F32(0.0)],
    )
    .unwrap();
    gpu.d2h_async(host.as_mut_slice().as_mut_ptr(), dy.ptr, 16, &s).unwrap();
    t1.record(&s).unwrap();
    s.sync().unwrap();
    let ms = t1.elapsed_ms(&t0).unwrap();
    let y: Vec<f32> = host.as_slice()[0..16].chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let rms = (30.0f32 / 4.0).sqrt();
    for (i, v) in y.iter().enumerate() {
        let expect = x[i] / rms;
        assert!((v - expect).abs() < 1e-5, "y[{i}] = {v}, expected {expect}");
    }
    assert!(ms >= 0.0);
    println!("launch+d2h GPU time {ms:.4} ms, free/total {:?}", gpu.mem_info());
    for b in [dx, dw, dy] {
        gpu.free(b).unwrap();
    }
}
