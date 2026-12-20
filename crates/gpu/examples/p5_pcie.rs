//! P5 raw host-to-device ceilings and copy/compute overlap on one RTX 3090.
//!
//! Usage: p5_pcie ceil | overlap
//!   ceil:    (a) pinned 256 MiB single copy, (b) pinned 2.3 MB pieces on one stream, (c) same pieces on two streams,
//!            (d) pageable pieces and pageable 256 MiB, (e) mapped (zero-copy) read by a kernel, (e-ref) device-local read
//!            kernel, (f) device-to-device pieces and 256 MiB.
//!   overlap: copy throughput alone, with a 2 ms FMA kernel on the compute stream, with a 2 ms device-memory streaming
//!            kernel, and a double-buffered copy/compute pipeline.
//! Each row: median of REPS timed runs after WARM warm-up runs. Device time = CUDA events; wall = host Instant around
//! the enqueue and the final sync. GB = 1e9 bytes. Output: lines `P5 {json}`.
//! Env: P5_CUBIN (default $CLAUDE_JOB_DIR/tmp/p5/p5_kernels.cubin, built from examples/p5_kernels.cu).
use std::ffi::CString;
use std::os::raw::{c_char, c_uint, c_void};
use std::time::Instant;

use engrammer_backend_cuda::runtime::{CUevent, Event, Gpu, Stream};
use engrammer_backend_cuda::{check, CUdeviceptr, CUstream, DeviceBuf};

const MIB: usize = 1 << 20;
/// Piece size of the brief ("one expert"). The engine's real per-expert bytes are measured in p5_fill.
const PIECE: usize = 2_300_000;
const WARM: usize = 3;
const REPS: usize = 10;
/// Overlap test: K steps of P pieces each; one compute kernel of about 2 ms per step.
const K: usize = 11;
const P: usize = 10;
const TARGET_KERNEL_MS: f32 = 2.0;

#[link(name = "cuda")]
extern "C" {
    fn cuStreamWaitEvent(s: CUstream, e: CUevent, flags: c_uint) -> i32;
    fn cuModuleLoadData(m: *mut *mut c_void, image: *const c_void) -> i32;
    fn cuModuleGetFunction(f: *mut *mut c_void, m: *mut c_void, name: *const c_char) -> i32;
    fn cuLaunchKernel(f: *mut c_void, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint,
                      shm: c_uint, s: CUstream, params: *mut *mut c_void, extra: *mut *mut c_void) -> i32;
}

fn wait(s: &Stream, e: &Event) -> Result<(), String> {
    check(unsafe { cuStreamWaitEvent(s.0, e.0, 0) }, "cuStreamWaitEvent")
}

struct Kernels {
    fma: *mut c_void,
    mem: *mut c_void,
    rd: *mut c_void,
}

fn load_kernels() -> Kernels {
    let job = std::env::var("CLAUDE_JOB_DIR").unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067".into());
    let path = std::env::var("P5_CUBIN").unwrap_or_else(|_| format!("{job}/tmp/p5/p5_kernels.cubin"));
    let mut img = std::fs::read(&path).expect("read P5 cubin");
    img.push(0);
    let mut m: *mut c_void = std::ptr::null_mut();
    check(unsafe { cuModuleLoadData(&mut m, img.as_ptr() as *const c_void) }, "cuModuleLoadData").unwrap();
    let get = |n: &str| {
        let c = CString::new(n).unwrap();
        let mut f: *mut c_void = std::ptr::null_mut();
        check(unsafe { cuModuleGetFunction(&mut f, m, c.as_ptr()) }, n).unwrap();
        f
    };
    Kernels { fma: get("p5_busy_fma"), mem: get("p5_busy_mem"), rd: get("p5_read_mapped") }
}

fn launch(f: *mut c_void, grid: u32, block: u32, s: &Stream, params: &mut [*mut c_void]) -> Result<(), String> {
    check(
        unsafe { cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, s.0, params.as_mut_ptr(), std::ptr::null_mut()) },
        "cuLaunchKernel",
    )
}

/// Grid used for the streaming kernels: 4 blocks per SM of the 3090 (82 SMs) with 256 threads.
const GRID: u32 = 328;
const BLOCK: u32 = 256;

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn gbs(bytes: usize, ms: f32) -> f64 {
    bytes as f64 / (ms as f64 * 1e-3) / 1e9
}

/// Median device ms, min, max, median wall ms of `f`, which enqueues work on `s` (the wrapper records `e0` on `s` before
/// `f` and `e1` after it, then syncs `s`). `f` must sync any other stream it uses before returning.
fn bench<F: FnMut() -> Result<(), String>>(s: &Stream, e0: &Event, e1: &Event, mut f: F) -> Result<(f32, f32, f32, f32), String> {
    for _ in 0..WARM {
        f()?;
        s.sync()?;
    }
    let (mut dev, mut wall) = (Vec::new(), Vec::new());
    for _ in 0..REPS {
        let t = Instant::now();
        e0.record(s)?;
        f()?;
        e1.record(s)?;
        s.sync()?;
        wall.push(t.elapsed().as_secs_f32() * 1e3);
        dev.push(e1.elapsed_ms(e0)?);
    }
    let (mn, mx) = (dev.iter().cloned().fold(f32::MAX, f32::min), dev.iter().cloned().fold(f32::MIN, f32::max));
    Ok((median(&mut dev), mn, mx, median(&mut wall)))
}

fn row(id: &str, desc: &str, bytes: usize, copies: usize, r: (f32, f32, f32, f32)) {
    println!(
        "P5 {{\"id\":\"{id}\",\"desc\":\"{desc}\",\"bytes\":{bytes},\"copies\":{copies},\"reps\":{REPS},\"median_ms\":{:.3},\"min_ms\":{:.3},\"max_ms\":{:.3},\"wall_median_ms\":{:.3},\"gbps_device_median\":{:.2},\"gbps_wall_median\":{:.2}}}",
        r.0, r.1, r.2, r.3, gbs(bytes, r.0), gbs(bytes, r.3)
    );
}

fn fill_pattern(dst: &mut [u8], v: u8) {
    dst.fill(v);
}

/// Busy FMA iterations that take about `TARGET_KERNEL_MS` (measured with one probe launch, linear scaling).
fn fma_iters(k: &Kernels, s: &Stream, e0: &Event, e1: &Event, out: CUdeviceptr) -> Result<i32, String> {
    let probe: i32 = 20000;
    let mut o = out;
    let mut it = probe;
    let mut p = [&mut o as *mut CUdeviceptr as *mut c_void, &mut it as *mut i32 as *mut c_void];
    launch(k.fma, GRID, BLOCK, s, &mut p)?;
    s.sync()?;
    e0.record(s)?;
    launch(k.fma, GRID, BLOCK, s, &mut p)?;
    e1.record(s)?;
    s.sync()?;
    let t = e1.elapsed_ms(e0)?;
    Ok(((probe as f32) * TARGET_KERNEL_MS / t).round().max(1.0) as i32)
}

fn ceil_section(gpu: &Gpu, k: &Kernels) -> Result<(), String> {
    let s = gpu.stream()?;
    let s2 = gpu.stream()?;
    let (e0, e1, e2) = (Event::new()?, Event::new()?, Event::new()?);
    let big = 256 * MIB;
    let n = 116usize; // pieces: 116 x 2.3 MB = 266.8 MB, the same byte count order as the 256 MiB copy
    let pbytes = n * PIECE;

    // (a) pinned, one 256 MiB copy
    let mut pin_big = gpu.pinned(big)?;
    fill_pattern(pin_big.as_mut_slice(), 0x5a);
    let dev_big = gpu.alloc(big)?;
    let src = pin_big.as_slice().as_ptr();
    let r = bench(&s, &e0, &e1, || gpu.h2d_async(dev_big.ptr, src, big, &s))?;
    row("a_pinned_256MiB_single", "pinned H2D, one 256 MiB copy", big, 1, r);

    // (b) pinned, 2.3 MB pieces back to back on one stream
    let mut pin = gpu.pinned(pbytes)?;
    fill_pattern(pin.as_mut_slice(), 0x5a);
    let dev = gpu.alloc(pbytes)?;
    let (hp, dp) = (pin.as_slice().as_ptr(), dev.ptr);
    let r = bench(&s, &e0, &e1, || {
        for i in 0..n {
            gpu.h2d_async(dp + (i * PIECE) as CUdeviceptr, unsafe { hp.add(i * PIECE) }, PIECE, &s)?;
        }
        Ok(())
    })?;
    row("b_pinned_2p3MB_one_stream", "pinned H2D, 2.3 MB pieces back to back, one stream", pbytes, n, r);

    // (c) pinned, pieces alternated over two streams (s2 starts with s, s joins s2 at the end)
    let r = bench(&s, &e0, &e1, || {
        wait(&s2, &e0)?;
        for i in 0..n {
            let st = if i % 2 == 0 { &s } else { &s2 };
            gpu.h2d_async(dp + (i * PIECE) as CUdeviceptr, unsafe { hp.add(i * PIECE) }, PIECE, st)?;
        }
        e2.record(&s2)?;
        wait(&s, &e2)
    })?;
    row("c_pinned_2p3MB_two_streams", "pinned H2D, 2.3 MB pieces alternated on two streams", pbytes, n, r);

    // (d) pageable (malloc'd) memory: pieces and one 256 MiB copy
    let mut pageable = vec![0x5au8; pbytes];
    let pg = pageable.as_mut_ptr() as *const u8;
    let r = bench(&s, &e0, &e1, || {
        for i in 0..n {
            gpu.h2d_async(dp + (i * PIECE) as CUdeviceptr, unsafe { pg.add(i * PIECE) }, PIECE, &s)?;
        }
        Ok(())
    })?;
    row("d_pageable_2p3MB_one_stream", "pageable (malloc) H2D, 2.3 MB pieces back to back", pbytes, n, r);
    let mut pageable_big = vec![0x5au8; big];
    let pgb = pageable_big.as_mut_ptr() as *const u8;
    let r = bench(&s, &e0, &e1, || gpu.h2d_async(dev_big.ptr, pgb, big, &s))?;
    row("d_pageable_256MiB_single", "pageable (malloc) H2D, one 256 MiB copy", big, 1, r);
    drop(pageable);

    // (e) mapped host memory (zero-copy) read by a kernel: 328 blocks x 256 threads, 8 loads in flight per thread
    let mut mp = gpu.mapped(pbytes)?;
    fill_pattern(mp.as_mut_slice(), 0x3c);
    let sink: DeviceBuf = gpu.alloc((GRID * BLOCK * 4) as usize)?;
    let units = (pbytes / 16) as u64;
    let mdev = mp.dev;
    let r = bench(&s, &e0, &e1, || {
        let (mut a, mut u, mut sk) = (mdev, units, sink.ptr);
        let mut p = [&mut a as *mut CUdeviceptr as *mut c_void, &mut u as *mut u64 as *mut c_void,
                     &mut sk as *mut CUdeviceptr as *mut c_void];
        launch(k.rd, GRID, BLOCK, &s, &mut p)
    })?;
    row("e_mapped_kernel_read_2p3MB_x116", "zero-copy: kernel reads mapped host memory (116 x 2.3 MB)", pbytes, 1, r);

    // (e-ref) the same kernel over device-local memory (no PCIe): the reference for the kernel's own read rate
    let dloc = gpu.alloc(pbytes)?;
    let r = bench(&s, &e0, &e1, || {
        let (mut a, mut u, mut sk) = (dloc.ptr, units, sink.ptr);
        let mut passes: i32 = 1;
        let mut p = [&mut a as *mut CUdeviceptr as *mut c_void, &mut u as *mut u64 as *mut c_void,
                     &mut passes as *mut i32 as *mut c_void, &mut sk as *mut CUdeviceptr as *mut c_void];
        launch(k.mem, GRID, BLOCK, &s, &mut p)
    })?;
    row("e_ref_device_kernel_read", "device-local memory read by the same-shape kernel (no PCIe)", pbytes, 1, r);

    // (f) device-to-device: 2.3 MB pieces back to back, and one 256 MiB copy
    let dsrc = gpu.alloc(pbytes)?;
    let r = bench(&s, &e0, &e1, || {
        for i in 0..n {
            gpu.d2d_async(dp + (i * PIECE) as CUdeviceptr, dsrc.ptr + (i * PIECE) as CUdeviceptr, PIECE, &s)?;
        }
        Ok(())
    })?;
    row("f_d2d_2p3MB_one_stream", "device-to-device, 2.3 MB pieces back to back", pbytes, n, r);
    let dsrc_big = gpu.alloc(big)?;
    let r = bench(&s, &e0, &e1, || gpu.d2d_async(dev_big.ptr, dsrc_big.ptr, big, &s))?;
    row("f_d2d_256MiB_single", "device-to-device, one 256 MiB copy", big, 1, r);
    Ok(())
}

fn overlap_section(gpu: &Gpu, k: &Kernels) -> Result<(), String> {
    let cs = gpu.stream()?; // copy stream
    let cc = gpu.stream()?; // compute stream
    let (e0, e1, e2, e3) = (Event::new()?, Event::new()?, Event::new()?, Event::new()?);
    let n = K * P;
    let bytes = n * PIECE;
    let mut pin = gpu.pinned(bytes)?;
    fill_pattern(pin.as_mut_slice(), 0x77);
    let hp = pin.as_slice().as_ptr();
    let dst = gpu.alloc(bytes)?;
    let ring = gpu.alloc(2 * P * PIECE)?;
    let out = gpu.alloc(64)?;
    let memb = gpu.alloc(512 * MIB)?;
    let sink = gpu.alloc((GRID * BLOCK * 4) as usize)?;

    // compute kernels: iteration counts for 2 ms each (FMA chain, and streaming reads of device memory)
    let it = fma_iters(k, &cc, &e0, &e1, out.ptr)?;
    let mut mem_passes: i32 = 1;
    {
        let (mut a, mut u, mut sk) = (memb.ptr, (512 * MIB / 16) as u64, sink.ptr);
        let mut p = [&mut a as *mut CUdeviceptr as *mut c_void, &mut u as *mut u64 as *mut c_void,
                     &mut mem_passes as *mut i32 as *mut c_void, &mut sk as *mut CUdeviceptr as *mut c_void];
        e0.record(&cc)?;
        launch(k.mem, GRID, BLOCK, &cc, &mut p)?;
        e1.record(&cc)?;
        cc.sync()?;
    }
    let one_pass = e1.elapsed_ms(&e0)?;
    mem_passes = ((TARGET_KERNEL_MS / one_pass).round().max(1.0)) as i32;
    println!("P5 {{\"id\":\"calib\",\"fma_iters\":{it},\"mem_pass_ms\":{one_pass:.3},\"mem_passes\":{mem_passes}}}");

    let fma_launch = |s: &Stream, o: CUdeviceptr| -> Result<(), String> {
        let mut oo = o;
        let mut itv = it;
        let mut p = [&mut oo as *mut CUdeviceptr as *mut c_void, &mut itv as *mut i32 as *mut c_void];
        launch(k.fma, GRID, BLOCK, s, &mut p)
    };
    let mem_launch = |s: &Stream| -> Result<(), String> {
        let (mut a, mut u, mut sk, mut ps) = (memb.ptr, (512 * MIB / 16) as u64, sink.ptr, mem_passes);
        let mut p = [&mut a as *mut CUdeviceptr as *mut c_void, &mut u as *mut u64 as *mut c_void,
                     &mut ps as *mut i32 as *mut c_void, &mut sk as *mut CUdeviceptr as *mut c_void];
        launch(k.mem, GRID, BLOCK, s, &mut p)
    };
    let copies = |s: &Stream, first: usize, count: usize, dst_base: CUdeviceptr| -> Result<(), String> {
        for i in 0..count {
            gpu.h2d_async(dst_base + (i * PIECE) as CUdeviceptr, unsafe { hp.add((first + i) * PIECE) }, PIECE, s)?;
        }
        Ok(())
    };

    // 1. compute alone: K kernels on the compute stream
    let r = bench(&cc, &e0, &e1, || {
        for _ in 0..K {
            fma_launch(&cc, out.ptr)?;
        }
        Ok(())
    })?;
    row("o1_fma_alone_Kx2ms", "K busy FMA kernels (2 ms each) on the compute stream, alone", K * 0, K, r);

    // 2. copy alone: all K*P pieces on the copy stream, no compute
    let r = bench(&cs, &e0, &e1, || copies(&cs, 0, n, dst.ptr))?;
    row("o2_copy_alone", "K*P pinned 2.3 MB pieces on the copy stream, no compute", bytes, n, r);
    let copy_alone_med = r.0;

    // 3. copy with a concurrent FMA kernel stream (both start together; copy span and compute span measured)
    let mut cspan = Vec::new();
    let mut kspan = Vec::new();
    for _ in 0..WARM + REPS {
        e0.record(&cs)?;
        wait(&cc, &e0)?;
        copies(&cs, 0, n, dst.ptr)?;
        e1.record(&cs)?;
        for _ in 0..K {
            fma_launch(&cc, out.ptr)?;
        }
        e2.record(&cc)?;
        cs.sync()?;
        cc.sync()?;
        cspan.push(e1.elapsed_ms(&e0)?);
        kspan.push(e2.elapsed_ms(&e0)?);
    }
    let cs_m = median(&mut cspan[WARM..].to_vec());
    let ks_m = median(&mut kspan[WARM..].to_vec());
    println!("P5 {{\"id\":\"o3_copy_with_fma\",\"desc\":\"copy span with K busy FMA kernels (2 ms) concurrent on the compute stream\",\"bytes\":{bytes},\"copy_span_median_ms\":{cs_m:.3},\"copy_alone_median_ms\":{copy_alone_med:.3},\"slowdown\":{:.3},\"compute_span_median_ms\":{ks_m:.3},\"gbps_copy_with\":{:.2},\"gbps_copy_alone\":{:.2}}}",
             cs_m / copy_alone_med, gbs(bytes, cs_m), gbs(bytes, copy_alone_med));

    // 4. copy with a concurrent device-memory streaming kernel (2 ms each): DRAM contention
    let mut cspan = Vec::new();
    let mut kspan = Vec::new();
    for _ in 0..WARM + REPS {
        e0.record(&cs)?;
        wait(&cc, &e0)?;
        copies(&cs, 0, n, dst.ptr)?;
        e1.record(&cs)?;
        for _ in 0..K {
            mem_launch(&cc)?;
        }
        e2.record(&cc)?;
        cs.sync()?;
        cc.sync()?;
        cspan.push(e1.elapsed_ms(&e0)?);
        kspan.push(e2.elapsed_ms(&e0)?);
    }
    let cs_m = median(&mut cspan[WARM..].to_vec());
    let ks_m = median(&mut kspan[WARM..].to_vec());
    println!("P5 {{\"id\":\"o4_copy_with_devmem_kernel\",\"desc\":\"copy span with K device-memory streaming kernels (2 ms each, 512 MiB per pass) concurrent\",\"bytes\":{bytes},\"copy_span_median_ms\":{cs_m:.3},\"copy_alone_median_ms\":{copy_alone_med:.3},\"slowdown\":{:.3},\"compute_span_median_ms\":{ks_m:.3}}}",
             cs_m / copy_alone_med);

    // 5. double-buffered pipeline: step k copies P pieces into ring slot k%2 (waits for compute step k-2 to release the
    //    slot), then compute step k (2 ms FMA) waits for copy step k. Total = both streams done.
    let mut tot = Vec::new();
    let mut cspan = Vec::new();
    for _ in 0..WARM + REPS {
        let mut copy_done: Vec<Event> = Vec::new();
        let mut comp_done: Vec<Event> = Vec::new();
        e0.record(&cs)?;
        wait(&cc, &e0)?;
        for step in 0..K {
            if step >= 2 {
                wait(&cs, &comp_done[step - 2])?;
            }
            let slot = ring.ptr + ((step % 2) * P * PIECE) as CUdeviceptr;
            copies(&cs, step * P, P, slot)?;
            let cd = Event::new()?;
            cd.record(&cs)?;
            copy_done.push(cd);
            wait(&cc, &copy_done[step])?;
            fma_launch(&cc, out.ptr)?;
            let kd = Event::new()?;
            kd.record(&cc)?;
            comp_done.push(kd);
        }
        e3.record(&cs)?;
        cs.sync()?;
        cc.sync()?;
        tot.push(comp_done[K - 1].elapsed_ms(&e0)?);
        cspan.push(e3.elapsed_ms(&e0)?);
    }
    let tot_m = median(&mut tot[WARM..].to_vec());
    let cp_m = median(&mut cspan[WARM..].to_vec());
    println!("P5 {{\"id\":\"o5_double_buffered_pipeline\",\"desc\":\"K steps: copy P x 2.3 MB into ring slot k%2, then 2 ms FMA; total device time\",\"bytes\":{bytes},\"total_median_ms\":{tot_m:.3},\"copy_stream_end_median_ms\":{cp_m:.3},\"compute_alone_ms\":{:.3},\"copy_alone_ms\":{copy_alone_med:.3},\"ideal_max_ms\":{:.3}}}",
             K as f32 * TARGET_KERNEL_MS, (K as f32 * TARGET_KERNEL_MS).max(copy_alone_med));
    Ok(())
}

/// Alignment and source check: 4 KiB-aligned pieces of the real layer-24+ expert size (2,301,952 B) from pinned and from
/// mapped host memory, against the 2.3 MB unaligned pieces of section (b).
fn align_section(gpu: &Gpu) -> Result<(), String> {
    let s = gpu.stream()?;
    let (e0, e1) = (Event::new()?, Event::new()?);
    let piece = 2_301_952usize; // 562 x 4096
    let n = 116usize;
    let bytes = n * piece;
    let mut pin = gpu.pinned(bytes)?;
    fill_pattern(pin.as_mut_slice(), 0x5a);
    let mut mp = gpu.mapped(bytes)?;
    fill_pattern(mp.as_mut_slice(), 0x5a);
    let dev = gpu.alloc(bytes)?;
    let (hp, mhp, dp) = (pin.as_slice().as_ptr(), mp.host as *const u8, dev.ptr);
    let r = bench(&s, &e0, &e1, || {
        for i in 0..n {
            gpu.h2d_async(dp + (i * piece) as CUdeviceptr, unsafe { hp.add(i * piece) }, piece, &s)?;
        }
        Ok(())
    })?;
    row("g_pinned_aligned_pieces", "pinned H2D, 4 KiB-aligned 2,301,952 B pieces, one stream", bytes, n, r);
    let r = bench(&s, &e0, &e1, || {
        for i in 0..n {
            gpu.h2d_async(dp + (i * piece) as CUdeviceptr, unsafe { mhp.add(i * piece) }, piece, &s)?;
        }
        Ok(())
    })?;
    row("g_mapped_source_aligned_pieces", "H2D from mapped (cuMemHostAlloc DEVICEMAP) host memory, same pieces", bytes, n, r);
    let big = 256 * MIB;
    let mut pinb = gpu.pinned(big)?;
    fill_pattern(pinb.as_mut_slice(), 0x5a);
    let devb = gpu.alloc(big)?;
    let hb = pinb.as_slice().as_ptr();
    let r = bench(&s, &e0, &e1, || gpu.h2d_async(devb.ptr, hb, big, &s))?;
    row("g2_pinned_256MiB_single_again", "pinned H2D, one 256 MiB copy (repeat of a)", big, 1, r);
    Ok(())
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    let gpu = Gpu::open(0).expect("GPU");
    let k = load_kernels();
    match mode.as_str() {
        "ceil" => ceil_section(&gpu, &k).expect("ceil"),
        "overlap" => overlap_section(&gpu, &k).expect("overlap"),
        "align" => align_section(&gpu).expect("align"),
        _ => panic!("usage: p5_pcie ceil|overlap|align"),
    }
}
