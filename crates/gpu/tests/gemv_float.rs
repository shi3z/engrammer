use engrammer_backend_cuda::runtime::{Arg, Gpu};
use engrammer_gpu::gemv::{gemv, WKind};

#[test]
fn f32_and_bf16_gemv_match_cpu() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let (rows, k) = (300usize, 2048usize);
    let mut seed = 7u32;
    let mut rnd = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5 };
    let w: Vec<f32> = (0..rows * k).map(|_| rnd()).collect();
    let x: Vec<f32> = (0..k).map(|_| rnd()).collect();
    let cpu: Vec<f32> = (0..rows).map(|r| (0..k).map(|i| w[r * k + i] * x[i]).sum()).collect();
    let wb: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dw = gpu.alloc(wb.len()).unwrap();
    let dx = gpu.alloc(xb.len()).unwrap();
    let dy = gpu.alloc(rows * 4).unwrap();
    let mut h = gpu.pinned(wb.len()).unwrap();
    h.as_mut_slice().copy_from_slice(&wb);
    gpu.h2d_async(dw.ptr, h.as_slice().as_ptr(), wb.len(), &s).unwrap();
    let mut hx = gpu.pinned(xb.len()).unwrap();
    hx.as_mut_slice().copy_from_slice(&xb);
    gpu.h2d_async(dx.ptr, hx.as_slice().as_ptr(), xb.len(), &s).unwrap();
    gemv(&gpu, WKind::F32, dw.ptr, dx.ptr, dy.ptr, rows, k, &s).unwrap();
    let mut out = gpu.pinned(rows * 4).unwrap();
    gpu.d2h_async(out.as_mut_slice().as_mut_ptr(), dy.ptr, rows * 4, &s).unwrap();
    s.sync().unwrap();
    let g: Vec<f32> = out.as_slice().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let maxerr = g.iter().zip(&cpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(maxerr < 1e-4, "f32 gemv max err {maxerr}");

    // BF16: keep the high 16 bits of each f32 (truncation), the CPU reference uses the same truncated values
    let wbf: Vec<u16> = w.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    let wtrunc: Vec<f32> = wbf.iter().map(|b| f32::from_bits((*b as u32) << 16)).collect();
    let cpu2: Vec<f32> = (0..rows).map(|r| (0..k).map(|i| wtrunc[r * k + i] * x[i]).sum()).collect();
    let wbb: Vec<u8> = wbf.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dwb = gpu.alloc(wbb.len()).unwrap();
    let mut hb = gpu.pinned(wbb.len()).unwrap();
    hb.as_mut_slice().copy_from_slice(&wbb);
    gpu.h2d_async(dwb.ptr, hb.as_slice().as_ptr(), wbb.len(), &s).unwrap();
    gemv(&gpu, WKind::BF16, dwb.ptr, dx.ptr, dy.ptr, rows, k, &s).unwrap();
    gpu.d2h_async(out.as_mut_slice().as_mut_ptr(), dy.ptr, rows * 4, &s).unwrap();
    s.sync().unwrap();
    let g2: Vec<f32> = out.as_slice().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let maxerr2 = g2.iter().zip(&cpu2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(maxerr2 < 1e-4, "bf16 gemv max err {maxerr2}");
    println!("f32 gemv max err {maxerr:.3e}, bf16 gemv max err {maxerr2:.3e}");
}
