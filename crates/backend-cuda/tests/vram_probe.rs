//! Measures real device memory with cudaMemGetInfo-equivalent calls (cuMemGetInfo): free memory before and after the
//! CUDA context and after allocating the routed-expert total (21.945e9 bytes, measured from the GGUF directory).
//! Run explicitly: cargo test --release -p engrammer-backend-cuda --test vram_probe -- --nocapture --ignored
use engrammer_backend_cuda::Cuda;

#[test]
#[ignore]
fn probe_device_memory() {
    let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
    let gb = |b: usize| b as f64 / 1e9;
    // a context is needed before cuMemGetInfo reports the usable state
    let cuda = Cuda::new(0).unwrap();
    let (free0, total) = cuda.mem_info();
    println!("total {:.3} GiB ({:.3} GB), free after context {:.3} GiB ({:.3} GB)", gib(total), gb(total), gib(free0), gb(free0));
    let expert_bytes = 21_945_000_000usize;
    let mut bufs = Vec::new();
    let chunk = 1usize << 30; // 1 GiB chunks
    let mut allocated = 0usize;
    while allocated + chunk <= expert_bytes {
        match cuda.alloc(chunk) {
            Ok(b) => { bufs.push(b); allocated += chunk; }
            Err(e) => { println!("allocation failed after {:.3} GB: {e}", gb(allocated)); break; }
        }
    }
    let rest = expert_bytes - allocated;
    let mut ok_rest = false;
    if rest > 0 {
        if let Ok(b) = cuda.alloc(rest) { bufs.push(b); ok_rest = true; }
    }
    let (free1, _) = cuda.mem_info();
    println!("expert-sized allocation: {} GiB in {} chunks, tail ok {}, free now {:.3} GiB ({:.3} GB)",
             gib(allocated), bufs.len(), ok_rest, gib(free1), gb(free1));
    let ctx_overhead = free0 as i64 - free1 as i64;
    println!("(context overhead is not separated from the allocation here; free0 - free1 minus expert bytes is the non-expert usage)");
    let _ = ctx_overhead;
}
