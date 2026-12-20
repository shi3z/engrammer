//! Virtual Context Engine on the GPU, on real GGUF attention weights of layers 3 and 7 (both QSA, kpool 4).
//!
//! Reference: the existing `FullAttnLayer::forward` over `fullattn::KvPool` + `fullattn::PageTable`, decode of N tokens
//! then one probe token through layer 3 then layer 7 (the output of layer 7 is the quantity compared; it is the
//! attention stack output, not the LM logits).
//! Checks:
//!  1. VCE forward (page list from the sequence table) == the existing path, bit for bit.
//!  2. Relocation: every page of the sequence moved to random other physical ids (device copy), then the probe:
//!     bit-identical to the non-relocated run.
//!  3. Eviction round trip: every page to pinned host slots (async D2H), checkpoint, restore to other physical ids
//!     (async H2D): page images byte-identical, probe bit-identical.
//!  4. Copy-on-write: fork, the shared tail page is copied on the first write of the fork; the fork's output equals the
//!     reference, the parent's output is unchanged after the fork writes, and reference counts return to 1 on release.
//! Env `ENGRAMMER_GGUF_DIR` overrides the model directory. One #[test] so the process opens a single CUDA context.
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::fullattn::{kv_config, FullAttnLayer, FullAttnScratch, KvPool, PageTable};
use engrammer_gpu::vce::{EvictPolicy, LruPolicy, Loc, SeqId, Vce, VceConfig};
use engrammer_model::full_attention::FullAttnConfig;
use engrammer_model::hparams::Hparams;

const PS: usize = 16;
const N: usize = 40; // history positions 0..N, probe at position N
const MAX_TOKENS: usize = 128;
const MAX_CTX: usize = 512;
const GPU_PAGES: usize = 64;
const KPOOL: usize = 4;

fn model_parts() -> [PathBuf; 2] {
    let d = std::env::var_os("ENGRAMMER_GGUF_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL")
    });
    [d.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), d.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")]
}

struct Lcg(u32);
impl Lcg {
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
                (self.0 >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
            })
            .collect()
    }
}

fn to_dev(gpu: &Gpu, s: &Stream, host: &[f32]) -> DeviceBuf {
    let bytes = host.len() * 4;
    let dev = gpu.alloc(bytes).unwrap();
    let mut h = gpu.pinned(bytes).unwrap();
    for (d, v) in h.as_mut_slice().chunks_exact_mut(4).zip(host) {
        d.copy_from_slice(&v.to_le_bytes());
    }
    gpu.h2d_async(dev.ptr, h.as_slice().as_ptr(), bytes, s).unwrap();
    s.sync().unwrap();
    dev
}

fn from_dev_bytes(gpu: &Gpu, s: &Stream, ptr: CUdeviceptr, bytes: usize) -> Vec<u8> {
    let mut h = gpu.pinned(bytes).unwrap();
    gpu.d2h_async(h.as_mut_slice().as_mut_ptr(), ptr, bytes, s).unwrap();
    s.sync().unwrap();
    h.as_slice().to_vec()
}

fn from_dev(gpu: &Gpu, s: &Stream, ptr: CUdeviceptr, n: usize) -> Vec<f32> {
    from_dev_bytes(gpu, s, ptr, n * 4)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
}

fn max_abs(a: &[f32]) -> f32 {
    a.iter().fold(0f32, |m, v| m.max(v.abs()))
}

struct Env {
    gpu: Gpu,
    s: Stream,
    parts: [PathBuf; 2],
    hp: Hparams,
}

impl Env {
    fn new() -> Self {
        let parts = model_parts();
        let g = GgufFile::open(&parts[..]).expect("open GGUF");
        let hp = Hparams::from_gguf(&g).expect("hparams");
        let gpu = Gpu::open(0).expect("open GPU");
        let s = gpu.stream().unwrap();
        Self { gpu, s, parts, hp }
    }
    fn open(&self) -> GgufFile {
        GgufFile::open(&self.parts[..]).expect("open GGUF")
    }
    fn attn_cfg(&self) -> FullAttnConfig {
        FullAttnConfig::from_hparams(&self.hp, KPOOL)
    }
    fn n_full_layers(&self) -> usize {
        self.hp.recurrent.iter().take(self.hp.n_layer).filter(|r| !**r).count()
    }
    fn kv(&self) -> engrammer_model::full_attention::paged_kv::PagedKvConfig {
        kv_config(&self.attn_cfg(), PS, self.n_full_layers()).unwrap()
    }
    /// Layer 3 uses KV slot 0 and layer 7 slot 1 of the page (the first two full-attention layers).
    fn layers(&self) -> (FullAttnLayer, FullAttnLayer) {
        let l3 = FullAttnLayer::load(&self.gpu, &mut self.open(), 3, self.attn_cfg(), 0).expect("layer 3");
        let l7 = FullAttnLayer::load(&self.gpu, &mut self.open(), 7, self.attn_cfg(), 1).expect("layer 7");
        (l3, l7)
    }
    fn new_vce(&self, host_pages: usize) -> Vce<'_> {
        let kv = self.kv();
        Vce::new(&self.gpu, VceConfig {
            kv,
            gpu_pages: GPU_PAGES,
            host_budget_bytes: host_pages * kv.page_bytes(),
            attn: self.attn_cfg(),
            max_tokens: MAX_TOKENS,
            max_ctx: MAX_CTX,
        })
        .expect("VCE")
    }
}

/// One decode step (position `pos`) through layer 3 then layer 7; `y7` receives the layer-7 output.
#[allow(clippy::too_many_arguments)]
fn vce_step(env: &Env, v: &mut Vce, seq: SeqId, l3: &FullAttnLayer, l7: &FullAttnLayer, pos: usize, x: CUdeviceptr,
            y3: CUdeviceptr, y7: CUdeviceptr, pol: &mut dyn EvictPolicy) {
    v.forward(&env.s, seq, l3, pos, 1, x, y3, pol).unwrap();
    v.forward(&env.s, seq, l7, pos, 1, y3, y7, pol).unwrap();
}

/// Reference: the existing `FullAttnLayer::forward` path. Returns the layer-7 output of every position (bit patterns
/// are compared, so each step's output is kept).
fn existing_path(env: &Env, l3: &FullAttnLayer, l7: &FullAttnLayer, xs: &[CUdeviceptr], y3: CUdeviceptr, y7: CUdeviceptr) -> Vec<Vec<f32>> {
    let gpu = &env.gpu;
    let s = &env.s;
    let kv = env.kv();
    let mut pool = KvPool::new(gpu, kv, GPU_PAGES).unwrap();
    let mut table = PageTable::new(PS).unwrap();
    let mut sc = FullAttnScratch::new(gpu, &env.attn_cfg(), PS, MAX_TOKENS, MAX_CTX).unwrap();
    let mut outs = Vec::new();
    for (pos, &x) in xs.iter().enumerate() {
        l3.forward(gpu, s, &mut pool, &mut table, &mut sc, pos, 1, x, y3).unwrap();
        l7.forward(gpu, s, &mut pool, &mut table, &mut sc, pos, 1, y3, y7).unwrap();
        outs.push(from_dev(gpu, s, y7, env.hp.n_embd));
    }
    sc.free(gpu).unwrap();
    pool.free(gpu).unwrap();
    outs
}

/// Physical ids of a fully resident sequence (panics on a host page).
fn gpu_ids(v: &Vce, seq: SeqId) -> Vec<u32> {
    v.locs(seq).iter().map(|l| match l { Loc::Gpu(p) => *p, _ => panic!("page on host") }).collect()
}

fn gather(env: &Env, v: &Vce, seq: SeqId) -> Vec<Vec<u8>> {
    let pb = v.kv.page_bytes();
    v.locs(seq)
        .iter()
        .map(|l| match l {
            Loc::Gpu(p) => {
                let ptr = v.page_ptr(*p);
                from_dev_bytes(&env.gpu, &env.s, ptr, pb)
            }
            Loc::Host(_) => panic!("page not resident"),
        })
        .collect()
}

#[test]
fn vce_suite() {
    let env = Env::new();
    let gpu = &env.gpu;
    let s = &env.s;
    let ne = env.hp.n_embd;
    let (l3, l7) = env.layers();
    let mut lcg = Lcg(4242);
    let xs_host: Vec<Vec<f32>> = (0..=N).map(|_| lcg.vec(ne)).collect();
    let xs: Vec<DeviceBuf> = xs_host.iter().map(|x| to_dev(gpu, s, x)).collect();
    let xs_ptr: Vec<CUdeviceptr> = xs.iter().map(|b| b.ptr).collect();
    let x_alt = to_dev(gpu, s, &lcg.vec(ne));
    let y3 = gpu.alloc(ne * 4).unwrap();
    let y7 = gpu.alloc(ne * 4).unwrap();
    let mut pol = LruPolicy;
    let n_pages = (N + 1).div_ceil(PS); // pages holding positions 0..=N
    println!("model: {} full-attention layers, page {} bytes, {} logical pages for {} positions",
             env.n_full_layers(), env.kv().page_bytes(), n_pages, N + 1);

    // 1. existing path (reference) and VCE path, no relocation
    let ref_steps = existing_path(&env, &l3, &l7, &xs_ptr[..=N], y3.ptr, y7.ptr);
    let reference = ref_steps[N].clone();
    let ref_norm = max_abs(&reference);
    let mut v = env.new_vce(0);
    let seq = v.new_seq();
    for pos in 0..N {
        vce_step(&env, &mut v, seq, &l3, &l7, pos, xs_ptr[pos], y3.ptr, y7.ptr, &mut pol);
    }
    vce_step(&env, &mut v, seq, &l3, &l7, N, xs_ptr[N], y3.ptr, y7.ptr, &mut pol);
    v.checkpoint(s).unwrap();
    let probe_vce = from_dev(gpu, s, y7.ptr, ne);
    let d = max_abs_diff(&reference, &probe_vce);
    println!("1. VCE forward vs existing FullAttnLayer::forward: bit-identical = {}, max abs {:.3e}, rel {:.3e} (|out| max {:.3e})",
             bits_equal(&reference, &probe_vce), d, d / ref_norm, ref_norm);
    assert!(bits_equal(&reference, &probe_vce), "VCE forward differs from the existing path");
    let pages_before: Vec<u32> = v.locs(seq).iter().map(|l| match l { Loc::Gpu(p) => *p, _ => panic!() }).collect();
    let snap_before = gather(&env, &v, seq);

    // 2. relocation of every page, then the probe token on a second decode of the same history
    let mut v2 = env.new_vce(0);
    let seq2 = v2.new_seq();
    for pos in 0..N {
        vce_step(&env, &mut v2, seq2, &l3, &l7, pos, xs_ptr[pos], y3.ptr, y7.ptr, &mut pol);
    }
    v2.checkpoint(s).unwrap();
    let old: Vec<u32> = v2.locs(seq2).iter().map(|l| match l { Loc::Gpu(p) => *p, _ => panic!() }).collect();
    let moved = v2.relocate(s, seq2, 0xC0FFEE).unwrap();
    let new: Vec<u32> = v2.locs(seq2).iter().map(|l| match l { Loc::Gpu(p) => *p, _ => panic!() }).collect();
    assert_eq!(moved, n_pages);
    assert!(old.iter().zip(&new).all(|(a, b)| a != b), "a page kept its physical id: {old:?} -> {new:?}");
    vce_step(&env, &mut v2, seq2, &l3, &l7, N, xs_ptr[N], y3.ptr, y7.ptr, &mut pol);
    v2.checkpoint(s).unwrap();
    let probe_rel = from_dev(gpu, s, y7.ptr, ne);
    println!("2. relocation: {n_pages} pages moved, physical ids {old:?} -> {new:?}");
    println!("   probe after relocation vs non-relocated: bit-identical = {}, max abs {:.3e}, rel {:.3e}",
             bits_equal(&probe_vce, &probe_rel), max_abs_diff(&probe_vce, &probe_rel),
             max_abs_diff(&probe_vce, &probe_rel) / ref_norm);
    assert!(bits_equal(&probe_vce, &probe_rel), "relocation changed the output");
    assert_eq!(v2.locs(seq2).len(), pages_before.len());
    v2.free().unwrap();

    // 2b. pages move between steps. Before step pos: relocation of every page (pos % 3 == 0), or eviction of every page
    // to host followed by restore with no checkpoint in between (pos % 4 == 1; the restore targets are pages whose
    // eviction copies are still in flight). Each step's layer-7 output must equal the reference of that step bit for
    // bit, and the batched seq_pages row must equal the sequence's current ids before the step.
    let max_pages = MAX_CTX.div_ceil(PS);
    let mut v6 = env.new_vce(GPU_PAGES);
    let seq6 = v6.new_seq();
    let (mut n_reloc, mut n_restore, mut n_changed, mut prev_ids): (usize, usize, usize, Option<Vec<u32>>) = (0, 0, 0, None);
    let mut all_steps_equal = true;
    for pos in 0..=N {
        v6.schedule(seq6);
        if pos > 0 && pos % 3 == 0 {
            n_reloc += v6.relocate(s, seq6, 0x1000 + pos as u64).unwrap();
        }
        if pos > 0 && pos % 4 == 1 {
            v6.evict_seq(s, seq6).unwrap();
            let free_before = v6.n_free_gpu();
            v6.restore_seq(s, seq6, &mut pol).unwrap();
            n_restore += 1;
            if pos == 5 {
                println!("   (restore at pos 5: {free_before} GPU pages free, {} retiring, no checkpoint before the restore)", v6.n_pending());
            }
        }
        let ids = gpu_ids(&v6, seq6);
        let row = v6.seq_pages_table(&[seq6], max_pages).unwrap();
        assert_eq!(&row[..ids.len()], &ids[..], "batched table row differs from the sequence table at pos {pos}");
        assert!(row[ids.len()..].iter().all(|&p| p == 0));
        if let Some(p) = &prev_ids {
            if *p != ids {
                n_changed += 1;
            }
        }
        prev_ids = Some(ids);
        vce_step(&env, &mut v6, seq6, &l3, &l7, pos, xs_ptr[pos], y3.ptr, y7.ptr, &mut pol);
        let out = from_dev(gpu, s, y7.ptr, ne);
        if !bits_equal(&out, &ref_steps[pos]) {
            all_steps_equal = false;
            println!("   step {pos} differs from the reference, max abs {:.3e}", max_abs_diff(&out, &ref_steps[pos]));
        }
    }
    v6.checkpoint(s).unwrap();
    println!("2b. per-step moves: {n_reloc} page relocations, {n_restore} evict+restore cycles, physical ids changed between {n_changed} of {N} step boundaries");
    println!("   every step's layer-7 output bit-identical to the existing path = {all_steps_equal}, stats {:?}", v6.stats);
    assert!(all_steps_equal, "moving pages between steps changed an output");
    assert!(n_changed > 0 && n_reloc > 0, "page ids did not move between steps");
    v6.free().unwrap();

    // 3. eviction round trip: all pages to host, restore to other physical ids
    let mut v3 = env.new_vce(GPU_PAGES);
    let seq3 = v3.new_seq();
    v3.enable_timeline();
    for pos in 0..N {
        vce_step(&env, &mut v3, seq3, &l3, &l7, pos, xs_ptr[pos], y3.ptr, y7.ptr, &mut pol);
    }
    v3.checkpoint(s).unwrap();
    let old3: Vec<u32> = v3.locs(seq3).iter().map(|l| match l { Loc::Gpu(p) => *p, _ => panic!() }).collect();
    let snap3 = gather(&env, &v3, seq3);
    let n_ev = v3.evict_seq(s, seq3).unwrap();
    v3.checkpoint(s).unwrap();
    assert_eq!(n_ev, n_pages);
    assert_eq!(v3.n_free_host(), v3.host_capacity() - n_pages, "host slots not held while evicted");
    assert_eq!(v3.n_free_gpu(), GPU_PAGES, "evicted pages not returned to the pool");
    let targets: Vec<u32> = v3.free_gpu_pages().into_iter().filter(|p| !old3.contains(p)).take(n_pages).collect();
    assert_eq!(targets.len(), n_pages);
    v3.restore_seq_to(seq3, &targets).unwrap();
    v3.checkpoint(s).unwrap();
    let new3: Vec<u32> = v3.locs(seq3).iter().map(|l| match l { Loc::Gpu(p) => *p, _ => panic!() }).collect();
    let snap3_after = gather(&env, &v3, seq3);
    let images_equal = bits_equal_bytes(&snap3, &snap3_after);
    println!("3. eviction round trip: {n_ev} pages D2H to host slots, restored H2D to {new3:?} (was {old3:?})");
    println!("   page images (all {n_pages} pages, {} bytes each) byte-identical after the round trip = {images_equal}", env.kv().page_bytes());
    assert!(images_equal, "page image changed in the eviction round trip");
    assert!(old3.iter().zip(&new3).all(|(a, b)| a != b), "restore reused a physical id");
    assert_eq!(v3.n_free_host(), v3.host_capacity(), "host slots not returned after restore");
    // the probe waits for the restores on the compute stream
    vce_step(&env, &mut v3, seq3, &l3, &l7, N, xs_ptr[N], y3.ptr, y7.ptr, &mut pol);
    v3.checkpoint(s).unwrap();
    let probe_ev = from_dev(gpu, s, y7.ptr, ne);
    println!("   probe vs non-evicted run: bit-identical = {}, max abs {:.3e}, timed copies {}, stats {:?}",
             bits_equal(&probe_vce, &probe_ev), max_abs_diff(&probe_vce, &probe_ev), v3.timeline().len(), v3.stats);
    assert!(bits_equal(&probe_vce, &probe_ev), "eviction round trip changed the output");
    v3.free().unwrap();

    // 3b. evict everything and restore it at once, no checkpoint in between: the restore targets are pages whose
    // eviction copies are still queued on the copy stream. Ordering on the copy stream makes that safe.
    let mut v7 = env.new_vce(GPU_PAGES);
    let seq7 = v7.new_seq();
    for pos in 0..N {
        vce_step(&env, &mut v7, seq7, &l3, &l7, pos, xs_ptr[pos], y3.ptr, y7.ptr, &mut pol);
    }
    v7.checkpoint(s).unwrap();
    let snap7 = gather(&env, &v7, seq7);
    let old7 = gpu_ids(&v7, seq7);
    v7.evict_seq(s, seq7).unwrap();
    let retiring_at_restore = v7.n_pending();
    v7.restore_seq(s, seq7, &mut pol).unwrap();
    let new7 = gpu_ids(&v7, seq7);
    v7.checkpoint(s).unwrap();
    let images7 = bits_equal_bytes(&snap7, &gather(&env, &v7, seq7));
    vce_step(&env, &mut v7, seq7, &l3, &l7, N, xs_ptr[N], y3.ptr, y7.ptr, &mut pol);
    v7.checkpoint(s).unwrap();
    let probe7 = from_dev(gpu, s, y7.ptr, ne);
    println!("3b. evict + restore without checkpoint: {retiring_at_restore} pages still retiring at restore, ids {old7:?} -> {new7:?}");
    println!("   page images identical = {images7}, probe bit-identical = {}", bits_equal(&probe_vce, &probe7));
    assert!(images7 && bits_equal(&probe_vce, &probe7), "in-flight restore changed the data");
    v7.free().unwrap();

    // 4. copy-on-write prefix sharing
    let mut v4 = env.new_vce(0);
    let a = v4.new_seq();
    for pos in 0..N {
        vce_step(&env, &mut v4, a, &l3, &l7, pos, xs_ptr[pos], y3.ptr, y7.ptr, &mut pol);
    }
    v4.checkpoint(s).unwrap();
    let b = v4.fork(a).unwrap();
    let shared_tail = match v4.locs(a)[n_pages - 1] { Loc::Gpu(p) => p, _ => panic!() };
    assert_eq!(v4.refcount(shared_tail), 2);
    // the fork writes the probe position: its shared tail page is copied first
    vce_step(&env, &mut v4, b, &l3, &l7, N, xs_ptr[N], y3.ptr, y7.ptr, &mut pol);
    v4.checkpoint(s).unwrap();
    let probe_fork = from_dev(gpu, s, y7.ptr, ne);
    let b_tail = match v4.locs(b)[n_pages - 1] { Loc::Gpu(p) => p, _ => panic!() };
    let a_tail_after_fork = match v4.locs(a)[n_pages - 1] { Loc::Gpu(p) => p, _ => panic!() };
    assert_ne!(b_tail, shared_tail);
    assert_eq!(a_tail_after_fork, shared_tail);
    assert_eq!(v4.refcount(shared_tail), 1);
    let shared_prefix = match v4.locs(a)[0] { Loc::Gpu(p) => p, _ => panic!() };
    assert_eq!(v4.refcount(shared_prefix), 2, "untouched prefix page must stay shared");
    // the parent writes a different token at the same position: must not disturb the fork
    vce_step(&env, &mut v4, a, &l3, &l7, N, x_alt.ptr, y3.ptr, y7.ptr, &mut pol);
    v4.checkpoint(s).unwrap();
    let probe_parent_alt = from_dev(gpu, s, y7.ptr, ne);
    println!("4. copy-on-write: fork shared {n_pages} pages, cow copies = {}, fork probe bit-identical to reference = {}, parent (different token) differs from reference by {:.3e}",
             v4.stats.cow_copies, bits_equal(&probe_vce, &probe_fork), max_abs_diff(&probe_vce, &probe_parent_alt));
    assert_eq!(v4.stats.cow_copies, 1);
    assert!(bits_equal(&probe_vce, &probe_fork), "fork output differs from the reference: copy-on-write copied wrong data");
    assert!(max_abs_diff(&probe_vce, &probe_parent_alt) > 0.0);
    // refcounts return to 1 once the fork is released
    v4.release(s, b).unwrap();
    v4.checkpoint(s).unwrap();
    assert_eq!(v4.refcount(shared_prefix), 1);
    assert_eq!(v4.n_free_gpu(), GPU_PAGES - n_pages, "fork release leaked pages");
    v4.release(s, a).unwrap();
    v4.checkpoint(s).unwrap();
    assert_eq!(v4.n_free_gpu(), GPU_PAGES, "pages leaked after releasing both sequences");
    println!("   after releasing both: free pages {} of {}", v4.n_free_gpu(), GPU_PAGES);
    v4.free().unwrap();

    // 5. the host budget bounds the backing store
    let mut v5 = env.new_vce(2);
    let s5 = v5.new_seq();
    for pos in 0..N {
        vce_step(&env, &mut v5, s5, &l3, &l7, pos, xs_ptr[pos], y3.ptr, y7.ptr, &mut pol);
    }
    v5.checkpoint(s).unwrap();
    let err = v5.evict_seq(s, s5).err();
    println!("5. host budget of 2 slots, evicting {n_pages} pages: {}", err.clone().unwrap_or_default());
    assert!(err.is_some());
    v5.checkpoint(s).unwrap();
    v5.free().unwrap();

    for b in xs {
        gpu.free(b).unwrap();
    }
    gpu.free(x_alt).unwrap();
    gpu.free(y3).unwrap();
    gpu.free(y7).unwrap();
    let _ = (snap_before, pages_before);
}

fn bits_equal_bytes(a: &[Vec<u8>], b: &[Vec<u8>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x == y)
}
