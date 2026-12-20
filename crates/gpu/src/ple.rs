//! PLE layer-1 block on the GPU (CPU reference: engrammer_model::ple::Ple::forward).
//!
//! The 11.5 GB per_layer_token_embd table stays in host RAM. Per call the CPU computes the 16 row indices per
//! token, gathers the 72-byte IQ4_NL rows (f32 out), writes them into one of two pinned buffers, and issues an
//! async H2D copy on one of two copy streams. The compute stream waits on that copy with a device-side event
//! wait, so the next gather on the CPU overlaps the copy in flight. The layer block then runs on the compute
//! stream: key/value GEMV (per token), grouped RMS norms, gate, gated value, norm_conv, depthwise conv with the
//! device-resident history, SiLU and residual add into the hc-stream hidden state.
use std::os::raw::{c_int, c_uint};

use engrammer_backend_cuda::runtime::{Arg, Event, Gpu, PinnedBuf, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_model::hparams::Hparams;
use engrammer_model::ple::{segment_rows, Ple, PleConfig, PleTable};

use crate::gemv::gemv;
use crate::mem::{upload_tensor, DeviceTensor};

type CUevent = engrammer_backend_cuda::runtime::CUevent;
type CUstream = engrammer_backend_cuda::CUstream;

#[link(name = "cuda")]
extern "C" {
    fn cuStreamWaitEvent(s: CUstream, e: CUevent, flags: c_uint) -> c_int;
}

fn wait_event(s: &Stream, e: &Event) -> Result<(), String> {
    let r = unsafe { cuStreamWaitEvent(s.0, e.0, 0) };
    engrammer_backend_cuda::check(r, "cuStreamWaitEvent")
}

/// Per-sequence PLE state on the device (conv history) plus the host-side predecessor tokens.
pub struct PleSeq {
    /// (K-1)*dilation rows of hc_dim f32, oldest first; zero at sequence start.
    pub hist: DeviceBuf,
    /// last n_gram-1 token ids, most recent last.
    pub prev: Vec<u32>,
}

/// GPU residency and pipeline of the layer-1 PLE block.
pub struct PleGpu {
    pub cfg: PleConfig,
    pub n_embd: usize,
    pub hc: usize,
    pub hd: usize,
    pub eps: f32,
    pub kernel: usize,
    pub dilation: usize,
    pub max_tokens: usize,
    table: PleTable,
    key: DeviceTensor,
    value: DeviceTensor,
    norm_key: DeviceBuf,
    norm_query: DeviceBuf,
    norm_conv: DeviceBuf,
    conv: DeviceBuf,
    // scratch, sized for max_tokens
    key_out: DeviceBuf,
    val_out: DeviceBuf,
    key_n: DeviceBuf,
    q_n: DeviceBuf,
    gated: DeviceBuf,
    ext: DeviceBuf,
    // double-buffered staging: gathered rows (pinned host) -> device embedding buffer
    emb: [DeviceBuf; 2],
    pinned: [PinnedBuf; 2],
    copy: [Stream; 2],
    compute: Stream,
    copy_done: [Event; 2],
    compute_done: [Event; 2],
    staged: [usize; 2],
}

fn upload_f32(gpu: &Gpu, v: &[f32]) -> Result<DeviceBuf, String> {
    let bytes = v.len() * 4;
    let buf = gpu.alloc(bytes)?;
    let h = gpu.pinned(bytes)?;
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, h.ptr as *mut u8, bytes) };
    let s = gpu.stream()?;
    gpu.h2d_async(buf.ptr, h.ptr as *const u8, bytes, &s)?;
    s.sync()?;
    Ok(buf)
}

fn scratch(gpu: &Gpu, floats: usize) -> Result<DeviceBuf, String> {
    gpu.alloc(floats * 4)
}

impl PleGpu {
    /// Opens the table and uploads the layer-1 block. `max_tokens` bounds one `stage` call (prefill chunk).
    pub fn new(gpu: &Gpu, g: &mut GgufFile, hp: &Hparams, max_tokens: usize) -> Result<Self, String> {
        let Ple { cfg, mut table, layer } = Ple::open(g, hp)?;
        // the table is read from disk per row otherwise (16 rows per token); keep it in host memory for serving
        table.load_resident()?;
        let il = cfg.layers[0];
        let (n_embd, hc, eps, kernel, dilation) = (layer.n_embd, layer.hc, layer.eps, layer.kernel, layer.dilation);
        let hd = hc * n_embd;
        let hist_rows = (kernel - 1) * dilation;
        let key = upload_tensor(gpu, g, &format!("blk.{il}.ple_key.weight"))?;
        let value = upload_tensor(gpu, g, &format!("blk.{il}.ple_value.weight"))?;
        for t in [&key, &value] {
            if t.wkind().is_none() {
                return Err(format!("PLE projection type {:?} has no GEMV kernel", t.ty));
            }
        }
        let emb_floats = max_tokens * n_embd;
        Ok(Self {
            cfg,
            n_embd,
            hc,
            hd,
            eps,
            kernel,
            dilation,
            max_tokens,
            table,
            key,
            value,
            norm_key: upload_f32(gpu, &layer.norm_key)?,
            norm_query: upload_f32(gpu, &layer.norm_query)?,
            norm_conv: upload_f32(gpu, &layer.norm_conv)?,
            conv: upload_f32(gpu, &layer.conv)?,
            key_out: scratch(gpu, max_tokens * hd)?,
            val_out: scratch(gpu, max_tokens * n_embd)?,
            key_n: scratch(gpu, max_tokens * hd)?,
            q_n: scratch(gpu, max_tokens * hd)?,
            gated: scratch(gpu, max_tokens * hd)?,
            ext: scratch(gpu, hist_rows * hd + max_tokens * hd)?,
            emb: [gpu.alloc(emb_floats * 4)?, gpu.alloc(emb_floats * 4)?],
            pinned: [gpu.pinned(emb_floats * 4)?, gpu.pinned(emb_floats * 4)?],
            copy: [gpu.stream()?, gpu.stream()?],
            compute: gpu.stream()?,
            copy_done: [Event::new()?, Event::new()?],
            compute_done: [Event::new()?, Event::new()?],
            staged: [0, 0],
        })
    }

    /// Fresh device state for one sequence (zero conv history, no predecessors).
    pub fn new_seq(&self, gpu: &Gpu) -> Result<PleSeq, String> {
        let bytes = self.kernel.saturating_sub(1) * self.dilation * self.hd * 4;
        let hist = gpu.alloc(bytes)?;
        if bytes > 0 {
            gpu.memset_async(hist.ptr, 0, bytes, &self.compute)?;
            self.compute.sync()?;
        }
        Ok(PleSeq { hist, prev: Vec::new() })
    }

    /// Device address of the gathered rows of `slot` (T x n_embd f32), valid after `stage` and the copy wait.
    pub fn emb_ptr(&self, slot: usize) -> CUdeviceptr {
        self.emb[slot].ptr
    }

    /// Host-side gather for `tokens` (continuing `seq`), then async H2D into `slot`. Returns once the CPU work is
    /// queued; the copy runs on copy stream `slot`. Updates `seq.prev`. Blocks only if `slot`'s pinned buffer is
    /// still being read by its previous copy.
    pub fn stage(&mut self, gpu: &Gpu, seq: &mut PleSeq, slot: usize, tokens: &[u32]) -> Result<(), String> {
        assert!(slot < 2, "slot");
        assert!(!tokens.is_empty() && tokens.len() <= self.max_tokens, "token count {} out of range", tokens.len());
        // pinned[slot] may still be read by the DMA of the copy issued two stages ago
        self.copy_done[slot].synchronize()?;
        let rows = segment_rows(&self.cfg, &seq.prev, tokens);
        let emb = self.table.gather(&rows)?;
        let bytes = emb.len() * 4;
        unsafe { std::ptr::copy_nonoverlapping(emb.as_ptr() as *const u8, self.pinned[slot].ptr as *mut u8, bytes) };
        // the previous compute that read emb[slot] must finish before it is overwritten
        wait_event(&self.copy[slot], &self.compute_done[slot])?;
        gpu.h2d_async(self.emb[slot].ptr, self.pinned[slot].ptr as *const u8, bytes, &self.copy[slot])?;
        self.copy_done[slot].record(&self.copy[slot])?;
        self.staged[slot] = tokens.len();
        let mut all = seq.prev.clone();
        all.extend_from_slice(tokens);
        let keep = all.len().saturating_sub(self.cfg.n_prev());
        seq.prev = all[keep..].to_vec();
        Ok(())
    }

    /// Stages one token for each of `seqs` (batched decode): every sequence's rows are gathered on the CPU into one
    /// pinned buffer and copied with one H2D transfer on the copy stream. Its rows are then applied with `apply_rows`.
    /// Call once per step, before the layer loop; the host never waits for the GPU here.
    pub fn stage_many(&mut self, gpu: &Gpu, seqs: &mut [&mut PleSeq], tokens: &[u32]) -> Result<(), String> {
        let slot = 0usize;
        assert_eq!(seqs.len(), tokens.len());
        assert!(!tokens.is_empty() && tokens.len() <= self.max_tokens, "batch out of range");
        let row_bytes = self.n_embd * 4;
        for (i, seq) in seqs.iter_mut().enumerate() {
            let rows = segment_rows(&self.cfg, &seq.prev, &tokens[i..i + 1]);
            let emb = self.table.gather(&rows)?;
            let dst = self.pinned[slot].ptr as *mut u8;
            unsafe { std::ptr::copy_nonoverlapping(emb.as_ptr() as *const u8, dst.add(i * row_bytes), row_bytes) };
            let mut all = seq.prev.clone();
            all.push(tokens[i]);
            let keep = all.len().saturating_sub(self.cfg.n_prev());
            seq.prev = all[keep..].to_vec();
        }
        let bytes = tokens.len() * row_bytes;
        wait_event(&self.copy[slot], &self.compute_done[slot])?;
        gpu.h2d_async(self.emb[slot].ptr, self.pinned[slot].ptr as *const u8, bytes, &self.copy[slot])?;
        self.copy_done[slot].record(&self.copy[slot])?;
        self.staged[slot] = tokens.len();
        Ok(())
    }

    /// Waits for the copy of `slot` to finish (host side). Used by tests and for timing.
    pub fn wait_staged(&self, slot: usize) -> Result<(), String> {
        self.copy_done[slot].synchronize()
    }

    /// Runs the layer block on the module's own compute stream (standalone use, e.g. tests); `sync` waits for it.
    pub fn apply_on_own_stream(&self, gpu: &Gpu, seq: &mut PleSeq, slot: usize, hidden: CUdeviceptr) -> Result<(), String> {
        self.apply(gpu, seq, slot, hidden, &self.compute)
    }

    /// Runs the layer block for the T tokens staged in `slot`, in place on `hidden` (T x hc*n_embd f32, device), on the
    /// caller's stream `cs`. The caller's stream must be the one that runs the following layers, so that ordering holds.
    pub fn apply(&self, gpu: &Gpu, seq: &mut PleSeq, slot: usize, hidden: CUdeviceptr, cs: &Stream) -> Result<(), String> {
        self.apply_rows(gpu, seq, slot, 0, self.staged[slot], hidden, cs)
    }

    /// Applies the block to `t_n` rows of the slot starting at staged row `row0` (batched decode: one row per sequence,
    /// all rows staged by one `stage_many`). `hidden` is the first hidden row of these tokens.
    pub fn apply_rows(&self, gpu: &Gpu, seq: &mut PleSeq, slot: usize, row0: usize, t_n: usize, hidden: CUdeviceptr,
                      cs: &Stream) -> Result<(), String> {
        assert!(t_n > 0, "apply without stage");
        assert!(row0 + t_n <= self.staged[slot], "rows {row0}+{t_n} not staged ({})", self.staged[slot]);
        let (ne, hc, hd) = (self.n_embd, self.hc, self.hd);
        let (k, dil) = (self.kernel, self.dilation);
        let hist_rows = (k - 1) * dil;
        wait_event(cs, &self.copy_done[slot])?;
        let emb = self.emb[slot].ptr + (row0 * self.n_embd * 4) as CUdeviceptr;
        let f = 4u64;
        let kind_k = self.key.wkind().unwrap();
        let kind_v = self.value.wkind().unwrap();
        for t in 0..t_n as u64 {
            gemv(gpu, kind_k, self.key.ptr(), emb + t * ne as u64 * f, self.key_out.ptr + t * hd as u64 * f, hd, ne, cs)?;
        }
        for t in 0..t_n as u64 {
            gemv(gpu, kind_v, self.value.ptr(), emb + t * ne as u64 * f, self.val_out.ptr + t * ne as u64 * f, ne, ne, cs)?;
        }
        let grid = [hc as u32, t_n as u32, 1];
        let block = [256u32, 1, 1];
        gpu.launch("util", "util_rms_grouped", grid, block, 0, cs, &[
            Arg::Ptr(self.key_out.ptr), Arg::Ptr(self.norm_key.ptr), Arg::Ptr(self.key_n.ptr),
            Arg::I32(ne as i32), Arg::I32(hc as i32), Arg::F32(self.eps),
        ])?;
        gpu.launch("util", "util_rms_grouped", grid, block, 0, cs, &[
            Arg::Ptr(hidden), Arg::Ptr(self.norm_query.ptr), Arg::Ptr(self.q_n.ptr),
            Arg::I32(ne as i32), Arg::I32(hc as i32), Arg::F32(self.eps),
        ])?;
        gpu.launch("util", "util_ple_gate_mul", grid, block, 0, cs, &[
            Arg::Ptr(self.key_n.ptr), Arg::Ptr(self.q_n.ptr), Arg::Ptr(self.val_out.ptr), Arg::Ptr(self.gated.ptr),
            Arg::I32(ne as i32), Arg::I32(hc as i32), Arg::F32(1.0f32 / (ne as f32).sqrt()),
        ])?;
        // conv input rows: [history | this segment]
        let hist_bytes = (hist_rows * hd * 4) as usize;
        gpu.d2d_async(self.ext.ptr, seq.hist.ptr, hist_bytes, cs)?;
        let conv_in = self.ext.ptr + hist_bytes as u64;
        gpu.launch("util", "util_rms_grouped", grid, block, 0, cs, &[
            Arg::Ptr(self.gated.ptr), Arg::Ptr(self.norm_conv.ptr), Arg::Ptr(conv_in),
            Arg::I32(ne as i32), Arg::I32(hc as i32), Arg::F32(self.eps),
        ])?;
        let total = (t_n * hd) as u32;
        gpu.launch("util", "util_ple_conv", [total.div_ceil(256), 1, 1], block, 0, cs, &[
            Arg::Ptr(self.ext.ptr), Arg::Ptr(self.conv.ptr), Arg::Ptr(self.gated.ptr), Arg::Ptr(hidden),
            Arg::I32(hd as i32), Arg::I32(k as i32), Arg::I32(dil as i32), Arg::I32(t_n as i32),
        ])?;
        // new history = last hist_rows rows of the conv input
        gpu.d2d_async(seq.hist.ptr, self.ext.ptr + (t_n * hd * 4) as u64, hist_bytes, cs)?;
        self.compute_done[slot].record(cs)?;
        Ok(())
    }

    /// Waits for all queued PLE work (compute stream).
    pub fn sync(&self) -> Result<(), String> {
        self.compute.sync()
    }
}
