//! Device arrangements of the same quantised values (experiment; see docs/LAYOUT.md).
//!
//! GGUF is the storage format. Here the quantised values of a 2-D weight [rows, k] (Q8_0, Q4_K, Q5_K, Q6_K) are
//! rearranged, never re-quantised, into one of five layouts:
//!   Gguf            the GGUF block bytes as they are
//!   Soa             one contiguous array per field over the whole tensor (scales, mins, qs, qh, ...)
//!   SoaAligned      as Soa, each row's field segment padded to 128 bytes
//!   WarpInterleaved for each group of 32 rows, block k of all 32 rows is contiguous (lane = row in group)
//!   Tile            mma fragment tiles of 16 rows x 16 K-values (byte order of the m16n8k16 A fragment)
//! The kernels (kernels/cuda/layout_test.cu, module "layout_test") are one template per (kind, layout, batch); all
//! variants run the same float operations in the same order, so their results are bitwise equal to Gguf.
use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};

use crate::gemv::WKind;
use crate::mem::DeviceTensor;

pub const MODULE: &str = "layout_test";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Gguf,
    Soa,
    SoaAligned,
    WarpInterleaved,
    Tile,
}

impl Layout {
    pub const ALL: [Layout; 5] = [Layout::Gguf, Layout::Soa, Layout::SoaAligned, Layout::WarpInterleaved, Layout::Tile];

    /// One-letter tag used in kernel names and reports (a..e).
    pub fn tag(self) -> &'static str {
        match self {
            Layout::Gguf => "a",
            Layout::Soa => "b",
            Layout::SoaAligned => "c",
            Layout::WarpInterleaved => "d",
            Layout::Tile => "e",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Layout::Gguf => "gguf",
            Layout::Soa => "soa",
            Layout::SoaAligned => "soa_aligned128",
            Layout::WarpInterleaved => "warp_interleaved32",
            Layout::Tile => "mma_tile16",
        }
    }

    /// Numeric code stored in the cache header.
    pub fn code(self) -> u32 {
        self as u32
    }
}

/// Kernel-name stem of a weight kind, or an error for kinds without a layout kernel.
fn stem(kind: WKind) -> Result<&'static str, String> {
    match kind {
        WKind::Q8_0 => Ok("q8"),
        WKind::Q4K => Ok("q4k"),
        WKind::Q5K => Ok("q5k"),
        WKind::Q6K => Ok("q6k"),
        other => Err(format!("layout: no layout kernels for {other:?}")),
    }
}

/// Values per super-block (32 for Q8_0, 256 for the K-quants) and GGUF bytes per super-block.
pub fn values_per_sb(kind: WKind) -> usize {
    if kind == WKind::Q8_0 { 32 } else { 256 }
}

/// Bytes per GGUF block (the row of `k` values is k / values_per_sb blocks).
pub fn block_bytes(kind: WKind) -> usize {
    kind.row_bytes(values_per_sb(kind))
}

/// Per-super-block record size of each SoA field, in field order (see kernels/cuda/layout_test.cu).
pub fn field_sizes(kind: WKind) -> &'static [usize] {
    match kind {
        WKind::Q8_0 => &[2, 32],
        WKind::Q4K => &[2, 2, 8, 8, 128],
        WKind::Q5K => &[2, 2, 8, 8, 32, 128],
        WKind::Q6K => &[2, 16, 128, 64],
        _ => &[],
    }
}

/// Byte offsets and sizes of the field arrays inside the device buffer of one layout, and the total size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub offsets: Vec<usize>,
    pub sizes: Vec<usize>,
    pub total: usize,
}

/// Storage geometry of a [rows, k] weight of `kind` in `layout`. Rows must be a multiple of 32 for WarpInterleaved and
/// of 16 for Tile; k a multiple of values_per_sb (and of 16 for Tile, which holds for every value of k used here).
pub fn geometry(layout: Layout, kind: WKind, rows: usize, k: usize) -> Result<Geometry, String> {
    let vps = values_per_sb(kind);
    if k % vps != 0 {
        return Err(format!("layout: k {k} is not a multiple of {vps}"));
    }
    let nsb = k / vps;
    if layout == Layout::Gguf {
        let total = rows * nsb * block_bytes(kind);
        return Ok(Geometry { offsets: vec![0], sizes: vec![total], total });
    }
    match layout {
        Layout::WarpInterleaved if rows % 32 != 0 => return Err(format!("layout d: rows {rows} not a multiple of 32")),
        Layout::Tile if rows % 16 != 0 || k % 16 != 0 => return Err(format!("layout e: rows {rows} or k {k} not tile multiples")),
        _ => {}
    }
    let mut offsets = Vec::new();
    let mut sizes = Vec::new();
    let mut off = 0usize;
    for &s in field_sizes(kind) {
        let size = match layout {
            Layout::SoaAligned => rows * (nsb * s).div_ceil(128) * 128,
            _ => rows * nsb * s,
        };
        offsets.push(off);
        sizes.push(size);
        off += size;
    }
    Ok(Geometry { offsets, sizes, total: off })
}

/// A weight in one layout on the device. `buf` holds the field arrays at `offsets` (GGUF: one array).
pub struct LayoutTensor {
    pub buf: DeviceBuf,
    pub layout: Layout,
    pub kind: WKind,
    pub rows: usize,
    pub k: usize,
    pub geo: Geometry,
}

impl LayoutTensor {
    /// Device pointers of the field arrays, padded to six (unused entries are 0).
    fn field_ptrs(&self) -> [CUdeviceptr; 6] {
        let mut p = [0u64; 6];
        for (i, o) in self.geo.offsets.iter().enumerate() {
            p[i] = self.buf.ptr + *o as u64;
        }
        p
    }
    pub fn bytes(&self) -> usize {
        self.geo.total
    }
}

/// Converts a GGUF-layout device tensor (`src`, rows of `k` values in GGUF block order) to `layout`, on the device.
/// No host round trip: the source bytes stay where they are. Gguf is a device-to-device copy.
pub fn convert(gpu: &Gpu, src: &DeviceTensor, kind: WKind, rows: usize, k: usize, layout: Layout, s: &Stream)
    -> Result<LayoutTensor, String> {
    let gg = geometry(Layout::Gguf, kind, rows, k)?;
    if src.bytes() != gg.total {
        return Err(format!("layout: source has {} bytes, expected {}", src.bytes(), gg.total));
    }
    let geo = geometry(layout, kind, rows, k)?;
    let buf = gpu.alloc(geo.total)?;
    if layout == Layout::Gguf {
        gpu.d2d_async(buf.ptr, src.ptr(), geo.total, s)?;
    } else {
        gpu.memset_async(buf.ptr, 0, geo.total, s)?;
        let nsb = k / values_per_sb(kind);
        let mut d = [0u64; 6];
        for (i, o) in geo.offsets.iter().enumerate() {
            d[i] = buf.ptr + *o as u64;
        }
        let n = rows * nsb;
        let name = format!("lt_conv_{}_{}", stem(kind)?, layout.tag());
        gpu.launch(MODULE, &name, [(n as u32).div_ceil(128), 1, 1], [128, 1, 1], 0, s,
                   &[Arg::Ptr(src.ptr()), Arg::Ptr(d[0]), Arg::Ptr(d[1]), Arg::Ptr(d[2]), Arg::Ptr(d[3]),
                     Arg::Ptr(d[4]), Arg::Ptr(d[5]), Arg::I32(rows as i32), Arg::I32(k as i32)])?;
    }
    Ok(LayoutTensor { buf, layout, kind, rows, k, geo })
}

/// How the rows are scheduled over blocks. Plain: one slice of all rows. ExpertGrid: `experts` slices of rows / experts
/// rows each, blockIdx.y = expert (weights stacked by expert along the row axis). SplitK: `ks` partial slices over
/// disjoint super-block ranges, summed afterwards by `lt_reduce`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sched {
    Plain,
    ExpertGrid { experts: usize },
    SplitK { ks: usize },
}

/// y[(slice * batch + b) * rows_per_slice + r] = sum_k W[r][k] * x[b * k + j]. `batch` must be 1, 8 or 64.
/// `y` needs `slices * batch * rows_per_slice` floats; for SplitK the partials go to `scratch` (ks * batch * rows floats)
/// and are reduced into `y` (batch * rows floats). `threads` is the block size (rows per block).
#[allow(clippy::too_many_arguments)]
pub fn gemv(gpu: &Gpu, lt: &LayoutTensor, x: CUdeviceptr, y: CUdeviceptr, scratch: CUdeviceptr, batch: usize,
            sched: Sched, threads: u32, s: &Stream) -> Result<(), String> {
    if !matches!(batch, 1 | 8 | 64) {
        return Err(format!("layout gemv: batch {batch} not in {{1, 8, 64}}"));
    }
    let p = lt.field_ptrs();
    let (rows_per_slice, grid_y, mode, slice_ptr) = match sched {
        Sched::Plain => (lt.rows, 1usize, 0i32, y),
        Sched::ExpertGrid { experts } => {
            if experts == 0 || lt.rows % experts != 0 {
                return Err(format!("layout gemv: {} rows not divisible by {experts} experts", lt.rows));
            }
            (lt.rows / experts, experts, 1, y)
        }
        Sched::SplitK { ks } => (lt.rows, ks, 2, scratch),
    };
    let name = format!("lt_gemv_{}_{}_b{}", stem(lt.kind)?, lt.layout.tag(), batch);
    gpu.launch(MODULE, &name, [(rows_per_slice as u32).div_ceil(threads), grid_y as u32, 1], [threads, 1, 1], 0, s,
               &[Arg::Ptr(p[0]), Arg::Ptr(p[1]), Arg::Ptr(p[2]), Arg::Ptr(p[3]), Arg::Ptr(p[4]), Arg::Ptr(p[5]),
                 Arg::I32(lt.rows as i32), Arg::I32(rows_per_slice as i32), Arg::I32(lt.k as i32), Arg::I32(mode),
                 Arg::Ptr(x), Arg::Ptr(slice_ptr)])?;
    if let Sched::SplitK { ks } = sched {
        let n = batch * lt.rows;
        gpu.launch(MODULE, "lt_reduce", [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
                   &[Arg::Ptr(scratch), Arg::Ptr(y), Arg::I32(ks as i32), Arg::I32(n as i32)])?;
    }
    Ok(())
}

/// Device bytes that a layout occupies for one tensor (for the VRAM table).
pub fn stored_bytes(layout: Layout, kind: WKind, rows: usize, k: usize) -> Result<usize, String> {
    Ok(geometry(layout, kind, rows, k)?.total)
}

// ------------------------------------------------------------------------------------------------------------ cache
/// Identity of a converted tensor on disk: the GGUF file name, the tensor name, the tensor's byte size in the file and
/// the file's modification time. A change to any of them makes the cache entry invalid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheKey {
    pub file: String,
    pub tensor: String,
    pub size: u64,
    pub mtime_ns: u128,
}

const MAGIC: &[u8; 8] = b"ENGLAYT1";

impl CacheKey {
    pub fn new(gguf_path: &std::path::Path, tensor: &str, size: u64) -> Result<Self, String> {
        let meta = std::fs::metadata(gguf_path).map_err(|e| format!("{}: {e}", gguf_path.display()))?;
        let mtime = meta.modified().map_err(|e| format!("mtime: {e}"))?;
        let mtime_ns = mtime.duration_since(std::time::UNIX_EPOCH).map_err(|e| format!("mtime: {e}"))?.as_nanos();
        let file = gguf_path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
        Ok(Self { file, tensor: tensor.to_string(), size, mtime_ns })
    }
    /// File name inside the cache directory.
    pub fn file_name(&self, layout: Layout) -> String {
        let safe: String = format!("{}__{}__{}", self.file, self.tensor, layout.name())
            .chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' }).collect();
        format!("{safe}.layt")
    }
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn get_str(b: &[u8], pos: &mut usize) -> Result<String, String> {
    let n = u32::from_le_bytes(b.get(*pos..*pos + 4).ok_or("short header")?.try_into().unwrap()) as usize;
    *pos += 4;
    let s = std::str::from_utf8(b.get(*pos..*pos + n).ok_or("short header")?).map_err(|e| e.to_string())?.to_string();
    *pos += n;
    Ok(s)
}

fn kind_code(kind: WKind) -> u32 {
    match kind {
        WKind::Q8_0 => 0,
        WKind::Q4K => 1,
        WKind::Q5K => 2,
        WKind::Q6K => 3,
        _ => u32::MAX,
    }
}

/// Writes the converted tensor to `dir` (created if missing). Returns the bytes written (header + payload).
/// The payload comes back to the host once; this is the cache write, not part of the conversion.
pub fn cache_save(gpu: &Gpu, dir: &std::path::Path, key: &CacheKey, lt: &LayoutTensor, s: &Stream) -> Result<u64, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut host = gpu.pinned(lt.bytes())?;
    gpu.d2h_async(host.as_mut_slice().as_mut_ptr(), lt.buf.ptr, lt.bytes(), s)?;
    s.sync()?;
    let mut out = Vec::with_capacity(lt.bytes() + 128);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&lt.layout.code().to_le_bytes());
    out.extend_from_slice(&kind_code(lt.kind).to_le_bytes());
    out.extend_from_slice(&(lt.rows as u64).to_le_bytes());
    out.extend_from_slice(&(lt.k as u64).to_le_bytes());
    put_str(&mut out, &key.file);
    put_str(&mut out, &key.tensor);
    out.extend_from_slice(&key.size.to_le_bytes());
    out.extend_from_slice(&key.mtime_ns.to_le_bytes());
    out.extend_from_slice(&(lt.bytes() as u64).to_le_bytes());
    out.extend_from_slice(host.as_slice());
    let path = dir.join(key.file_name(lt.layout));
    std::fs::write(&path, &out).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(out.len() as u64)
}

/// Loads a cached layout if the file exists and its header matches `key`, layout, kind and shape. Otherwise None.
/// Only the payload is uploaded (host to device); nothing is converted.
pub fn cache_load(gpu: &Gpu, dir: &std::path::Path, key: &CacheKey, layout: Layout, kind: WKind, rows: usize, k: usize,
                  s: &Stream) -> Result<Option<LayoutTensor>, String> {
    let path = dir.join(key.file_name(layout));
    let data = match std::fs::read(&path) {
        Ok(d) => d,
        Err(_) => return Ok(None),
    };
    let parse = || -> Result<Option<Vec<u8>>, String> {
        if data.get(..8) != Some(&MAGIC[..]) {
            return Ok(None);
        }
        let mut p = 8usize;
        let rd32 = |p: &mut usize| -> Result<u32, String> {
            let v = u32::from_le_bytes(data.get(*p..*p + 4).ok_or("short")?.try_into().unwrap());
            *p += 4;
            Ok(v)
        };
        let rd64 = |p: &mut usize| -> Result<u64, String> {
            let v = u64::from_le_bytes(data.get(*p..*p + 8).ok_or("short")?.try_into().unwrap());
            *p += 8;
            Ok(v)
        };
        if rd32(&mut p)? != layout.code() || rd32(&mut p)? != kind_code(kind) || rd64(&mut p)? != rows as u64
            || rd64(&mut p)? != k as u64 {
            return Ok(None);
        }
        let file = get_str(&data, &mut p)?;
        let tensor = get_str(&data, &mut p)?;
        let size = rd64(&mut p)?;
        let mtime = u128::from_le_bytes(data.get(p..p + 16).ok_or("short")?.try_into().unwrap());
        p += 16;
        let n = rd64(&mut p)? as usize;
        if file != key.file || tensor != key.tensor || size != key.size || mtime != key.mtime_ns {
            return Ok(None);
        }
        let payload = data.get(p..p + n).ok_or("truncated cache file")?;
        Ok(Some(payload.to_vec()))
    };
    let payload = match parse()? {
        Some(p) => p,
        None => return Ok(None),
    };
    let geo = geometry(layout, kind, rows, k)?;
    if payload.len() != geo.total {
        return Ok(None);
    }
    let buf = gpu.alloc(geo.total)?;
    let mut host = gpu.pinned(geo.total)?;
    host.as_mut_slice().copy_from_slice(&payload);
    gpu.h2d_async(buf.ptr, host.as_slice().as_ptr(), geo.total, s)?;
    s.sync()?;
    Ok(Some(LayoutTensor { buf, layout, kind, rows, k, geo }))
}
