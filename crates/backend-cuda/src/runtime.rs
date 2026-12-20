//! Shared GPU runtime: multiple cubin modules, streams, pinned host memory, async copies, events and typed launches.
//! Every kernel family lives in its own .cu file under kernels/cuda/, compiled to a sm_86 cubin by kernels/cuda/build.sh.
//! Register a new cubin in KERNEL_IMAGES below; nothing else in this crate needs to change.
#![allow(non_camel_case_types, dead_code)]
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::os::raw::{c_char, c_int, c_uint};

use crate::{check, CUcontext, CUdevice, CUdeviceptr, CUfunction, CUmodule, CUresult, CUstream, DeviceBuf};

pub type CUevent = *mut c_void;

/// Process-wide counters for the measurements the engine reports: kernel launches, host-device transfer bytes,
/// and stream synchronisations. Plain relaxed atomics; they cost one add per call.
pub mod stats {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub static LAUNCHES: AtomicU64 = AtomicU64::new(0);
    pub static H2D_BYTES: AtomicU64 = AtomicU64::new(0);
    pub static D2H_BYTES: AtomicU64 = AtomicU64::new(0);
    pub static SYNCS: AtomicU64 = AtomicU64::new(0);
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Snapshot {
        pub launches: u64,
        pub h2d_bytes: u64,
        pub d2h_bytes: u64,
        pub syncs: u64,
    }
    pub fn snapshot() -> Snapshot {
        Snapshot { launches: LAUNCHES.load(Relaxed), h2d_bytes: H2D_BYTES.load(Relaxed),
                   d2h_bytes: D2H_BYTES.load(Relaxed), syncs: SYNCS.load(Relaxed) }
    }
    pub fn add_launch() { LAUNCHES.fetch_add(1, Relaxed); }
    pub fn add_h2d(b: usize) { H2D_BYTES.fetch_add(b as u64, Relaxed); }
    pub fn add_d2h(b: usize) { D2H_BYTES.fetch_add(b as u64, Relaxed); }
    pub fn add_sync() { SYNCS.fetch_add(1, Relaxed); }
}

#[link(name = "cuda")]
extern "C" {
    fn cuCtxCreate_v2(ctx: *mut CUcontext, flags: c_uint, dev: CUdevice) -> CUresult;
    fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult;
    fn cuInit(flags: c_uint) -> CUresult;
    fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
    fn cuModuleGetFunction(f: *mut CUfunction, module: CUmodule, name: *const c_char) -> CUresult;
    fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytes: usize) -> CUresult;
    fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;
    fn cuStreamCreate(s: *mut CUstream, flags: c_uint) -> CUresult;
    fn cuStreamDestroy_v2(s: CUstream) -> CUresult;
    fn cuStreamSynchronize(s: CUstream) -> CUresult;
    fn cuMemHostAlloc(p: *mut *mut c_void, bytes: usize, flags: c_uint) -> CUresult;
    fn cuMemFreeHost(p: *mut c_void) -> CUresult;
    fn cuMemHostGetDevicePointer_v2(dptr: *mut CUdeviceptr, p: *mut c_void, flags: c_uint) -> CUresult;
    fn cuMemcpyHtoDAsync_v2(dst: CUdeviceptr, src: *const c_void, bytes: usize, s: CUstream) -> CUresult;
    fn cuMemcpyDtoHAsync_v2(dst: *mut c_void, src: CUdeviceptr, bytes: usize, s: CUstream) -> CUresult;
    fn cuMemcpyDtoDAsync_v2(dst: CUdeviceptr, src: CUdeviceptr, bytes: usize, s: CUstream) -> CUresult;
    fn cuMemsetD8Async(dst: CUdeviceptr, v: u8, n: usize, s: CUstream) -> CUresult;
    fn cuEventCreate(e: *mut CUevent, flags: c_uint) -> CUresult;
    fn cuEventDestroy_v2(e: CUevent) -> CUresult;
    fn cuEventRecord(e: CUevent, s: CUstream) -> CUresult;
    fn cuEventSynchronize(e: CUevent) -> CUresult;
    fn cuEventElapsedTime(ms: *mut f32, a: CUevent, b: CUevent) -> CUresult;
    fn cuLaunchKernel(f: CUfunction, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint,
                      shared: c_uint, stream: CUstream, params: *mut *mut c_void, extra: *mut *mut c_void) -> CUresult;
}

/// All kernel images, by module name. The name is used in `Gpu::launch`.
pub const KERNEL_IMAGES: &[(&str, &[u8])] = &[
    ("gemv", include_bytes!("../../../kernels/cuda/gemv_quant.cubin")),
    ("moe", include_bytes!("../../../kernels/cuda/moe.cubin")),
    ("linattn", include_bytes!("../../../kernels/cuda/linattn.cubin")),
    ("linattn_b", include_bytes!("../../../kernels/cuda/linattn_b.cubin")),
    ("fullattn", include_bytes!("../../../kernels/cuda/fullattn.cubin")),
    ("fullattn_b", include_bytes!("../../../kernels/cuda/fullattn_b.cubin")),
    ("hc", include_bytes!("../../../kernels/cuda/hc.cubin")),
    ("util", include_bytes!("../../../kernels/cuda/util.cubin")),
    ("cache", include_bytes!("../../../kernels/cuda/cache.cubin")),
    ("prefill", include_bytes!("../../../kernels/cuda/prefill.cubin")),
    ("fuse", include_bytes!("../../../kernels/cuda/fuse.cubin")),
    ("gemm_b", include_bytes!("../../../kernels/cuda/gemm_b.cubin")),
    ("moe_b", include_bytes!("../../../kernels/cuda/moe_b.cubin")),
    ("sample", include_bytes!("../../../kernels/cuda/sample.cubin")),
    ("layout_test", include_bytes!("../../../kernels/cuda/layout_test.cubin")),
];

/// A stream handle. Operations queued on it run in order; different streams may overlap.
pub struct Stream(pub CUstream);

impl Stream {
    pub fn sync(&self) -> Result<(), String> {
        stats::add_sync();
        check(unsafe { cuStreamSynchronize(self.0) }, "cuStreamSynchronize")
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { cuStreamDestroy_v2(self.0) };
    }
}

/// Page-locked host memory: the only host memory used for PCIe transfers that must overlap with compute.
pub struct PinnedBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

impl PinnedBuf {
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.bytes) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.bytes) }
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        unsafe { cuMemFreeHost(self.ptr) };
    }
}

/// CUDA event used for timing (elapsed time between two recorded events, GPU side).
pub struct Event(pub CUevent);

impl Event {
    pub fn new() -> Result<Self, String> {
        let mut e: CUevent = std::ptr::null_mut();
        check(unsafe { cuEventCreate(&mut e, 0) }, "cuEventCreate")?;
        Ok(Self(e))
    }
    pub fn record(&self, s: &Stream) -> Result<(), String> {
        check(unsafe { cuEventRecord(self.0, s.0) }, "cuEventRecord")
    }
    pub fn synchronize(&self) -> Result<(), String> {
        check(unsafe { cuEventSynchronize(self.0) }, "cuEventSynchronize")
    }
    /// milliseconds from `start` to `self`
    pub fn elapsed_ms(&self, start: &Event) -> Result<f32, String> {
        let mut ms = 0f32;
        check(unsafe { cuEventElapsedTime(&mut ms, start.0, self.0) }, "cuEventElapsedTime")?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        unsafe { cuEventDestroy_v2(self.0) };
    }
}

/// Page-locked host memory mapped into the device address space (zero-copy): kernels read it over PCIe through `dev`.
/// Used for weights that do not fit in VRAM. The host pointer is for loading only.
pub struct MappedBuf {
    pub host: *mut c_void,
    pub dev: CUdeviceptr,
    pub bytes: usize,
}

impl MappedBuf {
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.host as *mut u8, self.bytes) }
    }
}

impl Drop for MappedBuf {
    fn drop(&mut self) {
        unsafe { cuMemFreeHost(self.host) };
    }
}

/// A typed kernel argument. Pointers are device addresses.
#[derive(Clone, Copy, Debug)]
pub enum Arg {
    Ptr(CUdeviceptr),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
}

/// Context plus all loaded kernel modules. One per device.
pub struct Gpu {
    pub ctx: CUcontext,
    pub dev: CUdevice,
    modules: HashMap<&'static str, CUmodule>,
    funcs: RefCell<HashMap<(&'static str, String), CUfunction>>,
}

impl Gpu {
    pub fn open(ordinal: i32) -> Result<Self, String> {
        check(unsafe { cuInit(0) }, "cuInit")?;
        let mut dev: CUdevice = 0;
        check(unsafe { cuDeviceGet(&mut dev, ordinal) }, "cuDeviceGet")?;
        let mut ctx: CUcontext = std::ptr::null_mut();
        check(unsafe { cuCtxCreate_v2(&mut ctx, 0, dev) }, "cuCtxCreate")?;
        let mut modules = HashMap::new();
        for (name, img) in KERNEL_IMAGES {
            let mut image = img.to_vec();
            image.push(0); // cuModuleLoadData needs a NUL-terminated image
            let mut m: CUmodule = std::ptr::null_mut();
            check(unsafe { cuModuleLoadData(&mut m, image.as_ptr() as *const c_void) }, &format!("load module {name}"))?;
            modules.insert(*name, m);
        }
        Ok(Self { ctx, dev, modules, funcs: RefCell::new(HashMap::new()) })
    }

    pub fn stream(&self) -> Result<Stream, String> {
        let mut s: CUstream = std::ptr::null_mut();
        check(unsafe { cuStreamCreate(&mut s, 1) }, "cuStreamCreate") // non-blocking
            .map(|_| Stream(s))
    }

    pub fn pinned(&self, bytes: usize) -> Result<PinnedBuf, String> {
        let mut p: *mut c_void = std::ptr::null_mut();
        check(unsafe { cuMemHostAlloc(&mut p, bytes.max(1), 0) }, "cuMemHostAlloc")?;
        Ok(PinnedBuf { ptr: p, bytes })
    }

    /// Host memory that is also addressable from kernels (CU_MEMHOSTALLOC_DEVICEMAP).
    pub fn mapped(&self, bytes: usize) -> Result<MappedBuf, String> {
        let mut p: *mut c_void = std::ptr::null_mut();
        check(unsafe { cuMemHostAlloc(&mut p, bytes.max(1), 0x02) }, "cuMemHostAlloc(DEVICEMAP)")?;
        let mut d: CUdeviceptr = 0;
        check(unsafe { cuMemHostGetDevicePointer_v2(&mut d, p, 0) }, "cuMemHostGetDevicePointer")?;
        Ok(MappedBuf { host: p, dev: d, bytes })
    }

    pub fn alloc(&self, bytes: usize) -> Result<DeviceBuf, String> {
        let mut p: CUdeviceptr = 0;
        check(unsafe { cuMemAlloc_v2(&mut p, bytes.max(1)) }, "cuMemAlloc")?;
        Ok(DeviceBuf { ptr: p, bytes })
    }

    pub fn free(&self, b: DeviceBuf) -> Result<(), String> {
        check(unsafe { cuMemFree_v2(b.ptr) }, "cuMemFree")
    }

    /// Host to device, asynchronous with respect to the host (the host buffer must be pinned to overlap).
    pub fn h2d_async(&self, dst: CUdeviceptr, src: *const u8, bytes: usize, s: &Stream) -> Result<(), String> {
        stats::add_h2d(bytes);
        check(unsafe { cuMemcpyHtoDAsync_v2(dst, src as *const c_void, bytes, s.0) }, "cuMemcpyHtoDAsync")
    }

    pub fn d2h_async(&self, dst: *mut u8, src: CUdeviceptr, bytes: usize, s: &Stream) -> Result<(), String> {
        stats::add_d2h(bytes);
        check(unsafe { cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, bytes, s.0) }, "cuMemcpyDtoHAsync")
    }

    pub fn d2d_async(&self, dst: CUdeviceptr, src: CUdeviceptr, bytes: usize, s: &Stream) -> Result<(), String> {
        check(unsafe { cuMemcpyDtoDAsync_v2(dst, src, bytes, s.0) }, "cuMemcpyDtoDAsync")
    }

    pub fn memset_async(&self, dst: CUdeviceptr, v: u8, bytes: usize, s: &Stream) -> Result<(), String> {
        check(unsafe { cuMemsetD8Async(dst, v, bytes, s.0) }, "cuMemsetD8Async")
    }

    /// (free, total) device memory in bytes. A failed query is an error, never a zero reading: a zero free value
    /// would make admission control refuse work forever.
    pub fn try_mem_info(&self) -> Result<(usize, usize), String> {
        let (mut f, mut t) = (0usize, 0usize);
        check(unsafe { cuMemGetInfo_v2(&mut f, &mut t) }, "cuMemGetInfo")?;
        Ok((f, t))
    }

    /// Same as `try_mem_info`; panics if the driver query fails.
    pub fn mem_info(&self) -> (usize, usize) {
        self.try_mem_info().expect("cuMemGetInfo failed")
    }

    /// Launches `module::func` on stream `s`. `shared` is dynamic shared memory in bytes.
    pub fn launch(&self, module: &'static str, func: &str, grid: [u32; 3], block: [u32; 3], shared: u32,
                  s: &Stream, args: &[Arg]) -> Result<(), String> {
        let f = self.function(module, func)?;
        stats::add_launch();
        let mut raw: Vec<[u8; 8]> = Vec::with_capacity(args.len());
        for a in args {
            let mut slot = [0u8; 8];
            match *a {
                Arg::Ptr(p) => slot.copy_from_slice(&p.to_ne_bytes()),
                Arg::U64(v) => slot.copy_from_slice(&v.to_ne_bytes()),
                Arg::I64(v) => slot.copy_from_slice(&v.to_ne_bytes()),
                Arg::I32(v) => slot[..4].copy_from_slice(&v.to_ne_bytes()),
                Arg::U32(v) => slot[..4].copy_from_slice(&v.to_ne_bytes()),
                Arg::F32(v) => slot[..4].copy_from_slice(&v.to_ne_bytes()),
            }
            raw.push(slot);
        }
        let mut ptrs: Vec<*mut c_void> = raw.iter_mut().map(|s| s.as_mut_ptr() as *mut c_void).collect();
        check(
            unsafe {
                cuLaunchKernel(f, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared, s.0,
                               ptrs.as_mut_ptr(), std::ptr::null_mut())
            },
            &format!("launch {module}::{func}"),
        )
    }

    fn function(&self, module: &'static str, func: &str) -> Result<CUfunction, String> {
        let key = (module, func.to_string());
        if let Some(f) = self.funcs.borrow().get(&key) {
            return Ok(*f);
        }
        let m = *self.modules.get(module).ok_or_else(|| format!("no module {module}"))?;
        let c = CString::new(func).unwrap();
        let mut f: CUfunction = std::ptr::null_mut();
        check(unsafe { cuModuleGetFunction(&mut f, m, c.as_ptr()) }, func)?;
        self.funcs.borrow_mut().insert(key, f);
        Ok(f)
    }
}
