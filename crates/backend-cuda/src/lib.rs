//! CUDA backend through the driver API (libcuda). Kernels are loaded as sm_86 cubin images; nvcc is needed only to build them.
//! Weights stay in their quantized GGUF block format on the device.
#![allow(non_camel_case_types, dead_code)]
use std::ffi::{c_void, CString};
pub mod runtime;
use std::os::raw::{c_char, c_int, c_uint};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUdeviceptr = u64;
pub type CUstream = *mut c_void;

#[link(name = "cuda")]
extern "C" {
    fn cuInit(flags: c_uint) -> CUresult;
    fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult;
    fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
    fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CUdevice) -> CUresult;
    fn cuCtxCreate_v2(ctx: *mut CUcontext, flags: c_uint, dev: CUdevice) -> CUresult;
    fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
    fn cuModuleGetFunction(f: *mut CUfunction, module: CUmodule, name: *const c_char) -> CUresult;
    fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytes: usize) -> CUresult;
    fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
    fn cuMemcpyHtoD_v2(dst: CUdeviceptr, src: *const c_void, bytes: usize) -> CUresult;
    fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CUdeviceptr, bytes: usize) -> CUresult;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;
    fn cuLaunchKernel(f: CUfunction, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint,
                      shared: c_uint, stream: CUstream, params: *mut *mut c_void, extra: *mut *mut c_void) -> CUresult;
    fn cuCtxSynchronize() -> CUresult;
    fn cuGetErrorString(err: CUresult, s: *mut *const c_char) -> CUresult;
}

pub fn check(r: CUresult, what: &str) -> Result<(), String> {
    if r == 0 {
        return Ok(());
    }
    let mut s: *const c_char = std::ptr::null();
    unsafe { cuGetErrorString(r, &mut s) };
    let msg = if s.is_null() { format!("code {r}") } else { unsafe { std::ffi::CStr::from_ptr(s) }.to_string_lossy().into_owned() };
    Err(format!("{what}: {msg}"))
}

/// Owns one context on one device and the loaded kernel module.
pub struct Cuda {
    pub ctx: CUcontext,
    pub dev: CUdevice,
    module: CUmodule,
}

pub struct DeviceBuf {
    pub ptr: CUdeviceptr,
    pub bytes: usize,
}

const GEMV_IMAGE: &[u8] = include_bytes!("../../../kernels/cuda/gemv_quant.cubin");

impl Cuda {
    pub fn new(ordinal: i32) -> Result<Self, String> {
        check(unsafe { cuInit(0) }, "cuInit")?;
        let mut dev: CUdevice = 0;
        check(unsafe { cuDeviceGet(&mut dev, ordinal) }, "cuDeviceGet")?;
        let mut ctx: CUcontext = std::ptr::null_mut();
        check(unsafe { cuCtxCreate_v2(&mut ctx, 0, dev) }, "cuCtxCreate")?;
        // PTX must be NUL terminated for cuModuleLoadData
        let mut image = GEMV_IMAGE.to_vec();
        image.push(0);
        let mut module: CUmodule = std::ptr::null_mut();
        check(unsafe { cuModuleLoadData(&mut module, image.as_ptr() as *const c_void) }, "cuModuleLoadData")?;
        Ok(Self { ctx, dev, module })
    }

    pub fn name(&self) -> String {
        let mut buf = [0 as c_char; 256];
        unsafe { cuDeviceGetName(buf.as_mut_ptr(), 256, self.dev) };
        unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
    }

    /// (free, total) device memory in bytes
    pub fn mem_info(&self) -> (usize, usize) {
        let (mut f, mut t) = (0usize, 0usize);
        unsafe { cuMemGetInfo_v2(&mut f, &mut t) };
        (f, t)
    }

    pub fn total_mem(&self) -> usize {
        let mut t = 0usize;
        unsafe { cuDeviceTotalMem_v2(&mut t, self.dev) };
        t
    }

    pub fn alloc(&self, bytes: usize) -> Result<DeviceBuf, String> {
        let mut p: CUdeviceptr = 0;
        check(unsafe { cuMemAlloc_v2(&mut p, bytes.max(1)) }, "cuMemAlloc")?;
        Ok(DeviceBuf { ptr: p, bytes })
    }

    pub fn upload(&self, dst: &DeviceBuf, src: &[u8]) -> Result<(), String> {
        assert!(src.len() <= dst.bytes);
        check(unsafe { cuMemcpyHtoD_v2(dst.ptr, src.as_ptr() as *const c_void, src.len()) }, "cuMemcpyHtoD")
    }

    pub fn download(&self, src: &DeviceBuf, dst: &mut [u8]) -> Result<(), String> {
        check(unsafe { cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, src.ptr, dst.len()) }, "cuMemcpyDtoH")
    }

    pub fn free(&self, b: DeviceBuf) -> Result<(), String> {
        check(unsafe { cuMemFree_v2(b.ptr) }, "cuMemFree")
    }

    pub fn sync(&self) -> Result<(), String> {
        check(unsafe { cuCtxSynchronize() }, "cuCtxSynchronize")
    }

    fn func(&self, name: &str) -> Result<CUfunction, String> {
        let c = CString::new(name).unwrap();
        let mut f: CUfunction = std::ptr::null_mut();
        check(unsafe { cuModuleGetFunction(&mut f, self.module, c.as_ptr()) }, name)?;
        Ok(f)
    }

    /// y[r] = dot(dequant(W[r]), x) for r in 0..rows; `kind` selects the kernel: "q8_0", "q4_k", "q5_k", "q6_k".
    pub fn gemv(&self, kind: &str, w: &DeviceBuf, x: &DeviceBuf, y: &DeviceBuf, rows: usize, k: usize) -> Result<(), String> {
        let name = format!("gemv_{kind}");
        let f = self.func(&name)?;
        let warps_per_block = 8usize;
        let grid = rows.div_ceil(warps_per_block) as c_uint;
        let mut wp = w.ptr;
        let mut xp = x.ptr;
        let mut yp = y.ptr;
        let mut rows_i = rows as c_int;
        let mut k_i = k as c_int;
        let mut params: [*mut c_void; 5] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        check(
            unsafe { cuLaunchKernel(f, grid, 1, 1, (warps_per_block * 32) as c_uint, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut()) },
            "cuLaunchKernel",
        )
    }
}
