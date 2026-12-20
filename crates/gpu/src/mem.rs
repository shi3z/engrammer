//! Device residency of weights. Quantized tensors are uploaded in their GGUF block format (never expanded to f32).
//! Owned by the memory/infra work; other modules use `DeviceTensor` and `upload_tensor`.
use engrammer_backend_cuda::runtime::Gpu;
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::{GgmlType, GgufFile};

use crate::gemv::WKind;

/// A tensor on the device: `buf` holds `dims` in GGUF order (dims[0] fastest). `kind` is the GEMV kind for 2-D weights.
pub struct DeviceTensor {
    pub buf: DeviceBuf,
    pub ty: GgmlType,
    pub dims: Vec<u64>,
}

impl DeviceTensor {
    pub fn ptr(&self) -> CUdeviceptr {
        self.buf.ptr
    }
    pub fn bytes(&self) -> usize {
        self.buf.bytes
    }
    /// GEMV kind for a 2-D weight [k, rows] in GGUF order, or None when the type has no GEMV kernel.
    pub fn wkind(&self) -> Option<WKind> {
        match self.ty {
            GgmlType::Q8_0 => Some(WKind::Q8_0),
            GgmlType::Q4K => Some(WKind::Q4K),
            GgmlType::Q5K => Some(WKind::Q5K),
            GgmlType::Q6K => Some(WKind::Q6K),
            GgmlType::F32 => Some(WKind::F32),
            GgmlType::BF16 => Some(WKind::BF16),
            _ => None,
        }
    }
}

/// Reads the raw GGUF bytes of `name` and uploads them synchronously (load time only).
pub fn upload_tensor(gpu: &Gpu, g: &mut GgufFile, name: &str) -> Result<DeviceTensor, String> {
    let info = g.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?.clone();
    let bytes = g.read_tensor_bytes(name).map_err(|e| format!("{name}: {e}"))?;
    let buf = gpu.alloc(bytes.len())?;
    let host = gpu.pinned(bytes.len())?;
    let mut host = host;
    host.as_mut_slice().copy_from_slice(&bytes);
    let s = gpu.stream()?;
    gpu.h2d_async(buf.ptr, host.as_slice().as_ptr(), bytes.len(), &s)?;
    s.sync()?;
    Ok(DeviceTensor { buf, ty: info.ty, dims: info.dims })
}

/// Like `upload_tensor`, but the bytes stay in mapped host memory (zero-copy). The returned tensor's pointer is a device
/// address; the `MappedBuf` owns the memory and must outlive every use of the tensor.
pub fn upload_tensor_mapped(gpu: &Gpu, g: &mut GgufFile, name: &str) -> Result<(DeviceTensor, engrammer_backend_cuda::runtime::MappedBuf), String> {
    let info = g.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?.clone();
    let bytes = g.read_tensor_bytes(name).map_err(|e| format!("{name}: {e}"))?;
    let mut m = gpu.mapped(bytes.len())?;
    m.as_mut_slice().copy_from_slice(&bytes);
    let buf = DeviceBuf { ptr: m.dev, bytes: bytes.len() };
    Ok((DeviceTensor { buf, ty: info.ty, dims: info.dims }, m))
}
