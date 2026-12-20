//! Access to GGUF tensors for the CPU reference. Only the rows that are needed are dequantized.
use engrammer_gguf::{GgmlType, GgufFile};
use engrammer_quantization::{dequantize, type_bytes};
use std::collections::HashMap;

pub struct Weights {
    pub g: GgufFile,
    cache: HashMap<String, Vec<f32>>,
}

impl Weights {
    pub fn new(g: GgufFile) -> Self {
        Self { g, cache: HashMap::new() }
    }

    /// Whole tensor as f32 (use only for small tensors such as norms, biases and router weights).
    pub fn f32_tensor(&mut self, name: &str) -> Result<&[f32], String> {
        if !self.cache.contains_key(name) {
            let info = self.g.tensors.get(name).cloned().ok_or(format!("no tensor {name}"))?;
            let n = info.n_elements() as usize;
            let bytes = self.g.read_tensor_bytes(name).map_err(|e| e.to_string())?;
            let v = dequantize(info.ty, &bytes, n).ok_or(format!("unsupported type {:?}", info.ty))?;
            self.cache.insert(name.to_string(), v);
        }
        Ok(&self.cache[name])
    }

    /// Dequantized row `r` of a 2-D tensor whose dims are [K, rows] in GGUF order (row r is K contiguous values).
    pub fn row(&mut self, name: &str, r: usize) -> Result<Vec<f32>, String> {
        let info = self.g.tensors.get(name).cloned().ok_or(format!("no tensor {name}"))?;
        let k = info.dims[0] as usize;
        let rb = type_bytes(info.ty, k).ok_or("type")?;
        // read only this row (the token embedding is 0.29 GB: reading it per call dominated decode time)
        let bytes = self.g.read_tensor_range(name, (r * rb) as u64, rb).map_err(|e| e.to_string())?;
        dequantize(info.ty, &bytes, k).ok_or_else(|| format!("unsupported type {:?}", info.ty))
    }

    /// y = W x for a 2-D quantized tensor [K, rows]. Reference implementation: dequantize row by row.
    pub fn matvec(&mut self, name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        let info = self.g.tensors.get(name).cloned().ok_or(format!("no tensor {name}"))?;
        let k = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        assert_eq!(x.len(), k, "matvec {name}: input length");
        let rb = type_bytes(info.ty, k).ok_or("type")?;
        let bytes = self.g.read_tensor_bytes(name).map_err(|e| e.to_string())?;
        let mut y = vec![0f32; rows];
        for r in 0..rows {
            let w = dequantize(info.ty, &bytes[r * rb..(r + 1) * rb], k).ok_or("type")?;
            y[r] = w.iter().zip(x).map(|(a, b)| a * b).sum();
        }
        Ok(y)
    }
}

pub fn is_quantized(ty: GgmlType) -> bool {
    !matches!(ty, GgmlType::F32)
}
