//! Dependency-free GGUF reader. It reads the header, metadata and tensor directory and gives access to tensor bytes.
//! It does not depend on ggml or llama.cpp. Split files (`-0000k-of-0000n.gguf`) are opened together.
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32), F32(f32),
    Bool(bool), Str(String), U64(u64), I64(i64), F64(f64),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64), Value::U16(v) => Some(v as u64), Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v), Value::I32(v) if v >= 0 => Some(v as u64), Value::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self { Value::F32(v) => Some(v as f64), Value::F64(v) => Some(v), _ => self.as_u64().map(|v| v as f64) }
    }
    pub fn as_str(&self) -> Option<&str> { if let Value::Str(s) = self { Some(s) } else { None } }
    pub fn as_array(&self) -> Option<&[Value]> { if let Value::Array(a) = self { Some(a) } else { None } }
}

/// ggml tensor types that appear in GGUF files (the numbers are the GGUF/ggml type ids).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType { F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2K, Q3K, Q4K, Q5K, Q6K, Q8K, IQ4NL, I8, I16, I32, I64, F64, BF16, Other(u32) }

impl GgmlType {
    pub fn from_id(id: u32) -> Self {
        match id {
            0 => Self::F32, 1 => Self::F16, 2 => Self::Q4_0, 3 => Self::Q4_1, 6 => Self::Q5_0, 7 => Self::Q5_1,
            8 => Self::Q8_0, 9 => Self::Q8_1, 10 => Self::Q2K, 11 => Self::Q3K, 12 => Self::Q4K, 13 => Self::Q5K,
            14 => Self::Q6K, 15 => Self::Q8K, 20 => Self::IQ4NL, 24 => Self::I8, 25 => Self::I16, 26 => Self::I32,
            27 => Self::I64, 28 => Self::F64, 30 => Self::BF16, other => Self::Other(other),
        }
    }
    /// (elements per block, bytes per block)
    pub fn block_layout(self) -> Option<(u64, u64)> {
        Some(match self {
            Self::F32 | Self::I32 => (1, 4), Self::F16 | Self::BF16 | Self::I16 => (1, 2), Self::I8 => (1, 1),
            Self::I64 | Self::F64 => (1, 8),
            Self::Q4_0 => (32, 18), Self::Q4_1 => (32, 20), Self::Q5_0 => (32, 22), Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34), Self::Q8_1 => (32, 36), Self::IQ4NL => (32, 18),
            Self::Q2K => (256, 84), Self::Q3K => (256, 110), Self::Q4K => (256, 144), Self::Q5K => (256, 176),
            Self::Q6K => (256, 210), Self::Q8K => (256, 292),
            Self::Other(_) => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// dimensions in GGUF order: dims[0] is the fastest-varying (ggml `ne[0]`)
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// byte offset of the tensor inside the data section of its file
    pub offset: u64,
    pub file: usize,
    /// absolute byte offset in its file
    pub file_offset: u64,
    pub n_bytes: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 { self.dims.iter().product() }
}

pub struct GgufFile {
    pub paths: Vec<PathBuf>,
    pub version: u32,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, TensorInfo>,
    files: Vec<File>,
}

fn rd<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> { let mut b = [0u8; N]; r.read_exact(&mut b)?; Ok(b) }
fn rd_u32(r: &mut impl Read) -> io::Result<u32> { Ok(u32::from_le_bytes(rd::<4>(r)?)) }
fn rd_u64(r: &mut impl Read) -> io::Result<u64> { Ok(u64::from_le_bytes(rd::<8>(r)?)) }
fn rd_str(r: &mut impl Read) -> io::Result<String> {
    let n = rd_u64(r)? as usize;
    if n > 1 << 28 { return Err(io::Error::new(io::ErrorKind::InvalidData, "string too long")); }
    let mut b = vec![0u8; n]; r.read_exact(&mut b)?;
    String::from_utf8(b).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn rd_value(r: &mut impl Read, ty: u32) -> io::Result<Value> {
    Ok(match ty {
        0 => Value::U8(rd::<1>(r)?[0]), 1 => Value::I8(rd::<1>(r)?[0] as i8),
        2 => Value::U16(u16::from_le_bytes(rd::<2>(r)?)), 3 => Value::I16(i16::from_le_bytes(rd::<2>(r)?)),
        4 => Value::U32(rd_u32(r)?), 5 => Value::I32(rd_u32(r)? as i32),
        6 => Value::F32(f32::from_le_bytes(rd::<4>(r)?)), 7 => Value::Bool(rd::<1>(r)?[0] != 0),
        8 => Value::Str(rd_str(r)?),
        9 => {
            let et = rd_u32(r)?; let n = rd_u64(r)?;
            if n > 1 << 26 { return Err(io::Error::new(io::ErrorKind::InvalidData, "array too long")); }
            let mut v = Vec::with_capacity(n as usize);
            for _ in 0..n { v.push(rd_value(r, et)?); }
            Value::Array(v)
        }
        10 => Value::U64(rd_u64(r)?), 11 => Value::I64(rd_u64(r)? as i64),
        12 => Value::F64(f64::from_le_bytes(rd::<8>(r)?)),
        other => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("bad metadata type {other}"))),
    })
}

impl GgufFile {
    /// Open one or more GGUF files. A split model is given as all of its parts (any order); they are sorted by name.
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> io::Result<Self> {
        let mut paths: Vec<PathBuf> = paths.iter().map(|p| p.as_ref().to_path_buf()).collect();
        paths.sort();
        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut files = Vec::new();
        let mut version = 0;
        for (fi, p) in paths.iter().enumerate() {
            let mut f = File::open(p)?;
            let mut r = io::BufReader::new(&mut f);
            let magic = rd::<4>(&mut r)?;
            if &magic != b"GGUF" { return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: not a GGUF file", p.display()))); }
            let v = rd_u32(&mut r)?;
            if !(2..=3).contains(&v) { return Err(io::Error::new(io::ErrorKind::InvalidData, format!("unsupported GGUF version {v}"))); }
            version = v;
            let n_tensors = rd_u64(&mut r)?;
            let n_kv = rd_u64(&mut r)?;
            for _ in 0..n_kv {
                let key = rd_str(&mut r)?;
                let ty = rd_u32(&mut r)?;
                let val = rd_value(&mut r, ty)?;
                metadata.insert(key, val);
            }
            let mut infos = Vec::with_capacity(n_tensors as usize);
            for _ in 0..n_tensors {
                let name = rd_str(&mut r)?;
                let nd = rd_u32(&mut r)?;
                let mut dims = Vec::with_capacity(nd as usize);
                for _ in 0..nd { dims.push(rd_u64(&mut r)?); }
                let ty = GgmlType::from_id(rd_u32(&mut r)?);
                let offset = rd_u64(&mut r)?;
                infos.push((name, dims, ty, offset));
            }
            // the reader buffers ahead, so the header end must be taken from the reader, not from the file
            let header_end = r.stream_position()?;
            drop(r);
            let alignment = metadata.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32);
            let data_start = header_end.div_ceil(alignment) * alignment;
            for (name, dims, ty, offset) in infos {
                let n_el: u64 = dims.iter().product();
                let n_bytes = match ty.block_layout() {
                    Some((be, bb)) => n_el.div_ceil(be) * bb,
                    None => return Err(io::Error::new(io::ErrorKind::Unsupported, format!("tensor {name}: unsupported type {ty:?}"))),
                };
                if tensors.contains_key(&name) {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, format!("duplicate tensor {name}")));
                }
                tensors.insert(name.clone(), TensorInfo { name, dims, ty, offset, file: fi, file_offset: data_start + offset, n_bytes });
            }
            files.push(f);
            let _ = n_tensors;
        }
        Ok(Self { paths, version, metadata, tensors, files })
    }

    pub fn meta(&self, key: &str) -> Option<&Value> { self.metadata.get(key) }

    /// Read the raw bytes of a tensor.
    /// Reads `len` bytes starting at byte `offset` inside tensor `name` (for single rows; never the whole tensor).
    pub fn read_tensor_range(&mut self, name: &str, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        let t = self.tensors.get(name).cloned().ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, name.to_string()))?;
        if offset + len as u64 > t.n_bytes {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "range outside tensor"));
        }
        let f = &mut self.files[t.file];
        f.seek(SeekFrom::Start(t.file_offset + offset))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    pub fn read_tensor_bytes(&mut self, name: &str) -> io::Result<Vec<u8>> {
        let t = self.tensors.get(name).cloned().ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, name.to_string()))?;
        let f = &mut self.files[t.file];
        f.seek(SeekFrom::Start(t.file_offset))?;
        let mut buf = vec![0u8; t.n_bytes as usize];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }
}
