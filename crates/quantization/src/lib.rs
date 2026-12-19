//! CPU dequantization of the GGUF formats used by Qwen4-35B-A3B (block layouts follow the GGUF/ggml definitions).
//! Each function converts a whole byte slice of blocks into f32 values. Nothing here depends on ggml or llama.cpp.

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            // subnormal: normalize
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn rd_f16(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

pub fn dequant_f32(bytes: &[u8], out: &mut [f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
    }
}

pub fn dequant_f16(bytes: &[u8], out: &mut [f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = f16_to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]));
    }
}

pub fn dequant_bf16(bytes: &[u8], out: &mut [f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        let u = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        *o = f32::from_bits((u as u32) << 16);
    }
}

/// Q8_0: 32 values per block; f16 scale d, then 32 int8 quants. 34 bytes per block.
pub fn dequant_q8_0(bytes: &[u8], out: &mut [f32]) {
    for (b, chunk) in out.chunks_mut(32).enumerate() {
        let base = b * 34;
        let d = rd_f16(bytes, base);
        for (j, o) in chunk.iter_mut().enumerate() {
            *o = d * (bytes[base + 2 + j] as i8) as f32;
        }
    }
}

/// get_scale_min_k4 from ggml: 6-bit scale and min for sub-block j (0..8) from the 12 packed bytes.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, m)
    }
}

/// Q4_K: 256 values per super-block. f16 d, f16 dmin, 12 scale bytes, 128 quant bytes. 144 bytes per block.
pub fn dequant_q4_k(bytes: &[u8], out: &mut [f32]) {
    for (b, y) in out.chunks_mut(256).enumerate() {
        let base = b * 144;
        let d = rd_f16(bytes, base);
        let dmin = rd_f16(bytes, base + 2);
        let scales = &bytes[base + 4..base + 16];
        let qs = &bytes[base + 16..base + 144];
        let mut is = 0;
        let mut yi = 0;
        for j in (0..256).step_by(64) {
            let (sc1, m1) = scale_min_k4(is, scales);
            let (sc2, m2) = scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let mn1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let mn2 = dmin * m2 as f32;
            let q = &qs[j / 2..j / 2 + 32];
            for l in 0..32 {
                y[yi + l] = d1 * (q[l] & 0xf) as f32 - mn1;
            }
            for l in 0..32 {
                y[yi + 32 + l] = d2 * (q[l] >> 4) as f32 - mn2;
            }
            yi += 64;
            is += 2;
        }
    }
}

/// Q5_K: 256 values per super-block. f16 d, f16 dmin, 12 scale bytes, 32 high-bit bytes, 128 low nibble bytes. 176 bytes.
pub fn dequant_q5_k(bytes: &[u8], out: &mut [f32]) {
    for (b, y) in out.chunks_mut(256).enumerate() {
        let base = b * 176;
        let d = rd_f16(bytes, base);
        let dmin = rd_f16(bytes, base + 2);
        let scales = &bytes[base + 4..base + 16];
        let qh = &bytes[base + 16..base + 48];
        let qs = &bytes[base + 48..base + 176];
        let mut is = 0;
        let (mut u1, mut u2) = (1u8, 2u8);
        let mut yi = 0;
        for j in (0..256).step_by(64) {
            let (sc1, m1) = scale_min_k4(is, scales);
            let (sc2, m2) = scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let mn1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let mn2 = dmin * m2 as f32;
            let ql = &qs[j / 2..j / 2 + 32];
            for l in 0..32 {
                let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
                y[yi + l] = d1 * ((ql[l] & 0xf) + hi) as f32 - mn1;
            }
            for l in 0..32 {
                let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
                y[yi + 32 + l] = d2 * ((ql[l] >> 4) + hi) as f32 - mn2;
            }
            yi += 64;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

/// Q6_K: 256 values per super-block. 128 low-nibble bytes, 64 high-bit bytes, 16 int8 scales, f16 d. 210 bytes.
pub fn dequant_q6_k(bytes: &[u8], out: &mut [f32]) {
    for (b, y) in out.chunks_mut(256).enumerate() {
        let base = b * 210;
        let ql_all = &bytes[base..base + 128];
        let qh_all = &bytes[base + 128..base + 192];
        let sc_all = &bytes[base + 192..base + 208];
        let d = rd_f16(bytes, base + 208);
        for half in 0..2 {
            let ql = &ql_all[half * 64..half * 64 + 64];
            let qh = &qh_all[half * 32..half * 32 + 32];
            let sc = &sc_all[half * 8..half * 8 + 8];
            let yo = half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0xf) | (((qh[l] >> 0) & 3) << 4)) as i32) - 32;
                let q2 = (((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                y[yo + l] = d * (sc[is] as i8) as f32 * q1 as f32;
                y[yo + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                y[yo + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                y[yo + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// IQ4_NL: 32 values per block; f16 d, 16 bytes of 4-bit indices into a fixed codebook. 18 bytes.
pub fn dequant_iq4_nl(bytes: &[u8], out: &mut [f32]) {
    for (b, y) in out.chunks_mut(32).enumerate() {
        let base = b * 18;
        let d = rd_f16(bytes, base);
        let qs = &bytes[base + 2..base + 18];
        for j in 0..16 {
            y[j] = d * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
            y[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
        }
    }
}

/// Number of bytes that n values occupy in a given GGUF type (None for unsupported types).
pub fn type_bytes(ty: engrammer_gguf::GgmlType, n: usize) -> Option<usize> {
    let (be, bb) = ty.block_layout()?;
    Some(n.div_ceil(be as usize) * bb as usize)
}

/// Dequantize `n` values of the given type from `bytes`.
pub fn dequantize(ty: engrammer_gguf::GgmlType, bytes: &[u8], n: usize) -> Option<Vec<f32>> {
    use engrammer_gguf::GgmlType::*;
    let mut out = vec![0f32; n];
    match ty {
        F32 => dequant_f32(bytes, &mut out),
        F16 => dequant_f16(bytes, &mut out),
        BF16 => dequant_bf16(bytes, &mut out),
        Q8_0 => dequant_q8_0(bytes, &mut out),
        Q4K => dequant_q4_k(bytes, &mut out),
        Q5K => dequant_q5_k(bytes, &mut out),
        Q6K => dequant_q6_k(bytes, &mut out),
        IQ4NL => dequant_iq4_nl(bytes, &mut out),
        _ => return None,
    }
    Some(out)
}
