//! Rust reference operators versus ggml's CPU graph (test-only reference binary, path in REFOPS). Skipped if unset.
use engrammer_ops::{rms_norm, rope_imrope_text};
use std::process::Command;

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}
fn write_f32(path: &str, v: &[f32]) {
    std::fs::write(path, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}
fn read_f32(path: &str) -> Vec<f32> {
    std::fs::read(path).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn rope_and_rms_norm_match_ggml() {
    let Ok(refops) = std::env::var("REFOPS") else {
        eprintln!("REFOPS not set; skipping");
        return;
    };
    let dir = std::env::temp_dir().join("engrammer_ops_test");
    std::fs::create_dir_all(&dir).unwrap();
    let mut seed = 99u64;
    // RoPE: head 256, rotary 64, several positions
    for pos in [0usize, 1, 7, 100, 4095] {
        let x: Vec<f32> = (0..256).map(|_| lcg(&mut seed)).collect();
        let inp = dir.join("rope_in.f32");
        let out = dir.join("rope_out.f32");
        write_f32(inp.to_str().unwrap(), &x);
        let st = Command::new(&refops)
            .args(["rope", inp.to_str().unwrap(), "256", &pos.to_string(), "64", "10000000", out.to_str().unwrap()])
            .status()
            .unwrap();
        assert!(st.success());
        let reference = read_f32(out.to_str().unwrap());
        let mut mine = x.clone();
        rope_imrope_text(&mut mine, pos, 64, 1e7);
        let maxd = mine.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("rope pos {pos}: max |rust - ggml| = {maxd:.3e}");
        assert!(maxd < 1e-4, "rope pos {pos} differs");
    }
    // RMSNorm with weight, n = 2048, eps 1e-6
    let n = 2048;
    let x: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 3.0).collect();
    let w: Vec<f32> = (0..n).map(|_| 1.0 + 0.5 * lcg(&mut seed)).collect();
    let (ip, wp, op) = (dir.join("rms_in.f32"), dir.join("rms_w.f32"), dir.join("rms_out.f32"));
    write_f32(ip.to_str().unwrap(), &x);
    write_f32(wp.to_str().unwrap(), &w);
    let st = Command::new(&refops)
        .args(["rms", ip.to_str().unwrap(), wp.to_str().unwrap(), &n.to_string(), "0.000001", op.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st.success());
    let reference = read_f32(op.to_str().unwrap());
    let mut mine = vec![0f32; n];
    rms_norm(&x, &w, 1e-6, &mut mine);
    let maxd = mine.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!("rms_norm n {n}: max |rust - ggml| = {maxd:.3e}");
    assert!(maxd < 1e-5);
}
