use engrammer_gguf::{GgmlType, GgufFile, Value};
use std::env;
use std::io::Write;

fn usage() -> ! {
    eprintln!("usage:\n  engrammer-cli <model.gguf>... [--tensors] [--meta]\n  engrammer-cli dump <model.gguf>... --tensor NAME --values N --raw OUT --f32 OUT");
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    if args[0] == "dump" {
        return dump(&args[1..]);
    }
    let show_tensors = args.iter().any(|a| a == "--tensors");
    let show_meta = args.iter().any(|a| a == "--meta");
    let paths: Vec<&String> = args.iter().filter(|a| a.ends_with(".gguf")).collect();
    let g = GgufFile::open(&paths).expect("open GGUF");
    println!("gguf version {} parts {} tensors {} metadata keys {}", g.version, g.paths.len(), g.tensors.len(), g.metadata.len());
    if show_meta {
        for (k, v) in &g.metadata {
            match v {
                Value::Array(a) => println!("{k} = array[{}]", a.len()),
                other => println!("{k} = {other:?}"),
            }
        }
    }
    if args.iter().any(|a| a == "--verify") {
        // every tensor must lie inside its file, and the types must have a known block layout
        let sizes: Vec<u64> = g.paths.iter().map(|p| std::fs::metadata(p).unwrap().len()).collect();
        let mut bad = 0usize;
        let mut total = 0u64;
        for t in g.tensors.values() {
            total += t.n_bytes;
            if t.file_offset + t.n_bytes > sizes[t.file] {
                bad += 1;
                eprintln!("OUT OF RANGE: {} file {} offset {} bytes {}", t.name, t.file, t.file_offset, t.n_bytes);
            }
        }
        println!("verify: {} tensors, {:.2} GB of tensor data, {} out of range", g.tensors.len(), total as f64 / 1e9, bad);
        if bad > 0 { std::process::exit(1); }
    }
    if show_tensors {
        for t in g.tensors.values() {
            println!("{:<48} {:?} dims {:?} bytes {}", t.name, t.ty, t.dims, t.n_bytes);
        }
    }
}

/// Write the raw bytes and the Rust dequantization of the first N values of a tensor (for reference comparison).
fn dump(args: &[String]) {
    let mut paths = Vec::new();
    let (mut name, mut n, mut raw_out, mut f32_out) = (None::<String>, None::<usize>, None::<String>, None::<String>);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tensor" => { name = Some(args[i + 1].clone()); i += 1; }
            "--values" => { n = Some(args[i + 1].parse().unwrap()); i += 1; }
            "--raw" => { raw_out = Some(args[i + 1].clone()); i += 1; }
            "--f32" => { f32_out = Some(args[i + 1].clone()); i += 1; }
            p => paths.push(p.to_string()),
        }
        i += 1;
    }
    let name = name.unwrap_or_else(|| usage());
    let n = n.unwrap_or_else(|| usage());
    let mut g = GgufFile::open(&paths).expect("open");
    let info = g.tensors.get(&name).cloned().expect("tensor");
    let bytes_needed = engrammer_quantization::type_bytes(info.ty, n).expect("type");
    let mut raw = g.read_tensor_bytes(&name).expect("read");
    raw.truncate(bytes_needed);
    if let Some(p) = raw_out {
        std::fs::File::create(p).unwrap().write_all(&raw).unwrap();
    }
    let vals = engrammer_quantization::dequantize(info.ty, &raw, n).expect("dequantize");
    if let Some(p) = f32_out {
        let mut f = std::fs::File::create(p).unwrap();
        for v in &vals {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    println!("{name} {:?} type {:?} values {n} bytes {bytes_needed}", info.dims, info.ty);
    let _ = GgmlType::F32;
}
