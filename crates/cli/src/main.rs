use engrammer_gguf::{GgufFile, Value};
use std::env;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: engrammer-cli <model.gguf> [more parts...] [--tensors] [--meta]");
        std::process::exit(2);
    }
    let show_tensors = args.iter().any(|a| a == "--tensors");
    let show_meta = args.iter().any(|a| a == "--meta");
    let paths: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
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
    if show_tensors {
        for t in g.tensors.values() {
            println!("{:<48} {:?} dims {:?} bytes {}", t.name, t.ty, t.dims, t.n_bytes);
        }
    }
}
