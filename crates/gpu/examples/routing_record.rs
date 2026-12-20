//! Records MoE expert routing for the expert-placement study.
//!
//! Usage: routing_record <prompts.tsv> <out_dir> [--count] [--max-new N]
//!   prompts.tsv: one prompt per line, columns id, domain, split, index, text (text uses \n and \t escapes).
//!   --count: only tokenize and print token counts (no GPU, no model load).
//! For each prompt: chunked prefill (routing recorded), then greedy decoding of up to N new tokens
//! (every generated token is also fed back, so every token in the output has a routing entry).
//! Writes out_dir/trace_<domain>_<split>_<index>.json with
//!   {"id", "domain", "split", "index", "prompt_tokens", "generated_tokens", "tokens": [...], "routing": [layer][token][8]}.
use engrammer_gpu::forward::{GpuModel, Limits};
use engrammer_tokenizer::{sampling, Tokenizer};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

const CHUNK: usize = 256; // prefill chunk (the model accepts at most 512 tokens per forward call)
const TOP_K: usize = 8;

struct Prompt {
    id: String,
    domain: String,
    split: String,
    index: usize,
    text: String,
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c == '\\' {
            match it.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(o) => out.push(o),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn write_routing(w: &mut impl Write, routing: &[Vec<i32>]) -> std::io::Result<()> {
    w.write_all(b"[")?;
    for (l, layer) in routing.iter().enumerate() {
        if l > 0 {
            w.write_all(b",")?;
        }
        w.write_all(b"[")?;
        for (t, tok) in layer.chunks_exact(TOP_K).enumerate() {
            if t > 0 {
                w.write_all(b",")?;
            }
            w.write_all(b"[")?;
            for (k, e) in tok.iter().enumerate() {
                if k > 0 {
                    w.write_all(b",")?;
                }
                write!(w, "{e}")?;
            }
            w.write_all(b"]")?;
        }
        w.write_all(b"]")?;
    }
    w.write_all(b"]")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let prompts_path = PathBuf::from(args.get(1).expect("usage: routing_record <prompts.tsv> <out_dir> [--count] [--max-new N]"));
    let out_dir = PathBuf::from(args.get(2).expect("usage: routing_record <prompts.tsv> <out_dir> [--count] [--max-new N]"));
    let count_only = args.iter().any(|a| a == "--count");
    let max_new: usize = args
        .iter()
        .position(|a| a == "--max-new")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);

    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let tok = Tokenizer::open(&shards).expect("tokenizer");

    let raw = std::fs::read_to_string(&prompts_path).expect("read prompts");
    let mut prompts = Vec::new();
    for line in raw.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.splitn(5, '\t').collect();
        assert!(f.len() == 5, "bad prompt line: {line}");
        prompts.push(Prompt {
            id: f[0].to_string(),
            domain: f[1].to_string(),
            split: f[2].to_string(),
            index: f[3].parse().expect("index"),
            text: unescape(f[4]),
        });
    }

    // --skip N / --take M select a slice of the prompt list (sequence state is not reclaimed across many prompts
    // in one process, so long runs are split into several processes).
    let arg_usize = |name: &str| -> Option<usize> {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok())
    };
    let skip = arg_usize("--skip").unwrap_or(0);
    let take = arg_usize("--take").unwrap_or(usize::MAX);
    let prompts: Vec<Prompt> = prompts.into_iter().skip(skip).take(take).collect();

    if count_only {
        for p in &prompts {
            let n = tok.encode(&p.text).len();
            println!("{}\t{}\t{}", p.id, n, p.text.chars().count());
        }
        return;
    }

    std::fs::create_dir_all(&out_dir).expect("out dir");
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 64, mapped_expert_layers: 3 };
    let t_open = Instant::now();
    let mut m = GpuModel::open(&shards, 0, limits).expect("open gpu model");
    eprintln!("model open {:.1}s", t_open.elapsed().as_secs_f64());

    let t_all = Instant::now();
    let mut tokens_per_domain: BTreeMap<String, (usize, usize)> = BTreeMap::new(); // (prompt tokens, generated tokens)
    for p in &prompts {
        let prompt = tok.encode(&p.text);
        let t0 = Instant::now();
        let mut seq = m.new_sequence().expect("sequence");
        m.routing_trace = Some(Vec::new());
        let mut logits = Vec::new();
        for chunk in prompt.chunks(CHUNK) {
            logits = m.forward(&mut seq, chunk).expect("prefill");
        }
        let mut gen: Vec<u32> = Vec::new();
        for _ in 0..max_new {
            let id = sampling::argmax(&logits);
            if sampling::is_end_of_generation(id) {
                break;
            }
            gen.push(id);
            logits = m.forward(&mut seq, &[id]).expect("decode");
        }
        let trace = m.routing_trace.take().expect("routing trace");

        // trace[layer][call] holds T*8 ids per call; calls are the prefill chunks followed by single decode tokens,
        // so concatenating the calls of one layer gives the routing of every forwarded token in order.
        let n_fwd = prompt.len() + gen.len();
        let mut routing: Vec<Vec<i32>> = Vec::with_capacity(trace.len());
        for layer_calls in &trace {
            let flat: Vec<i32> = layer_calls.iter().flat_map(|c| c.iter().copied()).collect();
            assert_eq!(flat.len(), n_fwd * TOP_K, "routing length mismatch for {}", p.id);
            routing.push(flat);
        }
        let mut all_tokens: Vec<u32> = prompt.clone();
        all_tokens.extend_from_slice(&gen);

        let file = out_dir.join(format!("trace_{}_{}_{}.json", p.domain, p.split, p.index));
        {
            let f = std::fs::File::create(&file).expect("create trace");
            let mut w = std::io::BufWriter::new(f);
            write!(
                w,
                "{{\"id\": \"{}\", \"domain\": \"{}\", \"split\": \"{}\", \"index\": {}, \"prompt_tokens\": {}, \"generated_tokens\": {}, \"tokens\": [",
                p.id, p.domain, p.split, p.index, prompt.len(), gen.len()
            )
            .unwrap();
            for (i, t) in all_tokens.iter().enumerate() {
                if i > 0 {
                    w.write_all(b",").unwrap();
                }
                write!(w, "{t}").unwrap();
            }
            w.write_all(b"], \"routing\": ").unwrap();
            write_routing(&mut w, &routing).unwrap();
            w.write_all(b"}\n").unwrap();
            w.flush().unwrap();
        }
        let e = tokens_per_domain.entry(p.domain.clone()).or_insert((0, 0));
        e.0 += prompt.len();
        e.1 += gen.len();
        let preview: String = tok.decode(&gen).chars().take(160).collect();
        eprintln!(
            "{}: prompt {} tok, generated {} tok, {:.1}s, file {}",
            p.id, prompt.len(), gen.len(), t0.elapsed().as_secs_f64(), file.display()
        );
        eprintln!("   preview: {}", preview.replace('\n', " / "));
    }
    eprintln!("total wall time {:.1}s for {} prompts", t_all.elapsed().as_secs_f64(), prompts.len());
    for (d, (pt, gt)) in &tokens_per_domain {
        eprintln!("domain {d}: prompt tokens {pt}, generated tokens {gt}, recorded tokens {}", pt + gt);
    }
}
