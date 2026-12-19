//! Comparison with llama.cpp's tokenizer. Skipped unless `REFTOK` is set.
//!
//! REFTOK=/path/to/Qwen4-...-00001-of-00002.gguf cargo test -p engrammer-tokenizer -- --nocapture
//!
//! Optional: REFTOK_RANDOM=n (random strings, default 400), REFTOK_TEXT=file (extra lines of real text),
//! TOK_LIST and DETOK (paths to the reference tools, default under
//! /home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/). The tools need libllama.so on the library
//! path, e.g. LD_LIBRARY_PATH=.../engram_exp/llama.cpp/build/bin.

use std::io::Write;
use std::process::{Command, Stdio};

use crate::sampling::Pcg32;
use crate::{Tokenizer, TOKEN_ENDOFTEXT, TOKEN_IM_END, TOKEN_IM_START, TOKEN_THINK, TOKEN_THINK_END};

const DEFAULT_TOK_LIST: &str = "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/tok_list";
const DEFAULT_DETOK: &str = "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/detok";

/// Feed `input` lines to a reference tool and return its stdout as bytes.
fn run_tool(tool: &str, model: &str, input: &str) -> Vec<u8> {
    let mut child = Command::new(tool)
        .arg(model)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap_or_else(|e| panic!("cannot run {tool}: {e}"));
    let mut stdin = child.stdin.take().unwrap();
    let data = input.as_bytes().to_vec();
    let writer = std::thread::spawn(move || {
        stdin.write_all(&data).unwrap();
    });
    let out = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(out.status.success(), "{tool} failed: {:?}", out.status);
    out.stdout
}

/// Fixed strings: English, Japanese, code, digits, special tokens, edge whitespace and marks.
/// Each must be a single line (tok_list reads one text per line).
fn fixed_cases() -> Vec<String> {
    let v: &[&str] = &[
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "I'm sure we'll see what they've done; it's 'quoted' and don't won't. WE'RE HERE, I'D SAY",
        "  leading and  double  spaces   and trailing   ",
        "tab\there\tand more",
        "日本語のテキストです。漢字とかなと カタカナ",
        "東京は日本の首都です。",
        "こんにちは、世界！ 今日はいい天気ですね。",
        "「こんにちは」と言った。",
        "fn main() { println!(\"Hello, {}\", 42); }",
        "def f(x): return x**2 + 3*x - 1  # comment",
        "#include <stdio.h> int main() { return 0; }",
        "123456789 3.14159 1,000,000 2024-12-20 0042 7",
        "café naïve résumé Ångström façade über",
        "emoji 😀🎉 and ünïcödé ✓ ★ ☃",
        "e\u{301}moji combining accents: e\u{301} a\u{308}",
        "nbsp\u{00A0}here ideographic\u{3000}space",
        "zwj \u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467} end",
        "ＡＢＣ fullwidth ＡＢＣ１２３",
        "supercalifragilisticexpialidocious Xyzzy_plugh qwertyuiop",
        "The year 2026: über-cool, naïve façade — 100% (done)!",
        "!!! ... ??? --- ::: ;;; ''' \"\"\"",
        "x = [1, 2, 3]; y = {'a': None}; z = a->b::c",
        "<|im_start|>user Hi<|im_end|>",
        "<|im_start|>system Reasoning effort is set to off.<|im_end|> <|im_start|>assistant <think></think>",
        "<think>reasoning here</think>answer",
        "<|endoftext|>",
        "<|im_end|><|im_end|>",
        "a<|fim_pad|>b<|repo_name|>c<|file_sep|>",
        "   ",
        "a\r b",
        "trailing newline-ish \r",
        "<tool_call><function=run></function></tool_call>",
        "<|vision_start|><|image_pad|><|vision_end|>",
        "<0x41> literal byte spelling",
        "  \u{2028}  \u{FEFF} bom \u{200B} zero width",
        "Ⅻ roman numeral and ² superscript and ½ fraction",
    ];
    v.iter().map(|s| s.to_string()).collect()
}

/// Deterministic random strings from a pool of tricky characters (no '\n').
fn random_cases(n: usize, seed: u64) -> Vec<String> {
    let pool: Vec<&str> = vec![
        "a", "b", "e", "s", "t", "r", "I", "W", "'", "'s", "'re", "'ll", " ", "  ", "\t", "\r", "\u{00A0}",
        "\u{3000}", "0", "1", "9", "é", "ü", "日", "本", "語", "か", "カ", "😀", "\u{301}", "\u{200D}", "-", "_",
        ".", ",", "!", "?", "(", ")", "[", "]", "{", "}", "<", ">", "|", "#", "/", "\\", "\"", "＃", "、", "。",
        "<|im_end|>", "<think>", "</think>", "<|im_", "Ж", "Ω", "ß", "\u{0301}", "\u{FEFF}", "\u{2028}",
    ];
    let mut rng = Pcg32::new(seed);
    (0..n)
        .map(|_| {
            let len = 1 + (rng.next_u32() % 30) as usize;
            let mut s = String::new();
            for _ in 0..len {
                s.push_str(pool[(rng.next_u32() as usize) % pool.len()]);
            }
            s
        })
        .collect()
}

#[test]
fn encode_matches_llama_cpp_and_roundtrips() {
    let Ok(model) = std::env::var("REFTOK") else {
        eprintln!("REFTOK not set: skipping reference tokenizer comparison");
        return;
    };
    let tok_list = std::env::var("TOK_LIST").unwrap_or_else(|_| DEFAULT_TOK_LIST.to_string());
    let tok = Tokenizer::open(&[&model]).expect("open tokenizer");
    assert_eq!(tok.token_id("<|endoftext|>"), Some(TOKEN_ENDOFTEXT));
    assert_eq!(tok.token_id("<|im_start|>"), Some(TOKEN_IM_START));
    assert_eq!(tok.token_id("<|im_end|>"), Some(TOKEN_IM_END));
    assert_eq!(tok.token_id("<think>"), Some(TOKEN_THINK));
    assert_eq!(tok.token_id("</think>"), Some(TOKEN_THINK_END));

    let mut cases = fixed_cases();
    let n_random: usize = std::env::var("REFTOK_RANDOM").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
    cases.extend(random_cases(n_random, 0x5EED));
    // optional real text: REFTOK_TEXT=file (one text per line; lines containing NUL are skipped)
    if let Ok(path) = std::env::var("REFTOK_TEXT") {
        let text = std::fs::read_to_string(&path).expect("read REFTOK_TEXT");
        cases.extend(text.lines().filter(|l| !l.contains('\0')).map(|l| l.to_string()));
    }
    // empty lines would be silently dropped by the reference tool's output; they encode to []
    cases.retain(|s| !s.is_empty());
    assert!(cases.iter().all(|s| !s.contains('\n')));

    let input: String = cases.iter().map(|s| format!("{s}\n")).collect();
    let out = run_tool(&tok_list, &model, &input);
    let ref_lines: Vec<&str> = std::str::from_utf8(&out).unwrap().lines().collect();
    assert_eq!(ref_lines.len(), cases.len(), "reference tool produced a different number of lines");

    let mut mismatches = 0usize;
    let mut roundtrip_failures = 0usize;
    for (s, rl) in cases.iter().zip(ref_lines.iter()) {
        let want: Vec<u32> = if rl.trim().is_empty() {
            Vec::new()
        } else {
            rl.split_whitespace().map(|x| x.parse().unwrap()).collect()
        };
        let got = tok.encode(s);
        if got != want {
            mismatches += 1;
            if mismatches <= 20 {
                eprintln!("MISMATCH {s:?}\n  ref {want:?}\n  got {got:?}");
            }
        }
        if tok.decode(&got) != *s {
            roundtrip_failures += 1;
            if roundtrip_failures <= 20 {
                eprintln!("ROUNDTRIP {s:?} -> {:?}", tok.decode(&got));
            }
        }
    }
    eprintln!(
        "reference comparison: {} strings, {} token mismatches vs llama.cpp, {} decode(encode(s)) != s",
        cases.len(),
        mismatches,
        roundtrip_failures
    );
    assert_eq!(mismatches, 0, "token ids differ from llama.cpp");
    assert_eq!(roundtrip_failures, 0, "decode(encode(s)) != s");
}

#[test]
fn decode_pieces_match_llama_cpp() {
    let Ok(model) = std::env::var("REFTOK") else {
        eprintln!("REFTOK not set: skipping piece comparison");
        return;
    };
    let detok = std::env::var("DETOK").unwrap_or_else(|_| DEFAULT_DETOK.to_string());
    let tok = Tokenizer::open(&[&model]).expect("open tokenizer");

    // every id of the vocabulary, plus the special ids
    let n = tok.vocab_size() as u32;
    let ids: Vec<u32> = (0..n).collect();
    let input: String = ids.iter().map(|i| format!("{i}\n")).collect();
    let out = run_tool(&detok, &model, &input);
    let pieces: Vec<&[u8]> = out.split(|&b| b == b'\n').collect();

    let mut mismatches = 0usize;
    let mut checked = 0usize;
    for (k, &id) in ids.iter().enumerate() {
        let want = pieces[k];
        // reference escapes newlines as \x01 and prints raw bytes; skip pieces that are not valid UTF-8
        let Ok(want) = std::str::from_utf8(want) else { continue };
        checked += 1;
        // the reference prints with printf("%s"), so a piece is cut at its first NUL byte
        let got = tok.decode(&[id]).replace('\n', "\u{1}");
        let got = got.split('\0').next().unwrap_or("").to_string();
        if got != want {
            mismatches += 1;
            if mismatches <= 20 {
                eprintln!("PIECE id {id}: ref {want:?} got {got:?}");
            }
        }
    }
    eprintln!("piece comparison: {checked} ids checked, {mismatches} mismatches");
    assert_eq!(mismatches, 0);
}
