//! Pre-tokenizer for the GGUF `tokenizer.ggml.pre = "qwen4"` vocabulary.
//!
//! llama.cpp maps "qwen4" to its `LLAMA_VOCAB_PRE_TYPE_QWEN35` splitter (`unicode_split_qwen35`),
//! which is a hand-written version of this regex (applied to code points):
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d)
//! | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//! | \p{N}
//! | ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
//! | \s*[\r\n]+
//! | \s+(?!\S)
//! | \s+
//! ```
//!
//! Note that digits are split one code point at a time (`\p{N}`, not `\p{N}{1,3}`).
//! The port follows the reference branch by branch so that edge cases agree with llama.cpp.

use crate::unicode_tables::{FLAG_RANGES, WHITESPACE_EXTRA};

const F_NUMBER: u16 = 0x0002;
const F_LETTER: u16 = 0x0004;
const F_ACCENT_MARK: u16 = 0x0010;
const F_WHITESPACE: u16 = 0x0100;

/// Category flags of a code point (same encoding as llama.cpp's `unicode_cpt_flags`).
pub fn cpt_flags(cpt: u32) -> u16 {
    if cpt > 0x10FFFF {
        return 0;
    }
    // last range whose start <= cpt
    let idx = match FLAG_RANGES.binary_search_by(|&(start, _)| start.cmp(&cpt)) {
        Ok(i) => i,
        Err(i) => i - 1,
    };
    let mut flags = FLAG_RANGES[idx].1;
    if WHITESPACE_EXTRA.binary_search(&cpt).is_ok() {
        flags |= F_WHITESPACE;
    }
    flags
}

/// Lower-case folding used for the English contraction suffixes (ASCII plus the long s).
fn fold_contraction(cpt: u32) -> u32 {
    if cpt == 0x017F {
        return 's' as u32;
    }
    if (b'A' as u32..=b'Z' as u32).contains(&cpt) {
        cpt + 32
    } else {
        cpt
    }
}

/// Split `cpts` into pre-tokens; returns the length (in code points) of each pre-token.
pub fn split_qwen35(cpts: &[u32]) -> Vec<usize> {
    const OUT: u32 = 0xFFFF_FFFF;
    let n = cpts.len();
    let get = |p: usize| -> u32 {
        if p < n { cpts[p] } else { OUT }
    };
    let fl = |p: usize| -> u16 {
        if p < n { cpt_flags(cpts[p]) } else { 0 }
    };
    let is_letter = |f: u16| f & F_LETTER != 0;
    let is_accent = |f: u16| f & F_ACCENT_MARK != 0;
    let is_number = |f: u16| f & F_NUMBER != 0;
    let is_ws = |f: u16| f & F_WHITESPACE != 0;

    let mut out: Vec<usize> = Vec::new();
    let mut pos = 0usize;
    let mut prev_end = 0usize;
    // emit the pre-token [prev_end, end)
    let add = |end: usize, out: &mut Vec<usize>, prev_end: &mut usize| {
        if end > *prev_end {
            out.push(end - *prev_end);
        }
        *prev_end = end;
    };

    while pos < n {
        let cpt = cpts[pos];
        let flags = cpt_flags(cpt);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cpt == '\'' as u32 && pos + 1 < n {
            let c1 = fold_contraction(get(pos + 1));
            if matches!(c1, 0x73 | 0x74 | 0x6D | 0x64) {
                // s t m d
                pos += 2;
                add(pos, &mut out, &mut prev_end);
                continue;
            }
            if pos + 2 < n {
                let c2 = fold_contraction(get(pos + 2));
                let (r, e, v, l) = ('r' as u32, 'e' as u32, 'v' as u32, 'l' as u32);
                if (c1 == r && c2 == e) || (c1 == v && c2 == e) || (c1 == l && c2 == l) {
                    pos += 3;
                    add(pos, &mut out, &mut prev_end);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if !(cpt == '\r' as u32 || cpt == '\n' as u32 || is_number(flags)) {
            if is_letter(flags) || is_accent(flags) || is_accent(fl(pos + 1)) || is_letter(fl(pos + 1)) {
                pos += 1;
                while is_letter(fl(pos)) || is_accent(fl(pos)) {
                    pos += 1;
                }
                add(pos, &mut out, &mut prev_end);
                continue;
            }
        }

        // \p{N}
        if is_number(flags) {
            pos += 1;
            add(pos, &mut out, &mut prev_end);
            continue;
        }

        // ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
        let is_space = cpt == ' ' as u32;
        let mut flags2 = if is_space { fl(pos + 1) } else { flags };
        let is_other = |f: u16| !(is_ws(f) || is_letter(f) || is_accent(f) || is_number(f));
        if is_other(flags2) && flags != 0 {
            if is_space {
                pos += 1;
            }
            while is_other(flags2) && flags2 != 0 {
                pos += 1;
                flags2 = fl(pos);
            }
            let mut cpt2 = get(pos);
            while cpt2 == '\r' as u32 || cpt2 == '\n' as u32 {
                pos += 1;
                cpt2 = get(pos);
            }
            add(pos, &mut out, &mut prev_end);
            continue;
        }

        // whitespace run
        let mut num_ws = 0usize;
        let mut last_end_rn = 0usize;
        while is_ws(fl(pos + num_ws)) {
            let c = get(pos + num_ws);
            if c == '\r' as u32 || c == '\n' as u32 {
                last_end_rn = pos + num_ws + 1;
            }
            num_ws += 1;
        }

        // \s*[\r\n]+
        if last_end_rn > 0 {
            pos = last_end_rn;
            add(pos, &mut out, &mut prev_end);
            continue;
        }
        // \s+(?!\S)
        if num_ws > 1 && get(pos + num_ws) != OUT {
            pos += num_ws - 1;
            add(pos, &mut out, &mut prev_end);
            continue;
        }
        // \s+
        if num_ws > 0 {
            pos += num_ws;
            add(pos, &mut out, &mut prev_end);
            continue;
        }

        // no match: single code point
        pos += 1;
        add(pos, &mut out, &mut prev_end);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split_str(s: &str) -> Vec<String> {
        let cpts: Vec<u32> = s.chars().map(|c| c as u32).collect();
        let mut res = Vec::new();
        let mut p = 0;
        for len in split_qwen35(&cpts) {
            res.push(s.chars().skip(p).take(len).collect::<String>());
            p += len;
        }
        res
    }

    #[test]
    fn basic_splits() {
        assert_eq!(split_str("Hello, world!"), vec!["Hello", ",", " world", "!"]);
        assert_eq!(split_str("123"), vec!["1", "2", "3"]);
        assert_eq!(split_str("don't"), vec!["don", "'t"]);
        assert_eq!(split_str("a  b"), vec!["a", " ", " b"]);
        assert_eq!(split_str("x\n\ny"), vec!["x", "\n\n", "y"]);
    }
}
