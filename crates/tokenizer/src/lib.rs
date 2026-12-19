//! Byte-level BPE tokenizer for the Qwen4 GGUF vocabulary (`tokenizer.ggml.model = "gpt2"`,
//! `tokenizer.ggml.pre = "qwen4"`), plus a fixed chat-template renderer and samplers.
//!
//! The behaviour mirrors llama.cpp's `llama_tokenize(..., add_special = false, parse_special = true)`:
//! 1. special tokens (control / user-defined / unknown) are split out of the text first,
//!    longest text first;
//! 2. each remaining fragment is pre-tokenized with the qwen4 (qwen35) splitter;
//! 3. each pre-token is mapped to byte-level characters (GPT-2 `bytes_to_unicode`); if the whole
//!    pre-token is a vocabulary entry it is emitted as one token (`ignore_merges`), otherwise the
//!    BPE merges are applied lowest rank first.
//!
//! No external crates. The only dependency is `engrammer-gguf` for reading metadata.

use std::collections::HashMap;
use std::fmt;

use engrammer_gguf::{GgufFile, Value};

pub mod chat;
pub mod pretok;
pub mod sampling;
mod unicode_tables;

#[cfg(test)]
mod reference_tests;

/// GGUF token types (llama.cpp `llama_token_type`).
pub const TOKEN_TYPE_UNDEFINED: i32 = 0;
pub const TOKEN_TYPE_NORMAL: i32 = 1;
pub const TOKEN_TYPE_UNKNOWN: i32 = 2;
pub const TOKEN_TYPE_CONTROL: i32 = 3;
pub const TOKEN_TYPE_USER_DEFINED: i32 = 4;
pub const TOKEN_TYPE_UNUSED: i32 = 5;
pub const TOKEN_TYPE_BYTE: i32 = 6;

/// Token ids used by the chat template (verified against the vocabulary when the tokenizer is built
/// in the tests; look names up with `token_id` if you need them from another vocabulary).
pub const TOKEN_ENDOFTEXT: u32 = 248044;
pub const TOKEN_IM_END: u32 = 248046;
pub const TOKEN_IM_START: u32 = 248045;
pub const TOKEN_THINK: u32 = 248068;
pub const TOKEN_THINK_END: u32 = 248069;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerError(pub String);

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tokenizer error: {}", self.0)
    }
}

impl std::error::Error for TokenizerError {}

/// Byte-level BPE tokenizer built from GGUF metadata.
pub struct Tokenizer {
    tokens: Vec<String>,
    token_types: Vec<i32>,
    text_to_id: HashMap<String, u32>,
    /// (left id, right id) -> (merge rank, merged id). Lower rank merges first.
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    /// Special token ids (control, user-defined, unknown), longest text first.
    specials: Vec<u32>,
    /// Special tokens that are still recognised when `parse_special` is false (user-defined only).
    user_defined: Vec<u32>,
}

impl Tokenizer {
    /// Build the tokenizer from the metadata of an opened GGUF file.
    pub fn from_gguf(g: &GgufFile) -> Result<Self, TokenizerError> {
        let get_str = |key: &str| -> Result<&str, TokenizerError> {
            g.meta(key)
                .and_then(|v| v.as_str())
                .ok_or_else(|| TokenizerError(format!("missing string metadata {key}")))
        };
        let model = get_str("tokenizer.ggml.model")?;
        if model != "gpt2" {
            return Err(TokenizerError(format!("unsupported tokenizer model {model:?} (want gpt2)")));
        }
        let pre = get_str("tokenizer.ggml.pre")?;
        if pre != "qwen4" && pre != "qwen35" {
            return Err(TokenizerError(format!("unsupported pre-tokenizer {pre:?} (want qwen4)")));
        }

        let tokens_v = g
            .meta("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| TokenizerError("missing tokenizer.ggml.tokens".into()))?;
        let mut tokens = Vec::with_capacity(tokens_v.len());
        for t in tokens_v {
            tokens.push(t.as_str().ok_or_else(|| TokenizerError("non-string token".into()))?.to_string());
        }

        let types_v = g
            .meta("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
            .ok_or_else(|| TokenizerError("missing tokenizer.ggml.token_type".into()))?;
        if types_v.len() != tokens.len() {
            return Err(TokenizerError("token_type length differs from tokens".into()));
        }
        let token_types: Vec<i32> = types_v
            .iter()
            .map(|v| match *v {
                Value::I32(x) => x,
                Value::U32(x) => x as i32,
                Value::U8(x) => x as i32,
                Value::I8(x) => x as i32,
                Value::U16(x) => x as i32,
                Value::I16(x) => x as i32,
                _ => TOKEN_TYPE_NORMAL,
            })
            .collect();

        let merges_v = g
            .meta("tokenizer.ggml.merges")
            .and_then(|v| v.as_array())
            .ok_or_else(|| TokenizerError("missing tokenizer.ggml.merges".into()))?;

        let mut text_to_id = HashMap::with_capacity(tokens.len());
        for (id, t) in tokens.iter().enumerate() {
            // llama.cpp keeps the first id for a duplicated text
            text_to_id.entry(t.clone()).or_insert(id as u32);
        }

        let mut merges = HashMap::with_capacity(merges_v.len());
        for (rank, m) in merges_v.iter().enumerate() {
            let m = m.as_str().ok_or_else(|| TokenizerError("non-string merge".into()))?;
            let Some(sp) = m.find(' ') else { continue };
            let (l, r) = (&m[..sp], &m[sp + 1..]);
            let (Some(&lid), Some(&rid)) = (text_to_id.get(l), text_to_id.get(r)) else { continue };
            let merged = format!("{l}{r}");
            let Some(&mid) = text_to_id.get(&merged) else { continue };
            merges.entry((lid, rid)).or_insert((rank as u32, mid));
        }

        let byte_to_char = gpt2_byte_to_char();
        let mut char_to_byte = HashMap::with_capacity(256);
        for (b, &c) in byte_to_char.iter().enumerate() {
            char_to_byte.insert(c, b as u8);
        }

        let mut specials: Vec<u32> = (0..tokens.len() as u32)
            .filter(|&id| {
                let t = token_types[id as usize];
                (t == TOKEN_TYPE_CONTROL || t == TOKEN_TYPE_USER_DEFINED || t == TOKEN_TYPE_UNKNOWN)
                    && !tokens[id as usize].is_empty()
            })
            .collect();
        // stable sort: longest text first, ties by id
        specials.sort_by(|&a, &b| tokens[b as usize].len().cmp(&tokens[a as usize].len()).then(a.cmp(&b)));
        let user_defined: Vec<u32> = specials
            .iter()
            .copied()
            .filter(|&id| token_types[id as usize] == TOKEN_TYPE_USER_DEFINED)
            .collect();

        Ok(Tokenizer { tokens, token_types, text_to_id, merges, byte_to_char, char_to_byte, specials, user_defined })
    }

    /// Open the GGUF file(s) (split files are opened together) and build the tokenizer.
    pub fn open<P: AsRef<std::path::Path>>(paths: &[P]) -> Result<Self, TokenizerError> {
        let g = GgufFile::open(paths).map_err(|e| TokenizerError(format!("open gguf: {e}")))?;
        Self::from_gguf(&g)
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Raw vocabulary text of a token (byte-level form for normal tokens).
    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_str())
    }

    /// Look up a token by its exact vocabulary text (including special tokens).
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.text_to_id.get(text).copied()
    }

    /// Encode text, recognising special tokens in it (llama.cpp `parse_special = true`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_opts(text, true)
    }

    /// Encode text. With `parse_special = false` only user-defined tokens are recognised, like llama.cpp.
    pub fn encode_opts(&self, text: &str, parse_special: bool) -> Vec<u32> {
        enum Piece<'a> {
            Tok(u32),
            Text(&'a str),
        }
        let specials: &[u32] = if parse_special { &self.specials } else { &self.user_defined };
        let mut pieces = vec![Piece::Text(text)];
        for &sid in specials {
            let stext = self.tokens[sid as usize].as_str();
            let mut next = Vec::with_capacity(pieces.len() + 2);
            for p in pieces {
                match p {
                    Piece::Text(t) => {
                        let mut first = true;
                        for part in t.split(stext) {
                            if !first {
                                next.push(Piece::Tok(sid));
                            }
                            first = false;
                            if !part.is_empty() {
                                next.push(Piece::Text(part));
                            }
                        }
                    }
                    Piece::Tok(id) => next.push(Piece::Tok(id)),
                }
            }
            pieces = next;
        }

        let mut out = Vec::new();
        for p in pieces {
            match p {
                Piece::Tok(id) => out.push(id),
                Piece::Text(t) => {
                    for word in self.pretokenize(t) {
                        self.bpe_word(&word, &mut out);
                    }
                }
            }
        }
        out
    }

    /// Decode token ids to text. Normal tokens are mapped back from byte-level form; special
    /// tokens are emitted as their literal text. Invalid UTF-8 is replaced (lossy).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let Some(text) = self.tokens.get(id as usize) else { continue };
            match self.token_types[id as usize] {
                TOKEN_TYPE_CONTROL | TOKEN_TYPE_USER_DEFINED | TOKEN_TYPE_UNKNOWN => {
                    bytes.extend_from_slice(text.as_bytes());
                }
                TOKEN_TYPE_BYTE => {
                    if let Some(b) = parse_byte_token(text) {
                        bytes.push(b);
                    }
                }
                TOKEN_TYPE_UNDEFINED | TOKEN_TYPE_UNUSED => {}
                _ => {
                    for c in text.chars() {
                        match self.char_to_byte.get(&c) {
                            Some(&b) => bytes.push(b),
                            None => {
                                let mut buf = [0u8; 4];
                                bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                            }
                        }
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Split a text fragment into pre-tokens (the qwen4 splitter), returned as substrings.
    fn pretokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let cpts: Vec<u32> = text.chars().map(|c| c as u32).collect();
        let mut offsets: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        offsets.push(text.len());
        let mut words = Vec::new();
        let mut ci = 0usize;
        for len in pretok::split_qwen35(&cpts) {
            words.push(&text[offsets[ci]..offsets[ci + len]]);
            ci += len;
        }
        words
    }

    /// Byte-level map a pre-token and apply BPE (ignore_merges + ranked merges).
    fn bpe_word(&self, word: &str, out: &mut Vec<u32>) {
        let mapped: String = word.bytes().map(|b| self.byte_to_char[b as usize]).collect();
        if let Some(&id) = self.text_to_id.get(&mapped) {
            out.push(id);
            return;
        }
        let mut syms: Vec<u32> = Vec::with_capacity(mapped.len());
        let mut buf = [0u8; 4];
        for c in mapped.chars() {
            let s = c.encode_utf8(&mut buf);
            if let Some(&id) = self.text_to_id.get(s) {
                syms.push(id);
            }
        }
        loop {
            let mut best: Option<(u32, usize, u32)> = None; // (rank, index, merged id)
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(syms[i], syms[i + 1])) {
                    if best.map_or(true, |(r, _, _)| rank < r) {
                        best = Some((rank, i, merged));
                    }
                }
            }
            match best {
                None => break,
                Some((_, i, merged)) => {
                    syms[i] = merged;
                    syms.remove(i + 1);
                }
            }
        }
        out.extend_from_slice(&syms);
    }

    /// Byte-level character used for a raw byte (exposed for tests and tooling).
    pub fn byte_char(&self, b: u8) -> char {
        self.byte_to_char[b as usize]
    }
}

/// GPT-2 `bytes_to_unicode`: printable bytes map to themselves, the others to U+0100 and up.
fn gpt2_byte_to_char() -> [char; 256] {
    let mut bs: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        out[b as usize] = char::from_u32(c).expect("valid code point");
    }
    out
}

/// Parse a `<0xHH>` byte token.
fn parse_byte_token(text: &str) -> Option<u8> {
    let hex = text.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(hex, 16).ok()
}
