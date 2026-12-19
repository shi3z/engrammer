//! Next-token selection: greedy argmax, or temperature + top-k + top-p sampling with a seeded PCG32.
//! No external crates.

/// Ids that end generation (llama.cpp EOG set for this model): endoftext, im_end, fim_pad,
/// repo_name, file_sep.
pub const END_OF_GENERATION: [u32; 5] = [248044, 248046, 248063, 248064, 248065];

/// True if `id` ends generation.
pub fn is_end_of_generation(id: u32) -> bool {
    END_OF_GENERATION.contains(&id)
}

/// PCG32 (XSH-RR 64/32). Deterministic for a given seed.
#[derive(Debug, Clone)]
pub struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    const MULT: u64 = 6364136223846793005;

    pub fn new(seed: u64) -> Self {
        Self::with_stream(seed, 0xda3e_39cb_94b9_5bdb)
    }

    pub fn with_stream(seed: u64, stream: u64) -> Self {
        let mut rng = Pcg32 { state: 0, inc: (stream << 1) | 1 };
        rng.next_u32();
        rng.state = rng.state.wrapping_add(seed);
        rng.next_u32();
        rng
    }

    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(Self::MULT).wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Uniform float in [0, 1) with 24 bits of randomness.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }
}

/// Index of the largest logit (first one on ties). NaN entries are ignored.
/// Returns 0 for an empty slice.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerConfig {
    /// `<= 0` means greedy (argmax).
    pub temperature: f32,
    /// `0` disables top-k.
    pub top_k: usize,
    /// `>= 1.0` disables top-p.
    pub top_p: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        SamplerConfig { temperature: 1.0, top_k: 20, top_p: 0.95, seed: 0 }
    }
}

pub struct Sampler {
    cfg: SamplerConfig,
    rng: Pcg32,
    scratch: Vec<(u32, f32)>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        Sampler { cfg, rng: Pcg32::new(cfg.seed), scratch: Vec::new() }
    }

    pub fn config(&self) -> SamplerConfig {
        self.cfg
    }

    /// Pick the next token id from `logits`.
    ///
    /// Greedy when `temperature <= 0`. Otherwise: scale by 1/temperature, keep the top-k logits,
    /// softmax, keep the smallest prefix whose probability mass reaches `top_p`, renormalise and
    /// draw one id with the seeded RNG.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.cfg.temperature <= 0.0 || logits.is_empty() {
            return argmax(logits);
        }
        let inv_t = 1.0 / self.cfg.temperature;
        self.scratch.clear();
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() {
                self.scratch.push((i as u32, v * inv_t));
            }
        }
        if self.scratch.is_empty() {
            return argmax(logits);
        }
        let by_logit_desc = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        let k = self.cfg.top_k;
        if k > 0 && k < self.scratch.len() {
            self.scratch.select_nth_unstable_by(k - 1, by_logit_desc);
            self.scratch.truncate(k);
        }
        self.scratch.sort_unstable_by(by_logit_desc);

        // softmax over the candidates (max is first after sorting)
        let max = self.scratch[0].1;
        let mut total = 0.0f64;
        for c in self.scratch.iter_mut() {
            c.1 = (c.1 - max).exp();
            total += c.1 as f64;
        }
        // top-p: smallest prefix with mass >= top_p (at least one token)
        let mut keep = self.scratch.len();
        if self.cfg.top_p < 1.0 {
            let mut cum = 0.0f64;
            for (i, c) in self.scratch.iter().enumerate() {
                cum += c.1 as f64 / total;
                if cum >= self.cfg.top_p as f64 {
                    keep = i + 1;
                    break;
                }
            }
        }
        let kept = &self.scratch[..keep];
        let kept_total: f64 = kept.iter().map(|c| c.1 as f64).sum();
        let r = self.rng.next_f32() as f64 * kept_total;
        let mut acc = 0.0f64;
        for c in kept {
            acc += c.1 as f64;
            if r < acc {
                return c.0;
            }
        }
        kept[kept.len() - 1].0
    }

    /// True if `id` is an end-of-generation token.
    pub fn is_stop(&self, id: u32) -> bool {
        is_end_of_generation(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_first_on_tie() {
        assert_eq!(argmax(&[0.0, 3.0, 3.0, -1.0]), 1);
    }

    #[test]
    fn greedy_when_temperature_zero() {
        let mut s = Sampler::new(SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, seed: 1 });
        assert_eq!(s.sample(&[0.1, 5.0, 2.0]), 1);
    }

    #[test]
    fn top_k_one_is_argmax() {
        let mut s = Sampler::new(SamplerConfig { temperature: 1.0, top_k: 1, top_p: 1.0, seed: 7 });
        for _ in 0..20 {
            assert_eq!(s.sample(&[0.1, 0.2, 9.0, 0.3]), 2);
        }
    }

    #[test]
    fn seeded_sampling_is_deterministic() {
        let logits: Vec<f32> = (0..50).map(|i| (i as f32 * 0.37).sin()).collect();
        let cfg = SamplerConfig { temperature: 0.8, top_k: 10, top_p: 0.9, seed: 42 };
        let mut a = Sampler::new(cfg);
        let mut b = Sampler::new(cfg);
        for _ in 0..100 {
            assert_eq!(a.sample(&logits), b.sample(&logits));
        }
    }

    #[test]
    fn top_p_restricts_to_nucleus() {
        // token 0 carries almost all mass; top_p 0.5 must always pick it
        let logits = [10.0f32, 0.0, 0.0, 0.0];
        let mut s = Sampler::new(SamplerConfig { temperature: 1.0, top_k: 0, top_p: 0.5, seed: 3 });
        for _ in 0..50 {
            assert_eq!(s.sample(&logits), 0);
        }
    }

    #[test]
    fn eog_ids() {
        for id in END_OF_GENERATION {
            assert!(is_end_of_generation(id));
        }
        assert!(!is_end_of_generation(248068));
        assert!(!is_end_of_generation(0));
    }

    #[test]
    fn pcg_range() {
        let mut r = Pcg32::new(5);
        for _ in 0..1000 {
            let x = r.next_f32();
            assert!((0.0..1.0).contains(&x));
        }
    }
}
