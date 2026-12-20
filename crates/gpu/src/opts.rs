//! Optimisation toggles of the production batched step (`forward_b.rs`), G4 integration.
//!
//! Each toggle has an environment override; unset means the default (on for every verified win). `0` turns a toggle
//! off, any other value turns it on. The toggles are read once by `GpuModel::prepare_batched` (`Opts::from_env`) and can
//! be changed between steps with `GpuModel::set_opts` (measurement only: the ablation in `examples/g4_integrated.rs`).
//!
//! | toggle | env | default | what it selects |
//! |---|---|---|---|
//! | `hc_fused` | `ENGRAMMER_HC_FUSED` | on | `hc::hc_combine_mix` (combine of a sub-block and the next mix in one call, G2) instead of `hc_combine` + `hc_mix_rows` |
//! | `lin_fused` | `ENGRAMMER_LIN_FUSED` | on | `linattn_b::decode_batch` (one fused kernel, G1) instead of `decode_batch_reference` (conv, then delta core) |
//! | `splitk` | `ENGRAMMER_SPLITK` | on | dense GEMMs through `gemm_b_auto` with the Split-K plan; off = plain `gemm_b` |
//!
//! Toggles that are not in this struct, because they are not wired (see docs/G4.md):
//! - `ENGRAMMER_SHEXP_BATCHED`: the shared expert is already one `gemm_b_auto` per call inside `moe_b`; an off switch
//!   needs a change in `moe_b.rs` (not owned by G4).
//! - `ENGRAMMER_RESIDENT_FIRST`: needs a device-side hit/miss mask in `moe_b` and `expert_cache` (not owned by G4).
//!
//! Read by `expert_cache.rs` itself (process-wide, once): `ENGRAMMER_FILL_GRID` (default 4; 0 = the per-slot
//! `cache_fill`). It cannot change inside a process, so the ablation of the fill grid runs as separate processes.
//!
//! Slot sizing (`forward::Sizing::expert_slots`) is set by the caller, not by this module.

/// Switches of the batched step. `Default` is the production configuration (all on).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Opts {
    /// Fused hyper-connection combine + mix (ENGRAMMER_HC_FUSED).
    pub hc_fused: bool,
    /// Fused gated-delta linear attention kernel (ENGRAMMER_LIN_FUSED).
    pub lin_fused: bool,
    /// Split-K plans of the dense GEMMs (ENGRAMMER_SPLITK).
    pub splitk: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Self { hc_fused: true, lin_fused: true, splitk: true }
    }
}

/// `0` = off, any other value = on, unset or unparsable = `default`.
fn flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => match v.trim().parse::<i64>() {
            Ok(0) => false,
            Ok(_) => true,
            Err(_) => default,
        },
        Err(_) => default,
    }
}

impl Opts {
    /// The production configuration with the environment overrides applied.
    pub fn from_env() -> Self {
        let d = Self::default();
        Self {
            hc_fused: flag("ENGRAMMER_HC_FUSED", d.hc_fused),
            lin_fused: flag("ENGRAMMER_LIN_FUSED", d.lin_fused),
            splitk: flag("ENGRAMMER_SPLITK", d.splitk),
        }
    }
}
