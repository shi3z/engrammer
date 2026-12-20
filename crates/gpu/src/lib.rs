//! GPU path of the Rust engine. Every module is owned by one kernel family and has its own CPU-vs-GPU test.
//! Weights stay quantized on the device; activations are f32; intermediate tensors never return to the host
//! inside a layer.
pub mod expert_cache;
pub mod fullattn;
pub mod fullattn_b;
pub mod gemm_b;
pub mod gemv;
pub mod hc;
pub mod layout;
pub mod linattn;
pub mod linattn_b;
pub mod memplan;
pub mod mem;
pub mod moe;
pub mod moe_b;
pub mod ple;
pub mod sample;
pub mod splitk;
pub mod sched;
pub mod prefill;
pub mod forward;
pub mod forward_b;
pub mod graph;
pub mod vce;
pub mod opts;
