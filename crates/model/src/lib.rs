//! Qwen4-35B-A3B model modules (CPU reference). Each module is written independently and tested against ggml.
//!
//! Shared conventions (all modules must follow them):
//! - activations are f32 slices, row-major, one token = one contiguous vector of length n_embd (2048)
//! - a weight is looked up by its GGUF tensor name through `Weights`; quantized matrices are used through
//!   `Weights::matvec_row` (dequantize row by row, never the whole matrix at once for the big expert tensors)
//! - hyperparameters come from `Hparams` (read from GGUF metadata, keys `qwen4exp.*`)
//! - each module exposes a state struct when it is stateful; states are owned by the caller, never shared implicitly
//! - every module has tests in its own file; cross-checks against ggml live in tests/reference (test-only)
pub mod hparams;
pub mod weights;

pub mod hyperconnection;
pub mod moe;
pub mod linear_attention;
pub mod full_attention;
pub mod ple;
pub mod forward;
