//! GPU path of the Rust engine. Every module is owned by one kernel family and has its own CPU-vs-GPU test.
//! Weights stay quantized on the device; activations are f32; intermediate tensors never return to the host
//! inside a layer.
pub mod gemv;
