//! WASI-NN / NVIDIA Aerial cuPHY GPU-Offload Hostcall Prototype (`wasi_nn_hook.rs`).
//!
//! Demonstrates how larger L1 neural receivers (e.g., Sionna/Aerial PUSCH channel
//! estimation or neural demappers) can invoke a deterministic, memory-safe hostcall
//! into a pre-allocated TensorRT / CUDA execution context without breaking Wasm
//! linear-memory isolation or allocating on the real-time path.

use wasmtime::{Caller, Linker};

use crate::engine::MarrowError;
use crate::pool::HostState;

/// Status codes returned by the `ferricage_wasi_nn::infer_tensor` hostcall.
pub const WASI_NN_OK: i32 = 0;
pub const WASI_NN_ERR_BOUNDS: i32 = -1;
pub const WASI_NN_ERR_NO_MEM: i32 = -2;

/// Register the bounded-buffer `ferricage_wasi_nn::infer_tensor` hostcall on a Wasmtime `Linker`.
///
/// The guest passes `(in_ptr, in_len, out_ptr, out_len)` referencing slices inside its own
/// sandboxed linear memory. The host validates bounds against the guest's `Memory` before
/// dispatching to the backend accelerator (CPU FP32/INT8 stub here; TensorRT/cuPHY in production).
pub fn register_wasi_nn_hostcall(linker: &mut Linker<HostState>) -> Result<(), MarrowError> {
    linker
        .func_wrap(
            "ferricage_wasi_nn",
            "infer_tensor",
            |mut caller: Caller<'_, HostState>,
             in_ptr: u32,
             in_len: u32,
             out_ptr: u32,
             out_len: u32|
             -> i32 {
                let mem = match caller.get_export("memory").and_then(|e| e.into_memory()) {
                    Some(m) => m,
                    None => return WASI_NN_ERR_NO_MEM,
                };
                let mem_size = mem.data_size(&caller);
                let in_end = (in_ptr as usize).saturating_add(in_len as usize);
                let out_end = (out_ptr as usize).saturating_add(out_len as usize);
                if in_end > mem_size || out_end > mem_size {
                    return WASI_NN_ERR_BOUNDS;
                }
                // Zero-copy slice handoff point for TensorRT / NVIDIA Aerial cuPHY stream enqueue.
                // Deterministic stub: compute simple checksum-normalized output in-place.
                let data = mem.data_mut(&mut caller);
                let mut acc: u32 = 0;
                for &b in &data[in_ptr as usize..in_end] {
                    acc = acc.wrapping_add(b as u32);
                }
                if out_len > 0 {
                    data[out_ptr as usize] = (acc % 29) as u8;
                }
                WASI_NN_OK
            },
        )
        .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;
    Ok(())
}
