//! Real Bounded Host-Side WASI-NN Inference Hostcall (`wasi_nn_hook.rs`).
//!
//! Executes genuine host-side Large-tier neural link-adaptation inference
//! (`64 -> 128 -> 128 -> 29`, 28,288 MACs) over zero-copy guest linear-memory slices
//! while strictly enforcing checked linear-memory bounds so adversarial guests cannot
//! spoof out-of-bounds pointers (`0xFFFF_FFF0`) or trigger integer wraparound.

use ferricage_dapp_sdk::mlp::infer_link_adaptation_large;
use ferricage_dapp_sdk::{LinkAdaptationAction, SlotTelemetry};
use wasmtime::{Caller, Linker};

use crate::engine::MarrowError;
use crate::pool::HostState;

/// Status codes returned by the `ferricage_wasi_nn::infer_tensor` hostcall.
pub const WASI_NN_OK: i32 = 0;
pub const WASI_NN_ERR_BOUNDS: i32 = -1;
pub const WASI_NN_ERR_NO_MEM: i32 = -2;
pub const WASI_NN_ERR_BAD_LEN: i32 = -3;

/// Register the bounded-buffer `ferricage_wasi_nn::infer_tensor` hostcall on a Wasmtime `Linker`.
///
/// Protocol:
/// - Guest passes `(in_ptr, in_len >= 64, out_ptr, out_len >= 32)` referencing slices inside
///   its own sandboxed linear memory (`SlotTelemetry` -> `LinkAdaptationAction`).
/// - Host validates bounds using overflow-safe `checked_add` before reading or writing memory.
/// - Host runs the full 28,288-MAC Large-tier INT8 inference kernel natively on the host CPU
///   (exact integration seam for NVIDIA TensorRT / BorrowPHY GPU stream dispatch).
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
                if in_len < 64 || out_len < 32 {
                    return WASI_NN_ERR_BAD_LEN;
                }
                let mem = match caller.get_export("memory").and_then(|e| e.into_memory()) {
                    Some(m) => m,
                    None => return WASI_NN_ERR_NO_MEM,
                };
                let mem_size = mem.data_size(&caller);
                let in_end = match (in_ptr as usize).checked_add(in_len as usize) {
                    Some(end) if end <= mem_size => end,
                    _ => return WASI_NN_ERR_BOUNDS,
                };
                let out_end = match (out_ptr as usize).checked_add(out_len as usize) {
                    Some(end) if end <= mem_size => end,
                    _ => return WASI_NN_ERR_BOUNDS,
                };

                // Zero-copy read of 64-byte SlotTelemetry from verified guest linear memory slice.
                let mut in_bytes = [0u8; 64];
                {
                    let data = mem.data(&caller);
                    in_bytes.copy_from_slice(&data[in_ptr as usize..in_ptr as usize + 64]);
                    let _ = in_end;
                }
                let telemetry = SlotTelemetry::from_bytes(&in_bytes);

                // Execute real host-side Large-tier 28,288-MAC neural policy (or TensorRT offload).
                let action = infer_link_adaptation_large(&telemetry);
                let out_bytes: [u8; 32] = {
                    // SAFETY: LinkAdaptationAction is #[repr(C)], 32 bytes, plain numeric fields.
                    unsafe { core::ptr::read(&action as *const LinkAdaptationAction as *const [u8; 32]) }
                };

                // Zero-copy write of 32-byte LinkAdaptationAction into verified guest output slice.
                let data_mut = mem.data_mut(&mut caller);
                data_mut[out_ptr as usize..out_ptr as usize + 32].copy_from_slice(&out_bytes);
                let _ = out_end;

                WASI_NN_OK
            },
        )
        .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;
    Ok(())
}
