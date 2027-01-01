//! The one host function a guest may call: `ferricage_wasi_nn::infer_tensor`.
//!
//! Despite its name this is a private interface, not the wasi-nn standard, and it uses no GPU.
//! It runs a 28,288-MAC synthetic load on the host CPU, copying 64 bytes in and 32 bytes out.
//!
//! Three rules apply to it and to any host function added later:
//!   1. check guest pointers before use;
//!   2. charge the guest fuel for the host's work, *before* doing the work;
//!   3. refuse to start once the call's wall-clock budget is gone, because the epoch clock
//!      cannot interrupt host code.

use ferricage_dapp_sdk::mlp::infer_link_adaptation_large;
use ferricage_dapp_sdk::{LinkAdaptationAction, SlotTelemetry};
use std::time::Instant;

use wasmtime::{Caller, Linker, Trap};

use crate::engine::MarrowError;
use crate::pool::HostState;

/// Status codes returned by the `ferricage_wasi_nn::infer_tensor` hostcall.
pub const WASI_NN_OK: i32 = 0;
pub const WASI_NN_ERR_BOUNDS: i32 = -1;
pub const WASI_NN_ERR_NO_MEM: i32 = -2;
pub const WASI_NN_ERR_BAD_LEN: i32 = -3;

/// Fuel for entering the host at all, including calls that are then refused.
const HOSTCALL_BASE_FUEL: u64 = 500;

/// Fuel for one inference. A plain guest loop burned about 10 fuel per nanosecond on the
/// development laptop and the inference took about 8 us, so equal time is about 80,000.
pub const INFER_TENSOR_FUEL: u64 = 100_000;

/// Take `cost` from the guest's fuel, or stop the guest if it cannot pay or is out of time.
fn charge(caller: &mut Caller<'_, HostState>, cost: u64) -> Result<(), wasmtime::Error> {
    if caller.data().deadline.is_some_and(|d| Instant::now() >= d) {
        return Err(Trap::Interrupt.into());
    }
    // `get_fuel` fails only when metering is off; the time check above still applies then.
    if let Ok(fuel) = caller.get_fuel() {
        match fuel.checked_sub(cost) {
            Some(rest) => caller.set_fuel(rest)?,
            None => {
                caller.set_fuel(0)?;
                return Err(Trap::OutOfFuel.into());
            }
        }
    }
    Ok(())
}

/// Register `ferricage_wasi_nn::infer_tensor(in_ptr, in_len >= 64, out_ptr, out_len >= 32)`.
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
             -> Result<i32, wasmtime::Error> {
                charge(&mut caller, HOSTCALL_BASE_FUEL)?;
                if in_len < 64 || out_len < 32 {
                    return Ok(WASI_NN_ERR_BAD_LEN);
                }
                let mem = match caller.get_export("memory").and_then(|e| e.into_memory()) {
                    Some(m) => m,
                    None => return Ok(WASI_NN_ERR_NO_MEM),
                };
                let mem_size = mem.data_size(&caller);
                let inside = |ptr: u32, len: u32| {
                    (ptr as usize).checked_add(len as usize).is_some_and(|end| end <= mem_size)
                };
                if !inside(in_ptr, in_len) || !inside(out_ptr, out_len) {
                    caller.data_mut().hostcall_rejections += 1;
                    return Ok(WASI_NN_ERR_BOUNDS);
                }
                charge(&mut caller, INFER_TENSOR_FUEL)?;

                let mut in_bytes = [0u8; 64];
                {
                    let data = mem.data(&caller);
                    in_bytes.copy_from_slice(&data[in_ptr as usize..in_ptr as usize + 64]);
                }
                let telemetry = SlotTelemetry::from_bytes(&in_bytes);

                let action = infer_link_adaptation_large(&telemetry);
                let out_bytes: [u8; 32] = {
                    // SAFETY: LinkAdaptationAction is #[repr(C)], 32 bytes, plain numeric fields.
                    unsafe { core::ptr::read(&action as *const LinkAdaptationAction as *const [u8; 32]) }
                };

                let data_mut = mem.data_mut(&mut caller);
                data_mut[out_ptr as usize..out_ptr as usize + 32].copy_from_slice(&out_bytes);

                Ok(WASI_NN_OK)
            },
        )
        .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;
    Ok(())
}
