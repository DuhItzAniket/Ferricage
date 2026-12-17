//! Standalone `#![no_std]` Benign Link-Adaptation AI dApp (`dapp_link_adapt.wasm`).
//!
//! Exports:
//! - `ferricage_telemetry_ptr() -> u32`
//! - `ferricage_action_ptr() -> u32`
//! - `infer_slot() -> i32`         (Tiny 848-MAC explicit SIMD128 QAT INT8 MLP)
//! - `infer_slot_medium() -> i32`  (Medium 8,000-MAC explicit SIMD128 INT8 MLP)
//! - `infer_slot_large() -> i32`   (Large 28,288-MAC explicit SIMD128 INT8 MLP)
//! - `infer_slot_wasi_nn() -> i32` (Zero-copy bounded hostcall to `ferricage_wasi_nn::infer_tensor`)

#![no_std]

use core::cell::UnsafeCell;
use ferricage_dapp_sdk::mlp;
use ferricage_dapp_sdk::{LinkAdaptationAction, SlotTelemetry, STATUS_VALID};

#[link(wasm_import_module = "ferricage_wasi_nn")]
extern "C" {
    fn infer_tensor(in_ptr: u32, in_len: u32, out_ptr: u32, out_len: u32) -> i32;
}

#[repr(C, align(64))]
struct Mailbox {
    telemetry: SlotTelemetry,
    action: LinkAdaptationAction,
}

struct SyncMailbox(UnsafeCell<Mailbox>);
// SAFETY: Wasm32 linear memory is single-threaded per Wasmtime Store/Instance.
unsafe impl Sync for SyncMailbox {}

static MAILBOX: SyncMailbox = SyncMailbox(UnsafeCell::new(Mailbox {
    telemetry: SlotTelemetry {
        slot_id: 0,
        ue_id: 0,
        cell_id: 0,
        cqi: 0,
        harq_ack: 0,
        ri: 0,
        fault_mode: 0,
        sinr_db: 0.0,
        sinr_avg_db: 0.0,
        doppler_hz: 0.0,
        bler_ewma: 0.0,
        prb_utilization: 0.0,
        buffer_occupancy_kb: 0.0,
        prev_mcs: 0,
        prev_beam_idx: 0,
        _reserved: [0; 2],
        timestamp_ns: 0,
        _pad: [0; 8],
    },
    action: LinkAdaptationAction {
        slot_id: 0,
        ue_id: 0,
        mcs_index: 0,
        beam_index: 0,
        tx_power_offset_db: 0,
        status_flags: 0,
        expected_bler: 0.0,
        spectral_efficiency: 0.0,
        inference_ops: 0,
        _reserved: 0,
    },
}));

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

#[no_mangle]
pub extern "C" fn ferricage_telemetry_ptr() -> u32 {
    // SAFETY: Single-threaded Wasm32 linear memory.
    unsafe { (&(*MAILBOX.0.get()).telemetry as *const SlotTelemetry) as u32 }
}

#[no_mangle]
pub extern "C" fn ferricage_action_ptr() -> u32 {
    // SAFETY: Single-threaded Wasm32 linear memory.
    unsafe { (&(*MAILBOX.0.get()).action as *const LinkAdaptationAction) as u32 }
}

#[no_mangle]
pub extern "C" fn infer_slot() -> i32 {
    // SAFETY: Single-threaded guest execution.
    let mb = unsafe { &mut *MAILBOX.0.get() };
    mb.action = mlp::infer_link_adaptation(&mb.telemetry);
    0
}

#[no_mangle]
pub extern "C" fn infer_slot_medium() -> i32 {
    // SAFETY: Single-threaded guest execution.
    let mb = unsafe { &mut *MAILBOX.0.get() };
    mb.action = mlp::infer_link_adaptation_medium(&mb.telemetry);
    0
}

#[no_mangle]
pub extern "C" fn infer_slot_large() -> i32 {
    // SAFETY: Single-threaded guest execution.
    let mb = unsafe { &mut *MAILBOX.0.get() };
    mb.action = mlp::infer_link_adaptation_large(&mb.telemetry);
    0
}

/// Delegates inference to the host-side `ferricage_wasi_nn::infer_tensor` engine via zero-copy slices.
#[no_mangle]
pub extern "C" fn infer_slot_wasi_nn() -> i32 {
    // SAFETY: Single-threaded guest execution; pointers stay strictly inside MAILBOX.
    let mb = unsafe { &mut *MAILBOX.0.get() };
    let in_ptr = (&mb.telemetry as *const SlotTelemetry) as u32;
    let out_ptr = (&mut mb.action as *mut LinkAdaptationAction) as u32;
    let rc = unsafe { infer_tensor(in_ptr, 64, out_ptr, 32) };
    if rc == 0 {
        mb.action.status_flags |= STATUS_VALID;
    }
    rc
}
