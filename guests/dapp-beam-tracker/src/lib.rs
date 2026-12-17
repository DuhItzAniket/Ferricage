//! Standalone `#![no_std]` Benign mmWave 64-Beam Predictive Tracker dApp (`dapp_beam_tracker.wasm`).

#![no_std]

use core::cell::UnsafeCell;
use ferricage_dapp_sdk::beam_tracker;
use ferricage_dapp_sdk::{LinkAdaptationAction, SlotTelemetry};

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
    mb.action = beam_tracker::infer_beam_tracking(&mb.telemetry);
    0
}
