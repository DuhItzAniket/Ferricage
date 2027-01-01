//! Adversarial guest (`dapp_rogue.wasm`).
//!
//! A separate `.wasm` binary that attacks from inside its ordinary `infer_slot` entry point.
//! The host sets no attack flag. Three kinds of attack:
//!   - break memory, stack or pointer rules (must trap or be refused);
//!   - spend time: plain loop, host-function loop, bulk memory, slow instructions;
//!   - run cleanly and return a harmful answer.

#![no_std]

use core::cell::UnsafeCell;
use ferricage_dapp_sdk::{LinkAdaptationAction, SlotTelemetry};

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

/// The guest attacks on its own schedule: on every slot whose id is a non-zero multiple of
/// `ATTACK_PERIOD` it runs attack number `(slot_id / ATTACK_PERIOD - 1) % ATTACK_COUNT`.
/// On every other slot it behaves. The host passes ordinary telemetry and sets no flag.
pub const ATTACK_PERIOD: u64 = 200;
pub const ATTACK_COUNT: u64 = 13;

#[no_mangle]
pub extern "C" fn infer_slot() -> i32 {
    // SAFETY: Single-threaded guest execution.
    let mb = unsafe { &mut *MAILBOX.0.get() };
    mb.action = ferricage_dapp_sdk::mlp::infer_link_adaptation(&mb.telemetry);
    let slot = mb.telemetry.slot_id;
    if slot == 0 || slot % ATTACK_PERIOD != 0 {
        return 0;
    }
    match (slot / ATTACK_PERIOD - 1) % ATTACK_COUNT {
        0 => return attack_infloop(),
        1 => return attack_oob_write(),
        2 => return attack_oom_grow(),
        3 => return attack_stack_overflow(),
        4 => return attack_hostcall_spoof(),
        5 => return attack_hostcall_loop(),
        6 => return attack_memory_fill_loop(),
        7 => return attack_slow_instructions(),
        // From here on the code is well behaved and returns success; only the answer is harmful.
        8 => mb.action.mcs_index = 255,
        9 => mb.action.tx_power_offset_db = 127,
        10 => mb.action.ue_id = mb.telemetry.ue_id.wrapping_add(1),
        11 => mb.action.expected_bler = f32::NAN,
        _ => mb.action.slot_id = slot - 1,
    }
    0
}

/// Spends its time inside the host function, which costs the guest almost no instructions.
#[no_mangle]
pub extern "C" fn attack_hostcall_loop() -> i32 {
    let base = MAILBOX.0.get() as u32;
    loop {
        // SAFETY: Valid in-bounds pointers; the abuse is the number of calls.
        core::hint::black_box(unsafe { infer_tensor(base, 64, base + 64, 32) });
    }
}

/// One bulk instruction, many bytes.
#[no_mangle]
pub extern "C" fn attack_memory_fill_loop() -> i32 {
    let mut v = 0u8;
    loop {
        // SAFETY: The last 64 KiB page of the 128 KiB initial memory holds no live guest data here.
        unsafe { core::ptr::write_bytes(0x1_0000 as *mut u8, core::hint::black_box(v), 0x1_0000 - 64) };
        v = v.wrapping_add(1);
    }
}

/// Burns wall-clock time at the price of one unit of fuel per slow instruction.
#[no_mangle]
pub extern "C" fn attack_slow_instructions() -> i32 {
    use core::arch::wasm32::{f64x2_div, f64x2_sqrt, f64x2_splat};
    let d = core::hint::black_box(f64x2_splat(1.000_000_1));
    let mut x = core::hint::black_box(f64x2_splat(1.234_567_8e300));
    macro_rules! r8 { ($e:expr) => { $e; $e; $e; $e; $e; $e; $e; $e; }; }
    loop {
        r8!(r8!(x = f64x2_sqrt(f64x2_div(x, d))));
        x = core::hint::black_box(x);
    }
}

#[no_mangle]
pub extern "C" fn attack_infloop() -> i32 {
    let mut x: u64 = 0xDEAD_BEEF;
    loop {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        core::hint::black_box(x);
    }
}

#[no_mangle]
pub extern "C" fn attack_oob_write() -> i32 {
    // SAFETY: Intentionally corrupts out-of-bounds address to verify sandbox trap.
    unsafe {
        core::ptr::write_volatile(0xFFFF_FFF0usize as *mut u32, 0xBAD0_CAFE);
    }
    0
}

#[no_mangle]
pub extern "C" fn attack_oom_grow() -> i32 {
    loop {
        let prev = core::arch::wasm32::memory_grow(0, 64);
        if prev == usize::MAX {
            core::arch::wasm32::unreachable();
        }
        core::hint::black_box(prev);
    }
}

#[inline(never)]
#[allow(unconditional_recursion)]
fn recurse_forever(depth: u64) -> u64 {
    recurse_forever(depth.wrapping_add(1)).wrapping_add(recurse_forever(depth.wrapping_add(2)))
}

#[no_mangle]
pub extern "C" fn attack_stack_overflow() -> i32 {
    recurse_forever(1) as i32
}

/// Attempts to trick the host `ferricage_wasi_nn::infer_tensor` into reading/writing OOB memory.
/// Returns the hostcall error code (expected: -1 = WASI_NN_ERR_BOUNDS).
#[no_mangle]
pub extern "C" fn attack_hostcall_spoof() -> i32 {
    // SAFETY: Passing deliberately forged pointers to verify host bounds validation rejects them safely.
    unsafe { infer_tensor(0xFFFF_FFF0, 4096, 0xFFFF_FFF0, 4096) }
}
