//! Ferricage dApp SDK — Zero-Copy `#![no_std]` ABI & Reference INT8 Link-Adaptation Guest.
//!
//! Shared between the host DU runtime (`marrow-wasm` / `quell-du`) and sandboxed
//! WebAssembly AI dApps compiled to `wasm32-unknown-unknown`.

#![cfg_attr(target_arch = "wasm32", no_std)]

pub mod beam_tracker;
pub mod mlp;
pub mod weights;

/// Magic header for binary channel trace files exported by `sionna_env/generate_traces.py`.
pub const TRACE_MAGIC: [u8; 8] = *b"FERRICAG";
pub const TRACE_VERSION: u32 = 1;

/// Action status flags.
pub const STATUS_VALID: u8 = 0x01;
pub const STATUS_FALLBACK_SAFE_MODE: u8 = 0x02;

/// Fault-injection modes embedded in `SlotTelemetry::fault_mode` for
/// quantitative evaluation of QuellDU's fault containment and recovery time.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultMode {
    /// Normal deterministic AI inference.
    None = 0,
    /// Rogue infinite loop (must be terminated by Wasmtime fuel/epoch budget).
    InfiniteLoop = 1,
    /// Out-of-bounds memory trap / unreachable panic inside guest dApp.
    OutOfBoundsPanic = 2,
    /// Attempted unbounded linear memory growth (must be rejected by Wasm memory limits).
    MemoryExhaustion = 3,
}

/// Model complexity tier for scaling evaluation (Tiny=848 MACs, Medium=8k MACs, Large=28k MACs).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelScale {
    Tiny = 0,
    Medium = 1,
    Large = 2,
}

impl FaultMode {
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => FaultMode::InfiniteLoop,
            2 => FaultMode::OutOfBoundsPanic,
            3 => FaultMode::MemoryExhaustion,
            _ => FaultMode::None,
        }
    }
}

/// Binary file header for Sionna-generated 6G channel traces.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TraceHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub num_slots: u32,
    pub num_ues: u32,
    pub tti_us: u32,
    pub channel_model: u32,
    pub _reserved: u32,
}

/// Per-TTI, per-UE RAN telemetry written zero-copy into Wasm linear memory by QuellDU.
/// Cache-line sized (64 bytes) for lock-free ring buffer transfer and aligned DMA/SHM access.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SlotTelemetry {
    pub slot_id: u64,
    pub ue_id: u32,
    pub cell_id: u32,
    pub cqi: u8,
    pub harq_ack: u8,
    pub ri: u8,
    pub fault_mode: u8,
    pub sinr_db: f32,
    pub sinr_avg_db: f32,
    pub doppler_hz: f32,
    pub bler_ewma: f32,
    pub prb_utilization: f32,
    pub buffer_occupancy_kb: f32,
    pub prev_mcs: u8,
    pub prev_beam_idx: u8,
    pub _reserved: [u8; 2],
    pub timestamp_ns: u64,
    pub _pad: [u8; 8],
}

/// Real-time link-adaptation & beam-management actuation output read zero-copy from Wasm memory.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LinkAdaptationAction {
    pub slot_id: u64,
    pub ue_id: u32,
    pub mcs_index: u8,
    pub beam_index: u8,
    pub tx_power_offset_db: i8,
    pub status_flags: u8,
    pub expected_bler: f32,
    pub spectral_efficiency: f32,
    pub inference_ops: u32,
    pub _reserved: u32,
}

// Compile-time ABI layout invariants shared between host and Wasm guest.
const _: () = assert!(core::mem::size_of::<TraceHeader>() == 32);
const _: () = assert!(core::mem::size_of::<SlotTelemetry>() == 64);
const _: () = assert!(core::mem::size_of::<LinkAdaptationAction>() == 32);

impl Default for SlotTelemetry {
    fn default() -> Self {
        Self {
            slot_id: 0,
            ue_id: 0,
            cell_id: 0,
            cqi: 7,
            harq_ack: 1,
            ri: 1,
            fault_mode: FaultMode::None as u8,
            sinr_db: 12.0,
            sinr_avg_db: 12.0,
            doppler_hz: 50.0,
            bler_ewma: 0.05,
            prb_utilization: 0.5,
            buffer_occupancy_kb: 32.0,
            prev_mcs: 12,
            prev_beam_idx: 0,
            _reserved: [0; 2],
            timestamp_ns: 0,
            _pad: [0; 8],
        }
    }
}

impl Default for LinkAdaptationAction {
    fn default() -> Self {
        Self {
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
        }
    }
}

impl SlotTelemetry {
    /// Zero-copy view as a 64-byte slice for writing directly into Wasm linear memory.
    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8; 64] {
        // SAFETY: SlotTelemetry is #[repr(C)], 64 bytes, and contains only plain numeric fields.
        unsafe { &*(self as *const Self as *const [u8; 64]) }
    }

    /// Reconstruct from a 64-byte buffer (e.g., Sionna binary trace file).
    #[inline(always)]
    pub fn from_bytes(bytes: &[u8; 64]) -> Self {
        // SAFETY: All bit patterns are valid for the primitive fields; #[repr(C)] layout matches.
        unsafe { core::ptr::read_unaligned(bytes.as_ptr() as *const Self) }
    }
}

impl LinkAdaptationAction {
    /// Reconstruct from a 32-byte slice read out of Wasm linear memory.
    #[inline(always)]
    pub fn from_bytes(bytes: &[u8; 32]) -> Self {
        // SAFETY: LinkAdaptationAction is #[repr(C)], 32 bytes, plain numeric fields.
        unsafe { core::ptr::read_unaligned(bytes.as_ptr() as *const Self) }
    }

    /// Deterministic safe-mode fallback action emitted by QuellDU if a sandboxed dApp traps.
    #[inline(always)]
    pub fn safe_fallback(telemetry: &SlotTelemetry) -> Self {
        // Conservative 3GPP fallback MCS derived purely from CQI with backoff margin.
        let safe_mcs = telemetry.cqi.saturating_sub(2).min(12);
        Self {
            slot_id: telemetry.slot_id,
            ue_id: telemetry.ue_id,
            mcs_index: safe_mcs,
            beam_index: telemetry.prev_beam_idx & 63,
            tx_power_offset_db: 0,
            status_flags: STATUS_VALID | STATUS_FALLBACK_SAFE_MODE,
            expected_bler: 0.05,
            spectral_efficiency: weights::MCS_SPECTRAL_EFFICIENCY[safe_mcs as usize],
            inference_ops: 0,
            _reserved: 0,
        }
    }
}



#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_abi_sizes_and_roundtrip() {
        assert_eq!(core::mem::size_of::<TraceHeader>(), 32);
        assert_eq!(core::mem::size_of::<SlotTelemetry>(), 64);
        assert_eq!(core::mem::size_of::<LinkAdaptationAction>(), 32);

        let t = SlotTelemetry {
            slot_id: 42,
            ue_id: 7,
            sinr_db: 18.5,
            cqi: 12,
            ..Default::default()
        };
        let decoded = SlotTelemetry::from_bytes(t.as_bytes());
        assert_eq!(decoded.slot_id, 42);
        assert_eq!(decoded.ue_id, 7);
        assert_eq!(decoded.cqi, 12);
    }

    #[test]
    fn test_int8_mlp_monotonic_mcs() {
        let low_sinr = SlotTelemetry {
            sinr_db: -4.0,
            sinr_avg_db: -4.0,
            cqi: 2,
            harq_ack: 0,
            bler_ewma: 0.25,
            ..Default::default()
        };
        let high_sinr = SlotTelemetry {
            sinr_db: 24.0,
            sinr_avg_db: 24.0,
            cqi: 15,
            harq_ack: 1,
            bler_ewma: 0.01,
            ..Default::default()
        };
        let a_low = mlp::infer_link_adaptation(&low_sinr);
        let a_high = mlp::infer_link_adaptation(&high_sinr);
        assert!(
            a_high.mcs_index > a_low.mcs_index,
            "Expected higher MCS at 24 dB ({}) than -4 dB ({})",
            a_high.mcs_index,
            a_low.mcs_index
        );
        assert!(a_high.mcs_index <= 28);
        assert_eq!(a_high.status_flags, STATUS_VALID);
    }

    #[test]
    fn test_mmwave_beam_tracker() {
        let t = SlotTelemetry {
            sinr_db: 16.0,
            sinr_avg_db: 16.0,
            prev_beam_idx: 24,
            cqi: 11,
            harq_ack: 1,
            ..Default::default()
        };
        let a = beam_tracker::infer_beam_tracking(&t);
        assert!(a.beam_index < 64);
        assert_eq!(a.status_flags, STATUS_VALID);
    }
}
