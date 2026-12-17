//! Real WebAssembly Component Model (`wasm32-wasip2`) AI dApp implementing `wit/ferricage-dapp.wit`.
//!
//! Used to quantitatively benchmark standards-compliant WIT Component Model canonical-ABI
//! lifting/lowering against Ferricage's bare-metal zero-copy `SharedMailbox` ABI.

use ferricage_dapp_sdk::mlp::infer_link_adaptation;
use ferricage_dapp_sdk::SlotTelemetry;

wit_bindgen::generate!({
    path: "../../wit/ferricage-dapp.wit",
    world: "link-adaptation-dapp",
});

struct LinkAdaptationComponent;

impl exports::ferricage::dapp::radio_control::Guest for LinkAdaptationComponent {
    fn infer_slot(
        t: exports::ferricage::dapp::radio_control::SlotTelemetry,
    ) -> exports::ferricage::dapp::radio_control::LinkAction {
        let sdk_tel = SlotTelemetry {
            slot_id: t.slot_id,
            ue_id: t.ue_id,
            cell_id: t.cell_id,
            cqi: t.cqi,
            harq_ack: t.harq_ack,
            ri: t.ri,
            fault_mode: 0,
            sinr_db: t.sinr_db,
            sinr_avg_db: t.sinr_avg_db,
            doppler_hz: t.doppler_hz,
            bler_ewma: t.bler_ewma,
            prb_utilization: t.prb_utilization,
            buffer_occupancy_kb: t.buffer_occupancy_kb,
            prev_mcs: t.prev_mcs,
            prev_beam_idx: t.prev_beam_idx,
            _reserved: [0; 2],
            timestamp_ns: 0,
            _pad: [0; 8],
        };
        let act = infer_link_adaptation(&sdk_tel);
        exports::ferricage::dapp::radio_control::LinkAction {
            slot_id: act.slot_id,
            ue_id: act.ue_id,
            mcs_index: act.mcs_index,
            beam_index: act.beam_index,
            tx_power_offset_db: act.tx_power_offset_db,
            status_flags: act.status_flags,
            expected_bler: act.expected_bler,
            spectral_efficiency: act.spectral_efficiency,
            inference_ops: act.inference_ops,
        }
    }
}

export!(LinkAdaptationComponent);
