//! Standards-Compliant WASI-P2 / WebAssembly Component Model Host (`component_host.rs`).
//!
//! Instantiates and invokes `dapp_component.wasm` compiled against `wit/ferricage-dapp.wit`
//! using Wasmtime 51's Component Model canonical ABI (`wasmtime::component::bindgen!`),
//! enabling a direct apples-to-apples latency comparison against Ferricage's bare-metal
//! zero-copy `SharedMailbox` ABI.

use std::path::Path;

use ferricage_dapp_sdk::{LinkAdaptationAction, SlotTelemetry};
use wasmtime::component::{Component, Linker, ResourceTable};
use wasmtime::{Config, Engine, OptLevel, Store};
use wasmtime_wasi::{WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};

use crate::engine::MarrowError;

wasmtime::component::bindgen!({
    path: "../../wit/ferricage-dapp.wit",
    world: "link-adaptation-dapp",
});

struct ComponentHostState {
    wasi: WasiCtx,
    table: ResourceTable,
}

impl WasiView for ComponentHostState {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.wasi,
            table: &mut self.table,
        }
    }
}

/// Pre-instantiated WASI-P2 WIT Component Model host for `link-adaptation-dapp`.
pub struct ComponentHost {
    store: Store<ComponentHostState>,
    bindings: LinkAdaptationDapp,
    fuel_budget: u64,
}

impl ComponentHost {
    /// Compile and instantiate a `wasm32-wasip2` Component Model `.wasm` artifact.
    pub fn from_file(component_path: impl AsRef<Path>, fuel_budget: u64) -> Result<Self, MarrowError> {
        let mut cfg = Config::new();
        cfg.wasm_component_model(true);
        cfg.wasm_simd(true);
        cfg.consume_fuel(true);
        cfg.cranelift_opt_level(OptLevel::Speed);

        let engine = Engine::new(&cfg).map_err(|e| MarrowError::Wasmtime(e.to_string()))?;
        let component = Component::from_file(&engine, component_path)
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;

        let mut linker: Linker<ComponentHostState> = Linker::new(&engine);
        wasmtime_wasi::p2::add_to_linker_sync(&mut linker)
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;

        let state = ComponentHostState {
            wasi: WasiCtxBuilder::new().build(),
            table: ResourceTable::new(),
        };
        let mut store = Store::new(&engine, state);
        store
            .set_fuel(fuel_budget.max(100_000))
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;

        let bindings = LinkAdaptationDapp::instantiate(&mut store, &component, &linker)
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;

        Ok(Self {
            store,
            bindings,
            fuel_budget,
        })
    }

    /// Invoke the WIT `ferricage:dapp/radio-control.infer-slot` canonical ABI entrypoint.
    #[inline]
    pub fn invoke_slot(
        &mut self,
        telemetry: &SlotTelemetry,
    ) -> Result<LinkAdaptationAction, MarrowError> {
        self.store
            .set_fuel(self.fuel_budget)
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;

        let wit_tel = exports::ferricage::dapp::radio_control::SlotTelemetry {
            slot_id: telemetry.slot_id,
            ue_id: telemetry.ue_id,
            cell_id: telemetry.cell_id,
            cqi: telemetry.cqi,
            harq_ack: telemetry.harq_ack,
            ri: telemetry.ri,
            sinr_db: telemetry.sinr_db,
            sinr_avg_db: telemetry.sinr_avg_db,
            doppler_hz: telemetry.doppler_hz,
            bler_ewma: telemetry.bler_ewma,
            prb_utilization: telemetry.prb_utilization,
            buffer_occupancy_kb: telemetry.buffer_occupancy_kb,
            prev_mcs: telemetry.prev_mcs,
            prev_beam_idx: telemetry.prev_beam_idx,
        };

        let act = self
            .bindings
            .ferricage_dapp_radio_control()
            .call_infer_slot(&mut self.store, wit_tel)
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;

        Ok(LinkAdaptationAction {
            slot_id: act.slot_id,
            ue_id: act.ue_id,
            mcs_index: act.mcs_index,
            beam_index: act.beam_index,
            tx_power_offset_db: act.tx_power_offset_db,
            status_flags: act.status_flags,
            expected_bler: act.expected_bler,
            spectral_efficiency: act.spectral_efficiency,
            inference_ops: act.inference_ops,
            _reserved: 0,
        })
    }
}
