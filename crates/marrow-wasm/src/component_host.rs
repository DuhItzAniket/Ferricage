//! Host for a component-model guest (`dapp_component.wasm`, interface in `wit/ferricage-dapp.wit`).
//!
//! It has the same limits and output checks as the pool, but one instance and no spares: after a
//! trap the component cannot be called again and a new host must be created.

use std::path::Path;

use ferricage_dapp_sdk::{LinkAdaptationAction, SlotTelemetry};
use wasmtime::component::{Component, Linker, ResourceTable};
use wasmtime::{Config, Engine, OptLevel, Store, StoreLimits, StoreLimitsBuilder};
use wasmtime_wasi::{WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};

use crate::config::MarrowConfig;
use crate::engine::MarrowError;
use crate::epoch::EpochTicker;
use crate::validate::{validate_output, OutputLimits};

wasmtime::component::bindgen!({
    path: "../../wit/ferricage-dapp.wit",
    world: "link-adaptation-dapp",
});

/// A `wasm32-wasip2` guest carries a small libc and needs more than the 256 KiB of a bare guest.
const COMPONENT_MEMORY_BYTES: usize = 2 * 1024 * 1024;

struct ComponentHostState {
    wasi: WasiCtx,
    table: ResourceTable,
    limits: StoreLimits,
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
    epoch_deadline_ticks: u64,
    output_limits: OutputLimits,
    _ticker: EpochTicker,
}

impl ComponentHost {
    /// Compile and instantiate a `wasm32-wasip2` component with the limits in `limits`.
    pub fn from_file(component_path: impl AsRef<Path>, limits: &MarrowConfig) -> Result<Self, MarrowError> {
        let mut cfg = Config::new();
        cfg.wasm_component_model(true);
        cfg.wasm_simd(true);
        cfg.consume_fuel(true);
        cfg.epoch_interruption(true);
        cfg.cranelift_opt_level(OptLevel::Speed);

        let engine = Engine::new(&cfg).map_err(|e| MarrowError::Wasmtime(e.to_string()))?;
        let ticker = EpochTicker::start(engine.clone(), limits.epoch_tick_us)?;
        let component = Component::from_file(&engine, component_path)
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;

        let mut linker: Linker<ComponentHostState> = Linker::new(&engine);
        wasmtime_wasi::p2::add_to_linker_sync(&mut linker)
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;

        let state = ComponentHostState {
            wasi: WasiCtxBuilder::new().build(),
            table: ResourceTable::new(),
            limits: StoreLimitsBuilder::new().memory_size(COMPONENT_MEMORY_BYTES).build(),
        };
        let mut store = Store::new(&engine, state);
        store.limiter(|s| &mut s.limits);
        // Instantiation runs the guest's libc start-up code; give it 5 ms.
        store.set_epoch_deadline(100);
        store
            .set_fuel(limits.fuel_budget.max(100_000))
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;

        let bindings = LinkAdaptationDapp::instantiate(&mut store, &component, &linker)
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;

        Ok(Self {
            store,
            bindings,
            fuel_budget: limits.fuel_budget,
            epoch_deadline_ticks: limits.epoch_deadline_ticks,
            output_limits: limits.output_limits,
            _ticker: ticker,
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
        self.store.set_epoch_deadline(self.epoch_deadline_ticks);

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

        let answer = LinkAdaptationAction {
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
        };
        validate_output(0, &answer, telemetry, &self.output_limits).map_err(MarrowError::InvalidOutput)
    }
}
