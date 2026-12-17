//! WebAssembly binary SIMD128 instruction verifier using `wasmparser`.
//!
//! Mathematically verifies that compiled guest `.wasm` modules genuinely emit
//! explicit WebAssembly SIMD128 (`v128`) vector opcodes (e.g., `v128.load`,
//! `i32x4.dot_i16x8_s`, `i16x8.extend_low_i8x16_s`) rather than falling back to scalar loops.

use std::path::Path;

use wasmparser::{Operator, Parser, Payload};

use crate::engine::MarrowError;

/// Summary of SIMD128 vector instructions discovered in a `.wasm` binary.
#[derive(Debug, Clone, Copy, Default)]
pub struct SimdVerificationReport {
    pub total_simd_ops: usize,
    pub v128_loads: usize,
    pub i32x4_dot_i16x8_ops: usize,
    pub i16x8_extend_i8x16_ops: usize,
}

/// Inspect a compiled `.wasm` file on disk and count emitted Wasm SIMD128 instructions.
pub fn verify_wasm_simd128(wasm_path: impl AsRef<Path>) -> Result<SimdVerificationReport, MarrowError> {
    let bytes = std::fs::read(wasm_path)?;
    verify_wasm_bytes_simd128(&bytes)
}

/// Inspect raw `.wasm` bytecode and count emitted Wasm SIMD128 instructions.
pub fn verify_wasm_bytes_simd128(wasm_bytes: &[u8]) -> Result<SimdVerificationReport, MarrowError> {
    let mut report = SimdVerificationReport::default();
    let parser = Parser::new(0);

    for payload in parser.parse_all(wasm_bytes) {
        let payload = payload.map_err(|e| MarrowError::Wasmtime(format!("wasmparser: {e}")))?;
        if let Payload::CodeSectionEntry(body) = payload {
            let mut reader = body
                .get_operators_reader()
                .map_err(|e| MarrowError::Wasmtime(format!("wasmparser ops: {e}")))?;
            while !reader.eof() {
                let op = reader
                    .read()
                    .map_err(|e| MarrowError::Wasmtime(format!("wasmparser op: {e}")))?;
                match op {
                    Operator::V128Load { .. } => {
                        report.total_simd_ops += 1;
                        report.v128_loads += 1;
                    }
                    Operator::I32x4DotI16x8S => {
                        report.total_simd_ops += 1;
                        report.i32x4_dot_i16x8_ops += 1;
                    }
                    Operator::I16x8ExtendLowI8x16S | Operator::I16x8ExtendHighI8x16S => {
                        report.total_simd_ops += 1;
                        report.i16x8_extend_i8x16_ops += 1;
                    }
                    Operator::I32x4Add
                    | Operator::I32x4ExtractLane { .. }
                    | Operator::V128Const { .. }
                    | Operator::I16x8ReplaceLane { .. }
                    | Operator::I8x16Splat
                    | Operator::I16x8Splat
                    | Operator::I32x4Splat => {
                        report.total_simd_ops += 1;
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(report)
}
