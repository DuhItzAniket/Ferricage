//! Host-side checks on everything a guest answers.
//!
//! A sandbox stops a guest from breaking memory. It does not stop a guest from returning a
//! harmful number. These checks run in the host, outside the guest's reach, on every call.
//! They cannot tell whether an in-range answer is a *good* decision.

use ferricage_dapp_sdk::weights::MCS_SPECTRAL_EFFICIENCY;
use ferricage_dapp_sdk::{LinkAdaptationAction, SlotTelemetry, MAX_MCS, STATUS_VALID};

/// Allowed range of each field of a guest's answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputLimits {
    pub max_mcs: u8,
    pub max_beam: u8,
    pub min_tx_power_offset_db: i8,
    pub max_tx_power_offset_db: i8,
}

impl Default for OutputLimits {
    fn default() -> Self {
        Self {
            max_mcs: MAX_MCS,
            max_beam: 63,
            min_tx_power_offset_db: -3,
            max_tx_power_offset_db: 3,
        }
    }
}

/// Why the host refused a guest's answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputError {
    /// The guest reported failure.
    ReturnCode(i32),
    /// The answer is for another slot.
    WrongSlot,
    /// The answer is for another tenant's UE.
    WrongUe,
    McsOutOfRange(u8),
    BeamOutOfRange(u8),
    PowerOutOfRange(i8),
    /// Anything but "valid"; in particular a guest may not claim to be the host fallback.
    BadStatus(u8),
    /// The predicted block error rate is NaN, infinite or outside 0..=1.
    BadBler,
}

/// Check one answer against the limits and against what the host asked.
///
/// On success the fields that the host can work out itself are replaced by the host's own
/// values, so a guest cannot misreport them.
#[inline]
pub fn validate_output(
    return_code: i32,
    action: &LinkAdaptationAction,
    asked: &SlotTelemetry,
    limits: &OutputLimits,
) -> Result<LinkAdaptationAction, OutputError> {
    if return_code != 0 {
        return Err(OutputError::ReturnCode(return_code));
    }
    if action.slot_id != asked.slot_id {
        return Err(OutputError::WrongSlot);
    }
    if action.ue_id != asked.ue_id {
        return Err(OutputError::WrongUe);
    }
    // The table lookup below also bounds `max_mcs` if someone configures it too high.
    let spectral_efficiency = match MCS_SPECTRAL_EFFICIENCY.get(action.mcs_index as usize) {
        Some(se) if action.mcs_index <= limits.max_mcs => *se,
        _ => return Err(OutputError::McsOutOfRange(action.mcs_index)),
    };
    if action.beam_index > limits.max_beam {
        return Err(OutputError::BeamOutOfRange(action.beam_index));
    }
    let power = action.tx_power_offset_db;
    if power < limits.min_tx_power_offset_db || power > limits.max_tx_power_offset_db {
        return Err(OutputError::PowerOutOfRange(power));
    }
    if action.status_flags != STATUS_VALID {
        return Err(OutputError::BadStatus(action.status_flags));
    }
    // NaN fails this range test too.
    if !(0.0..=1.0).contains(&action.expected_bler) {
        return Err(OutputError::BadBler);
    }
    Ok(LinkAdaptationAction { spectral_efficiency, _reserved: 0, ..*action })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn good() -> (LinkAdaptationAction, SlotTelemetry) {
        let t = SlotTelemetry { slot_id: 9, ue_id: 4, ..Default::default() };
        let a = LinkAdaptationAction {
            slot_id: 9,
            ue_id: 4,
            mcs_index: 27,
            beam_index: 63,
            tx_power_offset_db: -3,
            status_flags: STATUS_VALID,
            expected_bler: 0.1,
            ..Default::default()
        };
        (a, t)
    }

    fn check(a: LinkAdaptationAction) -> Result<LinkAdaptationAction, OutputError> {
        validate_output(0, &a, &good().1, &OutputLimits::default())
    }

    #[test]
    fn accepts_the_edges_and_recomputes_spectral_efficiency() {
        let (mut a, _) = good();
        a.spectral_efficiency = f32::NAN;
        let ok = check(a).expect("edge values are legal");
        assert_eq!(ok.spectral_efficiency, MCS_SPECTRAL_EFFICIENCY[27]);
    }

    #[test]
    fn refuses_each_bad_field() {
        let (a, t) = good();
        let l = OutputLimits::default();
        assert_eq!(validate_output(-1, &a, &t, &l).unwrap_err(), OutputError::ReturnCode(-1));
        assert_eq!(check(LinkAdaptationAction { slot_id: 8, ..a }).unwrap_err(), OutputError::WrongSlot);
        assert_eq!(check(LinkAdaptationAction { ue_id: 5, ..a }).unwrap_err(), OutputError::WrongUe);
        for mcs in [28, 29, 255] {
            assert_eq!(
                check(LinkAdaptationAction { mcs_index: mcs, ..a }).unwrap_err(),
                OutputError::McsOutOfRange(mcs)
            );
        }
        assert_eq!(check(LinkAdaptationAction { beam_index: 64, ..a }).unwrap_err(), OutputError::BeamOutOfRange(64));
        for p in [-128, -4, 4, 127] {
            assert_eq!(
                check(LinkAdaptationAction { tx_power_offset_db: p, ..a }).unwrap_err(),
                OutputError::PowerOutOfRange(p)
            );
        }
        for s in [0, 2, 3, 255] {
            assert_eq!(check(LinkAdaptationAction { status_flags: s, ..a }).unwrap_err(), OutputError::BadStatus(s));
        }
        for b in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
            assert_eq!(check(LinkAdaptationAction { expected_bler: b, ..a }).unwrap_err(), OutputError::BadBler);
        }
    }

    #[test]
    fn a_limit_above_the_table_cannot_cause_a_panic() {
        let (a, t) = good();
        let l = OutputLimits { max_mcs: 255, ..Default::default() };
        let a = LinkAdaptationAction { mcs_index: 200, ..a };
        assert_eq!(validate_output(0, &a, &t, &l).unwrap_err(), OutputError::McsOutOfRange(200));
    }
}
