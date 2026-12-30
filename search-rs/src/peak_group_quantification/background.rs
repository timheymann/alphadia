//! Fragment intensities as peak area above the off-peak level of the fragment's own trace
//! (`QuantificationParameters.background_subtraction`).
//!
//! Signal under a fragment that does not elute with the peptide compresses ratios. Each fragment row is read over
//! `cycle_center ± background_outer_cycles`, summed over `2 × quant_half_width + 1` cycles around the centre, and the
//! median of the cycles at least `background_inner_cycles` away is subtracted per cycle summed.
//!
//! For scanning-quadrupole data the trace can come from a wider precursor m/z range than the search used
//! (`isolation_margin`), with a baseline along Q1 from the observations just outside it (`isolation_flank`): a peak
//! of such data is a peak in Q1 × retention time and gets a baseline in both.

use numpy::ndarray::{Array2, ArrayView1, Axis};

use super::QuantificationParameters;
use crate::dense_xic_observation::XicExtractor;
use crate::traits::{DIADataTrait, MobilityFilter, ScanFilterOf};

fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f32::total_cmp);
    let m = values.len();
    Some(if m % 2 == 1 {
        values[m / 2]
    } else {
        0.5 * (values[m / 2 - 1] + values[m / 2])
    })
}

/// Sum of `trace` around `center` minus the off-peak level per cycle summed.
///
/// The cycles within `half_width` of `center` count fully and the next one on each side with the remaining fraction
/// (weight of a cycle at distance d = `half_width` + 1 − d, limited to 0..1), so the range is 2 × `half_width` + 1
/// cycles wide and follows a peak width continuously. The off-peak level is the median of the cycles at least `inner`
/// away from `center`; without such a cycle nothing is subtracted. The result can be negative.
pub fn background_subtracted_sum(
    trace: ArrayView1<f32>,
    center: usize,
    half_width: f32,
    inner: usize,
) -> f32 {
    let mut peak = 0.0f32;
    let mut weight = 0.0f32;
    let mut off: Vec<f32> = Vec::with_capacity(trace.len());
    for (i, &v) in trace.iter().enumerate() {
        let d = i.abs_diff(center);
        let w = (half_width + 1.0 - d as f32).clamp(0.0, 1.0);
        peak += w * v;
        weight += w;
        if d >= inner {
            off.push(v);
        }
    }
    peak - weight * median(&mut off).unwrap_or(0.0)
}

/// The level per observation that is subtracted as the Q1 baseline: the lower of the two flanks, never negative.
/// The lower one, because a neighbouring precursor that shares the fragment sits on one side only. A missing side
/// (end of the Q1 range) leaves the other; without any flank nothing is subtracted.
pub fn q1_baseline_per_step(lower: Option<f32>, upper: Option<f32>) -> f32 {
    match (lower, upper) {
        (Some(a), Some(b)) => a.min(b).max(0.0),
        (Some(a), None) | (None, Some(a)) => a.max(0.0),
        (None, None) => 0.0,
    }
}

/// Full width at half maximum of the peak of `trace` near `center`, in cycles. The baseline is the median of the
/// whole trace, the apex the highest cycle within `center ± search`, and both half-maximum crossings are interpolated
/// linearly. 0 when it cannot be measured: no signal above the baseline, or a flank that does not fall to half
/// maximum within the trace (the width would be a lower bound, not a measurement).
pub fn fwhm_cycles(trace: &[f32], center: usize, search: usize) -> f32 {
    if trace.len() < 3 || center >= trace.len() {
        return 0.0;
    }
    let base = median(&mut trace.to_vec()).unwrap_or(0.0);
    let lo = center.saturating_sub(search);
    let hi = (center + search + 1).min(trace.len());
    // the first of equal maxima
    let apex = (lo..hi).fold(lo, |apex, i| if trace[i] > trace[apex] { i } else { apex });
    let height = trace[apex] - base;
    if height <= 0.0 {
        return 0.0;
    }
    let half = base + 0.5 * height;
    // distance from the apex to the half-maximum crossing, walking `step` cycles at a time
    let crossing = |step: isize| -> Option<f32> {
        let mut i = apex as isize;
        loop {
            let next = i + step;
            if next < 0 || next as usize >= trace.len() {
                return None;
            }
            let (above, below) = (trace[i as usize], trace[next as usize]);
            if below <= half {
                let fraction = if above > below {
                    (above - half) / (above - below)
                } else {
                    0.0
                };
                return Some((i - apex as isize).unsigned_abs() as f32 + fraction);
            }
            i = next;
        }
    };
    match (crossing(-1), crossing(1)) {
        (Some(left), Some(right)) => left + right,
        _ => 0.0,
    }
}

/// The cycles `center ± outer` within the run, and the position of `center` in them.
fn trace_cycles(center: usize, outer: usize, num_cycles: usize) -> (usize, usize, usize) {
    let start = center.saturating_sub(outer);
    (start, (center + outer + 1).min(num_cycles), center - start)
}

fn traces<T: DIADataTrait>(
    dia_data: &T,
    observations: Vec<(usize, ScanFilterOf<T>)>,
    (start, stop): (usize, usize),
    tolerance: f32,
    row_mz: &[f32],
) -> Array2<f32> {
    let mut xic = Array2::zeros((row_mz.len(), stop - start));
    XicExtractor::for_observations(dia_data, observations, start, stop, tolerance)
        .fill_rows(&mut xic, row_mz.iter().copied().enumerate());
    xic
}

/// The background-subtracted intensity of each fragment row (`row_mz`) of a precursor at `cycle_center`.
///
/// A row without signal in the search (`seen` ≤ 0) stays 0, so the set of quantified fragments does not depend on
/// the ranges of the intensity.
pub(super) fn net_intensities<T: DIADataTrait>(
    params: &QuantificationParameters,
    dia_data: &T,
    precursor_mz: f32,
    mobility: MobilityFilter,
    row_mz: &[f32],
    seen: ArrayView1<f32>,
    cycle_center: usize,
) -> Vec<f32> {
    let tolerance = params.intensity_tolerance();
    let (start, stop, center) = trace_cycles(
        cycle_center,
        params.background_outer_cycles,
        dia_data.rt_index().rt.len(),
    );
    let net = |row: ArrayView1<f32>| {
        background_subtracted_sum(
            row,
            center,
            params.quant_half_width,
            params.background_inner_cycles,
        )
    };
    let margin = params.isolation_margin.max(0.0);
    let (box_lower, box_upper) = (precursor_mz - margin, precursor_mz + margin);
    let observations = if margin > 0.0 {
        dia_data.select_observations_in_range(box_lower, box_upper, mobility)
    } else {
        dia_data.select_observations(precursor_mz, mobility)
    };
    let in_box: Vec<usize> = observations.iter().map(|(index, _)| *index).collect();
    let flank = params.isolation_flank;
    // net signal per observation of each row in the flank between `lower` and `upper`, None without observations
    let flank_level = |lower: f32, upper: f32| -> Option<Vec<f32>> {
        let observations: Vec<_> = dia_data
            .select_observations_in_range(lower, upper, mobility)
            .into_iter()
            .filter(|(index, _)| !in_box.contains(index))
            .collect();
        let count = observations.len();
        (count > 0).then(|| {
            traces(dia_data, observations, (start, stop), tolerance, row_mz)
                .axis_iter(Axis(0))
                .map(|row| net(row) / count as f32)
                .collect()
        })
    };
    let (lower, upper) = if flank > 0.0 {
        (
            flank_level(box_lower - flank, box_lower),
            flank_level(box_upper, box_upper + flank),
        )
    } else {
        (None, None)
    };
    let level = |side: &Option<Vec<f32>>, row: usize| side.as_ref().map(|levels| levels[row]);
    traces(dia_data, observations, (start, stop), tolerance, row_mz)
        .axis_iter(Axis(0))
        .zip(seen.iter())
        .enumerate()
        .map(|(row, (trace, &seen))| {
            if seen <= 0.0 {
                return 0.0;
            }
            net(trace)
                - in_box.len() as f32 * q1_baseline_per_step(level(&lower, row), level(&upper, row))
        })
        .collect()
}

/// Elution peak width (FWHM in cycles) of a candidate at `cycle_center` from its fragment traces, summed over the
/// fragments, within `cycle_center ± background_outer_cycles` (see `fwhm_cycles`). 0 = not measurable.
pub(super) fn elution_fwhm<T: DIADataTrait>(
    params: &QuantificationParameters,
    dia_data: &T,
    precursor_mz: f32,
    mobility: MobilityFilter,
    fragment_mz: &[f32],
    cycle_center: usize,
) -> f32 {
    let num_cycles = dia_data.rt_index().rt.len();
    if cycle_center >= num_cycles {
        return 0.0;
    }
    let (start, stop, center) =
        trace_cycles(cycle_center, params.background_outer_cycles, num_cycles);
    let summed = traces(
        dia_data,
        dia_data.select_observations(precursor_mz, mobility),
        (start, stop),
        params.intensity_tolerance(),
        fragment_mz,
    )
    .sum_axis(Axis(0));
    fwhm_cycles(summed.as_slice().unwrap_or(&[]), center, 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::ndarray::arr1;

    #[test]
    fn sum_subtracts_the_off_peak_median_per_cycle_summed() {
        // a peak of 10 + 20 + 10 on a level of 2, off-peak from 3 cycles away
        let trace = arr1(&[2.0f32, 2.0, 2.0, 12.0, 22.0, 12.0, 2.0, 2.0, 2.0]);
        assert!((background_subtracted_sum(trace.view(), 4, 1.0, 3) - 40.0).abs() < 1e-5);
        // a half width of 0.5: the edge cycles count half
        assert!((background_subtracted_sum(trace.view(), 4, 0.5, 3) - 30.0).abs() < 1e-5);
    }

    #[test]
    fn sum_without_off_peak_cycles_subtracts_nothing() {
        let trace = arr1(&[1.0f32, 5.0, 1.0]);
        assert_eq!(background_subtracted_sum(trace.view(), 1, 1.0, 5), 7.0);
    }

    #[test]
    fn q1_baseline_is_the_lower_flank_and_never_negative() {
        assert_eq!(q1_baseline_per_step(Some(3.0), Some(1.0)), 1.0);
        assert_eq!(q1_baseline_per_step(Some(-2.0), Some(1.0)), 0.0);
        assert_eq!(q1_baseline_per_step(None, Some(4.0)), 4.0);
        assert_eq!(q1_baseline_per_step(None, None), 0.0);
    }

    #[test]
    fn fwhm_is_interpolated_between_cycles() {
        // triangle of height 8 on a baseline of 0: half maximum 4, crossed 1 cycle from the apex on each side
        let trace = [0.0f32, 0.0, 0.0, 4.0, 8.0, 4.0, 0.0, 0.0, 0.0];
        assert!((fwhm_cycles(&trace, 4, 2) - 2.0).abs() < 1e-5);
    }

    #[test]
    fn fwhm_is_zero_when_a_flank_does_not_fall_to_half_maximum() {
        let trace = [0.0f32, 0.0, 0.0, 0.0, 0.0, 2.0, 6.0, 8.0];
        assert_eq!(fwhm_cycles(&trace, 7, 2), 0.0);
        assert_eq!(fwhm_cycles(&[0.0f32; 9], 4, 2), 0.0);
    }
}
