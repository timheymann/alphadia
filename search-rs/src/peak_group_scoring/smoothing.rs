//! Optional smoothing of the fragment XICs for the fragment correlations of the scoring.
//!
//! On a fast scanning acquisition (cycle about a third of the elution width) a fragment XIC of a weak precursor holds
//! a few ions per cycle, and the correlation of the raw traces is dominated by counting noise. With
//! `ScoringParameters.smooth_fwhm_rt` (the elution peak width of the run in seconds) every XIC is smoothed along the
//! cycles with a Gaussian of that width before it is normalized and correlated. The kernel is cut at the edges of the
//! candidate's cycle range and renormalized there.
//!
//! Only the fragment correlations read the smoothed traces. Profiles, intensities, mass errors, the apex, candidate
//! selection and the quantification read the raw ones.

use numpy::ndarray::{Array2, Axis};

use super::utils::{correlation_axis_0, median_axis_0, normalize_profiles};

const FWHM_PER_SIGMA: f32 = 2.354_82;
/// the kernel reaches this many sigma each way
const REACH_SIGMA: f32 = 3.0;

/// Sigma of the kernel in cycles for a peak width in seconds; `None` (no smoothing) without a positive finite width.
pub fn sigma_cycles(smooth_fwhm_rt: Option<f32>, cycle_time: f32) -> Option<f32> {
    let sigma = smooth_fwhm_rt? / cycle_time / FWHM_PER_SIGMA;
    (sigma.is_finite() && sigma > 0.0).then_some(sigma)
}

/// Gaussian weights for offsets 0..=reach (symmetric), not normalized.
fn half_kernel(sigma: f32) -> Vec<f32> {
    let reach = (REACH_SIGMA * sigma).ceil().max(1.0) as usize;
    (0..=reach)
        .map(|d| (-0.5 * (d as f32 / sigma).powi(2)).exp())
        .collect()
}

/// Every row (one XIC) smoothed along its columns (cycles); the weights are renormalized at the edges.
/// Rows without signal stay zero and cost nothing.
pub fn smooth_rows(xic: &Array2<f32>, sigma: f32) -> Array2<f32> {
    let (rows, cols) = xic.dim();
    let mut out = Array2::zeros((rows, cols));
    if cols == 0 {
        return out;
    }
    let kernel = half_kernel(sigma);
    let reach = kernel.len() - 1;
    let window = |c: usize| (c.saturating_sub(reach), (c + reach).min(cols - 1));
    // the weight sum depends only on the column
    let inverse_norm: Vec<f32> = (0..cols)
        .map(|c| {
            let (lo, hi) = window(c);
            1.0 / (lo..=hi).map(|k| kernel[k.abs_diff(c)]).sum::<f32>()
        })
        .collect();
    for (row, mut out_row) in xic.axis_iter(Axis(0)).zip(out.axis_iter_mut(Axis(0))) {
        if row.iter().all(|&v| v == 0.0) {
            continue;
        }
        for (c, value) in out_row.iter_mut().enumerate() {
            let (lo, hi) = window(c);
            let sum: f32 = (lo..=hi).map(|k| row[k] * kernel[k.abs_diff(c)]).sum();
            *value = sum * inverse_norm[c];
        }
    }
    out
}

/// Correlation of every smoothed trace of `xic` with the median smoothed profile of the traces that have signal.
/// A trace without signal has the correlation 0, as without smoothing.
pub fn smoothed_correlations(xic: &Array2<f32>, sigma: f32) -> Vec<f32> {
    let smoothed = normalize_profiles(&smooth_rows(xic, sigma), 1);
    let with_signal: Vec<usize> = (0..xic.nrows())
        .filter(|&r| xic.row(r).iter().any(|&v| v != 0.0))
        .collect();
    if with_signal.is_empty() {
        return vec![0.0; xic.nrows()];
    }
    let reference = median_axis_0(&smoothed.select(Axis(0), &with_signal));
    // a row without signal is all zero after smoothing too, and correlates with 0
    correlation_axis_0(&reference, &smoothed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::ndarray::array;

    #[test]
    fn no_width_or_no_cycle_time_means_no_smoothing() {
        assert_eq!(sigma_cycles(None, 1.5), None);
        assert_eq!(sigma_cycles(Some(0.0), 1.5), None);
        assert_eq!(sigma_cycles(Some(3.0), 0.0), None);
        let sigma = sigma_cycles(Some(3.0), 1.5).unwrap();
        assert!((sigma - 2.0 / FWHM_PER_SIGMA).abs() < 1e-6);
    }

    #[test]
    fn constant_row_stays_constant_and_empty_row_stays_empty() {
        let xic = array![
            [2.0f32, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ];
        let out = smooth_rows(&xic, 1.3);
        for c in 0..7 {
            assert!((out[[0, c]] - 2.0).abs() < 1e-5);
            assert_eq!(out[[1, c]], 0.0);
        }
    }

    #[test]
    fn spike_is_spread_symmetrically_with_its_maximum_in_place() {
        let xic = array![[0.0f32, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0]];
        let out = smooth_rows(&xic, 1.0);
        assert!((out[[0, 3]] - out[[0, 5]]).abs() < 1e-6);
        assert!(out[[0, 4]] > out[[0, 3]] && out[[0, 3]] > out[[0, 2]] && out[[0, 2]] > 0.0);
        let expected = 6.0 / (1.0 + 2.0 * ((-0.5f32).exp() + (-2.0f32).exp() + (-4.5f32).exp()));
        assert!((out[[0, 4]] - expected).abs() < 1e-4);
    }

    #[test]
    fn noisy_copies_of_one_profile_correlate_better_after_smoothing() {
        let xic = array![
            [0.0f32, 2.0, 1.0, 5.0, 9.0, 4.0, 6.0, 1.0, 2.0, 0.0, 1.0],
            [1.0, 0.0, 4.0, 3.0, 8.0, 7.0, 2.0, 3.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ];
        let normalized = normalize_profiles(&xic, 1);
        let with_signal = normalized.select(Axis(0), &[0, 1]);
        let raw = correlation_axis_0(&median_axis_0(&with_signal), &normalized);
        let smoothed = smoothed_correlations(&xic, 1.3);
        assert!(smoothed[0] > raw[0] && smoothed[1] > raw[1]);
        assert_eq!(smoothed[2], 0.0);
    }
}
