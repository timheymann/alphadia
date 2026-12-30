//! Per-fragment block (`FeatureSet::FullPerFragment` only): four quantities of each of the `NUM_FRAGMENTS` fragments
//! with the highest library intensity, in the order of falling library intensity (ties by fragment index):
//! - `fragment_<rank>_library_share`: library intensity of the fragment over the sum of all the candidate's fragments
//! - `fragment_<rank>_log_intensity`: ln(1 + observed intensity summed over the candidate's cycles)
//! - `fragment_<rank>_correlation`: correlation of its XIC with the median profile (0 without signal)
//! - `fragment_<rank>_mass_error`: mass error in ppm at the apex cycle (0 without a peak there)
//!
//! The classifier reads which fragment is seen and which is missing, where the summed features of the other blocks
//! only say how many. A candidate with fewer fragments has zeros in the remaining ranks.

use numpy::ndarray::Array2;

use crate::constants::PPM;
use crate::peak_group_scoring::feature_block::FeatureBlock;

pub const NUM_FRAGMENTS: usize = 12;
const NUM_QUANTITIES: usize = 4;
const LIBRARY_SHARE: usize = 0;
const LOG_INTENSITY: usize = 1;
const CORRELATION: usize = 2;
const MASS_ERROR: usize = 3;

/// The per-fragment features of one candidate: quantity-major, `values[quantity * NUM_FRAGMENTS + rank]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerFragmentFeatures {
    pub values: [f32; NUM_FRAGMENTS * NUM_QUANTITIES],
}

impl Default for PerFragmentFeatures {
    fn default() -> Self {
        Self {
            values: [0.0; NUM_FRAGMENTS * NUM_QUANTITIES],
        }
    }
}

impl FeatureBlock for PerFragmentFeatures {
    const NAMES: &'static [&'static str] = &[
        "fragment_0_library_share",
        "fragment_1_library_share",
        "fragment_2_library_share",
        "fragment_3_library_share",
        "fragment_4_library_share",
        "fragment_5_library_share",
        "fragment_6_library_share",
        "fragment_7_library_share",
        "fragment_8_library_share",
        "fragment_9_library_share",
        "fragment_10_library_share",
        "fragment_11_library_share",
        "fragment_0_log_intensity",
        "fragment_1_log_intensity",
        "fragment_2_log_intensity",
        "fragment_3_log_intensity",
        "fragment_4_log_intensity",
        "fragment_5_log_intensity",
        "fragment_6_log_intensity",
        "fragment_7_log_intensity",
        "fragment_8_log_intensity",
        "fragment_9_log_intensity",
        "fragment_10_log_intensity",
        "fragment_11_log_intensity",
        "fragment_0_correlation",
        "fragment_1_correlation",
        "fragment_2_correlation",
        "fragment_3_correlation",
        "fragment_4_correlation",
        "fragment_5_correlation",
        "fragment_6_correlation",
        "fragment_7_correlation",
        "fragment_8_correlation",
        "fragment_9_correlation",
        "fragment_10_correlation",
        "fragment_11_correlation",
        "fragment_0_mass_error",
        "fragment_1_mass_error",
        "fragment_2_mass_error",
        "fragment_3_mass_error",
        "fragment_4_mass_error",
        "fragment_5_mass_error",
        "fragment_6_mass_error",
        "fragment_7_mass_error",
        "fragment_8_mass_error",
        "fragment_9_mass_error",
        "fragment_10_mass_error",
        "fragment_11_mass_error",
    ];

    fn append_to(&self, values: &mut Vec<f32>) {
        values.extend_from_slice(&self.values);
    }
}

/// The per-fragment block of one candidate.
///
/// * `library_intensities`, `fragment_mz` - library intensity and search m/z of each fragment
/// * `observation_intensities`, `correlations` - observed intensity and correlation of each fragment
/// * `dense_mz` - observed m/z of the monoisotopic fragment XICs (fragments x cycles), 0 without a peak
/// * `apex_col` - column of the apex cycle in `dense_mz`
pub fn calculate_per_fragment_features(
    library_intensities: &[f32],
    fragment_mz: &[f32],
    observation_intensities: &[f32],
    correlations: &[f32],
    dense_mz: &Array2<f32>,
    apex_col: usize,
) -> PerFragmentFeatures {
    let mut features = PerFragmentFeatures::default();
    let library_sum: f32 = library_intensities.iter().sum();
    if library_sum <= 0.0 {
        return features;
    }

    let mut order: Vec<usize> = (0..library_intensities.len()).collect();
    // stable sort: fragments of equal library intensity keep their index order
    order.sort_by(|&a, &b| library_intensities[b].total_cmp(&library_intensities[a]));

    for (rank, &fragment) in order.iter().take(NUM_FRAGMENTS).enumerate() {
        let mut set = |quantity: usize, value: f32| {
            features.values[quantity * NUM_FRAGMENTS + rank] = if value.is_finite() { value } else { 0.0 };
        };
        set(LIBRARY_SHARE, library_intensities[fragment] / library_sum);
        set(
            LOG_INTENSITY,
            observation_intensities
                .get(fragment)
                .map_or(0.0, |&intensity| intensity.max(0.0).ln_1p()),
        );
        set(CORRELATION, correlations.get(fragment).copied().unwrap_or(0.0));
        let observed_mz = dense_mz.get((fragment, apex_col)).copied().unwrap_or(0.0);
        let search_mz = fragment_mz.get(fragment).copied().unwrap_or(0.0);
        if observed_mz > 0.0 && search_mz > 0.0 {
            set(MASS_ERROR, (observed_mz - search_mz) / search_mz / PPM);
        }
    }
    features
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::ndarray::arr2;

    fn value(features: &PerFragmentFeatures, quantity: usize, rank: usize) -> f32 {
        features.values[quantity * NUM_FRAGMENTS + rank]
    }

    #[test]
    fn test_names_match_the_value_layout() {
        assert_eq!(PerFragmentFeatures::NAMES.len(), NUM_FRAGMENTS * NUM_QUANTITIES);
        assert_eq!(PerFragmentFeatures::NAMES[LOG_INTENSITY * NUM_FRAGMENTS + 3], "fragment_3_log_intensity");
        assert_eq!(PerFragmentFeatures::NAMES[MASS_ERROR * NUM_FRAGMENTS + 11], "fragment_11_mass_error");
        assert_eq!(PerFragmentFeatures::default().values().len(), PerFragmentFeatures::NAMES.len());
    }

    #[test]
    fn test_fragments_are_ranked_by_library_intensity() {
        // fragment 1 has the highest library intensity, then 2, then 0
        let dense_mz = arr2(&[[0.0, 500.0], [0.0, 600.006], [0.0, 0.0]]);
        let features = calculate_per_fragment_features(
            &[1.0, 5.0, 4.0],
            &[500.0, 600.0, 700.0],
            &[10.0, 0.0, 99.0],
            &[0.5, 0.9, -0.2],
            &dense_mz,
            1,
        );
        assert!((value(&features, LIBRARY_SHARE, 0) - 0.5).abs() < 1e-6);
        assert!((value(&features, LIBRARY_SHARE, 1) - 0.4).abs() < 1e-6);
        assert!((value(&features, LIBRARY_SHARE, 2) - 0.1).abs() < 1e-6);
        assert_eq!(value(&features, LOG_INTENSITY, 0), 0.0);
        assert!((value(&features, LOG_INTENSITY, 1) - 100.0_f32.ln()).abs() < 1e-5);
        assert_eq!(value(&features, CORRELATION, 0), 0.9);
        assert_eq!(value(&features, CORRELATION, 2), 0.5);
        // 0.006 of 600 is 10 ppm; fragment 2 has no peak at the apex, fragment 0 is exact
        assert!((value(&features, MASS_ERROR, 0) - 10.0).abs() < 0.2);
        assert_eq!(value(&features, MASS_ERROR, 1), 0.0);
        assert_eq!(value(&features, MASS_ERROR, 2), 0.0);
        // ranks beyond the candidate's fragments stay 0
        assert_eq!(value(&features, LIBRARY_SHARE, 3), 0.0);
    }

    #[test]
    fn test_only_the_top_fragments_and_no_library_signal() {
        let n = NUM_FRAGMENTS + 3;
        let library: Vec<f32> = (0..n).map(|i| (i + 1) as f32).collect();
        let dense_mz = Array2::<f32>::zeros((n, 1));
        let ones = vec![1.0; n];
        let features = calculate_per_fragment_features(&library, &ones, &ones, &ones, &dense_mz, 0);
        // the weakest three library fragments are not in the block
        let sum: f32 = library.iter().sum();
        assert!((value(&features, LIBRARY_SHARE, NUM_FRAGMENTS - 1) - 4.0 / sum).abs() < 1e-6);

        let empty = calculate_per_fragment_features(&vec![0.0; n], &ones, &ones, &ones, &dense_mz, 0);
        assert_eq!(empty, PerFragmentFeatures::default());
    }
}
