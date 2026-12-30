//! Q1 profile block (`FeatureSet::FullQ1` and `FeatureSet::FullPerFragmentQ1` only), for data with overlapping
//! isolation windows (a scanning quadrupole, one window per Q1 step).
//!
//! Model. A precursor at m/z `m` is transmitted at Q1 position `q` with the transmission `T(q - m)` of the
//! quadrupole, and every fragment of it follows the same function: `I(fragment, q) = a(fragment) * T(q - m)`. The
//! Q1 profile of a fragment is its intensity, summed over the candidate's cycles, in each quadrupole observation
//! within 1.5 window widths of `m`, in the order of the window centres. Unlike the elution profile, neither the
//! position nor the shape has to be learned from the fragments: the position is the precursor m/z of the candidate
//! and the shape is the instrument's. The summaries therefore test the measured profiles against the template at the
//! known position. Fragments of a co-isolated precursor at another m/z follow the same shape at another position.
//!
//! Template: `T(d) = exp(-ln 2 * (2 d)^4)` with `d` in window widths, a flat-topped peak whose FWHM is the window
//! width (the reader sets the window to the half-maximum range measured on the file) and whose base is 1.6 widths.
//! Over the observations it is normalised to a sum of 1 and mixed with 10 % of a flat profile, so that signal
//! outside the base has a finite probability.
//!
//! Template features `q1fit_*`, all from the pooled profile (sum over the fragments), which under the model is the
//! sufficient statistic for the position:
//! - `q1fit_cosine`: cosine of the pooled profile with the template at the precursor m/z
//! - `q1fit_libweighted_cosine`: library-weighted mean of each fragment's cosine with the template (0 without signal)
//! - `q1fit_centroid_offset`: centroid of the pooled profile minus the precursor m/z, in window widths
//! - `q1fit_width_ratio`: standard deviation of the pooled profile about its centroid over that of the template
//! - `q1fit_shift_llr`: log likelihood of the pooled profile for the template at the precursor m/z minus that at the
//!   best position within one window width, `sum_q n(q) ln(p_0(q) / p_best(q))`, at most 0. With intensities in ions
//!   this is in nats: the offset weighed with the number of ions that show it.
//!
//! Isotope- and background-aware template features `q1iso_*`. Two effects that the plain template leaves out, both
//! seen on confident targets (their profiles are twice as wide as the plain template at low signal and lean 0.05
//! window widths to the upper side):
//! - the monoisotopic peak of a fragment is also made from the precursor's isotope peaks M+1, M+2, ... whenever the
//!   heavy isotopes are in the part the fragment lost. Its Q1 profile is the transmission at M, M+1, ... (1.00335 /
//!   charge apart) weighted with the isotope distribution of that part, taken as Poisson with 5.5e-4 heavy isotopes
//!   per Da (averagine);
//! - other ions at the fragment m/z add a background that is about flat along Q1.
//! `_correlation` (pooled profile against the pooled isotope template; a correlation, so a flat background does not
//! change it), `_libweighted_correlation` (each fragment against its own isotope template), `_signal_share` (least
//! squares of pooled = signal x template + background), `_centroid_offset` and `_width_ratio` against the isotope
//! template, `_shift_llr` as above with the fitted background share in the template.
//!
//! Consensus features `q1con_*`, built like the retention-time ones of the core block (no template): correlation of
//! each fragment's profile with the median of the normalised profiles (`_correlation_mean`,
//! `_correlation_libweighted`, `_fraction_over_80`), the library-weighted spread of the fragments' centroids in
//! window widths (`_centroid_spread`) and the correlation of the consensus with the footprint (`_footprint`).
//!
//! Box features `q1box_*` (means per observation; footprint = the observations that transmit the precursor, flank =
//! those that transmit precursor m/z -/+ one window width and not the precursor): `_contrast` = footprint /
//! (footprint + flanks), `_balance` of the upper and lower half of the footprint, `_flank_balance`.
//!
//! All zero for data whose observations have no isolation window (`DIADataTrait::isolation_window`).

use numpy::ndarray::Array2;

use crate::dense_xic_observation::XicExtractor;
use crate::peak_group_scoring::feature_block::FeatureBlock;
use crate::peak_group_scoring::utils::calculate_correlation_safe;
use crate::traits::{DIADataTrait, MobilityFilter};

const FIT_COSINE: usize = 0;
const FIT_LIBWEIGHTED_COSINE: usize = 1;
const FIT_CENTROID_OFFSET: usize = 2;
const FIT_WIDTH_RATIO: usize = 3;
const FIT_SHIFT_LLR: usize = 4;
const CON_CORRELATION_MEAN: usize = 5;
const CON_CORRELATION_LIBWEIGHTED: usize = 6;
const CON_FRACTION_OVER_80: usize = 7;
const CON_CENTROID_SPREAD: usize = 8;
const CON_FOOTPRINT: usize = 9;
const BOX_CONTRAST: usize = 10;
const BOX_BALANCE: usize = 11;
const BOX_FLANK_BALANCE: usize = 12;
const ISO_CORRELATION: usize = 13;
const ISO_LIBWEIGHTED_CORRELATION: usize = 14;
const ISO_SIGNAL_SHARE: usize = 15;
const ISO_CENTROID_OFFSET: usize = 16;
const ISO_WIDTH_RATIO: usize = 17;
const ISO_SHIFT_LLR: usize = 18;
const NUM_VALUES: usize = 19;
/// isotope peaks of the precursor in the fragment templates: M to M + MAX_ISOTOPE
const MAX_ISOTOPE: usize = 4;
/// mass difference of two isotope peaks, Da
const ISOTOPE_SPACING: f32 = 1.00335;
/// mean number of heavy isotopes per Da of a peptide (averagine: M+1 / M is about 0.55 at 1000 Da)
const HEAVY_ISOTOPES_PER_DA: f32 = 5.5e-4;
/// fewest observations for a profile comparison
const MIN_OBSERVATIONS: usize = 3;
/// share of a flat profile in the template
const TEMPLATE_FLOOR: f32 = 0.1;
/// positions tried for the best shift: -1 to +1 window width in steps of 1 / SHIFT_STEPS
const SHIFT_STEPS: i32 = 20;

/// The Q1 profile features of one candidate, in the order of `NAMES`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Q1ProfileFeatures {
    pub values: [f32; NUM_VALUES],
}

impl FeatureBlock for Q1ProfileFeatures {
    const NAMES: &'static [&'static str] = &[
        "q1fit_cosine",
        "q1fit_libweighted_cosine",
        "q1fit_centroid_offset",
        "q1fit_width_ratio",
        "q1fit_shift_llr",
        "q1con_correlation_mean",
        "q1con_correlation_libweighted",
        "q1con_fraction_over_80",
        "q1con_centroid_spread",
        "q1con_footprint",
        "q1box_contrast",
        "q1box_balance",
        "q1box_flank_balance",
        "q1iso_correlation",
        "q1iso_libweighted_correlation",
        "q1iso_signal_share",
        "q1iso_centroid_offset",
        "q1iso_width_ratio",
        "q1iso_shift_llr",
    ];

    fn append_to(&self, values: &mut Vec<f32>) {
        values.extend_from_slice(&self.values);
    }
}

/// Where a quadrupole observation lies relative to the precursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q1Position {
    LowerFlank,
    LowerHalf,
    UpperHalf,
    UpperFlank,
}

/// The Q1 profiles of the fragments of one candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct Q1Profiles {
    /// window centre of each observation, ascending
    pub centres: Vec<f32>,
    pub positions: Vec<Q1Position>,
    /// observations x fragments: intensity summed over the candidate's cycles
    pub intensity: Array2<f32>,
    pub precursor_mz: f32,
    /// mean width of the windows that transmit the precursor
    pub window_width: f32,
    /// distance of two isotope peaks of the precursor in window widths
    pub isotope_step: f32,
    /// per fragment: mean number of heavy isotopes in the part of the precursor that the fragment lost
    pub complement_heavy: Vec<f32>,
    /// the transmission measured on the run; None: the assumed shape
    pub transmission: Option<TransmissionTable>,
}

/// The transmission of the quadrupole measured on a run: `values[i]` is the relative transmission of a precursor in
/// a quadrupole observation whose window centre lies `start + i * step` Th above the precursor m/z. Linear between
/// the entries, 0 outside.
#[derive(Debug, Clone, PartialEq)]
pub struct TransmissionTable {
    pub start: f32,
    pub step: f32,
    pub values: Vec<f32>,
}

impl TransmissionTable {
    /// A table needs two entries, a positive step and finite values that are not negative.
    pub fn new(start: f32, step: f32, values: Vec<f32>) -> Result<Self, String> {
        if values.len() < 2 || !(step.is_finite() && step > 0.0) || !start.is_finite() {
            return Err(format!(
                "a transmission table needs at least 2 values, a finite start and a positive step; got {} values, start {start}, step {step}",
                values.len()
            ));
        }
        if values.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
            return Err("transmission values must be finite and not negative".to_string());
        }
        Ok(Self { start, step, values })
    }

    fn at(&self, offset_th: f32) -> f32 {
        let position = (offset_th - self.start) / self.step;
        if !(position >= 0.0) || position > (self.values.len() - 1) as f32 {
            return 0.0;
        }
        let lower = (position.floor() as usize).min(self.values.len() - 2);
        let fraction = position - lower as f32;
        self.values[lower] * (1.0 - fraction) + self.values[lower + 1] * fraction
    }
}

/// Assumed transmission at `d` window widths from the precursor (1 at its own m/z, 0.5 at half a width), for runs
/// without a measured table.
fn assumed_transmission(d: f32) -> f32 {
    (-std::f32::consts::LN_2 * (2.0 * d).powi(4)).exp()
}

/// Poisson probabilities of 0..=MAX_ISOTOPE heavy isotopes for a mean of `heavy`, normalised to a sum of 1.
fn isotope_weights(heavy: f32) -> [f32; MAX_ISOTOPE + 1] {
    let mut weights = [0.0; MAX_ISOTOPE + 1];
    let mut term = 1.0;
    for (k, weight) in weights.iter_mut().enumerate() {
        if k > 0 {
            term *= heavy.max(0.0) / k as f32;
        }
        *weight = term;
    }
    let sum: f32 = weights.iter().sum();
    weights.iter_mut().for_each(|w| *w /= sum);
    weights
}

impl Q1Profiles {
    /// Summed over the fragments: mean intensity per observation over the observations at `position` (0 without any).
    fn group_mean(&self, pooled: &[f32], position: Q1Position) -> f32 {
        let (mut sum, mut n) = (0.0, 0.0);
        for (value, _) in pooled.iter().zip(&self.positions).filter(|(_, &p)| p == position) {
            sum += value;
            n += 1.0;
        }
        if n > 0.0 {
            sum / n
        } else {
            0.0
        }
    }

    /// The transmission of a precursor `shift` window widths above the candidate's m/z in each observation (1 at its
    /// own m/z).
    /// What the monoisotopic peak of a fragment shows along Q1 for a precursor `shift` window widths above the
    /// candidate's m/z: the fragment is also made from the precursor's isotope peaks whenever the heavy isotopes
    /// are in the part it lost, so the profile is the transmission at M, M+1, ... weighted with `weights`, the
    /// isotope distribution of that part. Not normalised.
    fn isotope_template(&self, weights: &[f32; MAX_ISOTOPE + 1], shift: f32) -> Vec<f32> {
        self.centres
            .iter()
            .map(|centre| {
                let d = (centre - self.precursor_mz) / self.window_width - shift;
                weights
                    .iter()
                    .enumerate()
                    .map(|(k, w)| w * self.transmission_at(d - k as f32 * self.isotope_step))
                    .sum()
            })
            .collect()
    }

    /// Transmission of a precursor in an observation whose window centre lies `d` window widths above its m/z: the
    /// measured table if the run has one, the assumed shape otherwise.
    fn transmission_at(&self, d: f32) -> f32 {
        match &self.transmission {
            Some(table) => table.at(d * self.window_width),
            None => assumed_transmission(d),
        }
    }

    fn transmission(&self, shift: f32) -> Vec<f32> {
        self.centres
            .iter()
            .map(|centre| {
                self.transmission_at((centre - self.precursor_mz) / self.window_width - shift)
            })
            .collect()
    }

    /// The template for a precursor `shift` window widths above the candidate's m/z: one probability per
    /// observation, sum 1.
    fn template(&self, shift: f32) -> Vec<f32> {
        let mut template = self.transmission(shift);
        let sum: f32 = template.iter().sum();
        let flat = TEMPLATE_FLOOR / template.len() as f32;
        template.iter_mut().for_each(|t| {
            *t = if sum > 0.0 {
                (1.0 - TEMPLATE_FLOOR) * *t / sum + flat
            } else {
                flat / TEMPLATE_FLOOR
            }
        });
        template
    }
}

/// The Q1 profiles of the fragments of one candidate. None if the data has no isolation windows or no observation
/// transmits the precursor. Every observation is read once.
pub fn q1_profiles<T: DIADataTrait>(
    dia_data: &T,
    precursor_mz: f32,
    mobility: MobilityFilter,
    fragment_mz: &[f32],
    cycle_start: usize,
    cycle_stop: usize,
    mass_tolerance: f32,
    precursor_charge: u8,
    fragment_charge: &[u8],
    transmission: Option<&TransmissionTable>,
) -> Option<Q1Profiles> {
    let inside = dia_data.select_observations(precursor_mz, mobility);
    if inside.is_empty() || cycle_stop <= cycle_start {
        return None;
    }
    let windows: Vec<[f32; 2]> = inside
        .iter()
        .map(|(obs_idx, _)| dia_data.isolation_window(*obs_idx))
        .collect::<Option<_>>()?;
    let window_width = windows.iter().map(|w| w[1] - w[0]).sum::<f32>() / windows.len() as f32;
    if !(window_width > 0.0) {
        return None;
    }
    let centre = |window: [f32; 2]| 0.5 * (window[0] + window[1]);

    // (centre, position, observation) of the footprint and of the two flanks
    let mut observations = Vec::new();
    for (observation, &window) in inside.iter().zip(&windows) {
        let position = if centre(window) < precursor_mz {
            Q1Position::LowerHalf
        } else {
            Q1Position::UpperHalf
        };
        observations.push((centre(window), position, observation.clone()));
    }
    for (mz, position) in [
        (precursor_mz - window_width, Q1Position::LowerFlank),
        (precursor_mz + window_width, Q1Position::UpperFlank),
    ] {
        for observation in dia_data.select_observations(mz, mobility) {
            if inside.iter().any(|(inside_idx, _)| *inside_idx == observation.0) {
                continue;
            }
            let window = dia_data.isolation_window(observation.0)?;
            observations.push((centre(window), position, observation));
        }
    }
    observations.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut intensity = Array2::<f32>::zeros((observations.len(), fragment_mz.len()));
    let mut xic = Array2::<f32>::zeros((fragment_mz.len(), cycle_stop - cycle_start));
    let (mut centres, mut positions) = (Vec::new(), Vec::new());
    for (row, (centre, position, observation)) in observations.into_iter().enumerate() {
        centres.push(centre);
        positions.push(position);
        xic.fill(0.0);
        XicExtractor::for_observations(dia_data, vec![observation], cycle_start, cycle_stop, mass_tolerance)
            .fill_rows(&mut xic, fragment_mz.iter().copied().enumerate());
        for (fragment, trace) in xic.rows().into_iter().enumerate() {
            intensity[[row, fragment]] = trace.sum();
        }
    }
    let charge = precursor_charge.max(1) as f32;
    let complement_heavy = fragment_mz
        .iter()
        .enumerate()
        .map(|(fragment, mz)| {
            let fragment_mass = mz * fragment_charge.get(fragment).copied().unwrap_or(1).max(1) as f32;
            HEAVY_ISOTOPES_PER_DA * (precursor_mz * charge - fragment_mass).max(0.0)
        })
        .collect();
    Some(Q1Profiles {
        centres,
        positions,
        intensity,
        precursor_mz,
        window_width,
        isotope_step: ISOTOPE_SPACING / charge / window_width,
        complement_heavy,
        transmission: transmission.cloned(),
    })
}

fn cosine(x: &[f32], y: &[f32]) -> f32 {
    let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        xy += a * b;
        xx += a * a;
        yy += b * b;
    }
    if xx > 0.0 && yy > 0.0 {
        xy / (xx * yy).sqrt()
    } else {
        0.0
    }
}

/// Centroid and standard deviation of `profile` over `positions`; None without signal.
fn moments(profile: &[f32], positions: &[f32]) -> Option<(f32, f32)> {
    let sum: f32 = profile.iter().sum();
    if !(sum > 0.0) {
        return None;
    }
    let mean = profile.iter().zip(positions).map(|(p, x)| p * x).sum::<f32>() / sum;
    let variance = profile.iter().zip(positions).map(|(p, x)| p * (x - mean) * (x - mean)).sum::<f32>() / sum;
    Some((mean, variance.max(0.0).sqrt()))
}

/// The Q1 profile block from the fragments' Q1 profiles; `library_intensities` weights the fragments.
pub fn calculate_q1_profile_features(library_intensities: &[f32], profiles: &Q1Profiles) -> Q1ProfileFeatures {
    let mut features = Q1ProfileFeatures::default();
    let (num_observations, num_fragments) = profiles.intensity.dim();
    let pooled: Vec<f32> = profiles.intensity.rows().into_iter().map(|row| row.sum()).collect();
    if num_fragments == 0 || !(pooled.iter().sum::<f32>() > 0.0) {
        return features;
    }
    let ratio = |a: f32, b: f32| if b > 0.0 { a / b } else { 0.0 };
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    let library = |fragment: usize| library_intensities.get(fragment).copied().unwrap_or(0.0).max(0.0);
    let library_sum: f32 = (0..num_fragments).map(library).sum();
    let fragment_sums: Vec<f32> = profiles.intensity.columns().into_iter().map(|c| c.sum()).collect();

    // box features
    let lower_half = profiles.group_mean(&pooled, Q1Position::LowerHalf);
    let upper_half = profiles.group_mean(&pooled, Q1Position::UpperHalf);
    let lower_flank = profiles.group_mean(&pooled, Q1Position::LowerFlank);
    let upper_flank = profiles.group_mean(&pooled, Q1Position::UpperFlank);
    let count = |position: Q1Position| profiles.positions.iter().filter(|&&p| p == position).count() as f32;
    let (n_lower, n_upper) = (count(Q1Position::LowerHalf), count(Q1Position::UpperHalf));
    let footprint = ratio(lower_half * n_lower + upper_half * n_upper, n_lower + n_upper);
    features.values[BOX_CONTRAST] = ratio(footprint, footprint + lower_flank + upper_flank);
    features.values[BOX_BALANCE] = ratio(upper_half - lower_half, upper_half + lower_half);
    features.values[BOX_FLANK_BALANCE] = ratio(upper_flank - lower_flank, upper_flank + lower_flank);
    if num_observations < MIN_OBSERVATIONS {
        return features;
    }

    // template features: the pooled profile against the transmission at the precursor m/z
    let offsets: Vec<f32> = profiles
        .centres
        .iter()
        .map(|centre| (centre - profiles.precursor_mz) / profiles.window_width)
        .collect();
    let template = profiles.template(0.0);
    features.values[FIT_COSINE] = finite(cosine(&pooled, &template));
    if let (Some((centroid, width)), Some((_, template_width))) =
        (moments(&pooled, &offsets), moments(&profiles.transmission(0.0), &offsets))
    {
        features.values[FIT_CENTROID_OFFSET] = finite(centroid);
        features.values[FIT_WIDTH_RATIO] = finite(ratio(width, template_width));
    }
    let log_likelihood =
        |template: &[f32]| pooled.iter().zip(template).map(|(n, p)| n * p.ln()).sum::<f32>();
    let best = (-SHIFT_STEPS..=SHIFT_STEPS)
        .map(|step| log_likelihood(&profiles.template(step as f32 / SHIFT_STEPS as f32)))
        .fold(f32::NEG_INFINITY, f32::max);
    features.values[FIT_SHIFT_LLR] = finite((log_likelihood(&template) - best).min(0.0));

    // per fragment: cosine with the template, correlation with the consensus, centroid
    let with_signal: Vec<usize> = (0..num_fragments).filter(|&f| fragment_sums[f] > 0.0).collect();
    let mut consensus = vec![0.0_f32; num_observations];
    let mut column = Vec::with_capacity(with_signal.len());
    for (obs, value) in consensus.iter_mut().enumerate() {
        column.clear();
        column.extend(with_signal.iter().map(|&f| profiles.intensity[[obs, f]] / fragment_sums[f]));
        column.sort_by(f32::total_cmp);
        let mid = column.len() / 2;
        *value = if column.len() % 2 == 1 {
            column[mid]
        } else {
            0.5 * (column[mid - 1] + column[mid])
        };
    }
    let mut profile = vec![0.0_f32; num_observations];
    let (mut fit_weighted, mut con_sum, mut con_weighted, mut over_80) = (0.0, 0.0, 0.0, 0.0);
    let (mut moment_weight, mut moment_1, mut moment_2) = (0.0, 0.0, 0.0);
    for &fragment in &with_signal {
        profile
            .iter_mut()
            .enumerate()
            .for_each(|(obs, p)| *p = profiles.intensity[[obs, fragment]]);
        fit_weighted += library(fragment) * finite(cosine(&profile, &template));
        let correlation = finite(calculate_correlation_safe(&profile, &consensus));
        con_sum += correlation;
        con_weighted += library(fragment) * correlation;
        if correlation > 0.8 {
            over_80 += 1.0;
        }
        if let Some((centroid, _)) = moments(&profile, &offsets) {
            moment_weight += library(fragment);
            moment_1 += library(fragment) * centroid;
            moment_2 += library(fragment) * centroid * centroid;
        }
    }
    features.values[FIT_LIBWEIGHTED_COSINE] = ratio(fit_weighted, library_sum);
    features.values[CON_CORRELATION_MEAN] = con_sum / num_fragments as f32;
    features.values[CON_CORRELATION_LIBWEIGHTED] = ratio(con_weighted, library_sum);
    features.values[CON_FRACTION_OVER_80] = over_80 / num_fragments as f32;
    if moment_weight > 0.0 {
        let mean = moment_1 / moment_weight;
        features.values[CON_CENTROID_SPREAD] = finite((moment_2 / moment_weight - mean * mean).max(0.0).sqrt());
    }
    let box_profile: Vec<f32> = profiles
        .positions
        .iter()
        .map(|p| matches!(p, Q1Position::LowerHalf | Q1Position::UpperHalf) as u8 as f32)
        .collect();
    features.values[CON_FOOTPRINT] = finite(calculate_correlation_safe(&consensus, &box_profile));

    // isotope- and background-aware template: each fragment against its own isotope template, the pooled profile
    // against the pooled template (isotope weights averaged with the fragments' signal) plus a flat background
    let total: f32 = pooled.iter().sum();
    let mut pooled_weights = [0.0_f32; MAX_ISOTOPE + 1];
    let mut iso_weighted = 0.0;
    for &fragment in &with_signal {
        let weights = isotope_weights(profiles.complement_heavy.get(fragment).copied().unwrap_or(0.0));
        pooled_weights
            .iter_mut()
            .zip(&weights)
            .for_each(|(p, w)| *p += w * fragment_sums[fragment] / total);
        profile
            .iter_mut()
            .enumerate()
            .for_each(|(obs, p)| *p = profiles.intensity[[obs, fragment]]);
        let fragment_template = profiles.isotope_template(&weights, 0.0);
        iso_weighted += library(fragment) * finite(calculate_correlation_safe(&profile, &fragment_template));
    }
    features.values[ISO_LIBWEIGHTED_CORRELATION] = ratio(iso_weighted, library_sum);
    let normalised = |mut template: Vec<f32>| {
        let sum: f32 = template.iter().sum();
        if sum > 0.0 {
            template.iter_mut().for_each(|t| *t /= sum);
        }
        template
    };
    let iso_template = normalised(profiles.isotope_template(&pooled_weights, 0.0));
    features.values[ISO_CORRELATION] = finite(calculate_correlation_safe(&pooled, &iso_template));
    // least squares pooled = signal * template + background: the slope is the signal, as the template sums to 1
    let n = num_observations as f32;
    let (mean_t, mean_p) = (1.0 / n, total / n);
    let (mut covariance, mut variance) = (0.0, 0.0);
    for (p, t) in pooled.iter().zip(&iso_template) {
        covariance += (p - mean_p) * (t - mean_t);
        variance += (t - mean_t) * (t - mean_t);
    }
    let signal_share = finite(ratio(covariance, variance) / total).clamp(0.0, 1.0);
    features.values[ISO_SIGNAL_SHARE] = signal_share;
    if let (Some((centroid, width)), Some((template_centroid, template_width))) =
        (moments(&pooled, &offsets), moments(&iso_template, &offsets))
    {
        features.values[ISO_CENTROID_OFFSET] = finite(centroid - template_centroid);
        features.values[ISO_WIDTH_RATIO] = finite(ratio(width, template_width));
    }
    // position test with the fitted background share (kept away from 0 and 1)
    let background = (1.0 - signal_share).clamp(0.05, 0.95);
    let iso_log_likelihood = |shift: f32| {
        let template = normalised(profiles.isotope_template(&pooled_weights, shift));
        pooled
            .iter()
            .zip(&template)
            .map(|(count, t)| count * ((1.0 - background) * t + background / n).ln())
            .sum::<f32>()
    };
    let best = (-SHIFT_STEPS..=SHIFT_STEPS)
        .map(|step| iso_log_likelihood(step as f32 / SHIFT_STEPS as f32))
        .fold(f32::NEG_INFINITY, f32::max);
    features.values[ISO_SHIFT_LLR] = finite((iso_log_likelihood(0.0) - best).min(0.0));
    features
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::ndarray::{arr2, Array2};
    use Q1Position::{LowerFlank, LowerHalf, UpperFlank, UpperHalf};

    /// Fifteen observations 0.2 window widths apart around a precursor at 500 with windows of 2.5 Th, like a
    /// scanning quadrupole: five transmit the precursor, five lie in each flank.
    fn profiles(fragments: &[(f32, f32)]) -> Q1Profiles {
        let centres: Vec<f32> = (-7..=7).map(|i| 500.0 + 0.5 * i as f32).collect();
        let positions = (-7..=7)
            .map(|i| match i {
                -7..=-3 => LowerFlank,
                -2..=-1 => LowerHalf,
                0..=2 => UpperHalf,
                _ => UpperFlank,
            })
            .collect();
        let mut result = Q1Profiles {
            centres,
            positions,
            intensity: Array2::zeros((15, fragments.len())),
            precursor_mz: 500.0,
            window_width: 2.5,
            isotope_step: 0.2,
            complement_heavy: vec![0.0; fragments.len()],
            transmission: None,
        };
        // each fragment: `amount` ions with the transmission of a precursor `shift` window widths above 500
        for (fragment, &(amount, shift)) in fragments.iter().enumerate() {
            for (obs, centre) in result.centres.clone().iter().enumerate() {
                let d = (centre - 500.0) / 2.5 - shift;
                result.intensity[[obs, fragment]] = amount * (-std::f32::consts::LN_2 * (2.0 * d).powi(4)).exp();
            }
        }
        result
    }

    #[test]
    fn test_names_match_the_value_layout() {
        assert_eq!(Q1ProfileFeatures::NAMES.len(), NUM_VALUES);
        assert_eq!(Q1ProfileFeatures::NAMES[FIT_SHIFT_LLR], "q1fit_shift_llr");
        assert_eq!(Q1ProfileFeatures::NAMES[CON_FOOTPRINT], "q1con_footprint");
        assert_eq!(Q1ProfileFeatures::NAMES[BOX_FLANK_BALANCE], "q1box_flank_balance");
        assert_eq!(Q1ProfileFeatures::default().values().len(), NUM_VALUES);
    }

    #[test]
    fn test_fragments_of_the_precursor_match_the_template() {
        let features = calculate_q1_profile_features(&[1.0, 2.0, 1.0], &profiles(&[(100.0, 0.0), (40.0, 0.0), (10.0, 0.0)]));
        let value = |i: usize| features.values[i];
        assert!(value(FIT_COSINE) > 0.99);
        assert!(value(FIT_LIBWEIGHTED_COSINE) > 0.99);
        assert!(value(FIT_CENTROID_OFFSET).abs() < 0.02);
        assert!((value(FIT_WIDTH_RATIO) - 1.0).abs() < 0.1);
        assert!(value(FIT_SHIFT_LLR).abs() < 1e-3);
        assert!(value(CON_CORRELATION_MEAN) > 0.99);
        assert!((value(CON_FRACTION_OVER_80) - 1.0).abs() < 1e-6);
        assert!(value(CON_CENTROID_SPREAD) < 0.02);
        assert!(value(CON_FOOTPRINT) > 0.8);
        assert!(value(BOX_CONTRAST) > 0.9);
        assert!(value(BOX_FLANK_BALANCE).abs() < 1e-3);
    }

    #[test]
    fn test_fragments_of_a_precursor_half_a_window_above_are_off_the_template() {
        // the same signal, from a precursor 0.5 window widths above the candidate's m/z
        let own = calculate_q1_profile_features(&[1.0, 1.0], &profiles(&[(100.0, 0.0), (50.0, 0.0)]));
        let other = calculate_q1_profile_features(&[1.0, 1.0], &profiles(&[(100.0, 0.5), (50.0, 0.5)]));
        let value = |i: usize| other.values[i];
        assert!(value(FIT_COSINE) < own.values[FIT_COSINE] - 0.2);
        assert!((value(FIT_CENTROID_OFFSET) - 0.5).abs() < 0.1);
        // 150 ions each lose likelihood at the wrong position; ten times the ions lose ten times as much
        assert!(value(FIT_SHIFT_LLR) < -20.0);
        let strong = calculate_q1_profile_features(&[1.0, 1.0], &profiles(&[(1000.0, 0.5), (500.0, 0.5)]));
        assert!((strong.values[FIT_SHIFT_LLR] / value(FIT_SHIFT_LLR) - 10.0).abs() < 0.1);
        // the fragments agree with each other, so the consensus features do not see it
        assert!(value(CON_CORRELATION_MEAN) > 0.99);
        assert!(value(BOX_FLANK_BALANCE) > 0.9);
    }

    #[test]
    fn test_one_interfered_fragment_lowers_the_fragment_summaries() {
        // fragment 1 has the highest library intensity and comes from a precursor 0.8 window widths above
        let features = calculate_q1_profile_features(&[1.0, 2.0, 1.0], &profiles(&[(100.0, 0.0), (100.0, 0.8), (100.0, 0.0)]));
        let value = |i: usize| features.values[i];
        assert!(value(FIT_LIBWEIGHTED_COSINE) < 0.7);
        assert!((value(CON_FRACTION_OVER_80) - 2.0 / 3.0).abs() < 1e-6);
        assert!(value(CON_CORRELATION_LIBWEIGHTED) < value(CON_CORRELATION_MEAN));
        assert!(value(CON_CENTROID_SPREAD) > 0.2);
        assert!(value(FIT_WIDTH_RATIO) > 1.1);
        assert!(value(FIT_CENTROID_OFFSET) > 0.1);
    }

    #[test]
    fn test_isotopes_and_a_flat_background_are_part_of_the_isotope_template() {
        // one fragment that lost a part with 0.8 heavy isotopes on average, the precursor's isotope peaks 0.2 window
        // widths apart: the profile leans to the upper side
        let mut measured = profiles(&[(0.0, 0.0)]);
        measured.complement_heavy = vec![0.8];
        let leaning = measured.isotope_template(&isotope_weights(0.8), 0.0);
        for (obs, value) in leaning.iter().enumerate() {
            measured.intensity[[obs, 0]] = 100.0 * value;
        }
        let clean = calculate_q1_profile_features(&[1.0], &measured);
        // the plain template sees an offset, the isotope template none
        assert!(clean.values[FIT_CENTROID_OFFSET] > 0.05);
        assert!(clean.values[ISO_CENTROID_OFFSET].abs() < 0.01);
        assert!((clean.values[ISO_WIDTH_RATIO] - 1.0).abs() < 0.02);
        assert!(clean.values[ISO_CORRELATION] > 0.999);
        assert!(clean.values[ISO_LIBWEIGHTED_CORRELATION] > 0.999);
        assert!(clean.values[ISO_SIGNAL_SHARE] > 0.98);
        assert!(clean.values[ISO_SHIFT_LLR].abs() < 1e-2);

        // the same signal on a flat background of the same total: the correlation stays, the share halves
        let signal: f32 = measured.intensity.sum();
        measured.intensity.mapv_inplace(|v| v + signal / 15.0);
        let on_background = calculate_q1_profile_features(&[1.0], &measured);
        assert!(on_background.values[ISO_CORRELATION] > 0.999);
        assert!((on_background.values[ISO_SIGNAL_SHARE] - 0.5).abs() < 0.02);
        assert!(on_background.values[FIT_COSINE] < clean.values[FIT_COSINE]);
        assert!(on_background.values[BOX_CONTRAST] < clean.values[BOX_CONTRAST] - 0.2);
        assert!(on_background.values[ISO_SHIFT_LLR].abs() < 1e-2);
    }

    #[test]
    fn test_a_measured_transmission_table_replaces_the_assumed_shape() {
        // a triangle of 2.5 Th half width (= one window width), in steps of 0.5 Th from -2.5 Th
        let table = TransmissionTable::new(-2.5, 0.5, vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0]).unwrap();
        assert_eq!(table.at(0.0), 1.0);
        assert!((table.at(0.25) - 0.9).abs() < 1e-6);
        assert!((table.at(-2.25) - 0.1).abs() < 1e-6);
        assert_eq!(table.at(2.6), 0.0);
        assert_eq!(table.at(-3.0), 0.0);
        assert!(TransmissionTable::new(0.0, 0.0, vec![1.0, 1.0]).is_err());
        assert!(TransmissionTable::new(0.0, 0.1, vec![1.0]).is_err());
        assert!(TransmissionTable::new(0.0, 0.1, vec![1.0, f32::NAN]).is_err());

        // a signal with the triangle's shape matches the table and not the assumed flat-topped shape
        let mut measured = profiles(&[(0.0, 0.0)]);
        for (obs, centre) in measured.centres.clone().iter().enumerate() {
            measured.intensity[[obs, 0]] = 100.0 * table.at(centre - 500.0);
        }
        let assumed = calculate_q1_profile_features(&[1.0], &measured);
        measured.transmission = Some(table);
        let with_table = calculate_q1_profile_features(&[1.0], &measured);
        // (the template of the cosine holds 10 % of a flat profile, so it is not exactly 1)
        assert!(with_table.values[FIT_COSINE] > 0.99);
        assert!((with_table.values[FIT_WIDTH_RATIO] - 1.0).abs() < 1e-3);
        assert!(with_table.values[ISO_CORRELATION] > 0.999);
        assert!(assumed.values[FIT_COSINE] < with_table.values[FIT_COSINE] - 0.02);
        assert!(assumed.values[FIT_WIDTH_RATIO] > 1.2);
    }

    #[test]
    fn test_isotope_weights_are_poisson_probabilities() {
        assert_eq!(isotope_weights(0.0), [1.0, 0.0, 0.0, 0.0, 0.0]);
        let weights = isotope_weights(1.0);
        assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((weights[1] / weights[0] - 1.0).abs() < 1e-6);
        assert!((weights[2] / weights[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_profiles_of_overlapping_windows() {
        use crate::dia_data::DIAData;
        // windows of 3 Th every 1 Th, lower limits 497..=504; the precursor at 501.5 is transmitted by 499, 500, 501
        let windows: Vec<[f32; 2]> = (497..=504).map(|lower| [lower as f32, lower as f32 + 3.0]).collect();
        // fragment 300 is the precursor's own; fragment 400 belongs to a precursor above (windows from 500 on)
        let spectra: Vec<(f32, Vec<(f32, f32)>)> = (497..=504)
            .map(|lower| {
                let mut peaks = Vec::new();
                if (499..=501).contains(&lower) {
                    peaks.push((300.0, 10.0));
                }
                if lower >= 500 {
                    peaks.push((400.0, 6.0));
                }
                ((lower - 497) as f32, peaks)
            })
            .collect();
        let dia_data = DIAData::from_spectra(&windows, &spectra);
        let profiles =
            q1_profiles(&dia_data, 501.5, MobilityFilter::Any, &[300.0, 400.0], 0, 1, 20.0, 2, &[1, 1], None).unwrap();
        // precursor 1003 Da at 2+: isotope peaks 0.50 Th = 0.167 window widths apart; the fragments lost 703 and 603 Da
        assert!((profiles.isotope_step - 1.00335 / 2.0 / 3.0).abs() < 1e-5);
        assert!((profiles.complement_heavy[0] - 5.5e-4 * 703.0).abs() < 1e-4);
        assert!((profiles.complement_heavy[1] - 5.5e-4 * 603.0).abs() < 1e-4);
        // 497 and 498 transmit 498.5, 502 to 504 transmit 504.5
        assert_eq!(profiles.centres, vec![498.5, 499.5, 500.5, 501.5, 502.5, 503.5, 504.5, 505.5]);
        assert_eq!(
            profiles.positions,
            vec![LowerFlank, LowerFlank, LowerHalf, UpperHalf, UpperHalf, UpperFlank, UpperFlank, UpperFlank]
        );
        assert_eq!(profiles.window_width, 3.0);
        // within the precision of the intensity code of the packed peak store (0.018 %)
        let close = |column: usize, expected: [f32; 8]| {
            (profiles.intensity.column(column).iter().zip(expected)).all(|(&v, e)| (v - e).abs() <= 2e-4 * e)
        };
        assert!(close(0, [0.0, 0.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0]), "{}", profiles.intensity.column(0));
        assert!(close(1, [0.0, 0.0, 0.0, 6.0, 6.0, 6.0, 6.0, 6.0]), "{}", profiles.intensity.column(1));
        // no window transmits this precursor
        assert!(q1_profiles(&dia_data, 900.0, MobilityFilter::Any, &[300.0], 0, 1, 20.0, 2, &[1], None).is_none());
    }

    #[test]
    fn test_no_signal_gives_zeros() {
        let features = calculate_q1_profile_features(&[1.0, 2.0], &profiles(&[(0.0, 0.0), (0.0, 0.0)]));
        assert_eq!(features, Q1ProfileFeatures::default());
        let empty = Q1Profiles { intensity: arr2(&[[0.0_f32; 0]; 15]), ..profiles(&[]) };
        assert_eq!(calculate_q1_profile_features(&[], &empty), Q1ProfileFeatures::default());
    }
}
