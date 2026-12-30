use crate::traits::{check_mobility_tolerance, DEFAULT_MOBILITY_TOLERANCE};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct QuantificationParameters {
    /// Mass tolerance in ppm for fragment matching
    #[pyo3(get, set)]
    pub tolerance_ppm: f32,

    /// Maximum ion mobility (1/K0) deviation, ignored for data without mobility
    #[pyo3(get)]
    pub mobility_tolerance: f32,

    /// Maximum number of fragments to use for quantification per precursor
    #[pyo3(get, set)]
    pub top_k_fragments: usize,

    /// Whether each isotope-eligible fragment gets an extra row for its M+1 peak
    #[pyo3(get, set)]
    pub fragment_isotopes: bool,

    /// Fragment intensity as the sum around the apex minus the off-peak level of the fragment's own trace (see
    /// `background`). Off: the plain sum over the candidate's cycles and the windows that hold the signal.
    #[pyo3(get, set)]
    pub background_subtraction: bool,

    /// With background subtraction: the sum covers `2 × quant_half_width + 1` cycles around the apex. Need not be
    /// whole: the edge cycles count with the remaining fraction.
    #[pyo3(get, set)]
    pub quant_half_width: f32,

    /// First and last cycle away from the apex that count as off-peak
    #[pyo3(get, set)]
    pub background_inner_cycles: usize,
    #[pyo3(get, set)]
    pub background_outer_cycles: usize,

    /// Mass tolerance in ppm of the background-subtracted intensity. 0 = `tolerance_ppm`. The observed m/z, the mass
    /// error and the correlation keep `tolerance_ppm`. A window narrower than the peak makes the collected share of a
    /// peak depend on its intensity.
    #[pyo3(get, set)]
    pub intensity_tolerance_ppm: f32,

    /// Precursor m/z by which the isolation windows are widened on each side for the background-subtracted
    /// intensity (scanning-quadrupole data: the windows of the search hold the half-maximum range of the
    /// transmission, and part of a precursor's fragment ions sits in the Q1 steps outside it). 0 = the search's.
    #[pyo3(get, set)]
    pub isolation_margin: f32,

    /// Precursor m/z width of the flank on each side of the (widened) windows from which the Q1 baseline is taken.
    /// 0 = no Q1 baseline.
    #[pyo3(get, set)]
    pub isolation_flank: f32,
}

impl QuantificationParameters {
    /// Mass tolerance in ppm of the background-subtracted intensity
    pub fn intensity_tolerance(&self) -> f32 {
        if self.intensity_tolerance_ppm > 0.0 {
            self.intensity_tolerance_ppm
        } else {
            self.tolerance_ppm
        }
    }
}

#[pymethods]
impl QuantificationParameters {
    #[new]
    pub fn new() -> Self {
        Self {
            // maximum mass error expected for fragment matching in part per million (ppm). depends on mass detector will usually be between 3 and 20ppm.
            tolerance_ppm: 7.0,
            mobility_tolerance: DEFAULT_MOBILITY_TOLERANCE,
            // maximum number of fragments to use for quantification per precursor. depends on the number of fragments in the precursor.
            // very large number to capture them all by default
            top_k_fragments: 10000,
            fragment_isotopes: true,
            background_subtraction: false,
            quant_half_width: 2.0,
            background_inner_cycles: 5,
            background_outer_cycles: 20,
            intensity_tolerance_ppm: 0.0,
            isolation_margin: 0.0,
            isolation_flank: 0.0,
        }
    }

    pub fn update(&mut self, config: &Bound<'_, PyDict>) -> PyResult<()> {
        if let Some(value) = config.get_item("tolerance_ppm")? {
            self.tolerance_ppm = value.extract::<f32>()?;
        }
        if let Some(value) = config.get_item("mobility_tolerance")? {
            self.mobility_tolerance =
                check_mobility_tolerance(value.extract::<f32>()?).map_err(PyValueError::new_err)?;
        }
        if let Some(value) = config.get_item("top_k_fragments")? {
            self.top_k_fragments = value.extract::<usize>()?;
        }
        if let Some(value) = config.get_item("fragment_isotopes")? {
            self.fragment_isotopes = value.extract::<bool>()?;
        }
        if let Some(value) = config.get_item("background_subtraction")? {
            self.background_subtraction = value.extract::<bool>()?;
        }
        if let Some(value) = config.get_item("background_inner_cycles")? {
            self.background_inner_cycles = value.extract::<usize>()?;
        }
        if let Some(value) = config.get_item("background_outer_cycles")? {
            self.background_outer_cycles = value.extract::<usize>()?;
        }
        for (key, field) in [
            ("quant_half_width", &mut self.quant_half_width),
            ("intensity_tolerance_ppm", &mut self.intensity_tolerance_ppm),
            ("isolation_margin", &mut self.isolation_margin),
            ("isolation_flank", &mut self.isolation_flank),
        ] {
            if let Some(value) = config.get_item(key)? {
                let value = value.extract::<f32>()?;
                if !(value.is_finite() && value >= 0.0) {
                    return Err(PyValueError::new_err(format!(
                        "{key} must be finite and not negative, got {value}"
                    )));
                }
                *field = value;
            }
        }
        Ok(())
    }
}

impl Default for QuantificationParameters {
    fn default() -> Self {
        Self::new()
    }
}
