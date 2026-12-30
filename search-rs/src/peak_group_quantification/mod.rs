//! Peak group quantification operates only on candidates scored at 1% FDR.
//!
//! Avoids storing memory-intensive fragment-level properties for all possible candidates
//! (e.g., 3M precursors × 3 candidates × target+decoy = 18M candidates) by quantifying
//! only the pre-filtered high-confidence subset.

use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::any_dia_data::{with_dia_data, AnyDIAData};
use crate::candidate::CandidateCollection;
use crate::{SpecLibFlat, SpecLibFlatQuantified};

mod algorithm;
pub mod background;
pub mod parameters;
#[cfg(test)]
mod tests;
pub use parameters::QuantificationParameters;

#[pyclass]
pub struct PeakGroupQuantification {
    params: QuantificationParameters,
}

#[pymethods]
impl PeakGroupQuantification {
    #[new]
    pub fn new(params: QuantificationParameters) -> Self {
        Self { params }
    }

    pub fn quantify(
        &self,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> SpecLibFlatQuantified {
        with_dia_data!(dia_data, |data| algorithm::quantify_generic(
            &self.params,
            data,
            lib,
            candidates
        ))
    }

    /// Elution peak width (FWHM in cycles) of every candidate from its summed fragment traces within
    /// `cycle_center ± background_outer_cycles`; 0 = not measurable. Unlike the `fwhm_rt` of the scoring, it is not
    /// limited to the candidate's own cycles. Meant for a sample of confident precursors, to set the cycles of the
    /// quantification of a run.
    pub fn elution_fwhm(
        &self,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> Vec<f32> {
        with_dia_data!(dia_data, |data| algorithm::elution_fwhm_generic(
            &self.params,
            data,
            lib,
            candidates
        ))
    }

    /// The library m/z and the observed m/z of each fragment in each cycle of the candidates, without the cycles that
    /// have no peak in the tolerance and the fragments with a profile correlation of at most `min_correlation`.
    pub fn fragment_centroids<'py>(
        &self,
        py: Python<'py>,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
        min_correlation: f32,
    ) -> (Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>) {
        let (mz_library, mz_observed): (Vec<f32>, Vec<f32>) =
            with_dia_data!(dia_data, |data| algorithm::fragment_centroids(
                &self.params,
                data,
                lib,
                candidates,
                min_correlation
            ))
            .into_iter()
            .unzip();
        (mz_library.into_pyarray(py), mz_observed.into_pyarray(py))
    }
}
