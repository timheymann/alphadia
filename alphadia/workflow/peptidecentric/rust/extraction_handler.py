"""Extraction handler of the Rust (alphadia-search-rs) backend."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from alphadia_search_rs import (
    CandidateCollection,
    FeatureSet,
    OptimizationContext,
    PeakGroupQuantification,
    PeakGroupScoring,
    PeakGroupSelection,
    QuantificationParameters,
    QValueSelection,
    ScoringParameters,
    SelectionParameters,
)
from alphadia_search_rs import DIAData as DiaDataRust

from alphadia.constants.keys import CalibCols
from alphadia.constants.settings import (
    QUANT_MS2_TOLERANCE,
    QUANT_MS2_TOLERANCE_MOBILITY,
)
from alphadia.fdr.fdr import CALIBRATION_CROSS_FIT_FOLDS, CROSS_FIT_FOLDS
from alphadia.raw_data.alpharaw_wrapper import DEFAULT_VALUE_NO_MOBILITY
from alphadia.reporting.reporting import Pipeline
from alphadia.search.python.scoring.scoring import (
    DEFAULT_PRECURSOR_COLUMNS,
    CandidateScoring,
)
from alphadia.utils import release_memory, trim_heap
from alphadia.workflow.config import Config
from alphadia.workflow.managers.fdr_manager import FDRManager
from alphadia.workflow.peptidecentric.column_name_handler import ColumnNameHandler
from alphadia.workflow.peptidecentric.extraction_handler import ExtractionHandler
from alphadia.workflow.peptidecentric.rust.library import RustSpectralLibrary
from alphadia.workflow.peptidecentric.rust.mapper import (
    FINAL_ROUND_EXCLUDED_FEATURES,
    candidates_of,
    parse_quantification,
    to_features_df,
)


# precursors on which the elution peak width of a run is measured, and the fewest measurable ones that make a width
ELUTION_FWHM_SAMPLE = 5000
ELUTION_FWHM_MIN_PRECURSORS = 50
# cycles on each side of the summed range from which the off-peak level is taken (as many as the fixed 5 to 20)
BACKGROUND_CYCLES = 16


def _is_final(feature_set: FeatureSet) -> bool:
    """Whether `feature_set` is one of the final round (`Full`, or `FullPerFragment` of backends that have it)."""
    return feature_set not in (FeatureSet.Calibration, FeatureSet.Ms1Calibration)


def quantification_cycles(fwhm_cycles: float, factor: float) -> dict[str, float | int]:
    """Return the cycles of the fragment quantification for an elution peak width.

    The sum covers `factor` x `fwhm_cycles` around the apex cycle (at least 3 cycles). The width is NOT rounded to
    whole cycles: the edge cycles count with the remaining fraction (`quant_half_width`, the range is
    2 x `quant_half_width` + 1 cycles). With few cycles per peak, rounding gave 3 cycles in some runs of an
    experiment and 5 in others (H032_E378: FWHM 1.57 and 1.64 cycles), which is a difference between runs that the
    sample does not have. The off-peak level comes from the `BACKGROUND_CYCLES` cycles beyond the range on each
    side. Keys are those of the backend's `QuantificationParameters`.
    """
    half_width = max(1.0, (factor * fwhm_cycles - 1) / 2)
    inner = int(np.ceil(half_width)) + 1
    return {
        "quant_half_width": float(half_width),
        "background_inner_cycles": inner,
        "background_outer_cycles": inner + BACKGROUND_CYCLES - 1,
    }


@dataclass(frozen=True)
class QuantRanges:
    """Ranges of the fragment intensity of the reported precursors that were measured on the raw file.

    Attributes
    ----------
    tolerance_ppm
        m/z window (+- ppm) of the fragment quantification, derived from the peak width measured on the raw file.
        None: `search.quant_tolerance_factor` x the MS2 tolerance of the search.
    isolation_margin
        m/z by which every isolation window is widened on each side (scanning quadrupole data,
        `ztscan.quant_q1_fwhm_factor`). 0: the windows of the search.
    isolation_flank
        m/z beyond the widened windows, on each side, from which the Q1 baseline of that intensity is taken
        (`ztscan.quant_q1_baseline_fwhm`). 0: no Q1 baseline.
    rt_fwhm_factor
        Retention time range in elution peak widths (FWHM) of the run, where the raw data type sets it
        (`ztscan.quant_rt_fwhm_factor`). None: `search.quant_rt_fwhm_factor`. 0: the fixed cycles.
    """

    tolerance_ppm: float | None = None
    isolation_margin: float = 0.0
    isolation_flank: float = 0.0
    rt_fwhm_factor: float | None = None


class RustExtractionHandler(ExtractionHandler):
    """Extraction handler using the Rust (alphadia-search-rs) backend.

    The candidates are a `CandidateCollection` from the selection to the quantification. Only the scored features for
    the FDR and the quantified precursors and fragments are DataFrames.
    """

    def __init__(
        self,
        config: Config,
        optimization_context: OptimizationContext,
        fdr_manager: FDRManager,
        reporter: Pipeline,
        column_name_handler: ColumnNameHandler,
        dia_data: DiaDataRust,
        spectral_library: RustSpectralLibrary,
        quant_ranges: QuantRanges | None = None,
        *,
        score_smoothing: bool = False,
        q1_transmission: tuple[float, float, list[float]] | None = None,
    ):
        """Initialize the handler.

        `spectral_library` holds the search values of the current calibration, see `RustSpectralLibrary.calibrated`.
        `quant_ranges` are the measured ranges of the fragment intensity of the reported precursors. With
        `score_smoothing`, the fragment correlations of the scoring are taken on XICs smoothed with a Gaussian of the
        calibrated elution peak width.
        """
        self._quant_ranges = quant_ranges or QuantRanges()
        self._score_smoothing = score_smoothing
        # the transmission of the quadrupole measured on the raw file, for the Q1 profile inputs; None = assumed shape
        self._q1_transmission = q1_transmission
        super().__init__(
            config,
            optimization_context,
            fdr_manager,
            reporter,
            column_name_handler,
            dia_data,
            spectral_library,
        )
        self._spectral_library: RustSpectralLibrary = spectral_library

    @property
    def spectral_library(self) -> RustSpectralLibrary:
        """The library view this handler searches, with the search values of its calibration."""
        return self._spectral_library

    def select_candidates(
        self, *, q_value_selection: QValueSelection | None
    ) -> CandidateCollection:
        """Select the candidates of the library.

        Parameters
        ----------
        q_value_selection : QValueSelection | None
            If given, the selection fits the selection score of this run on its high-confidence precursors and keeps the
            candidates down to its maximum q-value, see `alphadia_search_rs.QValueSelection`. None selects all
            candidates.
        """
        self._reporter.log_string(
            f"Extracting batch of {self._spectral_library.num_precursors} precursors",
            verbosity="progress",
        )
        self._log_parameters()

        selection_params = SelectionParameters()
        selection_params.update(
            {
                "fwhm_rt": self._optimization_context.fwhm_rt,
                "fwhm_mobility": self._optimization_context.fwhm_mobility,
                "top_k_fragments": self._config["search"]["top_k_fragments_selection"],
                "peak_length": self._config["search"]["quant_window"],
                "mass_tolerance": self._optimization_context.ms2_error,
                "rt_tolerance": self._optimization_context.rt_error,
                "mobility_tolerance": self._optimization_context.mobility_error,
                "candidate_count": self._optimization_context.num_candidates,
                "rt_prior": self._optimization_context.rt_prior,
                "mobility_prior": self._optimization_context.mobility_prior,
            }
        )

        candidates = PeakGroupSelection(selection_params).search(
            self._dia_data,
            self._spectral_library.speclib,
            q_value_selection,
        )
        if q_value_selection is None:
            selected_by = ""
        else:
            selected_by = (
                f" within a q-value of {q_value_selection.max_q_value} for "
                f"{len(q_value_selection.high_confidence_precursor_idx):,} high-confidence precursors"
            )
        self._reporter.log_string(
            f"Selected {len(candidates):,} candidates{selected_by}"
        )
        return candidates

    def score_candidates(
        self,
        candidates: CandidateCollection,
        feature_set: FeatureSet,
    ) -> pd.DataFrame:
        """Score candidates.

        Parameters
        ----------
        candidates : CandidateCollection
            Selected candidates
        feature_set : FeatureSet
            `FeatureSet.Calibration` for the calibration rounds, `FeatureSet.Ms1Calibration` for the MS1 calibration
            after them, `FeatureSet.Full` for the final round

        Returns
        -------
        pd.DataFrame
            precursors dataframe with results from scoring (= features)
        """
        if _is_final(feature_set):
            self._log_missing_ms1()

        scoring_params = ScoringParameters()
        scoring_params.update(
            {
                "top_k_fragments": self._config["search"]["top_k_fragments_scoring"],
                "mass_tolerance": self._optimization_context.ms2_error,
                "mobility_tolerance": self._optimization_context.mobility_error,
                "ms1_mass_tolerance": self._optimization_context.ms1_error,
                "feature_set": feature_set,
            }
        )
        if self._q1_transmission is not None and _is_final(feature_set):
            if hasattr(scoring_params, "has_q1_transmission"):
                scoring_params.update({"q1_transmission": self._q1_transmission})
            else:
                self._reporter.log_string(
                    "the backend takes no measured Q1 transmission: the Q1 profile inputs use its assumed shape",
                    verbosity="warning",
                )
        if (
            self._config["search"].get("window_comparison_q1", False)
            and self._q1_transmission is not None
            and _is_final(feature_set)
        ):
            # scanning quadrupole: precursors closer than half the transmission width share most of their windows,
            # so the window-share and scan-context inputs compare a candidate with all of them
            _, step, values = self._q1_transmission
            radius = 0.5 * step * sum(value >= 0.5 for value in values)  # noqa: PLR2004
            if not hasattr(scoring_params, "window_comparison_mz_radius"):
                self._reporter.log_string(
                    "search.window_comparison_q1: the backend has no window_comparison_mz_radius, candidates are "
                    "compared within one Q1 step",
                    verbosity="warning",
                )
            elif radius > 0:
                scoring_params.update({"window_comparison_mz_radius": radius})
                self._reporter.log_string(
                    f"window-share and scan-context inputs compare candidates within {radius:.2f} Th of precursor "
                    f"m/z (half the Q1 transmission width of this file) instead of within one Q1 step",
                    verbosity="progress",
                )
        if self._config["search"].get("apex_pooling", False) and _is_final(feature_set):
            # peaks several cycles wide: the apex-coincidence inputs count a fragment seen anywhere within half the
            # elution width of the apex, against flank windows of the same length
            fwhm_rt = float(self._optimization_context.fwhm_rt)
            if hasattr(scoring_params, "apex_pool_fwhm_rt") and np.isfinite(fwhm_rt) and fwhm_rt > 0:  # fmt: skip
                scoring_params.update({"apex_pool_fwhm_rt": fwhm_rt})
                self._reporter.log_string(
                    f"apex-coincidence inputs pooled over the cycles within half the elution FWHM ({fwhm_rt:.2f} s) "
                    f"of the apex",
                    verbosity="progress",
                )
        if self._config["search"].get("mass_error_expected_units", False) and _is_final(
            feature_set
        ):
            # profile data in ions: the mass error of a fragment in units of what its ions allow. Peak sigma from the
            # TOF peak width of this file, floor = the fragment mass error measured on the confident targets of the
            # last calibration round (an upper limit of the floor: it still holds the ion-count part)
            competition = getattr(self._fdr_manager, "_q1_distance_competition", None)
            floor = getattr(competition, "measured", {}).get("mass_sigma_ppm")
            tolerance_ppm = self._quant_ranges.tolerance_ppm
            if floor and tolerance_ppm and hasattr(scoring_params, "mass_error_sigma_ppm"):  # fmt: skip
                factor = self._config["ztscan"]["quant_tolerance_fwhm_factor"]
                peak_sigma = tolerance_ppm / factor / 2.3548
                scoring_params.update(
                    {"mass_error_sigma_ppm": [float(floor), float(peak_sigma), 500.0]}
                )
                self._reporter.log_string(
                    f"hyperscore_inverse_mass_error with mass errors in expected units: floor {floor:.2f} ppm, TOF "
                    f"peak sigma {peak_sigma:.2f} ppm at m/z 500, divided by the square root of the fragment's ions",
                    verbosity="progress",
                )
            else:
                self._reporter.log_string(
                    "search.mass_error_expected_units: no measured fragment mass error, TOF peak width or backend "
                    "support; mass errors stay in ppm",
                    verbosity="warning",
                )
        if self._config["search"].get("context_window_fwhm", False) and _is_final(
            feature_set
        ):
            # the detection and apex-coincidence blocks take their flank cycles (the chance level of a fragment) at a
            # distance in elution widths of this file instead of a fixed 3 cycles
            fwhm_rt = float(self._optimization_context.fwhm_rt)
            if np.isfinite(fwhm_rt) and fwhm_rt > 0:
                scoring_params.update({"fwhm_rt": fwhm_rt})
                self._reporter.log_string(
                    f"flank cycles of the detection and apex-coincidence inputs from the elution FWHM of this file "
                    f"({fwhm_rt:.2f} s): 1.2 x FWHM from the apex, context window 4 x FWHM on each side",
                    verbosity="progress",
                )
        if self._config["search"].get("mass_profile_pooling", False) and _is_final(
            feature_set
        ):
            # profile data: the mass-accuracy block reads a fragment over the elution peak, not the apex scan alone
            fwhm_rt = float(self._optimization_context.fwhm_rt)
            if not hasattr(scoring_params, "mass_pool_fwhm_rt"):
                self._reporter.log_string(
                    "search.mass_profile_pooling is set but the backend cannot pool the mass-accuracy block",
                    verbosity="warning",
                )
            elif np.isfinite(fwhm_rt) and fwhm_rt > 0:
                scoring_params.update({"mass_pool_fwhm_rt": fwhm_rt})
                self._reporter.log_string(
                    f"mass-accuracy inputs pooled over the cycles within half the elution FWHM ({fwhm_rt:.2f} s) "
                    "of the apex, chance level counted beside the tolerance window",
                    verbosity="progress",
                )
        if self._score_smoothing:
            # the kernel is the elution peak width of this file from the calibration (seconds)
            fwhm_rt = float(self._optimization_context.fwhm_rt)
            if not hasattr(scoring_params, "smooth_fwhm_rt"):
                self._reporter.log_string(
                    "search.score_smoothing is set but the backend cannot smooth the XICs of the scoring",
                    verbosity="warning",
                )
            elif np.isfinite(fwhm_rt) and fwhm_rt > 0:
                scoring_params.update({"smooth_fwhm_rt": fwhm_rt})
                if _is_final(feature_set):
                    self._reporter.log_string(
                        f"fragment correlations on XICs smoothed with a Gaussian of {fwhm_rt:.2f} s FWHM",
                        verbosity="progress",
                    )
        candidate_features = PeakGroupScoring(scoring_params).score(
            self._dia_data, self._spectral_library.speclib, candidates
        )
        if _is_final(feature_set):
            # the scoring threads leave free memory in the heap, which the next steps would otherwise add to
            trim_heap()
        features_df = to_features_df(candidate_features, self._spectral_library)
        del candidate_features
        if _is_final(feature_set):
            release_memory()
        return features_df

    def _log_missing_ms1(self) -> None:
        """Log why the MS1 features are 0, if the raw file has no MS1 scans or the library no isotope abundances."""
        if not self._dia_data.has_ms1:
            reason = "the raw file has no MS1 scans"
        elif not self._spectral_library.has_isotopes:
            reason = "the library has no isotope abundances (i_0, i_1, ...)"
        else:
            return
        self._reporter.log_string(
            f"The MS1 features are 0 for this raw file: {reason}.", verbosity="warning"
        )

    def quantify_candidates(
        self,
        candidates: CandidateCollection,
        precursor_fdr_df: pd.DataFrame | None,
        top_k_fragments: int | None = None,
        *,
        fragment_isotopes: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Quantify candidates using the Rust backend.

        Parameters
        ----------
        candidates : CandidateCollection
            The candidates to quantify. Their precursors must be in the spectral library of this handler.
        precursor_fdr_df : pd.DataFrame | None
            Post-FDR precursors. If given, the quantified precursors get their FDR columns.
        top_k_fragments : int, optional
            Number of fragments to quantify per precursor. If None, the quantification uses its default.
        fragment_isotopes : bool
            If True, each fragment whose M+1 peak cannot overlap a peak of a different ion gets one more fragment row
            for its M+1 peak. The `isotope` column tells the rows apart.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            The quantified precursors and fragments. Each precursor has the selection score and the peak group of its
            candidate.
        """
        quant_params = QuantificationParameters()
        if top_k_fragments is not None:
            quant_params.update({"top_k_fragments": top_k_fragments})
        quant_params.update({"fragment_isotopes": fragment_isotopes})
        quant_params.update(
            {
                "tolerance_ppm": QUANT_MS2_TOLERANCE_MOBILITY
                if self._dia_data.has_mobility
                else QUANT_MS2_TOLERANCE
            }
        )
        # Fragment intensity = the trace around the apex minus its off-peak level, read within a window as wide as
        # the peak (SCIEX_8600.md, 3.9): from the peak width measured on the file, or, for a file without that
        # measurement, a multiple of the MS2 tolerance of the search. The observed m/z, the mass error and the
        # correlation keep `tolerance_ppm`. A backend without these parameters ignores them.
        ranges = self._quant_ranges
        search_config = self._config.get("search", {})
        quant_params.update(
            {
                "background_subtraction": search_config.get(
                    "quant_background_subtraction", False
                ),
                "intensity_tolerance_ppm": ranges.tolerance_ppm
                if ranges.tolerance_ppm is not None
                else search_config.get("quant_tolerance_factor", 1.5)
                * self._optimization_context.ms2_error,
            }
        )
        # The ranges below apply to the reported precursors only (the call after the final FDR): the quantification
        # for fragment competition keeps the ranges of the search, so the identifications cannot depend on them.
        if precursor_fdr_df is not None:
            quant_params.update(
                {
                    "isolation_margin": ranges.isolation_margin,
                    "isolation_flank": ranges.isolation_flank,
                }
            )
            rt_factor = (
                ranges.rt_fwhm_factor
                if ranges.rt_fwhm_factor is not None
                else search_config.get("quant_rt_fwhm_factor", 0.0)
            )
            if rt_factor > 0:
                fwhm = self._elution_fwhm_cycles(
                    candidates, precursor_fdr_df, quant_params
                )
                if fwhm is not None:
                    cycles = quantification_cycles(fwhm, rt_factor)
                    quant_params.update(cycles)
                    n_sum = 2 * cycles["quant_half_width"] + 1
                    self._reporter.log_string(
                        f"fragment quantification over {n_sum:.2f} cycles = {n_sum / fwhm:.2f} x the elution FWHM of "
                        f"this file ({fwhm:.2f} cycles; asked for {rt_factor:g} x), off-peak level from the cycles "
                        f"{cycles['background_inner_cycles']} to {cycles['background_outer_cycles']} from the apex",
                        verbosity="progress",
                    )

        quantified_lib = PeakGroupQuantification(quant_params).quantify(
            self._dia_data, self._spectral_library.speclib, candidates
        )
        precursor_df, fragments_df = parse_quantification(
            quantified_lib, self._dia_data
        )

        precursor_df = self.add_columns_from_library(precursor_df)

        if precursor_fdr_df is not None:
            # The peak widths and the observed mobility come from scoring, not from quantification, so they are
            # carried over from the post-FDR precursors into the quantified output.
            scoring_columns = ["fwhm_rt"]
            if self._dia_data.has_mobility:
                scoring_columns += ["fwhm_mobility", CalibCols.MOBILITY_OBSERVED]
            precursor_df = precursor_df.merge(
                precursor_fdr_df[
                    ["precursor_idx", "rank", "qval", "proba", *scoring_columns]
                ],
                on=["precursor_idx", "rank"],
                how="left",
            )

        return precursor_df, fragments_df

    def _elution_fwhm_cycles(
        self,
        candidates: CandidateCollection,
        precursor_fdr_df: pd.DataFrame,
        quant_params: QuantificationParameters,
    ) -> float | None:
        """Return the elution peak width (FWHM, in cycles) of the run, or None where it cannot be measured.

        The median over the most confident target precursors at 1% FDR (at most `ELUTION_FWHM_SAMPLE`, lowest decoy
        probability first) of the width of their summed fragment trace. None with fewer than
        `ELUTION_FWHM_MIN_PRECURSORS` measurable widths or with a backend without the measurement.
        """
        quantification = PeakGroupQuantification(quant_params)
        if not hasattr(quantification, "elution_fwhm") or not hasattr(
            quant_params, "quant_half_width"
        ):
            self._reporter.log_string(
                "quant_rt_fwhm_factor is set but the backend cannot measure the elution peak width: "
                "fragment quantification keeps its fixed cycles",
                verbosity="warning",
            )
            return None
        confident = precursor_fdr_df[precursor_fdr_df["qval"] <= 0.01]  # noqa: PLR2004
        if "decoy" in confident.columns:
            confident = confident[confident["decoy"] == 0]
        confident = confident.nsmallest(ELUTION_FWHM_SAMPLE, "proba")
        widths = (
            np.asarray(
                quantification.elution_fwhm(
                    self._dia_data,
                    self._spectral_library.speclib,
                    candidates_of(candidates, confident),
                )
            )
            if len(confident) > 0
            else np.zeros(0)
        )
        widths = widths[widths > 0]
        if len(widths) < ELUTION_FWHM_MIN_PRECURSORS:
            self._reporter.log_string(
                f"elution peak width measurable on only {len(widths)} of {len(confident)} confident precursors: "
                "fragment quantification keeps its fixed cycles",
                verbosity="warning",
            )
            return None
        return float(np.median(widths))

    def add_columns_from_library(
        self, features_or_precursor_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Add relevant columns from spectral library to features or precursor dataframe.

        Parameters
        ----------
        features_or_precursor_df : pd.DataFrame
            DataFrame with features or precursors to add columns to

        Returns
        -------
        pd.DataFrame
            DataFrame with added columns
        """
        library = self._spectral_library
        rt_column = library.rt_column
        mobility_column = library.mobility_column
        precursor_mz_column = library.precursor_mz_column
        precursor_df_columns = DEFAULT_PRECURSOR_COLUMNS + ["elution_group_idx"]
        isotope_columns = [c for c in library.columns if c.startswith("i_")]
        library_columns = list(
            dict.fromkeys(
                precursor_df_columns
                + isotope_columns
                + [rt_column, mobility_column, precursor_mz_column]
            )
        )
        features_or_precursor_df = CandidateScoring.merge_precursor_data(
            features_or_precursor_df,
            library.get_precursor_df(
                features_or_precursor_df["precursor_idx"].to_numpy(),
                columns=library_columns,
            ),
            rt_column=rt_column,
            mobility_column=mobility_column,
            precursor_mz_column=precursor_mz_column,
            precursor_df_columns=precursor_df_columns,
        )

        features_or_precursor_df[CalibCols.MZ_OBSERVED] = features_or_precursor_df[
            CalibCols.MZ_LIBRARY
        ]  # required for transfer library building

        if not self._dia_data.has_mobility:
            # Data without ion mobility has no mobility peak. Later steps need these columns, so they get placeholder
            # values.
            features_or_precursor_df["fwhm_mobility"] = -1
            features_or_precursor_df[CalibCols.MOBILITY_OBSERVED] = (
                DEFAULT_VALUE_NO_MOBILITY
            )

        return features_or_precursor_df

    def perform_fdr(
        self,
        features_df: pd.DataFrame,
        fragments: pd.DataFrame | CandidateCollection,
        *,
        final_round: bool = False,
        max_qval: float | None = None,
    ) -> pd.DataFrame:
        """Perform FDR on the scored candidates.

        Parameters
        ----------
        features_df : pd.DataFrame
            DataFrame with features (scored candidates)
        fragments : pd.DataFrame | CandidateCollection
            The quantified fragments of all candidates of `features_df`, or these candidates. For candidates, only
            the candidates that enter fragment competition are quantified.
        final_round : bool, default=False
            Whether this is the FDR of the final search. It leaves `FINAL_ROUND_EXCLUDED_FEATURES` out, trains only on the
            most target-like candidate of each precursor and is cross-fitted in `CROSS_FIT_FOLDS` folds. A calibration
            round trains on all candidates, in `CALIBRATION_CROSS_FIT_FOLDS` folds.
        max_qval : float, optional
            Keep the precursors up to this q-value instead of `fdr.fdr`.

        Returns
        -------
        pd.DataFrame
            Post-FDR precursors up to the q-value threshold. Use `candidates_of` to select their candidates.
        """

        def fragments_of(psm_df: pd.DataFrame) -> pd.DataFrame:
            if isinstance(fragments, pd.DataFrame):
                return fragments
            # Fragment competition needs observed fragments, which scoring does not return.
            # Quantifying only the PSMs that enter competition avoids quantifying every candidate.
            _, fragments_df = self.quantify_candidates(
                candidates_of(fragments, psm_df), None
            )
            return fragments_df

        excluded_columns: tuple[str, ...] = ()
        if final_round:
            prefixes = tuple(
                self._config["fdr"].get("excluded_classifier_features", None) or ()
            )
            by_option = tuple(
                column
                for column in features_df.columns
                if prefixes and column.startswith(prefixes)
            )
            if by_option:
                self._reporter.log_string(
                    f"fdr.excluded_classifier_features: the classifier does not read {len(by_option)} scored columns "
                    f"({', '.join(prefixes)})",
                    verbosity="progress",
                )
            excluded_columns = FINAL_ROUND_EXCLUDED_FEATURES + by_option

        precursor_fdr_df = self._fdr_manager.cross_fit_predict(
            features_df,
            n_folds=CROSS_FIT_FOLDS if final_round else CALIBRATION_CROSS_FIT_FOLDS,
            competitive=self._config["fdr"]["competitive_scoring"],
            fragment_provider=fragments_of,
            excluded_columns=excluded_columns,
            train_on_best_candidate=final_round,
        )
        return precursor_fdr_df[
            precursor_fdr_df["qval"]
            <= (self._config["fdr"]["fdr"] if max_qval is None else max_qval)
        ]
