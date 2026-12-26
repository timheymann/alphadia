"""Fragment competition between candidates that are close in precursor m/z, for overlapping isolation windows.

`alphadia.fragcomp.fragcomp.compete_for_fragments` lets the candidates of one isolation window compete. With overlapping
windows a precursor lies in several of them, and the window it is assigned to is arbitrary. In a Sciex ZT Scan run
every Q1 step is its own window of about 2.8 Th, 0.6 Th from the next one. Here the competitors of a candidate are
therefore all candidates within a precursor m/z distance, whatever window they were assigned to.
"""

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numba
import numpy as np
import pandas as pd

from alphadia.constants.keys import CalibCols
from alphadia.fragcomp.utils import add_frag_start_stop_idx, candidate_hash

if TYPE_CHECKING:
    from alphadia_search_rs import DIAData as DiaDataRust

logger = logging.getLogger(__name__)

# Peak widths and fragment mass errors needed to measure a fragment competition tolerance on the raw file. The first
# calibration rounds have fewer and use the fixed tolerances.
MIN_VALUES_FOR_COMPETITION_TOLERANCE = 200
# PSMs up to this q-value give the fragment mass errors that the fragment m/z tolerance is measured on.
COMPETITION_TOLERANCE_MAX_QVAL = 0.01
# The fragment m/z tolerance is this factor times the robust standard deviation (IQR / 1.349) of the mass errors.
COMPETITION_MASS_TOLERANCE_FACTOR = 2.5

# Classifier input of the Q1 profile block (search.q1_features, final round) that says whether the fragment signal
# of a PSM lies at its own precursor m/z along Q1, with the isotope- and background-aware transmission template.
Q1_POSITION_LLR = "q1iso_shift_llr"

# Number of fragment m/z two candidates need to have in common to compete, as in the Rust sweep.
MIN_SHARED_FRAGMENTS = 3


@numba.njit(cache=True)
def _sweep(  # noqa: PLR0913 # too many arguments
    order: np.ndarray,
    precursor_mz: np.ndarray,
    rt: np.ndarray,
    frag_start_idx: np.ndarray,
    frag_stop_idx: np.ndarray,
    fragment_mz: np.ndarray,
    q1_distance: float,
    rt_tol_seconds: float,
    mass_tol_ppm: float,
    min_shared_fragments: int,
    q1_resolved: np.ndarray,
    q1_min_separation: float,
) -> np.ndarray:
    """Return which candidates keep their fragments.

    The candidates are sorted by precursor m/z and `order` holds their indices, best first. Going through `order`, a
    candidate that is still valid removes every worse candidate within `q1_distance` and `rt_tol_seconds` that has at
    least `min_shared_fragments` fragment m/z in common with it. A worse candidate is not removed if its own fragment
    signal lies at its own precursor m/z along Q1 (`q1_resolved`) and its precursor is at least `q1_min_separation`
    from the better one: the two are then separate precursors that the quadrupole tells apart.
    """
    n = len(precursor_mz)
    valid = np.ones(n, np.bool_)
    rank = np.empty(n, np.int64)
    for r in range(n):
        rank[order[r]] = r
    for r in range(n):
        i = order[r]
        if not valid[i]:
            continue
        for direction in (-1, 1):
            j = i + direction
            while 0 <= j < n and abs(precursor_mz[j] - precursor_mz[i]) <= q1_distance:
                separated = (
                    q1_resolved[j]
                    and abs(precursor_mz[j] - precursor_mz[i]) >= q1_min_separation
                )
                if (
                    valid[j]
                    and rank[j] > r
                    and not separated
                    and abs(rt[i] - rt[j]) < rt_tol_seconds
                ):
                    n_shared = 0
                    for a in range(frag_start_idx[i], frag_stop_idx[i]):
                        for b in range(frag_start_idx[j], frag_stop_idx[j]):
                            if (
                                abs(fragment_mz[a] - fragment_mz[b])
                                / fragment_mz[a]
                                * 1e6
                                < mass_tol_ppm
                            ):
                                n_shared += 1
                    if n_shared >= min_shared_fragments:
                        valid[j] = False
                j += direction
    return valid


def compete_for_fragments_by_q1_distance(
    psm_df: pd.DataFrame,
    frag_df: pd.DataFrame,
    q1_distance: float,
    rt_tol_seconds: float,
    mass_tol_ppm: float,
    q1_separation_llr: float | None = None,
    q1_min_separation: float = 0.0,
) -> pd.DataFrame:
    """Remove PSMs that share fragments with a better PSM close in precursor m/z and retention time.

    With `q1_separation_llr` and the column `Q1_POSITION_LLR` in `psm_df` (the log likelihood of a PSM's Q1 profile at
    its own precursor m/z minus that at the best position, in nats, at most 0), a worse PSM keeps its fragments if
    that value is above `-q1_separation_llr` and its precursor is at least `q1_min_separation` Th from the better
    one: its fragment signal is where its own precursor is transmitted, so it is a second, co-eluting precursor and
    not a second reading of the better one's ions. A PSM that sits on a neighbour's ions has many ions at the wrong
    Q1 position and a strongly negative value.

    Parameters
    ----------
    psm_df
        The PSM dataframe with the columns `precursor_idx`, `rank`, `proba`, `mz_observed` and `rt_observed`.
    frag_df
        The fragment dataframe with the columns `precursor_idx`, `rank` and `mz_observed`.
    q1_distance
        Largest precursor m/z distance in Th at which two PSMs compete.
    rt_tol_seconds
        The retention time tolerance in seconds.
    mass_tol_ppm
        The fragment m/z tolerance in ppm.

    Returns
    -------
    pd.DataFrame
        The PSM dataframe, reduced to the PSMs that won their fragments. Row order is preserved.
    """
    psm_df = psm_df.copy()
    psm_df["_candidate_idx"] = candidate_hash(
        psm_df["precursor_idx"].to_numpy(), psm_df["rank"].to_numpy()
    )
    frag_df["_candidate_idx"] = candidate_hash(
        frag_df["precursor_idx"].to_numpy(), frag_df["rank"].to_numpy()
    )
    psm_df = add_frag_start_stop_idx(psm_df, frag_df).reset_index(drop=True)

    by_mz = np.argsort(
        psm_df[CalibCols.MZ_OBSERVED].to_numpy(dtype=np.float64), kind="stable"
    )
    # best first: lowest decoy probability, ties broken by the precursor index
    best_first = np.lexsort(
        (
            psm_df["precursor_idx"].to_numpy()[by_mz],
            psm_df["proba"].to_numpy()[by_mz],
        )
    ).astype(np.int64)
    if q1_separation_llr is not None and Q1_POSITION_LLR in psm_df.columns:
        q1_resolved = (
            psm_df[Q1_POSITION_LLR].to_numpy(dtype=np.float64) > -q1_separation_llr
        )[by_mz]
    else:
        q1_resolved = np.zeros(len(by_mz), dtype=np.bool_)
    valid_by_mz = _sweep(
        best_first,
        psm_df[CalibCols.MZ_OBSERVED].to_numpy(dtype=np.float64)[by_mz],
        psm_df[CalibCols.RT_OBSERVED].to_numpy(dtype=np.float32)[by_mz],
        psm_df["_frag_start_idx"].to_numpy(dtype=np.int64)[by_mz],
        psm_df["_frag_stop_idx"].to_numpy(dtype=np.int64)[by_mz],
        frag_df[CalibCols.MZ_OBSERVED].to_numpy(dtype=np.float32),
        q1_distance,
        rt_tol_seconds,
        mass_tol_ppm,
        MIN_SHARED_FRAGMENTS,
        q1_resolved,
        float(q1_min_separation),
    )
    valid = np.empty(len(by_mz), dtype=np.bool_)
    valid[by_mz] = valid_by_mz

    return psm_df.drop(columns=["_frag_start_idx", "_frag_stop_idx"])[valid]


def measured_competition_tolerances(
    psm_df: pd.DataFrame, frag_df: pd.DataFrame
) -> tuple[float | None, float | None]:
    """Measure the retention time and the fragment m/z tolerance of fragment competition on the competing PSMs.

    Returns
    -------
    rt_tolerance, mass_tolerance : float | None
        One elution peak FWHM in seconds, the median over the PSMs with a measured width, and
        `COMPETITION_MASS_TOLERANCE_FACTOR` times the robust standard deviation of the fragment mass errors of the
        targets up to `COMPETITION_TOLERANCE_MAX_QVAL`, in ppm. None for a tolerance with too few values to measure
        it on.
    """
    rt_tolerance = None
    if "fwhm_rt" in psm_df.columns:
        widths = psm_df["fwhm_rt"].to_numpy(dtype=np.float64)
        widths = widths[np.isfinite(widths) & (widths > 0)]
        if len(widths) >= MIN_VALUES_FOR_COMPETITION_TOLERANCE:
            rt_tolerance = float(np.median(widths))

    mass_tolerance = None
    if "mass_error" in frag_df.columns:
        confident = (psm_df["qval"].to_numpy() <= COMPETITION_TOLERANCE_MAX_QVAL) & (
            psm_df["_decoy"].to_numpy() == 0
        )
        is_confident = np.isin(
            candidate_hash(
                frag_df["precursor_idx"].to_numpy(), frag_df["rank"].to_numpy()
            ),
            candidate_hash(
                psm_df["precursor_idx"].to_numpy()[confident],
                psm_df["rank"].to_numpy()[confident],
            ),
        )
        mass_errors = frag_df["mass_error"].to_numpy()[is_confident]
        mass_errors = mass_errors[np.isfinite(mass_errors) & (mass_errors != 0)]
        if len(mass_errors) >= MIN_VALUES_FOR_COMPETITION_TOLERANCE:
            q25, q75 = np.percentile(mass_errors, [25, 75])
            mass_tolerance = COMPETITION_MASS_TOLERANCE_FACTOR * float(
                (q75 - q25) / 1.349
            )
    return rt_tolerance, mass_tolerance


@dataclass(frozen=True)
class Q1DistanceCompetition:
    """Fragment competition for raw data whose isolation windows overlap (Sciex ZT Scan).

    Attributes
    ----------
    q1_distance
        PSMs compete whose precursor m/z differ by at most this many Th.
    rt_tolerance
        Retention time tolerance in seconds, or "fwhm" for one elution peak FWHM of the raw file: the median of the
        `fwhm_rt` of the competing PSMs. Two precursors closer than one peak width are not resolved in time.
    """

    q1_distance: float
    rt_tolerance: float | Literal["fwhm"] = "fwhm"
    # what the last competition measured on the PSMs: "mass_sigma_ppm", the robust standard deviation of the fragment
    # mass errors of the confident targets (read by the scoring for search.mass_error_expected_units)
    measured: dict[str, float] = field(default_factory=dict, compare=False, repr=False)
    # see `compete_for_fragments_by_q1_distance`; None = every worse PSM that shares fragments is removed
    q1_separation_llr: float | None = None
    q1_min_separation: float = 0.0

    def compete(
        self, psm_df: pd.DataFrame, frag_df: pd.DataFrame, dia_data: "DiaDataRust"
    ) -> pd.DataFrame:
        """Return the PSMs that keep their fragments.

        The fragment m/z tolerance is measured on the PSMs (`measured_competition_tolerances`), and so is the
        retention time tolerance if it is "fwhm". Until the PSMs give enough values to measure them, the PSMs of one
        window group compete with the fixed tolerances of `alphadia.fragcomp.fragcomp.compete_for_fragments`.
        """
        # imported here: that module needs the compiled backend, which the sweep of this module does not
        from alphadia.fragcomp.fragcomp import compete_for_fragments

        rt_tolerance, mass_tolerance = measured_competition_tolerances(psm_df, frag_df)
        if self.rt_tolerance != "fwhm":
            rt_tolerance = float(self.rt_tolerance)
        n_before = len(psm_df)
        if rt_tolerance is None or mass_tolerance is None:
            psm_df = compete_for_fragments(psm_df, frag_df, dia_data)
            logger.info(
                "fragment competition within a window group and the fixed tolerances (too few PSMs to measure the "
                f"tolerances): {len(psm_df):,} of {n_before:,} PSMs kept"
            )
            return psm_df
        self.measured["mass_sigma_ppm"] = (
            mass_tolerance / COMPETITION_MASS_TOLERANCE_FACTOR
        )
        q1_rule = (
            self.q1_separation_llr is not None and Q1_POSITION_LLR in psm_df.columns
        )
        psm_df = compete_for_fragments_by_q1_distance(
            psm_df,
            frag_df,
            self.q1_distance,
            rt_tolerance,
            mass_tolerance,
            q1_separation_llr=self.q1_separation_llr,
            q1_min_separation=self.q1_min_separation,
        )
        logger.info(
            f"fragment competition within {self.q1_distance:.2f} Th, {rt_tolerance:.2f} s and "
            f"{mass_tolerance:.1f} ppm: {len(psm_df):,} of {n_before:,} PSMs kept"
            + (
                f" (a PSM whose Q1 profile lies at its own precursor m/z, within {self.q1_separation_llr:g} nats "
                f"of the best position, and at least {self.q1_min_separation:.2f} Th from the better PSM is kept)"
                if q1_rule
                else ""
            )
        )
        return psm_df
