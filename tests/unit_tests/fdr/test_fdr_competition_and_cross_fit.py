"""Tolerances and fall-back of the fragment competition by Q1 distance (the cross-fit is upstream's and tested there)."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from alphadia.fragcomp import q1_distance
from alphadia.fragcomp.q1_distance import (
    Q1DistanceCompetition,
    measured_competition_tolerances,
)

pytest.importorskip("alphadia_search_rs")


def _gen_competing_dfs(
    n_psms: int = 400, fwhm_rt: float = 4.0, mass_error_sd: float = 2.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make PSMs as fragment competition gets them, targets at 1% FDR with a peak width, and their fragments."""
    rng = np.random.default_rng(0)
    psm_df = pd.DataFrame(
        {
            "precursor_idx": np.arange(n_psms),
            "rank": 0,
            "proba": np.linspace(0.0, 0.5, n_psms),
            "qval": 0.001,
            "_decoy": 0.0,
            "mz_observed": np.linspace(400.0, 600.0, n_psms),
            "rt_observed": np.linspace(0.0, 1000.0, n_psms),
            "fwhm_rt": fwhm_rt,
        }
    )
    frag_df = pd.DataFrame(
        {
            "precursor_idx": np.repeat(np.arange(n_psms), 3),
            "rank": 0,
            "mz_observed": 500.0,
            "mass_error": rng.normal(0.0, mass_error_sd, 3 * n_psms),
        }
    )
    return psm_df, frag_df


def test_measured_competition_tolerances_are_the_peak_width_and_the_mass_error_spread():
    """Test that the tolerances are one elution FWHM and 2.5 robust standard deviations of the fragment mass errors."""
    # Given: PSMs with 4 s wide peaks and fragment mass errors with a standard deviation of 2 ppm
    psm_df, frag_df = _gen_competing_dfs(fwhm_rt=4.0, mass_error_sd=2.0)

    # When: the tolerances are measured
    rt_tolerance, mass_tolerance = measured_competition_tolerances(psm_df, frag_df)

    # Then
    assert rt_tolerance == 4.0
    assert mass_tolerance == pytest.approx(2.5 * 2.0, rel=0.15)


def test_measured_competition_tolerances_use_only_confident_targets_for_the_mass_error():
    """Test that fragments of decoys and of PSMs above 1% FDR do not enter the fragment m/z tolerance."""
    # Given: PSMs of which the second half are decoys or above 1% FDR, with 10x wider fragment mass errors
    psm_df, frag_df = _gen_competing_dfs(n_psms=800, mass_error_sd=2.0)
    psm_df.loc[400:599, "_decoy"] = 1.0
    psm_df.loc[600:, "qval"] = 0.05
    frag_df.loc[frag_df["precursor_idx"] >= 400, "mass_error"] *= 10

    # When: the tolerances are measured
    _, mass_tolerance = measured_competition_tolerances(psm_df, frag_df)

    # Then: the wide errors do not count
    assert mass_tolerance == pytest.approx(2.5 * 2.0, rel=0.15)


def test_measured_competition_tolerances_are_none_with_too_few_values():
    """Test that a tolerance is not measured on fewer values than the minimum."""
    # Given: fewer PSMs than the minimum number of peak widths, with enough fragments for the mass error
    n_psms = q1_distance.MIN_VALUES_FOR_COMPETITION_TOLERANCE - 1
    psm_df, frag_df = _gen_competing_dfs(n_psms=n_psms)

    # When: the tolerances are measured
    rt_tolerance, mass_tolerance = measured_competition_tolerances(psm_df, frag_df)

    # Then: only the fragment m/z tolerance is measured
    assert rt_tolerance is None
    assert mass_tolerance is not None


def test_competition_by_q1_distance_uses_the_measured_tolerances():
    """Test that PSMs compete by precursor m/z, with tolerances measured on the PSMs."""
    # Given: PSMs with 4 s wide peaks and fragment mass errors with a standard deviation of 2 ppm
    psm_df, frag_df = _gen_competing_dfs(fwhm_rt=4.0, mass_error_sd=2.0)

    # When: fragment competition runs with a Q1 distance
    with patch.object(
        q1_distance,
        "compete_for_fragments_by_q1_distance",
        side_effect=lambda psm_df, *_, **__: psm_df,
    ) as mock_compete_q1:
        Q1DistanceCompetition(q1_distance=1.2).compete(psm_df, frag_df, None)

    # Then: the competition by Q1 distance gets 1.2 Th, one elution FWHM and the measured fragment m/z tolerance
    distance, rt_tol_seconds, mass_tol_ppm = mock_compete_q1.call_args.args[2:]
    assert distance == 1.2
    assert rt_tol_seconds == 4.0
    assert mass_tol_ppm == pytest.approx(5.0, rel=0.15)


def test_competition_by_q1_distance_falls_back_to_the_window_group_with_too_few_psms():
    """Test that the PSMs of a window group compete with the fixed tolerances until the tolerances can be measured."""
    # Given: too few PSMs to measure the tolerances on
    psm_df, frag_df = _gen_competing_dfs(n_psms=20)

    # When: fragment competition runs with a Q1 distance
    with (
        patch.object(
            q1_distance, "compete_for_fragments_by_q1_distance"
        ) as mock_compete_q1,
        patch(
            "alphadia.fragcomp.fragcomp.compete_for_fragments",
            side_effect=lambda psm_df, *_: psm_df,
        ) as mock_compete,
    ):
        Q1DistanceCompetition(q1_distance=1.2).compete(psm_df, frag_df, None)

    # Then
    mock_compete_q1.assert_not_called()
    mock_compete.assert_called_once()
