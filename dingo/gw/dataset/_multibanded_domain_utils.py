"""Shared utilities for generating and evaluating MultibandedFrequencyDomain settings."""

from copy import deepcopy
from typing import Dict

import lal
import numpy as np

from dingo.gw.prior import build_prior_with_defaults
from dingo.gw.transforms import factor_fiducial_waveform

# Largest light travel time from the geocenter to a detector, 21 ms.
EARTH_CROSSING_TIME = lal.REARTH_SI / lal.C_SI


def build_extreme_prior(settings: dict):
    """Build a BBH prior with extreme parameter values to stress-test multibanding.

    Fixes ``chirp_mass`` to its minimum prior value. All other parameters are sampled
    from the distributions specified in ``settings``. The extreme time shifts are
    applied to the waveforms by :func:`time_shift_polarizations`.

    Parameters
    ----------
    settings : dict
        Dataset settings dict containing an ``'intrinsic_prior'`` key. Not modified.

    Returns
    -------
    BBHPriorDict
        Prior with ``chirp_mass`` fixed at its minimum.
    """
    nominal_prior = build_prior_with_defaults(settings["intrinsic_prior"])
    extreme_settings = deepcopy(settings["intrinsic_prior"])
    # Pin the chirp mass to (essentially) its minimum -- the longest, hardest-to-decimate
    # signal. A bare scalar would become a bilby DeltaFunction, which breaks the
    # *constrained* sampling required by the mass_1/mass_2 Constraint priors (it raises
    # "non-broadcastable output operand with shape ()" in PriorDict.sample). A
    # negligibly narrow Uniform samples cleanly while keeping every draw at the minimum.
    mc_min = nominal_prior["chirp_mass"].minimum
    extreme_settings["chirp_mass"] = (
        f"bilby.core.prior.Uniform(minimum={mc_min}, maximum={mc_min * (1 + 1e-9)})"
    )
    return build_prior_with_defaults(extreme_settings)


def median_mismatch_per_case(
    mismatches: np.ndarray,
    num_samples: int,
    settings: dict,
    chirp_mass_proxy_offset: float = 0.0,
) -> Dict[str, float]:
    """Median mismatch in each of the cases that the rows alternate between.

    The rows alternate between the two ends of the time prior in pairs
    (:func:`time_shift_polarizations`) and, for a dataset with `phase_heterodyning`
    and a nonzero ``chirp_mass_proxy_offset``, between the two sides of the
    chirp-mass kernel by single rows (:func:`heterodyne_polarizations`). A mismatch
    target must hold in the worst case, the largest of these medians, and not on the
    mixture of the cases.

    Parameters
    ----------
    mismatches : np.ndarray
        1D array of mismatch values, ``num_samples`` per polarization.
    num_samples : int
        Number of waveform samples (rows).
    settings : dict
        Dataset settings.
    chirp_mass_proxy_offset : float
        Offset of the heterodyne chirp mass, as in :func:`heterodyne_polarizations`.
        Default: 0.

    Returns
    -------
    Dict[str, float]
        Median mismatch of each case, by its description.
    """
    rows = np.arange(num_samples)
    case = np.where(rows // 2 % 2 == 0, "upper", "lower")
    case = np.char.add(case, " end of the time prior")
    heterodyning = settings.get("compression", {}).get("phase_heterodyning")
    if heterodyning is not None and chirp_mass_proxy_offset != 0:
        offset = np.where(
            rows % 2 == 0, ", chirp mass + offset", ", chirp mass - offset"
        )
        case = np.char.add(case, offset)
    per_pol = np.reshape(mismatches, (-1, num_samples))
    return {c: float(np.median(per_pol[:, case == c])) for c in np.unique(case)}


def print_mismatch_stats(
    mismatches: np.ndarray,
    num_samples: int,
    settings: dict,
    chirp_mass_proxy_offset: float = 0.0,
) -> None:
    """Print a summary of mismatch statistics to stdout.

    The median is that of the worst case of :func:`median_mismatch_per_case`, the
    one the domain tool compares with its target; the other statistics are over all
    waveforms.

    Parameters
    ----------
    mismatches : np.ndarray
        1D array of mismatch values, ``num_samples`` per polarization.
    num_samples : int
        Number of waveform samples used, reported in the header line.
    settings : dict
        Dataset settings.
    chirp_mass_proxy_offset : float
        Offset of the heterodyne chirp mass, as in :func:`heterodyne_polarizations`.
        Default: 0.
    """
    medians = median_mismatch_per_case(
        mismatches, num_samples, settings, chirp_mass_proxy_offset
    )
    print("\nMismatches between UFD waveforms and MFD waveforms interpolated to UFD.")
    print(
        "This is a conservative estimate of the MFD performance when training networks."
    )
    print(f"num_samples = {num_samples}")
    print(f"  Mean mismatch = {np.mean(mismatches)}")
    print(f"  Standard deviation = {np.std(mismatches)}")
    print(f"  Max mismatch = {np.max(mismatches)}")
    print(f"  Median mismatch = {max(medians.values())}, the largest of")
    for case, median in medians.items():
        print(f"    {case} -> {median}")
    print("  Percentiles:")
    print(f"    99    -> {np.percentile(mismatches, 99)}")
    print(f"    99.9  -> {np.percentile(mismatches, 99.9)}")
    print(f"    99.99 -> {np.percentile(mismatches, 99.99)}")


def time_shift_polarizations(
    polarizations: Dict[str, np.ndarray],
    domain,
    geocent_time_min: float,
    geocent_time_max: float,
) -> Dict[str, np.ndarray]:
    """Time-shift the waveforms (one row per sample) to the ends of the time prior.

    The waveform generator places the merger at t = 0; training shifts it to the
    arrival time at each detector. The largest shifts are the ends of the
    ``geocent_time`` prior, each extended by the light travel time from the geocenter
    to a detector (at most the Earth's radius / c = 21 ms). A signal's own phase slope
    adds to the shift at one end and cancels against it at the other, so both ends
    must be represented: rows alternate in pairs, rows 0 and 1 at the upper end, rows
    2 and 3 at the lower end, and so on. (Pairs, because the chirp-mass offset of
    :func:`heterodyne_polarizations` alternates by single rows.)

    The shift is that of the training path (ProjectOntoDetectors),
    ``domain.time_translate_signal``.

    Parameters
    ----------
    polarizations : Dict[str, np.ndarray]
        Waveforms on ``domain``, shape ``(num_samples, len(domain()))`` per key.
    domain
        Frequency domain of the waveforms.
    geocent_time_min, geocent_time_max : float
        Bounds of the ``geocent_time`` prior used in training, in seconds.

    Returns
    -------
    Dict[str, np.ndarray]
        Time-shifted waveforms.
    """
    num_samples = len(next(iter(polarizations.values())))
    dt = np.where(
        np.arange(num_samples) // 2 % 2 == 0,
        geocent_time_max + EARTH_CROSSING_TIME,
        geocent_time_min - EARTH_CROSSING_TIME,
    )
    return {k: domain.time_translate_signal(v, dt) for k, v in polarizations.items()}


def heterodyne_polarizations(
    polarizations: Dict[str, np.ndarray],
    domain,
    parameters,
    settings: dict,
    chirp_mass_proxy_offset: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Heterodyne the generated waveforms used as network input when the dataset
    settings specify `phase_heterodyning` under `compression` (DINGO-BNS).

    A chirp-mass-conditioned network sees data heterodyned at the *proxy*, which
    differs from the true chirp mass by up to the width of the GNPE kernel; the
    residual oscillation, which sets the decimation, grows with that offset. The
    waveforms are therefore heterodyned at ``chirp_mass +- chirp_mass_proxy_offset``,
    the edges of the kernel, with the sign alternating by row (even rows +, odd rows
    -): the offset term of the
    residual phase flips sign with the offset and adds to or cancels against the
    post-Newtonian remainder, so the two sides of the kernel are decimated
    differently and both must be represented. Without `phase_heterodyning` the
    waveforms are returned unchanged.

    Parameters
    ----------
    polarizations : Dict[str, np.ndarray]
        Waveforms on ``domain``, shape ``(num_samples, len(domain()))`` per key.
    domain
        Frequency domain of the waveforms.
    parameters : pd.DataFrame
        Waveform parameters, one row per sample (``chirp_mass``, and ``mass_ratio``
        for second-order heterodyning).
    settings : dict
        Dataset settings.
    chirp_mass_proxy_offset : float
        Magnitude of the offset of the heterodyne chirp mass from the true one, in
        solar masses. Default: 0.

    Returns
    -------
    Dict[str, np.ndarray]
        Heterodyned (or unchanged) waveforms.
    """
    heterodyning = settings.get("compression", {}).get("phase_heterodyning")
    if heterodyning is None:
        return polarizations
    sign = (-1.0) ** np.arange(len(parameters))
    chirp_mass = parameters["chirp_mass"].to_numpy() + sign * chirp_mass_proxy_offset
    mass_ratio = (
        parameters["mass_ratio"].to_numpy() if "mass_ratio" in parameters else None
    )
    return {
        k: factor_fiducial_waveform(v, domain, chirp_mass, mass_ratio, **heterodyning)
        for k, v in polarizations.items()
    }
