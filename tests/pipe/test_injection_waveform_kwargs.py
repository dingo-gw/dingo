"""Optional waveform parameters for DINGO injections, from injection-waveform-arguments."""

import pytest

from dingo.gw.domains import UniformFrequencyDomain
from dingo.gw.waveform_generator import WaveformGenerator
from dingo.pipe.data_generation import get_injection_waveform_kwargs


def test_no_injection_waveform_arguments():
    assert get_injection_waveform_kwargs(None) == (None, {})


def test_waveform_kwargs_from_injection_waveform_arguments():
    mode_array, waveform_kwargs = get_injection_waveform_kwargs(
        "{PhenomXPrecVersion: 320, PhenomXHMReleaseVersion: 122022, "
        "mode_array: [[2, 2], [2, -2]]}"
    )
    assert mode_array == [(2, 2), (2, -2)]
    assert waveform_kwargs == {
        "PhenomXPrecVersion": 320,
        "PhenomXHMReleaseVersion": 122022,
    }


def test_arguments_that_are_not_waveform_kwargs():
    """bilby_pipe's own waveform arguments and None entries are dropped."""
    mode_array, waveform_kwargs = get_injection_waveform_kwargs(
        "{reference_frequency: 20, minimum_frequency: 20, pn_phase_order: -1, "
        "mode_array: None, PhenomXPrecVersion: None, PhenomXHMReleaseVersion: 122019}"
    )
    assert mode_array is None
    assert waveform_kwargs == {"PhenomXHMReleaseVersion": 122019}


def test_unknown_injection_waveform_argument_is_an_error():
    wfg = WaveformGenerator(
        approximant="IMRPhenomXPHM",
        domain=UniformFrequencyDomain(f_min=20.0, f_max=512.0, delta_f=0.25),
        f_ref=20.0,
    )
    _, waveform_kwargs = get_injection_waveform_kwargs("{postadiabatic: False}")
    wfg.waveform_kwargs.update(waveform_kwargs)
    with pytest.raises(ValueError, match="Unknown waveform kwargs.*postadiabatic"):
        wfg._check_waveform_kwargs()
