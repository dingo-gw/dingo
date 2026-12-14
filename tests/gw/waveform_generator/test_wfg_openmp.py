"""Tests for the single OpenMP thread used for precessing IMRPhenomXP.

In lalsimulation builds with OpenMP, these approximants are not reproducible with more
than one thread (https://git.ligo.org/lscsoft/lalsuite/-/issues/627). The lalsuite
wheel from PyPI has no OpenMP, so the first test checks that the limit is applied,
independently of the build.
"""

from contextlib import contextmanager

import numpy as np
import pytest

from dingo.gw.domains import UniformFrequencyDomain
from dingo.gw.waveform_generator import WaveformGenerator
from dingo.gw.waveform_generator import waveform_generator as wfg_module

PARAMETERS = {
    "mass_1": 50.0,
    "mass_2": 30.0,
    "a_1": 0.6,
    "a_2": 0.5,
    "tilt_1": 1.2,
    "tilt_2": 0.9,
    "phi_12": 1.0,
    "phi_jl": 2.0,
    "theta_jn": 1.1,
    "phase": 0.6,
    "luminosity_distance": 100.0,
    "geocent_time": 0.0,
}


@pytest.fixture
def domain():
    return UniformFrequencyDomain(f_min=20.0, f_max=512.0, delta_f=0.25)


class RecordingController:
    """Stands in for the ThreadpoolController and records the limits requested."""

    def __init__(self):
        self.limits = []

    @contextmanager
    def limit(self, **kwargs):
        self.limits.append(kwargs)
        yield


@pytest.mark.parametrize(
    "approximant, limited",
    [
        ("IMRPhenomXP", True),
        ("IMRPhenomXP_NRTidalv2", True),
        ("IMRPhenomXP_NRTidalv3", True),
        ("IMRPhenomXPHM", False),
        ("IMRPhenomPv2", False),
    ],
)
def test_single_openmp_thread_for_affected_approximants(
    approximant, limited, domain, monkeypatch
):
    controller = RecordingController()
    monkeypatch.setattr(wfg_module, "THREADPOOL_CONTROLLER", controller)
    parameters = dict(PARAMETERS)
    if "NRTidal" in approximant:
        parameters.update(mass_1=1.5, mass_2=1.3, lambda_1=400.0, lambda_2=300.0)
    wfg = WaveformGenerator(approximant=approximant, domain=domain, f_ref=20.0)
    wfg.generate_hplus_hcross(parameters)
    if limited:
        assert controller.limits == [{"limits": 1, "user_api": "openmp"}]
    else:
        assert controller.limits == []


def test_repeated_calls_identical(domain):
    """Fails without the limit in a lalsimulation build with OpenMP and more than one
    thread; always passes with the PyPI wheel."""
    wfg = WaveformGenerator(approximant="IMRPhenomXP", domain=domain, f_ref=20.0)
    reference = wfg.generate_hplus_hcross(PARAMETERS)
    for _ in range(5):
        pol = wfg.generate_hplus_hcross(PARAMETERS)
        for k in reference:
            np.testing.assert_array_equal(pol[k], reference[k])
