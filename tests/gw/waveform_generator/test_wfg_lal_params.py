"""Tests for optional LAL waveform parameters (waveform kwargs) and the mode array."""

import pickle
from multiprocessing import Pool

import lal
import lalsimulation as LS
import numpy as np
import pandas as pd
import pytest

from dingo.gw.dataset.generate_dataset import generate_dataset
from dingo.gw.domains import UniformFrequencyDomain
from dingo.gw.gwutils import get_mismatch
from dingo.gw.waveform_generator import (
    NewInterfaceWaveformGenerator,
    WaveformGenerator,
    generate_waveforms_parallel,
    sum_contributions_m,
)
from dingo.gw.waveform_generator.waveform_generator import get_lal_params

ASD_FILE = "aLIGO_ZERO_DET_high_P_asd.txt"
# The SpinTaylor version of IMRPhenomXPHM (arXiv:2312.10025).
SPIN_TAYLOR = {"PhenomXPrecVersion": 320, "PhenomXHMReleaseVersion": 122022}
# MSA angles. Used for comparison, since the default depends on the LAL version.
MSA = {"PhenomXPrecVersion": 223, "PhenomXHMReleaseVersion": 122022}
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


@pytest.fixture
def xphm(domain):
    def build(**kwargs):
        return WaveformGenerator(
            approximant="IMRPhenomXPHM", domain=domain, f_ref=20.0, **kwargs
        )

    return build


def test_spin_taylor_kwargs_change_the_waveform(xphm, domain):
    """The SpinTaylor kwargs change the waveform, to what LALSimulation returns."""
    h_default = xphm(**MSA).generate_hplus_hcross(PARAMETERS)
    wfg = xphm(**SPIN_TAYLOR)
    h_spin_taylor = wfg.generate_hplus_hcross(PARAMETERS)

    lal_params = wfg.lal_params
    assert LS.SimInspiralWaveformParamsLookupPhenomXPrecVersion(lal_params) == 320
    assert (
        LS.SimInspiralWaveformParamsLookupPhenomXHMReleaseVersion(lal_params) == 122022
    )
    for pol in ["h_plus", "h_cross"]:
        mismatch = get_mismatch(
            h_default[pol], h_spin_taylor[pol], domain, asd_file=ASD_FILE
        )
        assert mismatch > 1e-4

    # Direct LALSimulation call with a dictionary set by hand.
    reference = lal.CreateDict()
    LS.SimInspiralWaveformParamsInsertPhenomXPrecVersion(reference, 320)
    LS.SimInspiralWaveformParamsInsertPhenomXHMReleaseVersion(reference, 122022)
    parameters_lal, _ = xphm()._convert_parameters(
        {**PARAMETERS, "f_ref": 20.0}, reference, return_target_function=True
    )
    h_reference = xphm().generate_FD_waveform(parameters_lal, LS.SimInspiralFD)
    for pol in ["h_plus", "h_cross"]:
        np.testing.assert_array_equal(h_spin_taylor[pol], h_reference[pol])


def test_each_spin_taylor_kwarg_is_used(xphm):
    """Changing either of the two keywords changes the waveform."""
    h_spin_taylor = xphm(**SPIN_TAYLOR).generate_hplus_hcross(PARAMETERS)["h_plus"]
    for kwargs in [{"PhenomXPrecVersion": 223}, {"PhenomXHMReleaseVersion": 122019}]:
        h = xphm(**{**SPIN_TAYLOR, **kwargs}).generate_hplus_hcross(PARAMETERS)
        assert not np.array_equal(h["h_plus"], h_spin_taylor), kwargs


def test_mode_array_is_mode_list(xphm):
    modes = [(2, 2), (2, -2)]
    h_all = xphm(**SPIN_TAYLOR).generate_hplus_hcross(PARAMETERS)
    h_list = xphm(mode_list=modes, **SPIN_TAYLOR).generate_hplus_hcross(PARAMETERS)
    wfg = xphm(mode_array=[[2, 2], [2, -2]], **SPIN_TAYLOR)
    h_array = wfg.generate_hplus_hcross(PARAMETERS)

    assert wfg.mode_list == modes
    assert wfg.waveform_kwargs == SPIN_TAYLOR
    for pol in ["h_plus", "h_cross"]:
        np.testing.assert_array_equal(h_array[pol], h_list[pol])
        assert not np.array_equal(h_array[pol], h_all[pol])

    # The same modes may be given twice, different ones may not.
    xphm(mode_list=modes, mode_array=[[2, -2], [2, 2]])
    with pytest.raises(ValueError, match="mode_list"):
        xphm(mode_list=modes, mode_array=[[3, 3]])


def test_unknown_waveform_kwargs_raise(xphm):
    """A misspelled keyword must not silently give the default waveform."""
    with pytest.raises(ValueError, match="Unknown waveform kwargs.*PhenomXPrecVerson"):
        xphm(PhenomXPrecVerson=320)
    with pytest.raises(ValueError, match="Invalid waveform kwargs"):
        xphm(PhenomXPrecVersion="320")


def test_generator_settings_are_not_waveform_kwargs(xphm):
    """new_interface is part of the waveform generator settings of a dataset."""
    wfg = xphm(new_interface=False, **SPIN_TAYLOR)
    assert wfg.waveform_kwargs == SPIN_TAYLOR
    assert xphm().lal_params is None


def test_get_lal_params():
    lal_params = get_lal_params([(2, 2), (3, 3)], PhenomXPrecVersion=320)
    assert LS.SimInspiralWaveformParamsLookupPhenomXPrecVersion(lal_params) == 320
    mode_array = LS.SimInspiralWaveformParamsLookupModeArray(lal_params)
    assert LS.SimInspiralModeArrayIsModeActive(mode_array, 3, 3) == 1
    assert LS.SimInspiralModeArrayIsModeActive(mode_array, 2, 1) == 0


def test_generator_with_lal_params_can_be_pickled(xphm):
    """Generating waveforms in a pool pickles the generator."""
    wfg = xphm(mode_list=[(2, 2), (2, -2)], **SPIN_TAYLOR)
    h = wfg.generate_hplus_hcross(PARAMETERS)["h_plus"]
    wfg_copy = pickle.loads(pickle.dumps(wfg))
    np.testing.assert_array_equal(
        wfg_copy.generate_hplus_hcross(PARAMETERS)["h_plus"], h
    )
    with Pool(2) as pool:
        polarizations = generate_waveforms_parallel(
            wfg, pd.DataFrame([PARAMETERS] * 2), pool
        )
    np.testing.assert_array_equal(polarizations["h_plus"][1], h)


@pytest.mark.parametrize("use_dft_phase_decomposition", [True, False])
def test_waveform_kwargs_in_hplus_hcross_m(xphm, domain, use_dft_phase_decomposition):
    """Both routes to the m-components use the waveform kwargs."""
    kwargs = dict(
        spin_conversion_phase=0.0,
        use_dft_phase_decomposition=use_dft_phase_decomposition,
    )
    wfg = xphm(**kwargs, **SPIN_TAYLOR)
    h_default = xphm(**kwargs, **MSA).generate_hplus_hcross(PARAMETERS)
    h = wfg.generate_hplus_hcross(PARAMETERS)
    h_sum = sum_contributions_m(wfg.generate_hplus_hcross_m(PARAMETERS))

    for pol in ["h_plus", "h_cross"]:
        mismatch = get_mismatch(h[pol], h_sum[pol], domain, asd_file=ASD_FILE)
        mismatch_default = get_mismatch(
            h_default[pol], h_sum[pol], domain, asd_file=ASD_FILE
        )
        assert mismatch < 1e-4
        assert mismatch_default > 10 * mismatch


def test_waveform_kwargs_from_dataset_settings():
    """Waveform kwargs in the waveform_generator settings of a dataset."""
    settings = {
        "domain": {
            "type": "UniformFrequencyDomain",
            "f_min": 20.0,
            "f_max": 512.0,
            "delta_f": 0.25,
        },
        "waveform_generator": {
            "approximant": "IMRPhenomXPHM",
            "f_ref": 20.0,
            "spin_conversion_phase": 0.0,
        },
        "intrinsic_prior": {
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
        },
        "num_samples": 1,
    }
    settings["waveform_generator"].update(MSA)
    h_default = generate_dataset(settings, num_processes=1).polarizations["h_plus"]
    settings["waveform_generator"].update(SPIN_TAYLOR)
    h_spin_taylor = generate_dataset(settings, num_processes=1).polarizations["h_plus"]
    assert not np.array_equal(h_default, h_spin_taylor)


def test_waveform_kwargs_for_gwsignal(domain):
    """Waveform kwargs are passed on to gwsignal. lmax_nyquist is 2 by default."""
    kwargs = dict(approximant="SEOBNRv5PHM", domain=domain, f_ref=20.0)
    wfg = NewInterfaceWaveformGenerator(**kwargs, new_interface=True)
    assert wfg.extra_wf_kwargs == {"lmax_nyquist": 2}

    wfg = NewInterfaceWaveformGenerator(**kwargs, lmax_nyquist=1, postadiabatic=False)
    parameters = wfg._convert_parameters({**PARAMETERS, "f_ref": 20.0})
    assert parameters["lmax_nyquist"] == 1
    assert parameters["postadiabatic"] is False

    # Changed after construction, as dingo_pipe does for injections.
    wfg.waveform_kwargs.update(postadiabatic=True)
    parameters = wfg._convert_parameters({**PARAMETERS, "f_ref": 20.0})
    assert parameters["postadiabatic"] is True

    # A gwsignal keyword that is also the name of a LAL parameter is not inserted
    # into a LAL dictionary.
    wfg = NewInterfaceWaveformGenerator(**kwargs, ModeArray=[(2, 2)])
    assert wfg.lal_params is None
    parameters = wfg._convert_parameters({**PARAMETERS, "f_ref": 20.0})
    assert parameters["ModeArray"] == [(2, 2)]


def test_gwsignal_waveform_with_kwargs(domain):
    """A waveform kwarg of SEOBNRv5PHM changes the waveform on both routes."""
    pytest.importorskip("pyseobnr")
    kwargs = dict(
        approximant="SEOBNRv5PHM",
        domain=domain,
        f_ref=20.0,
        f_start=15.0,
        spin_conversion_phase=0.0,
    )
    for use_dft_phase_decomposition in [True, False]:
        kwargs["use_dft_phase_decomposition"] = use_dft_phase_decomposition
        wfg = NewInterfaceWaveformGenerator(**kwargs)
        wfg_kwarg = NewInterfaceWaveformGenerator(**kwargs, postadiabatic=False)
        h = wfg.generate_hplus_hcross(PARAMETERS)["h_plus"]
        h_kwarg = wfg_kwarg.generate_hplus_hcross(PARAMETERS)["h_plus"]
        assert not np.array_equal(h, h_kwarg)
        pol_m = wfg.generate_hplus_hcross_m(PARAMETERS)
        pol_m_kwarg = wfg_kwarg.generate_hplus_hcross_m(PARAMETERS)
        assert not np.array_equal(pol_m[2]["h_plus"], pol_m_kwarg[2]["h_plus"])


def test_waveform_kwargs_in_likelihood(domain):
    """The likelihood builds its generator from the model's settings."""
    from dingo.gw.likelihood import StationaryGaussianGWLikelihood

    mask = domain.frequency_mask
    event_data = {
        "waveform": {d: np.where(mask, (1 + 1j) * 1e-21, 0.0) for d in ("H1", "L1")},
        "asds": {d: np.where(mask, 1e-21, 1.0) for d in ("H1", "L1")},
    }
    theta = {**PARAMETERS, "ra": 1.5, "dec": -0.3, "psi": 1.2}

    def log_likelihood(**waveform_kwargs):
        likelihood = StationaryGaussianGWLikelihood(
            wfg_kwargs={
                "approximant": "IMRPhenomXPHM",
                "f_ref": 20.0,
                **waveform_kwargs,
            },
            wfg_domain=domain,
            data_domain=domain,
            event_data=event_data,
            t_ref=1126259462.4,
        )
        assert likelihood.waveform_generator.waveform_kwargs == waveform_kwargs
        return likelihood.log_likelihood(theta)

    assert log_likelihood(**MSA) != log_likelihood(**SPIN_TAYLOR)
