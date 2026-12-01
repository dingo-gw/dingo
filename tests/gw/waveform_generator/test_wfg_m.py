"""
This tests the method WaveformGenerator.generate_hplus_hcross_m, that returns the
polarzations disentangled into contributions m \in [-l_max, ...,0, ...,l_max],
that transform as exp(-1j * m * phase_shift) under phase shifts. This is important when
treating the phase parameter as an extrinsic parameter.

Note: this only accounts for the modified argument in the spherical harmonics, not for
the rotation of phase_shift of the cartesian spins in xy plane. Our workaround is to
set wfg.spin_conversion_phase = 0.0, which sets a constant phase 0 when converting PE
spins to cartesian spins. This means that phi_12 and phi_jl have different definitions,
which needs to be accounted for in postprocessing. The tests below all use
wfg.spin_conversion_phase = 0.0.
"""

from types import SimpleNamespace

import pytest
import numpy as np
import lal
import lalsimulation as LS
from matplotlib import pyplot as plt

from dingo.gw.waveform_generator import (
    WaveformGenerator,
    sum_contributions_m,
    NewInterfaceWaveformGenerator,
)
from dingo.gw.waveform_generator.waveform_generator import DEFAULT_ELL_MAX
from dingo.gw.gwutils import get_mismatch
from dingo.gw.domains import build_domain
from dingo.gw.prior import build_prior_with_defaults
from packaging.version import Version


@pytest.fixture
def uniform_fd_domain():
    domain_settings = {
        "type": "UniformFrequencyDomain",
        "f_min": 10.0,
        "f_max": 2048.0,  # Note that if this isn't a power of 2, mismatches are worse.
        "delta_f": 0.125,
    }
    domain = build_domain(domain_settings)
    return domain


@pytest.fixture(params=["IMRPhenomXPHM", "SEOBNRv4PHM", "SEOBNRv5PHM", "SEOBNRv5HM"])
def approximant(request):
    return request.param


@pytest.fixture
def intrinsic_prior(approximant):
    if approximant == "NRSur7dq4":
        # NRSur7dq4 is a precessing surrogate with a hard region of validity: mass ratio
        # q >= 1/6, dimensionless spins <= 0.8, and (since it covers a fixed number of
        # orbits) a total mass high enough that f_min = 10 Hz is reachable. The chirp-mass
        # floor of 60 keeps the *entire* prior support inside validity -- the binding case
        # is equal mass, where Mtot ~ 2.3 * chirp_mass ~ 138 > the ~120 solar-mass
        # threshold -- so every sampled configuration generates without an out-of-domain
        # error. The prior is precessing, to exercise the mode reconstruction broadly.
        intrinsic_dict = {
            "mass_1": "bilby.core.prior.Constraint(minimum=20.0, maximum=250.0)",
            "mass_2": "bilby.core.prior.Constraint(minimum=20.0, maximum=250.0)",
            "mass_ratio": "bilby.gw.prior.UniformInComponentsMassRatio(minimum=0.2, maximum=1.0)",
            "chirp_mass": "bilby.gw.prior.UniformInComponentsChirpMass(minimum=60.0, maximum=100.0)",
            "luminosity_distance": 1000.0,
            "theta_jn": "bilby.core.prior.Sine(minimum=0.0, maximum=np.pi)",
            "phase": 'bilby.core.prior.Uniform(minimum=0.0, maximum=2*np.pi, boundary="periodic")',
            "a_1": "bilby.core.prior.Uniform(minimum=0.0, maximum=0.8)",
            "a_2": "bilby.core.prior.Uniform(minimum=0.0, maximum=0.8)",
            "tilt_1": "bilby.core.prior.Sine(minimum=0.0, maximum=np.pi)",
            "tilt_2": "bilby.core.prior.Sine(minimum=0.0, maximum=np.pi)",
            "phi_12": 'bilby.core.prior.Uniform(minimum=0.0, maximum=2*np.pi, boundary="periodic")',
            "phi_jl": 'bilby.core.prior.Uniform(minimum=0.0, maximum=2*np.pi, boundary="periodic")',
            "geocent_time": 0.0,
        }
        return build_prior_with_defaults(intrinsic_dict)
    if "PHM" in approximant:
        intrinsic_dict = {
            "mass_1": "bilby.core.prior.Constraint(minimum=10.0, maximum=80.0)",
            "mass_2": "bilby.core.prior.Constraint(minimum=10.0, maximum=80.0)",
            "mass_ratio": "bilby.gw.prior.UniformInComponentsMassRatio(minimum=0.125, maximum=1.0)",
            "chirp_mass": "bilby.gw.prior.UniformInComponentsChirpMass(minimum=25.0, maximum=100.0)",
            "luminosity_distance": 1000.0,
            "theta_jn": "bilby.core.prior.Sine(minimum=0.0, maximum=np.pi)",
            "phase": 'bilby.core.prior.Uniform(minimum=0.0, maximum=2*np.pi, boundary="periodic")',
            "a_1": "bilby.core.prior.Uniform(minimum=0.0, maximum=0.99)",
            "a_2": "bilby.core.prior.Uniform(minimum=0.0, maximum=0.99)",
            "tilt_1": "bilby.core.prior.Sine(minimum=0.0, maximum=np.pi)",
            "tilt_2": "bilby.core.prior.Sine(minimum=0.0, maximum=np.pi)",
            "phi_12": 'bilby.core.prior.Uniform(minimum=0.0, maximum=2*np.pi, boundary="periodic")',
            "phi_jl": 'bilby.core.prior.Uniform(minimum=0.0, maximum=2*np.pi, boundary="periodic")',
            "geocent_time": 0.0,
        }
    else:
        # Aligned spins
        intrinsic_dict = {
            "mass_1": "bilby.core.prior.Constraint(minimum=10.0, maximum=80.0)",
            "mass_2": "bilby.core.prior.Constraint(minimum=10.0, maximum=80.0)",
            "mass_ratio": "bilby.gw.prior.UniformInComponentsMassRatio(minimum=0.125, maximum=1.0)",
            "chirp_mass": "bilby.gw.prior.UniformInComponentsChirpMass(minimum=25.0, maximum=100.0)",
            "luminosity_distance": 1000.0,
            "theta_jn": "bilby.core.prior.Sine(minimum=0.0, maximum=np.pi)",
            "phase": 'bilby.core.prior.Uniform(minimum=0.0, maximum=2*np.pi, boundary="periodic")',
            "chi_1": 'bilby.gw.prior.AlignedSpin(name="chi_1", a_prior=Uniform(minimum=0, maximum=0.99))',
            "chi_2": 'bilby.gw.prior.AlignedSpin(name="chi_2", a_prior=Uniform(minimum=0, maximum=0.99))',
            "geocent_time": 0.0,
        }
    prior = build_prior_with_defaults(intrinsic_dict)
    return prior


@pytest.fixture
def wfg(uniform_fd_domain, approximant):
    if approximant in ["SEOBNRv5PHM", "SEOBNRv5HM"]:
        wfg_class = NewInterfaceWaveformGenerator
    else:
        wfg_class = WaveformGenerator
    return wfg_class(
        approximant=approximant,
        domain=uniform_fd_domain,
        f_ref=10.0,
        f_start=10.0,
        spin_conversion_phase=0.0,
    )


@pytest.fixture
def num_evaluations(approximant):
    if "Phenom" in approximant:
        return 10
    elif approximant == "SEOBNRv4PHM":
        return 1
    elif approximant == "NRSur7dq4":
        # The surrogate is comparatively slow to evaluate; a handful of samples is
        # enough to exercise the mode reconstruction across the prior.
        return 10
    else:
        return 10


@pytest.fixture
def tolerances(approximant):
    # Return (max, median) mismatches expected.
    if approximant == "IMRPhenomXPHM":
        # The mismatches are typically be of order 1e-5 to 1e-9. This comes from the
        # calculation of the magnitude of the orbital angular momentum, which we calculate
        # to a different order the IMRPhenomXPHM. It's tricky to get this exactly right,
        # since there are many different methods for this. But the small mismatches we do
        # get should not have a big effect in practice.
        return 2e-2, 1e-5

    elif approximant == "SEOBNRv4PHM":
        # The mismatches are typically be of order 1e-5. This is exclusively due to
        # different tapering. The reference polarizations are tapered and FFTed on the
        # level of polarizations, while for generate_hplus_hcross_m, the tapering and FFT
        # happens on the level of complex modes.
        # We tested the mismatches for 20k waveforms, and the largest mismatch encountered
        # was 7e-4, while almost all mismatches were of order 1e-5.
        return 5e-4, 5e-4

    elif approximant in ["SEOBNRv5PHM", "SEOBNRv5HM"]:
        # Tested on 1000 mismatches.
        return 1e-9, 1e-11

    elif approximant == "NRSur7dq4":
        # NRSur7dq4 is a time-domain surrogate whose modes (from SimInspiralChooseTDModes)
        # are tapered and FFTed like the other TD approximants. Within its region of
        # validity the mode-reconstruction mismatch is at the ~1e-4 level, with a tail up
        # to ~1e-3 for precessing, high-spin or extreme-mass-ratio configurations.
        return 3e-3, 5e-4

    else:
        return 1e-5, 1e-5


# Uncomment to test only one approximant.
try:
    import pyseobnr

    approximant_list = ["IMRPhenomXPHM", "SEOBNRv4PHM", "SEOBNRv5PHM", "SEOBNRv5HM"]
except ImportError:
    approximant_list = ["IMRPhenomXPHM", "SEOBNRv4PHM"]


def _nrsur7dq4_data_available():
    """NRSur7dq4 needs its surrogate data file (NRSur7dq4_v1.0.h5) on $LAL_DATA_PATH.
    Probe a minimal mode generation so the test is skipped (rather than failing) in
    environments where the data is not installed. Only raw lalsimulation is exercised
    here, so a genuine bug in the dingo mode reconstruction still fails the test."""
    try:
        LS.SimInspiralChooseTDModes(
            0.0,
            1.0 / 4096.0,
            40 * lal.MSUN_SI,
            30 * lal.MSUN_SI,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            30.0,
            30.0,
            1e6 * lal.PC_SI,
            None,
            2,
            LS.NRSur7dq4,
        )
        return True
    except Exception:
        return False


if _nrsur7dq4_data_available():
    approximant_list.append("NRSur7dq4")


@pytest.mark.parametrize("approximant", approximant_list)
def test_generate_hplus_hcross_m(intrinsic_prior, wfg, num_evaluations, tolerances):
    mismatches = []
    for idx in range(num_evaluations):
        p = intrinsic_prior.sample()
        phase_shift = np.random.uniform(high=2 * np.pi)

        pol_m = wfg.generate_hplus_hcross_m(p)
        pol = sum_contributions_m(pol_m, phase_shift=phase_shift)
        pol_ref = wfg.generate_hplus_hcross({**p, "phase": p["phase"] + phase_shift})

        mismatches.append(
            [
                get_mismatch(
                    pol[pol_name],
                    pol_ref[pol_name],
                    wfg.domain,
                    asd_file="aLIGO_ZERO_DET_high_P_asd.txt",
                )
                for pol_name in pol
            ]
        )

        debug = False
        if debug:
            maxval = max(mismatches[-1])
            idx = mismatches[-1].index(maxval)
            p = list(pol.keys())[idx]
            plt.figure(figsize=(10, 7))
            plt.plot(wfg.domain.sample_frequencies, pol[p], label="reconstructed")
            plt.plot(
                wfg.domain.sample_frequencies, pol_ref[p], label="ref", linestyle="--"
            )
            plt.plot(wfg.domain.sample_frequencies, pol_ref[p] - pol[p], label="diff")
            plt.legend()
            plt.xscale("log")
            plt.xlim((5, 128))
            plt.title(f"{p}, mismatch={maxval}")
            plt.show()

    mismatches = np.array(mismatches)

    assert np.max(mismatches) < tolerances[0]
    assert np.median(mismatches) < tolerances[1]


# ---------------------------------------------------------------------------
# DFT phase decomposition (use_dft_phase_decomposition=True)
#
# Instead of building the individual inertial-frame modes, the m-components are
# recovered from N = 2 * ell_max + 1 evaluations of the summed polarizations via a
# DFT. Parameters are fixed rather than drawn from the prior, so the tolerances
# below can be tight and the tests cannot fail intermittently.
# ---------------------------------------------------------------------------

dft_approximant_list = [
    a for a in approximant_list if a in ("IMRPhenomXPHM", "SEOBNRv5PHM")
]
# Models with no individual-mode route, so only the DFT tests that do not compare
# against it apply.
dft_only_approximant_list = dft_approximant_list + ["IMRPhenomXPNR"]

DFT_PARAMETERS = [
    {
        "mass_1": 40.0,
        "mass_2": 32.0,
        "a_1": 0.6,
        "a_2": 0.4,
        "tilt_1": 0.9,
        "tilt_2": 1.7,
        "phi_12": 2.1,
        "phi_jl": 0.7,
        "luminosity_distance": 1000.0,
        "theta_jn": 0.9,
        "phase": 1.3,
        "geocent_time": 0.0,
    },
    {
        "mass_1": 60.0,
        "mass_2": 15.0,
        "a_1": 0.2,
        "a_2": 0.8,
        "tilt_1": 2.4,
        "tilt_2": 0.3,
        "phi_12": 5.0,
        "phi_jl": 3.4,
        "luminosity_distance": 1000.0,
        "theta_jn": 2.2,
        "phase": 5.1,
        "geocent_time": 0.0,
    },
]

PHASE_SHIFTS = [0.0, 0.83, 3.7, 5.9]


@pytest.fixture
def dft_wfg_pair(uniform_fd_domain, approximant):
    """Generators differing only in use_dft_phase_decomposition."""
    if approximant == "SEOBNRv5PHM":
        # ell_max comes from the model, which reports max_ell_returned.
        wfg_class, mode_list = NewInterfaceWaveformGenerator, None
    else:
        # XPHM's (and XPNR's) default mode content. The LAL path has no model to
        # ask, so mode_list is what sizes the phase grid.
        wfg_class, mode_list = WaveformGenerator, [
            (2, 2),
            (2, 1),
            (3, 3),
            (3, 2),
            (4, 4),
        ]
    kwargs = dict(
        approximant=approximant,
        domain=uniform_fd_domain,
        f_ref=10.0,
        f_start=10.0,
        spin_conversion_phase=0.0,
        mode_list=mode_list,
    )
    return (
        wfg_class(**kwargs, use_dft_phase_decomposition=True),
        wfg_class(**kwargs, use_dft_phase_decomposition=False),
    )


@pytest.fixture
def dft_vs_standard_tolerance(approximant):
    """Largest acceptable mismatch between the DFT and individual-mode routes.

    This bound is loose, but it does not mean the DFT route is the less accurate
    of the two. For XPHM it is the other way round. The `tolerances` fixture above
    already documents why the individual-mode route disagrees with a direct
    polarization call -- it needs the magnitude of the orbital angular momentum,
    which dingo computes to a different order than IMRPhenomXPHM does -- and
    accepts up to 2e-2 for it. The DFT route does not inherit that: it is
    assembled from the model's own polarization routine (Appendix C of
    arXiv:2004.06503) and so reproduces it to round-off. Measured against a direct
    call, the DFT route gives a mismatch of 3e-16 and an amplitude agreeing to
    1e-15, where the individual-mode route gives 5e-8 and 1.1e-4. So the
    disagreement bounded here is the individual-mode route's, already known and
    already tolerated above.

    For SEOBNRv5PHM both routes track the model closely and the difference is
    ~1e-6 rad of phase scatter, from conditioning and FFT-ing the polarizations
    rather than the individual modes.

    Either way the bound is set by the weakest m-components: the absolute error is
    roughly common across m while the amplitudes span five orders of magnitude, so
    the relative error is largest exactly where the component contributes least.
    Measured maxima are 1.8e-5 (XPHM) and 6.9e-7 (SEOBNRv5PHM).
    """
    return 1e-4 if approximant == "IMRPhenomXPHM" else 1e-5


@pytest.mark.parametrize("approximant", dft_only_approximant_list)
def test_dft_reconstructs_phase_shift(dft_wfg_pair, uniform_fd_domain, approximant):
    """The DFT m-components reproduce a phase-shifted waveform.

    This is the invariant the DFT inversion has to satisfy, and it pins down the
    sign and ordering of the exp(-i * m * phi_c) factors; getting either wrong
    would otherwise only show up during synthetic-phase inference. The phase
    shifts deliberately fall between grid points, so passing requires the whole
    trigonometric polynomial to be right, not just the sampled values.

    get_mismatch normalises, so it cannot see an overall scale error. The
    amplitude is therefore checked separately. Both agree to round-off: measured
    mismatches are 2e-16 (XPHM) and 6e-14 (SEOBNRv5PHM), and departures of the
    amplitude from unity 1e-15 and 2e-14. For SEOBNRv5PHM this needs the time shift
    of the direct route in double precision (see
    test_time_shift_in_double_precision); in single precision the two differed by
    a mismatch of 3e-12 and an amplitude of 3e-9.

    IMRPhenomXPNR agrees to round-off as well (3e-16 and 5e-15), once lalsimulation
    has the fix of its antisymmetric contribution (in releases after 6.2.1). Before
    it, that contribution's phase dependence is not exactly that of m-components,
    and the amplitude agrees only to 2.5e-8 here.
    """
    wfg_dft, _ = dft_wfg_pair
    min_idx = uniform_fd_domain.min_idx
    tolerance = 1e-12
    if approximant == "IMRPhenomXPNR" and Version(LS.__version__) <= Version("6.2.1"):
        tolerance = 1e-6

    for p in DFT_PARAMETERS:
        pol_m = wfg_dft.generate_hplus_hcross_m(p)
        for phase_shift in PHASE_SHIFTS:
            pol = sum_contributions_m(pol_m, phase_shift=phase_shift)
            pol_ref = wfg_dft.generate_hplus_hcross(
                {**p, "phase": p["phase"] + phase_shift}
            )
            for name in pol:
                mismatch = get_mismatch(
                    pol[name],
                    pol_ref[name],
                    uniform_fd_domain,
                    asd_file="aLIGO_ZERO_DET_high_P_asd.txt",
                )
                assert mismatch < tolerance, f"{name}, phase_shift={phase_shift}"

                amplitude_ratio = np.linalg.norm(pol[name][min_idx:]) / np.linalg.norm(
                    pol_ref[name][min_idx:]
                )
                assert (
                    abs(amplitude_ratio - 1) < tolerance
                ), f"{name}, phase_shift={phase_shift}, ratio={amplitude_ratio}"


@pytest.mark.parametrize("approximant", dft_approximant_list)
def test_dft_matches_standard_path(
    dft_wfg_pair, uniform_fd_domain, dft_vs_standard_tolerance
):
    """The DFT route and the individual-mode route return the same m-components."""
    wfg_dft, wfg_std = dft_wfg_pair

    for p in DFT_PARAMETERS:
        pol_m_dft = wfg_dft.generate_hplus_hcross_m(p)
        pol_m_std = wfg_std.generate_hplus_hcross_m(p)

        assert set(pol_m_dft) == set(pol_m_std)
        for m, pol_std in pol_m_std.items():
            for name in pol_std:
                mismatch = get_mismatch(
                    pol_m_dft[m][name],
                    pol_std[name],
                    uniform_fd_domain,
                    asd_file="aLIGO_ZERO_DET_high_P_asd.txt",
                )
                assert mismatch < dft_vs_standard_tolerance, f"m={m}, {name}"


@pytest.mark.parametrize("approximant", dft_approximant_list)
def test_time_shift_in_double_precision(dft_wfg_pair, monkeypatch):
    """Waveforms do not depend on the precision of the domain's frequencies.

    The domain stores its frequencies as float32, and the waveform generators
    multiply by exp(-2 pi i f dt) to undo the epoch of the LAL / gwsignal output
    (dt ~ 0.1 s). Computed in single precision, rounding 2 pi dt shifts the
    waveform by up to dt * 2**-24 ~ 6 ns, and rounding the phase adds ~2e-6 rad
    of noise. This covers the direct route of both approximants and the
    individual-mode route of SEOBNRv5PHM, whose time-domain modes are shifted the
    same way.
    """
    from dingo.gw.domains import UniformFrequencyDomain

    wfg_dft, wfg_std = dft_wfg_pair
    p = DFT_PARAMETERS[0]
    reference = [wfg_dft.generate_hplus_hcross(p), wfg_std.generate_hplus_hcross_m(p)]

    sample_frequencies = UniformFrequencyDomain.sample_frequencies
    monkeypatch.setattr(
        UniformFrequencyDomain,
        "sample_frequencies",
        property(lambda self: sample_frequencies.fget(self).astype(np.float64)),
    )
    in_float64 = [wfg_dft.generate_hplus_hcross(p), wfg_std.generate_hplus_hcross_m(p)]

    pol, pol_m = reference
    pol_64, pol_m_64 = in_float64
    for name in pol:
        np.testing.assert_allclose(
            pol[name], pol_64[name], rtol=0, atol=1e-12 * np.abs(pol_64[name]).max()
        )
    for m in pol_m:
        for name in pol_m[m]:
            scale = np.abs(pol_m_64[m][name]).max()
            np.testing.assert_allclose(
                pol_m[m][name], pol_m_64[m][name], rtol=0, atol=1e-12 * scale
            )


@pytest.mark.parametrize("approximant", dft_only_approximant_list)
def test_dft_phase_grid_ignores_transform(dft_wfg_pair):
    """self.transform must stay out of the DFT phase grid.

    generate_hplus_hcross_m() never applies self.transform, but the DFT route
    builds its grid from generate_hplus_hcross(), which does unless post-processing
    is disabled. Applying it per grid point would corrupt the m-components.
    """
    wfg_dft, _ = dft_wfg_pair
    pol_m = wfg_dft.generate_hplus_hcross_m(DFT_PARAMETERS[0])

    wfg_dft.transform = lambda wf_dict: {k: 2.0 * v for k, v in wf_dict.items()}
    pol_m_with_transform = wfg_dft.generate_hplus_hcross_m(DFT_PARAMETERS[0])

    for m, pol in pol_m.items():
        for name, expected in pol.items():
            np.testing.assert_array_equal(pol_m_with_transform[m][name], expected)


def _multi_phase_by_repeated_sim_inspiral_fd(*args):
    """LS.SimInspiralFDMultiPhase built from one LS.SimInspiralFD call per phase:
    the first phase's polarizations, then every phase's as rows."""
    calls = [LS.SimInspiralFD(*args[:10], phase, *args[11:]) for phase in args[10].data]
    rows = [
        SimpleNamespace(data=np.array([call[i].data.data for call in calls]))
        for i in (0, 1)
    ]
    return calls[0][0], calls[0][1], rows[0], rows[1]


@pytest.mark.parametrize("approximant", ["IMRPhenomXPHM"])
def test_one_multi_phase_call_matches_repeated_calls(dft_wfg_pair, monkeypatch):
    """With LS.SimInspiralFDMultiPhase, the m-components come from one call.

    The function is stood in for by one LS.SimInspiralFD call per phase, so this
    checks the wiring: each phase is post-processed exactly as generate_FD_waveform
    post-processes an LS.SimInspiralFD call, and the route does not fall back to
    the repeated calls.
    """
    wfg_dft, _ = dft_wfg_pair
    monkeypatch.delattr(LS, "SimInspiralFDMultiPhase", raising=False)
    repeated = [wfg_dft.generate_hplus_hcross_m(p) for p in DFT_PARAMETERS]

    monkeypatch.setattr(
        LS,
        "SimInspiralFDMultiPhase",
        _multi_phase_by_repeated_sim_inspiral_fd,
        raising=False,
    )

    def no_repeated_calls(*args, **kwargs):
        raise AssertionError("fell back to one generate_hplus_hcross call per phase")

    monkeypatch.setattr(wfg_dft, "generate_hplus_hcross", no_repeated_calls)
    one_call = [wfg_dft.generate_hplus_hcross_m(p) for p in DFT_PARAMETERS]

    for pol_m, pol_m_ref in zip(one_call, repeated):
        assert set(pol_m) == set(pol_m_ref)
        for m in pol_m_ref:
            for name in pol_m_ref[m]:
                np.testing.assert_array_equal(pol_m[m][name], pol_m_ref[m][name])


@pytest.mark.parametrize("approximant", ["IMRPhenomXPHM"])
def test_one_call_route_leaves_changed_polarizations_alone(
    uniform_fd_domain, approximant, monkeypatch
):
    """A subclass that changes generate_hplus_hcross keeps the repeated calls.

    A lensed waveform generator, for instance, multiplies the polarizations by the
    amplification factor there; one LS.SimInspiralFDMultiPhase call would skip it.
    """

    class Doubled(WaveformGenerator):
        def generate_hplus_hcross(self, parameters, **kwargs):
            pol = super().generate_hplus_hcross(parameters, **kwargs)
            return {k: 2.0 * v for k, v in pol.items()}

    kwargs = dict(
        approximant=approximant,
        domain=uniform_fd_domain,
        f_ref=10.0,
        f_start=10.0,
        spin_conversion_phase=0.0,
        mode_list=[(2, 2), (2, 1), (3, 3), (3, 2), (4, 4)],
        use_dft_phase_decomposition=True,
    )
    monkeypatch.setattr(
        LS,
        "SimInspiralFDMultiPhase",
        _multi_phase_by_repeated_sim_inspiral_fd,
        raising=False,
    )
    p = DFT_PARAMETERS[0]
    pol_m = WaveformGenerator(**kwargs).generate_hplus_hcross_m(p)
    pol_m_doubled = Doubled(**kwargs).generate_hplus_hcross_m(p)
    for m in pol_m:
        for name in pol_m[m]:
            np.testing.assert_allclose(
                pol_m_doubled[m][name], 2.0 * pol_m[m][name], rtol=1e-14, atol=0
            )


@pytest.mark.parametrize("approximant", ["IMRPhenomXPHM"])
def test_one_call_route_leaves_unstable_output_to_the_repeated_calls(
    dft_wfg_pair, monkeypatch
):
    """Numerically unstable output from the one call sends every phase back to the
    repeated calls, which regenerate it without multibanding where needed."""
    wfg_dft, _ = dft_wfg_pair
    p = DFT_PARAMETERS[0]
    monkeypatch.delattr(LS, "SimInspiralFDMultiPhase", raising=False)
    repeated = wfg_dft.generate_hplus_hcross_m(p)

    def unstable(*args):
        hp, hc, hp_rows, hc_rows = _multi_phase_by_repeated_sim_inspiral_fd(*args)
        hp_rows.data[1, 1000] = 1.0
        return hp, hc, hp_rows, hc_rows

    monkeypatch.setattr(LS, "SimInspiralFDMultiPhase", unstable, raising=False)
    pol_m = wfg_dft.generate_hplus_hcross_m(p)
    for m in repeated:
        for name in repeated[m]:
            np.testing.assert_array_equal(pol_m[m][name], repeated[m][name])


def test_one_call_route_is_not_used_on_an_mfd(monkeypatch):
    """On a MultibandedFrequencyDomain the phase grid is evaluated at the MFD
    frequencies with LS.SimInspiralChooseFDWaveformSequence, which
    LS.SimInspiralFDMultiPhase does not replace."""

    def multi_phase(*args):
        raise AssertionError("LS.SimInspiralFDMultiPhase called on an MFD")

    monkeypatch.setattr(LS, "SimInspiralFDMultiPhase", multi_phase, raising=False)
    mfd = build_domain(
        {
            "type": "MultibandedFrequencyDomain",
            "nodes": [20.0, 26.0, 34.0, 46.0, 62.0, 78.0, 1038.0],
            "delta_f_initial": 0.0625,
            "base_domain": {
                "type": "UniformFrequencyDomain",
                "f_min": 20.0,
                "f_max": 1037.9375,
                "delta_f": 0.0625,
            },
        }
    )
    wfg = WaveformGenerator(
        approximant="IMRPhenomXPHM",
        domain=mfd,
        f_ref=10.0,
        f_start=10.0,
        spin_conversion_phase=0.0,
    )
    wfg.generate_hplus_hcross_m(DFT_PARAMETERS[0])


@pytest.mark.skipif(
    not hasattr(LS, "SimInspiralFDMultiPhase"),
    reason="needs LALSimulation with XLALSimInspiralFDMultiPhase",
)
@pytest.mark.parametrize("approximant", ["IMRPhenomXPHM"])
def test_lalsimulation_multi_phase_matches_repeated_calls(dft_wfg_pair, monkeypatch):
    """LALSimulation's XLALSimInspiralFDMultiPhase, which computes XPHM's modes and
    Euler angles once for all phases, gives the m-components of the repeated calls
    to round-off."""
    wfg_dft, _ = dft_wfg_pair
    for p in DFT_PARAMETERS:
        one_call = wfg_dft.generate_hplus_hcross_m(p)
        with monkeypatch.context() as patch:
            patch.delattr(LS, "SimInspiralFDMultiPhase")
            repeated = wfg_dft.generate_hplus_hcross_m(p)
        for name in ("h_plus", "h_cross"):
            scale = max(np.abs(pol[name]).max() for pol in repeated.values())
            for m in repeated:
                np.testing.assert_allclose(
                    one_call[m][name], repeated[m][name], rtol=0, atol=1e-12 * scale
                )


@pytest.mark.parametrize("approximant", ["IMRPhenomXPHM", "IMRPhenomXPNR"])
def test_default_ell_max_matches_mode_content(uniform_fd_domain, approximant):
    """DEFAULT_ELL_MAX must match what the approximant actually returns.

    Users normally do not pass mode_list -- the settings stored with a trained
    network carry none -- so the phase grid is sized from this table. Too small an
    entry would alias the m-components together silently, so pin it against the
    modes the approximant really produces. SEOBNRv5PHM is covered at runtime
    instead, by the max_ell_returned check in _generate_multi_phase_fd_pols.
    """
    wfg = WaveformGenerator(
        approximant=approximant,
        domain=uniform_fd_domain,
        f_ref=10.0,
        f_start=10.0,
        spin_conversion_phase=0.0,
    )
    hlm_fd = LS.SimInspiralChooseFDModes(
        *wfg._convert_parameters(
            {**DFT_PARAMETERS[0], "f_ref": wfg.f_ref},
            target_function="SimInspiralChooseFDModes",
        )
    )
    ells = []
    while hlm_fd is not None:
        ells.append(hlm_fd.l)
        hlm_fd = hlm_fd.next
    assert max(ells) == DEFAULT_ELL_MAX[approximant]


def test_xpnr_has_no_individual_mode_route(uniform_fd_domain):
    """IMRPhenomXPNR is decomposed through the DFT only. Built from LAL's modes the
    way IMRPhenomXPHM's are, its m-components would miss the model's polarizations
    by a mismatch of ~1e-3 (6e-3 to 2e-2 before lalsimulation's fix of the
    antisymmetric contribution), against ~1e-6 for XPHM, so the individual-mode
    route refuses it rather than return them."""
    kwargs = dict(
        approximant="IMRPhenomXPNR",
        domain=uniform_fd_domain,
        f_ref=10.0,
        f_start=10.0,
        spin_conversion_phase=0.0,
    )
    assert WaveformGenerator(**kwargs).uses_dft_phase_decomposition
    wfg = WaveformGenerator(**kwargs, use_dft_phase_decomposition=False)
    with pytest.raises(NotImplementedError):
        wfg.generate_hplus_hcross_m(DFT_PARAMETERS[0])


def test_unknown_approximant_is_an_error_not_a_guess(uniform_fd_domain):
    """_get_ell_max must fail loudly rather than guess a grid that may be too
    short"""
    wfg = WaveformGenerator(
        approximant="IMRPhenomXAS",
        domain=uniform_fd_domain,
        f_ref=10.0,
        f_start=10.0,
        spin_conversion_phase=0.0,
        use_dft_phase_decomposition=True,
    )
    with pytest.raises(ValueError, match="No default ell_max"):
        wfg._get_ell_max()


def test_dft_phase_decomposition_is_the_default(uniform_fd_domain):
    """The DFT path is on by default."""
    wfg = WaveformGenerator(
        approximant="IMRPhenomXPHM",
        domain=uniform_fd_domain,
        f_ref=10.0,
        f_start=10.0,
        spin_conversion_phase=0.0,
    )
    assert wfg.use_dft_phase_decomposition is True


def test_mode_decomposition_requires_a_fixed_spin_convention(uniform_fd_domain):
    """The m-components describe phase shifts at fixed spins. With
    spin_conversion_phase=None a phase shift also rotates the in-plane spins, so
    neither the DFT nor the individual-mode path gives the model's phase dependence
    (measured: shifting the individual-mode components disagrees with the model by a
    mismatch of 9e-3 for IMRPhenomXPHM). Both generators must refuse rather than
    return components that look right and are not."""
    kwargs = dict(
        approximant="IMRPhenomXPHM",
        domain=uniform_fd_domain,
        f_ref=10.0,
        f_start=10.0,
        spin_conversion_phase=None,
    )
    for use_dft in (True, False):
        wfg = WaveformGenerator(**kwargs, use_dft_phase_decomposition=use_dft)
        assert not wfg.uses_dft_phase_decomposition
        with pytest.raises(ValueError, match="fixed spins"):
            wfg.generate_hplus_hcross_m(DFT_PARAMETERS[0])


def test_dft_falls_back_without_ell_max(uniform_fd_domain, monkeypatch):
    """With the flag on (default) but no way to size the phase grid --
    no mode_list and no DEFAULT_ELL_MAX entry -- generate_hplus_hcross_m must
    warn and use the individual-mode path, not raise."""
    from dingo.gw.waveform_generator import waveform_generator as wfg_module

    monkeypatch.delitem(wfg_module.DEFAULT_ELL_MAX, "IMRPhenomXPHM")

    kwargs = dict(
        approximant="IMRPhenomXPHM",
        domain=uniform_fd_domain,
        f_ref=10.0,
        f_start=10.0,
        spin_conversion_phase=0.0,
    )
    with pytest.warns(UserWarning, match="Falling back to the individual-mode"):
        pol_m = WaveformGenerator(**kwargs).generate_hplus_hcross_m(DFT_PARAMETERS[0])

    pol_m_std = WaveformGenerator(
        **kwargs, use_dft_phase_decomposition=False
    ).generate_hplus_hcross_m(DFT_PARAMETERS[0])

    for m in pol_m_std:
        for name in pol_m_std[m]:
            np.testing.assert_array_equal(pol_m[m][name], pol_m_std[m][name])
