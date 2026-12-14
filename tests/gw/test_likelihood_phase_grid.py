"""
Tests for StationaryGaussianGWLikelihood.log_likelihood_phase_grid().
"""

import importlib.util

import lalsimulation as LS
import numpy as np
import pytest
from packaging.version import Version

from dingo.gw.domains import MultibandedFrequencyDomain, UniformFrequencyDomain
from dingo.gw.likelihood import StationaryGaussianGWLikelihood, inner_product
from dingo.gw.waveform_generator import sum_contributions_m

THETA = {
    "mass_1": 45.0,
    "mass_2": 33.0,
    "a_1": 0.5,
    "a_2": 0.3,
    "tilt_1": 1.1,
    "tilt_2": 0.6,
    "phi_12": 1.9,
    "phi_jl": 4.2,
    "luminosity_distance": 800.0,
    "theta_jn": 1.0,
    "geocent_time": 0.0,
    "phase": 0.0,
    "ra": 1.3,
    "dec": -0.4,
    "psi": 2.0,
}


# The cached-vs-direct comparison runs per decomposition path: the DFT phase
# decomposition of LAL models on uniform and multibanded domains, and of
# SEOBNRv5PHM (needs pyseobnr >= 0.3.7).
@pytest.fixture(
    params=[
        "IMRPhenomXPHM-uniform",
        "IMRPhenomXPHM-multibanded",
        "IMRPhenomXPNR-uniform",
        "IMRPhenomXPNR-multibanded",
        pytest.param(
            "SEOBNRv5PHM-uniform",
            marks=pytest.mark.skipif(
                importlib.util.find_spec("pyseobnr") is None,
                reason="pyseobnr is not installed",
            ),
        ),
    ]
)
def likelihood(request):
    approximant, kind = request.param.split("-")
    domain = UniformFrequencyDomain(f_min=20.0, f_max=512.0, delta_f=1 / 4.0)
    if kind == "multibanded":
        domain = MultibandedFrequencyDomain(
            nodes=[20.0, 40.0, 80.0, 512.0],
            delta_f_initial=1 / 4.0,
            base_domain=domain.domain_dict,
        )

    # Noise realisation as data, flat ASD. As elsewhere in the test suite, values
    # below f_min are zeroed (data) and set to 1 (ASD).
    rng = np.random.default_rng(42)
    waveform, asds = {}, {}
    for ifo in ["H1", "L1"]:
        d = (rng.normal(size=len(domain)) + 1j * rng.normal(size=len(domain))) * 1e-23
        waveform[ifo] = np.where(domain.frequency_mask, d, 0.0)
        asds[ifo] = np.where(domain.frequency_mask, 1e-23, 1.0)

    wfg_kwargs = {
        "approximant": approximant,
        "f_ref": 20.0,
        # Required by the phase grid: the cartesian spins must not be
        # rederived at each phase.
        "spin_conversion_phase": 0.0,
    }
    if approximant == "SEOBNRv5PHM":
        wfg_kwargs.update(new_interface=True, f_start=20.0)
    likelihood = StationaryGaussianGWLikelihood(
        wfg_kwargs=wfg_kwargs,
        wfg_domain=domain,
        data_domain=domain,
        event_data={"waveform": waveform, "asds": asds},
        t_ref=1126259462.4,
    )
    assert likelihood.waveform_generator.uses_dft_phase_decomposition
    return likelihood


def _atol(approximant):
    """Absolute tolerance, in nats, of the likelihood from the m-components against
    a direct call at an arbitrary phase. The LAL models agree to round-off. For
    SEOBNRv5PHM, pyseobnr's multi-phase and single-phase evaluations differ slightly
    (measured ~1e-5 nats). So does IMRPhenomXPNR before lalsimulation's fix of its
    antisymmetric contribution (in releases after 6.2.1), whose phase dependence was
    then not exactly that of m-components (measured 2e-5 nats)."""
    if approximant == "SEOBNRv5PHM":
        return 1e-4
    if approximant == "IMRPhenomXPNR" and Version(LS.__version__) <= Version("6.2.1"):
        return 1e-4
    return 0.0


def test_phase_grid_matches_direct_evaluation(likelihood):
    """The grid reproduces log L = log_Zn + (d, mu) - (mu, mu) / 2 evaluated phase
    by phase from the same m-components.

    Both sides start from one call to signal_m(), so the waveform model cancels
    exactly and only the vectorised algebra is under test -- its broadcasting
    shapes, its reduction axis, and the sign of every exp(-i * m * phase).
    """
    phases = np.linspace(0, 2 * np.pi, 17, endpoint=False)
    grid = likelihood.log_likelihood_phase_grid(THETA, phases=phases)

    pol_m = {
        m: {ifo: strain[0] for ifo, strain in pol.items()}
        for m, pol in likelihood.signal_m({**THETA, "phase": 0}, [THETA["psi"]]).items()
    }
    d = likelihood.whitened_strains
    min_idx = likelihood.data_domain.min_idx

    reference = []
    for phase in phases:
        mu = sum_contributions_m(pol_m, phase_shift=phase)
        rho2opt = sum(inner_product(m, m, min_idx) for m in mu.values())
        kappa2 = sum(
            inner_product(d_ifo, mu_ifo, min_idx)
            for d_ifo, mu_ifo in zip(d.values(), mu.values())
        )
        reference.append(likelihood.log_Zn + kappa2 - rho2opt / 2)

    assert grid.shape == phases.shape
    np.testing.assert_allclose(grid, reference, rtol=1e-9)


def test_phase_grid_is_2pi_periodic(likelihood):
    """phase and phase + 2 * pi describe the same waveform."""
    phases = np.array([0.4, 2.7, 5.5])
    np.testing.assert_allclose(
        likelihood.log_likelihood_phase_grid(THETA, phases=phases + 2 * np.pi),
        likelihood.log_likelihood_phase_grid(THETA, phases=phases),
        rtol=1e-9,
    )


def test_terms_reproduce_direct_likelihood_at_off_grid_phase(likelihood):
    """The likelihood from phase_grid_terms() at arbitrary phases equals the direct
    likelihood there, including a calibration curve. This is what lets importance
    sampling reuse the value cached by the synthetic phase."""
    rng = np.random.default_rng(0)
    calibration = {
        f"recalib_{ifo}_{q}_{i}": rng.normal(scale=0.05)
        for ifo in ["H1", "L1"]
        for q in ["amplitude", "phase"]
        for i in range(5)
    }
    phases = np.array([0.37, 2.9, 5.81])
    approximant = likelihood.waveform_generator.approximant_str
    atol = _atol(approximant)
    for extra in ({}, calibration):
        theta = {**THETA, **extra}
        terms = likelihood.phase_grid_terms(theta)
        from_terms = likelihood.log_likelihood_from_phase_grid_terms(
            terms, phases, [theta["psi"]]
        )[:, 0]
        direct = [likelihood.log_likelihood({**theta, "phase": p}) for p in phases]
        np.testing.assert_allclose(from_terms, direct, rtol=1e-9, atol=atol)
    # The calibration curve changes the likelihood.
    assert not np.allclose(
        from_terms,
        likelihood.log_likelihood_from_phase_grid_terms(
            likelihood.phase_grid_terms(THETA), phases, [THETA["psi"]]
        )[:, 0],
    )


def test_stacked_terms_match_per_sample_evaluation(likelihood):
    """Terms of several samples, stacked along a batch dimension, evaluate to the
    per-sample results, on a shared grid and at one phase per sample."""
    terms_per_sample = [
        likelihood.phase_grid_terms({**THETA, "mass_1": m1}) for m1 in (45.0, 50.0)
    ]
    terms = {
        "m_vals": terms_per_sample[0]["m_vals"],
        "deltas": terms_per_sample[0]["deltas"],
        **{
            k: np.array([t[k] for t in terms_per_sample])
            for k in ("kappa2_modes", "rho2opt_const", "rho2opt_crossterms")
        },
    }
    grid = np.linspace(0, 2 * np.pi, 7)
    drawn = np.array([0.3, 4.2])
    psis = [THETA["psi"]]
    on_grid = likelihood.log_likelihood_from_phase_grid_terms(terms, grid, psis)
    at_drawn = likelihood.log_likelihood_from_phase_grid_terms(
        terms, drawn[:, None], psis
    )
    assert on_grid.shape == (2, 7, 1) and at_drawn.shape == (2, 1, 1)
    for i, t in enumerate(terms_per_sample):
        np.testing.assert_allclose(
            on_grid[i], likelihood.log_likelihood_from_phase_grid_terms(t, grid, psis)
        )
        np.testing.assert_allclose(
            at_drawn[i],
            likelihood.log_likelihood_from_phase_grid_terms(t, drawn[i : i + 1], psis),
        )


def test_terms_reproduce_direct_likelihood_at_off_grid_psi(likelihood):
    """log L from the terms at off-grid (phase, psi) equals the direct
    likelihood, so both s(psi) = cos2psi s(0) + sin2psi s(pi/4) and the mode algebra
    hold through the real projection pipeline."""
    phases = np.array([0.37, 2.9, 5.81])
    psis = np.array([0.1, 1.2, 2.8])
    # As in test_terms_reproduce_direct_likelihood_at_off_grid_phase, pyseobnr's
    # multi-phase and single-phase evaluations differ by ~1e-5 nats.
    approximant = likelihood.waveform_generator.approximant_str
    atol = _atol(approximant)
    terms = likelihood.phase_grid_terms(THETA)
    grid = likelihood.log_likelihood_from_phase_grid_terms(terms, phases, psis)
    direct = [
        [likelihood.log_likelihood({**THETA, "phase": p, "psi": s}) for s in psis]
        for p in phases
    ]
    assert grid.shape == (3, 3)
    np.testing.assert_allclose(grid, direct, rtol=1e-9, atol=atol)


def test_stacked_terms_at_one_point_per_sample(likelihood):
    """Stacked terms evaluate at one (phase, psi) per sample, shape (N, 1, 1).
    This is what the synthetic phase+psi cache uses."""
    thetas = [{**THETA, "mass_1": m1} for m1 in (45.0, 50.0)]
    # As in test_terms_reproduce_direct_likelihood_at_off_grid_phase, pyseobnr's
    # multi-phase and single-phase evaluations differ by ~1e-5 nats.
    approximant = likelihood.waveform_generator.approximant_str
    atol = _atol(approximant)
    per = [likelihood.phase_grid_terms(t) for t in thetas]
    terms = {
        "m_vals": per[0]["m_vals"],
        "deltas": per[0]["deltas"],
        **{
            k: np.array([t[k] for t in per])
            for k in ("kappa2_modes", "rho2opt_const", "rho2opt_crossterms")
        },
    }
    phase, psi = np.array([[1.0], [4.0]]), np.array([[0.3], [2.0]])
    out = likelihood.log_likelihood_from_phase_grid_terms(terms, phase, psi)
    direct = [
        likelihood.log_likelihood({**t, "phase": p[0], "psi": s[0]})
        for t, p, s in zip(thetas, phase, psi)
    ]
    assert out.shape == (2, 1, 1)
    np.testing.assert_allclose(out[:, 0, 0], direct, rtol=1e-9, atol=atol)
    # A shared (phase, psi) grid gives (N, G, H).
    grid = likelihood.log_likelihood_from_phase_grid_terms(
        terms, np.linspace(0, 2 * np.pi, 5), np.linspace(0, np.pi, 3)
    )
    assert grid.shape == (2, 5, 3)


def test_phase_psi_algebra_matches_brute_force():
    """The (phase, psi) grid algebra, checked without a waveform model: terms built
    from random per-mode strains A_m (psi = 0) and B_m (psi = pi/4) and random data
    reproduce the brute-force log Zn + Re<d, mu> - <mu, mu> / 2 with
    mu(phase, psi) = sum_m exp(-i m phase) [cos 2psi A_m + sin 2psi B_m]."""
    rng = np.random.default_rng(0)
    ifos, n_bins, m_vals = ["H1", "L1"], 40, list(range(-3, 4))

    def strain():
        return rng.normal(size=n_bins) + 1j * rng.normal(size=n_bins)

    basis = [{m: {ifo: strain() for ifo in ifos} for m in m_vals} for _ in range(2)]
    d = {ifo: strain() for ifo in ifos}
    log_Zn = -0.5 * sum(inner_product(d[ifo], d[ifo]) for ifo in ifos)

    def overlap(x, y):
        return sum(np.sum(x[ifo].conj() * y[ifo]) for ifo in ifos)

    from collections import defaultdict

    crossterms = defaultdict(lambda: np.zeros((2, 2), dtype=complex))
    for i, m in enumerate(m_vals):
        for n in m_vals[i + 1 :]:
            pair = np.array([[overlap(b[m], c[n]) for c in basis] for b in basis])
            crossterms[n - m] += pair + pair.T
    deltas = sorted(crossterms)
    terms = {
        "m_vals": np.array(m_vals),
        "deltas": np.array(deltas),
        "kappa2_modes": np.array([[overlap(d, b[m]) for m in m_vals] for b in basis]),
        "rho2opt_const": np.array(
            [
                [sum(overlap(b[m], c[m]).real for m in m_vals) for c in basis]
                for b in basis
            ]
        ),
        "rho2opt_crossterms": np.moveaxis(
            np.array([crossterms[delta] for delta in deltas]), 0, -1
        ),
    }

    class _Terms:
        pass

    fake = _Terms()
    fake.log_Zn = log_Zn
    phases = np.linspace(0, 2 * np.pi, 9)
    psis = np.linspace(0, np.pi, 6)
    fast = StationaryGaussianGWLikelihood.log_likelihood_from_phase_grid_terms(
        fake, terms, phases, psis
    )

    brute = np.zeros((len(phases), len(psis)))
    for i, phase in enumerate(phases):
        for j, psi in enumerate(psis):
            mu = {
                ifo: sum(
                    np.exp(-1j * m * phase)
                    * (
                        np.cos(2 * psi) * basis[0][m][ifo]
                        + np.sin(2 * psi) * basis[1][m][ifo]
                    )
                    for m in m_vals
                )
                for ifo in ifos
            }
            brute[i, j] = log_Zn + overlap(d, mu).real - 0.5 * overlap(mu, mu).real
    np.testing.assert_allclose(fast, brute, rtol=1e-10, atol=1e-10)


def _bns_likelihood_22(**likelihood_kwargs):
    """A BNS likelihood whose phase shift is a global exp(2i phase) factor, and a
    precessing parameter point for it. Extra keyword arguments go to the likelihood;
    the data are the same for every call."""
    domain = UniformFrequencyDomain(f_min=20.0, f_max=512.0, delta_f=1 / 4.0)
    rng = np.random.default_rng(42)
    waveform, asds = {}, {}
    for ifo in ["H1", "L1"]:
        d = (rng.normal(size=len(domain)) + 1j * rng.normal(size=len(domain))) * 1e-23
        waveform[ifo] = np.where(domain.frequency_mask, d, 0.0)
        asds[ifo] = np.where(domain.frequency_mask, 1e-23, 1.0)
    theta = {
        **THETA,
        "mass_1": 1.6,
        "mass_2": 1.3,
        "lambda_1": 400.0,
        "lambda_2": 600.0,
        "luminosity_distance": 100.0,
    }
    likelihood = StationaryGaussianGWLikelihood(
        wfg_kwargs={
            "approximant": "IMRPhenomXP_NRTidalv3",
            "f_ref": 20.0,
            # Bilby's convention: a phase shift then also rotates the in-plane
            # spins, which is what makes the (2, 2) dependence exact.
            "spin_conversion_phase": None,
        },
        wfg_domain=domain,
        data_domain=domain,
        event_data={"waveform": waveform, "asds": asds},
        t_ref=1126259462.4,
        **likelihood_kwargs,
    )
    assert likelihood.waveform_generator.phase_is_global_factor
    return likelihood, theta


def test_terms_22_reproduce_direct_likelihood():
    """The (2, 2) terms evaluate to the direct log likelihood at any phase, for a
    model whose phase shift is a global exp(2i phase) factor. This is what lets
    importance sampling reuse the value cached by the synthetic phase on the
    (2, 2) path, which is the only exact route for the NRTidal family (LALSimulation
    implements no frequency-domain modes for it)."""
    likelihood, theta = _bns_likelihood_22()
    phases = np.array([0.37, 2.9, 5.81])
    terms = likelihood.phase_grid_terms_22(theta)
    from_terms = likelihood.log_likelihood_22_from_terms(terms, phases)
    direct = [likelihood.log_likelihood({**theta, "phase": p}) for p in phases]
    np.testing.assert_allclose(from_terms, direct, rtol=1e-9)

    # Stacked along a leading sample axis, as the synthetic phase evaluates them.
    stacked = {k: np.array([v, v]) for k, v in terms.items()}
    at_drawn = likelihood.log_likelihood_22_from_terms(stacked, phases[:2, None])
    assert at_drawn.shape == (2, 1)
    np.testing.assert_allclose(at_drawn[:, 0], direct[:2], rtol=1e-9)


def test_phase_psi_terms_22_reproduce_direct_likelihood():
    """The (2, 2) terms at the two basis angles give the direct log likelihood at
    any (phase, psi), from one waveform evaluation, and at the sample's own psi the
    same terms as `phase_grid_terms_22`. This is what the (phase, psi) factor's
    (2, 2) path and its cached log likelihood rest on."""
    likelihood, theta = _bns_likelihood_22()
    terms = likelihood.phase_psi_terms_22(theta)
    assert terms["d_inner_h"].shape == (2,) and terms["h_inner_h"].shape == (2, 2)

    phases = np.array([0.37, 2.9, 5.81])
    psis = np.array([0.2, 1.1, 2.75])
    at_psi = likelihood.terms_22_at_psi(terms, psis[:, None])
    from_terms = likelihood.log_likelihood_22_from_terms(
        {k: v[:, 0] for k, v in at_psi.items()}, phases[:, None]
    )[:, 0]
    direct = [
        likelihood.log_likelihood({**theta, "phase": phase, "psi": psi})
        for phase, psi in zip(phases, psis)
    ]
    np.testing.assert_allclose(from_terms, direct, rtol=1e-9)
    assert np.ptp(direct) > 1.0  # the check is not dominated by log_Zn

    own = likelihood.terms_22_at_psi(terms, np.array([theta["psi"]]))
    expected = likelihood.phase_grid_terms_22(theta)
    for k in ("d_inner_h", "h_inner_h"):
        np.testing.assert_allclose(own[k][0], expected[k], rtol=1e-12)


def test_terms_22_share_the_phase_grid_guards():
    """The (2, 2) producers describe the plain likelihood, like `phase_grid_terms`,
    and refuse a phase-marginalized one in the same way."""
    likelihood, theta = _bns_likelihood_22()
    likelihood.phase_marginalization = True
    for producer in (likelihood.phase_grid_terms_22, likelihood.phase_psi_terms_22):
        with pytest.raises(ValueError, match="phase-marginalized"):
            producer(theta)


def test_phase_grid_raise_points_at_the_exact_22_path():
    """With a spin convention the mode sum cannot use, the error says so -- and for a
    model whose phase shift is a global factor it also says that the (2, 2) path is
    exact there, which is the cheaper way out rather than fixing the convention."""
    domain = UniformFrequencyDomain(f_min=20.0, f_max=512.0, delta_f=1.0)
    event_data = {
        "waveform": {ifo: np.zeros(len(domain), dtype=complex) for ifo in ["H1"]},
        "asds": {ifo: np.ones(len(domain)) for ifo in ["H1"]},
    }
    for approximant, hinted in (("IMRPhenomXP", True), ("IMRPhenomXPHM", False)):
        likelihood = StationaryGaussianGWLikelihood(
            wfg_kwargs={
                "approximant": approximant,
                "f_ref": 20.0,
                "spin_conversion_phase": None,
            },
            wfg_domain=domain,
            data_domain=domain,
            event_data=event_data,
            t_ref=1126259462.4,
        )
        with pytest.raises(ValueError, match="spin_conversion_phase = 0") as excinfo:
            likelihood.phase_grid_terms(THETA)
        assert ("approximation_22_mode" in str(excinfo.value)) is hinted


def test_scan_phase_psi_marginalized_likelihood_matches_phase_marginalized_path():
    """The chirp-mass scan's likelihood for draws without psi (phase- and
    psi-marginalized networks) equals the existing phase-marginalized (2, 2)
    likelihood averaged over the psi grid, and its SNR is that path's SNR maximized
    over psi."""
    from scipy.special import logsumexp

    from dingo.gw.inference.scan import _phase_psi_marginalized_log_likelihood

    likelihood, theta = _bns_likelihood_22()
    theta = {k: v for k, v in theta.items() if k not in ("phase", "psi")}
    psis = np.arange(16) * np.pi / 16
    log_likelihood, snr = _phase_psi_marginalized_log_likelihood(
        likelihood, psis, theta
    )

    reference, _ = _bns_likelihood_22(
        phase_marginalization_kwargs={"approximation_22_mode": True}
    )
    reference.return_aux_snr = True
    per_psi = np.array(
        [reference.log_likelihood({**theta, "psi": psi}) for psi in psis]
    )
    np.testing.assert_allclose(
        log_likelihood, logsumexp(per_psi[:, 0]) - np.log(len(psis)), rtol=1e-10
    )
    np.testing.assert_allclose(snr, per_psi[:, 1].max(), rtol=1e-10)
    assert np.ptp(per_psi[:, 0]) > 1.0  # psi matters, so the average is a real check
