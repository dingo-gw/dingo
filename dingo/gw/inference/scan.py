"""Chirp-mass scan for prior-conditioned (DINGO-BNS) networks.

A chirp-mass-conditioned network infers parameters relative to a proxy value
that must be supplied per event. When no external trigger value is available,
this scan determines it from the data: sweep the proxy over the training
chirp-mass prior, draw a few samples per grid point in batched network passes,
and take the chirp mass of the maximum-likelihood draw (Dax et al., Nature 639,
49 (2025), Methods).

The sweep runs on the ordinary chain machinery: a `SampleTableFactor` roots the
chain in the pin table (one row per grid point), the conditioned `FlowFactor`
draws `num_samples` per row against per-row prepared data (the row-varying
heterodyne), and the usual reconstruction steps follow. The winner is selected
with a phase-marginalized likelihood on the (base-domain) event data.
"""

import math
from functools import partial

import numpy as np
import pandas as pd
from bilby.gw.prior import BBHPriorDict
from bilby.gw.utils import ln_i0
from scipy.special import logsumexp

from dingo.core.inference.composer import ChainComposer
from dingo.core.inference.steps import SampleTableFactor
from dingo.core.multiprocessing import apply_func_with_multiprocessing
from dingo.gw.gwutils import log_context_parameters
from dingo.gw.inference.context import GWSamplerContext
from dingo.gw.inference.sampler import single_network_steps
from dingo.gw.transforms import chirp_prior_conditioning_settings


def chirp_mass_scan_grid(model_metadata: dict, overlap_factor: int = 2) -> np.ndarray:
    """Proxy grid spanning the training chirp-mass prior at `kernel_width /
    overlap_factor` spacing, with the bounds inset by the kernel edges so that
    every chirp mass in the prior is within the kernel of some grid point.

    Parameters
    ----------
    model_metadata : dict
        The model metadata (with `dataset_settings` and `train_settings`).
    overlap_factor : int, default 2
        Grid points per kernel width.

    Returns
    -------
    np.ndarray
        The proxy grid (float64).
    """
    prior = BBHPriorDict(dict(model_metadata["dataset_settings"]["intrinsic_prior"]))[
        "chirp_mass"
    ]
    chirp_settings = chirp_prior_conditioning_settings(
        model_metadata["train_settings"]["data"]
    )
    kernel = BBHPriorDict(dict(chirp_settings["kernel"]))["chirp_mass"]
    num_points = math.ceil(
        (prior.maximum - prior.minimum)
        / (kernel.maximum - kernel.minimum)
        * overlap_factor
    )
    return np.linspace(
        prior.minimum - kernel.minimum, prior.maximum - kernel.maximum, num_points
    )


def chirp_mass_scan(
    model,
    event_data: dict,
    event_metadata: dict = None,
    fixed_context_parameters: dict = None,
    *,
    num_samples: int = 10,
    overlap_factor: int = 2,
    block_size: int = 32,
    num_psi: int = 256,
    num_processes: int = 1,
) -> dict:
    """Scan for the trigger chirp mass of an event.

    Draws `num_samples` posterior samples at each grid value of the chirp-mass
    proxy (one batched network pass over the whole grid), evaluates a
    phase-marginalized likelihood for every within-prior draw, and returns the
    maximum-likelihood draw's chirp mass as the trigger value.

    Parameters
    ----------
    model : BasePosteriorModel
        A chirp-mass-conditioned model (trained with `chirp_prior_conditioning`).
    event_data : dict
        The raw event data (strain + ASDs).
    event_metadata : dict, optional
        Per-event metadata.
    fixed_context_parameters : dict, optional
        Fixed values for the model's remaining (non-proxy) context parameters,
        e.g. the sky position for a sky-conditioned network. The scan fills
        `chirp_mass_proxy` itself.
    num_samples : int, default 10
        Draws per grid point.
    overlap_factor : int, default 2
        Grid points per kernel width.
    block_size : int, default 32
        Grid points per sweep block; bounds the transient memory of the
        row-wise data preparation and the network batch.
    num_psi : int, default 256
        Polarization-angle grid points on [0, pi) over which the likelihood is
        marginalized when the network does not sample psi (psi-marginalized
        networks). Unused when the draws carry psi.
    num_processes : int, default 1
        Parallel processes for the likelihood evaluations.

    Returns
    -------
    dict
        `chirp_mass_trigger` (the winner), `snr` and `max_log_likelihood` (its
        trigger quality), `grid`, `samples` (all within-prior draws with their
        `log_likelihood` and `snr`), and `settings` (the scan configuration).
    """
    metadata = model.base_metadata
    data_settings = metadata["train_settings"]["data"]
    inference_parameters = data_settings["inference_parameters"]
    context_parameters = data_settings.get("context_parameters") or []
    if (
        "chirp_mass_proxy" not in context_parameters
        or chirp_prior_conditioning_settings(data_settings) is None
    ):
        raise ValueError(
            "The chirp-mass scan requires a model conditioned on chirp_mass_proxy "
            "(trained with chirp_prior_conditioning)."
        )
    pins = dict(fixed_context_parameters or {})
    pins.pop("chirp_mass_proxy", None)
    logs = log_context_parameters(data_settings)
    expected = {logs.get(p, p) for p in context_parameters} - {"chirp_mass_proxy"}
    if set(pins) != expected:
        raise ValueError(
            f"The scan fills chirp_mass_proxy; provide fixed_context_parameters "
            f"for the remaining context parameters {sorted(expected)}, "
            f"got {sorted(pins)}."
        )

    grid = chirp_mass_scan_grid(metadata, overlap_factor)

    context = GWSamplerContext.from_model(model, event_data, event_metadata, pins)
    # The network is given ln X for a pinned X.
    for log_x, x in logs.items():
        pins[log_x] = np.log(pins[x])
    # The same chain as `from_model` builds, rooted here in the grid table.
    tail_steps = single_network_steps(model, context.prior)
    # Sweep the grid in blocks: a fixed table roots the chain and the flow draws
    # `num_samples` per table row, so the block size bounds both the transient
    # base-domain memory of the row-wise data preparation and the network batch.
    # The chain is density-free (no stored table log-prob) -- the scan selects on
    # the likelihood, not on a proposal density.
    frames = []
    for block in np.array_split(grid, math.ceil(len(grid) / block_size)):
        # Chain columns carry the network dtype (float32); the data preparation
        # extracts pin values at this precision, exactly as for fixed-proxy
        # pins.
        table = {"chirp_mass_proxy": block.astype(np.float32)}
        table.update(
            {k: np.full(len(block), v, dtype=np.float32) for k, v in pins.items()}
        )
        composer = ChainComposer([SampleTableFactor(table)] + tail_steps)
        out, _ = composer.sample_and_log_prob(num_samples, context)
        frames.append(pd.DataFrame({k: v.cpu().numpy() for k, v in out.items()}))
    theta = pd.concat(frames, ignore_index=True)

    # Restrict to draws within the prior (unphysical combinations cannot be
    # evaluated); the constraint factors are irrelevant for an argmax.
    prior_keys = [k for k in context.prior if k in theta.columns]
    log_prior = context.prior.ln_prob(theta[prior_keys], axis=0)
    theta = theta.iloc[np.flatnonzero(np.isfinite(log_prior))]
    if len(theta) == 0:
        raise ValueError(
            "No scan draws fall within the prior; cannot select a trigger value."
        )

    # Exact likelihood on the event data -- on the base domain for multibanded
    # models -- marginalized over the (unsampled) phase, and over psi when the
    # network does not sample it (phase- and psi-marginalized networks).
    use_base_domain = hasattr(context.domain, "base_domain")
    theta_likelihood = theta[prior_keys]
    if "psi" in theta_likelihood.columns:
        likelihood = context.likelihood(
            phase_marginalization_kwargs={"approximation_22_mode": True},
            use_base_domain=use_base_domain,
        )
        likelihood.return_aux_snr = True
        log_likelihood, snr = likelihood.log_likelihood_multi(
            theta_likelihood, num_processes=num_processes
        ).T
    else:
        likelihood = context.likelihood(use_base_domain=use_base_domain)
        psis = np.arange(num_psi) * np.pi / num_psi
        log_likelihood, snr = apply_func_with_multiprocessing(
            partial(_phase_psi_marginalized_log_likelihood, likelihood, psis),
            theta_likelihood,
            num_processes=num_processes,
        ).T

    winner = int(np.argmax(log_likelihood))
    samples = theta.assign(log_likelihood=log_likelihood, snr=snr)
    return {
        "chirp_mass_trigger": float(samples["chirp_mass"].iloc[winner]),
        "snr": float(snr[winner]),
        "max_log_likelihood": float(log_likelihood[winner]),
        "grid": grid,
        "samples": samples,
        "settings": {
            "num_samples": num_samples,
            "overlap_factor": overlap_factor,
            "block_size": block_size,
            "num_psi": num_psi if "psi" not in theta_likelihood.columns else None,
            "grid_size": len(grid),
        },
    }


def _phase_psi_marginalized_log_likelihood(likelihood, psis, theta):
    """The (2, 2)-mode log likelihood of one scan draw, marginalized over a uniform
    phase analytically and over a uniform psi on the grid `psis`, and the matched-
    filter SNR maximized over both.

    The draw is projected once at psi = 0 and psi = pi / 4 (`phase_psi_terms_22`);
    at any psi the phase-marginalized likelihood is then, as in
    `StationaryGaussianGWLikelihood._log_likelihood_phase_marginalized`,

        log L(psi) = log_Zn + ln I0(|(d, h(psi))|) - (h(psi), h(psi)) / 2,

    and the psi marginal is its mean over the grid.

    Returns
    -------
    np.ndarray
        [log_likelihood, snr].
    """
    terms = likelihood.terms_22_at_psi(likelihood.phase_psi_terms_22(theta), psis)
    d_inner_h = np.abs(terms["d_inner_h"])
    h_inner_h = terms["h_inner_h"]
    log_l = likelihood.log_Zn + ln_i0(d_inner_h) - h_inner_h / 2
    log_likelihood = logsumexp(log_l) - np.log(len(psis))
    snr = np.max(d_inner_h / np.sqrt(h_inner_h))
    return np.array([log_likelihood, snr])
