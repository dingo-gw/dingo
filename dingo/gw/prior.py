from copy import deepcopy
import re

from bilby.gw.prior import BBHPriorDict
from bilby.gw.conversion import (
    fill_from_fixed_priors,
    convert_to_lal_binary_black_hole_parameters,
)
from bilby.core.prior import LogUniform, Prior, PriorDict, Uniform, Sine, Cosine
from bilby.core.utils import random

import numpy as np
from typing import Dict, Set, Any
import warnings

# Silence INFO and WARNING messages from bilby
import logging

logging.getLogger("bilby").setLevel("ERROR")


class BBHExtrinsicPriorDict(BBHPriorDict):
    """
    This class is the same as BBHPriorDict except that it does not require mass parameters.

    It also contains a method for estimating the standardization parameters.

    A prior may name another parameter X of the dict as its maximum (see
    `insert_named_maxima`). X is then drawn first, and the bounded parameter below it,
    row by row. `bounds` holds the X of each bounded parameter.

    TODO:
        * Add support for zenith/azimuth
        * Defaults?
    """

    def from_dictionary(self, dictionary):
        """Build the priors. A prior that names a parameter X as its maximum is built
        on the largest X."""
        dictionary, self.bounds = insert_named_maxima(dictionary)
        super().from_dictionary(dictionary)
        for key, x in self.bounds.items():
            if not self[x].minimum > self[key].minimum:
                raise ValueError(
                    f"The {x} prior minimum ({self[x].minimum}) must exceed the "
                    f"{key} prior minimum ({self[key].minimum})."
                )

    def sample_subset(self, keys=iter([]), size=None):
        """Draw the parameters. A parameter bounded by another parameter is drawn
        below the drawn bound, row by row."""
        samples = super().sample_subset(keys=keys, size=size)
        for key, x in self.bounds.items():
            if key in samples:
                samples[key] = sample_below(self[key], samples[x], size)
        return samples

    def copy(self):
        """Copy the dict. bilby rebuilds it from the priors, which loses `bounds`."""
        prior = super().copy()
        prior.bounds = self.bounds
        return prior

    def default_conversion_function(self, sample):
        out_sample = fill_from_fixed_priors(sample, self)
        out_sample, _ = convert_to_lal_binary_black_hole_parameters(out_sample)

        # The previous call sometimes adds phi_jl, phi_12 parameters. These are
        # not needed so they can be deleted.
        if "phi_jl" in out_sample.keys():
            del out_sample["phi_jl"]
        if "phi_12" in out_sample.keys():
            del out_sample["phi_12"]

        return out_sample

    def mean_std(self, keys=([]), sample_size=50000, force_numerical=False):
        """
        Calculate the mean and standard deviation over the prior.

        Parameters
        ----------
        keys: list(str)
            A list of desired parameter names
        sample_size: int
            For nonanalytic priors, number of samples to use to estimate the
            result.
        force_numerical: bool (False)
            Whether to force a numerical estimation of result, even when
            analytic results are available (useful for testing)

        Returns dictionaries for the means and standard deviations.

        TODO: Fix for constrained priors. Shouldn't be an issue for extrinsic parameters.
        """
        mean = {}
        std = {}

        if not force_numerical:
            # First try to calculate analytically (works for standard priors)
            estimation_keys = []
            for key in keys:
                p = self[key]
                # A few analytic cases
                if key in self.bounds:
                    # A bounded parameter does not follow its prior on the largest X.
                    estimation_keys.append(key)
                elif isinstance(p, Uniform):
                    mean[key] = (p.maximum + p.minimum) / 2.0
                    std[key] = np.sqrt((p.maximum - p.minimum) ** 2.0 / 12.0).item()
                elif isinstance(p, Sine) and p.minimum == 0.0 and p.maximum == np.pi:
                    mean[key] = np.pi / 2.0
                    std[key] = np.sqrt(0.25 * (np.pi**2) - 2).item()
                elif (
                    isinstance(p, Cosine)
                    and p.minimum == -np.pi / 2
                    and p.maximum == np.pi / 2
                ):
                    mean[key] = 0.0
                    std[key] = np.sqrt(0.25 * (np.pi**2) - 2).item()
                else:
                    estimation_keys.append(key)
        else:
            estimation_keys = keys

        # For remaining parameters, estimate numerically
        if len(estimation_keys) > 0:
            samples = self.sample_subset(keys, size=sample_size)
            samples = self.default_conversion_function(samples)
            for key in estimation_keys:
                if key in samples.keys():
                    mean[key] = np.mean(samples[key]).item()
                    std[key] = np.std(samples[key]).item()

        return mean, std


default_extrinsic_dict = {
    "dec": "bilby.core.prior.Cosine(minimum=-np.pi/2, maximum=np.pi/2, name='dec')",
    "ra": 'bilby.core.prior.Uniform(minimum=0., maximum=2*np.pi, boundary="periodic", name="ra")',
    "geocent_time": "bilby.core.prior.Uniform(minimum=-0.1, maximum=0.1, name='geocent_time')",
    "psi": 'bilby.core.prior.Uniform(minimum=0.0, maximum=np.pi, boundary="periodic", name="psi")',
    "luminosity_distance": "bilby.core.prior.Uniform(minimum=100.0, maximum=6000.0, name='luminosity_distance')",
}

default_intrinsic_dict = {
    "mass_1": "bilby.core.prior.Constraint(minimum=10.0, maximum=80.0, name='mass_1')",
    "mass_2": "bilby.core.prior.Constraint(minimum=10.0, maximum=80.0, name='mass_2')",
    "mass_ratio": "bilby.gw.prior.UniformInComponentsMassRatio(minimum=0.125, maximum=1.0, name='mass_ratio')",
    "chirp_mass": "bilby.gw.prior.UniformInComponentsChirpMass(minimum=25.0, maximum=100.0, name='chirp_mass')",
    "luminosity_distance": 1000.0,
    "theta_jn": "bilby.core.prior.Sine(minimum=0.0, maximum=np.pi, name='theta_jn')",
    "phase": 'bilby.core.prior.Uniform(minimum=0.0, maximum=2*np.pi, boundary="periodic", name="phase")',
    "a_1": "bilby.core.prior.Uniform(minimum=0.0, maximum=0.99, name='a_1')",
    "a_2": "bilby.core.prior.Uniform(minimum=0.0, maximum=0.99, name='a_2')",
    "tilt_1": "bilby.core.prior.Sine(minimum=0.0, maximum=np.pi, name='tilt_1')",
    "tilt_2": "bilby.core.prior.Sine(minimum=0.0, maximum=np.pi, name='tilt_2')",
    "phi_12": 'bilby.core.prior.Uniform(minimum=0.0, maximum=2*np.pi, boundary="periodic", name="phi_12")',
    "phi_jl": 'bilby.core.prior.Uniform(minimum=0.0, maximum=2*np.pi, boundary="periodic", name="phi_jl")',
    "lambda_1": "bilby.core.prior.Uniform(minimum=0.0, maximum=5000.0, name='lambda_1')",
    "lambda_2": "bilby.core.prior.Uniform(minimum=0.0, maximum=5000.0, name='lambda_2')",
    "geocent_time": 0.0,
}

default_inference_parameters = [
    "chirp_mass",
    "mass_ratio",
    "phase",
    "a_1",
    "a_2",
    "tilt_1",
    "tilt_2",
    "phi_12",
    "phi_jl",
    "theta_jn",
    "luminosity_distance",
    "geocent_time",
    "ra",
    "dec",
    "psi",
]


class WithLogUniformFraction(Prior):
    """
    A prior `base` mixed with a log-uniform prior on the same range. The density is

        p(x) = (1 - eps) p_base(x) + eps / (x ln(maximum / minimum)),

    where eps is `log_uniform_fraction`, in [0, 1].
    """

    def __init__(self, base: Prior, log_uniform_fraction: float):
        if not 0 <= log_uniform_fraction <= 1:
            raise ValueError(
                f"log_uniform_fraction must be in [0, 1], got {log_uniform_fraction}."
            )
        super().__init__(name=base.name, minimum=base.minimum, maximum=base.maximum)
        self.base = base
        self.log_uniform_fraction = log_uniform_fraction
        self.log_uniform = LogUniform(base.minimum, base.maximum)

    def prob(self, val):
        """Evaluate the density p(val) given in the class docstring."""
        eps = self.log_uniform_fraction
        return (1 - eps) * self.base.prob(val) + eps * self.log_uniform.prob(val)

    def cdf(self, val):
        eps = self.log_uniform_fraction
        return (1 - eps) * self.base.cdf(val) + eps * self.log_uniform.cdf(val)

    def sample(self, size: int | None = None):
        """Draw `size` values, or a single number by default."""
        return sample_below(self, self.maximum, size)

    def rescale(self, val):
        raise NotImplementedError("The mixture has no closed-form inverse CDF.")


def sample_below(prior: Prior, maximum, size: int | None = None):
    """Draw from a prior truncated at `maximum`, which is one number or one value per
    draw. The draws are as accurate as the prior's own CDF, which bilby tabulates on a
    fixed grid for cosmological distance priors."""
    if isinstance(prior, WithLogUniformFraction):
        # Each part is truncated on its own, which keeps the log-uniform fraction.
        log_uniform = random.rng.uniform(size=size) < prior.log_uniform_fraction
        return np.where(
            log_uniform,
            sample_below(prior.log_uniform, maximum, size),
            sample_below(prior.base, maximum, size),
        )[()]
    # Inverse transform sampling on [minimum, maximum].
    return prior.rescale(random.rng.uniform(size=size) * prior.cdf(maximum))


def insert_named_maxima(
    prior_settings: dict, values: dict | None = None
) -> tuple[dict, dict]:
    """
    Replace the parameter names that priors give as their maxima by numbers.

    A prior may name another parameter X of the same settings as its maximum:

        luminosity_distance_max: bilby.core.prior.LogUniform(minimum=150.0,
            maximum=20000.0)
        luminosity_distance: bilby.gw.prior.UniformComovingVolume(minimum=100.0,
            maximum=luminosity_distance_max, name='luminosity_distance')

    bilby cannot build a prior from the name, so a number is inserted for it. This is
    `values[X]` if values are given, and otherwise the largest X, the maximum of the
    prior of X. The prior must be one that a smaller maximum truncates, as for Uniform,
    PowerLaw and UniformComovingVolume.

    Returns
    -------
    dict
        A copy of the settings with numbers in place of the names.
    dict
        The X of each bounded parameter, here
        {"luminosity_distance": "luminosity_distance_max"}.
    """
    settings, bounds = dict(prior_settings), {}
    names = "|".join(map(re.escape, prior_settings))
    named_maximum = re.compile(rf"\bmaximum\s*=\s*({names})\b")
    for key, value in prior_settings.items():
        named = isinstance(value, str) and named_maximum.search(value)
        if named:
            bounds[key] = x = named[1]
            largest = PriorDict({x: settings[x]})[x].maximum
            number = float(largest if values is None else values[x])
            settings[key] = named_maximum.sub(f"maximum={number}", value, count=1)
    return settings, bounds


def insert_pinned_maxima(prior_settings: dict, fixed_context_parameters: dict) -> dict:
    """
    Insert the pinned bounds of an analysis into the prior settings.

    Training draws a parameter X that a prior names as its maximum (see
    `insert_named_maxima`). An analysis pins X: the prior is then truncated at the
    pinned value, and X is no longer a parameter. Settings without a named maximum
    are returned unchanged.

    Parameters
    ----------
    prior_settings : dict
        Prior settings, as strings.
    fixed_context_parameters : dict
        The pinned context parameters of the analysis.

    Returns
    -------
    dict
        A copy of the settings with the pinned value in place of each name X,
        without X.

    Raises
    ------
    ValueError
        If X is not pinned, or is pinned outside the range of its prior.
    """
    values = {}
    for x in insert_named_maxima(prior_settings)[1].values():
        if x not in fixed_context_parameters:
            raise ValueError(
                f"A prior is truncated at {x}: pin {x} in the fixed context parameters."
            )
        values[x] = float(fixed_context_parameters[x])
        x_prior = PriorDict({x: prior_settings[x]})[x]
        if not x_prior.minimum <= values[x] <= x_prior.maximum:
            raise ValueError(
                f"The pinned {x} = {values[x]:.6g} is outside the trained range "
                f"[{x_prior.minimum}, {x_prior.maximum}]."
            )
    settings, _ = insert_named_maxima(prior_settings, values)
    return {k: v for k, v in settings.items() if k not in values}


def build_prior_with_defaults(prior_settings: Dict[str, str]):
    """
    Generate BBHPriorDict based on dictionary of prior settings,
    allowing for default values.

    Parameters
    ----------
    prior_settings: Dict
        A dictionary containing prior definitions for intrinsic parameters
        Allowed values for each parameter are:
            * 'default' to use a default prior
            * a string for a custom prior, e.g.,
               "Uniform(minimum=10.0, maximum=80.0, name=None, latex_label=None, unit=None, boundary=None)"

    Depending on the particular prior choices the dimensionality of a
    parameter sample obtained from the returned GWPriorDict will vary.
    """

    full_prior_settings = deepcopy(prior_settings)
    for k, v in prior_settings.items():
        if v == "default":
            full_prior_settings[k] = default_intrinsic_dict[k]

    return BBHPriorDict(full_prior_settings)


def split_off_extrinsic_parameters(theta):
    """
    Split theta into intrinsic and extrinsic parameters.

    Parameters
    ----------
    theta: dict
        BBH parameters. Includes intrinsic parameters to be passed to waveform
        generator, and extrinsic parameters for detector projection.

    Returns
    -------
    theta_intrinsic: dict
        BBH intrinsic parameters.
    theta_extrinsic: dict
        BBH extrinsic parameters (includes calibration parameters).
    """
    extrinsic_parameters = ["geocent_time", "luminosity_distance", "ra", "dec", "psi"]
    theta_intrinsic = {}
    theta_extrinsic = {}
    for k, v in theta.items():
        if k in extrinsic_parameters or "recalib" in k:
            theta_extrinsic[k] = v
        else:
            theta_intrinsic[k] = v
    # set fiducial values for time and distance
    theta_intrinsic["geocent_time"] = 0
    theta_intrinsic["luminosity_distance"] = 100
    return theta_intrinsic, theta_extrinsic
