from functools import partial
from multiprocessing import Pool
from math import isclose

import numpy as np
import astropy.units as u
from typing import Dict, List, Tuple, Union, Callable
from numbers import Number
import warnings
import pandas as pd
from threadpoolctl import ThreadpoolController

import lal
import lalsimulation as LS

from bilby.gw.conversion import (
    convert_to_lal_binary_black_hole_parameters,
    bilby_to_lalsimulation_spins,
)
from bilby.gw.utils import (
    lalsim_SimInspiralWaveformParamsInsertTidalLambda1,
    lalsim_SimInspiralWaveformParamsInsertTidalLambda2,
)

import dingo.gw.waveform_generator.wfg_utils as wfg_utils
import dingo.gw.waveform_generator.frame_utils as frame_utils
from dingo.gw.domains import (
    Domain,
    UniformFrequencyDomain,
    MultibandedFrequencyDomain,
    TimeDomain,
)
from dingo.gw.transforms.waveform_transforms import DecimateAll


# Highest ell each approximant returns by default, used to size the DFT phase grid
# when mode_list is not given (LAL exposes no API to query an approximant's mode content)
DEFAULT_ELL_MAX = {
    "IMRPhenomXPHM": 4,
    # Through the DFT only: dingo's individual-mode route does not reproduce
    # IMRPhenomXPNR's polarizations (mismatch ~1e-3), so it is not enabled for it.
    "IMRPhenomXPNR": 4,
    "SEOBNRv5PHM": 4,
    "NRSur7dq4": 4,
}

# The approximants LALSimulation implements, by name. Membership cannot be tested with
# GetApproximantFromString(): for a name it does not know, such as the gwsignal-only
# SEOBNRv5PHM, it logs an error and returns EOBNR.
LAL_APPROXIMANTS = {
    LS.GetStringFromApproximant(i): i
    for i in range(LS.NumApproximants)
    if LS.SimInspiralImplementedFDApproximants(i)
    or LS.SimInspiralImplementedTDApproximants(i)
}


# Approximants whose co-precessing content is a single (2, |m| = 2) pair, so that a
# phase shift multiplies the waveform by exp(2i phase) and the (2, 2) synthetic
# phase is exact. The precessing ones need Bilby's spin convention
# (spin_conversion_phase = None), where a phase shift also rotates the in-plane
# spins; the aligned-spin ones have no in-plane spins, so any convention works.
# WaveformGenerator.phase_is_global_factor reads these, and
# probe_phase_global_factor() checks the property on the waveform itself.
PRECESSING_22_APPROXIMANTS = frozenset(
    {
        "IMRPhenomPv2",
        "IMRPhenomPv2_NRTidal",
        "IMRPhenomPv2_NRTidalv2",
        "IMRPhenomPv3",
        "IMRPhenomXP",
        "IMRPhenomXP_NRTidalv2",
        "IMRPhenomXP_NRTidalv3",
    }
)
ALIGNED_22_APPROXIMANTS = frozenset(
    {
        "IMRPhenomD",
        "IMRPhenomD_NRTidal",
        "IMRPhenomD_NRTidalv2",
        "IMRPhenomNSBH",
        "IMRPhenomXAS",
        "IMRPhenomXAS_NRTidalv2",
        "IMRPhenomXAS_NRTidalv3",
        "SEOBNRv4_ROM",
        "SEOBNRv4_ROM_NRTidal",
        "SEOBNRv4_ROM_NRTidalv2",
        "SEOBNRv4_ROM_NRTidalv2_NSBH",
        "SEOBNRv4T_surrogate",
        "SEOBNRv5_ROM",
        "SEOBNRv5_ROM_NRTidalv3",
        "TaylorF2",
    }
)

# Precessing IMRPhenomXP is not reproducible in lalsimulation builds with OpenMP (as on
# conda-forge) when more than one thread is used, due to a data race in the loop over
# frequencies (https://git.ligo.org/lscsoft/lalsuite/-/issues/627). For these
# approximants, WaveformGenerator calls LAL with a single OpenMP thread.
# IMRPhenomXPHM is not affected.
SINGLE_OPENMP_THREAD_APPROXIMANTS = frozenset(
    {
        "IMRPhenomXP",
        "IMRPhenomXP_NRTidalv2",
        "IMRPhenomXP_NRTidalv3",
    }
)
# Created once, since finding the loaded OpenMP libraries takes ~ 2 ms.
THREADPOOL_CONTROLLER = ThreadpoolController()

# Waveform generator settings that are not waveform kwargs.
NON_WAVEFORM_KWARGS = frozenset({"new_interface"})


def get_lal_params(mode_list: List[Tuple] = None, **waveform_kwargs) -> lal.Dict:
    """
    Build the LAL dictionary from the mode list and the waveform kwargs.

    As in Bilby, a keyword `Key` is inserted with LALSimulation's
    `SimInspiralWaveformParamsInsertKey`. Keywords without such a function, or with
    value None, are skipped.

    Parameters
    ----------
    mode_list : List[Tuple]
        The (ell, m) modes to include. If None, the mode array is not set.
    waveform_kwargs
        Optional LAL waveform parameters.

    Returns
    -------
    lal_params : lal.Dict
    """
    lal_params = lal.CreateDict()
    for key, value in waveform_kwargs.items():
        insert = getattr(LS, f"SimInspiralWaveformParamsInsert{key}", None)
        if insert is not None and value is not None:
            insert(lal_params, value)
    if mode_list is not None:
        ma = LS.SimInspiralCreateModeArray()
        for ell, m in mode_list:
            LS.SimInspiralModeArrayActivateMode(ma, int(ell), int(m))
        LS.SimInspiralWaveformParamsInsertModeArray(lal_params, ma)
    return lal_params


def unused_lal_params(waveform_kwargs: Dict) -> List[str]:
    """Return the keys of waveform_kwargs that are not LAL waveform parameters."""
    return [
        key
        for key in waveform_kwargs
        if not hasattr(LS, f"SimInspiralWaveformParamsInsert{key}")
    ]


class WaveformGenerator:
    """Generate polarizations using LALSimulation routines in the specified domain for a
    single GW coalescence given a set of waveform parameters.
    """

    # LALSimulation generates by approximant number; gwsignal, in the subclass below,
    # generates by name and needs none.
    requires_lal_approximant = True

    def __init__(
        self,
        approximant: str,
        domain: Domain,
        f_ref: float,
        f_start: float = None,
        mode_list: List[Tuple] = None,
        transform=None,
        spin_conversion_phase=None,
        use_dft_phase_decomposition: bool = True,
        **kwargs,
    ):
        """
        Parameters
        ----------
        approximant : str
            Waveform "approximant" string understood by lalsimulation
            This is defines which waveform model is used.
        domain : Domain
            Domain object that specifies on which physical domain the
            waveform polarizations will be generated, e.g. Fourier
            domain, time domain.
        f_ref : float
            Reference frequency for the waveforms
        f_start : float
            Starting frequency for waveform generation. This is optional, and if not
            included, the starting frequency will be set to f_min. This exists so that
            EOB waveforms can be generated starting from a lower frequency than f_min.
        mode_list : List[Tuple]
            A list of waveform (ell, m) modes to include when generating
            the polarizations. Can also be given as mode_array, as in Bilby.
        spin_conversion_phase : float = None
            Value for phiRef when computing cartesian spins from bilby spins via
            bilby_to_lalsimulation_spins. The common convention is to use the value of
            the phase parameter here, which is also used in the spherical harmonics
            when combining the different modes. If spin_conversion_phase = None,
            this default behavior is adapted.
            For dingo, this convention for the phase parameter makes it impossible to
            treat the phase as an extrinsic parameter, since we can only account for
            the change of phase in the spherical harmonics when changing the phase (in
            order to also change the cartesian spins -- specifically, to rotate the spins
            by phase in the sx-sy plane -- one would need to recompute the modes,
            which is expensive).
            By setting spin_conversion_phase != None, we impose the convention to always
            use phase = spin_conversion_phase when computing the cartesian spins.
        use_dft_phase_decomposition : bool = True
            If True (the default), generate_hplus_hcross_m() obtains the
            m-components of the polarizations by evaluating the summed
            polarizations at N = 2 * ell_max + 1 equally-spaced values of the
            coalescence phase and inverting with a DFT, rather than by generating
            the individual inertial-frame modes. This avoids materializing, and
            independently conditioning and FFT-ing, all N_modes mode arrays, and
            is faster for models that expose a direct polarization projection
            (SEOBNRv5PHM, IMRPhenomXPHM). The two paths are mathematically
            equivalent: h_+(f; phi_c) is a trigonometric polynomial in phi_c of
            degree ell_max, so N equally-spaced samples determine it exactly.
            ell_max (and hence N) is taken from mode_list when given, otherwise
            from the approximant's default mode content (DEFAULT_ELL_MAX); if
            neither determines it, the individual-mode path is used instead, with
            a warning. Approximants without a DFT implementation always use the
            individual-mode path, regardless of this flag.
        kwargs
            Optional waveform parameters. As in Bilby, a keyword `Key` is inserted
            into the LAL dictionary with `SimInspiralWaveformParamsInsertKey`.
        """
        if not isinstance(approximant, str):
            raise ValueError("approximant should be a string, but got", approximant)
        else:
            self.approximant_str = approximant
            if approximant in LAL_APPROXIMANTS:
                self.approximant = LAL_APPROXIMANTS[approximant]
            elif self.requires_lal_approximant:
                raise ValueError(
                    f"LALSimulation implements no waveform called {approximant}. "
                    f"Models only gwsignal provides, such as SEOBNRv5PHM, are "
                    f"generated by NewInterfaceWaveformGenerator "
                    f"(new_interface=True)."
                )

        if not issubclass(type(domain), Domain):
            raise ValueError(
                "domain should be an instance of a subclass of Domain, but got",
                type(domain),
            )
        else:
            self.domain = domain

        self.f_ref = f_ref
        self.f_start = f_start

        self.transform = transform
        self._spin_conversion_phase = None
        self.spin_conversion_phase = spin_conversion_phase

        # Bilby's name for the mode list is also accepted.
        mode_array = kwargs.pop("mode_array", None)
        if mode_array is not None:
            mode_array = [tuple(int(i) for i in mode) for mode in mode_array]
            if mode_list is not None and set(map(tuple, mode_list)) != set(mode_array):
                raise ValueError(
                    f"mode_list {mode_list} and mode_array {mode_array} differ. "
                    f"Specify only one of them."
                )
            mode_list = mode_array
        self.mode_list = mode_list
        self.waveform_kwargs = {
            k: v for k, v in kwargs.items() if k not in NON_WAVEFORM_KWARGS
        }
        self._check_waveform_kwargs()
        self.use_dft_phase_decomposition = use_dft_phase_decomposition

    @property
    def domain(self):
        if self._use_base_domain:
            return self._domain.base_domain
        else:
            return self._domain

    @domain.setter
    def domain(self, value):
        self._domain = value
        if isinstance(
            self._domain, MultibandedFrequencyDomain
        ) and not LS.SimInspiralImplementedFDApproximants(self.approximant):
            # For non-frequency domain approximants, generate waveforms in the base
            # UniformFrequencyDomain, and later decimate.
            self._use_base_domain = True
            self._domain_transform = DecimateAll(self._domain)
        else:
            # For frequency-domain approximants, generate waveforms directly in either
            # UFD or MFD.
            self._use_base_domain = False
            self._domain_transform = None

    @property
    def full_domain(self):
        return self._domain

    @property
    def uses_dft_phase_decomposition(self) -> bool:
        """Whether generate_hplus_hcross_m obtains the m-components by DFT inversion
        of the polarizations on a phase grid. They then sum to exactly the output of
        generate_hplus_hcross; the individual-mode paths differ from it slightly."""
        return bool(
            self.use_dft_phase_decomposition
            # With spin_conversion_phase=None the m-decomposition is unavailable
            # altogether (generate_hplus_hcross_m raises), so neither the grid nor
            # the exact mode sum built on it can be used.
            and self.spin_conversion_phase is not None
            and LS.SimInspiralImplementedFDApproximants(self.approximant)
            and (self.mode_list is not None or self.approximant_str in DEFAULT_ELL_MAX)
        )

    def _check_phase_shifts_at_fixed_spins(self):
        """The m-decomposition describes phase shifts at fixed spins, which is only
        what the model does when `spin_conversion_phase` is fixed."""
        if self.spin_conversion_phase is None:
            raise ValueError(
                "generate_hplus_hcross_m() decomposes the waveform into components "
                "that transform as exp(-i m phase) at fixed spins, but with "
                "spin_conversion_phase = None a phase shift also rotates the in-plane "
                "spins, so shifting the components does not reproduce the model's "
                "phase dependence. Set a fixed spin_conversion_phase, or use the "
                "(2, 2) synthetic phase, which is exact in this convention for "
                "approximants with only a co-precessing (2, |m| = 2) pair."
            )

    @property
    def phase_is_global_factor(self) -> bool:
        """Whether a phase shift multiplies the waveform by `exp(2i phase)`, so that
        the (2, 2) synthetic phase is exact and its log likelihood can be cached.
        True for the approximants listed above: for the precessing ones only in
        Bilby's spin convention (`spin_conversion_phase = None`), where the phase
        also rotates the in-plane spins, and for the aligned-spin ones in any
        convention. `probe_phase_global_factor` checks the property directly."""
        if self.approximant_str in ALIGNED_22_APPROXIMANTS:
            return True
        return (
            self.approximant_str in PRECESSING_22_APPROXIMANTS
            and self.spin_conversion_phase is None
        )

    @property
    def spin_conversion_phase(self):
        return self._spin_conversion_phase

    @spin_conversion_phase.setter
    def spin_conversion_phase(self, value):
        if value is None:
            print(
                "Setting spin_conversion_phase = None. Using phase parameter for "
                "conversion to cartesian spins."
            )
        else:
            print(
                f"Setting spin_conversion_phase = {value}. Using this value for the "
                f"phase parameter for conversion to cartesian spins."
            )
        self._spin_conversion_phase = value

    def _get_ell_max(self):
        """
        Highest ell in the waveform, which sizes the DFT phase grid at
        N = 2 * ell_max + 1.

        Taken from mode_list when it is set, otherwise from the approximant's known
        default mode content. An approximant with no known default raises an error.
        """
        if self.mode_list is not None:
            return max(ell for ell, _ in self.mode_list)
        try:
            return DEFAULT_ELL_MAX[self.approximant_str]
        except KeyError:
            raise ValueError(
                f"No default ell_max known for {self.approximant_str}, needed to "
                f"size the DFT phase grid. Pass mode_list to the WaveformGenerator, "
                f"add the approximant to DEFAULT_ELL_MAX, or set "
                f"use_dft_phase_decomposition = False."
            ) from None

    def _pol_m_from_multi_phase(self, hpc_fd_list, phi_c_offsets, ell_max):
        """Invert the phase grid to m-components and project onto the domain."""
        pol_m = wfg_utils.recover_pol_m_from_multi_phase(
            hpc_fd_list, phi_c_offsets, ell_max
        )
        for h in pol_m.values():
            # The generator may return arrays reaching a power-of-2 Nyquist
            # frequency beyond f_max (e.g. pyseobnr on a domain where
            # f_max / delta_f is not a power of 2). Truncate to the domain, as
            # the individual-mode path does.
            if len(h["h_plus"]) > len(self.domain):
                warnings.warn(
                    f"Waveform longer than domain's `frequency_array` "
                    f"({len(h['h_plus'])} vs {len(self.domain)}). Truncating."
                )
                h["h_plus"] = h["h_plus"][: len(self.domain)]
                h["h_cross"] = h["h_cross"][: len(self.domain)]
        if self._domain_transform is not None:
            return self._domain_transform(pol_m)
        return pol_m

    def _multi_phase_fd_pols_by_repeated_calls(self, parameters, ell_max):
        """
        Evaluate the FD polarizations on the phase grid, one waveform call per point.

        Used for models whose polarization routine is cheaper than their
        individual-mode routine but for which we do not share dynamics across phases
        (e.g. IMRPhenomXPHM).

        post-processing is switched off: self.transform is not part of the
        m-decomposition, and the domain transform belongs on the recovered
        components -- applying it here would decimate again in
        _pol_m_from_multi_phase.

        Returns the polarizations and the grid of phase offsets they were evaluated
        at, relative to the reference phase.
        """
        phi_c_offsets = np.linspace(0, 2 * np.pi, 2 * ell_max + 1, endpoint=False)
        phase_ref = parameters["phase"]
        hpc_fd_list = [
            self.generate_hplus_hcross(
                {**parameters, "phase": phase_ref + phi_c},
                catch_waveform_errors=False,
                apply_postprocessing=False,
            )
            for phi_c in phi_c_offsets
        ]
        return hpc_fd_list, phi_c_offsets

    def generate_hplus_hcross(
        self,
        parameters: Dict[str, float],
        catch_waveform_errors=True,
        apply_postprocessing=True,
    ) -> Dict[str, np.ndarray]:
        """Generate GW polarizations (h_plus, h_cross).

        If the generation of the lalsimulation waveform fails with an
        "Input domain error", we return NaN polarizations.

        Use the domain, approximant, and mode_list specified in the constructor
        along with the waveform parameters to generate the waveform polarizations.


        Parameters
        ----------
        parameters: Dict[str, float]
            A dictionary of parameter names and scalar values.
            The parameter dictionary must include the following keys.
            For masses, spins, and distance there are multiple options.

            Mass: (mass_1, mass_2) or a pair of quantities from
                ((chirp_mass, total_mass), (mass_ratio, symmetric_mass_ratio))
            Spin:
                (a_1, a_2, tilt_1, tilt_2, phi_12, phi_jl) if precessing binary or
                (chi_1, chi_2) if the binary has aligned spins
            Reference frequency: f_ref at which spin vectors are defined
            Extrinsic:
                Distance: one of (luminosity_distance, redshift, comoving_distance)
                Inclination: theta_jn
                Reference phase: phase
            The following parameters are not required, and are ignored if present:
                Sky location: ra, dec,
                Polarization angle: psi,
                Geocentric time: geocent_time (the coalescence is returned at t = 0;
                    the time shift is applied in ProjectOntoDetectors)
            Units:
                Masses should be given in units of solar masses.
                Distance should be given in megaparsecs (Mpc).
                Frequencies should be given in Hz and time in seconds.
                Spins should be dimensionless.
                Angles should be in radians.

        catch_waveform_errors: bool
            Whether to catch lalsimulation errors
        apply_postprocessing: bool
            Whether to apply the domain transform (decimation onto a
            MultibandedFrequencyDomain) and self.transform to the polarizations.
            Set to False to get the raw polarizations on the generation domain.
            generate_hplus_hcross_m() uses this when it builds its phase grid, so
            that the domain transform is applied once to the recovered
            m-components rather than to each grid point, and so that self.transform
            -- which the m-decomposition does not apply -- stays out of the DFT.

        Returns
        -------
        wf_dict:
            A dictionary of generated waveform polarizations
        """
        if not isinstance(parameters, dict):
            raise ValueError("parameters should be a dictionary, but got", parameters)
        elif not isinstance(list(parameters.values())[0], float):
            raise ValueError("parameters dictionary must contain floats", parameters)

        # Include reference frequency with the parameters. Copy the dict first for safety.
        parameters = parameters.copy()
        parameters["f_ref"] = self.f_ref

        parameters_generator, target_function = self._convert_parameters(
            parameters,
            self.lal_params,
            return_target_function=True,
        )

        # Generate GW polarizations
        if isinstance(
            self.domain, (UniformFrequencyDomain, MultibandedFrequencyDomain)
        ):
            wf_generator = self.generate_FD_waveform
        elif isinstance(self.domain, TimeDomain):
            wf_generator = self.generate_TD_waveform
        else:
            raise ValueError(f"Unsupported domain type {type(self.domain)}.")

        try:
            if target_function is not None:
                wf_dict = wf_generator(parameters_generator, target_function)
            else:
                wf_dict = wf_generator(parameters_generator)
        except Exception as e:
            if not catch_waveform_errors:
                raise
            else:
                EDOM = e.args[0] == "Internal function call failed: Input domain error"
                if EDOM:
                    warnings.warn(
                        f"Evaluating the waveform failed with error: {e}\n"
                        f"The parameters were {parameters_generator}\n"
                    )
                    pol_nan = np.ones(len(self.domain), dtype=complex) * np.nan
                    wf_dict = {"h_plus": pol_nan, "h_cross": pol_nan}
                else:
                    raise

        if not apply_postprocessing:
            return wf_dict

        if self._domain_transform is not None:
            wf_dict = self._domain_transform(wf_dict)

        if self.transform is not None:
            # The transform takes a sample dict, so that parameter-dependent
            # compression transforms (e.g. HeterodynePhase) can be composed with
            # whitening and SVD.
            sample = {"waveform": wf_dict, "parameters": parameters}
            return self.transform(sample)["waveform"]
        else:
            return wf_dict

    def _convert_to_scalar(self, x: Union[np.ndarray, float]) -> Number:
        """
        Convert a single element array to a number.

        Parameters
        ----------
        x:
            Array or number

        Returns
        -------
        A number
        """
        if isinstance(x, np.ndarray):
            if x.shape == () or x.shape == (1,):
                return x.item()
            else:
                raise ValueError(
                    f"Expected an array of length one, but shape = {x.shape}"
                )
        else:
            return x

    def _convert_parameters(
        self,
        parameter_dict: Dict,
        lal_params=None,
        target_function=None,
        return_target_function=False,
    ) -> Tuple:
        """Convert to lal source frame parameters

        Parameters
        ----------
        parameter_dict : Dict
            A dictionary of parameter names and 1-dimensional prior distribution
            objects. If None, we use a default binary black hole prior.
        lal_params : (None, or Swig Object of type 'tagLALDict *')
            Extra parameters which can be passed to lalsimulation calls.
        target_function: str = None
            Name of the lalsimulation function for which to prepare the parameters.
            If None, use SimInspiralFD if self.domain is FD, and SimInspiralTD if
            self.domain is TD.
            Choices:
                - SimInspiralFD (Also works for SimInspiralChooseFDWaveform)
                - SimInspiralTD (Also works for SimInspiralChooseTDWaveform)
                - SimInspiralChooseFDModes
                - SimInspiralChooseTDModes
        return_target_function: bool = False
            if set, also returns lal target function.
        Returns
        -------
        lal_parameter_tuple:
            A tuple of parameters for the lalsimulation waveform generator.
        target_function:
            Target function for waveform generation, only returned if
            return_target_function = True.
        """
        # check that the target_function is valid
        if target_function is None:
            if isinstance(self.domain, UniformFrequencyDomain):
                target_function = "SimInspiralFD"
            elif isinstance(self.domain, MultibandedFrequencyDomain):
                target_function = "SimInspiralChooseFDWaveformSequence"
            elif isinstance(self.domain, TimeDomain):
                target_function = "SimInspiralTD"
            else:
                raise ValueError(f"Unsupported domain type {type(self.domain)}.")
        target_functions_dict = {
            "SimInspiralFD": LS.SimInspiralFD,
            "SimInspiralTD": LS.SimInspiralTD,
            "SimInspiralChooseTDModes": LS.SimInspiralChooseTDModes,
            "SimInspiralChooseFDModes": LS.SimInspiralChooseFDModes,
            "SimInspiralChooseFDWaveformSequence": LS.SimInspiralChooseFDWaveformSequence,
            "SimIMRPhenomXPCalculateModelParametersFromSourceFrame": LS.SimIMRPhenomXPCalculateModelParametersFromSourceFrame,
        }
        if target_function not in target_functions_dict:
            raise ValueError(
                f"Unsupported lalsimulation waveform function {target_function}."
            )

        # Transform mass, spin, and distance parameters
        p, _ = convert_to_lal_binary_black_hole_parameters(parameter_dict)

        # Convert to SI units
        p["mass_1"] *= lal.MSUN_SI
        p["mass_2"] *= lal.MSUN_SI
        p["luminosity_distance"] *= 1e6 * lal.PC_SI

        # Transform to lal source frame: iota and Cartesian spin components
        param_keys_in = (
            "theta_jn",
            "phi_jl",
            "tilt_1",
            "tilt_2",
            "phi_12",
            "a_1",
            "a_2",
            "mass_1",
            "mass_2",
            "f_ref",
            "phase",
        )
        param_values_in = [p[k] for k in param_keys_in]
        # if spin_conversion_phase is set, use this as fixed phiRef when computing the
        # cartesian spins instead of using the phase parameter
        if self.spin_conversion_phase is not None:
            param_values_in[-1] = self.spin_conversion_phase
        iota_and_cart_spins = bilby_to_lalsimulation_spins(*param_values_in)
        iota, s1x, s1y, s1z, s2x, s2y, s2z = [
            float(self._convert_to_scalar(x)) for x in iota_and_cart_spins
        ]

        # Construct argument list for FD and TD lal waveform generator wrappers
        spins_cartesian = s1x, s1y, s1z, s2x, s2y, s2z
        masses = (p["mass_1"], p["mass_2"])
        r = p["luminosity_distance"]
        phase = p["phase"]
        ecc_params = (0.0, 0.0, 0.0)  # longAscNodes, eccentricity, meanPerAno
        # for BNS/NSBH: insert tidal deformability
        if "lambda_1" in p or "lambda_2" in p:
            # Copy so tidal entries do not leak into self.lal_params across calls.
            lal_params = (
                lal.CreateDict()
                if lal_params is None
                else lal.DictDuplicate(lal_params)
            )
            lalsim_SimInspiralWaveformParamsInsertTidalLambda1(
                lal_params, p.get("lambda_1", 0)
            )
            lalsim_SimInspiralWaveformParamsInsertTidalLambda2(
                lal_params, p.get("lambda_2", 0)
            )

        # Get domain parameters
        f_ref = p["f_ref"]
        if isinstance(self.domain, UniformFrequencyDomain):
            delta_f = self.domain.delta_f
            f_max = self.domain.f_max
            if self.f_start is not None:
                f_min = self.f_start
            else:
                f_min = self.domain.f_min
            # parameters needed for TD waveforms
            delta_t = 0.5 / self.domain.f_max
        elif isinstance(self.domain, TimeDomain):
            raise NotImplementedError("Time domain not supported yet.")
            # FIXME: compute f_min from duration or specify it if SimInspiralTD
            #  is used for a native FD waveform
            f_min = 20.0
            delta_t = self.domain.delta_t
            # parameters needed for FD waveforms
            f_max = 1.0 / self.domain.delta_t
            delta_f = 1.0 / self.domain.duration

        if target_function == "SimInspiralFD":
            # LS.SimInspiralFD takes parameters:
            #   m1, m2, S1x, S1y, S1z, S2x, S2y, S2z,
            #   distance, inclination, phiRef,
            #   longAscNodes, eccentricity, meanPerAno,
            #   deltaF, f_min, f_max, f_ref,
            #   lal_params, approximant
            domain_pars = (delta_f, f_min, f_max, f_ref)
            domain_pars = tuple(float(p) for p in domain_pars)
            lal_parameter_tuple = (
                masses
                + spins_cartesian
                + (r, iota, phase)
                + ecc_params
                + domain_pars
                + (lal_params, self.approximant)
            )
            lal_parameter_tuple = (
                tuple(float(p) for p in lal_parameter_tuple[:18])
                + lal_parameter_tuple[18:]
            )

        elif target_function == "SimInspiralChooseFDWaveformSequence":
            # LS.SimInspiralChooseFDWaveformSequence takes parameters:
            #   phiRef, m1, m2, S1x, S1y, S1z, S2x, S2y, S2z
            #   f_ref, distance, iota,
            #   lal_params, approximant, frequency_array
            lal_parameter_tuple = (phase, *masses, *spins_cartesian, f_ref, r, iota)
            lal_parameter_tuple = tuple(float(p) for p in lal_parameter_tuple)
            # create lal object for frequency array
            frequencies = self.domain()[self.domain.min_idx :]
            f_pad = getattr(self.domain, "base_domain", self.domain).f_max
            if frequencies[-1] < f_pad:
                # Some models (e.g. IMRPhenomXP_NRTidalv3) place the waveform in
                # time based on the last frequency they are asked for, so a
                # request that stops before the merger returns a waveform
                # shifted by an amount that depends on where the request ends.
                # Asking for one extra frequency at the base domain's f_max
                # makes the result independent of the band structure and
                # consistent with SimInspiralFD; the extra sample is dropped in
                # generate_FD_waveform.
                frequencies = np.append(frequencies, f_pad)
            frequency_array = lal.CreateREAL8Vector(len(frequencies))
            frequency_array.data = frequencies
            lal_parameter_tuple = (
                *lal_parameter_tuple,
                lal_params,
                self.approximant,
                frequency_array,
            )

        elif target_function == "SimInspiralTD":
            # LS.SimInspiralTD takes parameters:
            #   m1, m2, S1x, S1y, S1z, S2x, S2y, S2z,
            #   distance, inclination, phiRef,
            #   longAscNodes, eccentricity, meanPerAno,
            #   delta_t, f_min, f_ref
            #   lal_params, approximant
            domain_pars = (delta_t, f_min, f_ref)
            domain_pars = tuple(float(p) for p in domain_pars)
            lal_parameter_tuple = (
                masses
                + spins_cartesian
                + (r, iota, phase)
                + ecc_params
                + domain_pars
                + (lal_params, self.approximant)
            )
        elif target_function == "SimInspiralChooseFDModes":
            domain_pars = (delta_f, f_min, f_max, f_ref)
            domain_pars = tuple(float(p) for p in domain_pars)
            lal_parameter_tuple = (
                masses
                + spins_cartesian
                + domain_pars
                + (phase, r, iota)
                + (lal_params, self.approximant)
            )

        elif target_function == "SimIMRPhenomXPCalculateModelParametersFromSourceFrame":
            lal_parameter_tuple = (
                masses + (f_ref,) + (phase, iota) + spins_cartesian + (lal_params,)
            )

        elif target_function == "SimInspiralChooseTDModes":
            # LS.SimInspiralChooseTDModes takes parameters:
            #   phiRef=0 (for lal legacy reasons), delta_t,
            #   m1, m2, S1x, S1y, S1z, S2x, S2y, S2z,
            #   f_min, f_ref
            #   distance,
            #   lal_params, l_max, approximant
            domain_pars = (delta_t, f_min, f_ref)
            domain_pars = tuple(float(p) for p in domain_pars)
            if "l_max" not in parameter_dict:
                l_max = 5  # hard code l_max for now
            lal_parameter_tuple = (
                (
                    0.0,
                    domain_pars[0],
                )  # domain_pars[0] = delta_t
                + masses
                + spins_cartesian
                + domain_pars[1:]  # domain_pars[1:] = f_min, f_ref
                + (r,)
                + (lal_params, l_max, self.approximant)
            )
            # also pass iota, since this is needed for recombination of the modes
            lal_parameter_tuple = (lal_parameter_tuple, iota)

        if return_target_function:
            return lal_parameter_tuple, target_functions_dict[target_function]
        else:
            return lal_parameter_tuple

    def _check_waveform_kwargs(self):
        """Raise an error for waveform kwargs that LAL does not accept."""
        unused = unused_lal_params(self.waveform_kwargs)
        if unused:
            raise ValueError(
                f"Unknown waveform kwargs for {self.approximant_str}: {unused}. "
                f"A waveform kwarg `Key` requires the LALSimulation function "
                f"SimInspiralWaveformParamsInsertKey."
            )
        # Catch values of the wrong type here, not at the first waveform.
        try:
            get_lal_params(self.mode_list, **self.waveform_kwargs)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"Invalid waveform kwargs {self.waveform_kwargs} or mode list "
                f"{self.mode_list} for {self.approximant_str}: {e}"
            ) from e

    @property
    def lal_params(self) -> lal.Dict:
        """LAL dictionary with the mode array and the waveform kwargs. Built on each
        access, since LAL dictionaries cannot be pickled."""
        if self.mode_list is None and not self.waveform_kwargs:
            return None
        return get_lal_params(self.mode_list, **self.waveform_kwargs)

    @property
    def _lal_params_for_modes(self) -> lal.Dict:
        """LAL dictionary for the individual-mode functions: no mode array."""
        if not self.waveform_kwargs:
            return None
        return get_lal_params(**self.waveform_kwargs)

    def setup_mode_array(self, mode_list: List[Tuple]) -> lal.Dict:
        """Return a LAL dictionary with the mode array for mode_list."""
        return get_lal_params(mode_list)

    def _call_lal(self, function, *args):
        """
        Call a LAL waveform function. For approximants in
        SINGLE_OPENMP_THREAD_APPROXIMANTS, restrict OpenMP to a single thread for the
        duration of the call.
        """
        if self.approximant_str in SINGLE_OPENMP_THREAD_APPROXIMANTS:
            with THREADPOOL_CONTROLLER.limit(limits=1, user_api="openmp"):
                return function(*args)
        return function(*args)

    def generate_FD_waveform(
        self,
        parameters_lal: Tuple,
        target_function: Callable,
    ) -> Dict[str, np.ndarray]:
        """
        Generate Fourier domain GW polarizations (h_plus, h_cross).

        Parameters
        ----------
        parameters_lal:
            A tuple of parameters for the lalsimulation waveform generator
        target_function:
            Lalsimulation function for waveform generation.

        Returns
        -------
        pol_dict:
            A dictionary of generated waveform polarizations
        """
        # Note: SEOBNRv4PHM does not support the specification of spins at a
        # reference frequency different from the starting frequency. In addition,
        # waveform generation will fail if the orbital distance is smaller than ~ 10M.
        # To avoid this, we can start at a sufficiently low and consistent starting frequency
        # for the entire dataset. If the number of generation failures is a very small
        # fraction over the prior distribution then the dataset should be good to use.
        #
        # Note: XLALSimInspiralFD() internally calls XLALSimInspiralTD() to generate
        # a conditioned time-domain waveform. In the past, this function lowered
        # the starting frequency, but this is thankfully no longer the case
        # for models such as SEOBNRv4PHM where the reference frequency is equal
        # to the starting frequency. So, the TD waveform will be generated by
        # calling XLALSimInspiralChooseTDWaveform().
        # See https://git.ligo.org/waveforms/reviews/lalsuite/-/commit/195f9127682de19f5fce19cc5828116dd2d23461
        #
        # LS.SimInspiralFD takes parameters:
        #   m1, m2, S1x, S1y, S1z, S2x, S2y, S2z,
        #   distance, inclination, phiRef,
        #   longAscNodes, eccentricity, meanPerAno,
        #   deltaF, f_min, f_max, f_ref,
        #   lal_params, approximant

        # call the lalsimulation waveform generation function. For uniform frequency
        #   UniformFrequencyDomain:                LS.SimInspiralFD
        #   MultibandedFrequencyDomain:     SimInspiralChooseFDWaveformSequence
        hp, hc = self._call_lal(target_function, *parameters_lal)

        # The check below filters for unphysical waveforms:
        # For IMRPhenomXPHM, the LS.SimInspiralFD result is numerically instable
        # for rare parameter configurations (~1 in 1M), leading to bins with very large
        # numbers if multibanding is used. If that happens, turn off multibanding to
        # fix this.
        if max(np.max(np.abs(hp.data.data)), np.max(np.abs(hc.data.data))) > 1e-20:
            print(
                f"Generation with parameters {parameters_lal} likely numerically "
                f"unstable due to multibanding, turn off multibanding."
            )
            if target_function == LS.SimInspiralFD:
                lal_dict_idx = 18
            elif target_function == LS.SimInspiralChooseFDWaveformSequence:
                lal_dict_idx = 12
            else:
                raise NotImplementedError(
                    f"Unsupported lal target function " f"{target_function}."
                )
            lal_dict = parameters_lal[lal_dict_idx]
            if lal_dict is None:
                lal_dict = lal.CreateDict()
            LS.SimInspiralWaveformParamsInsertPhenomXHMThresholdMband(lal_dict, 0)
            LS.SimInspiralWaveformParamsInsertPhenomXPHMThresholdMband(lal_dict, 0)
            hp, hc = self._call_lal(
                target_function,
                *parameters_lal[:lal_dict_idx],
                lal_dict,
                *parameters_lal[lal_dict_idx + 1 :],
            )
            if max(np.max(np.abs(hp.data.data)), np.max(np.abs(hc.data.data))) > 1e-20:
                print(
                    f"Warning: turning off multibanding for parameters {parameters_lal}"
                    f" likely numerically might not have fixed it, check manually."
                )

        # Postprocessing, specific for target_function.
        # For LS.SimInspiralFD, this includes sanity checks and possibly truncation.
        if target_function == LS.SimInspiralFD:
            # Ensure that the waveform agrees with the frequency grid defined in the domain.
            if not isclose(self.domain.delta_f, hp.deltaF, rel_tol=1e-6):
                raise ValueError(
                    f"Waveform delta_f is inconsistent with domain: {hp.deltaF} vs {self.domain.delta_f}!"
                    f"To avoid this, ensure that f_max = {self.domain.f_max} is a power of two"
                    "when you are using a native time-domain waveform model."
                )

            frequency_array = self.domain()
            h_plus = np.zeros_like(frequency_array, dtype=complex)
            h_cross = np.zeros_like(frequency_array, dtype=complex)
            # Ensure that length of wf agrees with length of domain. Enforce by truncating frequencies beyond f_max
            if len(hp.data.data) > len(frequency_array):
                warnings.warn(
                    "LALsimulation waveform longer than domain's `frequency_array`"
                    f"({len(hp.data.data)} vs {len(frequency_array)}). Truncating lalsim array."
                )
                h_plus = hp.data.data[: len(h_plus)]
                h_cross = hc.data.data[: len(h_cross)]
            else:
                h_plus[: len(hp.data.data)] = hp.data.data
                h_cross[: len(hc.data.data)] = hc.data.data

            # Undo the time shift done in SimInspiralFD to the waveform. The domain's
            # frequencies are float32, so compute the phase in float64: in single
            # precision it is off by several ns in time.
            dt = 1 / hp.deltaF + (hp.epoch.gpsSeconds + hp.epoch.gpsNanoSeconds * 1e-9)
            time_shift = np.exp(-1j * 2 * np.pi * dt * frequency_array.astype(float))
            h_plus *= time_shift
            h_cross *= time_shift
            return {"h_plus": h_plus, "h_cross": h_cross}

        elif target_function == LS.SimInspiralChooseFDWaveformSequence:
            frequency_array = self.domain()[self.domain.min_idx :]
            h_plus = np.zeros_like(frequency_array, dtype=complex)
            h_cross = np.zeros_like(frequency_array, dtype=complex)
            # The request may have been padded to f_max (see _convert_parameters).
            h_plus[:] = hp.data.data[: len(frequency_array)]
            h_cross[:] = hc.data.data[: len(frequency_array)]
            return {"h_plus": h_plus, "h_cross": h_cross}

        else:
            raise NotImplementedError(
                f"Unsupported lal target function " f"{target_function}."
            )

    def generate_hplus_hcross_m(
        self, parameters: Dict[str, float]
    ) -> Dict[tuple, Dict[str, np.ndarray]]:
        """
        Generate GW polarizations (h_plus, h_cross), separated into contributions from
        the different modes. This method is identical to self.generate_hplus_hcross,
        except that it generates the individual contributions of the modes to the
        polarizations and sorts these according to their transformation behavior (see
        below), instead of returning the overall sum.

        This is useful in order to treat the phase as an extrinsic parameter. Instead of
        {"h_plus": hp, "h_cross": hc}, this method returns a dict in the form of
        {m: {"h_plus": hp_m, "h_cross": hc_m} for m in [-l_max,...,0,...,l_max]}. Each
        key m contains the contribution to the polarization that transforms according
        to exp(-1j * m * phase) under phase transformations (due to the spherical
        harmonics).

        Note:
            - pol_m[m] contains contributions of the m modes *and* and the -m modes.
              This is because the frequency domain (FD) modes have a positive frequency
              part which transforms as exp(-1j * m * phase), while the negative
              frequency part transforms as exp(+1j * m * phase). Typically, one of these
              dominates [e.g., the (2,2) mode is dominated by the negative frequency
              part and the (-2,2) mode is dominated by the positive frequency part]
              such that the sum of (l,|m|) and (l,-|m|) modes transforms approximately as
              exp(1j * |m| * phase), which is e.g. used for phase marginalization in
              bilby/lalinference. However, this is not exact. In this method we account
              for this effect, such that each contribution pol_m[m] transforms
              *exactly* as exp(-1j * m * phase).
            - Phase shifts contribute in two ways: Firstly via the spherical harmonics,
              which we account for with the exp(-1j * m * phase) transformation.
              Secondly, the phase determines how the PE spins transform to cartesian
              spins, by rotating (sx,sy) by phase. This is *not* accounted for in this
              function. Instead, the phase for computing the cartesian spins is fixed
              to self.spin_conversion_phase (if not None). This effectively changes the
              PE parameters {phi_jl, phi_12} to parameters {phi_jl_prime, phi_12_prime}.
              For parameter estimation, a postprocessing operation can be applied to
              account for this, {phi_jl_prime, phi_12_prime} -> {phi_jl, phi_12}.
              See also documentation of __init__ method for more information on
              self.spin_conversion_phase.

        Differences to self.generate_hplus_hcross:
        - We don't catch errors yet TODO
        - We don't apply transforms yet TODO

        Parameters
        ----------
        parameters: dict
            Dictionary of parameters for the waveform.
            For details see see self.generate_hplus_hcross.

        Returns
        -------
        pol_m: dict
            Dictionary with contributions to h_plus and h_cross, sorted by their
            transformation behaviour under phase shifts:
            {m: {"h_plus": hp_m, "h_cross": hc_m} for m in [-l_max,...,0,...,l_max]}
            Each contribution h_m transforms as exp(-1j * m * phase) under phase shifts
            (for fixed self.spin_conversion_phase, see above).
        """
        if not isinstance(parameters, dict):
            raise ValueError("parameters should be a dictionary, but got", parameters)
        elif not isinstance(list(parameters.values())[0], float):
            raise ValueError("parameters dictionary must contain floats", parameters)

        self._check_phase_shifts_at_fixed_spins()
        if (
            self.use_dft_phase_decomposition
            and self.mode_list is None
            and self.approximant_str not in DEFAULT_ELL_MAX
        ):
            # The DFT path needs ell_max to size its phase grid; without it, fall
            # back to the individual-mode path rather than fail.
            warnings.warn(
                f"use_dft_phase_decomposition is set, but ell_max cannot be "
                f"determined for {self.approximant_str} (no mode_list, no "
                f"DEFAULT_ELL_MAX entry). Falling back to the individual-mode "
                f"path."
            )

        if isinstance(self.domain, UniformFrequencyDomain):
            # Generate FD modes in for frequencies [-f_max, ..., 0, ..., f_max].
            if self.uses_dft_phase_decomposition:
                # DFT approach: evaluate the summed FD polarizations on a grid
                # of N phase offsets starting at the reference phase, then recover
                # the m-components by inverting the grid with a DFT.
                ell_max = self._get_ell_max()
                hpc_fd_list, phi_c_offsets = (
                    self._multi_phase_fd_pols_by_repeated_calls(parameters, ell_max)
                )
                return self._pol_m_from_multi_phase(hpc_fd_list, phi_c_offsets, ell_max)

            elif LS.SimInspiralImplementedFDApproximants(self.approximant):
                # Step 1: generate waveform modes in L0 frame in native domain of
                # approximant (here: FD)
                hlm_fd, iota = self.generate_FD_modes_LO(parameters)

                # Step 2: Transform modes to target domain.
                # Not required here, as approximant domain and target domain are both FD.

            else:
                assert LS.SimInspiralImplementedTDApproximants(self.approximant)
                # Step 1: generate waveform modes in L0 frame in native domain of
                # approximant (here: TD)
                hlm_td, iota = self.generate_TD_modes_L0(parameters)

                # Step 2: Transform modes to target domain.
                # This requires tapering of TD modes, and FFT to transform to FD.
                wfg_utils.taper_td_modes_in_place(hlm_td)
                hlm_fd = wfg_utils.td_modes_to_fd_modes(hlm_td, self.domain)

            # Step 3: Separate negative and positive frequency parts of the modes,
            # and add contributions according to their transformation behavior under
            # phase shifts.
            pol_m = wfg_utils.get_polarizations_from_fd_modes_m(
                hlm_fd, iota, parameters["phase"]
            )
            for h in pol_m.values():
                # Ensure that length of wf agrees with length of domain. Enforce by
                # truncating frequencies beyond f_max
                if len(h["h_plus"]) > len(self.domain):
                    warnings.warn(
                        "LALsimulation waveform longer than domain's `frequency_array`"
                        f"({len(h['h_plus'])} vs {len(self.domain)}). Truncating "
                        f"lalsim array."
                    )
                    h["h_plus"] = h["h_plus"][: len(self.domain)]
                    h["h_cross"] = h["h_cross"][: len(self.domain)]

        elif isinstance(self.domain, MultibandedFrequencyDomain):
            if self.uses_dft_phase_decomposition:
                # DFT approach, as in the UniformFrequencyDomain branch above. The
                # polarizations are evaluated at the MFD frequencies, as in
                # generate_hplus_hcross, so the m-components sum to exactly that
                # waveform. Generating on the base domain and decimating instead would
                # differ from it by the decimation error.
                ell_max = self._get_ell_max()
                hpc_fd_list, phi_c_offsets = (
                    self._multi_phase_fd_pols_by_repeated_calls(parameters, ell_max)
                )
                return self._pol_m_from_multi_phase(hpc_fd_list, phi_c_offsets, ell_max)

            elif LS.SimInspiralImplementedFDApproximants(self.approximant):
                # SimInspiralChooseFDModes does not work with multi-banding. Hence,
                # temporarily switch from MFD to FD, generate the modes, decimate to MFD,
                # and reset the domain to MFD.

                self._use_base_domain = True
                self._domain_transform = DecimateAll(self._domain)
                hlm_fd, iota = self.generate_FD_modes_LO(parameters)
                pol_m = wfg_utils.get_polarizations_from_fd_modes_m(
                    hlm_fd, iota, parameters["phase"]
                )
                for h in pol_m.values():
                    # Ensure that length of wf agrees with length of domain. Enforce by
                    # truncating frequencies beyond f_max
                    if len(h["h_plus"]) > len(self.domain):
                        warnings.warn(
                            "LALsimulation waveform longer than domain's `frequency_array`"
                            f"({len(h['h_plus'])} vs {len(self.domain)}). Truncating "
                            f"lalsim array."
                        )
                        h["h_plus"] = h["h_plus"][: len(self.domain)]
                        h["h_cross"] = h["h_cross"][: len(self.domain)]
                pol_m = self._domain_transform(pol_m)
                self.domain = self.full_domain

            else:
                raise NotImplementedError()

        else:
            raise NotImplementedError(
                f"Target domain of type {type(self.domain)} not yet implemented."
            )

        if self._domain_transform is not None:
            return self._domain_transform(pol_m)
        else:
            return pol_m

    def generate_FD_modes_LO(self, parameters):
        """
        Generate FD modes in the L0 frame.

        Parameters
        ----------
        parameters: dict
            Dictionary of parameters for the waveform.
            For details see see self.generate_hplus_hcross.

        Returns
        -------
        hlm_fd: dict
            Dictionary with (l,m) as keys and the corresponding FD modes in lal format as
            values.
        iota: float
        """
        # TD approximants that are implemented in J frame. Currently tested for:
        #   101: IMRPhenomXPHM
        # IMRPhenomXPNR (118) is deliberately left out: built from its modes this
        # way, the sum of its m-components differs from its polarizations by a
        # mismatch of ~1e-3, so it uses the DFT phase decomposition only.
        if self.approximant in [101]:
            parameters_lal_fd_modes = self._convert_parameters(
                {**parameters, "f_ref": self.f_ref},
                self._lal_params_for_modes,
                target_function="SimInspiralChooseFDModes",
            )
            iota = parameters_lal_fd_modes[14]
            hlm_fd = LS.SimInspiralChooseFDModes(*parameters_lal_fd_modes)
            # unpack linked list, convert lal objects to arrays
            hlm_fd = wfg_utils.linked_list_modes_to_dict_modes(hlm_fd)
            hlm_fd = {k: v.data.data for k, v in hlm_fd.items()}
            # For the waveform models considered here (e.g., IMRPhenomXPHM), the modes
            # are returned in the J frame (where the observer is at inclination=theta_JN,
            # azimuth=0). In this frame, the dependence on the reference phase enters
            # via the modes themselves. We need to convert to the L0 frame so that the
            # dependence on phase enters via the spherical harmonics.
            hlm_fd = frame_utils.convert_J_to_L0_frame(
                hlm_fd,
                parameters,
                self,
                spin_conversion_phase=self.spin_conversion_phase,
            )
            return hlm_fd, iota
        else:
            raise NotImplementedError(
                f"Approximant {self.approximant_str} not "
                f"implemented. When adding this approximant to this method, make sure "
                f"the the output dict hlm_td contains the TD modes in the *L0 frame*. "
                f"In particular, adding an approximant that is implemented in the same "
                f"domain and frame as one of the approximants should just be a matter of "
                f"adding the approximant number (here: {self.approximant}) to the "
                f"corresponding if statement. However, when doing this please make sure "
                f"to test that this works as intended! Ideally, add some unit tests. "
                f"Note: if LALSimulation does not implement SimInspiralChooseFDModes "
                f"for this approximant (e.g. matter models such as the NRTidal "
                f"family), this route cannot work at all; use the DFT phase "
                f"decomposition instead (use_dft_phase_decomposition=True, with a "
                f"mode_list or DEFAULT_ELL_MAX entry to size its grid), or the "
                f"(2, 2) synthetic phase, which is exact for approximants with only "
                f"a co-precessing (2, |m|=2) pair in Bilby's spin convention "
                f"(spin_conversion_phase=None)."
            )

    def generate_TD_modes_L0(self, parameters):
        """
        Generate TD modes in the L0 frame.

        Parameters
        ----------
        parameters: dict
            Dictionary of parameters for the waveform.
            For details see see self.generate_hplus_hcross.

        Returns
        -------
        hlm_td: dict
            Dictionary with (l,m) as keys and the corresponding TD modes in lal format as
            values.
        iota: float
        """
        # TD approximants that are implemented in L0 frame. Currently tested for:
        #   52: SEOBNRv4PHM
        #   93: NRSur7dq4
        if self.approximant in [52, 93]:
            parameters_lal_td_modes, iota = self._convert_parameters(
                {**parameters, "f_ref": self.f_ref},
                self._lal_params_for_modes,
                target_function="SimInspiralChooseTDModes",
            )
            hlm_td = LS.SimInspiralChooseTDModes(*parameters_lal_td_modes)
            return wfg_utils.linked_list_modes_to_dict_modes(hlm_td), iota
        else:
            raise NotImplementedError(
                f"Approximant {self.approximant_str} not "
                f"implemented. When adding this approximant to this method, make sure "
                f"the the output dict hlm_td contains the TD modes in the *L0 frame*. "
                f"In particular, adding an approximant that is implemented in the same "
                f"domain and frame as one of the approximants should just be a matter of "
                f"adding the approximant number (here: {self.approximant}) to the "
                f"corresponding if statement. However, when doing this please make sure "
                f"to test that this works as intended! Ideally, add some unit tests."
            )

    def generate_TD_waveform(self, parameters_lal: Tuple) -> Dict[str, np.ndarray]:
        """
        Generate time domain GW polarizations (h_plus, h_cross)

        Parameters
        ----------
        parameters_lal:
            A tuple of parameters for the lalsimulation waveform generator

        Returns
        -------
        pol_dict:
            A dictionary of generated waveform polarizations
        """
        # Note: XLALSimInspiralTD() now calls XLALSimInspiralChooseTDWaveform()
        # for models such as SEOBNRv4PHM where the reference frequency is equal
        # to the starting frequency and thus leaves our choice of starting
        # frequency untouched.
        #
        # LS.SimInspiralTD takes parameters:
        #   m1, m2, S1x, S1y, S1z, S2x, S2y, S2z,
        #   distance, inclination, phiRef,
        #   longAscNodes, eccentricity, meanPerAno,
        #   deltaT, f_min, f_ref
        #   lal_params, approximant

        hp, hc = LS.SimInspiralTD(*parameters_lal)
        h_plus = hp.data.data
        h_cross = hc.data.data
        pol_dict = {"h_plus": h_plus, "h_cross": h_cross}
        return pol_dict


def _strip_gwsignal_units(parameters_gwsignal):
    """Strip astropy units from a gwsignal parameter dict, returning plain floats."""
    return {
        k: v.value if hasattr(v, "value") else v for k, v in parameters_gwsignal.items()
    }


class NewInterfaceWaveformGenerator(WaveformGenerator):
    """Generate polarizations using GWSignal routines in the specified domain for a
    single GW coalescence given a set of waveform parameters.

    Waveform kwargs are passed on to the gwsignal generator. This is supported for
    the models that gwsignal implements itself, such as the SEOBNRv5 family.
    """

    requires_lal_approximant = False

    def _check_waveform_kwargs(self):
        # gwsignal has no list of accepted parameters; it checks them itself.
        pass

    @property
    def lal_params(self):
        # Not used: the waveform kwargs go to gwsignal, see extra_wf_kwargs.
        return None

    @property
    def extra_wf_kwargs(self) -> Dict:
        """Waveform kwargs for the gwsignal generator. lmax_nyquist defaults to 2."""
        return {"lmax_nyquist": 2, **self.waveform_kwargs}

    def __init__(self, **kwargs):
        WaveformGenerator.__init__(self, **kwargs)

        # we want to import the new interface, but we don't want to import it
        # for all users because just importing the module causes unintended side effects
        # for example, you cannot pass the debugger through the import statement.
        # Thus we only import it when the class is instantiated.
        # However, we don't want to reimport the module every time we need to
        # use the function as this is costly. Therefore, we import it once
        # when the class is instantiated and store it in the global namespace
        from lalsimulation.gwsignal.core import waveform
        from lalsimulation.gwsignal.models import gwsignal_get_waveform_generator

        globals()["gws_wfm"] = waveform
        globals()[
            "new_interface_get_waveform_generator"
        ] = gwsignal_get_waveform_generator

    @property
    def domain(self):
        if self._use_base_domain:
            return self._domain.base_domain
        else:
            return self._domain

    @domain.setter
    def domain(self, value):
        self._domain = value
        if isinstance(self._domain, MultibandedFrequencyDomain):
            # If using the MultibandedFrequencyDomain and an approximant implemented
            # in gwsignal, assume it's a time-domain approximant and decimate after
            # generating the waveform.
            self._use_base_domain = True
            self._domain_transform = DecimateAll(self._domain)
        else:
            self._use_base_domain = False
            self._domain_transform = None

    @property
    def uses_dft_phase_decomposition(self) -> bool:
        """See WaveformGenerator.uses_dft_phase_decomposition."""
        return (
            self.use_dft_phase_decomposition
            and self.spin_conversion_phase is not None
            and self.approximant_str == "SEOBNRv5PHM"
        )

    def _convert_parameters(
        self,
        parameter_dict: Dict,
        lal_params=None,
        target_function=None,
        return_target_function=False,
    ):
        # Transform mass, spin, and distance parameters
        p, _ = convert_to_lal_binary_black_hole_parameters(parameter_dict)

        # Transform to lal source frame: iota and Cartesian spin components
        param_keys_in = (
            "theta_jn",
            "phi_jl",
            "tilt_1",
            "tilt_2",
            "phi_12",
            "a_1",
            "a_2",
            "mass_1",
            "mass_2",
            "f_ref",
            "phase",
        )
        param_values_in = [p[k] for k in param_keys_in]

        # Masses for spin conversion must be in SI units. However, for waveform generation, they must remain in solar
        # masses due to sensitive dependence of SEOBNRv5 waveforms to small changes in the mass. Hence, we only convert
        # units here.
        param_values_in[7] *= lal.MSUN_SI
        param_values_in[8] *= lal.MSUN_SI

        # if spin_conversion_phase is set, use this as fixed phiRef when computing the
        # cartesian spins instead of using the phase parameter
        if self.spin_conversion_phase is not None:
            param_values_in[-1] = self.spin_conversion_phase
        iota_and_cart_spins = bilby_to_lalsimulation_spins(*param_values_in)
        iota, s1x, s1y, s1z, s2x, s2y, s2z = [
            float(self._convert_to_scalar(x)) for x in iota_and_cart_spins
        ]

        f_ref = p["f_ref"]
        delta_f = self.domain.delta_f
        f_max = self.domain.f_max
        if self.f_start is not None:
            f_min = self.f_start
        else:
            f_min = self.domain.f_min
        # parameters needed for TD waveforms
        delta_t = 0.5 / self.domain.f_max

        params_gwsignal = {
            "mass1": p["mass_1"] * u.solMass,
            "mass2": p["mass_2"] * u.solMass,
            "spin1x": s1x * u.dimensionless_unscaled,
            "spin1y": s1y * u.dimensionless_unscaled,
            "spin1z": s1z * u.dimensionless_unscaled,
            "spin2x": s2x * u.dimensionless_unscaled,
            "spin2y": s2y * u.dimensionless_unscaled,
            "spin2z": s2z * u.dimensionless_unscaled,
            "deltaT": delta_t * u.s,
            "f22_start": f_min * u.Hz,
            "f22_ref": f_ref * u.Hz,
            "f_max": f_max * u.Hz,
            "deltaF": delta_f * u.Hz,
            "phi_ref": p["phase"] * u.rad,
            "distance": p["luminosity_distance"] * u.Mpc,
            "inclination": iota * u.rad,
            "ModeArray": self.mode_list,
            "condition": 1,
        }

        # SEOBNRv5 specific parameters
        params_gwsignal.update(self.extra_wf_kwargs)

        if return_target_function:
            # This is a hack to make compatible with LAL version. Target functions for
            # new waveform generator are defined in generate_FD_waveform, etc.
            # TODO: Revamp this whole module.
            return params_gwsignal, None
        else:
            return params_gwsignal

    def generate_FD_waveform(self, parameters_gwsignal: Dict) -> Dict[str, np.ndarray]:
        """
        Generate Fourier domain GW polarizations (h_plus, h_cross).

        Parameters
        ----------
        parameters_lal:
            A tuple of parameters for the lalsimulation waveform generator

        Returns
        -------
        pol_dict:
            A dictionary of generated waveform polarizations
        """
        # Note: SEOBNRv4PHM does not support the specification of spins at a
        # reference frequency different from the starting frequency. In addition,
        # waveform generation will fail if the orbital distance is smaller than ~ 10M.
        # To avoid this, we can start at a sufficiently low and consistent starting frequency
        # for the entire dataset. If the number of generation failures is a very small
        # fraction over the prior distribution then the dataset should be good to use.
        #
        # Note: XLALSimInspiralFD() internally calls XLALSimInspiralTD() to generate
        # a conditioned time-domain waveform. In the past, this function lowered
        # the starting frequency, but this is thankfully no longer the case
        # for models such as SEOBNRv4PHM where the reference frequency is equal
        # to the starting frequency. So, the TD waveform will be generated by
        # calling XLALSimInspiralChooseTDWaveform().
        # See https://git.ligo.org/waveforms/reviews/lalsuite/-/commit/195f9127682de19f5fce19cc5828116dd2d23461
        #
        # LS.SimInspiralFD takes parameters:
        #   m1, m2, S1x, S1y, S1z, S2x, S2y, S2z,
        #   distance, inclination, phiRef,
        #   longAscNodes, eccentricity, meanPerAno,
        #   deltaF, f_min, f_max, f_ref,
        #   lal_params, approximant

        # Sanity check types of arguments
        # check_floats = all(map(lambda x: isinstance(x, float), parameters_lal[:18]))
        # check_int = isinstance(parameters_lal[19], int)
        # parameters_lal[18]  # lal_params could be None or a LALDict
        # if not (check_floats and check_int):
        #    raise ValueError(
        #        "SimInspiralFD received invalid argument(s)", parameters_lal
        #    )

        # Depending on whether the domain is uniform or non-uniform call the appropriate wf generator
        generator = new_interface_get_waveform_generator(self.approximant_str)
        hpc = self._call_lal(gws_wfm.GenerateFDWaveform, parameters_gwsignal, generator)
        hp = hpc.hp
        hc = hpc.hc

        # Ensure that the waveform agrees with the frequency grid defined in the domain.
        if not isclose(self.domain.delta_f, hp.df.value, rel_tol=1e-6):
            raise ValueError(
                f"Waveform delta_f is inconsistent with domain: {hp.df.value} vs {self.domain.delta_f}!"
                f"To avoid this, ensure that f_max = {self.domain.f_max} is a power of two"
                "when you are using a native time-domain waveform model."
            )

        frequency_array = self.domain()
        h_plus = np.zeros_like(frequency_array, dtype=complex)
        h_cross = np.zeros_like(frequency_array, dtype=complex)
        # Ensure that length of wf agrees with length of domain. Enforce by truncating frequencies beyond f_max
        if len(hp) > len(frequency_array):
            warnings.warn(
                "GWSignal waveform longer than domain's `frequency_array`"
                f"({len(hp)} vs {len(frequency_array)}). Truncating gwsignal array."
            )
            h_plus = hp[: len(h_plus)].value
            h_cross = hc[: len(h_cross)].value
        else:
            h_plus = hp.value
            h_cross = hc.value

        # Undo the time shift done in SimInspiralFD to the waveform, in float64 (see
        # WaveformGenerator.generate_FD_waveform).
        dt = 1 / hp.df.value + hp.epoch.value
        time_shift = np.exp(-1j * 2 * np.pi * dt * frequency_array.astype(float))
        h_plus *= time_shift
        h_cross *= time_shift
        pol_dict = {"h_plus": h_plus, "h_cross": h_cross}
        return pol_dict

    def generate_hplus_hcross_m(
        self, parameters: Dict[str, float]
    ) -> Dict[tuple, Dict[str, np.ndarray]]:
        """
        Generate GW polarizations (h_plus, h_cross), separated into contributions from
        the different modes. This method is identical to self.generate_hplus_hcross,
        except that it generates the individual contributions of the modes to the
        polarizations and sorts these according to their transformation behavior (see
        below), instead of returning the overall sum.

        This is useful in order to treat the phase as an extrinsic parameter. Instead of
        {"h_plus": hp, "h_cross": hc}, this method returns a dict in the form of
        {m: {"h_plus": hp_m, "h_cross": hc_m} for m in [-l_max,...,0,...,l_max]}. Each
        key m contains the contribution to the polarization that transforms according
        to exp(-1j * m * phase) under phase transformations (due to the spherical
        harmonics).

        Note:
            - pol_m[m] contains contributions of the m modes *and* and the -m modes.
              This is because the frequency domain (FD) modes have a positive frequency
              part which transforms as exp(-1j * m * phase), while the negative
              frequency part transforms as exp(+1j * m * phase). Typically, one of these
              dominates [e.g., the (2,2) mode is dominated by the negative frequency
              part and the (-2,2) mode is dominated by the positive frequency part]
              such that the sum of (l,|m|) and (l,-|m|) modes transforms approximately as
              exp(1j * |m| * phase), which is e.g. used for phase marginalization in
              bilby/lalinference. However, this is not exact. In this method we account
              for this effect, such that each contribution pol_m[m] transforms
              *exactly* as exp(-1j * m * phase).
            - Phase shifts contribute in two ways: Firstly via the spherical harmonics,
              which we account for with the exp(-1j * m * phase) transformation.
              Secondly, the phase determines how the PE spins transform to cartesian
              spins, by rotating (sx,sy) by phase. This is *not* accounted for in this
              function. Instead, the phase for computing the cartesian spins is fixed
              to self.spin_conversion_phase (if not None). This effectively changes the
              PE parameters {phi_jl, phi_12} to parameters {phi_jl_prime, phi_12_prime}.
              For parameter estimation, a postprocessing operation can be applied to
              account for this, {phi_jl_prime, phi_12_prime} -> {phi_jl, phi_12}.
              See also documentation of __init__ method for more information on
              self.spin_conversion_phase.

        Differences to self.generate_hplus_hcross:
        - We don't catch errors yet TODO
        - We don't apply transforms yet TODO

        Parameters
        ----------
        parameters: dict
            Dictionary of parameters for the waveform.
            For details see see self.generate_hplus_hcross.

        Returns
        -------
        pol_m: dict
            Dictionary with contributions to h_plus and h_cross, sorted by their
            transformation behaviour under phase shifts:
            {m: {"h_plus": hp_m, "h_cross": hc_m} for m in [-l_max,...,0,...,l_max]}
            Each contribution h_m transforms as exp(-1j * m * phase) under phase shifts
            (for fixed self.spin_conversion_phase, see above).
        """
        if not isinstance(parameters, dict):
            raise ValueError("parameters should be a dictionary, but got", parameters)
        elif not isinstance(list(parameters.values())[0], float):
            raise ValueError("parameters dictionary must contain floats", parameters)
        self._check_phase_shifts_at_fixed_spins()

        generator = new_interface_get_waveform_generator(self.approximant_str)
        if isinstance(self.domain, UniformFrequencyDomain):
            # Generate FD modes in for frequencies [-f_max, ..., 0, ..., f_max].
            if generator.domain == "freq":
                # Step 1: generate waveform modes in L0 frame in native domain of
                # approximant (here: FD)
                hlm_fd, iota = self.generate_FD_modes_LO(parameters)

                # Step 2: Transform modes to target domain.
                # Not required here, as approximant domain and target domain are both FD.

            elif (
                self.approximant_str == "SEOBNRv5PHM"
                or self.approximant_str == "SEOBNRv5HM"
            ):
                if self.uses_dft_phase_decomposition:
                    # Optimized path: the EOB dynamics are solved once, then
                    # the cached co-precessing modes are projected onto the
                    # polarizations at each of N equally-spaced phi_c values, and
                    # the m-components recovered by DFT inversion.
                    hpc_fd_list, ell_max, phi_c_offsets = (
                        self._generate_multi_phase_fd_pols(parameters)
                    )
                    return self._pol_m_from_multi_phase(
                        hpc_fd_list, phi_c_offsets, ell_max
                    )

                # Step 1: generate waveform modes in L0 frame in native domain
                # approximant (here: TD), applying standard conditioning
                hlm_td, iota = self.generate_TD_modes_L0_conditioned_extra_time(
                    parameters
                )

                # Step 2: Transform modes to target domain.
                hlm_fd = wfg_utils.td_modes_to_fd_modes(hlm_td, self.domain)
            else:
                # assert LS.SimInspiralImplementedTDApproximants(self.approximant)
                # Step 1: generate waveform modes in L0 frame in native domain of
                # approximant (here: TD)
                hlm_td, iota = self.generate_TD_modes_L0(parameters)

                # Step 2: Transform modes to target domain.
                # This requires tapering of TD modes, and FFT to transform to FD.
                wfg_utils.taper_td_modes_in_place(hlm_td)
                hlm_fd = wfg_utils.td_modes_to_fd_modes(hlm_td, self.domain)

            # Step 3: Separate negative and positive frequency parts of the modes,
            # and add contributions according to their transformation behavior under
            # phase shifts.
            pol_m = wfg_utils.get_polarizations_from_fd_modes_m(
                hlm_fd, iota, parameters["phase"]
            )

        else:
            raise NotImplementedError(
                f"Target domain of type {type(self.domain)} not yet implemented."
            )

        if self._domain_transform is not None:
            return self._domain_transform(pol_m)
        else:
            return pol_m

    def generate_FD_modes_LO(self, parameters):  # Pending to adapt
        """
        Generate FD modes in the L0 frame.

        Parameters
        ----------
        parameters: dict
            Dictionary of parameters for the waveform.
            For details see see self.generate_hplus_hcross.

        Returns
        -------
        hlm_fd: dict
            Dictionary with (l,m) as keys and the corresponding FD modes in lal format as
            values.
        iota: float
        """
        # TD approximants that are implemented in J frame. Currently tested for:
        #   101: IMRPhenomXPHM
        if self.approximant_str in ["IMRPhenomXPHM"]:
            parameters_gwsignal = self._convert_parameters(
                {**parameters, "f_ref": self.f_ref}
            )
            iota = parameters_gwsignal["inclination"]
            generator = new_interface_get_waveform_generator(self.approximant_str)
            hlm_fd = gws_wfm.GenerateFDModes(parameters_gwsignal, generator)
            # unpack linked list, convert lal objects to arrays

            hlms_lal = {}
            for key, value in hlm_fd.items():
                if type(key) != str:
                    hlm_lal = lal.CreateCOMPLEX16TimeSeries(
                        "hplus",
                        value.epoch.value,
                        0,
                        value.dt.value,
                        lal.DimensionlessUnit,
                        len(value),
                    )
                    hlm_lal.data.data = value.value
                    hlms_lal[key] = hlm_lal

            hlm_fd = wfg_utils.linked_list_modes_to_dict_modes(hlms_lal)
            hlm_fd = {k: v.data.data for k, v in hlm_fd.items()}
            # For the waveform models considered here (e.g., IMRPhenomXPHM), the modes
            # are returned in the J frame (where the observer is at inclination=theta_JN,
            # azimuth=0). In this frame, the dependence on the reference phase enters
            # via the modes themselves. We need to convert to the L0 frame so that the
            # dependence on phase enters via the spherical harmonics.
            hlm_fd = frame_utils.convert_J_to_L0_frame(
                hlm_fd,
                parameters,
                self,
                spin_conversion_phase=self.spin_conversion_phase,
            )
            return hlm_fd, iota
        else:
            raise NotImplementedError(
                f"Approximant {self.approximant_str} not "
                f"implemented. When adding this approximant to this method, make sure "
                f"the the output dict hlm_td contains the TD modes in the *L0 frame*. "
                f"In particular, adding an approximant that is implemented in the same "
                f"domain and frame as one of the approximants should just be a matter of "
                f"adding the approximant name to the "
                f"corresponding if statement. However, when doing this please make sure "
                f"to test that this works as intended! Ideally, add some unit tests."
            )

    def generate_TD_modes_L0(self, parameters):
        """
        Generate TD modes in the L0 frame.

        Parameters
        ----------
        parameters: dict
            Dictionary of parameters for the waveform.
            For details see see self.generate_hplus_hcross.

        Returns
        -------
        hlm_td: dict
            Dictionary with (l,m) as keys and the corresponding TD modes in lal format as
            values.
        iota: float
        """
        # TD approximants that are implemented in L0 frame. Currently tested for:
        #   52: SEOBNRv4PHM

        parameters_gwsignal = self._convert_parameters(
            {**parameters, "f_ref": self.f_ref}
        )

        generator = new_interface_get_waveform_generator(self.approximant_str)
        hlm_td = gws_wfm.GenerateTDModes(parameters_gwsignal, generator)
        hlms_lal = {}

        for key, value in hlm_td.items():
            if type(key) != str:
                hlm_lal = lal.CreateCOMPLEX16TimeSeries(
                    "hplus",
                    value.epoch.value,
                    0,
                    value.dt.value,
                    lal.DimensionlessUnit,
                    len(value),
                )
                hlm_lal.data.data = value.value
                hlms_lal[key] = hlm_lal

        return hlms_lal, parameters_gwsignal["inclination"].value

    def generate_TD_modes_L0_conditioned_extra_time(self, parameters):
        """
        Generate TD modes in the L0 frame applying a conditioning routine which mimics the behaviour of the standard
        LALSimulation conditioning
        (https://lscsoft.docs.ligo.org/lalsuite/lalsimulation/_l_a_l_sim_inspiral_generator_conditioning_8c.html#ac78b5fcdabf8922a3ac479da20185c85)

        Essentially, a new starting frequency is computed to have some extra cycles that will be tapered. Some extra
        buffer time is also added to ensure that the waveform at the requested starting frequency is not modified,
        while still having a tapered timeseries suited for clean FFT.

        Parameters
        ----------
        parameters: dict
            Dictionary of parameters for the waveform.
            For details see self.generate_hplus_hcross.

        Returns
        -------
        hlm_td: dict
            Dictionary with (l,m) as keys and the corresponding TD modes in lal format as
            values.
        iota: float
        """
        # TD approximants that are implemented in L0 frame. Currently tested for:
        # SEOBNRv5HM and SEOBNRv5PHM

        parameters_gwsignal = self._convert_parameters(
            {**parameters, "f_ref": self.f_ref}
        )

        (
            f_min,
            new_f_start,
            t_extra,
            original_f_min,
            f_isco,
        ) = wfg_utils.get_starting_frequency_for_SEOBRNRv5_conditioning(
            parameters_gwsignal
        )
        params = parameters_gwsignal.copy()
        params["f22_start"] = new_f_start * u.Hz

        generator = new_interface_get_waveform_generator(self.approximant_str)
        hlm_td = gws_wfm.GenerateTDModes(params, generator)
        hlms_lal = {}

        for key, value in hlm_td.items():
            if type(key) != str:
                hlm_lal = wfg_utils.taper_td_modes_for_SEOBRNRv5_extra_time(
                    value, t_extra, f_min, original_f_min, f_isco
                )
                hlms_lal[key] = hlm_lal

        return hlms_lal, parameters_gwsignal["inclination"].value

    def _generate_multi_phase_fd_pols(
        self,
        parameters: Dict[str, float],
    ) -> tuple:
        """
        Generate FD polarizations at an equally-spaced grid of phi_c values
        for a DFT-based phase decomposition.

        Parameters
        ----------
        parameters: dict
            Parameter dictionary.

        Returns
        -------
        hpc_fd_list: list of dict
            List of {"h_plus": array, "h_cross": array} on domain frequencies
            [0, f_max], one per phi_c value.
        ell_max: int
            Maximum |m| value used to build the phi_c grid.
        phi_c_values: np.ndarray
            The equally-spaced phi_c grid that was used.
        """
        from pyseobnr.generate_waveform import GenerateWaveform

        # Convert DINGO parameters to gwsignal format, then strip units
        parameters_gwsignal = self._convert_parameters(
            {**parameters, "f_ref": self.f_ref}
        )
        pyseobnr_params = _strip_gwsignal_units(parameters_gwsignal)

        # Set pyseobnr-specific keys
        pyseobnr_params["approximant"] = self.approximant_str
        pyseobnr_params["f_ref"] = pyseobnr_params.pop("f22_ref", self.f_ref)

        # Pass frequency domain parameters from DINGO's domain
        pyseobnr_params["deltaF"] = self.domain.delta_f
        pyseobnr_params["f_max"] = self.domain.f_max

        # Forward SEOBNRv5-specific kwargs
        for k, v in self.extra_wf_kwargs.items():
            pyseobnr_params[k] = v

        gen_wf = GenerateWaveform(pyseobnr_params)

        # mode_list, when set, is also what is forwarded to pyseobnr as ModeArray,
        # so the two agree by construction. Otherwise this is the tabulated default,
        # verified against the model's own mode content below.
        ell_max = self._get_ell_max()
        phi_c_offsets = np.linspace(0, 2 * np.pi, 2 * ell_max + 1, endpoint=False)
        hpc_fd_list = gen_wf.generate_multi_phase_fd_polarizations(phi_c_offsets)

        # gen_wf.model does not exist until the dynamics have been solved, so this
        # is the first point at which the model's actual mode content can be
        # checked. A grid shorter than 2 * ell_max + 1 would alias the m-components
        # onto each other and corrupt the result without any visible error.
        ell_max_model = gen_wf.model.max_ell_returned
        if ell_max_model > ell_max:
            raise ValueError(
                f"The DFT phase grid was built for ell_max = {ell_max}, but the "
                f"model returned modes up to ell = {ell_max_model}. Pass mode_list "
                f"to the WaveformGenerator so that the grid is sized correctly."
            )
        return hpc_fd_list, ell_max, phi_c_offsets

    def generate_TD_waveform(self, parameters_gwsignal: Dict) -> Dict[str, np.ndarray]:
        """
        Generate time domain GW polarizations (h_plus, h_cross)

        Parameters
        ----------
        parameters_gwsignal:
            A dict of parameters for the gwsignal waveform generator

        Returns
        -------
        pol_dict:
            A dictionary of generated waveform polarizations
        """
        # Note: XLALSimInspiralTD() now calls XLALSimInspiralChooseTDWaveform()
        # for models such as SEOBNRv4PHM where the reference frequency is equal
        # to the starting frequency and thus leaves our choice of starting
        # frequency untouched.
        #
        # LS.SimInspiralTD takes parameters:
        #   m1, m2, S1x, S1y, S1z, S2x, S2y, S2z,
        #   distance, inclination, phiRef,
        #   longAscNodes, eccentricity, meanPerAno,
        #   deltaT, f_min, f_ref
        #   lal_params, approximant

        generator = new_interface_get_waveform_generator(self.approximant_str)
        hpc = gws_wfm.GenerateTDWaveform(parameters_gwsignal, generator)

        h_plus = hpc.hp.value
        h_cross = hpc.hc.value
        pol_dict = {"h_plus": h_plus, "h_cross": h_cross}
        return pol_dict


def SEOBNRv4PHM_maximum_starting_frequency(
    total_mass: float, fudge: float = 0.99
) -> float:
    """
    Given a total mass return the largest possible starting frequency allowed
    for SEOBNRv4PHM and similar effective-one-body models.

    The intended use for this function is at the stage of designing
    a data set: after choosing a mass prior one can use it to figure out
    which prior samples would run into an issue when generating an EOB waveform,
    and tweak the parameters to reduce the number of failing configurations.

    Parameters
    ----------
    total_mass:
        Total mass in units of solar masses
    fudge:
        A fudge factor

    Returns
    -------
    f_max_Hz:
        The largest possible starting frequency in Hz
    """
    total_mass_sec = total_mass * lal.MTSUN_SI
    f_max_Hz = fudge * 10.5 ** (-1.5) / (np.pi * total_mass_sec)
    return f_max_Hz


def generate_waveforms_task_func(
    args: Tuple, waveform_generator: WaveformGenerator
) -> Dict[str, np.ndarray]:
    """
    Picklable wrapper function for parallel waveform generation.

    Parameters
    ----------
    args:
        A tuple of (index, pandas.core.series.Series)
    waveform_generator:
        A WaveformGenerator instance

    Returns
    -------
    The generated waveform polarization dictionary
    """
    parameters = args[1].to_dict()
    return waveform_generator.generate_hplus_hcross(parameters)


def generate_waveforms_parallel(
    waveform_generator: WaveformGenerator,
    parameter_samples: pd.DataFrame,
    pool: Pool = None,
) -> Dict[str, np.ndarray]:
    """Generate a waveform dataset, optionally in parallel.

    Parameters
    ----------
    waveform_generator: WaveformGenerator
        A WaveformGenerator instance
    parameter_samples: pd.DataFrame
        Intrinsic parameter samples
    pool: multiprocessing.Pool
        Optional pool of workers for parallel generation

    Returns
    -------
    polarizations:
        A dictionary of all generated polarizations stacked together
    """
    # logger.info('Generating waveform polarizations ...')

    task_func = partial(
        generate_waveforms_task_func, waveform_generator=waveform_generator
    )
    task_data = parameter_samples.iterrows()

    if pool is not None:
        polarizations_list = pool.map(task_func, task_data)
    else:
        polarizations_list = list(map(task_func, task_data))
    polarizations = {
        pol: np.stack([wf[pol] for wf in polarizations_list])
        for pol in polarizations_list[0].keys()
    }
    return polarizations


def sum_contributions_m(x_m, phase_shift=0.0):
    """
    Sum the contributions over m-components, optionally introducing a phase shift.
    """
    keys = next(iter(x_m.values())).keys()
    result = {key: 0.0 for key in keys}
    for key in keys:
        for m, x in x_m.items():
            result[key] += x[key] * np.exp(-1j * m * phase_shift)
    return result


if __name__ == "__main__":
    import pandas as pd
    import numpy as np
    from dingo.gw.domains import build_domain
    from dingo.gw.prior import build_prior_with_defaults

    domain_settings = {
        "type": "UniformFrequencyDomain",
        "f_min": 10.0,
        "f_max": 2048.0,
        "delta_f": 0.125,
    }
    domain = build_domain(domain_settings)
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
    prior = build_prior_with_defaults(intrinsic_dict)
    p = prior.sample()
    p = {
        "mass_ratio": 0.3501852584069329,
        "chirp_mass": 31.709276525188667,
        "luminosity_distance": 1000.0,
        "theta_jn": 1.3663250108421872,
        "phase": 2.3133395191342094,
        "a_1": 0.9082488389607664,
        "a_2": 0.23195443013657285,
        "tilt_1": 2.2991912365076708,
        "tilt_2": 2.2878677821511086,
        "phi_12": 2.3726027637572384,
        "phi_jl": 1.5356479043406908,
        "geocent_time": 0.0,
    }

    wfg = WaveformGenerator(
        # "SEOBNRv4PHM",
        "IMRPhenomXPHM",
        domain,
        20.0,
        f_start=10.0,
        spin_conversion_phase=0.0,
    )

    pol_m = wfg.generate_hplus_hcross_m(p)

    phase_shift = np.random.uniform(high=2 * np.pi)
    print(f"{phase_shift:.2f}")
    pol = sum_contributions_m(pol_m, phase_shift=phase_shift)

    pol_ref = wfg.generate_hplus_hcross({**p, "phase": p["phase"] + phase_shift})
    # m = mismatch(
    #     apply_frequency_mask(pol, wfg.domain), apply_frequency_mask(pol_ref, wfg.domain)
    # )
    # print(f"mismatch {m:.1e}")

    import matplotlib.pyplot as plt

    x = wfg.domain()
    plt.xlim((10, 512))
    plt.xscale("log")
    plt.plot(x, pol_ref["h_plus"].real)
    plt.plot(x, pol["h_plus"].real)
    plt.plot(x, (pol_ref["h_plus"] - pol["h_plus"]).real)
    plt.show()
