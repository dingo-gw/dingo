#!/usr/bin/env python
"""Script to sample from a Dingo model. Based on bilby_pipe data analysis script."""
import copy
import sys
from pathlib import Path

import numpy as np

from bilby_pipe.input import Input
from bilby_pipe.utils import (
    parse_args,
    logger,
    convert_string_to_dict,
    resolve_filename_with_transfer_fallback,
)

from dingo.core.inference.steps import FlowFactor
from dingo.core.posterior_models.build_model import build_model_from_kwargs
from dingo.core.utils.torchutils import seed_generators
from dingo.gw.data.event_dataset import EventDataset
from dingo.gw.inference.sampler import GWComposedSampler
from dingo.gw.inference.steps import GNPEKernelFactor
from dingo.gw.inference.scan import chirp_mass_scan
from dingo.pipe.default_settings import DENSITY_RECOVERY_SETTINGS
from dingo.pipe.parser import create_parser

logger.name = "dingo_pipe"


class SamplingInput(Input):
    def __init__(self, args, unknown_args):
        super().__init__(args, unknown_args)

        # Generic initialisation
        self.meta_data = dict()
        self.result = None

        # Admin arguments
        self.ini = args.ini
        self.scheduler = args.scheduler
        # self.periodic_restart_time = args.periodic_restart_time
        self.request_cpus = args.request_cpus
        self.n_parallel = args.n_parallel

        # Naming arguments
        self.outdir = args.outdir
        self.label = args.label
        self.result_format = args.result_format

        # Event file to run on
        self.event_data_file = args.event_data_file

        # Choices for running
        self.detectors = args.detectors

        self.model = resolve_filename_with_transfer_fallback(args.model) or args.model
        self.model_init = args.model_init and (
            resolve_filename_with_transfer_fallback(args.model_init) or args.model_init
        )
        self.recover_log_prob = args.recover_log_prob
        self.device = args.device
        self.num_gnpe_iterations = args.num_gnpe_iterations
        self.fixed_context_parameters = (
            convert_string_to_dict(args.fixed_context_parameters)
            if args.fixed_context_parameters is not None
            else None
        )
        scan = (args.chirp_mass_scan or "").strip().lower()
        if scan in ("", "none", "false"):
            self.chirp_mass_scan_settings = None
        elif scan == "true":
            self.chirp_mass_scan_settings = {}
        else:
            self.chirp_mass_scan_settings = convert_string_to_dict(args.chirp_mass_scan)
        self.num_samples = args.num_samples
        self.batch_size = args.batch_size
        self.density_recovery_settings = args.density_recovery_settings

        # self.sampler = args.sampler
        # self.sampler_kwargs = args.sampler_kwargs
        self.sampling_seed = args.sampling_seed

        # Frequencies and notches travel in the event file settings and reach the
        # sampler via event_metadata. The commented lines mirror bilby_pipe's
        # input class, from which this one was adapted.
        # self.sampling_frequency = args.sampling_frequency
        # self.minimum_frequency = args.minimum_frequency
        # self.maximum_frequency = args.maximum_frequency
        # self.reference_frequency = args.reference_frequency

        # # Waveform, source model and likelihood
        # self.waveform_generator_class = args.waveform_generator
        # self.waveform_approximant = args.waveform_approximant
        # self.catch_waveform_errors = args.catch_waveform_errors
        # self.pn_spin_order = args.pn_spin_order
        # self.pn_tidal_order = args.pn_tidal_order
        # self.pn_phase_order = args.pn_phase_order
        # self.pn_amplitude_order = args.pn_amplitude_order
        # self.mode_array = args.mode_array
        # self.waveform_arguments_dict = args.waveform_arguments_dict
        # self.numerical_relativity_file = args.numerical_relativity_file
        # self.frequency_domain_source_model = args.frequency_domain_source_model
        # self.conversion_function = args.conversion_function
        # self.generation_function = args.generation_function
        # self.likelihood_type = args.likelihood_type
        # self.reference_frame = args.reference_frame
        # self.time_reference = args.time_reference
        # self.extra_likelihood_kwargs = args.extra_likelihood_kwargs
        # self.enforce_signal_duration = args.enforce_signal_duration
        #
        # # ROQ
        # self.roq_folder = args.roq_folder
        # self.roq_scale_factor = args.roq_scale_factor
        #
        # # Calibration
        # self.calibration_model = args.calibration_model
        # self.spline_calibration_nodes = args.spline_calibration_nodes
        # self.spline_calibration_envelope_dict = args.spline_calibration_envelope_dict

        # # Marginalization
        # self.distance_marginalization = args.distance_marginalization
        # self.distance_marginalization_lookup_table = None
        # self.phase_marginalization = args.phase_marginalization
        # self.time_marginalization = args.time_marginalization
        # self.jitter_time = args.jitter_time

        self._load_event()
        self._load_sampler()

    @property
    def sampling_seed(self):
        return self._sampling_seed

    @sampling_seed.setter
    def sampling_seed(self, sampling_seed):
        """Like bilby_pipe's DataAnalysisInput, but torch, numpy and bilby are seeded
        from separate children of SeedSequence([seed, 0]), so that they share no
        stream with each other or with the importance-sampling job (stage 1). Without
        a seed, one is drawn from 128 bits of OS entropy."""
        if sampling_seed is None:
            sampling_seed = np.random.SeedSequence().entropy
        self._sampling_seed = int(sampling_seed)
        seed_generators(
            np.random.SeedSequence([self._sampling_seed, 0]), all_devices=True
        )
        logger.info(f"Sampling seed set to {self._sampling_seed}")

    def _load_event(self):
        event_dataset = EventDataset(file_name=self.event_data_file)
        self.context = event_dataset.data
        self.event_metadata = event_dataset.settings

    def _load_sampler(self):
        """Build the sampler from the model(s) and the event data."""
        model = build_model_from_kwargs(
            filename=self.model, device=self.device, load_training_info=False
        )

        scan_provenance = None
        if self.chirp_mass_scan_settings is not None:
            if self.model_init is not None:
                raise ValueError(
                    "chirp-mass-scan applies to single-network models; it cannot "
                    "be combined with model-init (iterative GNPE)."
                )
            if (
                self.fixed_context_parameters is not None
                and "chirp_mass_proxy" in self.fixed_context_parameters
            ):
                raise ValueError(
                    "chirp-mass-scan and a pinned chirp_mass_proxy in "
                    "fixed-context-parameters are mutually exclusive; provide one."
                )
            scan_kwargs = dict(self.chirp_mass_scan_settings)
            scan_kwargs.setdefault("num_processes", self.request_cpus)
            scan = chirp_mass_scan(
                model,
                self.context,
                event_metadata=self.event_metadata,
                fixed_context_parameters=self.fixed_context_parameters,
                **scan_kwargs,
            )
            logger.info(
                f"Chirp-mass scan: trigger {scan['chirp_mass_trigger']:.5f}, "
                f"snr {scan['snr']:.2f}, "
                f"max log likelihood {scan['max_log_likelihood']:.2f}."
            )
            self.fixed_context_parameters = {
                **(self.fixed_context_parameters or {}),
                "chirp_mass_proxy": scan["chirp_mass_trigger"],
            }
            scan_provenance = {
                **scan["settings"],
                "chirp_mass_trigger": scan["chirp_mass_trigger"],
                "snr": scan["snr"],
                "max_log_likelihood": scan["max_log_likelihood"],
            }

        if self.model_init is not None:
            # Iterative GNPE: fixed-context-parameters pins the context other than
            # the proxies (the distance-prior bound); the builder checks the keys.
            self.gnpe = True
            self._main_model = model
            init_model = build_model_from_kwargs(
                filename=self.model_init,
                device=self.device,
                load_training_info=False,
            )
            self.dingo_sampler = GWComposedSampler.from_gnpe_models(
                init_model,
                model,
                self.context,
                event_metadata=self.event_metadata,
                num_iterations=self.num_gnpe_iterations,
                fixed_context_parameters=self.fixed_context_parameters,
            )
        else:
            self.gnpe = False
            if self.num_gnpe_iterations is not None:
                logger.info(
                    f"num-gnpe-iterations = {self.num_gnpe_iterations} is ignored: "
                    "no model-init is set, so sampling uses a single network."
                )
            self.dingo_sampler = GWComposedSampler.from_model(
                model,
                self.context,
                event_metadata=self.event_metadata,
                fixed_context_parameters=self.fixed_context_parameters,
            )
        self.dingo_sampler.provenance_extra["models"] = self._model_paths()
        if scan_provenance is not None:
            self.dingo_sampler.provenance_extra["chirp_mass_scan"] = scan_provenance

    @property
    def density_recovery_settings(self):
        return self._density_recovery_settings

    @density_recovery_settings.setter
    def density_recovery_settings(self, settings):
        if self.recover_log_prob:
            self._density_recovery_settings = DENSITY_RECOVERY_SETTINGS[
                "ProxyRecoveryDefault"
            ]
        else:
            self._density_recovery_settings = dict()

        if settings is not None:
            if settings.lower() in ["default", "proxyrecoverydefault"]:
                self._density_recovery_settings.update(
                    DENSITY_RECOVERY_SETTINGS["ProxyRecoveryDefault"]
                )
            else:
                self._density_recovery_settings.update(convert_string_to_dict(settings))

        # If there is only one detector, and no context, we cannot use a coupling transform. In this case, we use an
        # autoregressive transform for the density estimator.
        # FIXME: If there are proxies other than time, the condition needs to be updated.
        if len(self.detectors) == 1:
            model_settings = self._density_recovery_settings["nde_settings"]["model"]
            if model_settings["posterior_model_type"] == "normalizing_flow":
                base_transform_kwargs = model_settings["posterior_kwargs"][
                    "base_transform_kwargs"
                ]
                if base_transform_kwargs["base_transform_type"] == "rq-coupling":
                    logger.info(
                        "Using autoregressive transform for density estimator since there is only one GNPE proxy "
                        "parameter because there is only one detector."
                    )
                    base_transform_kwargs["base_transform_type"] = "rq-autoregressive"

    # @property
    # def result_directory(self):
    #     result_dir = os.path.join(self.outdir, "result")
    #     return os.path.relpath(result_dir)

    def _model_paths(self) -> dict:
        paths = {"model": self.model}
        if self.model_init is not None:
            paths["model_init"] = self.model_init
        return paths

    def _recover_log_prob_composed(self):
        """Recover the sample density for a GNPE model: run the Gibbs chain, train
        an unconditional NDE on the GNPE proxies, then swap in a single-step
        (density-preserving) sampler with the NDE as the proxy source. The final
        samples then carry a log_prob, as required for importance sampling."""
        settings = copy.deepcopy(self.density_recovery_settings)
        unknown = set(settings) - {"num_samples", "nde_settings", "threshold_std"}
        if unknown:
            raise ValueError(
                f"Unknown density_recovery_settings keys {sorted(unknown)}; expected "
                f"num_samples, nde_settings, threshold_std."
            )
        self.dingo_sampler.run_sampler(
            settings["num_samples"], batch_size=self.batch_size
        )
        # The Gibbs chain that generates the NDE's training samples, recorded in the
        # recovery provenance below (the final sampler's own chain is the recovered
        # single-step one).
        gibbs_chain = self.dingo_sampler.sampler_provenance()["chain"]
        result = self.dingo_sampler.to_result()
        nde_settings = settings["nde_settings"]
        nde_settings["training"]["device"] = str(self._main_model.device)
        proxy_parameters = GNPEKernelFactor(self._main_model).parameters
        unconditional_model = result.train_unconditional_flow(
            proxy_parameters,
            nde_settings,
            threshold_std=settings.get("threshold_std", float("inf")),
        )
        self.dingo_sampler = GWComposedSampler.from_singlestep_gnpe(
            self._main_model,
            FlowFactor(unconditional_model),
            self.context,
            event_metadata=self.event_metadata,
            fixed_context_parameters=self.fixed_context_parameters,
        )
        self.dingo_sampler.provenance_extra["models"] = self._model_paths()
        # The recovery recipe: the Gibbs chain that generated the NDE's training
        # samples (with its iteration count inside the GibbsBlock descriptor) plus
        # the NDE training settings.
        self.dingo_sampler.provenance_extra["density_recovery"] = {
            "chain": gibbs_chain,
            **settings,
        }

    def run_sampler(self):
        if self.gnpe and self.recover_log_prob:
            logger.info(
                "GNPE network does not provide log probability. Generating "
                "samples and training a new network to recover it."
            )

            self._recover_log_prob_composed()

        self.dingo_sampler.provenance_extra["sampling_seed"] = self.sampling_seed
        self.dingo_sampler.run_sampler(self.num_samples, batch_size=self.batch_size)
        self.dingo_sampler.to_hdf5(label=self.label, outdir=self.result_directory)

        if self.n_parallel > 1:
            logger.info(f"Splitting Result into {self.n_parallel} parts.")
            result = self.dingo_sampler.to_result()
            sub_results = result.split(self.n_parallel)
            outdir = Path(self.result_directory)
            outdir.mkdir(parents=True, exist_ok=True)
            for n, r in enumerate(sub_results):
                file_name = self.label + f"_part{n}.hdf5"
                r.to_file(file_name=outdir / file_name)


def create_sampling_parser():
    """Data analysis parser creation"""
    return create_parser(top_level=False)


def main():
    """Data analysis main logic"""
    args, unknown_args = parse_args(sys.argv[1:], create_sampling_parser())
    # log_version_information()
    analysis = SamplingInput(args, unknown_args)
    analysis.run_sampler()
    sys.exit(0)
