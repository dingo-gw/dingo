from types import SimpleNamespace

from bilby.core.prior import Uniform
from bilby_pipe.bilbyargparser import BilbyArgParser

import dingo.pipe.main as main
from dingo.pipe.parser import create_parser
from dingo.pipe.plot import create_parser as create_plot_parser


def test_create_parser_builds(monkeypatch):
    """Smoke test: create_parser() constructs the dingo_pipe argument parser,
    exercising the many add_argument definitions without error."""
    parser = create_parser()
    assert isinstance(parser, BilbyArgParser)

    # A rate too low for network input is raised, but retained for IS.
    metadata = {
        "dataset_settings": {
            "domain": {"type": "UniformFrequencyDomain", "f_min": 20,
                       "f_max": 2048, "delta_f": 0.125},
            "waveform_generator": {"approximant": "IMRPhenomD", "f_ref": 20},
        },
        "train_settings": {"data": {
            "detectors": ["H1"], "ref_time": 1126259462.4,
            "random_strain_cropping": {"cropping_probability": 1, "f_max_lower": 448},
        }},
    }
    monkeypatch.setattr(
        main, "build_model_from_kwargs", lambda **kwargs: SimpleNamespace(metadata=metadata)
    )
    monkeypatch.setattr(
        main.Injection, "from_posterior_model_metadata",
        lambda _: SimpleNamespace(prior={"geocent_time": Uniform(-0.1, 0.1)}),
    )
    args = SimpleNamespace(**{action.dest: action.default for action in parser._actions})
    args.sampling_frequency = 1024
    args.maximum_frequency = 448
    updates, _ = main.fill_in_arguments_from_model(args)
    assert args.sampling_frequency == 4096
    assert updates["sampling_frequency"] == 1024

    # Simulated noise cannot be regenerated, so the requested rate is not retained.
    args = SimpleNamespace(**{action.dest: action.default for action in parser._actions})
    args.sampling_frequency = 1024
    args.maximum_frequency = 448
    args.gaussian_noise = True
    updates, _ = main.fill_in_arguments_from_model(args)
    assert args.sampling_frequency == 4096
    assert "sampling_frequency" not in updates


def test_create_plot_parser_builds():
    assert create_plot_parser() is not None
