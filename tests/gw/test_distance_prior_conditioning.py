"""A prior truncated at another parameter of the extrinsic prior. The settings give the
upper bound luminosity_distance_max of the distance prior a prior of its own and name it
as the maximum of the distance prior. Training draws the bound and then the distance
below it, and the network is conditioned on the bound's logarithm. An analysis pins the
bound, and the pinned value replaces the name."""

import copy
import pickle

import numpy as np
import pandas as pd
import pytest
from bilby.core.prior import ConditionalPriorDict, PriorDict
from bilby.core.utils import random
from bilby.gw.prior import UniformComovingVolume
from bilby_pipe.utils import convert_prior_string_input, parse_args
from scipy.stats import kstest

from dingo.core.inference.steps import DeltaFactor
from dingo.gw.gwutils import get_extrinsic_prior_dict, log_context_parameters
from dingo.gw.inference.sampler import GWComposedSampler
from dingo.gw.injection import Injection
from dingo.gw.prior import (
    BBHExtrinsicPriorDict,
    WithLogUniformFraction,
    build_prior_with_defaults,
    insert_named_maxima,
    insert_pinned_maxima,
    sample_below,
)
from dingo.gw.result import Result

D_MIN = 100.0
BOUND_PRIOR = "bilby.core.prior.LogUniform(minimum=150.0, maximum=20000.0)"
UCV = (
    "bilby.gw.prior.UniformComovingVolume(minimum=100.0, "
    "maximum=luminosity_distance_max, name='luminosity_distance')"
)
MIXTURE = f"dingo.gw.prior.WithLogUniformFraction(base={UCV}, log_uniform_fraction=0.1)"


def _settings(distance):
    return {"luminosity_distance_max": BOUND_PRIOR, "luminosity_distance": distance}


def _pin(d_max):
    return {"luminosity_distance_max": d_max}


def _analysis_prior(distance, d_max):
    """The distance prior of an analysis that pins the bound at d_max."""
    settings = insert_pinned_maxima(
        get_extrinsic_prior_dict(_settings(distance)), _pin(d_max)
    )
    return build_prior_with_defaults(settings)["luminosity_distance"]


# ---------------------------------------------------------------------------
# The prior with a log-uniform fraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_max", [20000.0, 500.0])
def test_log_uniform_fraction_prior(d_max):
    prior = _analysis_prior(MIXTURE, d_max)
    d = np.geomspace(D_MIN, prior.maximum, 200001)
    assert np.isclose(np.trapezoid(prior.prob(d), d), 1.0, atol=1e-6)
    assert np.isclose(np.trapezoid(prior.base.prob(d), d), 1.0, atol=1e-6)
    assert np.isclose(np.trapezoid(prior.log_uniform.prob(d), d), 1.0, atol=1e-6)
    assert prior.prob(0.9 * D_MIN) == 0.0 and prior.prob(1.1 * d_max) == 0.0

    random.seed(0)
    draws = prior.sample(20000)
    assert draws.min() >= D_MIN and draws.max() <= prior.maximum
    assert kstest(draws, prior.cdf).pvalue > 0.01
    assert D_MIN <= prior.sample() <= prior.maximum


def test_log_uniform_fraction_prior_round_trips_as_a_string():
    prior = _analysis_prior(MIXTURE, 2000.0)
    reloaded = PriorDict({"luminosity_distance": repr(prior)})["luminosity_distance"]
    assert isinstance(reloaded, WithLogUniformFraction)
    assert repr(reloaded) == repr(prior)


def test_invalid_log_uniform_fraction_is_rejected():
    with pytest.raises(ValueError, match="log_uniform_fraction"):
        WithLogUniformFraction(_analysis_prior(UCV, 2000.0), 1.5)


# ---------------------------------------------------------------------------
# A parameter named as the maximum of a prior
# ---------------------------------------------------------------------------


def test_insert_named_maxima():
    settings = _settings(MIXTURE)
    largest, bounds = insert_named_maxima(settings)
    assert settings == _settings(MIXTURE)
    assert bounds == {"luminosity_distance": "luminosity_distance_max"}
    assert largest["luminosity_distance"] == MIXTURE.replace(
        "maximum=luminosity_distance_max", "maximum=20000.0"
    )
    assert largest["luminosity_distance_max"] == BOUND_PRIOR

    pinned, _ = insert_named_maxima(settings, {"luminosity_distance_max": 2000.0})
    assert "maximum=2000.0" in pinned["luminosity_distance"]


def test_named_maximum_is_a_whole_parameter_name():
    uniform = "bilby.core.prior.Uniform(minimum=1.0, maximum=2.0)"
    settings = {"x": uniform, "a": "P(maximum=x_2, soft_maximum=x)"}
    assert insert_named_maxima(settings) == (settings, {})
    settings = {"x": uniform, "a": "P(maximum=3.0, base=Q(maximum = x))"}
    assert (
        insert_named_maxima(settings)[0]["a"] == "P(maximum=3.0, base=Q(maximum=2.0))"
    )


def test_settings_without_a_named_maximum_are_unchanged():
    # The default priors have maxima such as np.pi/2 and 2*np.pi.
    settings = get_extrinsic_prior_dict({})
    assert insert_named_maxima(settings) == (settings, {})
    assert insert_pinned_maxima(settings, {"ra": 1.0}) == settings


@pytest.mark.parametrize("distance", [UCV, MIXTURE])
def test_prior_dict_draws_each_bounded_parameter_below_its_bound(distance):
    settings = _settings(distance)
    prior = BBHExtrinsicPriorDict(settings)
    assert settings == _settings(distance)
    assert prior.bounds == {"luminosity_distance": "luminosity_distance_max"}
    # A plain bounded prior stays the bilby prior that the settings name.
    expected = UniformComovingVolume if distance == UCV else WithLogUniformFraction
    assert type(prior["luminosity_distance"]) is expected

    random.seed(0)
    for p in (prior, prior.copy(), pickle.loads(pickle.dumps(prior))):
        draws = p.sample(5000)
        bound, d = draws["luminosity_distance_max"], draws["luminosity_distance"]
        assert bound.min() >= 150.0 and bound.max() <= 20000.0
        assert d.min() >= D_MIN and np.all(d <= bound)
        # Most draws lie in the upper half of their own range.
        assert np.mean(d > 0.5 * bound) > 0.5

    single = prior.sample()
    assert D_MIN <= single["luminosity_distance"] <= single["luminosity_distance_max"]


def test_draws_without_a_named_maximum_are_unchanged():
    prior = BBHExtrinsicPriorDict(get_extrinsic_prior_dict({}))
    assert prior.bounds == {}
    keys = list(prior.keys())
    random.seed(0)
    draws = prior.sample_subset(keys, 1000)
    random.seed(0)
    reference = ConditionalPriorDict.sample_subset(prior, keys, 1000)
    assert all(np.array_equal(draws[k], reference[k]) for k in keys)


def test_bound_must_lie_above_the_minimum_of_the_bounded_prior():
    settings = {
        "luminosity_distance_max": "bilby.core.prior.LogUniform("
        "minimum=100.0, maximum=20000.0)",
        "luminosity_distance": UCV,
    }
    with pytest.raises(ValueError, match="must exceed"):
        BBHExtrinsicPriorDict(settings)


@pytest.mark.parametrize("distance", [UCV, MIXTURE])
def test_each_row_is_drawn_below_its_own_bound(distance):
    """The CDF of the prior on the largest bound, truncated at each row's bound, is
    uniform over the rows."""
    random.seed(0)
    prior = BBHExtrinsicPriorDict(_settings(distance))
    draws = prior.sample(20000)
    bound, d = draws["luminosity_distance_max"], draws["luminosity_distance"]
    widest = prior["luminosity_distance"]
    if distance == UCV:
        u = widest.cdf(d) / widest.cdf(bound)
    else:
        eps, base, log_uniform = 0.1, widest.base, widest.log_uniform
        u = (1 - eps) * base.cdf(d) / base.cdf(bound)
        u += eps * log_uniform.cdf(d) / log_uniform.cdf(bound)
    assert kstest(u, "uniform").pvalue > 0.01


def test_bounded_parameter_is_standardized_on_the_joint_draw():
    """This holds also for a prior whose own moments are known in closed form."""
    settings = _settings(
        "bilby.core.prior.Uniform(minimum=100.0, "
        "maximum=luminosity_distance_max, name='luminosity_distance')"
    )
    prior = BBHExtrinsicPriorDict(settings)
    random.seed(0)
    mean, _ = prior.mean_std(prior.keys())
    # E[d] = (100 + E[bound]) / 2, with the bound log-uniform on [150, 20000].
    expected = (100.0 + (20000.0 - 150.0) / np.log(20000.0 / 150.0)) / 2
    assert np.isclose(mean["luminosity_distance"], expected, rtol=0.03)


@pytest.mark.parametrize("distance", [UCV, MIXTURE])
@pytest.mark.parametrize("d_max", [150.0, 1000.0, 5000.0])
def test_training_draws_follow_the_analysis_prior_at_the_bound(distance, d_max):
    """Training truncates the prior on the largest bound, and an analysis builds the
    prior at the pinned bound. bilby tabulates the widest distance prior about 20 Mpc
    apart, so the two CDFs differ by about 0.01 at a bound of 150 Mpc, and by less
    above."""
    random.seed(0)
    widest = BBHExtrinsicPriorDict(_settings(distance))["luminosity_distance"]
    d = sample_below(widest, np.full(100000, d_max), 100000)
    assert d.min() >= D_MIN and d.max() <= d_max
    assert kstest(d, _analysis_prior(distance, d_max).cdf).statistic < 0.02


# ---------------------------------------------------------------------------
# The prior of an analysis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("distance", [UCV, MIXTURE])
@pytest.mark.parametrize("d_max", [150.0, 20000.0])
def test_analysis_prior_is_truncated_at_the_pinned_bound(distance, d_max):
    settings = insert_pinned_maxima(
        get_extrinsic_prior_dict(_settings(distance)), _pin(d_max)
    )
    assert "luminosity_distance_max" not in settings
    prior = build_prior_with_defaults(settings)["luminosity_distance"]
    assert np.isclose(prior.maximum, d_max)
    d = np.geomspace(D_MIN, prior.maximum, 100001)
    assert np.isclose(np.trapezoid(prior.prob(d), d), 1.0, atol=1e-6)


def test_analysis_needs_the_bound_pinned_in_the_trained_range():
    settings = get_extrinsic_prior_dict(_settings(UCV))
    with pytest.raises(ValueError, match="pin luminosity_distance_max"):
        insert_pinned_maxima(settings, {"ra": 1.0})
    for d_max in (100.0, 30000.0):
        with pytest.raises(ValueError, match="outside the trained range"):
            insert_pinned_maxima(settings, _pin(d_max))


def test_log_context_parameters_are_logarithms_of_extrinsic_prior_parameters():
    """log_X is the logarithm of X only if X has a prior; other names are left alone."""
    data_settings = {
        "extrinsic_prior": _settings(UCV),
        "context_parameters": ["log_luminosity_distance_max", "log_foo", "ra"],
    }
    assert log_context_parameters(data_settings) == {
        "log_luminosity_distance_max": "luminosity_distance_max"
    }
    assert log_context_parameters({"extrinsic_prior": _settings(UCV)}) == {}


_METADATA = {
    "dataset_settings": {
        "domain": {
            "type": "UniformFrequencyDomain",
            "f_min": 20.0,
            "f_max": 256.0,
            "delta_f": 0.25,
        },
        "waveform_generator": {"approximant": "IMRPhenomXPHM", "f_ref": 20.0},
        "intrinsic_prior": {
            "chirp_mass": "bilby.gw.prior.UniformInComponentsChirpMass("
            "minimum=20.0, maximum=40.0)",
            "mass_ratio": "bilby.gw.prior.UniformInComponentsMassRatio("
            "minimum=0.5, maximum=1.0)",
        },
    },
    "train_settings": {
        "data": {
            "detectors": ["H1"],
            "ref_time": 1126259462.391,
            "extrinsic_prior": _settings(MIXTURE),
            "inference_parameters": ["chirp_mass", "luminosity_distance"],
            "context_parameters": ["log_luminosity_distance_max"],
            "standardization": {
                "mean": {
                    "chirp_mass": 30.0,
                    "luminosity_distance": 3000.0,
                    "log_luminosity_distance_max": 7.0,
                },
                "std": {
                    "chirp_mass": 5.0,
                    "luminosity_distance": 3000.0,
                    "log_luminosity_distance_max": 1.5,
                },
            },
        }
    },
}


class _StubModel:
    metadata = _METADATA
    base_metadata = _METADATA
    device = "cpu"


def _event_data(n_bins=1025):
    return {
        "waveform": {"H1": np.ones(n_bins, dtype=complex)},
        "asds": {"H1": np.ones(n_bins)},
    }


def test_from_model_pins_the_bound(d_max=1000.0):
    pins = _pin(d_max)
    sampler = GWComposedSampler.from_model(_StubModel(), _event_data(), None, pins)
    # The bound is pinned in Mpc, and the network is given its logarithm.
    assert isinstance(sampler.composer.steps[0], DeltaFactor)
    assert sampler.composer.steps[0].values == {
        "luminosity_distance_max": d_max,
        "log_luminosity_distance_max": np.log(d_max),
    }
    assert sampler.context.model_metadata["fixed_context_parameters"] == pins
    assert "fixed_context_parameters" not in _METADATA
    prior = sampler.context.prior
    assert "luminosity_distance_max" not in prior
    assert np.isclose(prior["luminosity_distance"].maximum, d_max)


def test_result_samples_leave_out_the_pinned_bound(d_max=1000.0):
    """The bound is not a parameter of the prior of the analysis. The Result records
    it in its settings, in Mpc, and its samples do not carry it."""
    sampler = GWComposedSampler.from_model(
        _StubModel(), _event_data(), None, _pin(d_max)
    )
    sampler.samples = pd.DataFrame(sampler.context.prior.sample(10))
    sampler.samples["luminosity_distance_max"] = np.float32(d_max)
    sampler.samples["log_luminosity_distance_max"] = np.float32(np.log(d_max))
    sampler.samples["log_prob"] = 0.0
    result = sampler.to_result()
    assert "luminosity_distance_max" not in result.samples
    assert "log_luminosity_distance_max" not in result.samples
    assert "luminosity_distance" in result.samples
    assert result.settings["fixed_context_parameters"] == _pin(d_max)
    assert "log_luminosity_distance_max" in sampler.samples


def test_from_model_with_the_bound_and_its_logarithm_as_context(d_max=1000.0):
    """A model may condition on the bound and on its logarithm: one pin serves both."""
    metadata = copy.deepcopy(_METADATA)
    data_settings = metadata["train_settings"]["data"]
    data_settings["context_parameters"].append("luminosity_distance_max")
    for k in ("mean", "std"):
        data_settings["standardization"][k]["luminosity_distance_max"] = 1.0
    model = _StubModel()
    model.metadata = model.base_metadata = metadata
    sampler = GWComposedSampler.from_model(model, _event_data(), None, _pin(d_max))
    assert set(sampler.composer.steps[0].values) == {
        "luminosity_distance_max",
        "log_luminosity_distance_max",
    }


def test_from_model_rejects_bound_outside_trained_range(d_max=30000.0):
    with pytest.raises(ValueError, match="outside the trained range"):
        GWComposedSampler.from_model(_StubModel(), _event_data(), None, _pin(d_max))


def test_from_model_refuses_a_distance_prior_conditioning_block():
    metadata = copy.deepcopy(_METADATA)
    metadata["train_settings"]["data"]["distance_prior_conditioning"] = {}
    model = _StubModel()
    model.metadata = model.base_metadata = metadata
    with pytest.raises(ValueError, match="distance_prior_conditioning"):
        GWComposedSampler.from_model(model, _event_data(), None, _pin(1000.0))


def _result(d_max=2000.0, n=50):
    """A Result of a network conditioned on the bound, pinned at d_max. Its settings
    are the metadata of the sampler context, which record the pin, and its samples are
    drawn from the prior of the analysis."""
    random.seed(0)
    sampler = GWComposedSampler.from_model(
        _StubModel(), _event_data(), None, _pin(d_max)
    )
    samples = pd.DataFrame(sampler.context.prior.sample(n))
    samples["log_prob"] = 0.0
    return Result(
        dictionary={
            "samples": samples,
            "context": _event_data(),
            "event_metadata": {},
            "settings": copy.deepcopy(sampler.context.model_metadata),
        }
    )


def test_result_prior_is_the_training_prior_at_the_pinned_bound(tmp_path):
    result = _result(d_max=2000.0)
    result.to_file(tmp_path / "result.hdf5")
    for r in (result, Result(file_name=tmp_path / "result.hdf5")):
        prior = r.prior["luminosity_distance"]
        assert isinstance(prior, WithLogUniformFraction)
        assert prior.log_uniform_fraction == 0.1
        assert prior.maximum == 2000.0
        assert "luminosity_distance_max" not in r.prior
        assert np.all(np.isfinite(r._log_prior()))
    assert "luminosity_distance" in result.parameter_subset(["chirp_mass"]).prior


def test_prior_update_replaces_the_truncated_distance_prior(tmp_path):
    """A stated target is not truncated at the pinned bound, also after a reload."""
    result = _result(d_max=2000.0)
    result.update_prior(
        {
            "luminosity_distance": "bilby.gw.prior.UniformComovingVolume("
            "minimum=100.0, maximum=20000.0, name='luminosity_distance')"
        }
    )
    result.to_file(tmp_path / "result.hdf5")
    for r in (result, Result(file_name=tmp_path / "result.hdf5")):
        prior = r.prior["luminosity_distance"]
        assert not isinstance(prior, WithLogUniformFraction)
        assert prior.maximum == 20000.0


# ---------------------------------------------------------------------------
# dingo_pipe
# ---------------------------------------------------------------------------


def test_injection_prior_is_the_prior_at_the_pinned_bound():
    prior = Injection.from_posterior_model_metadata(_METADATA, _pin(2000.0)).prior
    assert "luminosity_distance_max" not in prior
    assert np.isclose(prior["luminosity_distance"].maximum, 2000.0)
    with pytest.raises(ValueError, match="pin luminosity_distance_max"):
        Injection.from_posterior_model_metadata(_METADATA)


def _completed_args(tmp_path, monkeypatch, pins=None):
    """Complete the INI arguments from a stub model, as dingo_pipe does."""
    import dingo.pipe.main as pipe_main
    from dingo.pipe.parser import create_parser

    monkeypatch.setattr(
        pipe_main, "build_model_from_kwargs", lambda **kwargs: _StubModel()
    )
    ini = tmp_path / "test.ini"
    lines = ["model = model.pt", "detectors = [H1]"]
    if pins is not None:
        lines.append(f"fixed-context-parameters = {pins}")
    ini.write_text("\n".join(lines) + "\n")
    args, _ = parse_args([str(ini)], create_parser(top_level=False))
    pipe_main.fill_in_arguments_from_model(args)
    return args


def test_dingo_pipe_requires_the_bound_pinned_in_the_trained_range(
    tmp_path, monkeypatch
):
    with pytest.raises(ValueError, match="pin luminosity_distance_max"):
        _completed_args(tmp_path, monkeypatch)
    pins = "{luminosity_distance_max: 3e4}"
    with pytest.raises(ValueError, match="outside the trained range"):
        _completed_args(tmp_path, monkeypatch, pins)


def test_dingo_pipe_completes_the_prior_at_the_pinned_bound(tmp_path, monkeypatch):
    pins = "{luminosity_distance_max: 2000.0}"
    args = _completed_args(tmp_path, monkeypatch, pins)
    prior = PriorDict(convert_prior_string_input(args.prior_dict))
    assert "luminosity_distance_max" not in prior
    distance = prior["luminosity_distance"]
    assert isinstance(distance, WithLogUniformFraction)
    reference = _result(d_max=2000.0).prior["luminosity_distance"]
    assert distance.maximum == reference.maximum
    d = np.geomspace(D_MIN, 2000.0, 1000)
    assert np.allclose(distance.prob(d), reference.prob(d), rtol=1e-12)
