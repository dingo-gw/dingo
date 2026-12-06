"""Builder-to-loss check of the transformer training path.

Everything the training pipeline does before the first gradient step, on a fabricated
dataset: set_train_transforms with a full tokenization block, model autocompletion
from a sample, model construction, and one loss/backward pass, for both the
normalizing-flow and the flow-matching posterior model, with and without a context
parameter. The detector list is deliberately not in H1, L1, V1 order so that
list-position indexing is exercised. Tokenization combined with GNPE must be refused
up front.
"""

import copy

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from bilby.core.utils import random as bilby_random

from dingo.core.posterior_models.build_model import (
    autocomplete_model_kwargs,
    build_model_from_kwargs,
)
from dingo.gw.dataset.waveform_dataset import WaveformDataset
from dingo.gw.training.train_builders import (
    build_svd_for_embedding_network,
    set_train_transforms,
)

DETECTORS = ["V1", "H1"]
DOMAIN = {
    "type": "UniformFrequencyDomain",
    "f_min": 20.0,
    "f_max": 64.0,
    "delta_f": 0.25,
}
TOKEN_SIZE = 16  # 177 bins in band -> 12 tokens per detector, last one zero-padded

DATA_SETTINGS = {
    "detectors": DETECTORS,
    "extrinsic_prior": {
        "dec": -1.21,
        "ra": 1.68,
        "geocent_time": 0.0,
        "psi": 0.0,
        "luminosity_distance": 439.0,
    },
    "ref_time": 1126259462.391,
    "inference_parameters": ["chirp_mass", "mass_ratio"],
    "tokenization": {
        "token_size": TOKEN_SIZE,
        "mask_detectors": {
            "p_num_masked": [0.5, 0.5],
            "p_detector": {"V1": 0.7, "H1": 0.3},
        },
        "mask_frequency_range": {
            "p_mask": 0.3,
            "f_min_upper": 30.0,
            "f_max_lower": 50.0,
            "p_lower_upper_both": [0.4, 0.4, 0.2],
            "p_same_all_detectors": 0.7,
        },
        "mask_frequency_notches": {"p_per_detector": 0.3, "max_width": 5.0},
        "mask_random_tokens": {"p_mask": 0.2, "max_num_tokens": 4},
    },
}

MODEL_SETTINGS = {
    "posterior_model_type": "normalizing_flow",
    "posterior_kwargs": {
        "num_flow_steps": 2,
        "base_transform_kwargs": {
            "hidden_dim": 16,
            "num_transform_blocks": 1,
            "activation": "elu",
            "norm": "LayerNorm",
            "dropout_probability": 0.0,
            "num_bins": 4,
            "base_transform_type": "rq-coupling",
        },
    },
    "embedding_type": "transformer",
    "embedding_kwargs": {
        "tokenizer_kwargs": {
            "hidden_dims": [32],
            "activation": "elu",
            "norm": "LayerNorm",
        },
        "transformer_kwargs": {
            "d_model": 32,
            "dim_feedforward": 64,
            "nhead": 4,
            "dropout": 0.0,
            "num_layers": 1,
            "norm_first": True,
        },
        "pooling": "cls",
        "final_net_kwargs": {"output_dim": 16},
    },
}
FMPE_POSTERIOR_KWARGS = {
    "activation": "elu",
    "norm": None,
    "hidden_dims": [32, 32],
    "dropout": 0.0,
    "sigma_min": 0.001,
    "time_prior_exponent": 1,
    "theta_with_glu": True,
    "context_with_glu": False,
}


def _toy_waveform_dataset(num_samples=8):
    """In-memory dataset with random polarizations on the full grid [0, f_max]."""
    rng = np.random.default_rng(0)
    num_bins = int(DOMAIN["f_max"] / DOMAIN["delta_f"]) + 1
    polarizations = {
        k: 1e-22
        * (
            rng.standard_normal((num_samples, num_bins))
            + 1j * rng.standard_normal((num_samples, num_bins))
        )
        for k in ("h_plus", "h_cross")
    }
    parameters = pd.DataFrame(
        {
            "chirp_mass": rng.uniform(20.0, 40.0, num_samples),
            "mass_ratio": rng.uniform(0.5, 1.0, num_samples),
            "luminosity_distance": 439.0,
            "geocent_time": 0.0,
        }
    )
    return WaveformDataset(
        dictionary={
            "settings": {"domain": DOMAIN},
            "parameters": parameters,
            "polarizations": polarizations,
        },
        precision="single",
    )


def _toy_asd_file(path):
    """ASD dataset for DETECTORS (plus an unused L1) on a grid covering DOMAIN."""
    freqs = np.arange(0.0, DOMAIN["f_max"] + DOMAIN["delta_f"] / 2, DOMAIN["delta_f"])
    with h5py.File(path, "w") as f:
        asds, gps = f.create_group("asds"), f.create_group("gps_times")
        for ifo, n in {"V1": 3, "H1": 4, "L1": 2}.items():
            asds.create_dataset(ifo, data=np.full((n, len(freqs)), 1e-23))
            gps[ifo] = np.arange(n)
        f.attrs["settings"] = str({"domain_dict": DOMAIN})
    return str(path)


@pytest.mark.parametrize("with_context", [False, True])
@pytest.mark.parametrize("posterior_model_type", ["normalizing_flow", "flow_matching"])
def test_transformer_training_path_builder_to_loss(
    tmp_path, posterior_model_type, with_context
):
    np.random.seed(0)
    torch.manual_seed(0)
    wfd = _toy_waveform_dataset()
    model_settings = copy.deepcopy(MODEL_SETTINGS)
    model_settings["posterior_model_type"] = posterior_model_type
    if posterior_model_type == "flow_matching":
        model_settings["posterior_kwargs"] = dict(FMPE_POSTERIOR_KWARGS)
    data_settings = copy.deepcopy(DATA_SETTINGS)
    if with_context:
        # Condition on the (sampled) luminosity distance.
        data_settings["extrinsic_prior"][
            "luminosity_distance"
        ] = "bilby.core.prior.Uniform(minimum=100.0, maximum=1000.0)"
        data_settings["context_parameters"] = ["luminosity_distance"]
    train_settings = {
        "data": {"waveform_dataset_path": None, **data_settings},
        "model": model_settings,
        "training": {
            "stage_0": {"asd_dataset_path": _toy_asd_file(tmp_path / "asds.hdf5")}
        },
    }
    set_train_transforms(
        wfd,
        train_settings["data"],
        train_settings["training"]["stage_0"]["asd_dataset_path"],
    )

    theta, waveform, position, token_mask, *context = wfd[0]
    assert [c.shape for c in context] == ([(1,)] if with_context else [])
    num_tokens_per_detector = wfd.domain.frequency_mask_length // TOKEN_SIZE + 1
    assert waveform.shape == (len(DETECTORS) * num_tokens_per_detector, 3 * TOKEN_SIZE)
    assert position.shape == (len(DETECTORS) * num_tokens_per_detector, 3)
    assert token_mask.shape == (len(DETECTORS) * num_tokens_per_detector,)
    assert token_mask.dtype == bool
    # Detector index = position in the training list, blocks in list order.
    expected = np.repeat(np.arange(len(DETECTORS)), num_tokens_per_detector)
    assert np.array_equal(position[:, 2], expected)

    autocomplete_model_kwargs(train_settings["model"], wfd[0])
    assert train_settings["model"].get("num_context_parameters", 0) == len(context)
    assert train_settings["model"]["posterior_kwargs"]["context_dim"] == 16 + len(
        context
    )
    tokenizer_kwargs = train_settings["model"]["embedding_kwargs"]["tokenizer_kwargs"]
    assert tokenizer_kwargs["position_category_sizes"] == [len(DETECTORS)]
    assert tokenizer_kwargs["position_continuous_dim"] == 2
    assert tokenizer_kwargs["input_dim"] == 3 * TOKEN_SIZE

    pm = build_model_from_kwargs(
        settings={"dataset_settings": wfd.settings, "train_settings": train_settings},
        device="cpu",
    )
    data = next(iter(torch.utils.data.DataLoader(wfd, batch_size=4)))
    loss = pm.loss(data[0], *data[1:])
    loss.backward()
    assert torch.isfinite(loss)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in pm.network.parameters()
    )

    # Inference entry point: one event's (waveform, position, token_mask) context.
    pm.network.eval()
    with torch.no_grad():
        samples, log_prob = pm.sample_and_log_prob(
            *[c[:1] for c in data[1:]], num_samples=3
        )
    assert samples.shape == (1, 3, len(DATA_SETTINGS["inference_parameters"]))
    assert log_prob.shape == (1, 3)
    assert torch.isfinite(log_prob).all()

    if with_context:
        # The context parameter reaches the flow: shifting it changes the density.
        with torch.no_grad():
            log_prob = pm.log_prob(data[0], *data[1:])
            shifted = pm.log_prob(data[0], *data[1:-1], data[-1] + 1.0)
        assert not torch.allclose(log_prob, shifted)


def test_normalize_position_runs_after_masking(tmp_path):
    """With normalize_position the sample's positions are in [0, 1] (up to the padded
    last token) while the masks, drawn in Hz, still apply."""
    np.random.seed(0)
    wfd = _toy_waveform_dataset()
    data_settings = copy.deepcopy(DATA_SETTINGS)
    data_settings["tokenization"]["normalize_position"] = True
    data_settings["tokenization"]["mask_frequency_range"]["p_mask"] = 1.0
    set_train_transforms(
        wfd,
        {"waveform_dataset_path": None, **data_settings},
        _toy_asd_file(tmp_path / "asds.hdf5"),
    )
    _, _, position, token_mask = wfd[0]
    assert position[:, 0].min() == 0.0
    assert 1.0 <= position[:, 1].max() < 1.0 + TOKEN_SIZE * DOMAIN["delta_f"] / 44.0
    assert np.array_equal(position[:, 2], np.repeat([0, 1], len(position) // 2))
    assert token_mask.any() and not token_mask.all()


@pytest.mark.parametrize("setting", [None, False])
def test_normalize_position_default_is_recorded(tmp_path, setting):
    """An absent normalize_position resolves to True and is written back into the
    settings, so the saved network records it; an explicit False is kept and leaves
    the positions in Hz."""
    wfd = _toy_waveform_dataset()
    data_settings = copy.deepcopy(DATA_SETTINGS)
    data_settings["tokenization"].pop("normalize_position", None)
    if setting is not None:
        data_settings["tokenization"]["normalize_position"] = setting
    set_train_transforms(
        wfd,
        {"waveform_dataset_path": None, **data_settings},
        _toy_asd_file(tmp_path / "asds.hdf5"),
    )
    _, _, position, _ = wfd[0]
    if setting is None:
        assert data_settings["tokenization"]["normalize_position"] is True
        assert position[:, 0].min() == 0.0
    else:
        assert data_settings["tokenization"]["normalize_position"] is False
        assert position[:, 0].min() == DOMAIN["f_min"]


def test_tokenization_with_gnpe_is_refused(tmp_path):
    data_settings = {
        "waveform_dataset_path": None,
        **DATA_SETTINGS,
        "gnpe_time_shifts": {
            "kernel": "bilby.core.prior.Uniform(minimum=-0.001, maximum=0.001)",
            "exact_equiv": True,
        },
    }
    with pytest.raises(NotImplementedError, match="GNPE"):
        set_train_transforms(
            _toy_waveform_dataset(),
            data_settings,
            _toy_asd_file(tmp_path / "asds.hdf5"),
        )


def test_tokenization_with_cropping_is_refused(tmp_path):
    # Variable frequency ranges for a tokenized network come from token masking;
    # bin cropping would train an input pattern inference never produces.
    data_settings = {
        "waveform_dataset_path": None,
        **DATA_SETTINGS,
        "random_strain_cropping": {"cropping_probability": 0.5, "f_min_upper": 60.0},
    }
    with pytest.raises(ValueError, match="random_strain_cropping"):
        set_train_transforms(
            _toy_waveform_dataset(),
            data_settings,
            _toy_asd_file(tmp_path / "asds.hdf5"),
        )


def _distance_bound_settings():
    """Data settings of a network conditioned on the upper bound of its distance prior."""
    data_settings = {"waveform_dataset_path": None, **copy.deepcopy(DATA_SETTINGS)}
    data_settings["extrinsic_prior"][
        "luminosity_distance_max"
    ] = "bilby.core.prior.LogUniform(minimum=50.0, maximum=5000.0)"
    data_settings["extrinsic_prior"]["luminosity_distance"] = (
        "dingo.gw.prior.WithLogUniformFraction(base=bilby.gw.prior."
        "UniformComovingVolume(minimum=10.0, maximum=luminosity_distance_max, "
        "name='luminosity_distance'), log_uniform_fraction=0.1)"
    )
    data_settings["inference_parameters"] = ["chirp_mass", "luminosity_distance"]
    data_settings["context_parameters"] = ["log_luminosity_distance_max"]
    return data_settings


def test_distance_bound_conditioning(tmp_path):
    """The extrinsic prior draws the bound and then the distance below it. The network
    conditions on the bound's logarithm, and both are standardized on the joint draw."""
    bilby_random.seed(0)
    wfd = _toy_waveform_dataset(num_samples=200)
    data_settings = _distance_bound_settings()
    extrinsic_prior = copy.deepcopy(data_settings["extrinsic_prior"])
    set_train_transforms(wfd, data_settings, _toy_asd_file(tmp_path / "asds.hdf5"))

    assert data_settings["extrinsic_prior"] == extrinsic_prior
    assert data_settings["context_parameters"] == ["log_luminosity_distance_max"]
    mean, std = (data_settings["standardization"][k] for k in ("mean", "std"))
    # The mean of the distance prior on its widest support is about 3.4 Gpc.
    assert mean["luminosity_distance"] < 2000.0
    # The logarithm of a log-uniform bound is uniform on [ln 50, ln 5000].
    assert np.isclose(
        mean["log_luminosity_distance_max"], np.log(50 * 5000) / 2, atol=0.3
    )
    assert np.isclose(
        std["log_luminosity_distance_max"], np.log(100) / 12**0.5, atol=0.2
    )

    rows = [wfd[i] for i in range(len(wfd))]
    theta = np.array([row[0] for row in rows])
    context = np.array([row[-1] for row in rows])
    assert context.shape == (200, 1)
    bound = np.exp(
        context[:, 0] * std["log_luminosity_distance_max"]
        + mean["log_luminosity_distance_max"]
    )
    distance = theta[:, 1] * std["luminosity_distance"] + mean["luminosity_distance"]
    assert bound.min() > 49.0 and bound.max() < 5010.0
    assert np.all(distance <= bound * (1 + 1e-4))


def test_distance_bound_requires_its_context_parameter(tmp_path):
    data_settings = _distance_bound_settings()
    del data_settings["context_parameters"]
    with pytest.raises(ValueError, match="or log_luminosity_distance_max"):
        set_train_transforms(
            _toy_waveform_dataset(),
            data_settings,
            _toy_asd_file(tmp_path / "asds.hdf5"),
        )


@pytest.mark.parametrize(
    "context_parameters", [["luminosity_distance_max"], ["log_luminosity_distance_max"]]
)
def test_distance_bound_is_conditioned_on_directly_or_through_its_logarithm(
    tmp_path, context_parameters
):
    data_settings = _distance_bound_settings()
    data_settings["context_parameters"] = context_parameters
    wfd = _toy_waveform_dataset(num_samples=20)
    set_train_transforms(wfd, data_settings, _toy_asd_file(tmp_path / "asds.hdf5"))
    assert wfd[0][-1].shape == (1,)


def test_context_parameters_must_be_produced(tmp_path):
    data_settings = _distance_bound_settings()
    data_settings["context_parameters"].append("log_foo")
    with pytest.raises(ValueError, match=r"\['log_foo'\] are not produced"):
        set_train_transforms(
            _toy_waveform_dataset(),
            data_settings,
            _toy_asd_file(tmp_path / "asds.hdf5"),
        )


def test_distance_prior_conditioning_block_is_refused(tmp_path):
    data_settings = _distance_bound_settings()
    data_settings["distance_prior_conditioning"] = {"log_uniform_fraction": 0.1}
    with pytest.raises(ValueError, match="distance_prior_conditioning"):
        set_train_transforms(
            _toy_waveform_dataset(),
            data_settings,
            _toy_asd_file(tmp_path / "asds.hdf5"),
        )


def test_distance_bound_with_gnpe_is_refused(tmp_path):
    data_settings = _distance_bound_settings()
    del data_settings["tokenization"]
    data_settings["gnpe_time_shifts"] = {
        "kernel": "bilby.core.prior.Uniform(minimum=-0.001, maximum=0.001)",
        "exact_equiv": True,
    }
    with pytest.raises(NotImplementedError, match="gnpe_time_shifts"):
        set_train_transforms(
            _toy_waveform_dataset(),
            data_settings,
            _toy_asd_file(tmp_path / "asds.hdf5"),
        )


def test_svd_builder_with_distance_bound(tmp_path):
    """The SVD is built at a fixed distance, which the bound then does not truncate.
    The caller's settings are unchanged."""
    data_settings = _distance_bound_settings()
    del data_settings["tokenization"]
    before = copy.deepcopy(data_settings)
    V_list = build_svd_for_embedding_network(
        _toy_waveform_dataset(num_samples=64),
        data_settings,
        _toy_asd_file(tmp_path / "asds.hdf5"),
        size=8,
        num_training_samples=48,
        num_validation_samples=16,
        batch_size=16,
    )
    assert [V.shape[1] for V in V_list] == [8, 8]
    assert data_settings == before


def test_chirp_prior_conditioning_training_transforms(tmp_path):
    """`chirp_prior_conditioning` heterodynes the polarizations at the proxy chirp mass, adds the
    proxy as a context parameter with `delta_chirp_mass` standardized, and stays in
    the chain that builds the embedding-network SVD."""
    from dingo.gw.training.train_builders import build_svd_for_embedding_network
    from dingo.gw.transforms import (
        ChirpPriorConditioning,
        RepackageStrainsAndASDS,
        SelectStandardizeRepackageParameters,
        UnpackDict,
        factor_fiducial_waveform,
    )

    data_settings = {k: v for k, v in DATA_SETTINGS.items() if k != "tokenization"} | {
        "inference_parameters": ["delta_chirp_mass", "mass_ratio"],
        "chirp_prior_conditioning": {
            "kernel": {
                "chirp_mass": "bilby.core.prior.Uniform(minimum=-0.01, maximum=0.01)"
            },
            "order": 0,
        },
        "zero_noise": True,
    }
    asd_file = _toy_asd_file(tmp_path / "asds.hdf5")
    wfd = _toy_waveform_dataset()

    set_train_transforms(wfd, data_settings, asd_file)
    assert data_settings["context_parameters"] == ["chirp_mass_proxy"]
    std = data_settings["standardization"]["std"]
    assert set(std) == {"delta_chirp_mass", "mass_ratio", "chirp_mass_proxy"}
    assert 0 < std["delta_chirp_mass"] < 0.01
    # UnpackDict yields [inference_parameters, waveform, context_parameters].
    theta, strain, context = wfd[0]
    assert theta.shape == (2,)
    assert strain.shape[:2] == (len(DETECTORS), 3)
    assert context.shape == (1,)

    # The strain equals the un-heterodyned chain's strain, heterodyned at the proxy
    # (noise is off, and the extrinsic parameters are fixed).
    keep = [RepackageStrainsAndASDS, SelectStandardizeRepackageParameters, UnpackDict]
    set_train_transforms(wfd, data_settings, asd_file, omit_transforms=keep)
    with_chirp = wfd[0]
    set_train_transforms(
        wfd, data_settings, asd_file, omit_transforms=keep + [ChirpPriorConditioning]
    )
    without_chirp = wfd[0]
    proxy = with_chirp["extrinsic_parameters"]["chirp_mass_proxy"]
    assert abs(proxy - with_chirp["parameters"]["chirp_mass"]) <= 0.01
    np.testing.assert_allclose(
        with_chirp["extrinsic_parameters"]["delta_chirp_mass"],
        with_chirp["parameters"]["chirp_mass"] - proxy,
    )
    for ifo in DETECTORS:
        expected = factor_fiducial_waveform(
            without_chirp["waveform"][ifo], wfd.domain, proxy
        )
        np.testing.assert_allclose(with_chirp["waveform"][ifo], expected, rtol=1e-4)

    # The embedding-network SVD is built on heterodyned waveforms.
    V_rb_list = build_svd_for_embedding_network(
        wfd,
        data_settings,
        asd_file,
        size=2,
        num_training_samples=4,
        num_validation_samples=2,
        batch_size=4,
    )
    assert any(isinstance(t, ChirpPriorConditioning) for t in wfd.transform.transforms)
    assert [V.shape for V in V_rb_list] == [
        (len(wfd.domain) - wfd.domain.min_idx, 2)
    ] * len(DETECTORS)
