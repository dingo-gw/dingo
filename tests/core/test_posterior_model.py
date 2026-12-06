import copy
import pytest
import types
import os
from os.path import join
import numpy as np
import torch
from dingo.core.nn.transformer import TransformerModel
from dingo.core.posterior_models.build_model import build_model_from_kwargs
from dingo.core.posterior_models.normalizing_flow import NormalizingFlowPosteriorModel
from dingo.core.utils import torchutils


@pytest.fixture()
def data_setup_pm_1():
    d = types.SimpleNamespace()

    tmp_dir = "./tmp_files"
    os.makedirs(tmp_dir, exist_ok=True)
    d.model_filename = join(tmp_dir, "model.pt")

    d.posterior_kwargs = {
        "input_dim": 4,
        "context_dim": 10,
        "num_flow_steps": 5,
        "base_transform_kwargs": {
            "hidden_dim": 64,
            "num_transform_blocks": 2,
            "activation": "elu",
            "dropout_probability": 0.0,
            "norm": "BatchNorm",
            "num_bins": 8,
            "base_transform_type": "rq-coupling",
        },
    }
    d.embedding_kwargs = {
        "input_dims": (2, 3, 20),
        # 'n_rb': 10,
        "svd": {"size": 10},
        "V_rb_list": None,
        "output_dim": 8,
        "hidden_dims": [32, 16, 8],
        "activation": "elu",
        "dropout": 0.0,
        "norm": "BatchNorm",
    }

    d.model_kwargs = {
        "posterior_model_type": "normalizing_flow",
        "posterior_kwargs": d.posterior_kwargs,
        "embedding_kwargs": d.embedding_kwargs,
        "num_context_parameters": 2,
    }

    d.metadata = {"train_settings": {"model": d.model_kwargs}}

    return d


@pytest.fixture()
def data_setup_optimizer_scheduler():
    d = types.SimpleNamespace()

    d.adam_kwargs = {
        "type": "adam",
        "lr": 0.0001,
    }
    d.sgd_kwargs = {
        "type": "sgd",
        "lr": 0.0001,
        "momentum": 0.9,
    }

    d.step_kwargs = {"type": "step", "step_size": 3, "gamma": 0.5}
    d.cosine_kwargs = {
        "type": "cosine",
        "T_max": 10,
    }
    d.rop_kwargs = {
        "type": "reduce_on_plateau",
        "factor": 0.5,
        "patience": 3,
    }

    d.epochs = range(1, 10 + 1)
    d.losses = [-1, -2, -3, -2, -2, -2, -2, -7, -8, -9]
    d.rop_factors = [1, 1, 1, 1, 1, 1, 1, 0.5, 0.5, 0.5]
    d.cosine_factors = (1 + np.cos(np.linspace(0, np.pi, 11))[:-1]) / 2
    d.step_factors = [
        0.5**0,
        0.5**0,
        0.5**0,
        0.5**1,
        0.5**1,
        0.5**1,
        0.5**2,
        0.5**2,
        0.5**2,
        0.5**3,
    ]

    return d


def test_pm_saving_and_loading_basic(data_setup_pm_1):
    """
    Test the most basic functionality of initializing, saving and loading a
    model. Two models built with identical hyperparameters should have the
    same architecture (names and shapes of parameters), but they should be
    initialized differently. A model loaded from a saved file should have the
    exact same parameter data as the original model.
    """
    d = data_setup_pm_1

    # initialize model and save it
    pm_0 = NormalizingFlowPosteriorModel(metadata=d.metadata, device="cpu")
    pm_0.save_model(d.model_filename)

    # load saved model
    pm_1 = NormalizingFlowPosteriorModel(model_filename=d.model_filename, device="cpu")

    # build a model with identical kwargs
    pm_2 = NormalizingFlowPosteriorModel(metadata=d.metadata, device="cpu")

    # check that module names are identical in saved and loaded model
    module_names_0 = [name for name, param in pm_0.network.named_parameters()]
    module_names_1 = [name for name, param in pm_1.network.named_parameters()]
    module_names_2 = [name for name, param in pm_2.network.named_parameters()]
    assert (
        module_names_0 == module_names_1 == module_names_2
    ), "Models have different module names."

    # check that number of parameters are identical in saved and loaded model
    num_params_0 = torchutils.get_number_of_model_parameters(pm_0.network)
    num_params_1 = torchutils.get_number_of_model_parameters(pm_1.network)
    num_params_2 = torchutils.get_number_of_model_parameters(pm_2.network)
    assert (
        num_params_0 == num_params_1 == num_params_2
    ), "Models have different number of parameters."

    # check that the weights of pm_0 and pm_1 are identical, but different
    # compared to pm_2
    for name, param_0, param_1, param_2 in zip(
        module_names_0,
        pm_0.network.parameters(),
        pm_1.network.parameters(),
        pm_2.network.parameters(),
    ):
        assert (
            param_0.data.shape == param_1.data.shape == param_2.data.shape
        ), "Models have different parameter shapes."
        assert torch.all(
            param_0.data == param_1.data
        ), "Saved and loaded model have different parameter data."
        if not torch.std(param_0) == 0:
            assert not torch.all(
                param_0.data == param_2.data
            ), "Model initialization does not seem to be random."


@pytest.mark.parametrize("posterior_model_type", ["normalizing_flow", "flow_matching"])
def test_pm_loads_checkpoint_with_context_in_embedding_net(
    data_setup_pm_1, tmp_path, posterior_model_type
):
    """
    Networks with context parameters were saved with the resnet embedding net wrapped
    in a ModuleMerger (`added_context`), which concatenated the context parameters;
    the posterior network now does this. A model saved in the old layout loads with
    identical outputs.
    """
    d = data_setup_pm_1
    model_kwargs = copy.deepcopy(d.model_kwargs)
    model_kwargs["posterior_model_type"] = posterior_model_type
    prefix = "embedding_net"
    if posterior_model_type == "flow_matching":
        prefix = "context_embedding_net"
        model_kwargs["posterior_kwargs"] = {
            "input_dim": 4,
            "context_dim": 10,
            "activation": "elu",
            "norm": None,
            "hidden_dims": [16, 16],
            "dropout": 0.0,
            "sigma_min": 0.001,
            "time_prior_exponent": 1,
            "theta_with_glu": True,
            "context_with_glu": False,
        }
    torch.manual_seed(0)
    pm = build_model_from_kwargs(
        settings={"train_settings": {"model": model_kwargs}}, device="cpu"
    )
    filename = str(tmp_path / "model.pt")
    pm.save_model(filename, save_training_info=False)

    # Rewrite the checkpoint in the old layout.
    saved = torch.load(filename, weights_only=False)
    saved["model_state_dict"] = {
        k.replace(f"{prefix}.", f"{prefix}.enets.0.", 1): v
        for k, v in saved["model_state_dict"].items()
    }
    for kwargs in (saved["model_kwargs"], saved["metadata"]["train_settings"]["model"]):
        kwargs.pop("num_context_parameters", None)  # the two may be the same dict
        kwargs["embedding_kwargs"]["added_context"] = True
    torch.save(saved, filename)

    pm_old = build_model_from_kwargs(filename=filename, device="cpu")
    assert pm_old.model_kwargs["num_context_parameters"] == 2
    assert "added_context" not in pm_old.model_kwargs["embedding_kwargs"]

    x = torch.rand(5, *d.embedding_kwargs["input_dims"])
    z = torch.randn(5, 2)
    theta = torch.randn(5, 4)
    inputs = (theta, x, z)
    if posterior_model_type == "flow_matching":
        inputs = (torch.rand(5),) + inputs
    pm.network.eval()
    pm_old.network.eval()
    with torch.no_grad():
        assert torch.equal(pm.network(*inputs), pm_old.network(*inputs))


def test_pm_scheduler(data_setup_pm_1, data_setup_optimizer_scheduler):
    """
    Test that the scheduler of PosteriorModel works as intended, also when
    saving and loading the model.
    """
    d = data_setup_pm_1
    e = data_setup_optimizer_scheduler

    # Test step scheduler
    optimizer_kwargs = e.adam_kwargs
    scheduler_kwargs = e.step_kwargs
    pm = NormalizingFlowPosteriorModel(metadata=d.metadata, device="cpu")
    pm.optimizer_kwargs = optimizer_kwargs
    pm.scheduler_kwargs = scheduler_kwargs
    pm.initialize_optimizer_and_scheduler()
    pm.optimizer.step()  # this is to suppress a pytorch warning
    factors = []
    for epoch, loss in zip(e.epochs, e.losses):
        if epoch == 5:
            pm.save_model(d.model_filename, save_training_info=True)
            pm = NormalizingFlowPosteriorModel(
                model_filename=d.model_filename, device="cpu"
            )
        lr = pm.optimizer.state_dict()["param_groups"][0]["lr"]
        factors.append(lr / pm.optimizer.defaults["lr"])
        torchutils.perform_scheduler_step(pm.scheduler, loss)
    assert factors == e.step_factors, "Scheduler does not load correctly."

    # Test reduce_on_plateau scheduler
    optimizer_kwargs = e.sgd_kwargs
    scheduler_kwargs = e.rop_kwargs
    pm = NormalizingFlowPosteriorModel(metadata=d.metadata, device="cpu")
    pm.optimizer_kwargs = optimizer_kwargs
    pm.scheduler_kwargs = scheduler_kwargs
    pm.initialize_optimizer_and_scheduler()
    pm.optimizer.step()  # this is to suppress a pytorch warning
    factors = []
    for epoch, loss in zip(e.epochs, e.losses):
        if epoch == 5:
            pm.save_model(d.model_filename, save_training_info=True)
            pm = NormalizingFlowPosteriorModel(
                model_filename=d.model_filename, device="cpu"
            )
        lr = pm.optimizer.state_dict()["param_groups"][0]["lr"]
        factors.append(lr / pm.optimizer.defaults["lr"])
        torchutils.perform_scheduler_step(pm.scheduler, loss)
    assert factors == e.rop_factors, "Scheduler does not load correctly."

    # Test cosine scheduler
    optimizer_kwargs = e.sgd_kwargs
    scheduler_kwargs = e.cosine_kwargs
    pm = NormalizingFlowPosteriorModel(metadata=d.metadata, device="cpu")
    pm.optimizer_kwargs = optimizer_kwargs
    pm.scheduler_kwargs = scheduler_kwargs
    pm.initialize_optimizer_and_scheduler()
    pm.optimizer.step()  # this is to suppress a pytorch warning
    factors = []
    for epoch, loss in zip(e.epochs, e.losses):
        if epoch == 5:
            pm.save_model(d.model_filename, save_training_info=True)
            pm = NormalizingFlowPosteriorModel(
                model_filename=d.model_filename, device="cpu"
            )
        lr = pm.optimizer.state_dict()["param_groups"][0]["lr"]
        factors.append(lr / pm.optimizer.defaults["lr"])
        torchutils.perform_scheduler_step(pm.scheduler, loss)
    assert np.allclose(factors, e.cosine_factors), "Scheduler does not load correctly."


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA not available"
            ),
        ),
    ],
)
def test_pm_loading_keeps_optimizer_step_on_cpu(data_setup_pm_1, tmp_path, device):
    """
    A model loaded with its training info must keep Adam's step counters on the
    CPU, as a new optimizer does, with their saved values. Step counters on the
    GPU cost one device sync per parameter in every optimizer step.
    """
    d = data_setup_pm_1
    pm = NormalizingFlowPosteriorModel(metadata=d.metadata, device=device)
    pm.optimizer_kwargs = {"type": "adam", "lr": 0.0001}
    pm.initialize_optimizer_and_scheduler()
    for p in pm.network.parameters():
        p.grad = torch.zeros_like(p)
    for _ in range(3):
        pm.optimizer.step()
    model_filename = str(tmp_path / "model.pt")
    pm.save_model(model_filename, save_training_info=True)

    pm = NormalizingFlowPosteriorModel(model_filename=model_filename, device=device)
    steps = [state["step"] for state in pm.optimizer.state.values()]
    assert len(steps) == len(list(pm.network.parameters()))
    assert all(step.device.type == "cpu" and step.item() == 3 for step in steps)


def test_legacy_batch_norm_setting_is_converted():
    """
    Checkpoints and settings from before the `norm` option carry a boolean
    `batch_norm` key; it must map to norm="BatchNorm"/None at any nesting level
    so that old networks are rebuilt with the same layers.
    """
    model_kwargs = {
        "posterior_model_type": "normalizing_flow",
        "posterior_kwargs": {
            "input_dim": 3,
            "context_dim": 5,
            "num_flow_steps": 2,
            "base_transform_kwargs": {
                "hidden_dim": 16,
                "num_transform_blocks": 2,
                "activation": "elu",
                "dropout_probability": 0.0,
                "batch_norm": "true",
                "num_bins": 4,
                "base_transform_type": "rq-coupling",
            },
        },
        "embedding_type": None,
        "embedding_kwargs": None,
    }
    pm = NormalizingFlowPosteriorModel(
        metadata={"train_settings": {"model": model_kwargs}}, device="cpu"
    )
    base_kwargs = pm.model_kwargs["posterior_kwargs"]["base_transform_kwargs"]
    assert "batch_norm" not in base_kwargs
    assert base_kwargs["norm"] == "BatchNorm"
    assert any(isinstance(m, torch.nn.BatchNorm1d) for m in pm.network.modules())

    base_kwargs["batch_norm"] = False
    del base_kwargs["norm"]
    pm = NormalizingFlowPosteriorModel(
        metadata={"train_settings": {"model": model_kwargs}}, device="cpu"
    )
    assert pm.model_kwargs["posterior_kwargs"]["base_transform_kwargs"]["norm"] is None
    assert not any(
        isinstance(m, (torch.nn.BatchNorm1d, torch.nn.LayerNorm))
        for m in pm.network.modules()
    )


def test_legacy_layer_norm_setting_is_converted():
    """
    Checkpoints from the dingo-t1 branch carry boolean `batch_norm` and
    `layer_norm` keys; they must map to norm="LayerNorm" so that the network
    is rebuilt with LayerNorm layers (stored under `layer_norm_layers`).
    """
    from dingo.core.utils.backward_compatibility import update_model_config

    model_kwargs = {
        "posterior_model_type": "normalizing_flow",
        "posterior_kwargs": {
            "input_dim": 3,
            "context_dim": 5,
            "num_flow_steps": 2,
            "base_transform_kwargs": {
                "hidden_dim": 16,
                "num_transform_blocks": 2,
                "activation": "elu",
                "dropout_probability": 0.0,
                "batch_norm": False,
                "layer_norm": True,
                "num_bins": 4,
                "base_transform_type": "rq-coupling",
            },
        },
        "embedding_type": None,
        "embedding_kwargs": None,
    }
    pm = NormalizingFlowPosteriorModel(
        metadata={"train_settings": {"model": model_kwargs}}, device="cpu"
    )
    base_kwargs = pm.model_kwargs["posterior_kwargs"]["base_transform_kwargs"]
    assert "batch_norm" not in base_kwargs and "layer_norm" not in base_kwargs
    assert base_kwargs["norm"] == "LayerNorm"
    assert any(isinstance(m, torch.nn.LayerNorm) for m in pm.network.modules())
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in pm.network.modules())
    assert any(".layer_norm_layers." in k for k in pm.network.state_dict())

    # Conversion is idempotent: a second call leaves the converted settings alone.
    converted = copy.deepcopy(pm.model_kwargs)
    update_model_config(converted)
    assert converted == pm.model_kwargs

    # Both flags set is contradictory and must be rejected.
    with pytest.raises(ValueError, match="both batch_norm and layer_norm"):
        update_model_config(
            {"embedding_kwargs": {"batch_norm": True, "layer_norm": True}}
        )


# ---------------------------------------------------------------------------
# NormalizingFlowPosteriorModel — embedding_type dispatch
# ---------------------------------------------------------------------------

_T_TOKENS = 6
_T_FEATURES = 12
_T_BLOCKS = 2
_T_PARAMS = 4
_T_CONTEXT = 8
_T_D_MODEL = 16


def _make_transformer_model_kwargs():
    return {
        "posterior_model_type": "normalizing_flow",
        "embedding_type": "transformer",
        "posterior_kwargs": {
            "input_dim": _T_PARAMS,
            "context_dim": _T_CONTEXT,
            "num_flow_steps": 5,
            "base_transform_kwargs": {
                "hidden_dim": 32,
                "num_transform_blocks": 2,
                "activation": "elu",
                "dropout_probability": 0.0,
                "norm": None,
                "num_bins": 4,
                "base_transform_type": "rq-coupling",
            },
        },
        "embedding_kwargs": {
            "tokenizer_kwargs": {
                "input_dim": _T_FEATURES,
                "position_continuous_dim": 2,
                "position_category_sizes": [_T_BLOCKS],
                "hidden_dims": [16],
                "activation": "elu",
                "norm": None,
            },
            "transformer_kwargs": {
                "d_model": _T_D_MODEL,
                "dim_feedforward": 32,
                "nhead": 4,
                "dropout": 0.0,
                "num_layers": 2,
                "norm_first": True,
            },
            "pooling": "cls",
            "final_net_kwargs": {
                "activation": "elu",
                "output_dim": _T_CONTEXT,
            },
        },
    }


def test_pm_initializes_with_embedding_type_transformer():
    """embedding_type: transformer builds a TransformerModel as the embedding net
    (and is filtered out before the network builder, which would reject it)."""
    model_kwargs = _make_transformer_model_kwargs()
    pm = NormalizingFlowPosteriorModel(
        metadata={"train_settings": {"model": model_kwargs}}, device="cpu"
    )
    assert isinstance(pm.network.embedding_net, TransformerModel)


def test_pm_initializes_with_explicit_embedding_type_resnet(data_setup_pm_1):
    """embedding_type: resnet is now explicit in settings; existing resnet path must
    still work unchanged."""
    d = data_setup_pm_1
    d.model_kwargs["embedding_type"] = "resnet"
    pm = NormalizingFlowPosteriorModel(metadata=d.metadata, device="cpu")
    assert pm.network is not None
    assert not isinstance(pm.network.embedding_net, TransformerModel)
