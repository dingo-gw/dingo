"""Tiny untrained Dingo networks, a flat PSD, and fixed strain for the Asimov test.

The checkpoints come from Dingo's own training preparation (dataset, ASD dataset,
SVD, standardization, model kwargs), so their metadata matches a real training run.
Nothing is trained: see model.yaml for why samples are effectively predetermined.
"""

import copy
from pathlib import Path

import numpy as np
import torch

from dingo.gw.dataset import generate_dataset
from dingo.gw.domains import build_domain
from dingo.gw.noise.asd_dataset import ASDDataset
from dingo.gw.training.train_pipeline import prepare_training_new

PSD_VALUE = 1e-46
STRAIN_PADDING = 8.0


def create_model_checkpoints(
    event: dict, settings: dict, directory: Path
) -> dict[str, str]:
    """Build and save the transformer, GNPE init, and GNPE networks, plus a copy
    of the transformer and GNPE networks whose metadata cannot meet the requested
    detector bands."""
    wfd_path = directory / "waveform_dataset.hdf5"
    generate_dataset(settings["dataset_settings"], num_processes=1).to_file(wfd_path)
    base_domain = build_domain(settings["dataset_settings"]["domain"]).base_domain
    asd_path = directory / "asd_dataset.hdf5"
    asd = np.full(len(base_domain), np.sqrt(PSD_VALUE))
    ASDDataset(
        dictionary={
            "asds": {ifo: asd[None] for ifo in event["interferometers"]},
            "gps_times": {ifo: np.array([0]) for ifo in event["interferometers"]},
            "settings": {"domain_dict": base_domain.domain_dict},
        }
    ).to_file(asd_path)

    checkpoints = {}
    for name in ("transformer", "init", "gnpe"):
        train_settings = build_train_settings(name, event, settings)
        train_settings["data"]["waveform_dataset_path"] = str(wfd_path)
        train_settings["training"]["stage_0"]["asd_dataset_path"] = str(asd_path)
        model, _ = prepare_training_new(
            train_settings, str(directory), {"device": "cpu", "num_workers": 0}
        )
        path = directory / f"{name}.pt"
        model.save_model(str(path), save_training_info=False)
        checkpoints[name] = str(path)
        if name != "init":
            # Network selection reads only the metadata of rejected candidates.
            checkpoint = torch.load(path, weights_only=False)
            data = checkpoint["metadata"]["train_settings"]["data"]
            data.pop("random_strain_cropping", None)
            data.pop("tokenization", None)
            path = directory / f"{name}-incompatible.pt"
            torch.save(checkpoint, path)
            checkpoints[f"{name}-incompatible"] = str(path)
    return checkpoints


def build_train_settings(name: str, event: dict, settings: dict) -> dict:
    """Return train settings for one network, with a tiny embedding of its type.

    The transformer masks tokens and the ResNets crop strain, so both support
    detector-specific frequency bounds.
    """
    train_settings = copy.deepcopy(settings["train_settings"])
    data = train_settings["data"]
    data.update(detectors=event["interferometers"], ref_time=event["event time"])
    embedding_type = "transformer" if name == "transformer" else "resnet"
    train_settings["model"].update(
        embedding_type=embedding_type,
        embedding_kwargs=copy.deepcopy(settings["embedding"][embedding_type]),
    )
    if name == "transformer":
        data["tokenization"] = {
            "token_size": 16,
            "normalize_position": True,
            "mask_frequency_range": {
                "p_mask": 0.5,
                "f_min_upper": 32.0,
                "f_max_lower": 80.0,
                "p_lower_upper_both": [0.4, 0.4, 0.2],
                "p_same_all_detectors": 0.5,
            },
        }
        return train_settings

    data["random_strain_cropping"] = {
        "cropping_probability": 0.5,
        "f_min_upper": 32.0,
        "f_max_lower": 80.0,
        "independent_detectors": True,
    }
    if name == "init":
        # The first GNPE step infers detector arrival times.
        data["inference_parameters"] = [f"{ifo}_time" for ifo in data["detectors"]]
    else:
        data["gnpe_time_shifts"] = {
            "kernel": "bilby.core.prior.Uniform(minimum=-0.1, maximum=0.1)",
            "exact_equiv": True,
        }
    return train_settings


def write_noise_psd(settings: dict, path: Path) -> str:
    """Write a flat PSD on the networks' base frequency grid."""
    domain = build_domain(settings["dataset_settings"]["domain"]).base_domain
    np.savetxt(path, np.column_stack((domain(), np.full(len(domain), PSD_VALUE))))
    return str(path)


def write_strain(event: dict, sampling_frequency: float, directory: Path) -> dict:
    """Write seeded white noise matching the flat PSD, as time/strain text files
    that bilby_pipe reads through data-dict, covering the analysis segment."""
    rng = np.random.default_rng(42)
    times = np.arange(
        event["event time"] - STRAIN_PADDING,
        event["event time"] + STRAIN_PADDING,
        1 / sampling_frequency,
    )
    sigma = np.sqrt(PSD_VALUE * sampling_frequency / 2)
    paths = {}
    for ifo in event["interferometers"]:
        paths[ifo] = str(directory / f"{ifo}_strain.txt")
        strain = rng.normal(scale=sigma, size=len(times))
        np.savetxt(paths[ifo], np.column_stack((times, strain)))
    return paths
