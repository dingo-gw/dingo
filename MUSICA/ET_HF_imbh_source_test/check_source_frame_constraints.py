"""
Check whether source-frame mass constraints are (or were) applied in training.

Usage
-----
    # A trained model: did its training apply the constraint?
    python check_source_frame_constraints.py --model /scratch/.../model_latest.pt

    # Train settings, before launching a (long) training run:
    python check_source_frame_constraints.py --settings train_settings.yaml

Four checks, from cheapest to most direct:

1. Placement: source_frame_mass_constraints must sit directly under ``data``. Nested
   under ``extrinsic_prior`` it is silently ignored by bilby.
2. Standardization fingerprint (``--model`` only): the stored chirp-mass mean is the
   mean over the waveform dataset at train time. Thinning is deterministic (seed 0),
   so it matches either the thinned or the full dataset to float32 precision; this
   tells which one the network was trained on.
3. Training samples: rebuilds the dataset and the distance sampler exactly as
   training does (build_dataset -> SampleExtrinsicParameters) and checks the
   source-frame masses of the draws, with an independently computed redshift.
4. Injection / inference prior: the prior built from the same settings (as
   Injection.from_posterior_model_metadata and the inference context do) must only
   produce samples that satisfy the constraint.

A figure like the one in the original report is saved next to the model / settings,
plus (with --num_snr > 0) a scatter plot of the optimal network SNR against redshift
for a subset of the training samples, coloured by whether they satisfy the constraint.
The SNRs use the polarizations stored in the waveform dataset (decompressed, as in
training), rescaled to the sampled distance and projected onto the detectors; no
waveforms are generated.
"""

import argparse
import copy
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from bilby.gw.cosmology import get_cosmology

from dingo.gw.domains import build_domain, build_domain_from_model_metadata
from dingo.gw.gwutils import get_extrinsic_prior_dict
from dingo.gw.injection import GWSignal
from dingo.gw.noise.asd_dataset import ASDDataset
from dingo.gw.prior import build_prior_with_defaults
from dingo.gw.source_frame import detector_frame_masses
from dingo.gw.training.train_builders import (
    apply_source_frame_mass_constraints,
    build_dataset,
)
from dingo.gw.transforms import SampleExtrinsicParameters

KEY = "source_frame_mass_constraints"


def check(
    metadata: dict,
    num_samples: int = 20_000,
    seed: int = 0,
    plot_path=None,
    num_snr: int = 0,
    asd_path=None,
    snr_plot_path=None,
):
    """Run all checks on model metadata (or a metadata-shaped dict built from train
    settings). Returns True if the constraint is configured and applied.

    With num_snr > 0, also computes the optimal network SNR of the first num_snr
    training samples from the dataset's stored polarizations (ASD: first entry of
    asd_path, by default the stage_0 ASD dataset) and plots it against redshift to
    snr_plot_path."""
    data = copy.deepcopy(metadata["train_settings"]["data"])

    # 1. Placement ----------------------------------------------------------------
    nested = data["extrinsic_prior"].pop(KEY, None)
    bounds = data.get(KEY)
    print("1. Placement")
    if nested is not None:
        print(f"   FAIL: {KEY} is nested under data.extrinsic_prior -> ignored.")
        print("         Training used the UNCONSTRAINED prior. Checks below show what")
        print("         the network actually saw, tested against the intended bounds.")
        intended = nested
    elif bounds:
        print(f"   OK: data.{KEY} = {bounds}")
        intended = bounds
    else:
        print(f"   No {KEY} configured; nothing to check.")
        return False
    applied = nested is None
    limits = {k: v for k, v in intended.items() if k not in ("cosmology", "z_max")}

    # Independent distance -> redshift table (same cosmology the constraint uses).
    cosmo = get_cosmology(intended.get("cosmology"))
    z_grid = np.concatenate([[0.0], np.geomspace(1e-6, 1e3, 20_000)])
    d_grid = cosmo.luminosity_distance(z_grid).to("Mpc").value

    def source_masses(params, distance):
        z = np.interp(distance, d_grid, z_grid)
        m = detector_frame_masses(params)
        return z, {k: m[k[: -len("_source")]] / (1 + z) for k in limits}

    def violations(m_src):
        bad = np.zeros(len(next(iter(m_src.values()))), dtype=bool)
        for k, b in limits.items():
            bad |= m_src[k] > b.get("maximum", np.inf) * (1 + 1e-4)
            bad |= m_src[k] < b.get("minimum", 0.0) * (1 - 1e-4)
        return bad

    # Dataset: full first, then thinned exactly as build_dataset() does it.
    wfd = build_dataset({**data, KEY: None}, leave_waveforms_on_disk=True)
    full_mean, _ = wfd.parameter_mean_std()
    n_full = len(wfd)
    apply_source_frame_mass_constraints(wfd, {**data, KEY: intended})
    thinned_mean, _ = wfd.parameter_mean_std()

    # 2. Standardization fingerprint ------------------------------------------------
    stored = data.get("standardization", {}).get("mean", {})
    if "chirp_mass" in stored:
        print("2. Standardization fingerprint (chirp_mass mean)")
        print(f"   stored in model : {stored['chirp_mass']:.4f}")
        print(f"   full dataset    : {full_mean['chirp_mass']:.4f}  ({n_full} waveforms)")
        print(f"   thinned dataset : {thinned_mean['chirp_mass']:.4f}  ({len(wfd)} waveforms)")
        match_thin = np.isclose(stored["chirp_mass"], thinned_mean["chirp_mass"], rtol=1e-5)
        match_full = np.isclose(stored["chirp_mass"], full_mean["chirp_mass"], rtol=1e-5)
        if match_thin and not match_full:
            print("   -> network was trained on the THINNED (constrained) dataset.")
        elif match_full and not match_thin:
            print("   -> network was trained on the FULL (unconstrained) dataset.")
            applied = False
        else:
            print("   -> inconclusive (dataset changed since training, or thinning")
            print("      removes almost nothing).")

    # 3. Training samples ------------------------------------------------------------
    # Training-time extrinsic sampling, with the settings as training actually read
    # them (no constraint if it was misplaced).
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    if not applied:
        wfd = build_dataset({**data, KEY: None}, leave_waveforms_on_disk=True)
    idx = rng.choice(len(wfd), size=min(num_samples, len(wfd)), replace=False)
    params = {k: wfd.parameters[k].to_numpy()[idx] for k in wfd.parameters}
    transform = SampleExtrinsicParameters(
        get_extrinsic_prior_dict(data["extrinsic_prior"]),
        intended if applied else None,
    )
    extrinsic_train = transform({"parameters": params})["extrinsic_parameters"]
    d_train = extrinsic_train["luminosity_distance"]
    z_train, m_train = source_masses(params, d_train)
    bad_train = violations(m_train)
    print("3. Training samples (rebuilt training pipeline)")
    for k in limits:
        print(f"   {k}: max {m_train[k].max():.1f}, min {m_train[k].min():.1f}, bounds {limits[k]}")
    print(f"   violating: {bad_train.mean():.2%} of {len(bad_train)}")

    # 4. Injection / inference prior -------------------------------------------------
    prior = build_prior_with_defaults(
        {
            **metadata["dataset_settings"]["intrinsic_prior"],
            **get_extrinsic_prior_dict(data["extrinsic_prior"]),
        },
        intended if applied else None,
    )
    n_prior = min(num_samples, 5000)
    draws = prior.sample(n_prior)
    z_prior, m_prior = source_masses(draws, draws["luminosity_distance"])
    bad_prior = violations(m_prior)
    print("4. Injection / inference prior")
    print(f"   prior type: {type(prior).__name__}; constraint keys in prior: "
          f"{[k for k in limits if k in prior]}")
    print(f"   violating: {bad_prior.mean():.2%} of {n_prior}")

    ok = applied and not bad_train.any() and not bad_prior.any()
    print(f"\nVERDICT: constraint {'IS' if ok else 'is NOT'} applied.")

    if num_snr > 0:
        # Optimal SNR^2 = 4 df sum |h|^2 / S = sum |h / (asd * noise_std)|^2, i.e. the
        # squared norm of the whitened, scaled signal. GWSignal is used only for its
        # projection transforms (detector times, projection with rescaling from the
        # dataset's fiducial distance, whitening); the polarizations come from the
        # dataset, exactly as in training.
        n = min(num_snr, len(d_train))
        model_metadata = {**metadata, "train_settings": {
            **metadata["train_settings"], "data": data}}
        signal = GWSignal(
            wfg_kwargs=metadata["dataset_settings"]["waveform_generator"],
            wfg_domain=build_domain(metadata["dataset_settings"]["domain"]),
            data_domain=build_domain_from_model_metadata(model_metadata),
            ifo_list=data["detectors"],
            t_ref=data["ref_time"],
        )
        asd_path = asd_path or metadata["train_settings"]["training"]["stage_0"][
            "asd_dataset_path"
        ]
        asd_dataset = ASDDataset(
            file_name=asd_path, domain_update=signal.data_domain.domain_dict
        )
        signal.asd = {k: v[0] for k, v in asd_dataset.asds.items()}
        signal.whiten = True
        asds = signal.asd
        snr = np.empty(n)
        for i in range(n):
            item = wfd[int(idx[i])]
            sample = {
                "parameters": {k: float(v) for k, v in item["parameters"].items()},
                "extrinsic_parameters": {
                    k: float(v[i]) for k, v in extrinsic_train.items()
                },
                "waveform": item["waveform"],
                "asds": asds,
            }
            whitened = signal.projection_transforms(sample)["waveform"]
            snr[i] = np.sqrt(sum(np.sum(np.abs(w) ** 2) for w in whitened.values()))
            if (i + 1) % 200 == 0:
                print(f"   SNR {i + 1}/{n}")
        print(f"5. Optimal network SNR of {n} training samples ({asd_path})")
        print(f"   median {np.median(snr):.1f}, 5-95%: "
              f"{np.percentile(snr, 5):.1f}-{np.percentile(snr, 95):.1f}")

        if snr_plot_path:
            fig, ax = plt.subplots(figsize=(7, 5))
            ok_i = ~bad_train[:n]
            ax.scatter(z_train[:n][ok_i], snr[ok_i], s=6, alpha=0.6,
                       label="satisfies constraint")
            if (~ok_i).any():
                ax.scatter(z_train[:n][~ok_i], snr[~ok_i], s=6, alpha=0.6,
                           color="C3", label="violates constraint")
            ax.set(xlabel="Redshift $z$", ylabel="Optimal network SNR", yscale="log",
                   title=f"Training samples ({n})")
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(snr_plot_path, dpi=120)
            print(f"SNR figure saved to {snr_plot_path}")

    if plot_path:
        rows = [("training samples", z_train, params, m_train),
                ("injection prior", z_prior, draws, m_prior)]
        fig, axes = plt.subplots(2, 1 + len(limits), figsize=(5 * (1 + len(limits)), 8),
                                 squeeze=False)
        for (label, z, p, m_src), row in zip(rows, axes):
            row[0].scatter(z, detector_frame_masses(p)["chirp_mass"], s=2, alpha=0.4)
            row[0].set(title=f"{label}: detector-frame", xlabel="z",
                       ylabel=r"$\mathcal{M}_\mathrm{det}$")
            for ax, k in zip(row[1:], limits):
                ax.scatter(z, m_src[k], s=2, alpha=0.4, color="C1")
                for bound in limits[k].values():
                    ax.axhline(bound, color="k", ls="--")
                ax.set(title=f"{label}: {k}", xlabel="z", ylabel=k)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=120)
        print(f"Figure saved to {plot_path}")
    return ok


def main():
    """CLI entry point: load metadata from a model or from train settings."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="Trained model (.pt).")
    src.add_argument("--settings", help="train_settings.yaml (pre-training check).")
    parser.add_argument("--num_samples", type=int, default=20_000)
    parser.add_argument("--num_snr", type=int, default=10000,
                        help="Training samples to compute the SNR for (0: skip).")
    parser.add_argument("--asd", help="ASD dataset for the SNR (default: stage_0 ASD).")
    args = parser.parse_args()

    if args.model:
        import torch

        metadata = torch.load(args.model, map_location="cpu", weights_only=False)[
            "metadata"
        ]
        out = os.path.splitext(args.model)[0] + "_source_frame_check.png"
    else:
        with open(args.settings) as f:
            train_settings = yaml.safe_load(f)
        from dingo.gw.dataset.waveform_dataset import WaveformDataset

        wfd = WaveformDataset(
            file_name=train_settings["data"]["waveform_dataset_path"],
            leave_waveforms_on_disk=True,
        )
        metadata = {"dataset_settings": wfd.settings, "train_settings": train_settings}
        out = os.path.splitext(args.settings)[0] + "_source_frame_check.png"
    check(
        metadata,
        num_samples=args.num_samples,
        plot_path=out,
        num_snr=args.num_snr,
        asd_path=args.asd,
        snr_plot_path=out.replace("_source_frame_check.png", "_snr_vs_z.png"),
    )


if __name__ == "__main__":
    main()