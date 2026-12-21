# dingo_pipe

Dingo includes a command-line tool **dingo_pipe** for automating inference tasks. This is based *very closely* on the [bilby_pipe](https://lscsoft.docs.ligo.org/bilby_pipe/master/index.html) package, with suitable modifications. The basic usage is to pass a `.ini` file containing event information and run configuration settings, e.g.,
```bash
dingo_pipe GW150914.ini
```
dingo_pipe then executes various commands for [preparing data](#data-generation), [sampling from networks](#sampling), [importance sampling](#importance-sampling), and [plotting](#plotting). It can execute commands locally or on a cluster using a DAG. This documentation will only describe the relevant differences compared to bilby_pipe, and we refer the reader to the bilby_pipe documentation for additional information.

```{code-block} ini
---
caption: Example `GW150914.ini` file. This is also available in the examples/ directory.
---
################################################################################
##  Job submission arguments
################################################################################

local = True
# accounting = ligo.dev.o4.cbc.pe.dingo
request-cpus-importance-sampling = 16
n-parallel = 4
sampling-requirements = [TARGET.CUDAGlobalMemoryMb>40000]
extra-lines = [+WantsGPUNode = True]
simple-submission = false

################################################################################
##  Sampler arguments
################################################################################

model-init = /data/sgreen/dingo-experiments/XPHM/O1_init/model_stage_1.pt
model = /data/sgreen/dingo-experiments/XPHM/testing_inference/model.pt
device = 'cuda'
num-gnpe-iterations = 30
num-samples = 50000
batch-size = 50000
recover-log-prob = true
importance-sample = true
prior-dict-updates = {
luminosity_distance = bilby.gw.prior.UniformComovingVolume(minimum=100, maximum=2000, name='luminosity_distance'),
}

################################################################################
## Data generation arguments
################################################################################

trigger-time = GW150914
label = GW150914
outdir = outdir_GW150914
channel-dict = {H1:GWOSC, L1:GWOSC}
psd-length = 128
sampling-frequency = 2048.0
importance-sampling-updates = {'duration': 4.0}

################################################################################
## Calibration marginalization arguments
################################################################################

calibration-model = CubicSpline
spline-calibration-envelope-dict = {H1: GWTC1_GW150914_H_CalEnv.txt, L1: GWTC1_GW150914_L_CalEnv.txt}
spline-calibration-nodes = 10
spline-calibration-curves = 1000

################################################################################
## Plotting arguments
################################################################################

plot-corner = true
plot-weights = true
plot-log-probs = true
```

The main difference compared to a bilby_pipe `.ini` file is that one specifies trained Dingo models rather than data conditioning and prior settings. The reason for this is that such settings have already been incorporated into training of the model. It is therefore not possible to change them when sampling from the Dingo model. Understandably, this could cause inconvenience if one is interested in a different prior or data conditioning settings. As a solution, Dingo enables the changing of such settings during importance sampling, which applies the new settings for likelihood evaluations.

```{important}
For dingo_pipe it is necessary to specify a trained Dingo model *instead* of sampler
settings such as prior and data conditioning.
```

## Data generation

The first step is to download and prepare gravitational-wave data. In the example, dingo_pipe (using bilby_pipe routines) downloads the event and PSD data at the time of GW150914. It then prepares the data based on conditioning settings in the specified Dingo model. If other conflicting conditioning settings are provided (e.g., `sampling_frequency = 2048.0`), dingo_pipe stores these in the dictionary `importance_sampling_updates` (which can also be specified explicitly). These settings are ignored for now, and only applied later for calculating the likelihood in importance sampling.

The prepared event data and ASD are stored in a {py:class}`dingo.gw.data.event_dataset.EventDataset`, which is then saved to disk in HDF5 format.

```{note}
Dingo models are typically trained using Welch PSDs. For this reason we do not recommend using a BayesWave PSD for initial sampling. Rather, a BayesWave PSD should be specified within the `importance_sampling_updates` dictionary, so that it will be used during importance sampling.
```

### Injections

Injections mirror the [approach of `bilby_pipe`](https://lscsoft.docs.ligo.org/bilby_pipe/master/injections.html) with a few modifications:
* By default, injections are generated using `bilby_pipe`. To use signal waveforms generated by the Dingo code (using the [Injections class](inference.md#injections)) set `dingo-injection = True`. Note that Dingo and Bilby injections might differ depending on the `spin_conversion_phase` setting, which is only available in Dingo.
* Dingo injections use the waveform settings of the Dingo model. Entries of `injection-waveform-arguments` such as `{PhenomXPrecVersion: 320}` or `{mode_array: [[2, 2], [2, -2]]}` are added to them, as for the [waveform generator settings](waveform_dataset.ipynb).
* Setting `zero-noise = True` will create a zero-noise injection, which is out-of-distribution with respect to Dingo training data. It should therefore be used with caution.
* When running many injections `n-simulation > 1`, one may want to produce a PP plot. This can be done automatically by setting `plot-pp = true`.

### Per-detector frequency range

For transformer-based (Dingo-T1) models, the frequency band used for inference
can be restricted per detector without retraining.  Both `minimum-frequency` and
`maximum-frequency` accept either a single float (applied to all detectors) or a
per-detector dict:

```ini
minimum-frequency = {H1: 30, L1: 30, V1: 40}
maximum-frequency = {H1: 1024, L1: 1024, V1: 512}
```

Detectors absent from the dict fall back to the model's training range.  The
model must have been trained with `mask_frequency_range` augmentation for a
non-default range to be in-distribution; otherwise an error is raised.

(psd-notching)=
### PSD notching

Specific frequency intervals can be suppressed (notched) to exclude spectral
artifacts such as power-line harmonics.  Two
equivalent paths produce the same result:

**Standard path** — set `psd-notch-dict` in the ini file:

```ini
# Per-detector dict.  Each value is [f_lo, f_hi] or [[f_lo1, f_hi1], ...].
psd-notch-dict = {H1: [[59.0, 61.0], [119.0, 121.0]], L1: [59.0, 61.0]}
```

dingo_pipe sets the ASD to `HIGH_ASD_VALUE = 1` in the specified bins during
data generation, saves the modified ASD to the event HDF5, and records the
notched intervals in the event metadata.  At sampling time the tokens
overlapping these intervals are masked before the network forward pass.

**Pre-notched path** — leave `psd-notch-dict` commented out.  If the ASD has
already been set to 1 in the notch regions before dingo_pipe runs, the notched
intervals are detected from the stored ASD at the end of data generation and
recorded in the event metadata.  Runs touching f_min or f_max are taken for PSD edge
padding rather than notches (with a warning if wider than one bin); to exclude an
edge band, move `minimum-frequency` / `maximum-frequency` instead.  (The Asimov
integration passes its notch dict through `psd-notch-dict`.)

In both paths the importance-sampling likelihood contribution from notched bins
is negligible because ASD = 1 ≫ real noise level (~10⁻²³ 1/√Hz), so the
noise-weighted inner product for those bins approaches zero.

```{note}
PSD notching is not restricted to tokenized models.  A ResNet-based model has no
tokens to mask, so the notched bins reach it as zeros in the whitened strain and
inverse ASD, which it never saw in training; a warning is issued.
```

## Sampling

The next step is sampling from the Dingo model. The model is loaded into a [GWComposedSampler](dingo.gw.inference.sampler.GWComposedSampler), built from the EventDataset prepared in the previous step. (If using [GNPE](gnpe) it is necessary to specify a `model-init`.) `num-samples` samples are then generated in batches of size `batch-size`, seeded by `sampling-seed` (each job draws and logs its own if not given; importance-sampling job n uses the seed plus n). The seed used is recorded with the sampling result. The samples (and context) are stored in a [Result](dingo.gw.result.Result) object and saved in HDF5 format.

If using GNPE, one can optionally specify `num-gnpe-iterations` (it defaults to 30). Importantly, obtaining the log probability when using GNPE requires an [extra step of training an unconditional flow](result.md#density-recovery). This is done using the `recover-log-prob` flag, which defaults to `True`. The default density recovery settings can be overwritten by providing a `density-recovery-settings` dictionary in the `.ini` file.

Single-network models that condition on context parameters, such as chirp-mass-conditioned [BNS](bns.md) networks, take their pinned values from `fixed-context-parameters`, or determine the trigger chirp mass from the data with `chirp-mass-scan`:

fixed-context-parameters
: Dictionary pinning the model's context parameters, e.g. `{chirp_mass_proxy: 1.19786}`. A single-network model with context parameters requires all of them pinned, unless the chirp-mass proxy is supplied by the scan. Cannot be combined with `model-init` (iterative GNPE).

chirp-mass-scan
: Set to `true` to determine the trigger chirp mass from the data with defaults derived from the model (grid from the training prior and kernel, 10 draws per grid point). A dictionary overrides individual settings, e.g. `{num_samples: 10, overlap_factor: 2, block_size: 32}`; `num_processes` defaults to `request-cpus`. Mutually exclusive with a pinned `chirp_mass_proxy`; the remaining context parameters are still supplied via `fixed-context-parameters`. The scan is described under [the chirp-mass scan](bns.md#the-chirp-mass-scan).

Since sampling uses GPU hardware, there is an additional key `sampling-requirements` for HTCondor requirements during the sampling stage. This is intended for specifying GPU requirements such as memory or CUDA version.

## Importance sampling

For importance sampling, the Result saved in the previous step is loaded. Since this contains the strain data and ASDs, as well as all settings used for training the network, the likelihood and prior can be evaluated for each sample point. If it is necessary to change data conditioning or PSD for importance sampling (i.e., if the `importance-sampling-updates` dictionary is non-empty), then a second [data generation](#data-generation) step is first carried using the new settings, and used as importance sampling context. The importance sampled result is finally saved as HDF5, including the estimated Bayesian evidence.

A frequency range can be requested in two ways. `minimum-frequency` and `maximum-frequency` in the `[data]` section (a float, or a per-detector dictionary) apply to sampling and importance sampling alike: both the network input and the likelihood are restricted to the range, which requires a model trained with random strain cropping that covers it. The same keys under `importance-sampling-updates` apply to the likelihood only. The importance-sampling data are then generated for the requested range, which may extend beyond the network's band up to the Nyquist frequency, and no cropping is required. In both cases the likelihood masks the ASDs outside each detector's range and places the calibration spline nodes across it, as Bilby does.

If `prior-dict-updates` is specified in the `.ini` file, then this will be used for the importance sampling prior. One example where this is useful is for the luminosity distance prior. Indeed, Dingo tends to train better using a uniform prior over luminosity distance, but physically one would prefer a uniform in volume prior. By specifying `prior-dict-updates` this change can be made in importance sampling.

```{caution}
If extending the prior support during importance sampling, be sure that the posterior does not rail up against the prior boundary being extended.
```

By default, dingo_pipe assumes that it is necessary to sample the phase synthetically, so it will do so before importance sampling. This can be turned off by setting `importance-sampling-settings = none` (an empty dictionary keeps the default; `none` also clears the multibanding default below). Note that importance sampling itself can be switched off by setting the `importance-sample` flag to False (it defaults to True). For models using a multibanded frequency domain, the likelihood is evaluated on the undecimated base domain by default (`use_base_domain` in `importance-sampling-settings`).

Importance sampling (including synthetic phase sampling) is an expensive step, so dingo_pipe allows for parallelization: this step is split over `n-parallel` jobs, each of which uses `request-cpus-importance-sampling` processes. In the backend, this makes use of the Result [split()](dingo.core.result.Result.split) and [merge()](dingo.core.result.Result.merge) methods.

### Calibration marginalization

Settings related to calibration are used to **marginalize** over calibration uncertainty during importance sampling.

calibration-model
: None or "CubicSpline". If "CubicSpline", perform calibration marginalization using a cubic spline calibration model. If None do not perform calibration marginalization. (Default: None)

spline-calibration-envelope-dict
: Dictionary pointing to the spline calibration envelope files. This is required if calibration-model is "CubicSpline".

spline-calibration-nodes
: Number of calibration nodes. (Default: 10)

spline-calibration-curves
: Number of calibration curves to use for marginalization. (Default: 1000)

## Plotting

The standard Result [plots](result.md#plotting) are turned on using the `plot-corner`, `plot-weights`, and `plot-log-probs` flags.

PP plots are produced using the `plot-pp` flag. Generally this should be done when analyzing many injections (`n-simulation > 1`). Dingo will produce two PP plots, one using unweighted and another using weighted samples (from importance sampling, labeled "IS"). The PP plot for unweighted samples is useful for gauging Dingo network performance, whereas the weighted PP plot tests consistency of the likelihood.

## Additional options

extra-lines
: Additional lines for all submission scripts. This could be useful for particular cluster configurations.

simple-submission
: Strip the keys `accounting_tag`, `getenv`, `priority`, and `universe` from submission scripts. Again useful for particular cluster configurations.
