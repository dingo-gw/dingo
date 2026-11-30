"""Run Asimov -> Dingo -> PESummary on a local HTCondor pool.

Usage: python tests/e2e/asimov_htcondor.py /path/to/empty/project

The installed dingo_pipe executables run unmodified on fixed strain, with tiny
untrained networks (see model_fixtures.py and model.yaml). Test assertions are
grouped in assert_jobs_succeeded() and assert_outputs(). This script is not
collected by pytest.
"""

import argparse
import getpass
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml
from model_fixtures import create_model_checkpoints, write_noise_psd, write_strain

from dingo.gw.domains import MultibandedFrequencyDomain
from dingo.gw.result import Result

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/asimov"
MODEL_SETTINGS = Path(__file__).with_name("model.yaml")
ANALYSES = ("transformer", "gnpe")
MINIMUM_FREQUENCY = {"H1": 24.0, "L1": 28.0}
MAXIMUM_FREQUENCY = {"H1": 96.0, "L1": 112.0}
NUM_SAMPLES = 32
SAMPLE_RATE = 256


def assert_jobs_succeeded(log_path: Path, expected_jobs: int) -> None:
    """Check job exit codes before starting dependent analyses."""
    jobs = read_job_history(log_path)
    assert len(jobs) == expected_jobs, (log_path, jobs)
    assert all(job.get("ExitCode") == 0 for job in jobs), (log_path, jobs)


def assert_outputs(event_name: str, checkpoints: dict[str, str]) -> None:
    """Check network selection, finished productions, frequencies, and summaries."""
    # Import after the final monitor call to read the finished project's ledger.
    from asimov import current_ledger

    productions = {
        production.name: production
        for production in current_ledger.get_event(event_name)[0].productions
    }
    for name in ANALYSES:
        production = productions[name]
        assert production.status == "finished", name
        networks = production.meta["networks"]
        assert networks["model"] == checkpoints[name], name
        expected_init = checkpoints["init"] if name == "gnpe" else None
        assert networks["model init"] == expected_init, name
        run_directory = Path(production.rundir)
        result_path = find_single_file(
            run_directory, "result/*_importance_sampling.hdf5"
        )
        result = Result(file_name=str(result_path))
        assert isinstance(result.domain, MultibandedFrequencyDomain), name
        assert len(result.samples) == NUM_SAMPLES, name
        # Untrained networks put some samples outside the prior, but not all.
        assert (result.samples["weights"] > 0).any(), name
        assert np.isfinite(result.log_evidence), name
        assert result.minimum_frequency == MINIMUM_FREQUENCY, name
        assert result.maximum_frequency == MAXIMUM_FREQUENCY, name

        summary_name = f"{name}-summary"
        assert productions[summary_name].status == "finished", summary_name
        web_directory = Path("pages") / event_name / summary_name / "pesummary"
        assert (web_directory / "home.html").stat().st_size > 0, summary_name
        with h5py.File(web_directory / "samples/posterior_samples.h5", "r") as summary:
            samples = summary[summary_name]["posterior_samples"][()]
            assert len(samples) > 0, summary_name


def run_command(*arguments, timeout: int = 180) -> None:
    """Run a command with live terminal output and fail on a nonzero exit."""
    command = [str(argument) for argument in arguments]
    print(f"+ {shlex.join(command)}", flush=True)
    subprocess.run(command, check=True, timeout=timeout)


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def find_single_file(directory: Path, pattern: str) -> Path:
    matches = list(directory.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {directory / pattern}; found {matches}")
    return matches[0]


def read_job_history(log_path: Path) -> list[dict]:
    """Read exit information from an existing HTCondor job log."""
    output = subprocess.check_output(
        ["condor_history", "-userlog", str(log_path), "-json"], text=True, timeout=30
    )
    return json.loads(output)


def wait_for_jobs(log_path: Path, timeout: int = 600, expected_jobs: int = 1) -> None:
    """Wait for jobs to leave the queue, then check that they succeeded."""
    run_command("condor_wait", "-wait", timeout, log_path, timeout=timeout + 30)
    assert_jobs_succeeded(log_path, expected_jobs)


def initialize_project(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError(f"Use an empty output directory: {directory}")
    os.chdir(directory)

    # Keep Asimov's Git identity inside the disposable project.
    git_config = directory / ".gitconfig"
    git_config.write_text(
        "[user]\n\tname = Dingo CI\n\temail = dingo-ci@example.invalid\n"
        "[init]\n\tdefaultBranch = master\n"
    )
    os.environ["GIT_CONFIG_GLOBAL"] = str(git_config)
    run_command("asimov", "init", "Dingo integration smoke test")
    for key, value in (
        ("condor/user", getpass.getuser()),
        ("condor/cache_time", "0"),
        ("pipelines/environment", sys.prefix),
        ("general/webroot", "pages"),
        ("logging/print level", "warning"),
    ):
        run_command("asimov", "configuration", "update", key, value)


def build_project_blueprint() -> dict:
    """Configure small, single-CPU Dingo jobs."""
    project = load_yaml(EXAMPLES / "project_dingo.yaml")
    pipeline = project["pipelines"]["dingo"]
    pipeline["scheduler"].pop("CUDA Global Memory Mb", None)
    pipeline["scheduler"].update(
        {
            "accounting group": "dingo.e2e",
            "generation pool": "local-pool",
            "request cpus sampling": 1,
            "request cpus importance sampling": 1,
            "request memory sampling": 2,
            "request memory generation": 2,
            "request memory importance sampling": 2,
            "request disk": 1,
            "n parallel": 1,
            "osg": False,
            "transfer files": True,
            "environment variables": {
                "OMP_NUM_THREADS": 1,
                "OPENBLAS_NUM_THREADS": 1,
                "MKL_NUM_THREADS": 1,
                "HDF5_USE_FILE_LOCKING": "FALSE",
            },
        }
    )
    pipeline["sampler"].update(
        {
            "device": "cpu",
            "num samples": NUM_SAMPLES,
            "batch size": 16,
            "num gnpe iterations": 2,
            "sampling seed": 42,
            # The default density recovery draws 400k samples.
            "density recovery settings": {"num_samples": 256},
        }
    )
    pipeline["plotting"] = False
    project["postprocessing"]["pesummary"] = {
        "accounting group": "dingo.e2e",
        "multiprocess": 1,
        "skymap samples": 10,
    }
    return project


def configure_event(event: dict, psd_path: str, strain_paths: dict) -> None:
    """Configure fixed strain files and detector-specific lower frequency bounds."""
    event["data"].pop("frame types")
    event["data"].update(
        {
            "segment length": 4,
            "psd length": 4,
            "data files": strain_paths,
            # Any channel except GWOSC, which would fetch open data instead.
            "channels": {
                detector: f"{detector}:DINGO-E2E"
                for detector in event["interferometers"]
            },
        }
    )
    event["psds"] = {detector: psd_path for detector in event["interferometers"]}
    event["likelihood"].update(
        {
            "minimum frequency": MINIMUM_FREQUENCY,
            "sample rate": SAMPLE_RATE,
        }
    )


def apply_blueprint(name: str, blueprint: dict, event_name: str | None = None) -> None:
    path = Path("blueprints") / f"{name}.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(blueprint, sort_keys=False))
    event_arguments = ["-e", event_name] if event_name else []
    run_command("asimov", "apply", "-f", path, *event_arguments)


def apply_analyses(event_name: str, checkpoints: dict[str, str]) -> None:
    """Pair each example Dingo analysis with a dependent PESummary analysis."""
    for name in ANALYSES:
        analysis = load_yaml(EXAMPLES / "analysis_dingo.yaml")
        analysis["name"] = name
        # Exercise Asimov's selection hook instead of overriding its result.
        # The first candidate cannot support the requested frequency bands.
        # Transformer selection must also clear the supplied GNPE initializer.
        analysis.pop("networks")
        analysis["available networks"] = [
            {"model": checkpoints[candidate], "model init": checkpoints["init"]}
            for candidate in (f"{name}-incompatible", name)
        ]
        # Analysis upper bounds complement the event's lower bounds.
        analysis["likelihood"] = {"maximum frequency": MAXIMUM_FREQUENCY}
        apply_blueprint(name, analysis, event_name)

        summary = load_yaml(EXAMPLES / "analysis_pesummary.yaml")
        summary["name"] = f"{name}-summary"
        summary["needs"] = [name]
        apply_blueprint(summary["name"], summary, event_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_directory", type=Path, help="Empty Asimov project directory"
    )
    arguments = parser.parse_args()
    initialize_project(arguments.output_directory.expanduser().resolve())

    event = load_yaml(EXAMPLES / "event_dingo.yaml")
    settings = load_yaml(MODEL_SETTINGS)
    fixture_directory = Path("fixtures").resolve()
    fixture_directory.mkdir()
    checkpoints = create_model_checkpoints(event, settings, fixture_directory)
    psd_path = write_noise_psd(settings, fixture_directory / "psd.txt")
    strain_paths = write_strain(event, SAMPLE_RATE, fixture_directory)
    configure_event(event, psd_path, strain_paths)
    apply_blueprint("project", build_project_blueprint())
    apply_blueprint("event", event)
    apply_analyses(event["name"], checkpoints)

    run_command("asimov", "manage", "build")
    run_command("asimov", "manage", "submit")
    event_directory = Path("working") / event["name"]
    for name in ANALYSES:
        wait_for_jobs(find_single_file(event_directory / name, "submit/*.dagman.log"))
    run_command("asimov", "monitor")

    # Monitoring satisfies the dependencies; build/submit starts PESummary.
    run_command("asimov", "manage", "build")
    run_command("asimov", "manage", "submit")
    # Both summary jobs share the event's job log.
    wait_for_jobs(
        event_directory / "pesummary.log", timeout=900, expected_jobs=len(ANALYSES)
    )
    run_command("asimov", "monitor")

    assert_outputs(event["name"], checkpoints)
    print("Passed: network selection, Dingo inference, and PESummary.", flush=True)


if __name__ == "__main__":
    main()
