import json

import numpy as np
import pandas as pd
import pytest

import dingo.pipe.sampling_retry as sampling_retry
from dingo.core.result import Result
from dingo.pipe.sampling_retry import PRE_SKIP, finish_round, pre_check, retry_decision


@pytest.mark.parametrize(
    "rss, retries, expected",
    [
        (100, 0, 0),  # target reached
        (50, 2, 0),  # retries exhausted
        (0, 0, 0),  # no efficiency estimate
        (50, 0, 20_000),  # 2 * 50 missing / (50 per 10_000 proposals)
        (99, 0, 10_000),  # request floor
        (1, 0, 0),  # 1_980_000 proposals exceed max_n_samples
    ],
)
def test_retry_decision(rss, retries, expected):
    next_samples, _ = retry_decision(
        10_000, rss, retries, 100, 2, max_n_samples=1_000_000
    )
    assert next_samples == expected


def test_pre_check_skips_round_when_no_samples_requested(tmp_path):
    decision = tmp_path / "retry.json"
    decision.write_text(json.dumps({"next_samples": 0}))
    assert pre_check(decision) == PRE_SKIP
    decision.write_text(json.dumps({"next_samples": 10_000}))
    assert pre_check(decision) == 0


def test_finish_round_retries_then_publishes_merged_result(tmp_path, monkeypatch):
    # The GW Result needs training settings; the retry logic needs none of them.
    monkeypatch.setattr(sampling_retry, "Result", Result)
    weights = np.r_[np.ones(10), np.zeros(990)]  # far below min_rss

    def proposals():
        return Result(
            dictionary={
                "samples": pd.DataFrame({"weights": weights}),
                "settings": {},
                "importance_sampling_metadata": {},
                "log_evidence": 0.0,
            }
        )

    (tmp_path / "run.ini").write_text("label = x\nnum-samples = 50\n")
    final_result = tmp_path / "final.hdf5"
    settings = dict(
        decision_file=tmp_path / "retry.json",
        final_result=final_result,
        config_file=tmp_path / "run.ini",
        min_rss=100,
        max_retries=1,
    )

    finish_round(
        proposals(), tmp_path / "r0.hdf5", next_config=tmp_path / "r1.ini", **settings
    )
    next_config = (tmp_path / "r1.ini").read_text()
    assert next_config.split() == "label = x num-samples = 10000".split()
    assert not final_result.exists()

    finish_round(
        proposals(),
        tmp_path / "r1.hdf5",
        previous_file=tmp_path / "r0.hdf5",
        **settings,
    )
    final = Result(file_name=str(final_result))
    assert len(final.samples) == 2 * len(weights)
    assert final.metadata["sampling_rounds"].keys() == {"0", "1"}
    assert json.loads(settings["decision_file"].read_text())["next_samples"] == 0
