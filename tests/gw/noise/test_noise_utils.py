"""Checks on the static GWOSC URLs and run/detector validation used for ASD datasets."""

from urllib.parse import urlparse

import pytest

from dingo.gw.noise.utils import URL_DIRECTORY, get_time_segments


def test_url_directory_uses_current_gwosc_host():
    """GWOSC's certificate dropped gw-openscience.org, so only gwosc.org verifies."""
    urls = [url for run_urls in URL_DIRECTORY.values() for url in run_urls]
    assert urls, "URL_DIRECTORY is empty"
    for url in urls:
        parsed = urlparse(url)
        assert (parsed.scheme, parsed.netloc) == ("https", "gwosc.org"), url


def test_o4_runs_are_split_and_exclude_virgo_in_o4a():
    """O4a/O4b are separate keys, and Virgo only observed in O4b."""
    o4_keys = {k for k in URL_DIRECTORY if k.startswith("O4")}
    assert o4_keys == {"O4a_H1", "O4a_L1", "O4b_H1", "O4b_L1", "O4b_V1"}


def test_virgo_in_o4a_names_the_available_detectors():
    """Requesting an HLV O4a dataset must say that only H1 and L1 exist for O4a."""
    settings = {
        "observing_run": "O4a",
        "detectors": ["H1", "L1", "V1"],
        "time_psd": 1024,
        "time_gap": 0,
    }
    with pytest.raises(ValueError) as excinfo:
        get_time_segments(settings)
    message = str(excinfo.value)
    assert "V1" in message and "O4a" in message
    assert "only H1, L1" in message


def test_unknown_observing_run_is_reported_as_such():
    """A typo in observing_run must not be reported as a missing detector."""
    settings = {
        # Deliberately not a real run name, so this never reads as a claim that
        # some future observing run is available.
        "observing_run": "not-a-run",
        "detectors": ["H1"],
        "time_psd": 1024,
        "time_gap": 0,
    }
    with pytest.raises(ValueError, match="Unknown observing run"):
        get_time_segments(settings)
