"""Checks on the static GWOSC URLs, run/detector validation and the catalogue
fetch used for ASD datasets."""

from types import SimpleNamespace
from urllib.parse import urlparse

import pytest
import requests

from dingo.gw.noise import utils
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


@pytest.fixture
def catalogue_fetch(monkeypatch):
    """Stand in for the GWOSC fetch, recording its calls and skipping the backoff.

    Returns the call log and a setter for an exception that the *first* catalogue
    raises for its first so many calls, every other catalogue answering at once.
    """
    calls = []
    raises = []

    def fetch_open_data(catalogue):
        calls.append(catalogue)
        if (
            raises
            and catalogue == utils.CATALOGS[0]
            and calls.count(catalogue) <= raises[0][1]
        ):
            raise raises[0][0]
        return {"GPS": [1.0]}

    monkeypatch.setattr(
        utils, "EventTable", SimpleNamespace(fetch_open_data=fetch_open_data)
    )
    monkeypatch.setattr(utils.time, "sleep", lambda seconds: None)
    return calls, lambda exc, times: raises.append((exc, times))


def test_a_stalled_catalogue_is_retried(catalogue_fetch):
    """GWOSC times out after 10 s and does not retry, so dingo has to."""
    calls, fail = catalogue_fetch
    first = utils.CATALOGS[0]
    fail(requests.ReadTimeout("stalled"), utils.GWOSC_FETCH_ATTEMPTS - 1)

    assert utils.get_event_gps_times() == [1.0] * len(utils.CATALOGS)
    # The last attempt on the first catalogue succeeded, the rest needed one call.
    assert calls.count(first) == utils.GWOSC_FETCH_ATTEMPTS
    assert len(calls) == utils.GWOSC_FETCH_ATTEMPTS + len(utils.CATALOGS) - 1


def test_a_catalogue_that_never_answers_raises(catalogue_fetch):
    """Giving up must raise, never return a partial event list."""
    calls, fail = catalogue_fetch
    fail(requests.ReadTimeout("stalled"), utils.GWOSC_FETCH_ATTEMPTS)

    with pytest.raises(requests.ReadTimeout):
        utils.get_event_gps_times()
    assert len(calls) == utils.GWOSC_FETCH_ATTEMPTS


def test_an_http_error_is_not_retried(catalogue_fetch):
    """A catalogue that does not exist is a bug to surface, not a stall to wait out."""
    calls, fail = catalogue_fetch
    fail(requests.HTTPError("404 Not Found"), utils.GWOSC_FETCH_ATTEMPTS)

    with pytest.raises(requests.HTTPError):
        utils.get_event_gps_times()
    assert len(calls) == 1
