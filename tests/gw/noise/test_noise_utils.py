"""Checks on the static GWOSC URLs used to build ASD datasets."""

from urllib.parse import urlparse

from dingo.gw.noise.utils import URL_DIRECTORY


def test_url_directory_uses_current_gwosc_host():
    """GWOSC's certificate dropped gw-openscience.org, so only gwosc.org verifies."""
    urls = [url for run_urls in URL_DIRECTORY.values() for url in run_urls]
    assert urls, "URL_DIRECTORY is empty"
    for url in urls:
        parsed = urlparse(url)
        assert (parsed.scheme, parsed.netloc) == ("https", "gwosc.org"), url
