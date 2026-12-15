import argparse
import os.path
import pickle
import time
from io import StringIO
from os.path import join
from os.path import isfile
import glob
import copy

import numpy as np
import requests
import yaml

from gwpy.table import EventTable
from dingo.gw.noise.asd_dataset import ASDDataset

"""
Catalogue against which to check that no event is present in the estimated PSDs
"""
CATALOGS = [
    "GWTC-1-confident",
    "GWTC-2.1-confident",
    "GWTC-3-confident",
    "GWTC-4.1",  # O4a; supersedes GWTC-4.0
    "GWTC-5.0",  # O4b
]

"""
Attempts per catalogue. The GWOSC API times out after 10 s and does not retry,
while fetching all catalogues normally takes about 5 s in total.
"""
GWOSC_FETCH_ATTEMPTS = 3

"""
Contains links for PSD segment lists with quality label BURST_CAT2 from the Gravitational Wave Open Science Center.
Some events are split up into multiple chunks such that there are multiple URLs for one observing run
The last two path elements are the GPS start and the duration in seconds, not the end time,
so raising a start also moves the end of the window.
"""
URL_DIRECTORY = {
    "O1_L1": [
        "https://gwosc.org/timeline/segments/O1/L1_BURST_CAT2/1126051217/11203200/"
    ],
    "O1_H1": [
        "https://gwosc.org/timeline/segments/O1/H1_BURST_CAT2/1126051217/11203200/"
    ],
    "O2_L1": [
        "https://gwosc.org/timeline/segments/O2_16KHZ_R1/L1_BURST_CAT2/1164556817/23176801/"
    ],
    "O2_H1": [
        "https://gwosc.org/timeline/segments/O2_16KHZ_R1/H1_BURST_CAT2/1164556817/23176801/"
    ],
    "O2_V1": [
        "https://gwosc.org/timeline/segments/O2_16KHZ_R1/V1_BURST_CAT2/1164556817/23176801/"
    ],
    "O3_L1": [
        "https://gwosc.org/timeline/segments/O3a_16KHZ_R1/L1_BURST_CAT2/1238166018/15811200/",
        "https://gwosc.org/timeline/segments/O3b_16KHZ_R1/L1_BURST_CAT2/1256655618/12708000/",
    ],
    "O3_H1": [
        "https://gwosc.org/timeline/segments/O3a_16KHZ_R1/H1_BURST_CAT2/1238166018/15811200/",
        "https://gwosc.org/timeline/segments/O3b_16KHZ_R1/H1_BURST_CAT2/1256655618/12708000/",
    ],
    "O3_V1": [
        "https://gwosc.org/timeline/segments/O3a_16KHZ_R1/V1_BURST_CAT2/1238166018/15811200/",
        "https://gwosc.org/timeline/segments/O3b_16KHZ_R1/V1_BURST_CAT2/1256655618/12708000/",
    ],
    "O4a_H1": [
        "https://gwosc.org/timeline/segments/O4a_16KHZ_R1/H1_BURST_CAT2/1368975618/20480400/"
    ],
    "O4a_L1": [
        "https://gwosc.org/timeline/segments/O4a_16KHZ_R1/L1_BURST_CAT2/1368975618/20480400/"
    ],
    "O4b_H1": [
        "https://gwosc.org/timeline/segments/O4b_16KHZ_R1/H1_BURST_CAT2/1396792818/25326000/"
    ],
    "O4b_L1": [
        "https://gwosc.org/timeline/segments/O4b_16KHZ_R1/L1_BURST_CAT2/1396792818/25326000/"
    ],
    "O4b_V1": [
        "https://gwosc.org/timeline/segments/O4b_16KHZ_R1/V1_BURST_CAT2/1396792818/25326000/"
    ],
}


def psd_data_path(data_dir, run, detector):
    """
    Return the directory where the PSD data is to be stored
    Parameters
    ----------
    data_dir : str
        Path to the directory where the PSD dataset will be stored
    run : str
        Observing run that is used for the PSD dataset generation
    detector : str
        Detector that is used for the PSD dataset generation
    Returns
    -------
    the path where the data is stored
    """
    return join(data_dir, "tmp", run, detector)


def get_event_gps_times():
    """GPS times of the confident events, to keep them out of the estimated PSDs.

    A stalled request is retried, since GWOSC's own client does not: one slow
    response would otherwise abort the whole ASD dataset generation. An HTTP error,
    such as a catalogue that does not exist, is not retried.
    """
    event_list = []
    for catalogue in CATALOGS:
        for attempt in range(1, GWOSC_FETCH_ATTEMPTS + 1):
            try:
                events = EventTable.fetch_open_data(catalogue)
                break
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt == GWOSC_FETCH_ATTEMPTS:
                    raise
                print(
                    f"Fetching {catalogue} from GWOSC failed ({exc!r}). Retrying in "
                    f"{2 ** attempt} s, attempt {attempt + 1} of "
                    f"{GWOSC_FETCH_ATTEMPTS}."
                )
                time.sleep(2**attempt)
        event_list += list(events["GPS"])
    return event_list


def get_time_segments(settings):
    """
    Creates a dictionary storing time segments used for estimating PSDs
    Parameters
    ----------
    settings : dict
        Settings that determine the segments
    Returns
    -------
    Dictionary containing the time segments for each detector
    """

    time_segments = {}

    run = settings["observing_run"]
    time_psd = settings["time_psd"]
    time_gap = settings["time_gap"]
    num_psds_max = settings.get("num_psds_max")

    # Validate before downloading event catalogues, so a bad run/detector
    # combination fails immediately rather than after several HTTP requests.
    missing = [d for d in settings["detectors"] if f"{run}_{d}" not in URL_DIRECTORY]
    if missing:
        available = sorted(
            k.removeprefix(f"{run}_") for k in URL_DIRECTORY if k.startswith(f"{run}_")
        )
        detail = (
            f"GWOSC provides only {', '.join(available)} for {run}."
            if available
            else f"Unknown observing run {run!r}."
        )
        raise ValueError(
            f"No GWOSC segment list for {', '.join(missing)} in observing run "
            f"{run}. {detail}"
        )

    event_list = get_event_gps_times()

    for detector in settings["detectors"]:

        key = run + "_" + detector
        urls = URL_DIRECTORY[key]

        starts, stops, durations = [], [], []
        for url in urls:
            r = requests.get(url, allow_redirects=True)
            r.raise_for_status()
            c = StringIO(r.content.decode("utf-8"))
            starts_seg, stops_seg, durations_seg = np.loadtxt(
                c, dtype="int", unpack=True
            )
            starts = np.hstack([starts, starts_seg])
            stops = np.hstack([stops, stops_seg])
            durations = np.hstack([durations, durations_seg])

        segs = np.array(list(zip(starts, stops, durations)), dtype=int)
        segs = segs[segs[:, 2] >= time_psd]

        valid_segments = []
        for idx in range(segs.shape[0]):
            seg = segs[idx, :]
            start_time = seg[0]
            end_time = start_time + time_psd

            while end_time <= seg[1]:
                # check that no event is present in the segments
                if not any(start_time <= event <= end_time for event in event_list):
                    valid_segments.append((start_time, end_time))
                start_time = end_time + time_gap
                end_time = start_time + time_psd

        if num_psds_max is not None and num_psds_max > 0:
            valid_segments = valid_segments[:num_psds_max]

        time_segments[detector] = valid_segments

    return time_segments


def merge_datasets(asd_dataset_list):
    """
    Merges a list of asd datasets into ont
    Parameters
    ----------
    asd_dataset_list: List of ASDDatasets to be merged

    Returns
    -------
    A single combined ASDDataset object
    """

    merged_dict = {"asds": {}, "gps_times": {}}

    for det, asd_list in asd_dataset_list.items():
        print(f"Merging {len(asd_list)} datasets into one for detector {det}.")
        merged_dict["asds"][det] = np.vstack(
            [asd_dataset.asds[det] for asd_dataset in asd_list]
        )
        merged_dict["gps_times"][det] = np.hstack(
            [asd_dataset.gps_times[det] for asd_dataset in asd_list]
        )

    # copy settings from last dataset
    merged_dict["settings"] = copy.deepcopy(asd_list[-1].settings)

    merged = ASDDataset(dictionary=merged_dict)
    return merged


def merge_datasets_cli():
    """
    Command-line function to combine a collection of datasets into one. Used for
    parallelized ASD dataset generation.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Path where the PSD data is to be stored.",
    )
    parser.add_argument(
        "--settings_file",
        type=str,
        required=True,
        help="Path to a settings file that contains the settings for the ASD dataset generation",
    )
    parser.add_argument(
        "--time_segments_file",
        type=str,
        default=None,
        help="Path to a file containing the time segments for which PSDs should be estimated",
    )
    parser.add_argument(
        "--num_parts",
        type=int,
        default=-1,
        help="Number of ASD datasets that should be merged",
    )
    parser.add_argument(
        "--out_name",
        type=str,
        default=None,
        help="File name of merged dataset",
    )
    args = parser.parse_args()

    with open(args.settings_file, "r") as f:
        settings = yaml.safe_load(f)

    time_segments = None
    if args.time_segments_file:
        with open(args.time_segments_file, "rb") as f:
            time_segments = pickle.load(f)

    detectors = settings["dataset_settings"]["detectors"]
    observing_run = settings["dataset_settings"]["observing_run"]
    asd_dataset_list = {det: [] for det in detectors}

    for det in detectors:
        file_dir = psd_data_path(args.data_dir, observing_run, det)
        if time_segments:
            filenames = [
                join(file_dir, f"asd_{seg[0]}.hdf5")
                for seg in time_segments[det]
                if isfile(join(file_dir, f"asd_{seg[0]}.hdf5"))
            ]
        else:  # if no time_segments are specified, use the first 'num_parts' ASD datasets
            filenames = sorted(glob.glob(join(file_dir, f"asd_*.hdf5")))
            num_parts = (
                min(args.num_parts, len(filenames))
                if args.num_parts > 0
                else len(filenames)
            )
            filenames = filenames[:num_parts]

        asd_dataset_list[det] = [ASDDataset(filename) for filename in filenames]

    merged_dataset = merge_datasets(asd_dataset_list)
    filename = args.out_name
    if filename is None:
        run = settings["dataset_settings"]["observing_run"]
        filename = join(args.data_dir, f"asds_{run}.hdf5")
    merged_dataset.to_file(filename)
