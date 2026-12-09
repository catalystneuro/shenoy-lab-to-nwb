from pathlib import Path

import numpy as np
from neuroconv import NWBConverter
from neuroconv.utils import load_dict_from_file

from .centeroutblackrockrecordingdatainterface import ARRAYS, CenterOutBlackrockRecordingInterface
from .centeroutmatdatainterface import CenterOutMatDataInterface
from .value_meanings import add_value_meanings

MAX_RECORDING_FILES = 9


def fit_clock(cerebus_seconds, trial_seconds):
    """Slope and intercept of trial clock against Cerebus clock, refit once without samples over 2 ms off."""
    slope, intercept = np.polyfit(cerebus_seconds, trial_seconds, 1)
    residuals = trial_seconds - (intercept + slope * cerebus_seconds)
    keep = np.abs(residuals) < 2e-3
    slope, intercept = np.polyfit(cerebus_seconds[keep], trial_seconds[keep], 1)
    return slope, intercept


class CenterOutNWBConverter(NWBConverter):
    """
    Converts the mat and .ns3 data of the delayed center-out reaching task of Even-Chen et al. (2019), recorded
    with two Utah arrays (M1 and PMd).

    The recording interfaces are named <array>_<recording file number>, like M1_1 and PMd_2.
    """

    data_interface_classes = dict(
        **{
            f"{array_name}_{segment}": CenterOutBlackrockRecordingInterface
            for array_name in ARRAYS
            for segment in range(1, MAX_RECORDING_FILES + 1)
        },
        Mat=CenterOutMatDataInterface,
    )

    def __init__(self, source_data, verbose=False):
        super().__init__(source_data=source_data, verbose=verbose)
        self._fit_recording_clocks()

    def _fit_recording_clocks(self):
        # Trials, behavior and spikes are on the rig's clock. Each array's recording files are on the clock of that
        # array's Cerebus system, which restarts at zero with every file. The rig saved the Cerebus timestamp of
        # each array for every saved millisecond, so each file is placed on the rig's clock with a line
        # fit through those pairs: the intercept is the file's starting time and the slope corrects its rate.
        mat_extractor = self.data_interface_objects["Mat"].mat_extractor
        self.clock_fits = {}
        self.stretches_without_recording = []
        for array_name, array in ARRAYS.items():
            keys = sorted(
                (key for key in self.data_interface_objects if key.startswith(f"{array_name}_")),
                key=lambda key: int(key.split("_")[1]),
            )
            if len(keys) == 0:
                continue
            interfaces = [self.data_interface_objects[key] for key in keys]
            original_timestamps = [interface.get_timestamps().copy() for interface in interfaces]
            clock_runs = mat_extractor.extract_cerebus_clock(array_no=array["group"])

            # Match each run of the Cerebus clock to a recording file. A run that ends because the next file
            # started lasts as long as its file. The last run only has to fit inside its file. A run without a
            # matching file was recorded in another format, and that stretch of the session has no 2 kHz data.
            durations = [
                timestamps[-1] + 1 / interface.recording_extractor.get_sampling_frequency()
                for timestamps, interface in zip(original_timestamps, interfaces)
            ]
            fits = [None] * len(keys)
            file_index = 0
            for run_index, (cerebus_seconds, trial_seconds) in enumerate(clock_runs):
                run_end = cerebus_seconds.max()
                if run_index < len(clock_runs) - 1:
                    candidates = [i for i in range(file_index, len(keys)) if abs(durations[i] - run_end) < 2.0]
                else:
                    candidates = [i for i in range(file_index, len(keys)) if durations[i] > run_end - 1.0]
                if len(candidates) == 0:
                    self.stretches_without_recording.append(
                        dict(array=array_name, start=float(trial_seconds.min()), stop=float(trial_seconds.max()))
                    )
                    continue
                slope, intercept = fit_clock(cerebus_seconds, trial_seconds)
                fits[candidates[0]] = dict(slope=slope, intercept=intercept, measured=True)
                file_index = candidates[0] + 1
            if all(fit is None for fit in fits):
                raise ValueError(
                    f"None of the {len(clock_runs)} runs of the rig's Cerebus timestamps for array {array_name} "
                    f"matches one of its {len(keys)} recording files."
                )

            # a file without trials is placed where its neighbor ends or starts, with the neighbor's rate
            for index in range(len(keys)):
                if fits[index] is None and index > 0 and fits[index - 1] is not None:
                    previous = fits[index - 1]
                    previous_end = previous["intercept"] + previous["slope"] * (
                        durations[index - 1]
                    )
                    slope = previous["slope"]
                    fits[index] = dict(
                        slope=slope, intercept=previous_end - slope * original_timestamps[index][0], measured=False
                    )
            for index in reversed(range(len(keys))):
                if fits[index] is None:
                    following = fits[index + 1]
                    following_start = following["intercept"] + following["slope"] * original_timestamps[index + 1][0]
                    slope = following["slope"]
                    fits[index] = dict(slope=slope, intercept=following_start - slope * durations[index], measured=False)

            for key, interface, timestamps, fit in zip(keys, interfaces, original_timestamps, fits):
                fit["aligned_timestamps"] = fit["intercept"] + fit["slope"] * timestamps
                if fit["measured"]:
                    interface.alignment_description = (
                        "This file's starting time and rate place it on the clock of the trials and spikes. They "
                        "come from a line fit to the Cerebus timestamps that the rig saved for every millisecond."
                    )
                else:
                    interface.alignment_description = (
                        "The rig saved no sample during this file, so its starting time is not measured: it is placed "
                        "directly after or before the neighboring file of this array, with that file's rate."
                    )
                self.clock_fits[key] = fit

    def temporally_align_data_interfaces(self, metadata=None, conversion_options=None):
        for key, fit in self.clock_fits.items():
            self.data_interface_objects[key].set_aligned_timestamps(fit["aligned_timestamps"])

    def add_to_nwbfile(self, nwbfile, metadata, conversion_options=None):
        super().add_to_nwbfile(nwbfile=nwbfile, metadata=metadata, conversion_options=conversion_options)
        # the meanings of the categorical trial columns, with HED where a tag fits, as MeaningsTables
        annotations = load_dict_from_file(Path(__file__).parent / "value_meanings.yaml")
        add_value_meanings(nwbfile=nwbfile, annotations=annotations)
