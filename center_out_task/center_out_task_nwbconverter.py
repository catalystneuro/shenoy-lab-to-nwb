import numpy as np
from neuroconv import NWBConverter

from .centeroutblackrockrecordingdatainterface import ARRAYS, CenterOutBlackrockRecordingInterface
from .centeroutmatdatainterface import CenterOutMatDataInterface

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
        # each array for every millisecond of every trial, so each file is placed on the rig's clock with a line
        # fit through those pairs: the intercept is the file's starting time and the slope corrects its rate.
        mat_extractor = self.data_interface_objects["Mat"].mat_extractor
        self.clock_fits = {}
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

            # match each run of the Cerebus clock to the next recording file long enough to hold it
            fits = [None] * len(keys)
            file_index = 0
            for cerebus_seconds, trial_seconds in clock_runs:
                while file_index < len(keys) and cerebus_seconds.max() > original_timestamps[file_index][-1] + 1.0:
                    file_index += 1
                if file_index == len(keys):
                    raise ValueError(
                        f"The rig's Cerebus timestamps for array {array_name} restart {len(clock_runs)} times and do "
                        f"not fit its {len(keys)} recording files."
                    )
                slope, intercept = fit_clock(cerebus_seconds, trial_seconds)
                fits[file_index] = dict(slope=slope, intercept=intercept, measured=True)
                file_index += 1
            if all(fit is None for fit in fits):
                raise ValueError(f"No trials fall inside the recording files of array {array_name}.")

            # a file without trials is placed where its neighbor ends or starts, with the neighbor's rate
            for index in range(len(keys)):
                if fits[index] is None and index > 0 and fits[index - 1] is not None:
                    previous = fits[index - 1]
                    previous_end = previous["intercept"] + previous["slope"] * (
                        original_timestamps[index - 1][-1] + 1 / interfaces[index - 1].recording_extractor.get_sampling_frequency()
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
                    end = original_timestamps[index][-1] + 1 / interfaces[index].recording_extractor.get_sampling_frequency()
                    fits[index] = dict(slope=slope, intercept=following_start - slope * end, measured=False)

            for key, interface, timestamps, fit in zip(keys, interfaces, original_timestamps, fits):
                fit["aligned_timestamps"] = fit["intercept"] + fit["slope"] * timestamps
                if fit["measured"]:
                    interface.alignment_description = (
                        "This file's starting time and rate place it on the clock of the trials and spikes. They "
                        "come from a line fit to the Cerebus timestamps that the rig saved for every millisecond "
                        "of every trial."
                    )
                else:
                    interface.alignment_description = (
                        "No trial falls inside this file, so its starting time is not measured: it is placed "
                        "directly after or before the neighboring file of this array, with that file's rate."
                    )
                self.clock_fits[key] = fit

    def temporally_align_data_interfaces(self, metadata=None, conversion_options=None):
        for key, fit in self.clock_fits.items():
            self.data_interface_objects[key].set_aligned_timestamps(fit["aligned_timestamps"])
